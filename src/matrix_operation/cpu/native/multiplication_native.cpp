// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#include "include/matrix_operation/multiplication.h"

#include "include/common/linalg_checks.h"

#if defined(_MSC_VER) && !LINALG_HAS_WIN32_WARNINGS
#pragma warning(push)
#pragma warning(disable : 4244)
#endif  // _MSC_VER
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "include/common/linalg_macros.h"
#include "include/common/workspace_arena.h"
#include "include/util/cpu_info.h"
#if LINALG_HAS_VECTORIZATION
#include <backend/simd.h>
#endif

#include "include/common/linalg_profiler.h"

namespace linalg
{

// Validate inputs for the native multiplication specializations below.
static void check_matmul_inputs(const void* a,
    const void*                             b,
    const void*                             c,
    linalg_int                              rows,
    linalg_int                              columns,
    linalg_int                              depth,
    linalg_int                              lda,
    linalg_int                              ldb,
    linalg_int                              ldc)
{
    LINALG_CHECK(a != nullptr && b != nullptr && c != nullptr,
        "multiplication::apply: a, b, and c must not be null");
    LINALG_CHECK(rows > 0 && columns > 0 && depth > 0 && lda > 0 && ldb > 0 && ldc > 0,
        "multiplication::apply: rows/columns/depth/lda/ldb/ldc must be positive");
}

// Only the native specializations are defined here. The mkl and blas_lapacke
// specializations live in mkl/matrix_multiplication_mkl.cpp and
// blas/matrix_multiplication_blas.cpp, which the build compiles only when
// LINALG_ENABLE_MKL / LINALG_ENABLE_BLAS is on.

namespace
{
template <typename value_t, bool ColMajor = true>
constexpr const value_t& element(value_t const* data, linalg_int i, linalg_int j, linalg_int ld)
{
    if constexpr (ColMajor)
    {
        return data[i + j * ld];
    }
    else
    {
        return data[j + i * ld];
    }
}

template <typename value_t, bool ColMajor = true>
constexpr value_t& element(value_t* data, linalg_int i, linalg_int j, linalg_int ld)
{
    if constexpr (ColMajor)
    {
        return data[i + j * ld];
    }
    else
    {
        return data[j + i * ld];
    }
}

#if LINALG_HAS_VECTORIZATION
// cpuinfo_cach can call into pytorch/cpuinfo's cpuinfo_initialize(), not
// cheap, so its result is cached rather than queried again on every
// blocking_sizes() call. This used to be plain namespace-scope globals
// (std::ptrdiff_t l1 = 0, ...) lazily filled in by blocking_sizes() the
// first time it saw l1 == 0 -- a data race on ordinary, unsynchronized
// shared mutable state if two threads called a matmul concurrently before
// the first one finished initializing it. A function-local static gets the
// same one-time-computation caching for free from C++11's guaranteed
// thread-safe initialization instead.
struct cpu_cache_sizes
{
    std::ptrdiff_t l1, l2, l3, l3_count;
};

inline const cpu_cache_sizes& cached_cpu_cache_sizes()
{
    static const cpu_cache_sizes sizes = []
    {
        cpu_cache_sizes s{};
        cpu_info::cpuinfo_cach(s.l1, s.l2, s.l3, s.l3_count);
        return s;
    }();
    return sizes;
}

template <typename value_t, bool vectorizable = true> struct gemm_traits
{
    static constexpr linalg_int size = scalars::simd<value_t>::size;
    // vectorizable ? scalars::simd<value_t>::size : 1;

    static constexpr linalg_int number_of_registers = (2 * sizeof(void*));

    // register block size along the N direction must be 1 or 4
    static constexpr linalg_int nr = 4;

    // register block size along the M direction (currently, this one cannot be modified)
    static constexpr linalg_int mr = 3 * size;
    // vectorizable ? 3 * size : (plain_min<16, number_of_registers>() / 2 / nr) * size;

    static constexpr linalg_int LhsProgress = size;
    static constexpr linalg_int RhsProgress = 1;
};

template <typename value_t, linalg_int KcFactor = 1>
linalg_int blocking_sizes(
    linalg_int& k, linalg_int& m, linalg_int& n, LINALG_UNUSED linalg_int num_threads = 1)
{
    using Traits = gemm_traits<value_t>;

    // Explanations:
    // Let's recall that the product algorithms form mc x kc vertical panels A' on the lhs and
    // kc x nc blocks B' on the rhs. B' has to fit into L2/L3 cache. Moreover, A' is processed
    // per mr x kc horizontal small panels where mr is the blocking size along the m dimension
    // at the register level. This small horizontal panel has to stay within L1 cache.

    // get the cache size L1, L2 and L3
    const cpu_cache_sizes& cache    = cached_cpu_cache_sizes();
    const std::ptrdiff_t   l1       = cache.l1;
    const std::ptrdiff_t   l2       = cache.l2;
    const std::ptrdiff_t   l3       = cache.l3;
    const std::ptrdiff_t   l3_count = cache.l3_count;

    {
        // Early return for small problems because the computation below are time consuming for
        // small problems. Perhaps it would make more sense to consider k*n*m?? Note that for very
        // tiny problem, this function should be bypassed anyway because we use the
        // coefficient-based implementation for them.
        if (std::max<linalg_int>({k, m, n}) < 48)
        {
            return static_cast<linalg_int>(l1);
        }

        static constexpr linalg_int k_peeling = 8;
        static constexpr linalg_int k_div =
            KcFactor * (Traits::mr * sizeof(value_t) + Traits::nr * sizeof(value_t));
        static constexpr linalg_int k_sub = Traits::mr * Traits::nr * sizeof(value_t);

        // ---- 1st level of blocking on L1, yields kc ----

        // Blocking on the third dimension (i.e., k) is chosen so that an horizontal panel
        // of size mr x kc of the lhs plus a vertical panel of kc x nr of the rhs both fits within
        // L1 cache. We also include a register-level block of the result (mx x nr). (In an ideal
        // world only the lhs panel would stay in L1) Moreover, kc has to be a multiple of 8 to be
        // compatible with loop peeling, leading to a maximum blocking size of:
        const linalg_int max_kc =
            std::max<linalg_int>(((l1 - k_sub) / k_div / k_peeling) * k_peeling, 1);
        const linalg_int old_k = k;
        if (k > max_kc)
        {
            // We are really blocking on the third dimension:
            // -> reduce blocking size to make sure the last block is as large as possible
            //    while keeping the same number of sweeps over the result.
            k = (k % max_kc) == 0 ? max_kc
                                  : max_kc - k_peeling * ((max_kc - 1 - (k % max_kc)) /
                                                             (k_peeling * (k / max_kc + 1)));

            // eigen_internal_assert(((old_k / k) == (old_k / max_kc)) && "the number of sweeps has
            // to remain the same");
        }

        // ---- 2nd level of blocking on max(L2,L3), yields nc ----
        const linalg_int actual_l2 =
            std::max<linalg_int>(l2, l3 / l3_count);  // NOLINT // == 1.5 MB

        // Here, nc is chosen such that a block of kc x nc of the rhs fit within half of L2.
        // The second half is implicitly reserved to access the result and lhs coefficients.
        // When k<max_kc, then nc can arbitrarily growth. In practice, it seems to be fruitful
        // to limit this growth: we bound nc to growth by a factor x1.5.
        // However, if the entire lhs block fit within L1, then we are not going to block on the
        // rows at all, and it becomes fruitful to keep the packed rhs blocks in L1 if there is
        // enough remaining space.
        linalg_int       max_nc;
        const linalg_int lhs_bytes    = m * k * sizeof(value_t);  // NOLINT
        const linalg_int remaining_l1 = l1 - k_sub - lhs_bytes;
        if (remaining_l1 >= (linalg_int)(Traits::nr * sizeof(value_t)) * k)
        {
            // L1 blocking
            max_nc = remaining_l1 / (k * sizeof(value_t));
        }
        else
        {
            // L2 blocking
            max_nc = (3 * actual_l2) / (2 * 2 * max_kc * sizeof(value_t));  // NOLINT
        }
        // WARNING Below, we assume that Traits::nr is a power of two.
        const auto unaligned_nc = std::max<linalg_int>(
            actual_l2 / (static_cast<long long>(2) * k * sizeof(value_t)), max_nc);
        const auto nc = (unaligned_nc / Traits::nr) * Traits::nr;
        if (n > nc)
        {
            // We are really blocking over the columns:
            // -> reduce blocking size to make sure the last block is as large as possible
            //    while keeping the same number of sweeps over the packed lhs.
            //    Here we allow one more sweep if this gives us a perfect match, thus the commented
            //    "-1"
            n = (n % nc) == 0
                    ? nc
                    : (nc - Traits::nr * ((nc /*-1*/ - (n % nc)) / (Traits::nr * (n / nc + 1))));
        }
        else if (old_k == k)
        {
            // So far, no blocking at all, i.e., kc==k, and nc==n.
            // In this case, let's perform a blocking over the rows such that the packed lhs data is
            // kept in cache L1/L2
            // TODO: part of this blocking strategy is now implemented within the kernel itself, so
            // the L1-based heuristic here should be obsolete.
            linalg_int problem_size = k * n * sizeof(value_t);  // NOLINT
            linalg_int actual_lm    = actual_l2;
            linalg_int max_mc       = m;
            if (problem_size <= 1024)
            {
                // problem is small enough to keep in L1
                // Let's choose m such that lhs's block fit in 1/3 of L1
                actual_lm = l1;  // NOLINT
            }
            else if (l3 != 0 && problem_size <= 32768)
            {
                // we have both L2 and L3, and problem is small enough to be kept in L2
                // Let's choose m such that lhs's block fit in 1/3 of L2
                actual_lm = l2;  // NOLINT
                max_mc    = std::min<linalg_int>(576, max_mc);
            }
            linalg_int mc =
                std::min<linalg_int>(actual_lm / (3 * k * sizeof(value_t)), max_mc);  // NOLINT
            if (mc > static_cast<linalg_int>(Traits::mr))
            {
                mc -= mc % Traits::mr;
            }
            else if (mc == 0)
            {
                return l1;  // NOLINT
            }

            m = (m % mc) == 0
                    ? mc
                    : (mc - Traits::mr * ((mc /*-1*/ - (m % mc)) / (Traits::mr * (m / mc + 1))));
        }
    }  // namespace details

    return static_cast<linalg_int>(l1);
}

template <typename value_t,
    linalg_int Pack1,
    linalg_int Pack2,
    bool       ColMajor,
    bool       PanelMode = false>
// block_A (scratch carved from the caller's workspace arena) and data (a
// view into the caller's a or b) are always distinct allocations, so both
// are __restrict.
void pack_lhs(  // NOLINT
    value_t* __restrict block_A,
    const value_t* __restrict data,
    linalg_int lda,
    linalg_int depth,
    linalg_int rows,
    linalg_int stride = 0,
    linalg_int offset = 0)
{
    using simd_t                           = typename scalars::simd<value_t>::simd_t;
    static constexpr linalg_int PacketSize = scalars::simd<value_t>::size;

    linalg_int count = 0;

    if constexpr (ColMajor)
    {
        const linalg_int peeled_mc3 =
            Pack1 >= 3 * PacketSize ? (rows / (3 * PacketSize)) * (3 * PacketSize) : 0;
        const linalg_int peeled_mc2 =
            Pack1 >= 2 * PacketSize
                ? peeled_mc3 + ((rows - peeled_mc3) / (2 * PacketSize)) * (2 * PacketSize)
                : 0;
        const linalg_int peeled_mc1 =
            Pack1 >= 1 * PacketSize ? (rows / (1 * PacketSize)) * (1 * PacketSize) : 0;
        const linalg_int peeled_mc0 = Pack2 >= 1 * PacketSize ? peeled_mc1
                                      : Pack2 > 1             ? (rows / Pack2) * Pack2
                                                              : 0;

        linalg_int i = 0;

        // Pack 3 packets
        if constexpr (Pack1 >= 3 * PacketSize)
        {
            for (; i < peeled_mc3; i += 3 * PacketSize)
            {
                if (PanelMode)
                {
                    count += (3 * PacketSize) * offset;
                }

                for (linalg_int k = 0; k < depth; k++)
                {
                    // The three packets share the same column base (i, k): compute
                    // its k * lda offset once instead of re-multiplying by lda for
                    // each one, then reach the others by plain pointer addition.
                    const value_t* col = &element<value_t, ColMajor>(data, i, k, lda);

                    scalars::simd<value_t>::copy(col + 0 * PacketSize, block_A + count);
                    count += PacketSize;

                    scalars::simd<value_t>::copy(col + 1 * PacketSize, block_A + count);
                    count += PacketSize;

                    scalars::simd<value_t>::copy(col + 2 * PacketSize, block_A + count);
                    count += PacketSize;
                }
                if (PanelMode)
                {
                    count += (3 * PacketSize) * (stride - offset - depth);
                }
            }
        }
        // Pack 2 packets
        if constexpr (Pack1 >= 2 * PacketSize)
        {
            for (; i < peeled_mc2; i += 2 * PacketSize)
            {
                if (PanelMode)
                {
                    count += (2 * PacketSize) * offset;
                }

                for (linalg_int k = 0; k < depth; k++)
                {
                    // Same reasoning as the 3-packet case above: one k * lda
                    // multiplication shared by both packets.
                    const value_t* col = &element<value_t, ColMajor>(data, i, k, lda);

                    scalars::simd<value_t>::copy(col + 0 * PacketSize, block_A + count);
                    count += PacketSize;

                    scalars::simd<value_t>::copy(col + 1 * PacketSize, block_A + count);
                    count += PacketSize;
                }
                if (PanelMode)
                {
                    count += (2 * PacketSize) * (stride - offset - depth);
                }
            }
        }
        // Pack 1 packets
        if constexpr (Pack1 >= 1 * PacketSize)
        {
            for (; i < peeled_mc1; i += 1 * PacketSize)
            {
                if (PanelMode)
                {
                    count += (1 * PacketSize) * offset;
                }

                for (linalg_int k = 0; k < depth; k++)
                {
                    scalars::simd<value_t>::copy(
                        &element<value_t, ColMajor>(data, i, k, lda), block_A + count);
                    count += PacketSize;
                }
                if (PanelMode)
                {
                    count += (1 * PacketSize) * (stride - offset - depth);
                }
            }
        }
        // Pack scalars
        if constexpr (Pack2 < PacketSize && Pack2 > 1)
        {
            for (; i < peeled_mc0; i += Pack2)
            {
                if (PanelMode)
                {
                    count += Pack2 * offset;
                }

                for (linalg_int k = 0; k < depth; k++)
                {
                    for (linalg_int w = 0; w < Pack2; w++)
                    {
                        block_A[count++] = element<value_t, ColMajor>(data, i + w, k, lda);
                    }
                }

                if (PanelMode)
                {
                    count += Pack2 * (stride - offset - depth);
                }
            }
        }

        for (; i < rows; i++)  // NOLINT
        {
            if (PanelMode)
            {
                count += offset;
            }
            for (linalg_int k = 0; k < depth; k++)
            {
                block_A[count++] = element<value_t, ColMajor>(data, i, k, lda);
            }
            if (PanelMode)
            {
                count += (stride - offset - depth);
            }
        }
    }
    else
    {
        linalg_int pack = Pack1;
        linalg_int i    = 0;
        while (pack > 0)
        {
            const auto remaining_rows = rows - i;
            const auto peeled_mc      = i + (remaining_rows / pack) * pack;
            for (; i < peeled_mc; i += pack)
            {
                if (PanelMode)
                {
                    count += pack * offset;
                }

                const linalg_int peeled_k = (depth / PacketSize) * PacketSize;
                linalg_int       k        = 0;
                if (pack >= PacketSize)
                {
                    for (; k < peeled_k; k += PacketSize)
                    {
                        for (linalg_int m = 0; m < pack; m += PacketSize)
                        {
                            simd_t tmp[PacketSize];  // NOLINT
                            // Row (i + p + m) is (i + m) + p: compute the (i + m) * lda
                            // offset once instead of re-multiplying by lda for every p,
                            // then step to each subsequent row by plain addition.
                            const value_t* row = &element<value_t, ColMajor>(data, i + m, k, lda);
                            for (linalg_int p = 0; p < PacketSize; ++p)
                            {
                                tmp[p] = scalars::simd<value_t>::loadu(row);
                                row += lda;
                            }

                            scalars::simd<value_t>::template ptranspose<PacketSize>(tmp);

                            for (linalg_int p = 0; p < PacketSize; ++p)
                            {
                                scalars::simd<value_t>::storeu(
                                    tmp[p], block_A + count + m + (pack)*p);
                            }
                        }
                        count += PacketSize * pack;
                    }
                }
                for (; k < depth; k++)
                {
                    linalg_int w = 0;
                    for (; w < pack - 3; w += 4)
                    {
                        block_A[count++] = element<value_t, ColMajor>(data, i + w, k, lda);
                        block_A[count++] = element<value_t, ColMajor>(data, i + w + 1, k, lda);
                        block_A[count++] = element<value_t, ColMajor>(data, i + w + 2, k, lda);
                        block_A[count++] = element<value_t, ColMajor>(data, i + w + 3, k, lda);
                    }
                    if (pack % 4)
                    {
                        for (; w < pack; ++w)
                        {
                            block_A[count++] = element<value_t, ColMajor>(data, i + w, k, lda);
                        }
                    }
                }

                if (PanelMode)
                {
                    count += pack * (stride - offset - depth);
                }
            }

            pack -= PacketSize;
            if (pack < Pack2 && (pack + PacketSize) != Pack2)
            {
                pack = Pack2;
            }
        }

        for (; i < rows; i++)
        {
            if (PanelMode)
            {
                count += offset;
            }
            for (linalg_int k = 0; k < depth; k++)
            {
                block_A[count++] = element<value_t, ColMajor>(data, i, k, lda);
            }
            if (PanelMode)
            {
                count += (stride - offset - depth);
            }
        }
    }
}

template <typename value_t, linalg_int nr, linalg_int PacketSize, bool ColMajor, bool PanelMode>
// blockB and data never alias, same reasoning as pack_lhs above.
void pack_rhs(  // NOLINT
    value_t* __restrict blockB,
    const value_t* __restrict data,
    linalg_int ldb,
    linalg_int depth,
    linalg_int cols,
    linalg_int stride = 0,
    linalg_int offset = 0)
{
    using simd_t = typename scalars::simd<value_t>::simd_t;

    const linalg_int packet_cols4 = nr >= 4 ? (cols / 4) * 4 : 0;
    const linalg_int peeled_k     = (depth / PacketSize) * PacketSize;

    linalg_int count = 0;
    if constexpr (ColMajor)
    {
        if constexpr (nr >= 4)
        {
            for (linalg_int j2 = 0; j2 < packet_cols4; j2 += 4)
            {
                // skip what we have before
                if (PanelMode)
                {
                    count += 4 * offset;
                }

                const auto* const dm0 = &element<value_t, ColMajor>(data, 0, j2, ldb);
                const auto* const dm1 = &element<value_t, ColMajor>(data, 0, j2 + 1, ldb);
                const auto* const dm2 = &element<value_t, ColMajor>(data, 0, j2 + 2, ldb);
                const auto* const dm3 = &element<value_t, ColMajor>(data, 0, j2 + 3, ldb);
                linalg_int        k   = 0;
                if constexpr ((PacketSize % nr) == 0)
                {
                    // Scalars transposes the whole 4 x PacketSize rectangle and
                    // repacks its rows consecutively into these four registers.
                    for (; k < peeled_k; k += PacketSize)
                    {
                        simd_t tmp[4];  // NOLINT
                        tmp[0] = scalars::simd<value_t>::loadu(dm0 + k);
                        tmp[1] = scalars::simd<value_t>::loadu(dm1 + k);
                        tmp[2] = scalars::simd<value_t>::loadu(dm2 + k);
                        tmp[3] = scalars::simd<value_t>::loadu(dm3 + k);

                        scalars::simd<value_t>::template ptranspose<nr>(tmp);

                        for (int r = 0; r < 4; ++r)
                        {
                            scalars::simd<value_t>::storeu(tmp[r], blockB + count);
                            count += PacketSize;
                        }
                    }
                }
                for (; k < depth; k++)  // NOLINT
                {
                    blockB[count]     = dm0[k];
                    blockB[count + 1] = dm1[k];
                    blockB[count + 2] = dm2[k];
                    blockB[count + 3] = dm3[k];
                    count += 4;
                }
                // skip what we have after
                if (PanelMode)
                {
                    count += 4 * (stride - offset - depth);
                }
            }
        }

        // copy the remaining columns one at a time (nr==1)
        for (linalg_int j2 = packet_cols4; j2 < cols; ++j2)
        {
            if (PanelMode)
            {
                count += offset;
            }
            const auto* const dm0 = &element<value_t, ColMajor>(data, 0, j2, ldb);
            for (linalg_int k = 0; k < depth; k++)
            {
                blockB[count] = dm0[k];
                count += 1;
            }
            if (PanelMode)
            {
                count += (stride - offset - depth);
            }
        }
    }
    else
    {
        if constexpr (nr >= 4)
        {
            for (linalg_int j2 = 0; j2 < packet_cols4; j2 += 4)
            {
                // skip what we have before
                if (PanelMode)
                {
                    count += 4 * offset;
                }
                for (linalg_int k = 0; k < depth; k++)
                {
                    if constexpr (PacketSize == 4)
                    {
                        simd_t A;
                        A = scalars::simd<value_t>::loadu(
                            &element<value_t, ColMajor>(data, k, j2, ldb));
                        scalars::simd<value_t>::storeu(A, blockB + count);
                        count += PacketSize;
                    }
                    else
                    {
                        const auto* const sub_matrix =
                            &element<value_t, ColMajor>(data, k, j2, ldb);
                        blockB[count + 0] = sub_matrix[0];
                        blockB[count + 1] = sub_matrix[1];
                        blockB[count + 2] = sub_matrix[2];
                        blockB[count + 3] = sub_matrix[3];
                        count += 4;
                    }
                }
                // skip what we have after
                if (PanelMode)
                {
                    count += 4 * (stride - offset - depth);
                }
            }
        }
        // copy the remaining columns one at a time (nr==1)
        for (linalg_int j2 = packet_cols4; j2 < cols; ++j2)
        {
            if (PanelMode)
            {
                count += offset;
            }
            for (linalg_int k = 0; k < depth; k++)
            {
                blockB[count] = element<value_t, ColMajor>(data, k, j2, ldb);
                count += 1;
            }
            if (PanelMode)
            {
                count += stride - offset - depth;
            }
        }
    }
}

template <typename value_t, linalg_int mr, linalg_int nr>
// res (the result tile), blockA, and blockB (both packed scratch from the
// workspace arena) are three mutually distinct buffers regardless of
// whatever res ultimately aliases upstream (matrix_multiplication_seq's
// `result` may equal its own `c` in the square case, but that's a
// relationship outside this function entirely -- blockA/blockB are always
// arena scratch, never res).
//
// Computes res += alpha * blockA * blockB. As in Eigen's gebp_kernel, the
// register accumulators hold the unscaled product and alpha is applied once
// per result coefficient at the store (gebp_traits::acc: r = pmadd(c, alpha, r)).
void gemm(  // NOLINT
    value_t* __restrict res,
    const value_t* __restrict blockA,
    const value_t* __restrict blockB,
    linalg_int       ldc,
    linalg_int       rows,
    linalg_int       depth,
    linalg_int       cols,
    value_t          alpha,
    const linalg_int l1_cache,
    linalg_int       strideA = -1,
    linalg_int       strideB = -1,
    linalg_int       offsetA = 0,
    linalg_int       offsetB = 0)  // NOLINT
{
    using Traits = gemm_traits<value_t>;
    using simd_t = typename scalars::simd<value_t>::simd_t;
    if (strideA == -1)
    {
        strideA = depth;
    }
    if (strideB == -1)
    {
        strideB = depth;
    }

    const simd_t alphav = scalars::simd<value_t>::set(alpha);

    static constexpr linalg_int prefetch_res_offset = 32 / sizeof(value_t);
    static constexpr linalg_int lhs_3offset         = 3 * Traits::LhsProgress;
    static constexpr linalg_int lhs_2offset         = 2 * Traits::LhsProgress;

    const linalg_int packet_cols4 = nr >= 4 ? (cols / 4) * 4 : 0;
    const linalg_int peeled_mc3   = mr >= lhs_3offset ? (rows / (lhs_3offset)) * (lhs_3offset) : 0;
    const linalg_int peeled_mc2 =
        mr >= lhs_2offset ? peeled_mc3 + ((rows - peeled_mc3) / (lhs_2offset)) * (lhs_2offset) : 0;
    const linalg_int peeled_mc1 =
        mr >= 1 * Traits::LhsProgress ? (rows / Traits::LhsProgress) * (Traits::LhsProgress) : 0;
    // NOTE Such a large peeling factor is important for large matrices (~ +5% when >1000 on
    // Haswell)
    static constexpr linalg_int pk        = 8;
    const linalg_int            peeled_kc = (depth / pk) * pk;

    //---------- Process 3 * LhsProgress rows at once ----------
    // This corresponds to 3*LhsProgress x nr register blocks.
    // Usually, make sense only with FMA
    if constexpr (mr >= lhs_3offset)
    {
        const linalg_int actual_panel_rows = (lhs_3offset)*std::max<linalg_int>(1,
            ((l1_cache - sizeof(value_t) * mr * nr -
                 static_cast<long long>(depth) * nr * sizeof(value_t)) /
                (depth * sizeof(value_t) * lhs_3offset)));

        for (linalg_int i1 = 0; i1 < peeled_mc3; i1 += actual_panel_rows)
        {
            const linalg_int actual_panel_end =
                std::min<linalg_int>(i1 + actual_panel_rows, peeled_mc3);
            for (linalg_int j2 = 0; j2 < packet_cols4; j2 += nr)
            {
                for (linalg_int i = i1; i < actual_panel_end; i += lhs_3offset)
                {
                    // We selected a 3*Traits::LhsProgress x nr micro block of res which is entirely
                    // stored into 3 x nr registers.

                    const value_t* blA = &blockA[i * strideA + offsetA * (lhs_3offset)];
                    scalars::simd<value_t>::prefetch(&blA[0]);

                    // gets res block as register
                    simd_t C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, C10, C11;  // NOLINT
                    C0  = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C1  = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C2  = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C3  = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C4  = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C5  = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C6  = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C7  = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C8  = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C9  = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C10 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C11 = scalars::simd<value_t>::set(static_cast<value_t>(0.));

                    auto* r0 = &element<value_t>(res, i, j2, ldc);
                    auto* r1 = &element<value_t>(res, i, j2 + 1, ldc);
                    auto* r2 = &element<value_t>(res, i, j2 + 2, ldc);
                    auto* r3 = &element<value_t>(res, i, j2 + 3, ldc);

                    scalars::simd<value_t>::prefetch(r0);
                    scalars::simd<value_t>::prefetch(r1);
                    scalars::simd<value_t>::prefetch(r2);
                    scalars::simd<value_t>::prefetch(r3);

                    // performs "inner" products
                    const value_t* blB = &blockB[j2 * strideB + offsetB * nr];
                    scalars::simd<value_t>::prefetch(&blB[0]);
                    simd_t A0;
                    simd_t A1;

                    for (linalg_int k = 0; k < peeled_kc; k += pk)
                    {
                        simd_t B_0;
                        simd_t A2;

#define EIGEN_GEBP_ONESTEP(K)                                                                      \
    do                                                                                             \
    {                                                                                              \
        scalars::simd<value_t>::prefetch(blA + (3 * (K) + 16) * Traits::LhsProgress);              \
        A0  = scalars::simd<value_t>::loadu(&blA[(0 + 3 * (K)) * Traits::LhsProgress]);            \
        A1  = scalars::simd<value_t>::loadu(&blA[(1 + 3 * (K)) * Traits::LhsProgress]);            \
        A2  = scalars::simd<value_t>::loadu(&blA[(2 + 3 * (K)) * Traits::LhsProgress]);            \
        B_0 = scalars::simd<value_t>::set(*(blB + (0 + 4 * (K)) * Traits::RhsProgress));           \
        C0  = scalars::simd<value_t>::fma(A0, B_0, C0);                                            \
        C4  = scalars::simd<value_t>::fma(A1, B_0, C4);                                            \
        C8  = scalars::simd<value_t>::fma(A2, B_0, C8);                                            \
        B_0 = scalars::simd<value_t>::set(*(blB + (1 + 4 * (K)) * Traits::RhsProgress));           \
        C1  = scalars::simd<value_t>::fma(A0, B_0, C1);                                            \
        C5  = scalars::simd<value_t>::fma(A1, B_0, C5);                                            \
        C9  = scalars::simd<value_t>::fma(A2, B_0, C9);                                            \
        B_0 = scalars::simd<value_t>::set(*(blB + (2 + 4 * (K)) * Traits::RhsProgress));           \
        C2  = scalars::simd<value_t>::fma(A0, B_0, C2);                                            \
        C6  = scalars::simd<value_t>::fma(A1, B_0, C6);                                            \
        C10 = scalars::simd<value_t>::fma(A2, B_0, C10);                                           \
        B_0 = scalars::simd<value_t>::set(*(blB + (3 + 4 * (K)) * Traits::RhsProgress));           \
        C3  = scalars::simd<value_t>::fma(A0, B_0, C3);                                            \
        C7  = scalars::simd<value_t>::fma(A1, B_0, C7);                                            \
        C11 = scalars::simd<value_t>::fma(A2, B_0, C11);                                           \
    } while (false)

                        scalars::simd<value_t>::prefetch(blB);
                        EIGEN_GEBP_ONESTEP(0);
                        EIGEN_GEBP_ONESTEP(1);
                        EIGEN_GEBP_ONESTEP(2);
                        EIGEN_GEBP_ONESTEP(3);
                        EIGEN_GEBP_ONESTEP(4);
                        EIGEN_GEBP_ONESTEP(5);
                        EIGEN_GEBP_ONESTEP(6);
                        EIGEN_GEBP_ONESTEP(7);

                        blB += pk * 4 * Traits::RhsProgress;
                        blA += pk * lhs_3offset;
                    }
                    // process remaining peeled loop
                    for (linalg_int k = peeled_kc; k < depth; k++)
                    {
                        simd_t B_0;
                        simd_t A2;
                        EIGEN_GEBP_ONESTEP(0);
                        blB += 4 * Traits::RhsProgress;
                        blA += lhs_3offset;
                    }

#undef EIGEN_GEBP_ONESTEP
                    simd_t R0;
                    R0 = scalars::simd<value_t>::loadu(r0);
                    R0 = scalars::simd<value_t>::fma(C0, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r0);

                    R0 = scalars::simd<value_t>::loadu(r0 + Traits::size);
                    R0 = scalars::simd<value_t>::fma(C4, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r0 + Traits::size);

                    R0 = scalars::simd<value_t>::loadu(r0 + 2 * Traits::size);
                    R0 = scalars::simd<value_t>::fma(C8, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r0 + 2 * Traits::size);

                    R0 = scalars::simd<value_t>::loadu(r1);
                    R0 = scalars::simd<value_t>::fma(C1, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r1);

                    R0 = scalars::simd<value_t>::loadu(r1 + Traits::size);
                    R0 = scalars::simd<value_t>::fma(C5, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r1 + Traits::size);

                    R0 = scalars::simd<value_t>::loadu(r1 + 2 * Traits::size);
                    R0 = scalars::simd<value_t>::fma(C9, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r1 + 2 * Traits::size);

                    R0 = scalars::simd<value_t>::loadu(r2);
                    R0 = scalars::simd<value_t>::fma(C2, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r2);

                    R0 = scalars::simd<value_t>::loadu(r2 + Traits::size);
                    R0 = scalars::simd<value_t>::fma(C6, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r2 + Traits::size);

                    R0 = scalars::simd<value_t>::loadu(r2 + 2 * Traits::size);
                    R0 = scalars::simd<value_t>::fma(C10, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r2 + 2 * Traits::size);

                    R0 = scalars::simd<value_t>::loadu(r3);
                    R0 = scalars::simd<value_t>::fma(C3, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r3);

                    R0 = scalars::simd<value_t>::loadu(r3 + Traits::size);
                    R0 = scalars::simd<value_t>::fma(C7, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r3 + Traits::size);

                    R0 = scalars::simd<value_t>::loadu(r3 + 2 * Traits::size);
                    R0 = scalars::simd<value_t>::fma(C11, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r3 + 2 * Traits::size);
                }
            }

            // Deal with remaining columns of the rhs
            for (linalg_int j2 = packet_cols4; j2 < cols; j2++)
            {
                for (linalg_int i = i1; i < actual_panel_end; i += lhs_3offset)
                {
                    // One column at a time
                    const value_t* blA = &blockA[i * strideA + offsetA * (lhs_3offset)];
                    scalars::simd<value_t>::prefetch(&blA[0]);

                    // gets res block as register
                    simd_t C0, C4, C8;  // NOLINT
                    C0 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C4 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C8 = scalars::simd<value_t>::set(static_cast<value_t>(0.));

                    auto* r0 = &element<value_t>(res, i, j2, ldc);
                    scalars::simd<value_t>::prefetch(r0);

                    // performs "inner" products
                    const value_t* blB = &blockB[j2 * strideB + offsetB];
                    simd_t         A0, A1, A2;  // NOLINT

                    for (linalg_int k = 0; k < peeled_kc; k += pk)
                    {
                        simd_t B_0;
#define LINALG_GEMM_ONESTEP(K)                                                                     \
    do                                                                                             \
    {                                                                                              \
        A0  = scalars::simd<value_t>::loadu(&blA[(0 + 3 * (K)) * Traits::LhsProgress]);            \
        A1  = scalars::simd<value_t>::loadu(&blA[(1 + 3 * (K)) * Traits::LhsProgress]);            \
        A2  = scalars::simd<value_t>::loadu(&blA[(2 + 3 * (K)) * Traits::LhsProgress]);            \
        B_0 = scalars::simd<value_t>::set(blB[(0 + (K)) * Traits::RhsProgress]);                   \
        C0  = scalars::simd<value_t>::fma(A0, B_0, C0);                                            \
        C4  = scalars::simd<value_t>::fma(A1, B_0, C4);                                            \
        C8  = scalars::simd<value_t>::fma(A2, B_0, C8);                                            \
    } while (false)

                        LINALG_GEMM_ONESTEP(0);
                        LINALG_GEMM_ONESTEP(1);
                        LINALG_GEMM_ONESTEP(2);
                        LINALG_GEMM_ONESTEP(3);
                        LINALG_GEMM_ONESTEP(4);
                        LINALG_GEMM_ONESTEP(5);
                        LINALG_GEMM_ONESTEP(6);
                        LINALG_GEMM_ONESTEP(7);

                        blB += pk * Traits::RhsProgress;
                        blA += pk * lhs_3offset;
                    }

                    // process remaining peeled loop
                    for (linalg_int k = peeled_kc; k < depth; k++)
                    {
                        simd_t B_0;
                        LINALG_GEMM_ONESTEP(0);
                        blB += Traits::RhsProgress;
                        blA += lhs_3offset;
                    }
#undef LINALG_GEMM_ONESTEP
                    simd_t R0;
                    R0 = scalars::simd<value_t>::loadu(r0);
                    R0 = scalars::simd<value_t>::fma(C0, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r0);

                    R0 = scalars::simd<value_t>::loadu(r0 + Traits::size);
                    R0 = scalars::simd<value_t>::fma(C4, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r0 + Traits::size);

                    R0 = scalars::simd<value_t>::loadu(r0 + 2 * Traits::size);
                    R0 = scalars::simd<value_t>::fma(C8, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r0 + 2 * Traits::size);
                }
            }
        }
    }

    //---------- Process 2 * LhsProgress rows at once ----------
    if constexpr (mr >= lhs_2offset)
    {
        const auto actual_panel_rows = (lhs_2offset)*std::max<linalg_int>(1,
            ((l1_cache - sizeof(value_t) * mr * nr -
                 static_cast<long long>(depth) * nr * sizeof(value_t)) /
                (depth * sizeof(value_t) * lhs_2offset)));

        for (linalg_int i1 = peeled_mc3; i1 < peeled_mc2; i1 += actual_panel_rows)
        {
            const auto actual_panel_end = std::min<linalg_int>(i1 + actual_panel_rows, peeled_mc2);
            for (linalg_int j2 = 0; j2 < packet_cols4; j2 += nr)
            {
                for (linalg_int i = i1; i < actual_panel_end; i += lhs_2offset)
                {
                    // We selected a 2*Traits::LhsProgress x nr micro block of res which is entirely
                    // stored into 2 x nr registers.

                    const value_t* blA = &blockA[i * strideA + offsetA * lhs_2offset];
                    scalars::simd<value_t>::prefetch(&blA[0]);

                    // gets res block as register
                    simd_t C0, C1, C2, C3, C4, C5, C6, C7;  // NOLINT
                    C0 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C1 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C2 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C3 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C4 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C5 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C6 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C7 = scalars::simd<value_t>::set(static_cast<value_t>(0.));

                    value_t* r0 = &element<value_t>(res, i, j2, ldc);
                    value_t* r1 = &element<value_t>(res, i, j2 + 1, ldc);
                    value_t* r2 = &element<value_t>(res, i, j2 + 2, ldc);
                    value_t* r3 = &element<value_t>(res, i, j2 + 3, ldc);

                    scalars::simd<value_t>::prefetch(r0 + prefetch_res_offset);
                    scalars::simd<value_t>::prefetch(r1 + prefetch_res_offset);
                    scalars::simd<value_t>::prefetch(r2 + prefetch_res_offset);
                    scalars::simd<value_t>::prefetch(r3 + prefetch_res_offset);

                    // performs "inner" products
                    const value_t* blB = &blockB[j2 * strideB + offsetB * nr];
                    scalars::simd<value_t>::prefetch(&blB[0]);
                    simd_t A0;
                    simd_t A1;

                    for (linalg_int k = 0; k < peeled_kc; k += pk)
                    {
                        simd_t B_0;
                        simd_t B1;
                        simd_t B2;
                        simd_t B3;

#define LINALG_GEMM_ONESTEP(K)                                                                       \
    do                                                                                               \
    {                                                                                                \
        A0               = scalars::simd<value_t>::loadu(&blA[(0 + 2 * (K)) * Traits::LhsProgress]); \
        A1               = scalars::simd<value_t>::loadu(&blA[(1 + 2 * (K)) * Traits::LhsProgress]); \
        const auto b_ptr = &blB[(0 + 4 * (K)) * Traits::RhsProgress];                                \
        scalars::simd<value_t>::broadcast(b_ptr, B_0, B1, B2, B3);                                   \
        C0 = scalars::simd<value_t>::fma(A0, B_0, C0);                                               \
        C4 = scalars::simd<value_t>::fma(A1, B_0, C4);                                               \
        C1 = scalars::simd<value_t>::fma(A0, B1, C1);                                                \
        C5 = scalars::simd<value_t>::fma(A1, B1, C5);                                                \
        C2 = scalars::simd<value_t>::fma(A0, B2, C2);                                                \
        C6 = scalars::simd<value_t>::fma(A1, B2, C6);                                                \
        C3 = scalars::simd<value_t>::fma(A0, B3, C3);                                                \
        C7 = scalars::simd<value_t>::fma(A1, B3, C7);                                                \
    } while (false)

                        scalars::simd<value_t>::prefetch(blB + (48 + 0));
                        LINALG_GEMM_ONESTEP(0);
                        LINALG_GEMM_ONESTEP(1);
                        LINALG_GEMM_ONESTEP(2);
                        LINALG_GEMM_ONESTEP(3);
                        scalars::simd<value_t>::prefetch(blB + (48 + 16));
                        LINALG_GEMM_ONESTEP(4);
                        LINALG_GEMM_ONESTEP(5);
                        LINALG_GEMM_ONESTEP(6);
                        LINALG_GEMM_ONESTEP(7);

                        blB += pk * 4 * Traits::RhsProgress;
                        blA += pk * (lhs_2offset);
                    }
                    // process remaining peeled loop
                    for (linalg_int k = peeled_kc; k < depth; k++)
                    {
                        simd_t B_0;
                        simd_t B1;
                        simd_t B2;
                        simd_t B3;
                        LINALG_GEMM_ONESTEP(0);
                        blB += 4 * Traits::RhsProgress;
                        blA += lhs_2offset;
                    }
#undef LINALG_GEMM_ONESTEP

                    simd_t R0;
                    R0 = scalars::simd<value_t>::loadu(r0);
                    R0 = scalars::simd<value_t>::fma(C0, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r0);

                    R0 = scalars::simd<value_t>::loadu(r0 + Traits::size);
                    R0 = scalars::simd<value_t>::fma(C4, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r0 + Traits::size);

                    R0 = scalars::simd<value_t>::loadu(r1);
                    R0 = scalars::simd<value_t>::fma(C1, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r1);

                    R0 = scalars::simd<value_t>::loadu(r1 + Traits::size);
                    R0 = scalars::simd<value_t>::fma(C5, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r1 + Traits::size);

                    R0 = scalars::simd<value_t>::loadu(r2);
                    R0 = scalars::simd<value_t>::fma(C2, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r2);

                    R0 = scalars::simd<value_t>::loadu(r2 + Traits::size);
                    R0 = scalars::simd<value_t>::fma(C6, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r2 + Traits::size);

                    R0 = scalars::simd<value_t>::loadu(r3);
                    R0 = scalars::simd<value_t>::fma(C3, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r3);

                    R0 = scalars::simd<value_t>::loadu(r3 + Traits::size);
                    R0 = scalars::simd<value_t>::fma(C7, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r3 + Traits::size);
                }
            }

            // Deal with remaining columns of the rhs
            for (linalg_int j2 = packet_cols4; j2 < cols; j2++)
            {
                for (linalg_int i = i1; i < actual_panel_end; i += lhs_2offset)
                {
                    // One column at a time
                    const value_t* blA = &blockA[i * strideA + offsetA * (lhs_2offset)];
                    scalars::simd<value_t>::prefetch(&blA[0]);

                    // gets res block as register
                    simd_t C0;
                    simd_t C4;
                    C0 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C4 = scalars::simd<value_t>::set(static_cast<value_t>(0.));

                    auto* r0 = &element<value_t>(res, i, j2, ldc);
                    scalars::simd<value_t>::prefetch(r0 + prefetch_res_offset);

                    // performs "inner" products
                    const value_t* blB = &blockB[j2 * strideB + offsetB];
                    simd_t         A0;
                    simd_t         A1;

                    for (linalg_int k = 0; k < peeled_kc; k += pk)
                    {
                        (void)0;
                        simd_t B_0;

#define LINALG_GEMM_ONESTEP(K)                                                                     \
    do                                                                                             \
    {                                                                                              \
        A0  = scalars::simd<value_t>::loadu(&blA[(0 + 2 * (K)) * Traits::LhsProgress]);            \
        A1  = scalars::simd<value_t>::loadu(&blA[(1 + 2 * (K)) * Traits::LhsProgress]);            \
        B_0 = scalars::simd<value_t>::set(blB[(0 + (K)) * Traits::RhsProgress]);                   \
        C0  = scalars::simd<value_t>::fma(A0, B_0, C0);                                            \
        C4  = scalars::simd<value_t>::fma(A1, B_0, C4);                                            \
    } while (false)

                        LINALG_GEMM_ONESTEP(0);
                        LINALG_GEMM_ONESTEP(1);
                        LINALG_GEMM_ONESTEP(2);
                        LINALG_GEMM_ONESTEP(3);
                        LINALG_GEMM_ONESTEP(4);
                        LINALG_GEMM_ONESTEP(5);
                        LINALG_GEMM_ONESTEP(6);
                        LINALG_GEMM_ONESTEP(7);

                        blB += pk * Traits::RhsProgress;
                        blA += pk * lhs_2offset;
                    }

                    // process remaining peeled loop
                    for (linalg_int k = peeled_kc; k < depth; k++)
                    {
                        simd_t B_0;
                        LINALG_GEMM_ONESTEP(0);
                        blB += Traits::RhsProgress;
                        blA += lhs_2offset;
                    }
#undef LINALG_GEMM_ONESTEP

                    simd_t R0;
                    R0 = scalars::simd<value_t>::loadu(r0);
                    R0 = scalars::simd<value_t>::fma(C0, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r0);

                    R0 = scalars::simd<value_t>::loadu(r0 + Traits::size);
                    R0 = scalars::simd<value_t>::fma(C4, alphav, R0);
                    scalars::simd<value_t>::storeu(R0, r0 + Traits::size);
                }
            }
        }
    }
    //---------- Process 1 * LhsProgress rows at once ----------
    if constexpr (mr >= 1 * Traits::LhsProgress)
    {
        // loops on each largest micro horizontal panel of lhs (1*LhsProgress x depth)
        for (linalg_int i = peeled_mc2; i < peeled_mc1; i += Traits::LhsProgress)
        {
            // loops on each largest micro vertical panel of rhs (depth * nr)
            for (linalg_int j2 = 0; j2 < packet_cols4; j2 += nr)
            {
                // We select a 1*Traits::LhsProgress x nr micro block of res which is entirely
                // stored into 1 x nr registers.

                const value_t* blA = &blockA[i * strideA + offsetA * (1 * Traits::LhsProgress)];
                scalars::simd<value_t>::prefetch(&blA[0]);

                // gets res block as register
                simd_t C0;
                simd_t C1;
                simd_t C2;
                simd_t C3;
                C0 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                C1 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                C2 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                C3 = scalars::simd<value_t>::set(static_cast<value_t>(0.));

                auto* r0 = &element<value_t>(res, i, j2, ldc);
                auto* r1 = &element<value_t>(res, i, j2 + 1, ldc);
                auto* r2 = &element<value_t>(res, i, j2 + 2, ldc);
                auto* r3 = &element<value_t>(res, i, j2 + 3, ldc);

                scalars::simd<value_t>::prefetch(r0 + prefetch_res_offset);
                scalars::simd<value_t>::prefetch(r1 + prefetch_res_offset);
                scalars::simd<value_t>::prefetch(r2 + prefetch_res_offset);
                scalars::simd<value_t>::prefetch(r3 + prefetch_res_offset);

                // performs "inner" products
                const value_t* blB = &blockB[j2 * strideB + offsetB * nr];
                scalars::simd<value_t>::prefetch(&blB[0]);
                simd_t A0;

                for (linalg_int k = 0; k < peeled_kc; k += pk)
                {
                    (void)0;
                    simd_t B_0;
                    simd_t B1;
                    simd_t B2;
                    simd_t B3;

#define LINALG_GEMM_ONESTEP(K)                                                                       \
    do                                                                                               \
    {                                                                                                \
        (void)0;                                                                                     \
        (void)0;                                                                                     \
        A0               = scalars::simd<value_t>::loadu(&blA[(0 + 1 * (K)) * Traits::LhsProgress]); \
        const auto b_ptr = &blB[(0 + 4 * (K)) * Traits::RhsProgress];                                \
        scalars::simd<value_t>::broadcast(b_ptr, B_0, B1, B2, B3);                                   \
        C0 = scalars::simd<value_t>::fma(A0, B_0, C0);                                               \
        C1 = scalars::simd<value_t>::fma(A0, B1, C1);                                                \
        C2 = scalars::simd<value_t>::fma(A0, B2, C2);                                                \
        C3 = scalars::simd<value_t>::fma(A0, B3, C3);                                                \
        (void)0;                                                                                     \
    } while (false)

                    scalars::simd<value_t>::prefetch(blB + (48 + 0));
                    LINALG_GEMM_ONESTEP(0);
                    LINALG_GEMM_ONESTEP(1);
                    LINALG_GEMM_ONESTEP(2);
                    LINALG_GEMM_ONESTEP(3);

                    scalars::simd<value_t>::prefetch(blB + (48 + 16));
                    LINALG_GEMM_ONESTEP(4);
                    LINALG_GEMM_ONESTEP(5);
                    LINALG_GEMM_ONESTEP(6);
                    LINALG_GEMM_ONESTEP(7);

                    blB += pk * 4 * Traits::RhsProgress;
                    blA += pk * 1 * Traits::LhsProgress;

                    (void)0;
                }
                // process remaining peeled loop
                for (linalg_int k = peeled_kc; k < depth; k++)
                {
                    simd_t B_0;
                    simd_t B1;
                    simd_t B2;
                    simd_t B3;
                    LINALG_GEMM_ONESTEP(0);
                    blB += 4 * Traits::RhsProgress;
                    blA += 1 * Traits::LhsProgress;
                }
#undef LINALG_GEMM_ONESTEP

                simd_t R0;
                R0 = scalars::simd<value_t>::loadu(r0);
                R0 = scalars::simd<value_t>::fma(C0, alphav, R0);
                scalars::simd<value_t>::storeu(R0, r0);

                R0 = scalars::simd<value_t>::loadu(r1);
                R0 = scalars::simd<value_t>::fma(C1, alphav, R0);
                scalars::simd<value_t>::storeu(R0, r1);

                R0 = scalars::simd<value_t>::loadu(r2);
                R0 = scalars::simd<value_t>::fma(C2, alphav, R0);
                scalars::simd<value_t>::storeu(R0, r2);

                R0 = scalars::simd<value_t>::loadu(r3);
                R0 = scalars::simd<value_t>::fma(C3, alphav, R0);
                scalars::simd<value_t>::storeu(R0, r3);
            }

            // Deal with remaining columns of the rhs
            for (linalg_int j2 = packet_cols4; j2 < cols; j2++)
            {
                // One column at a time
                const value_t* blA = &blockA[i * strideA + offsetA * (1 * Traits::LhsProgress)];
                scalars::simd<value_t>::prefetch(&blA[0]);

                // gets res block as register
                simd_t C0;
                C0 = scalars::simd<value_t>::set(static_cast<value_t>(0.));

                auto* r0 = &element<value_t>(res, i, j2, ldc);
                // performs "inner" products
                const value_t* blB = &blockB[j2 * strideB + offsetB];
                simd_t         A0;

                for (linalg_int k = 0; k < peeled_kc; k += pk)
                {
                    (void)0;
                    simd_t B_0;

#define LINALG_GEMM_ONESTEP(K)                                                                     \
    do                                                                                             \
    {                                                                                              \
        (void)0;                                                                                   \
        (void)0;                                                                                   \
        A0  = scalars::simd<value_t>::loadu(&blA[(0 + (K)) * Traits::LhsProgress]);                \
        B_0 = scalars::simd<value_t>::set(blB[(0 + (K)) * Traits::RhsProgress]);                   \
        C0  = scalars::simd<value_t>::fma(A0, B_0, C0);                                            \
        (void)0;                                                                                   \
    } while (false);

                    LINALG_GEMM_ONESTEP(0);
                    LINALG_GEMM_ONESTEP(1);
                    LINALG_GEMM_ONESTEP(2);
                    LINALG_GEMM_ONESTEP(3);
                    LINALG_GEMM_ONESTEP(4);
                    LINALG_GEMM_ONESTEP(5);
                    LINALG_GEMM_ONESTEP(6);
                    LINALG_GEMM_ONESTEP(7);

                    blB += pk * Traits::RhsProgress;
                    blA += pk * 1 * Traits::LhsProgress;

                    (void)0;
                }

                // process remaining peeled loop
                for (linalg_int k = peeled_kc; k < depth; k++)
                {
                    simd_t B_0;
                    LINALG_GEMM_ONESTEP(0);
                    blB += Traits::RhsProgress;
                    blA += Traits::LhsProgress;
                }
#undef LINALG_GEMM_ONESTEP
                simd_t R0;
                R0 = scalars::simd<value_t>::loadu(r0);
                R0 = scalars::simd<value_t>::fma(C0, alphav, R0);
                scalars::simd<value_t>::storeu(R0, r0);
            }
        }
    }
    //---------- Process remaining rows, 1 at once ----------
    if (peeled_mc1 < rows)
    {
        // loop on each panel of the rhs
        for (linalg_int j2 = 0; j2 < packet_cols4; j2 += nr)
        {
            // loop on each row of the lhs (1*LhsProgress x depth)
            for (linalg_int i = peeled_mc1; i < rows; i += 1)
            {
                const value_t* blA = &blockA[i * strideA + offsetA];
                scalars::simd<value_t>::prefetch(&blA[0]);
                const value_t* blB = &blockB[j2 * strideB + offsetB * nr];

                // The following piece of code won't work for 512 bit registers
                // Moreover, if LhsProgress==8 it assumes that there is a half tmp of the
                // same size as nr (which is currently 4) for the return type.
                static constexpr linalg_int packet_half_size = scalars::simd<value_t>::half_size;
                if constexpr ((Traits::LhsProgress % 4) == 0 && (Traits::LhsProgress <= 8) &&
                              (Traits::LhsProgress != 8 || packet_half_size == nr))
                {
                    // Four-wide Scalars ploadquad duplicates pairs. This GEMM
                    // remainder needs four copies of each lhs coefficient.
                    const auto load_lhs = [](const value_t* ptr)
                    {
                        if constexpr (Traits::LhsProgress == 4)
                        {
                            return scalars::simd<value_t>::set(*ptr);
                        }
                        else
                        {
                            return scalars::simd<value_t>::ploadquad(ptr);
                        }
                    };
                    simd_t C0;
                    simd_t C1;
                    simd_t C2;
                    simd_t C3;
                    C0 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C1 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C2 = scalars::simd<value_t>::set(static_cast<value_t>(0.));
                    C3 = scalars::simd<value_t>::set(static_cast<value_t>(0.));

                    const linalg_int spk   = std::max<linalg_int>(1, Traits::LhsProgress / 4);
                    const linalg_int endk  = (depth / spk) * spk;
                    const linalg_int endk4 = (depth / (spk * 4)) * (spk * 4);

                    linalg_int k = 0;
                    for (; k < endk4; k += 4 * spk)
                    {
                        simd_t A0;
                        simd_t A1;
                        simd_t B_0;
                        simd_t B_1;

                        A0  = scalars::simd<value_t>::loadu(blB);
                        A1  = scalars::simd<value_t>::loadu(blB + Traits::LhsProgress);
                        B_0 = load_lhs(blA + 0 * spk);
                        B_1 = load_lhs(blA + 1 * spk);
                        C0  = scalars::simd<value_t>::fma(A0, B_0, C0);
                        C1  = scalars::simd<value_t>::fma(A1, B_1, C1);

                        A0  = scalars::simd<value_t>::loadu(blB + lhs_2offset);
                        A1  = scalars::simd<value_t>::loadu(blB + lhs_3offset);
                        B_0 = load_lhs(blA + 2 * spk);
                        B_1 = load_lhs(blA + 3 * spk);
                        C2  = scalars::simd<value_t>::fma(A0, B_0, C2);
                        C3  = scalars::simd<value_t>::fma(A1, B_1, C3);

                        blB += 4 * Traits::LhsProgress;
                        blA += 4 * spk;
                    }
                    C0 = scalars::simd<value_t>::add(C0, C1);
                    C2 = scalars::simd<value_t>::add(C2, C3);
                    C0 = scalars::simd<value_t>::add(C0, C2);
                    /* C0 = scalars::simd<value_t>::add(
                         scalars::simd<value_t>::add(C0, C1), scalars::simd<value_t>::add(C2,
                       C3));*/

                    for (; k < endk; k += spk)
                    {
                        simd_t A0;
                        simd_t B_0;

                        A0  = scalars::simd<value_t>::loadu(blB);
                        B_0 = load_lhs(blA);
                        C0  = scalars::simd<value_t>::fma(A0, B_0, C0);

                        blB += Traits::LhsProgress;
                        blA += spk;
                    }

                    auto* to = &element<value_t>(res, i, j2, ldc);

                    if constexpr (Traits::LhsProgress == 8)
                    {
                        using simd_half_t = typename scalars::simd<value_t>::simd_half_t;
                        simd_half_t R;
                        R                         = scalars::simd<value_t>::gather_half(to, ldc);
                        const simd_half_t alphavh = scalars::simd<value_t>::set(&alpha);
                        if (depth - endk > 0)
                        {
                            // We have to handle the last row of the rhs which corresponds to a
                            // half-tmp
                            const auto a = scalars::simd<value_t>::loadu_half(blB);
                            const auto b = scalars::simd<value_t>::set(blA);
                            auto       c = scalars::simd<value_t>::predux_downto4(C0);
                            c            = scalars::simd<value_t>::fma(a, b, c);
                            R            = scalars::simd<value_t>::fma(c, alphavh, R);
                        }
                        else
                        {
                            auto c = scalars::simd<value_t>::predux_downto4(C0);
                            R      = scalars::simd<value_t>::fma(c, alphavh, R);
                        }
                        scalars::simd<value_t>::scatter(R, ldc, to);
                    }
                    else
                    {
                        simd_t R;
                        R = scalars::simd<value_t>::gather(to, ldc);
                        R = scalars::simd<value_t>::fma(C0, alphav, R);
                        scalars::simd<value_t>::scatter(R, ldc, to);
                    }
                }
                else  // scalar path
                {
                    // get a 1 x 4 res block as registers
                    value_t C0 = 0.;
                    value_t C1 = 0.;
                    value_t C2 = 0.;
                    value_t C3 = 0.;

                    for (linalg_int k = 0; k < depth; k++)
                    {
                        const auto& A0 = blA[k];
                        {
                            const auto& B_0 = blB[0];
                            const auto& B_1 = blB[1];

                            C0 += A0 * B_0;
                            C1 += A0 * B_1;
                        }
                        {
                            const auto& B_0 = blB[2];
                            const auto& B_1 = blB[3];
                            C2 += A0 * B_0;
                            C3 += A0 * B_1;
                        }
                        blB += 4;
                    }
                    element<value_t>(res, i, j2, ldc) += alpha * C0;
                    element<value_t>(res, i, j2 + 1, ldc) += alpha * C1;
                    element<value_t>(res, i, j2 + 2, ldc) += alpha * C2;
                    element<value_t>(res, i, j2 + 3, ldc) += alpha * C3;
                }
            }
        }
        // remaining columns
        for (linalg_int j2 = packet_cols4; j2 < cols; j2++)
        {
            // loop on each row of the lhs (1*LhsProgress x depth)
            for (linalg_int i = peeled_mc1; i < rows; i++)
            {
                const value_t* blA = &blockA[i * strideA + offsetA];
                scalars::simd<value_t>::prefetch(&blA[0]);
                // gets a 1 x 1 res block as registers
                value_t        C0  = 0.;
                const value_t* blB = &blockB[j2 * strideB + offsetB];
                for (linalg_int k = 0; k < depth; k++)
                {
                    const auto& A0  = blA[k];
                    const auto& B_0 = blB[k];
                    C0 += A0 * B_0;
                }
                element<value_t>(res, i, j2, ldc) += alpha * C0;
            }
        }
    }
}
#endif

template <typename value_t>
size_t matmul_scalar_workspace_size(linalg_int rows, linalg_int columns, linalg_int depth)
{
#if !LINALG_HAS_VECTORIZATION
    (void)rows;
    (void)columns;
    (void)depth;
    return 0;
#else
    if (rows + columns + depth <= 20)
    {
        return 0;
    }
    auto kc = depth;
    auto mc = columns;
    auto nc = rows;
    blocking_sizes<value_t>(kc, mc, nc, 1);
    mc = std::min<linalg_int>(columns, mc);
    nc = std::min<linalg_int>(rows, nc);
    detail::workspace_arena arena;
    arena.next<value_t>(static_cast<size_t>(mc) * static_cast<size_t>(kc));
    arena.next<value_t>(static_cast<size_t>(kc) * static_cast<size_t>(nc));
    return arena.total_size();
#endif
}

// c <- beta * c over the rows x columns row-major view of c. As in BLAS ?gemm,
// beta == 0 overwrites c rather than scaling it, so NaN/Inf left in an
// uninitialized output cannot leak into the result, and beta == 1 is a no-op.
template <typename value_t>
void scale_output(value_t* c, linalg_int rows, linalg_int columns, linalg_int ldc, value_t beta)
{
    if (beta == value_t(1))
    {
        return;
    }
    for (linalg_int i = 0; i < rows; ++i)
    {
        value_t* c_i = c + i * ldc;
        if (beta == value_t(0))
        {
            std::fill_n(c_i, columns, value_t(0));
        }
        else
        {
            for (linalg_int j = 0; j < columns; ++j)
            {
                c_i[j] *= beta;
            }
        }
    }
}

// c = alpha * op(a) * op(b) + beta * c. Inputs and output occupy distinct
// caller-owned buffers.
//
// Like Eigen's general_matrix_matrix_product, the kernels below only ever
// accumulate (c += alpha * product), so beta is applied up front by
// scale_output. Also as in Eigen, packing copies a and b verbatim and alpha
// is applied in the micro-kernel's final store, so each result coefficient
// is rounded as c + alpha * sum(a * b), matching Eigen's GEBP.
template <typename value_t, bool transpose_a, bool transpose_b>
void matrix_multiplication_seq(  // NOLINT
    linalg_int rows,
    linalg_int columns,
    linalg_int depth,
    value_t    alpha,
    value_t const* __restrict a,
    linalg_int lda,
    value_t const* __restrict b,
    linalg_int ldb,
    value_t    beta,
    value_t*   c,
    linalg_int ldc,
    void*      workspace,
    size_t     workspace_size)
{
#if !LINALG_HAS_VECTORIZATION
    (void)workspace;
    (void)workspace_size;
#endif
#if LINALG_HAS_VECTORIZATION
    if (rows + columns + depth > 20)
    {
        // Validate the workspace before c is touched, so a failed check
        // leaves the caller's output unchanged.
        LINALG_CHECK(workspace_size >= matmul_scalar_workspace_size<value_t>(rows, columns, depth),
            "multiplication: workspace_size too small");
        scale_output(c, rows, columns, ldc, beta);

        // Compute C^T = op(B)^T * op(A)^T directly in row-major C's
        // storage. The packed kernel writes column-major, so swapping the
        // operands avoids a full output transpose and rectangular scratch.
        std::swap(rows, columns);
        const auto* lhs       = b;
        const auto* rhs       = a;
        const auto  lhs_ld    = ldb;
        const auto  rhs_ld    = lda;
        const auto  result_ld = ldc;

        auto       kc       = depth;
        auto       mc       = rows;
        auto       nc       = columns;
        const auto l1_cache = blocking_sizes<value_t>(kc, mc, nc, 1);

        mc = std::min<linalg_int>(rows, mc);     // cache block size along the M direction
        nc = std::min<linalg_int>(columns, nc);  // cache block size along the N direction

        const size_t count_a = static_cast<size_t>(mc) * static_cast<size_t>(kc);
        const size_t count_b = static_cast<size_t>(kc) * static_cast<size_t>(nc);

        detail::workspace_arena arena(workspace, workspace_size);
        value_t*                block_A = arena.next<value_t>(count_a);
        value_t*                block_B = arena.next<value_t>(count_b);
        value_t*                result  = c;

        const bool pack_rhs_once = mc != rows && kc == depth && nc == columns;

        // For each horizontal panel of the rhs, and corresponding panel of the lhs...
        for (linalg_int i = 0; i < rows; i += mc)
        {
            const linalg_int actual_mc = std::min<linalg_int>(i + mc, rows) - i;

            for (linalg_int k = 0; k < depth; k += kc)
            {
                const linalg_int actual_kc = std::min<linalg_int>(k + kc, depth) - k;

                // OK, here we have selected one horizontal panel of rhs and one vertical panel
                // of lhs.
                // => Pack lhs's panel into a sequential chunk of memory (L2/L3 caching)
                // Note that this panel will be read as many times as the number of blocks in
                // the rhs's horizontal panel which is, in practice, a very low number.
                pack_lhs<value_t,
                    gemm_traits<value_t>::mr,
                    gemm_traits<value_t>::LhsProgress,
                    !transpose_b>(block_A,
                    &element<value_t, !transpose_b>(lhs, i, k, lhs_ld),
                    lhs_ld,
                    actual_kc,
                    actual_mc);

                // For each kc x nc block of the rhs's horizontal panel...
                for (linalg_int j = 0; j < columns; j += nc)
                {
                    const linalg_int actual_nc = std::min<linalg_int>(j + nc, columns) - j;

                    // We pack the rhs's block into a sequential chunk of memory (L2 caching)
                    // Note that this block will be read a very high number of times, which is
                    // equal to the number of micro horizontal panel of the large rhs's panel
                    // (e.g., rows/12 times).
                    if ((!pack_rhs_once) || i == 0)
                    {
                        pack_rhs<value_t,
                            gemm_traits<value_t>::nr,
                            scalars::simd<value_t>::size,
                            !transpose_a,
                            false>(block_B,
                            &element<value_t, !transpose_a>(rhs, k, j, rhs_ld),
                            rhs_ld,
                            actual_kc,
                            actual_nc);
                    }

                    // Everything is packed, we can now call the panel * block kernel:
                    gemm<value_t, gemm_traits<value_t>::mr, gemm_traits<value_t>::nr>(
                        &element<value_t>(result, i, j, result_ld),
                        block_A,
                        block_B,
                        result_ld,
                        actual_mc,
                        actual_kc,
                        actual_nc,
                        alpha,
                        l1_cache);
                }
            }
        }
    }
    else
#endif
    {
        using size_type = linalg_int;
        // c_i/a_i/b_j/b_k/a_k below are all safe to mark __restrict
        // relative to each other: this scalar fallback (unlike the blocked
        // GEBP path above) never aliases c with anything else, and a/b/c
        // are three distinct caller-owned buffers per multiplication.h.
        scale_output(c, rows, columns, ldc, beta);
        if constexpr (!transpose_a && !transpose_b)
        {
            for (size_type i = 0; i < rows; ++i)
            {
                auto* __restrict c_i = c + i * ldc;
                auto* __restrict a_i = a + i * lda;

                for (size_type k = 0; k < depth; ++k)
                {
                    auto* __restrict b_k = b + k * ldb;
                    const auto scale_ik  = alpha * a_i[k];
                    for (size_type j = 0; j < columns; ++j)
                    {
                        c_i[j] += scale_ik * b_k[j];
                    }
                }
            }
            return;
        }
        else if constexpr (transpose_a && !transpose_b)
        {
            for (size_type k = 0; k < depth; ++k)
            {
                auto* __restrict b_k = b + k * ldb;
                auto* __restrict a_k = a + k * lda;
                for (size_type i = 0; i < rows; ++i)
                {
                    const auto scale_ki  = alpha * a_k[i];
                    auto* __restrict c_i = c + i * ldc;
                    for (size_type j = 0; j < columns; ++j)
                    {
                        c_i[j] += scale_ki * b_k[j];
                    }
                }
            }
            return;
        }
        else if constexpr (!transpose_a && transpose_b)
        {
            // Row i of a is fixed for the whole j loop below, so it's
            // hoisted out of it instead of being recomputed from i * lda on
            // every j.
            for (size_type i = 0; i < rows; ++i)
            {
                auto* const __restrict c_i       = c + i * ldc;
                const auto* const __restrict a_i = a + i * lda;
                for (size_type j = 0; j < columns; ++j)
                {
                    const auto* const __restrict b_j = b + j * ldb;
                    value_t c0                       = 0;
                    for (size_type k = 0; k < depth; ++k)
                    {
                        c0 += a_i[k] * b_j[k];
                    }
                    c_i[j] += alpha * c0;
                }
            }
            return;
        }
        else
        {
            // Row j of b is fixed for the whole k loop below, so it's
            // hoisted out of it instead of being recomputed from j * ldb on
            // every k. a[k * lda + i] (column i of a) stays a per-element
            // strided read: with both operands transposed, one of the two
            // is necessarily non-contiguous here regardless of loop order,
            // and this fallback (small/non-blocked matrices only -- see the
            // blocked GEBP kernel above for the real hot path) isn't worth
            // restructuring further for it.
            for (size_type i = 0; i < rows; ++i)
            {
                for (size_type j = 0; j < columns; ++j)
                {
                    const auto* const __restrict b_j = b + j * ldb;
                    value_t c0                       = 0;
                    for (size_type k = 0; k < depth; ++k)
                    {
                        c0 += a[k * lda + i] * b_j[k];
                    }
                    c[i * ldc + j] += alpha * c0;
                }
            }
            return;
        }
    }
}

template <typename value_t>
void native_gemm(bool transpose_a,
    bool              transpose_b,
    linalg_int        rows,
    linalg_int        columns,
    linalg_int        depth,
    value_t           alpha,
    value_t const*    a,
    linalg_int        lda,
    value_t const*    b,
    linalg_int        ldb,
    value_t           beta,
    value_t*          c,
    linalg_int        ldc,
    void*             workspace,
    size_t            workspace_size)
{
    check_matmul_inputs(a, b, c, rows, columns, depth, lda, ldb, ldc);
    if (alpha == value_t(0))
    {
        // BLAS quick return: the product contributes nothing, so a and b
        // are not read and c is only scaled.
        scale_output(c, rows, columns, ldc, beta);
        return;
    }
    if (transpose_a)
    {
        if (transpose_b)
        {
            matrix_multiplication_seq<value_t, true, true>(rows,
                columns,
                depth,
                alpha,
                a,
                lda,
                b,
                ldb,
                beta,
                c,
                ldc,
                workspace,
                workspace_size);
        }
        else
        {
            matrix_multiplication_seq<value_t, true, false>(rows,
                columns,
                depth,
                alpha,
                a,
                lda,
                b,
                ldb,
                beta,
                c,
                ldc,
                workspace,
                workspace_size);
        }
    }
    else
    {
        if (transpose_b)
        {
            matrix_multiplication_seq<value_t, false, true>(rows,
                columns,
                depth,
                alpha,
                a,
                lda,
                b,
                ldb,
                beta,
                c,
                ldc,
                workspace,
                workspace_size);
        }
        else
        {
            matrix_multiplication_seq<value_t, false, false>(rows,
                columns,
                depth,
                alpha,
                a,
                lda,
                b,
                ldb,
                beta,
                c,
                ldc,
                workspace,
                workspace_size);
        }
    }
}
}  // namespace
// C(i,j) = C[i*ldc + j] with j in [0, columns) and i in [0, rows)
template <>
void multiplication<float, linalg_backend::NATIVE>::apply(bool transpose_a,
    bool                                                       transpose_b,
    linalg_int                                                 rows,
    linalg_int                                                 columns,
    linalg_int                                                 depth,
    float                                                      alpha,
    float const*                                               a,
    linalg_int                                                 lda,
    float const*                                               b,
    linalg_int                                                 ldb,
    float                                                      beta,
    float*                                                     c,
    linalg_int                                                 ldc,
    void*                                                      workspace,
    size_t                                                     workspace_size,
    void* /*stream*/)
{
    LINALG_SCOPE("multiplication/native<float>");
    native_gemm(transpose_a,
        transpose_b,
        rows,
        columns,
        depth,
        alpha,
        a,
        lda,
        b,
        ldb,
        beta,
        c,
        ldc,
        workspace,
        workspace_size);
}

template <>
void multiplication<double, linalg_backend::NATIVE>::apply(bool transpose_a,
    bool                                                        transpose_b,
    linalg_int                                                  rows,
    linalg_int                                                  columns,
    linalg_int                                                  depth,
    double                                                      alpha,
    double const*                                               a,
    linalg_int                                                  lda,
    double const*                                               b,
    linalg_int                                                  ldb,
    double                                                      beta,
    double*                                                     c,
    linalg_int                                                  ldc,
    void*                                                       workspace,
    size_t                                                      workspace_size,
    void* /*stream*/)
{
    LINALG_SCOPE("multiplication/native<double>");
    native_gemm(transpose_a,
        transpose_b,
        rows,
        columns,
        depth,
        alpha,
        a,
        lda,
        b,
        ldb,
        beta,
        c,
        ldc,
        workspace,
        workspace_size);
}

template <>
size_t multiplication<float, linalg_backend::NATIVE>::workspace_size(
    linalg_int rows, linalg_int columns, linalg_int depth)
{
    return matmul_scalar_workspace_size<float>(rows, columns, depth);
}

template <>
size_t multiplication<double, linalg_backend::NATIVE>::workspace_size(
    linalg_int rows, linalg_int columns, linalg_int depth)
{
    return matmul_scalar_workspace_size<double>(rows, columns, depth);
}

}  // namespace linalg
#if defined(_MSC_VER) && !LINALG_HAS_WIN32_WARNINGS
#pragma warning(pop)
#endif  // _MSC_VER
