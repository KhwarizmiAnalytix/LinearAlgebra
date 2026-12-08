// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#include "include/matrix_operation/norm.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "include/common/linalg_checks.h"
#include "include/common/workspace_arena.h"
#include "include/matrix_operation/svd_decomposition.h"

#include "include/common/linalg_profiler.h"

namespace linalg
{

// Independent partial sums let the compiler vectorize reductions while
// preserving the public row-stride contract. No relaxed floating-point flags
// are needed; sixteen lanes also hide the dependency latency of a single sum.
template <typename T, bool Squared> T norm_row_sum(const T* row, linalg_long count)
{
    constexpr linalg_long lanes       = 16;
    T                     sums[lanes] = {};
    linalg_long           j           = 0;
    for (; j + lanes <= count; j += lanes)
    {
        for (linalg_long lane = 0; lane < lanes; ++lane)
        {
            const T value = row[j + lane];
            if constexpr (Squared)
            {
                sums[lane] += value * value;
            }
            else
            {
                sums[lane] += std::fabs(value);
            }
        }
    }
    T sum = T(0);
    for (; j < count; ++j)
    {
        if constexpr (Squared)
        {
            sum += row[j] * row[j];
        }
        else
        {
            sum += std::fabs(row[j]);
        }
    }
    sum = std::accumulate(std::begin(sums), std::end(sums), sum);
    return sum;
}

template <typename T>
T norm_frobenius(const T* A, linalg_long rows, linalg_long columns, linalg_long lda)
{
    T sum = T(0);
    for (linalg_long i = 0; i < rows; ++i)
    {
        sum += norm_row_sum<T, true>(A + i * lda, columns);
    }
    return std::sqrt(sum);
}

template <typename T> T norm_one(const T* A, linalg_long rows, linalg_long columns, linalg_long lda)
{
    // Traverse short contiguous row segments instead of a full strided column
    // at a time. Each column keeps its original top-to-bottom summation order.
    constexpr linalg_long lanes = 16;
    T                     best  = T(0);
    for (linalg_long first = 0; first < columns; first += lanes)
    {
        const auto count       = std::min(lanes, columns - first);
        T          sums[lanes] = {};
        for (linalg_long i = 0; i < rows; ++i)
        {
            for (linalg_long j = 0; j < count; ++j)
            {
                sums[j] += std::fabs(A[i * lda + first + j]);
            }
        }
        for (linalg_long j = 0; j < count; ++j)
        {
            best = std::max(best, sums[j]);
        }
    }
    return best;
}

template <typename T>
T norm_infinity(const T* A, linalg_long rows, linalg_long columns, linalg_long lda)
{
    T best = T(0);
    for (linalg_long i = 0; i < rows; ++i)
    {
        best = std::max(best, norm_row_sum<T, false>(A + i * lda, columns));
    }
    return best;
}

template <typename T> struct norm_two_layout
{
    T*             A_copy;
    T*             U;
    T*             VT;
    T*             S;
    unsigned char* svd_workspace;
};

template <typename T>
norm_two_layout<T> norm_two_plan(detail::workspace_arena& arena,
    linalg_long                                           rows,
    linalg_long                                           columns,
    size_t                                                svd_workspace_bytes)
{
    const auto         k = std::min(rows, columns);
    norm_two_layout<T> p;
    p.A_copy        = arena.next<T>(static_cast<size_t>(rows) * static_cast<size_t>(columns));
    p.U             = arena.next<T>(static_cast<size_t>(rows) * static_cast<size_t>(k));
    p.VT            = arena.next<T>(static_cast<size_t>(k) * static_cast<size_t>(columns));
    p.S             = arena.next<T>(static_cast<size_t>(k));
    p.svd_workspace = arena.next<unsigned char>(svd_workspace_bytes);
    return p;
}

template <typename T, linalg_backend Backend>
size_t norm_two_workspace_size_impl(linalg_long rows, linalg_long columns)
{
    const auto svd_bytes = linalg::svd_decomposition<T, Backend>::workspace_size(rows, columns);
    detail::workspace_arena arena;
    norm_two_plan<T>(arena, rows, columns, svd_bytes);
    return arena.total_size();
}

template <typename T, linalg_backend Backend>
T norm_two(const T* A,
    linalg_long     rows,
    linalg_long     columns,
    linalg_long     lda,
    void*           workspace,
    size_t          workspace_size)
{
    const linalg_long k  = std::min(rows, columns);
    const auto svd_bytes = linalg::svd_decomposition<T, Backend>::workspace_size(rows, columns);

    const size_t needed = norm_two_workspace_size_impl<T, Backend>(rows, columns);
    LINALG_CHECK(workspace_size >= needed, "norm: workspace_size too small");
    detail::workspace_arena arena(workspace, workspace_size);
    const auto              bufs = norm_two_plan<T>(arena, rows, columns, svd_bytes);

    for (linalg_long i = 0; i < rows; ++i)
    {
        std::memcpy(
            bufs.A_copy + i * columns, A + i * lda, static_cast<size_t>(columns) * sizeof(T));
    }

    linalg::svd_decomposition<T, Backend>::apply(rows,
        columns,
        bufs.A_copy,
        columns,
        bufs.S,
        bufs.U,
        k,
        bufs.VT,
        columns,
        bufs.svd_workspace,
        svd_bytes);

    T best = T(0);
    for (linalg_long i = 0; i < k; ++i)
    {
        best = std::max(best, std::fabs(bufs.S[i]));
    }
    return best;
}

template <typename T, linalg_backend Backend>
size_t matrix_norm_workspace_size_impl(linalg_long rows, linalg_long columns, norm_type type)
{
    switch (type)
    {
    case norm_type::TWO:
        return norm_two_workspace_size_impl<T, Backend>(rows, columns);
    default:
        return 0;
    }
}

template <typename T, linalg_backend Backend>
T matrix_norm_impl(const T* A,
    linalg_long             rows,
    linalg_long             columns,
    linalg_long             lda,
    norm_type               type,
    void*                   workspace,
    size_t                  workspace_size)
{
    switch (type)
    {
    case norm_type::FROBENIUS:
        return norm_frobenius(A, rows, columns, lda);
    case norm_type::ONE:
        return norm_one(A, rows, columns, lda);
    case norm_type::INFINITY_NORM:
        return norm_infinity(A, rows, columns, lda);
    case norm_type::TWO:
        return norm_two<T, Backend>(A, rows, columns, lda, workspace, workspace_size);
    default:
        LINALG_THROW("unsupported norm_type", static_cast<linalg_int>(type));
    }
}

template <>
float norm<float, linalg_backend::NATIVE>::apply(const float* A,
    linalg_long                                               rows,
    linalg_long                                               columns,
    linalg_long                                               lda,
    norm_type                                                 type,
    void*                                                     workspace,
    size_t                                                    workspace_size,
    void* /*stream*/)
{
    LINALG_SCOPE("norm/native<float>");
    LINALG_CHECK(A != nullptr, "norm::apply: A must not be null");
    LINALG_CHECK(
        rows != 0 && columns != 0 && lda != 0, "norm::apply: rows/columns/lda must be positive");
    return matrix_norm_impl<float, linalg_backend::NATIVE>(
        A, rows, columns, lda, type, workspace, workspace_size);
}

template <>
double norm<double, linalg_backend::NATIVE>::apply(const double* A,
    linalg_long                                                  rows,
    linalg_long                                                  columns,
    linalg_long                                                  lda,
    norm_type                                                    type,
    void*                                                        workspace,
    size_t                                                       workspace_size,
    void* /*stream*/)
{
    LINALG_SCOPE("norm/native<double>");
    LINALG_CHECK(A != nullptr, "norm::apply: A must not be null");
    LINALG_CHECK(
        rows != 0 && columns != 0 && lda != 0, "norm::apply: rows/columns/lda must be positive");
    return matrix_norm_impl<double, linalg_backend::NATIVE>(
        A, rows, columns, lda, type, workspace, workspace_size);
}

template <>
size_t norm<float, linalg_backend::NATIVE>::workspace_size(
    linalg_long rows, linalg_long columns, norm_type type)
{
    return matrix_norm_workspace_size_impl<float, linalg_backend::NATIVE>(rows, columns, type);
}

template <>
size_t norm<double, linalg_backend::NATIVE>::workspace_size(
    linalg_long rows, linalg_long columns, norm_type type)
{
    return matrix_norm_workspace_size_impl<double, linalg_backend::NATIVE>(rows, columns, type);
}

#if LINALG_HAS_BLAS && LINALG_HAS_LAPACKE

template <>
float norm<float, linalg_backend::BLAS_LAPACKE>::apply(const float* A,
    linalg_long                                                     rows,
    linalg_long                                                     columns,
    linalg_long                                                     lda,
    norm_type                                                       type,
    void*                                                           workspace,
    size_t                                                          workspace_size,
    void* /*stream*/)
{
    LINALG_SCOPE("norm/blas_lapacke<float>");
    LINALG_CHECK(A != nullptr, "norm::apply: A must not be null");
    LINALG_CHECK(
        rows != 0 && columns != 0 && lda != 0, "norm::apply: rows/columns/lda must be positive");
    return matrix_norm_impl<float, linalg_backend::BLAS_LAPACKE>(
        A, rows, columns, lda, type, workspace, workspace_size);
}

template <>
double norm<double, linalg_backend::BLAS_LAPACKE>::apply(const double* A,
    linalg_long                                                        rows,
    linalg_long                                                        columns,
    linalg_long                                                        lda,
    norm_type                                                          type,
    void*                                                              workspace,
    size_t                                                             workspace_size,
    void* /*stream*/)
{
    LINALG_SCOPE("norm/blas_lapacke<double>");
    LINALG_CHECK(A != nullptr, "norm::apply: A must not be null");
    LINALG_CHECK(
        rows != 0 && columns != 0 && lda != 0, "norm::apply: rows/columns/lda must be positive");
    return matrix_norm_impl<double, linalg_backend::BLAS_LAPACKE>(
        A, rows, columns, lda, type, workspace, workspace_size);
}

template <>
size_t norm<float, linalg_backend::BLAS_LAPACKE>::workspace_size(
    linalg_long rows, linalg_long columns, norm_type type)
{
    return matrix_norm_workspace_size_impl<float, linalg_backend::BLAS_LAPACKE>(
        rows, columns, type);
}

template <>
size_t norm<double, linalg_backend::BLAS_LAPACKE>::workspace_size(
    linalg_long rows, linalg_long columns, norm_type type)
{
    return matrix_norm_workspace_size_impl<double, linalg_backend::BLAS_LAPACKE>(
        rows, columns, type);
}

#endif  // LINALG_HAS_BLAS && LINALG_HAS_LAPACKE

#if LINALG_HAS_MKL

template <>
float norm<float, linalg_backend::MKL>::apply(const float* A,
    linalg_long                                            rows,
    linalg_long                                            columns,
    linalg_long                                            lda,
    norm_type                                              type,
    void*                                                  workspace,
    size_t                                                 workspace_size,
    void* /*stream*/)
{
    LINALG_SCOPE("norm/mkl<float>");
    LINALG_CHECK(A != nullptr, "norm::apply: A must not be null");
    LINALG_CHECK(
        rows != 0 && columns != 0 && lda != 0, "norm::apply: rows/columns/lda must be positive");
    return matrix_norm_impl<float, linalg_backend::MKL>(
        A, rows, columns, lda, type, workspace, workspace_size);
}

template <>
double norm<double, linalg_backend::MKL>::apply(const double* A,
    linalg_long                                               rows,
    linalg_long                                               columns,
    linalg_long                                               lda,
    norm_type                                                 type,
    void*                                                     workspace,
    size_t                                                    workspace_size,
    void* /*stream*/)
{
    LINALG_SCOPE("norm/mkl<double>");
    LINALG_CHECK(A != nullptr, "norm::apply: A must not be null");
    LINALG_CHECK(
        rows != 0 && columns != 0 && lda != 0, "norm::apply: rows/columns/lda must be positive");
    return matrix_norm_impl<double, linalg_backend::MKL>(
        A, rows, columns, lda, type, workspace, workspace_size);
}

template <>
size_t norm<float, linalg_backend::MKL>::workspace_size(
    linalg_long rows, linalg_long columns, norm_type type)
{
    return matrix_norm_workspace_size_impl<float, linalg_backend::MKL>(rows, columns, type);
}

template <>
size_t norm<double, linalg_backend::MKL>::workspace_size(
    linalg_long rows, linalg_long columns, norm_type type)
{
    return matrix_norm_workspace_size_impl<double, linalg_backend::MKL>(rows, columns, type);
}

#endif  // LINALG_HAS_MKL

}  // namespace linalg
