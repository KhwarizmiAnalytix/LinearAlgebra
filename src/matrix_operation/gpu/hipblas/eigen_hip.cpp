// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#if LINALG_HAS_ROCBLAS

#include <hip/hip_runtime_api.h>
#include <hipsolver/hipsolver.h>

#include "include/common/hip_handle.h"
#include "include/common/hip_workspace.h"
#include "include/common/linalg_checks.h"
#include "include/common/linalg_profiler.h"
#include "include/common/narrow.h"
#include "include/matrix_operation/eigen.h"

// Only symmetric_eigen_backend has a GPU implementation; there is no
// hipSOLVER geev-equivalent for general (non-symmetric) matrices.
namespace linalg
{
namespace
{

template <typename T> struct symmetric_eigen_layout
{
    T*   workspace;
    T*   transpose_scratch;
    int* dev_info;
};

// hipsolverDn*syevd is already in-place on its A argument (like the CPU
// ssyevd/dsyevd it mirrors), so no separate copy of eigenvectors is needed
// before calling it. Scratch buffers: hipSOLVER's own syevd workspace, the
// transpose scratch detail::transpose_device needs for the post-syevd
// eigenvector transpose (also in-place on eigenvectors), and a device slot
// for syevd's info status (read back to host to form the bool return).
template <typename T>
symmetric_eigen_layout<T> symmetric_eigen_plan(detail::workspace_arena& arena, int n, int lwork)
{
    symmetric_eigen_layout<T> p;
    p.workspace         = arena.next<T>(static_cast<size_t>(lwork));
    p.transpose_scratch = arena.next<T>(static_cast<size_t>(n) * static_cast<size_t>(n));
    p.dev_info          = arena.next<int>(1);
    return p;
}

template <typename T, typename BufSizeFn>
size_t sym_eigen_workspace_size_impl(BufSizeFn buffer_size, linalg_int n)
{
    LINALG_CHECK(n > 0, "symmetric_eigenvalue_decomposition_workspace_size: n must be positive");
    const auto nn     = detail::checked_narrow<int>(n);
    auto       handle = detail::hipsolver_handle_for_current_device();
    const auto fill   = HIPBLAS_FILL_MODE_UPPER;
    int        lwork  = 0;
    LINALG_CHECK(buffer_size(handle,
                     HIPSOLVER_EIG_MODE_VECTOR,
                     fill,
                     nn,
                     static_cast<T*>(nullptr),
                     nn,
                     static_cast<T*>(nullptr),
                     &lwork) == HIPSOLVER_STATUS_SUCCESS,
        "hipsolverDn*syevd_bufferSize failed");
    detail::workspace_arena arena;
    symmetric_eigen_plan<T>(arena, nn, lwork);
    return arena.total_size();
}

// See svd_decomposition_hip.cpp's RESTRICTION note: every caller-visible
// buffer here is required to be tightly packed row-major.
template <typename T, typename BufSizeFn, typename SyevdFn>
bool sym_eigen_impl(BufSizeFn buffer_size,
    SyevdFn                   syevd,
    T*                        eigenvectors,
    linalg_int                n,
    linalg_int                lda,
    T*                        eigenvalues,
    linalg_int                ldv,
    void*                     workspace,
    size_t                    workspace_size,
    void*                     stream)
{
    const auto stream_t = static_cast<hipStream_t>(stream);
    LINALG_CHECK(eigenvectors != nullptr && eigenvalues != nullptr,
        "symmetric_eigenvalue_decomposition: eigenvalues and eigenvectors must not be null");
    LINALG_CHECK(n > 0, "symmetric_eigenvalue_decomposition: n must be positive");
    LINALG_CHECK(!(lda != n) && !(ldv != n),
        "symmetric_eigenvalue_decomposition requires tightly packed lda/ldv (both == n)");

    const auto nn     = detail::checked_narrow<int>(n);
    auto       handle = detail::hipsolver_handle_for_current_device();
    detail::set_hipsolver_stream(handle, stream_t);
    // Symmetric matrix: A == A^T, so (unlike qr/svd) no transpose is needed
    // on input — a row-major-LOWER-supplied matrix and a
    // column-major-UPPER-read of the same bytes describe the identical
    // symmetric matrix. The fill mode passed to hipSOLVER is always UPPER.
    const auto fill = HIPBLAS_FILL_MODE_UPPER;

    int lwork = 0;
    if (buffer_size(
            handle, HIPSOLVER_EIG_MODE_VECTOR, fill, nn, eigenvectors, nn, eigenvalues, &lwork) !=
        HIPSOLVER_STATUS_SUCCESS)
    {
        LINALG_THROW("hipsolverDn*syevd_bufferSize failed");
    }

    LINALG_CHECK(workspace_size >= sym_eigen_workspace_size_impl<T>(buffer_size, n),
        "symmetric_eigenvalue_decomposition: workspace_size too small");
    detail::workspace_arena arena(workspace, workspace_size);
    const auto              bufs = symmetric_eigen_plan<T>(arena, nn, lwork);

    LINALG_CHECK(!(syevd(handle,
                       HIPSOLVER_EIG_MODE_VECTOR,
                       fill,
                       nn,
                       eigenvectors,
                       nn,
                       eigenvalues,
                       bufs.workspace,
                       lwork,
                       bufs.dev_info) != HIPSOLVER_STATUS_SUCCESS),
        "hipsolverDn*syevd failed");

    // eigenvectors now holds the eigenvectors column-major (n x n); the CPU
    // convention wants them row-major, one eigenvector per column.
    detail::transpose_device(static_cast<linalg_long>(n),
        static_cast<linalg_long>(n),
        eigenvectors,
        bufs.transpose_scratch,
        stream_t);

    int host_info = 0;
    LINALG_CHECK(
        hipMemcpyAsync(&host_info, bufs.dev_info, sizeof(int), hipMemcpyDeviceToHost, stream_t) ==
            hipSuccess,
        "symmetric_eigenvalue_decomposition: info copy failed");
    LINALG_CHECK(hipStreamSynchronize(stream_t) == hipSuccess,
        "symmetric_eigenvalue_decomposition: stream sync failed");
    return host_info == 0;
}

template <typename T> size_t sym_eigen_ws_size(linalg_int n);

template <> size_t sym_eigen_ws_size<float>(linalg_int n)
{
    const auto base = sym_eigen_workspace_size_impl<float>(hipsolverDnSsyevd_bufferSize, n);
    return base;
}

template <> size_t sym_eigen_ws_size<double>(linalg_int n)
{
    const auto base = sym_eigen_workspace_size_impl<double>(hipsolverDnDsyevd_bufferSize, n);
    return base;
}

}  // namespace

template <>
bool symmetric_eigen_backend<float, linalg_backend::HIP>::apply(float* eigenvectors,
    linalg_int                                                         n,
    linalg_int                                                         lda,
    float*                                                             eigenvalues,
    linalg_int                                                         ldv,
    void*                                                              workspace,
    size_t                                                             workspace_size,
    void*                                                              stream)
{
    LINALG_SCOPE("symmetric_eigen/hip<float>");
    return sym_eigen_impl(hipsolverDnSsyevd_bufferSize,
        hipsolverDnSsyevd,
        eigenvectors,
        n,
        lda,
        eigenvalues,
        ldv,
        workspace,
        workspace_size,
        stream);
}

template <>
bool symmetric_eigen_backend<double, linalg_backend::HIP>::apply(double* eigenvectors,
    linalg_int                                                           n,
    linalg_int                                                           lda,
    double*                                                              eigenvalues,
    linalg_int                                                           ldv,
    void*                                                                workspace,
    size_t                                                               workspace_size,
    void*                                                                stream)
{
    LINALG_SCOPE("symmetric_eigen/hip<double>");
    return sym_eigen_impl(hipsolverDnDsyevd_bufferSize,
        hipsolverDnDsyevd,
        eigenvectors,
        n,
        lda,
        eigenvalues,
        ldv,
        workspace,
        workspace_size,
        stream);
}

template <> size_t symmetric_eigen_backend<float, linalg_backend::HIP>::workspace_size(linalg_int n)
{
    return sym_eigen_ws_size<float>(n);
}

template <>
size_t symmetric_eigen_backend<double, linalg_backend::HIP>::workspace_size(linalg_int n)
{
    return sym_eigen_ws_size<double>(n);
}

}  // namespace linalg

#endif  // LINALG_HAS_ROCBLAS
