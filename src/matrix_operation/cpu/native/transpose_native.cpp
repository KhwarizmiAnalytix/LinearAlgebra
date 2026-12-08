// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#include "include/matrix_operation/transpose.h"

#include "include/common/linalg_checks.h"

#include "include/common/workspace_arena.h"

#include <algorithm>

#include "include/common/linalg_profiler.h"

namespace linalg
{

// Validate inputs for the native transpose specializations below.
static void check_transpose_inputs(const void* m, linalg_long rows, linalg_long columns)
{
    LINALG_CHECK(m != nullptr, "transpose::apply: m must not be null");
    LINALG_CHECK(rows != 0 && columns != 0, "transpose::apply: rows and columns must be positive");
}

// Only the native specializations are defined here. The mkl and blas_lapacke
// specializations live in mkl/matrix_transpose_mkl.cpp and
// blas/matrix_transpose_blas.cpp, which the build compiles only when
// LINALG_ENABLE_MKL / LINALG_ENABLE_BLAS is on.

namespace
{

// `visited` is a caller-owned byte-per-element flag buffer (one byte, not a
// packed bit, for the simplest arena-compatible representation), carved
// from `workspace`; it is not initialized by the caller, so it must be
// zeroed here before use.
template <class RandomIterator>
void transpose_cycles(RandomIterator first, RandomIterator last, int m, unsigned char* visited)
{
    const int mn1 = (last - first - 1);
    const int n   = (last - first) / m;
    std::fill(visited, visited + (last - first), static_cast<unsigned char>(0));
    RandomIterator cycle = first;
    while (++cycle != last)
    {
        if (visited[cycle - first])
        {
            continue;
        }
        int a = cycle - first;
        do
        {
            a = a == mn1 ? mn1 : (n * a) % mn1;
            std::swap(*(first + a), *cycle);
            visited[a] = 1;
        } while ((first + a) != cycle);
    }
}

size_t transpose_scalar_workspace_size_impl(linalg_long rows, linalg_long columns)
{
    if (rows == columns)
    {
        return 0;
    }
    detail::workspace_arena arena;
    arena.next<unsigned char>(static_cast<size_t>(rows) * static_cast<size_t>(columns));
    return arena.total_size();
}

template <typename T>
void transpose_scalar_impl(
    linalg_long rows, linalg_long columns, T* m, void* workspace, size_t workspace_size)
{
    LINALG_CHECK(workspace_size >= transpose_scalar_workspace_size_impl(rows, columns),
        "transpose: workspace_size too small");
    if (rows == columns)
    {
        constexpr linalg_long tile = 32;
        for (linalg_long first = 0; first < rows; first += tile)
        {
            const auto end = std::min(rows, first + tile);
            for (linalg_long second = first; second < rows; second += tile)
            {
                const auto column_end = std::min(rows, second + tile);
                for (linalg_long i = first; i < end; ++i)
                {
                    for (linalg_long j = std::max(second, i + 1); j < column_end; ++j)
                    {
                        std::swap(m[i * rows + j], m[j * rows + i]);
                    }
                }
            }
        }
        return;
    }
    detail::workspace_arena arena(workspace, workspace_size);
    auto*                   visited =
        arena.next<unsigned char>(static_cast<size_t>(rows) * static_cast<size_t>(columns));
    transpose_cycles<T*>(m, m + rows * columns, static_cast<linalg_int>(columns), visited);
}

}  // namespace

template <>
void transpose<float, linalg_backend::NATIVE>::apply(linalg_long rows,
    linalg_long                                                  columns,
    float*                                                       m,
    void*                                                        workspace,
    size_t                                                       workspace_size,
    void* /*stream*/)
{
    LINALG_SCOPE("transpose/native<float>");
    check_transpose_inputs(m, rows, columns);
    transpose_scalar_impl(rows, columns, m, workspace, workspace_size);
}

template <>
void transpose<double, linalg_backend::NATIVE>::apply(linalg_long rows,
    linalg_long                                                   columns,
    double*                                                       m,
    void*                                                         workspace,
    size_t                                                        workspace_size,
    void* /*stream*/)
{
    LINALG_SCOPE("transpose/native<double>");
    check_transpose_inputs(m, rows, columns);
    transpose_scalar_impl(rows, columns, m, workspace, workspace_size);
}

template <>
size_t transpose<float, linalg_backend::NATIVE>::workspace_size(
    linalg_long rows, linalg_long columns)
{
    return transpose_scalar_workspace_size_impl(rows, columns);
}

template <>
size_t transpose<double, linalg_backend::NATIVE>::workspace_size(
    linalg_long rows, linalg_long columns)
{
    return transpose_scalar_workspace_size_impl(rows, columns);
}
}  // namespace linalg
