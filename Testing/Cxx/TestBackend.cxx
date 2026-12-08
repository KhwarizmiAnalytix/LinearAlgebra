// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#include <type_traits>

#include "include/common/backend.h"
#include "gtest/gtest.h"

namespace
{
using linalg::linalg_backend;

template <linalg_backend Backend>
using backend_constant = std::integral_constant<linalg_backend, Backend>;

TEST(Backend, EnumeratorValuesAreStable)
{
    EXPECT_EQ(static_cast<int>(linalg_backend::NATIVE), 0);
    EXPECT_EQ(static_cast<int>(linalg_backend::BLAS_LAPACKE), 1);
    EXPECT_EQ(static_cast<int>(linalg_backend::MKL), 2);
    EXPECT_EQ(static_cast<int>(linalg_backend::CUDA), 3);
    EXPECT_EQ(static_cast<int>(linalg_backend::HIP), 4);
    EXPECT_EQ(static_cast<int>(linalg_backend::METAL), 5);
}
}  // namespace
