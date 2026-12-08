# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

# Test the C++20 baseline with bundled dependencies and the portable scalar ISA.
set(CMAKE_BUILD_TYPE Release CACHE STRING "")
set(LINALG_CXX_STANDARD 20 CACHE STRING "")
set(LOGGING_CXX_STANDARD 20 CACHE STRING "")
set(LINALG_CPU_BACKEND no CACHE STRING "")
set(LINALG_ENABLE_TESTING ON CACHE BOOL "")
set(LINALG_ENABLE_GTEST ON CACHE BOOL "")
set(LINALG_ENABLE_CACHE OFF CACHE BOOL "")
set(LOGGING_ENABLE_CACHE OFF CACHE BOOL "")
set(XSIGMA_ENABLE_EXTERNAL OFF CACHE BOOL "")
# magic_enum requires GCC 9+; enum reflection is optional in Logging.
set(LOGGING_ENABLE_MAGICENUM OFF CACHE BOOL "")
set(CMAKE_DISABLE_FIND_PACKAGE_cpuinfo ON CACHE BOOL "")
set(CMAKE_DISABLE_FIND_PACKAGE_Profiler ON CACHE BOOL "")
