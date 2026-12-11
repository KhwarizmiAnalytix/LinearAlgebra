# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

"""Supported, documented setup options. Arbitrary build-tool flags are rejected."""

from typing import TypedDict


class _SetupOptionRequired(TypedDict):
    name: str
    cache: str
    kind: str


# typing.NotRequired needs Python 3.11; Ubuntu 22.04 CI images ship 3.10, so
# the optional keys live in a total=False subclass instead.
class SetupOption(_SetupOptionRequired, total=False):
    aliases: list[str]
    choices: list[str]


OPTIONS: list[SetupOption] = [
    {"name": "blas-vendor", "cache": "BLA_VENDOR", "kind": "string"},
    {"name": "shared", "cache": "BUILD_SHARED_LIBS", "kind": "bool"},
    {"name": "build-testing", "cache": "BUILD_TESTING", "kind": "bool"},
    {"name": "configurations", "cache": "CMAKE_CONFIGURATION_TYPES", "kind": "string"},
    {
        "name": "cuda-architectures",
        "cache": "CMAKE_CUDA_ARCHITECTURES",
        "kind": "string",
    },
    {
        "name": "disable-profiler-discovery",
        "cache": "CMAKE_DISABLE_FIND_PACKAGE_Profiler",
        "kind": "bool",
    },
    {
        "name": "disable-cpuinfo-discovery",
        "cache": "CMAKE_DISABLE_FIND_PACKAGE_cpuinfo",
        "kind": "bool",
    },
    {
        "name": "executable-linker",
        "cache": "CMAKE_EXE_LINKER_FLAGS",
        "kind": "linker-flags",
        "choices": ["default", "lld", "mold", "gold", "bfd"],
    },
    {
        "name": "compile-commands",
        "cache": "CMAKE_EXPORT_COMPILE_COMMANDS",
        "kind": "bool",
    },
    {"name": "hip-architectures", "cache": "CMAKE_HIP_ARCHITECTURES", "kind": "string"},
    {
        "name": "install-includedir",
        "cache": "CMAKE_INSTALL_INCLUDEDIR",
        "kind": "string",
    },
    {"name": "install-libdir", "cache": "CMAKE_INSTALL_LIBDIR", "kind": "string"},
    {"name": "install-rpath", "cache": "CMAKE_INSTALL_RPATH", "kind": "string"},
    {"name": "prefix-path", "cache": "CMAKE_PREFIX_PATH", "kind": "string"},
    {
        "name": "verify-flags-file",
        "cache": "CMAKE_PROJECT_LinearAlgebra_INCLUDE",
        "kind": "string",
    },
    {
        "name": "shared-linker",
        "cache": "CMAKE_SHARED_LINKER_FLAGS",
        "kind": "linker-flags",
        "choices": ["default", "lld", "mold", "gold", "bfd"],
    },
    {"name": "examples", "cache": "LINALG_BUILD_EXAMPLES", "kind": "bool"},
    {
        "name": "cache-backend",
        "cache": "LINALG_CACHE_BACKEND",
        "kind": "enum",
        "choices": ["none", "ccache", "sccache", "buildcache"],
    },
    {
        "name": "cpu-backend",
        "cache": "LINALG_CPU_BACKEND",
        "kind": "enum",
        "choices": ["no", "sse", "avx", "avx2", "avx512", "neon", "sve"],
    },
    {"name": "cxx-standard", "cache": "LINALG_CXX_STANDARD", "kind": "string"},
    {
        "name": "win32-warnings",
        "cache": "LINALG_DISPLAY_WIN32_WARNINGS",
        "kind": "bool",
    },
    {"name": "benchmark", "cache": "LINALG_ENABLE_BENCHMARK", "kind": "bool"},
    {
        "name": "blas",
        "aliases": ["blas-lapacke"],
        "cache": "LINALG_ENABLE_BLAS",
        "kind": "bool",
    },
    {"name": "blis", "cache": "LINALG_ENABLE_BLIS", "kind": "bool"},
    {"name": "cache", "cache": "LINALG_ENABLE_CACHE", "kind": "bool"},
    {"name": "clangtidy", "cache": "LINALG_ENABLE_CLANGTIDY", "kind": "bool"},
    {"name": "coverage", "cache": "LINALG_ENABLE_COVERAGE", "kind": "bool"},
    {"name": "fix", "cache": "LINALG_ENABLE_FIX", "kind": "bool"},
    {"name": "gtest", "cache": "LINALG_ENABLE_GTEST", "kind": "bool"},
    {"name": "icecc", "cache": "LINALG_ENABLE_ICECC", "kind": "bool"},
    {"name": "iwyu", "cache": "LINALG_ENABLE_IWYU", "kind": "bool"},
    {"name": "mkl", "cache": "LINALG_ENABLE_MKL", "kind": "bool"},
    {"name": "profiling", "cache": "LINALG_ENABLE_PROFILING", "kind": "bool"},
    {"name": "sanitizer", "cache": "LINALG_ENABLE_SANITIZER", "kind": "bool"},
    {"name": "spell", "cache": "LINALG_ENABLE_SPELL", "kind": "bool"},
    {"name": "testing", "cache": "LINALG_ENABLE_TESTING", "kind": "bool"},
    {"name": "valgrind", "cache": "LINALG_ENABLE_VALGRIND", "kind": "bool"},
    {
        "name": "gpu-backend",
        "cache": "LINALG_GPU_BACKEND",
        "kind": "enum",
        "choices": ["none", "cuda", "hip", "metal"],
    },
    {"name": "linker-choice", "cache": "LINALG_LINKER_CHOICE", "kind": "string"},
    {
        "name": "lto-mode",
        "cache": "LINALG_LTO_MODE",
        "kind": "enum",
        "choices": ["off", "thin", "full", "ipo", "auto"],
    },
    {"name": "lu-pivoting", "cache": "LINALG_LU_PIVOTING", "kind": "bool"},
    {"name": "sanitizer-types", "cache": "LINALG_SANITIZER_TYPE", "kind": "string"},
    {"name": "linalg-source-dir", "cache": "LINALG_SOURCE_DIR", "kind": "string"},
    {"name": "system-logging", "cache": "LINALG_USE_SYSTEM_LOGGING", "kind": "bool"},
    {"name": "logging-benchmark", "cache": "LOGGING_ENABLE_BENCHMARK", "kind": "bool"},
    {"name": "logging-examples", "cache": "LOGGING_ENABLE_EXAMPLES", "kind": "bool"},
    {"name": "logging-testing", "cache": "LOGGING_ENABLE_TESTING", "kind": "bool"},
    {"name": "package-dir", "cache": "LinearAlgebra_DIR", "kind": "string"},
    {"name": "mkl-dir", "cache": "MKL_DIR", "kind": "string"},
    {
        "name": "scalars-cpu-backend",
        "cache": "SCALARS_CPU_BACKEND",
        "kind": "enum",
        "choices": ["no", "sse", "avx", "avx2", "avx512", "neon", "sve"],
    },
    {"name": "scalars-cxx-standard", "cache": "SCALARS_CXX_STANDARD", "kind": "string"},
    {"name": "scalars-benchmark", "cache": "SCALARS_ENABLE_BENCHMARK", "kind": "bool"},
    {"name": "scalars-cache", "cache": "SCALARS_ENABLE_CACHE", "kind": "bool"},
    {"name": "scalars-coverage", "cache": "SCALARS_ENABLE_COVERAGE", "kind": "bool"},
    {"name": "scalars-icecc", "cache": "SCALARS_ENABLE_ICECC", "kind": "bool"},
    {"name": "scalars-sanitizer", "cache": "SCALARS_ENABLE_SANITIZER", "kind": "bool"},
    {"name": "scalars-testing", "cache": "SCALARS_ENABLE_TESTING", "kind": "bool"},
    {
        "name": "scalars-gpu-backend",
        "cache": "SCALARS_GPU_BACKEND",
        "kind": "enum",
        "choices": ["none", "cuda", "hip", "metal"],
    },
    {
        "name": "scalars-lto-mode",
        "cache": "SCALARS_LTO_MODE",
        "kind": "enum",
        "choices": ["off", "thin", "full", "ipo", "auto"],
    },
]
