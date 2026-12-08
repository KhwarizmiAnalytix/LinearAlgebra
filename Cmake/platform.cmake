# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

if(CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    message(STATUS "Emscripten: enabling WebAssembly exception handling (-fwasm-exceptions)")
    # Enable exceptions because XSigma and third party code rely on C++ exceptions. Allow C++ to
    # catch exceptions. Emscripten disables it by default due to high overhead. Generate helper
    # functions to get stack traces for uncaught exceptions
    string(APPEND CMAKE_CXX_FLAGS " -fwasm-exceptions")
    string(APPEND CMAKE_C_FLAGS " -fwasm-exceptions")
    string(APPEND CMAKE_EXE_LINKER_FLAGS " -fwasm-exceptions -sEXCEPTION_STACK_TRACES=1")
    string(APPEND CMAKE_SHARED_LINKER_FLAGS " -fwasm-exceptions -sEXCEPTION_STACK_TRACES=1")
    string(APPEND CMAKE_MODULE_LINKER_FLAGS " -fwasm-exceptions -sEXCEPTION_STACK_TRACES=1")
    # Consumers linking to XSigma also need to add the exception flag.
    if(TARGET XSigmaPlatform)
        target_link_options(
            XSigmaPlatform INTERFACE "-fwasm-exceptions" "-sEXCEPTION_STACK_TRACES=1"
        )
    endif()
    if(PROJECT_WEBASSEMBLY_THREADS)
        message(STATUS "Emscripten: enabling pthreads (-pthread -Wno-pthreads-mem-growth)")
        # Remove after https://github.com/WebAssembly/design/issues/1271 is closed Set Wno flag globally
        # because even though the flag is added in XSigmaCompilerWarningFlags.cmake, wrapping tools do
        # not link with `XSigmaPlatform`
        string(APPEND CMAKE_CXX_FLAGS " -pthread -Wno-pthreads-mem-growth")
        string(APPEND CMAKE_C_FLAGS " -pthread -Wno-pthreads-mem-growth")
        string(APPEND CMAKE_EXE_LINKER_FLAGS " -pthread")
        string(APPEND CMAKE_SHARED_LINKER_FLAGS " -pthread")
        string(APPEND CMAKE_MODULE_LINKER_FLAGS " -pthread")
        # Consumers linking to XSigma also need to add the pthread flag.
        if(TARGET XSigmaPlatform)
            target_compile_options(XSigmaPlatform INTERFACE "-pthread" "-Wno-pthreads-mem-growth")
            target_link_options(XSigmaPlatform INTERFACE "-pthread")
        endif()
    endif()
    if(PROJECT_WEBASSEMBLY_64_BIT)
        message(STATUS "Emscripten: enabling 64-bit memory (-sMEMORY64=1)")
        string(APPEND CMAKE_CXX_FLAGS " -sMEMORY64=1")
        string(APPEND CMAKE_C_FLAGS " -sMEMORY64=1")
        string(APPEND CMAKE_EXE_LINKER_FLAGS " -sMEMORY64=1")
        string(APPEND CMAKE_SHARED_LINKER_FLAGS " -sMEMORY64=1")
        string(APPEND CMAKE_MODULE_LINKER_FLAGS " -sMEMORY64=1")
        # Consumers linking to XSigma also need to add the memory64 flag.
        if(TARGET XSigmaPlatform)
            target_compile_options(XSigmaPlatform INTERFACE "-sMEMORY64=1")
            target_link_options(XSigmaPlatform INTERFACE "-sMEMORY64=1")
        endif()
    endif()
endif()

# MinGW GCC threading support.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND MINGW)
    message(STATUS "MinGW: adding -mthreads")
    string(APPEND CMAKE_CXX_FLAGS " -mthreads")
    string(APPEND CMAKE_C_FLAGS " -mthreads")
    string(APPEND CMAKE_EXE_LINKER_FLAGS " -mthreads")
    string(APPEND CMAKE_SHARED_LINKER_FLAGS " -mthreads")
    string(APPEND CMAKE_MODULE_LINKER_FLAGS " -mthreads")
endif()

if(MSVC AND NOT (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT
                                                            STREQUAL "GNU")
)
    message(STATUS "MSVC compiler detected: applying MSVC-specific flags")
    # Use the highest warning level for visual c++ compiler. set(CMAKE_CXX_WARNING_LEVEL 4)
    # if(CMAKE_CXX_FLAGS MATCHES "/W[0-4]") string(REGEX REPLACE "/W[0-4]" "/W4" CMAKE_CXX_FLAGS
    # "${CMAKE_CXX_FLAGS}") else() set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4") endif() Enable C++20
    # support: /Zc:__cplusplus
    message(STATUS "  MSVC: enabling C++20 __cplusplus macro (/Zc:__cplusplus)")
    string(APPEND CMAKE_CXX_FLAGS " /Zc:__cplusplus")
    # Treat warnings as errors set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /WX") Disable C4244: conversion
    # warnings
    # C4834: ThirdParty/Scalars/include/types/complex.h discards the return value
    # of std::frexp intentionally (only the exponent output-argument is needed).
    # MSVC marks std::frexp [[nodiscard]] since VS 2022 17.x, so suppress the
    # warning globally rather than patching the vendored header.
    message(
        STATUS
            "  MSVC: disabling conversion/truncation/signed/nodiscard warnings (/wd4244 /wd4267 /wd4715 /wd4018 /wd4834)"
    )
    string(APPEND CMAKE_CXX_FLAGS " /wd4244 /wd4267 /wd4715 /wd4018 /wd4834")
    string(APPEND CMAKE_C_FLAGS " /wd4244 /wd4267 /wd4715 /wd4018 /wd4834")

    # Enable /MP flag for Visual Studio
    set(CMAKE_CXX_MP_FLAG ON CACHE BOOL "Build with /MP flag enabled")
    set(PROCESSOR_COUNT "$ENV{NUMBER_OF_PROCESSORS}")
    set(CMAKE_CXX_MP_NUM_PROCESSORS ${PROCESSOR_COUNT}
        CACHE STRING "The maximum number of processes for the /MP flag"
    )
    if(CMAKE_CXX_MP_FLAG AND NOT (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_GENERATOR MATCHES
                                                                             "Ninja")
    )
        message(STATUS "  MSVC: parallel compilation enabled (/MP${CMAKE_CXX_MP_NUM_PROCESSORS})")
        string(APPEND CMAKE_CXX_FLAGS " /MP${CMAKE_CXX_MP_NUM_PROCESSORS}")
        string(APPEND CMAKE_C_FLAGS " /MP${CMAKE_CXX_MP_NUM_PROCESSORS}")
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_GENERATOR MATCHES "Ninja")
        message(STATUS "  Clang/Ninja: skipping /MP — Ninja handles parallelism")
    endif()

    # Enable /bigobj for MSVC to allow larger symbol tables
    message(STATUS "  MSVC: enabling large object files (/bigobj)")
    string(APPEND CMAKE_CXX_FLAGS " /bigobj")
    string(APPEND CMAKE_C_FLAGS " /bigobj")

    # Compiler caches cannot safely share a compiler PDB between concurrent
    # invocations, even with /FS. Embed debug info in each object instead.
    # Normalize legacy CMake defaults as well as CMP0141's target default.
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT Embedded)
    set(_linalg_debug_configs Debug Release RelWithDebInfo MinSizeRel ${CMAKE_CONFIGURATION_TYPES}
                              ${CMAKE_BUILD_TYPE}
    )
    list(REMOVE_DUPLICATES _linalg_debug_configs)
    foreach(_language C CXX)
        foreach(_config IN LISTS _linalg_debug_configs)
            string(TOUPPER "${_config}" _config_upper)
            set(_flags_var "CMAKE_${_language}_FLAGS_${_config_upper}")
            string(REGEX REPLACE "(^|[ \t])[-/]Z[iI]([ \t]|$)" "\\1/Z7\\2" ${_flags_var}
                                 "${${_flags_var}}"
            )
        endforeach()
    endforeach()
    message(STATUS "  MSVC: embedding debug info in object files (/Z7)")
    string(APPEND CMAKE_CXX_FLAGS " /Z7")
    string(APPEND CMAKE_C_FLAGS " /Z7")

    # Use /utf-8 so that MSVC uses utf-8 in source files and object files
    message(STATUS "  MSVC: setting source/output encoding to UTF-8 (/utf-8)")
    string(APPEND CMAKE_CXX_FLAGS " /utf-8")
    string(APPEND CMAKE_C_FLAGS " /utf-8")

    # use /EHsc for exception handling
    message(STATUS "  MSVC: enabling structured exception handling (/EHsc)")
    string(APPEND CMAKE_CXX_FLAGS " /EHsc")
    string(APPEND CMAKE_C_FLAGS " /EHsc")
endif()

# Suppress MSVC CRT deprecation warnings for all compilers that target the
# Windows CRT (cl.exe, clang-cl, clang++ with MSVC CRT).  MinGW ships its own
# CRT that does not use these macros, so it is excluded.
if(WIN32 AND NOT MINGW)
    add_definitions(
        -D_CRT_SECURE_NO_DEPRECATE -D_CRT_NONSTDC_NO_DEPRECATE -D_CRT_SECURE_NO_WARNINGS
    )
    add_definitions(-D_SCL_SECURE_NO_DEPRECATE -D_SCL_SECURE_NO_WARNINGS)
endif()

if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(STATUS "Clang on Windows: applying Clang-specific flags")

    # Colored diagnostics — Ninja relays Clang's ANSI codes correctly; MSVC color codes are not
    string(APPEND CMAKE_CXX_FLAGS " -fcolor-diagnostics")
    string(APPEND CMAKE_C_FLAGS " -fcolor-diagnostics")

    # Suppress spurious warnings that fire when MSVC-style flags are mixed with Clang
    string(APPEND CMAKE_CXX_FLAGS " -Wno-unused-command-line-argument")
    string(APPEND CMAKE_C_FLAGS " -Wno-unused-command-line-argument")

    # MSVC CRT marks getenv/strcpy/etc. with __declspec(deprecated) under Clang;
    # _CRT_SECURE_NO_WARNINGS removes the #pragma form but not the __declspec form, so Clang still
    # fires -Wdeprecated-declarations
    string(APPEND CMAKE_CXX_FLAGS " -Wno-deprecated-declarations")
    string(APPEND CMAKE_C_FLAGS " -Wno-deprecated-declarations")

    # Third-party C code (e.g. mimalloc) uses old-style K&R function declarations without prototypes
    string(APPEND CMAKE_C_FLAGS " -Wno-strict-prototypes")

    if(CMAKE_GENERATOR MATCHES "Ninja")
        message(STATUS "  Clang/Ninja/Windows: applying Ninja-specific adjustments")

        if(NOT MSVC)
            # Plain clang++ driver: emit CodeView debug info so WinDbg / VS can read symbols
            string(APPEND CMAKE_CXX_FLAGS " -gcodeview")
            string(APPEND CMAKE_C_FLAGS " -gcodeview")
        endif()
    endif()
endif()

if(UNIX AND NOT APPLE)
    include(CheckCXXCompilerFlag)
    include(CheckCCompilerFlag)
    include(CheckCXXSourceCompiles)

    # Append flag to CMAKE_CXX_FLAGS and CMAKE_C_FLAGS if both compilers accept it.
    macro(_linalg_add_compile_flag _flag)
        string(MAKE_C_IDENTIFIER "${_flag}" _id)
        check_cxx_compiler_flag("${_flag}" _CXX_HAS${_id})
        if(CMAKE_C_COMPILER_LOADED)
            check_c_compiler_flag("${_flag}" _C_HAS${_id})
        endif()
        if(_CXX_HAS${_id})
            string(APPEND CMAKE_CXX_FLAGS " ${_flag}")
        endif()
        if(_C_HAS${_id})
            string(APPEND CMAKE_C_FLAGS " ${_flag}")
        endif()
    endmacro()

    # Append flag to all linker flag variables if the linker accepts it. Uses
    # CMAKE_REQUIRED_LINK_OPTIONS (CMake >= 3.14) since check_linker_flag needs 3.18.
    macro(_linalg_add_linker_flag _flag)
        string(MAKE_C_IDENTIFIER "${_flag}" _id)
        set(CMAKE_REQUIRED_LINK_OPTIONS "${_flag}")
        check_cxx_source_compiles("int main(){}" _LINKER_HAS${_id})
        unset(CMAKE_REQUIRED_LINK_OPTIONS)
        if(_LINKER_HAS${_id})
            string(APPEND CMAKE_EXE_LINKER_FLAGS " ${_flag}")
            string(APPEND CMAKE_SHARED_LINKER_FLAGS " ${_flag}")
            string(APPEND CMAKE_MODULE_LINKER_FLAGS " ${_flag}")
        endif()
    endmacro()

    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        _linalg_add_compile_flag("-fPIC")
        _linalg_add_compile_flag("-pipe")
    endif()

    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        _linalg_add_compile_flag("-fcolor-diagnostics")
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        _linalg_add_compile_flag("-fdiagnostics-color=always")
    endif()
endif()

# --- LINALG_CPU_BACKEND ---
# Selects the Scalars simd<T> backend used by LinearAlgebra's scalar GEMM
# fallback. Matches Vectorization's VECTORIZATION_CPU_BACKEND value set:
#   no       - scalar loops, no SIMD (default for non-x86_64/aarch64 hosts).
#   sse      - SSE2 (x86_64 baseline).
#   avx      - AVX (x86_64).
#   avx2     - AVX2 (x86_64, default on x86_64).
#   avx512   - AVX-512 (x86_64).
#   neon     - NEON (aarch64, default on aarch64/arm64).
#   sve      - SVE (aarch64).
# The Scalars dependency picks up compiler flags for the chosen ISA.
# "no" disables vectorization (LINALG_HAS_VECTORIZATION=0).
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _linalg_system_processor_lower)
if(CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES _linalg_arch_count)
    if(_linalg_arch_count GREATER 1)
        set(_linalg_system_processor_lower universal)
    else()
        string(TOLOWER "${CMAKE_OSX_ARCHITECTURES}" _linalg_system_processor_lower)
    endif()
endif()
if(_linalg_system_processor_lower MATCHES "^(aarch64|arm64)$")
    set(_linalg_cpu_backend_default "neon")
elseif(_linalg_system_processor_lower MATCHES "^(x86_64|amd64)$")
    set(_linalg_cpu_backend_default "sse")
else()
    set(_linalg_cpu_backend_default "no")
endif()
set(LINALG_CPU_BACKEND "${_linalg_cpu_backend_default}"
    CACHE STRING "CPU SIMD backend for LinearAlgebra: no, sse, avx, avx2, avx512, neon, sve"
)
unset(_linalg_cpu_backend_default)
set_property(
    CACHE LINALG_CPU_BACKEND
    PROPERTY STRINGS
             no
             sse
             avx
             avx2
             avx512
             neon
             sve
)

if(NOT LINALG_CPU_BACKEND MATCHES "^(no|sse|avx|avx2|avx512|neon|sve)$")
    message(FATAL_ERROR "LINALG_CPU_BACKEND must be one of: no, sse, avx, avx2, avx512, neon, sve "
                        "(got '${LINALG_CPU_BACKEND}')"
    )
endif()
if(NOT LINALG_CPU_BACKEND STREQUAL "no")
    if(_linalg_system_processor_lower STREQUAL "universal")
        message(FATAL_ERROR "Universal builds require LINALG_CPU_BACKEND=no")
    elseif(LINALG_CPU_BACKEND MATCHES "^(neon|sve)$")
        if(NOT _linalg_system_processor_lower MATCHES "^(aarch64|arm64)$")
            message(FATAL_ERROR "LINALG_CPU_BACKEND=${LINALG_CPU_BACKEND} requires an arm64 target")
        endif()
    elseif(NOT _linalg_system_processor_lower MATCHES "^(x86_64|amd64|i386|i686|x86)$")
        message(FATAL_ERROR "LINALG_CPU_BACKEND=${LINALG_CPU_BACKEND} requires an x86 target")
    endif()
endif()

# Apply per-target compilation flags: /WX on MSVC (excluding CUDA TUs and the
# GNU-frontend clang-cl variant that rejects /WX as a path), -include cstdlib
# everywhere else.
function(linalg_apply_platform_compile_flags target)
    if(MSVC AND NOT (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT
                                                                STREQUAL "GNU")
    )
        # Excludes CUDA: nvcc's frontend does not recognize the bare MSVC-style
        # /WX flag and misparses it as a second input file when
        # LINALG_GPU_BACKEND=cuda compiles .cu sources.
        target_compile_options(${target} PRIVATE $<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:/WX>)
    else()
        target_compile_options(${target} PRIVATE -include cstdlib)
    endif()
endfunction()

# Scalars::Scalars supplies the selected ISA's compiler flags and definitions.
