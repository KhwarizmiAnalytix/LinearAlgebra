# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

# =============================================================================
# LinearAlgebra — third-party library helpers
# =============================================================================
# Copy of XSigma's ThirdParty/CMakeLists.txt helper machinery
# (linalg_filter_flags_internal, linalg_save_third_party_flags,
# linalg_set_third_party_folder_properties, linalg_create_third_party_aliases,
# linalg_create_third_party_interface_targets, linalg_add_third_party_library) so this repo
# builds standalone without an XSigma tree.
#
# Helpers use a project prefix to avoid changing host implementations.
# =============================================================================

include_guard(GLOBAL)

# External Library Usage Flag — when ON, prefer find_package() over the
# vendored ThirdParty/ copies (same semantics as LINALG_ENABLE_EXTERNAL).
set(_linalg_external_default ON)
if(DEFINED XSIGMA_ENABLE_EXTERNAL)
    set(_linalg_external_default "${XSIGMA_ENABLE_EXTERNAL}")
endif()
option(LINALG_ENABLE_EXTERNAL "Prefer external third-party packages" ${_linalg_external_default})
mark_as_advanced(LINALG_ENABLE_EXTERNAL)

# -----------------------------------------------------------------------------
# linalg_filter_flags_internal: Remove specified flags from a flag string
# -----------------------------------------------------------------------------
# Internal helper to filter out specific flags from a string of compiler/linker flags
#
# Parameters:
#   input_flags - The flag string to filter
#   flags_to_remove - List of flags to remove (can be regex patterns)
#   output_var - Variable name to store the filtered result
#
function(linalg_filter_flags_internal input_flags flags_to_remove output_var)
    separate_arguments(_tokens NATIVE_COMMAND "${input_flags}")
    set(result "")
    foreach(_token IN LISTS _tokens)
        set(_keep TRUE)
        foreach(_pattern IN LISTS flags_to_remove)
            if(_token MATCHES "^(${_pattern})$")
                set(_keep FALSE)
            endif()
        endforeach()
        if(_keep)
            # Preserve a quoted path or define containing whitespace.
            if(_token MATCHES "[ \t]")
                string(REPLACE "\"" "\\\"" _token "${_token}")
                string(APPEND result " \"${_token}\"")
            else()
                string(APPEND result " ${_token}")
            endif()
        endif()
    endforeach()
    string(STRIP "${result}" result)

    set(${output_var} "${result}" PARENT_SCOPE)
endfunction()

# -----------------------------------------------------------------------------
# linalg_save_third_party_flags: Save and optionally filter compiler/linker flags
# -----------------------------------------------------------------------------
# Saves current CMAKE_CXX_FLAGS, CMAKE_C_FLAGS, and linker flags, then optionally
# filters out problematic flags that shouldn't be applied to third-party libraries
#
# Parameters:
#   name - Library name (for namespacing saved variables)
#   filter_flags - List of flag patterns to remove (optional)
#
function(linalg_save_third_party_flags name filter_flags)
    # Save original flags to parent scope
    set(_SAVED_CMAKE_CXX_FLAGS_${name} "${CMAKE_CXX_FLAGS}" PARENT_SCOPE)
    set(_SAVED_CMAKE_C_FLAGS_${name} "${CMAKE_C_FLAGS}" PARENT_SCOPE)
    set(_SAVED_CMAKE_EXE_LINKER_FLAGS_${name} "${CMAKE_EXE_LINKER_FLAGS}" PARENT_SCOPE)
    set(_SAVED_CMAKE_SHARED_LINKER_FLAGS_${name} "${CMAKE_SHARED_LINKER_FLAGS}" PARENT_SCOPE)
    set(_SAVED_CMAKE_MODULE_LINKER_FLAGS_${name} "${CMAKE_MODULE_LINKER_FLAGS}" PARENT_SCOPE)
    set(_SAVED_CMAKE_STATIC_LINKER_FLAGS_${name} "${CMAKE_STATIC_LINKER_FLAGS}" PARENT_SCOPE)

    # If filter flags are provided, filter them out
    if(filter_flags)
        linalg_filter_flags_internal("${CMAKE_CXX_FLAGS}" "${filter_flags}" filtered_cxx_flags)
        linalg_filter_flags_internal("${CMAKE_C_FLAGS}" "${filter_flags}" filtered_c_flags)
        linalg_filter_flags_internal(
            "${CMAKE_EXE_LINKER_FLAGS}" "${filter_flags}" filtered_exe_linker_flags
        )
        linalg_filter_flags_internal(
            "${CMAKE_SHARED_LINKER_FLAGS}" "${filter_flags}" filtered_shared_linker_flags
        )
        linalg_filter_flags_internal(
            "${CMAKE_MODULE_LINKER_FLAGS}" "${filter_flags}" filtered_module_linker_flags
        )
        linalg_filter_flags_internal(
            "${CMAKE_STATIC_LINKER_FLAGS}" "${filter_flags}" filtered_static_linker_flags
        )

        # Apply filtered flags to parent scope
        set(CMAKE_CXX_FLAGS "${filtered_cxx_flags}" PARENT_SCOPE)
        set(CMAKE_C_FLAGS "${filtered_c_flags}" PARENT_SCOPE)
        set(CMAKE_EXE_LINKER_FLAGS "${filtered_exe_linker_flags}" PARENT_SCOPE)
        set(CMAKE_SHARED_LINKER_FLAGS "${filtered_shared_linker_flags}" PARENT_SCOPE)
        set(CMAKE_MODULE_LINKER_FLAGS "${filtered_module_linker_flags}" PARENT_SCOPE)
        set(CMAKE_STATIC_LINKER_FLAGS "${filtered_static_linker_flags}" PARENT_SCOPE)

        message(STATUS "Filtered flags for ${name}: removed ${filter_flags}")
    endif()
endfunction()

# -----------------------------------------------------------------------------
# linalg_restore_third_party_flags: Restore original compiler/linker flags
# -----------------------------------------------------------------------------
# Restores the compiler and linker flags that were saved before building
# a third-party library
#
# Parameters:
#   name - Library name (for namespacing saved variables)
#
function(linalg_restore_third_party_flags name)
    # Restore original flags to parent scope
    set(CMAKE_CXX_FLAGS "${_SAVED_CMAKE_CXX_FLAGS_${name}}" PARENT_SCOPE)
    set(CMAKE_C_FLAGS "${_SAVED_CMAKE_C_FLAGS_${name}}" PARENT_SCOPE)
    set(CMAKE_EXE_LINKER_FLAGS "${_SAVED_CMAKE_EXE_LINKER_FLAGS_${name}}" PARENT_SCOPE)
    set(CMAKE_SHARED_LINKER_FLAGS "${_SAVED_CMAKE_SHARED_LINKER_FLAGS_${name}}" PARENT_SCOPE)
    set(CMAKE_MODULE_LINKER_FLAGS "${_SAVED_CMAKE_MODULE_LINKER_FLAGS_${name}}" PARENT_SCOPE)
    set(CMAKE_STATIC_LINKER_FLAGS "${_SAVED_CMAKE_STATIC_LINKER_FLAGS_${name}}" PARENT_SCOPE)
endfunction()

# -----------------------------------------------------------------------------
# linalg_set_third_party_folder_properties: Set FOLDER property for all targets
# -----------------------------------------------------------------------------
# Automatically discovers all targets created by a third-party library and
# sets their FOLDER property for IDE organization. This function recursively
# traverses all subdirectories to find targets at any nesting level.
#
# IMPORTANT: CMake's BUILDSYSTEM_TARGETS property only returns targets defined
# directly in a directory, not in subdirectories. This function uses recursive
# traversal via the SUBDIRECTORIES property to discover ALL targets.
#
# Parameters:
#   name - Library name
#   binary_dir - Binary directory where the library was built
#
function(linalg_set_third_party_folder_properties name binary_dir)
    # Helper function to recursively collect targets from a directory tree
    # This is necessary because BUILDSYSTEM_TARGETS only returns targets
    # defined directly in the specified directory, not in subdirectories
    function(linalg_collect_targets_recursive dir collected_targets_var)
        # Get targets defined directly in this directory
        get_property(dir_targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)

        if(dir_targets)
            list(APPEND local_targets ${dir_targets})
        endif()

        # Get all subdirectories in this directory
        get_property(subdirs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)

        # Recursively process each subdirectory
        foreach(subdir ${subdirs})
            linalg_collect_targets_recursive("${subdir}" local_targets)
        endforeach()

        # Return the collected targets to parent scope
        set(${collected_targets_var} "${local_targets}" PARENT_SCOPE)
    endfunction()

    # Collect all targets recursively starting from the binary directory
    linalg_collect_targets_recursive("${binary_dir}" all_targets)

    if(all_targets)
        message(STATUS "Setting FOLDER property for ${name} targets: ${all_targets}")
        foreach(target ${all_targets})
            if(TARGET ${target})
                set_target_properties(${target} PROPERTIES FOLDER "ThirdParty/${name}")
            endif()
        endforeach()
    else()
        message(
            STATUS
                "No targets found for ${name} in ${binary_dir} (this may be normal for header-only libraries)"
        )
    endif()
endfunction()

# -----------------------------------------------------------------------------
# linalg_create_third_party_aliases: Create library aliases
# -----------------------------------------------------------------------------
# Creates alias targets for a third-party library to provide consistent
# naming conventions (e.g., fmt::fmt as an alias for fmt)
#
# Parameters:
#   name - Library name
#   aliases - List of alias names to create
#
function(linalg_create_third_party_aliases name aliases)
    if(NOT aliases)
        message(WARNING "No aliases provided for ${name}")
        return()
    endif()

    foreach(alias ${aliases})
        # Check if the alias already exists
        if(NOT TARGET ${alias})
            # Check if the base target exists
            if(TARGET ${name})
                add_library(${alias} ALIAS ${name})
                message(STATUS "Created alias ${alias} for ${name}")
            else()
                message(WARNING "Cannot create alias ${alias}: target ${name} does not exist")
            endif()
        else()
            message(STATUS "Alias ${alias} already exists, skipping")
        endif()
    endforeach()
endfunction()

# -----------------------------------------------------------------------------
# linalg_create_third_party_interface_targets: Create namespaced aliases
# -----------------------------------------------------------------------------
# Creates namespaced aliases for third-party library targets.
# This provides a consistent interface for linking against third-party libraries
# throughout the XSigma project.
#
# The function handles multiple scenarios:
# 1. Target with namespace alias (e.g., fmt::fmt) - resolves the actual target
# 2. Plain target (e.g., fmt) - creates alias directly
# 3. Multiple possible target names - tries each in order
#
# Parameters:
#   linalg_targets - List of namespaced target specifications in format:
#                    "Xxx::name=target1|target2|..."
#                    where target1, target2, etc. are tried in order
#
# Example:
#   linalg_create_third_party_interface_targets(
#       "Fmt::fmt=fmt::fmt|fmt"
#       "Gtest::gtest=GTest::gtest|gtest;Gtest::gtest_main=GTest::gtest_main|gtest_main"
#   )
#
function(linalg_create_third_party_interface_targets)
    set(linalg_targets ${ARGN})

    if(NOT linalg_targets)
        return()
    endif()

    foreach(target_spec ${linalg_targets})
        # Parse the specification: "Xxx::name=target1|target2|..."
        string(REPLACE "=" ";" spec_parts "${target_spec}")
        list(LENGTH spec_parts spec_parts_len)

        if(NOT spec_parts_len EQUAL 2)
            message(WARNING "Invalid namespaced target specification: ${target_spec}")
            continue()
        endif()

        list(GET spec_parts 0 linalg_name)
        list(GET spec_parts 1 source_targets)

        # Check if namespaced target already exists
        if(TARGET ${linalg_name})
            message(STATUS "Target ${linalg_name} already exists, skipping")
            continue()
        endif()

        # Split source targets by pipe (|) to get alternatives
        string(REPLACE "|" ";" source_target_list "${source_targets}")

        set(target_created FALSE)
        foreach(source_target ${source_target_list})
            if(TARGET ${source_target})
                # Check if source target is IMPORTED (from find_package)
                get_target_property(is_imported ${source_target} IMPORTED)

                if(is_imported)
                    # For IMPORTED targets, create an INTERFACE library that links to it
                    # (ALIAS targets cannot alias IMPORTED targets)
                    add_library(${linalg_name} INTERFACE IMPORTED GLOBAL)
                    target_link_libraries(${linalg_name} INTERFACE ${source_target})
                    message(
                        STATUS
                            "Created ${linalg_name} -> ${source_target} (INTERFACE wrapper for IMPORTED target)"
                    )
                else()
                    # Check if source target is an alias and resolve it
                    get_target_property(aliased_target ${source_target} ALIASED_TARGET)

                    if(aliased_target)
                        # Source is an alias, create alias to the actual target
                        add_library(${linalg_name} ALIAS ${aliased_target})
                        message(
                            STATUS
                                "Created ${linalg_name} -> ${source_target} (resolved to ${aliased_target})"
                        )
                    else()
                        # Source is a real target, create alias directly
                        add_library(${linalg_name} ALIAS ${source_target})
                        message(STATUS "Created ${linalg_name} -> ${source_target}")
                    endif()
                endif()

                set(target_created TRUE)
                break()
            endif()
        endforeach()

        if(NOT target_created)
            message(
                WARNING
                    "Could not create alias ${linalg_name}: none of the source targets exist (${source_targets})"
            )
        endif()
    endforeach()
endfunction()

# =============================================================================
# Main Function: linalg_add_third_party_library
# =============================================================================
# Enhanced function to add third-party libraries with comprehensive configuration
# options including flag filtering, automatic target organization, and alias creation
#
# Parameters:
#   name - Name of the third-party library (required)
#
# Optional Parameters:
#   SOURCE_DIR <path>           - Custom source directory path relative to ThirdParty/
#                                 If not specified, uses the library name as the path
#                                 Example: "kineto/libkineto" for nested structures
#   EXTERNAL_NAME <name>        - Name to use when searching for external package
#   CONDITION <variable>        - CMake variable that must be true to add the library
#   LIBRARY_TYPE <type>         - Type of library: STATIC, SHARED, DEFAULT, or HEADER_ONLY
#                                 HEADER_ONLY: Creates INTERFACE library target with include dirs
#                                 Supports ALIASES and LINALG_TARGETS for header-only libraries
#   LIBRARY_TYPE_VAR <var>      - CMake variable name for library-specific control
#                                 Example: MI_BUILD_STATIC for mimalloc
#                                 Note: Not applicable for HEADER_ONLY libraries
#   FILTER_FLAGS <flags...>     - List of compiler/linker flags to filter out
#                                 Example: "-fno-exceptions" "-Werror"
#                                 Note: Not applicable for HEADER_ONLY libraries (no compilation)
#   DISABLE_WARNINGS            - Boolean flag to disable all compiler warnings
#                                 Adds -w for Clang/GCC and /w for MSVC
#                                 Note: Not applicable for HEADER_ONLY libraries (no compilation)
#   EXTRA_FLAGS <flags...>      - List of additional compiler flags to add
#                                 Example: "-flto=thin" "-march=native"
#                                 Note: Not applicable for HEADER_ONLY libraries (no compilation)
#   ALIASES <aliases...>        - List of alias names to create for the library
#                                 Example: "fmt::fmt-header-only" for fmt library
#                                 Supported for all library types including HEADER_ONLY
#   LINALG_TARGETS <specs...>   - List of namespaced target specifications
#                                 Format: "Xxx::name=target1|target2|..."
#                                 Example: "Fmt::fmt=fmt::fmt-header-only|fmt"
#                                 Supported for all library types including HEADER_ONLY
#   INCLUDE_DIR <path>          - Include directory path to add to LINALG_DEPENDENCY_INCLUDE_DIRS
#                                 Path is relative to CMAKE_CURRENT_SOURCE_DIR (ThirdParty/)
#                                 Example: "fmt/include" for fmt library
#   AUTO_ADD_TO_DEPENDENCIES <ON|OFF> - Boolean value to automatically add to LINALG_DEPENDENCY_LIBS
#                                 Default: ON (automatically adds Xxx::name target)
#   EXCLUDE_FROM_ALL            - If set, add_subdirectory(... EXCLUDE_FROM_ALL) for the bundled lib
#   BINARY_DIR <path>           - Out-of-tree build dir for add_subdirectory (absolute, or relative to
#                                 CMAKE_BINARY_DIR). Default: ${CMAKE_CURRENT_BINARY_DIR}/${name}_build
#
# Example Usage:
#   linalg_add_third_party_library(fmt
#       LIBRARY_TYPE STATIC
#       FILTER_FLAGS "-fno-exceptions" "-Werror"
#       ALIASES "fmt::fmt"
#       LINALG_TARGETS "Fmt::fmt=fmt::fmt|fmt"
#   )
#
#   linalg_add_third_party_library(kineto
#       CONDITION PROFILER_ENABLE_KINETO
#       LIBRARY_TYPE STATIC
#       SOURCE_DIR kineto/libkineto
#       DISABLE_WARNINGS
#       EXTRA_FLAGS "-flto=thin"
#   )
#
function(linalg_add_third_party_library name)
    # Parse function arguments
    cmake_parse_arguments(
        TPL # Prefix
        "DISABLE_WARNINGS;EXCLUDE_FROM_ALL" # Options (boolean flags)
        "SOURCE_DIR;EXTERNAL_NAME;CONDITION;LIBRARY_TYPE;LIBRARY_TYPE_VAR;INCLUDE_DIR;BINARY_DIR;AUTO_ADD_TO_DEPENDENCIES" # One-value keywords
        "FILTER_FLAGS;EXTRA_FLAGS;ALIASES;LINALG_TARGETS" # Multi-value keywords
        ${ARGN} # Arguments to parse
    )

    # Set default values for optional parameters
    if(NOT DEFINED TPL_EXTERNAL_NAME)
        set(TPL_EXTERNAL_NAME ${name})
    endif()

    if(TPL_UNPARSED_ARGUMENTS OR TPL_KEYWORDS_MISSING_VALUES)
        message(
            FATAL_ERROR
                "${name}: invalid dependency arguments: ${TPL_UNPARSED_ARGUMENTS};${TPL_KEYWORDS_MISSING_VALUES}"
        )
    endif()
    if(NOT DEFINED TPL_AUTO_ADD_TO_DEPENDENCIES)
        set(TPL_AUTO_ADD_TO_DEPENDENCIES ON)
    endif()
    if(DEFINED TPL_CONDITION)
        if(NOT ${TPL_CONDITION})
            return()
        endif()
    endif()

    # SOURCE_DIR defaults to the library name if not specified
    if(NOT DEFINED TPL_SOURCE_DIR)
        set(TPL_SOURCE_DIR ${name})
    endif()

    # -------------------------------------------------------------------------
    # Resolve SOURCE_DIR and INCLUDE_DIR to absolute paths.
    # Callers outside ThirdParty/ pass absolute paths; callers inside pass
    # relative names.  IS_ABSOLUTE lets both conventions coexist.
    # -------------------------------------------------------------------------
    if(IS_ABSOLUTE "${TPL_SOURCE_DIR}")
        set(_tpl_abs_source_dir "${TPL_SOURCE_DIR}")
    else()
        set(_tpl_abs_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/${TPL_SOURCE_DIR}")
    endif()

    if(DEFINED TPL_INCLUDE_DIR)
        if(IS_ABSOLUTE "${TPL_INCLUDE_DIR}")
            set(_tpl_abs_include_dir "${TPL_INCLUDE_DIR}")
        else()
            set(_tpl_abs_include_dir "${CMAKE_CURRENT_SOURCE_DIR}/${TPL_INCLUDE_DIR}")
        endif()
    endif()

    # -------------------------------------------------------------------------
    # Step 1: Check if already processed to avoid duplicates
    # -------------------------------------------------------------------------
    get_property(LINALG_${name}_PROCESSED GLOBAL PROPERTY LINALG_${name}_PROCESSED)
    if(LINALG_${name}_PROCESSED)
        message(STATUS "Third-party library ${name} already processed, skipping")
        return()
    endif()

    # -------------------------------------------------------------------------
    # Step 2: Determine library type
    # -------------------------------------------------------------------------
    # Priority: LIBRARY_TYPE parameter
    set(lib_type "DEFAULT")
    if(DEFINED TPL_LIBRARY_TYPE)
        set(lib_type ${TPL_LIBRARY_TYPE})
    endif()

    # -------------------------------------------------------------------------
    # Step 3: Early handling for HEADER_ONLY libraries
    # -------------------------------------------------------------------------
    # Header-only libraries don't need compilation, so we handle them early
    # and return to avoid unnecessary external library searches or condition checks
    if(lib_type STREQUAL "HEADER_ONLY")
        message(STATUS "Processing header-only library ${name}")

        # Verify that INCLUDE_DIR is specified for header-only libraries
        if(NOT DEFINED TPL_INCLUDE_DIR)
            message(
                WARNING
                    "Header-only library ${name} specified but no INCLUDE_DIR provided - skipping"
            )
            return()
        endif()

        # Create an INTERFACE library target for the header-only library
        # This allows it to be used with target_link_libraries() like any other library
        if(NOT TARGET ${name})
            add_library(${name} INTERFACE)
            message(STATUS "Created INTERFACE library target: ${name}")
        endif()

        # Add include directory to the INTERFACE library
        # This will be propagated to any target that links against this library
        target_include_directories(${name} INTERFACE "${_tpl_abs_include_dir}")
        message(STATUS "Added include directory to ${name}: ${_tpl_abs_include_dir}")

        # Create default namespaced alias for the INTERFACE library
        if(NOT TARGET ${name}::${name})
            add_library(${name}::${name} ALIAS ${name})
            message(STATUS "Created alias: ${name}::${name} -> ${name}")
        endif()

        if(TPL_AUTO_ADD_TO_DEPENDENCIES)
            # Add to LINALG_DEPENDENCY_LIBS so it can be linked against
            get_property(_temp_libs GLOBAL PROPERTY _LINALG_DEPENDENCY_LIBS)
            list(APPEND _temp_libs ${name}::${name})
            set_property(GLOBAL PROPERTY _LINALG_DEPENDENCY_LIBS "${_temp_libs}")
            message(
                STATUS "Dependency: ${name}::${name} added to LINALG_DEPENDENCY_LIBS (header-only)"
            )

            # Add include directory to global include paths for project-wide access
            get_property(_temp_includes GLOBAL PROPERTY _LINALG_DEPENDENCY_INCLUDE_DIRS)
            list(APPEND _temp_includes "${_tpl_abs_include_dir}")
            set_property(GLOBAL PROPERTY _LINALG_DEPENDENCY_INCLUDE_DIRS "${_temp_includes}")
            message(
                STATUS
                    "Dependency: ${TPL_INCLUDE_DIR} added to LINALG_DEPENDENCY_INCLUDE_DIRS (header-only)"
            )

        endif()

        # =====================================================================
        # Create library aliases if requested (supported for HEADER_ONLY)
        # =====================================================================
        if(TPL_ALIASES)
            linalg_create_third_party_aliases(${name} "${TPL_ALIASES}")
        endif()

        # =====================================================================
        # Create XSigma:: namespace interface targets if requested (supported for HEADER_ONLY)
        # =====================================================================
        if(TPL_LINALG_TARGETS)
            linalg_create_third_party_interface_targets("${TPL_LINALG_TARGETS}")
        endif()

        # Early return - no further processing needed for header-only libraries
        set_property(GLOBAL PROPERTY LINALG_${name}_PROCESSED TRUE)
        return()
    endif()

    # -------------------------------------------------------------------------
    # Step 4: Try to find external library first if requested
    # -------------------------------------------------------------------------
    if(LINALG_ENABLE_EXTERNAL)
        find_package(${TPL_EXTERNAL_NAME} QUIET GLOBAL)
        if(${TPL_EXTERNAL_NAME}_FOUND OR ${name}_FOUND)
            message(STATUS "================================================================")
            message(STATUS "Found external ${TPL_EXTERNAL_NAME}")

            # ADD THIS DEBUG OUTPUT:
            message(STATUS "DEBUG: Checking available targets for ${TPL_EXTERNAL_NAME}:")

            # Check common target naming patterns
            foreach(target_suffix "" "::${name}" "::${TPL_EXTERNAL_NAME}" "-static" "-shared")
                set(target_name "${name}${target_suffix}")
                if(TARGET ${target_name})
                    message(STATUS "  Found target: ${target_name}")
                    get_target_property(target_type ${target_name} TYPE)
                    message(STATUS "    Type: ${target_type}")
                endif()
            endforeach()

            # Print all variables set by find_package
            get_cmake_property(_variableNames VARIABLES)
            foreach(_variableName ${_variableNames})
                if(_variableName MATCHES "^${name}" OR _variableName MATCHES
                                                       "^${TPL_EXTERNAL_NAME}"
                )
                    message(STATUS "  ${_variableName}=${${_variableName}}")
                endif()
            endforeach()

            message(STATUS "================================================================")

            # Create namespaced target using LINALG_TARGETS if provided, otherwise use default pattern
            if(TPL_LINALG_TARGETS)
                linalg_create_third_party_interface_targets("${TPL_LINALG_TARGETS}")
            else()
                linalg_create_third_party_interface_targets(
                    "${name}::${name}=${name}::${name}-header-only||${name}::${name}|${name}|${name}-static"
                )
            endif()

            # Automatically populate dependency lists if requested (default: ON)
            if(TPL_AUTO_ADD_TO_DEPENDENCIES AND TARGET ${name}::${name})
                # Add to LINALG_DEPENDENCY_LIBS using global property
                get_property(_temp_libs GLOBAL PROPERTY _LINALG_DEPENDENCY_LIBS)
                list(APPEND _temp_libs ${name}::${name})
                set_property(GLOBAL PROPERTY _LINALG_DEPENDENCY_LIBS "${_temp_libs}")
                message(
                    STATUS "Dependency: ${name}::${name} added to LINALG_DEPENDENCY_LIBS (external)"
                )
            endif()

            # Add include directory if specified (external path from find_package)
            if(TPL_AUTO_ADD_TO_DEPENDENCIES AND DEFINED ${name}_INCLUDE_DIR)
                # Fall back to the include directory set by find_package
                get_property(_temp_includes GLOBAL PROPERTY _LINALG_DEPENDENCY_INCLUDE_DIRS)
                list(APPEND _temp_includes ${${name}_INCLUDE_DIR})
                set_property(GLOBAL PROPERTY _LINALG_DEPENDENCY_INCLUDE_DIRS "${_temp_includes}")
                message(
                    STATUS
                        "Dependency: ${${name}_INCLUDE_DIR} added to LINALG_DEPENDENCY_INCLUDE_DIRS (external)"
                )
            endif()

            set_property(GLOBAL PROPERTY LINALG_${name}_PROCESSED TRUE)
            return()
        endif()
    endif()

    # -------------------------------------------------------------------------
    message("================================================================")
    message("Build from source ${TPL_EXTERNAL_NAME}")
    message("================================================================")

    # -------------------------------------------------------------------------
    # Step 6: Save current state (BUILD_SHARED_LIBS and flags)
    # -------------------------------------------------------------------------
    set(_saved_build_shared_libs ${BUILD_SHARED_LIBS})

    # Save and optionally filter compiler/linker flags when we plan to mutate them
    set(_TPL_SAVED_FLAGS FALSE)
    set(_tpl_filter_flags "")
    if(TPL_FILTER_FLAGS)
        set(_tpl_filter_flags "${TPL_FILTER_FLAGS}")
    endif()
    if(TPL_FILTER_FLAGS OR TPL_DISABLE_WARNINGS OR TPL_EXTRA_FLAGS)
        linalg_save_third_party_flags(${name} "${_tpl_filter_flags}")
        set(_TPL_SAVED_FLAGS TRUE)
    endif()

    # -------------------------------------------------------------------------
    # Step 6b: Handle DISABLE_WARNINGS and EXTRA_FLAGS
    # -------------------------------------------------------------------------
    if(TPL_DISABLE_WARNINGS)
        # Remove all existing warning-related flags
        # Patterns: -W*, -Wno-*, /wd* (but keep /W* for MSVC warning level)
        if(MSVC)
            # For MSVC: remove only /wd* (specific warning disables) and -W* flags
            linalg_filter_flags_internal(
                "${CMAKE_CXX_FLAGS}" "-W.*;/wd.*" filtered_cxx_flags_no_warnings
            )
            linalg_filter_flags_internal(
                "${CMAKE_C_FLAGS}" "-W.*;/wd.*" filtered_c_flags_no_warnings
            )

            set(CMAKE_CXX_FLAGS "${filtered_cxx_flags_no_warnings}")
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" PARENT_SCOPE)
            set(CMAKE_C_FLAGS "${filtered_c_flags_no_warnings}")
            set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}" PARENT_SCOPE)

            # Add /W0 to disable all warnings while keeping the warning level infrastructure
            string(APPEND CMAKE_CXX_FLAGS " /W0")
            string(APPEND CMAKE_C_FLAGS " /W0")
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" PARENT_SCOPE)
            set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}" PARENT_SCOPE)
        else()
            # For Clang/GCC: remove all -W* and -Wno-* flags
            linalg_filter_flags_internal(
                "${CMAKE_CXX_FLAGS}" "-W.*;-Wno-.*" filtered_cxx_flags_no_warnings
            )
            linalg_filter_flags_internal(
                "${CMAKE_C_FLAGS}" "-W.*;-Wno-.*" filtered_c_flags_no_warnings
            )

            set(CMAKE_CXX_FLAGS "${filtered_cxx_flags_no_warnings}")
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" PARENT_SCOPE)
            set(CMAKE_C_FLAGS "${filtered_c_flags_no_warnings}")
            set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}" PARENT_SCOPE)

            # Add -w to disable all warnings
            string(APPEND CMAKE_CXX_FLAGS " -w")
            string(APPEND CMAKE_C_FLAGS " -w")
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" PARENT_SCOPE)
            set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}" PARENT_SCOPE)
        endif()
        message(
            STATUS
                "Disabled all warnings for ${name} (removed existing warning flags and added suppression)"
        )
    endif()

    # Add extra compiler flags if provided
    if(TPL_EXTRA_FLAGS)
        foreach(flag ${TPL_EXTRA_FLAGS})
            string(APPEND CMAKE_CXX_FLAGS " ${flag}")
            string(APPEND CMAKE_C_FLAGS " ${flag}")
        endforeach()
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" PARENT_SCOPE)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}" PARENT_SCOPE)
        message(STATUS "Added extra flags for ${name}: ${TPL_EXTRA_FLAGS}")
    endif()

    # -------------------------------------------------------------------------
    # Step 7: Configure library type (STATIC or SHARED)
    # -------------------------------------------------------------------------
    # Note: HEADER_ONLY is handled earlier in Step 3 and returns early
    if(lib_type STREQUAL "STATIC")
        set(BUILD_SHARED_LIBS OFF)
        message(STATUS "Configuring ${name} as STATIC library")

        # Set library-specific variable if provided
        if(DEFINED TPL_LIBRARY_TYPE_VAR)
            set(${TPL_LIBRARY_TYPE_VAR} ON CACHE BOOL "Build ${name} as static library" FORCE)
        endif()
    elseif(lib_type STREQUAL "SHARED")
        set(BUILD_SHARED_LIBS ON)
        message(STATUS "Configuring ${name} as SHARED library")

        # Set library-specific variable if provided
        if(DEFINED TPL_LIBRARY_TYPE_VAR)
            set(${TPL_LIBRARY_TYPE_VAR} OFF CACHE BOOL "Build ${name} as shared library" FORCE)
        endif()
    else()
        message(STATUS "Configuring ${name} with DEFAULT library type")
    endif()

    # -------------------------------------------------------------------------
    # Step 8: Add the third-party library subdirectory
    # -------------------------------------------------------------------------
    # Support both standard (SOURCE_DIR/CMakeLists.txt) and nested (SOURCE_DIR/subdir/CMakeLists.txt) structures
    set(lib_source_dir "${_tpl_abs_source_dir}")
    set(lib_cmakelists_path "${lib_source_dir}/CMakeLists.txt")

    # If CMakeLists.txt doesn't exist at the top level, check if it's in a subdirectory
    # This handles cases like kineto/libkineto where the actual CMakeLists.txt is nested
    if(NOT EXISTS "${lib_cmakelists_path}")
        # Try to find CMakeLists.txt in immediate subdirectories
        file(GLOB subdirs LIST_DIRECTORIES true "${lib_source_dir}/*")
        foreach(subdir ${subdirs})
            if(IS_DIRECTORY "${subdir}")
                get_filename_component(subdir_name "${subdir}" NAME)
                set(potential_cmakelists "${subdir}/CMakeLists.txt")
                if(EXISTS "${potential_cmakelists}")
                    set(lib_source_dir "${subdir}")
                    set(lib_cmakelists_path "${potential_cmakelists}")
                    message(STATUS "Found CMakeLists.txt in nested directory: ${subdir_name}")
                    break()
                endif()
            endif()
        endforeach()
    endif()

    if(EXISTS "${lib_cmakelists_path}")
        message(STATUS "Using bundled ${name}")

        # Store the binary directory for later use (caller may pin a global path when SOURCE_DIR
        # is absolute and lives outside CMAKE_CURRENT_BINARY_DIR, e.g. tests calling from Library/*).
        if(DEFINED TPL_BINARY_DIR)
            if(IS_ABSOLUTE "${TPL_BINARY_DIR}")
                set(lib_binary_dir "${TPL_BINARY_DIR}")
            else()
                set(lib_binary_dir "${CMAKE_BINARY_DIR}/${TPL_BINARY_DIR}")
            endif()
        else()
            set(lib_binary_dir "${CMAKE_CURRENT_BINARY_DIR}/${name}_build")
        endif()

        # Add the library
        if(TPL_EXCLUDE_FROM_ALL)
            add_subdirectory(${lib_source_dir} ${lib_binary_dir} EXCLUDE_FROM_ALL)
        else()
            add_subdirectory(${lib_source_dir} ${lib_binary_dir})
        endif()

        # -------------------------------------------------------------------------
        # Step 9: Automatically set FOLDER properties for IDE organization
        # -------------------------------------------------------------------------
        linalg_set_third_party_folder_properties(${name} "${lib_binary_dir}")

        # -------------------------------------------------------------------------
        # Step 10: Create library aliases if requested
        # -------------------------------------------------------------------------
        if(TPL_ALIASES)
            linalg_create_third_party_aliases(${name} "${TPL_ALIASES}")
        endif()

        # -------------------------------------------------------------------------
        # Step 11: Create namespaced interface targets if requested
        # -------------------------------------------------------------------------
        if(TPL_LINALG_TARGETS)
            linalg_create_third_party_interface_targets("${TPL_LINALG_TARGETS}")
        endif()

        # -------------------------------------------------------------------------
        # Step 12: Automatically populate dependency lists
        # -------------------------------------------------------------------------
        # This step automatically adds the library to LINALG_DEPENDENCY_LIBS and
        # LINALG_DEPENDENCY_INCLUDE_DIRS if requested (default: ON)

        if(TPL_AUTO_ADD_TO_DEPENDENCIES)
            # Check if the namespaced target was created
            if(TARGET ${name}::${name})
                # Add to LINALG_DEPENDENCY_LIBS using global property
                # We use global properties because PARENT_SCOPE doesn't update the variable
                # in the current scope, so subsequent function calls wouldn't see the changes
                get_property(_temp_libs GLOBAL PROPERTY _LINALG_DEPENDENCY_LIBS)
                list(APPEND _temp_libs ${name}::${name})
                set_property(GLOBAL PROPERTY _LINALG_DEPENDENCY_LIBS "${_temp_libs}")
                message(STATUS "Dependency: ${name}::${name} added to LINALG_DEPENDENCY_LIBS")
            endif()

            # Add include directory if specified
            if(DEFINED TPL_INCLUDE_DIR)
                # Add to LINALG_DEPENDENCY_INCLUDE_DIRS using global property
                get_property(_temp_includes GLOBAL PROPERTY _LINALG_DEPENDENCY_INCLUDE_DIRS)
                list(APPEND _temp_includes "${_tpl_abs_include_dir}")
                set_property(GLOBAL PROPERTY _LINALG_DEPENDENCY_INCLUDE_DIRS "${_temp_includes}")
                message(
                    STATUS
                        "Dependency: ${_tpl_abs_include_dir} added to LINALG_DEPENDENCY_INCLUDE_DIRS"
                )
            endif()
        endif()

        set_property(GLOBAL PROPERTY LINALG_${name}_PROCESSED TRUE)
    else()
        message(WARNING "Third-party library ${name} not found (expected ${lib_cmakelists_path})")
    endif()

    # -------------------------------------------------------------------------
    # Step 13: Restore original state
    # -------------------------------------------------------------------------
    # Restore BUILD_SHARED_LIBS
    set(BUILD_SHARED_LIBS ${_saved_build_shared_libs})

    # Restore compiler/linker flags if they were filtered.
    # linalg_restore_third_party_flags sets PARENT_SCOPE = this function's scope.
    # We must then propagate back up to the caller's (directory) scope,
    # because DISABLE_WARNINGS leaked the modified flags there via PARENT_SCOPE.
    if(_TPL_SAVED_FLAGS)
        linalg_restore_third_party_flags(${name})
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" PARENT_SCOPE)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}" PARENT_SCOPE)
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}" PARENT_SCOPE)
        set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS}" PARENT_SCOPE)
        set(CMAKE_MODULE_LINKER_FLAGS "${CMAKE_MODULE_LINKER_FLAGS}" PARENT_SCOPE)
        set(CMAKE_STATIC_LINKER_FLAGS "${CMAKE_STATIC_LINKER_FLAGS}" PARENT_SCOPE)
    endif()
endfunction()
