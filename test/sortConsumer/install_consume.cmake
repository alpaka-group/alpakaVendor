#
# SPDX-FileCopyrightText: René Widera
# SPDX-License-Identifier: MPL-2.0
#
# Installs the configured alpakaVendor build to a temporary prefix, configures a minimal downstream consumer that
# uses find_package(alpakaVendor CONFIG), builds it, and runs it. Invoked by CTest test `sort_install_consume`.
#

if(NOT DEFINED BUILD_DIR OR NOT DEFINED SOURCE_DIR OR NOT DEFINED INSTALL_PREFIX OR NOT DEFINED CONSUMER_BACKEND)
    message(FATAL_ERROR "install_consume.cmake requires BUILD_DIR, SOURCE_DIR, INSTALL_PREFIX and CONSUMER_BACKEND.")
endif()

set(consumer_src_dir "${INSTALL_PREFIX}_consumer_src")
set(consumer_build_dir "${INSTALL_PREFIX}_build")
file(REMOVE_RECURSE "${INSTALL_PREFIX}" "${consumer_src_dir}" "${consumer_build_dir}")

execute_process(
    COMMAND ${CMAKE_COMMAND} --install "${BUILD_DIR}" --prefix "${INSTALL_PREFIX}"
    RESULT_VARIABLE install_result
    OUTPUT_VARIABLE install_output
    ERROR_VARIABLE install_error
)
if(NOT install_result EQUAL 0)
    message(FATAL_ERROR "Install failed (${install_result}):\n${install_output}\n${install_error}")
endif()

# The installed package config must not leak absolute build-tree paths.
file(GLOB_RECURSE installed_vendor_cmake "${INSTALL_PREFIX}/*/alpakaVendor/*.cmake")
foreach(config_file IN LISTS installed_vendor_cmake)
    file(READ "${config_file}" config_content)
    string(FIND "${config_content}" "${BUILD_DIR}" leaked_pos)
    if(NOT leaked_pos EQUAL -1)
        message(FATAL_ERROR "Installed ${config_file} contains the absolute build path ${BUILD_DIR}.")
    endif()
endforeach()

# Relocatability workaround and limitation: the pinned alpaka package config is not relocatable, it bakes the
# configure-time CMAKE_INSTALL_PREFIX and uses ${PROJECT_SOURCE_DIR}/include for a build-interface include path.
# This test rewrites its install-root variables in the temporary prefix and configures the consumer from a temporary
# source copy so the installed alpakaVendor package is exercised against installed headers. It is a test-only
# workaround for the pinned alpaka package and does not prove that an arbitrary repackaged/moved installation works.
# The consumer executable is also invoked at a fixed single-config path below; multi-config generators are not
# supported by this test without using $<TARGET_FILE:sort_consumer>.
file(GLOB_RECURSE installed_alpaka_config "${INSTALL_PREFIX}/*/cmake/alpaka/alpakaConfig.cmake")
foreach(config_file IN LISTS installed_alpaka_config)
    file(READ "${config_file}" alpaka_config_content)
    string(
        REGEX REPLACE
        "set\\(_alpaka_ROOT_DIR \"[^\"]*\"\\)"
        "set(_alpaka_ROOT_DIR \"${INSTALL_PREFIX}\")"
        alpaka_config_content
        "${alpaka_config_content}"
    )
    string(
        REGEX REPLACE
        "set\\(_alpaka_TESTS_DIR \"[^\"]*\"\\)"
        "set(_alpaka_TESTS_DIR \"${INSTALL_PREFIX}/share/test\")"
        alpaka_config_content
        "${alpaka_config_content}"
    )
    string(
        REGEX REPLACE
        "set\\(_alpaka_INCLUDE_DIRECTORY \"[^\"]*\"\\)"
        "set(_alpaka_INCLUDE_DIRECTORY \"${INSTALL_PREFIX}/include\")"
        alpaka_config_content
        "${alpaka_config_content}"
    )
    file(WRITE "${config_file}" "${alpaka_config_content}")
endforeach()

file(COPY "${SOURCE_DIR}/" DESTINATION "${consumer_src_dir}")
file(MAKE_DIRECTORY "${consumer_src_dir}/include")

# Extract the toolchain and dependency locations from the main build cache so the consumer resolves the same
# selected vendor packages without baking paths into the repository or the installed package.
file(READ "${BUILD_DIR}/CMakeCache.txt" cache_content)
string(REPLACE "\n" ";" cache_lines "${cache_content}")

function(alpakaV_read_cache_entry entry_name out_var)
    foreach(line IN LISTS cache_lines)
        if(line MATCHES "^${entry_name}:[^=]*=(.*)$")
            string(STRIP "${CMAKE_MATCH_1}" value)
            set(${out_var} "${value}" PARENT_SCOPE)
            return()
        endif()
    endforeach()
    set(${out_var} "" PARENT_SCOPE)
endfunction()

set(prefix_path "${INSTALL_PREFIX}")
alpakav_read_cache_entry(CMAKE_PREFIX_PATH main_prefix_path)
if(main_prefix_path)
    list(APPEND prefix_path "${main_prefix_path}")
endif()
list(REMOVE_DUPLICATES prefix_path)

set(consumer_args "-DALPAKAV_CONSUMER_BACKEND=${CONSUMER_BACKEND}")

if(CONSUMER_BACKEND STREQUAL "tbb")
    # Make the installed package consumer resolve the omitted default executor to CpuTbbBlocks instead of an
    # unbacked CpuOmpBlocks.
    list(APPEND consumer_args "-Dalpaka_DEP_OMP=OFF")
endif()

alpakav_read_cache_entry(CMAKE_CXX_COMPILER cxx_compiler)
if(cxx_compiler)
    list(APPEND consumer_args "-DCMAKE_CXX_COMPILER=${cxx_compiler}")
endif()

foreach(
    cache_entry
    IN
    ITEMS
        Thrust_DIR
        TBB_DIR
        oneDPL_DIR
        rocthrust_DIR
        CMAKE_CUDA_COMPILER
        CMAKE_CUDA_ARCHITECTURES
        CMAKE_HIP_COMPILER
        CMAKE_HIP_ARCHITECTURES
)
    alpakav_read_cache_entry(${cache_entry} cache_value)
    if(cache_value)
        list(APPEND consumer_args "-D${cache_entry}=${cache_value}")
    endif()
endforeach()

set(configure_command
    ${CMAKE_COMMAND}
    -S
    "${consumer_src_dir}"
    -B
    "${consumer_build_dir}"
)
if(DEFINED GENERATOR AND NOT GENERATOR STREQUAL "")
    list(APPEND configure_command -G "${GENERATOR}")
endif()
list(APPEND configure_command ${consumer_args})

execute_process(
    COMMAND ${configure_command} "-DCMAKE_PREFIX_PATH=${prefix_path}"
    RESULT_VARIABLE configure_result
    OUTPUT_VARIABLE configure_output
    ERROR_VARIABLE configure_error
)
if(NOT configure_result EQUAL 0)
    message(FATAL_ERROR "Consumer configure failed (${configure_result}):\n${configure_output}\n${configure_error}")
endif()

execute_process(
    COMMAND ${CMAKE_COMMAND} --build "${consumer_build_dir}"
    RESULT_VARIABLE build_result
    OUTPUT_VARIABLE build_output
    ERROR_VARIABLE build_error
)
if(NOT build_result EQUAL 0)
    message(FATAL_ERROR "Consumer build failed (${build_result}):\n${build_output}\n${build_error}")
endif()

execute_process(
    COMMAND "${consumer_build_dir}/sort_consumer"
    RESULT_VARIABLE run_result
    OUTPUT_VARIABLE run_output
    ERROR_VARIABLE run_error
)
if(NOT run_result EQUAL 0)
    message(FATAL_ERROR "Consumer run failed (${run_result}):\n${run_output}\n${run_error}")
endif()
message(STATUS "sort consumer passed (${CONSUMER_BACKEND}): ${run_output}")
