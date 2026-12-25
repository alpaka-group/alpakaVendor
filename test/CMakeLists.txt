#
# SPDX-FileCopyrightText: René Widera
# SPDX-License-Identifier: MPL-2.0
#

cmake_minimum_required(VERSION 3.25.2)

alpaka_install_catch2()

# Shared device gating for every test target. Sort-only configurations (FFTW/BLAS disabled) keep host CPU tests
# enabled; vendor device kinds stay enabled when the matching FFT/BLAS or sorting backend option is on.
function(alpakaV_apply_device_definitions target_name)
    if(NOT alpakaV_DEP_FFTW AND NOT alpakaV_DEP_OPENBLAS AND NOT alpakaV_SORT)
        target_compile_definitions(${target_name} PRIVATE ALPAKA_DISABLE_Host_Cpu ALPAKA_DISABLE_Host_NumaCpu)
    endif()
    if((NOT alpakaV_DEP_CUFFT OR NOT alpakaV_DEP_CUBLAS) AND NOT alpakaV_SORT_THRUST_CUDA)
        target_compile_definitions(${target_name} PRIVATE ALPAKA_DISABLE_Cuda_NvidiaGpu)
    endif()
    if((NOT alpakaV_DEP_ROCFFT OR NOT alpakaV_DEP_ROCBLAS) AND NOT alpakaV_SORT_ROCTHRUST)
        target_compile_definitions(${target_name} PRIVATE ALPAKA_DISABLE_Hip_AmdGpu)
    endif()
    if(NOT alpakaV_DEP_ONEMKL AND NOT alpakaV_SORT_ONEDPL)
        target_compile_definitions(
            ${target_name}
            PRIVATE
                ALPAKA_DISABLE_OneApi_Cpu
                ALPAKA_DISABLE_OneApi_IntelGpu
                ALPAKA_DISABLE_OneApi_NvidiaGpu
                ALPAKA_DISABLE_OneApi_AmdGpu
        )
    endif()
endfunction()

function(alpakav_apply_sort_test_options test_target_name)
    if(alpakaV_SORT AND alpakaV_SORT_REQUIRE_DEVICES)
        target_compile_definitions(${test_target_name} PRIVATE ALPAKAV_SORT_REQUIRE_DEVICES=1)
    endif()
endfunction()

function(alpakaV_configure_test_target test_target_name source_file)
    add_executable(${test_target_name} ${source_file})
    target_link_libraries(${test_target_name} PRIVATE Catch2::Catch2WithMain alpakaVendor::alpakaVendor alpaka::alpaka)
    target_include_directories(
        ${test_target_name}
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/unit ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    if(source_file MATCHES "\\.cu$")
        if(NOT TARGET alpaka::cuda)
            message(FATAL_ERROR "Test ${test_target_name} requires the alpaka::cuda target.")
        endif()
        target_link_libraries(${test_target_name} PRIVATE alpaka::cuda)
    endif()
    if(source_file MATCHES "\\.hip$")
        if(NOT TARGET alpaka::hip)
            message(FATAL_ERROR "Test ${test_target_name} requires the alpaka::hip target.")
        endif()
        target_link_libraries(${test_target_name} PRIVATE alpaka::hip)
    endif()
    if(source_file MATCHES "/sort/exec_oneapi_" OR source_file MATCHES "/sort_sycl_event\\.")
        if(NOT TARGET alpaka::oneapi)
            message(FATAL_ERROR "Test ${test_target_name} requires the alpaka::oneapi target.")
        endif()
        target_link_libraries(${test_target_name} PRIVATE alpaka::oneapi)
    endif()
    alpakav_apply_device_definitions(${test_target_name})
    alpakav_apply_sort_test_options(${test_target_name})
    # ThreadSanitizer needs low ASLR entropy. A CI job container cannot change the host
    # `/proc/sys/vm/mmap_rnd_bits`, so disable ASLR per process for the discovery run and every
    # ctest invocation via Catch2's test executor. `setarch -R` only affects this process tree.
    if(alpaka_TSAN AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_program(ALPAKAV_SETARCH_EXECUTABLE setarch)
        if(ALPAKAV_SETARCH_EXECUTABLE)
            set_target_properties(
                ${test_target_name}
                PROPERTIES CROSSCOMPILING_EMULATOR "${ALPAKAV_SETARCH_EXECUTABLE};${CMAKE_SYSTEM_PROCESSOR};-R"
            )
        else()
            message(WARNING "TSAN is enabled but setarch was not found; tests may fail with high ASLR entropy")
        endif()
    endif()
    alpaka_finalize(${test_target_name})
    if(source_file MATCHES "/unit/sort/" OR source_file MATCHES "/integr/sort_")
        # Catch2 v3.15 writes PROPERTIES list values unquoted, which breaks multi-label values; the test tags
        # carry the sort label set (sort, sort-serial, sort-layout, sort-queue, ...) and are promoted as-is.
        catch_discover_tests(${test_target_name} ADD_TAGS_AS_LABELS)
    else()
        catch_discover_tests(${test_target_name})
    endif()
endfunction()

function(alpakaV_add_explicit_test_target test_target_name source_file)
    if(NOT EXISTS "${source_file}")
        message(FATAL_ERROR "Test source ${source_file} does not exist.")
    endif()
    alpakav_configure_test_target(${test_target_name} "${source_file}")
endfunction()

function(alpakaV_add_test_target target_prefix folder)
    file(GLOB_RECURSE test_sources CONFIGURE_DEPENDS "${folder}/*.cpp")
    if(NOT alpakaV_SORT)
        list(FILTER test_sources EXCLUDE REGEX "/sort/|/sort_[^/]*\\.cpp$")
    else()
        if(NOT alpakaV_SORT_THRUST_OMP)
            list(FILTER test_sources EXCLUDE REGEX "/sort/exec_omp\\.cpp$|/sort_omp_parallel\\.cpp$")
        endif()
        if(NOT alpakaV_SORT_THRUST_TBB)
            list(FILTER test_sources EXCLUDE REGEX "/sort/exec_tbb\\.cpp$")
        endif()
        if(NOT alpakaV_SORT_ONEDPL)
            list(FILTER test_sources EXCLUDE REGEX "/sort/exec_oneapi_(cpu|gpu)\\.cpp$|/sort_sycl_event\\.cpp$")
        endif()
    endif()
    foreach(source_file ${test_sources})
        get_filename_component(source_file_name ${source_file} NAME_WE)
        get_filename_component(test_folder_name ${source_file} DIRECTORY)
        get_filename_component(test_folder_name ${test_folder_name} NAME)

        set(test_target_name "${target_prefix}${test_folder_name}_${source_file_name}")
        alpakav_configure_test_target(${test_target_name} ${source_file})
    endforeach()
endfunction()

# The const-element output contract of the BLAS writers is a negative compile-time guarantee: the guarded half of
# constOutputGuards.cpp must NOT compile (dev-identical rejection, see the file header). A dedicated target compiles
# that translation unit with ALPAKAV_BLAS_TEST_NEGATIVE_CONST_OUTPUT defined and is expected to fail, so ctest
# enforces the const-output regression class machine-checked (e.g. a scal accepting a const output would silently
# "fix" the compile and fail the WILL_FAIL test below).
function(alpakaV_add_negative_const_output_check)
    set(test_target_name "unit_test_blas_constOutputGuards_neg")
    add_executable(${test_target_name} EXCLUDE_FROM_ALL "${CMAKE_CURRENT_SOURCE_DIR}/unit/blas/constOutputGuards.cpp")
    target_link_libraries(${test_target_name} PRIVATE Catch2::Catch2WithMain alpakaVendor::alpakaVendor alpaka::alpaka)
    target_include_directories(
        ${test_target_name}
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/unit ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_compile_definitions(${test_target_name} PRIVATE ALPAKAV_BLAS_TEST_NEGATIVE_CONST_OUTPUT)
    alpakav_apply_device_definitions(${test_target_name})
    alpaka_finalize(${test_target_name})
    # The compile is expected to fail: WILL_FAIL turns the build failure into a passing test, so a regression that
    # makes a const output form flips the result to "failed" and the CI turns red.
    add_test(
        NAME blas_const_output_negative_compile
        COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${test_target_name} --config $<CONFIG>
    )
    set_tests_properties(blas_const_output_negative_compile PROPERTIES WILL_FAIL TRUE)
endfunction()

# Regression guard against re-introducing bare 32-bit narrowing on any BLAS descriptor value in the backend
# dispatches under include/alpaka/blas/internal/api/. Every descriptor value must go through
# checkedVendorInt/checkedCast; a bare `int(xd.n)`, `static_cast<int>(ad.ld)` or `static_cast<int32_t>(n)` silently
# truncates (and on a non-blocking host queue hides the failure in a discarded future). The guard scans the backend
# headers line by line and flags every C-style/`static_cast` narrowing to `int`/`int32_t`/`unsigned int`/`signed
# int`, except the explicit allow-listed error-enum formatting `int(status)` in the host/cuda/hip error helpers,
# which does not narrow a descriptor. The offending file and line are reported.
function(alpakaV_add_blas_descriptor_narrowing_guard)
    set(guard_script "${CMAKE_CURRENT_BINARY_DIR}/check_blas_descriptor_narrowing.cmake")
    file(
        WRITE
        "${guard_script}"
        [==[
# Generated by test/CMakeLists.txt; scans the checked-in backend headers for bare int/int32_t narrowing.
# ALPAKAV_BLAS_GUARD_ROOT may point the scan at an alternate header tree (used by the negative fixture below).
if(NOT DEFINED ALPAKAV_BLAS_GUARD_ROOT)
    set(ALPAKAV_BLAS_GUARD_ROOT "${ALPAKAV_SOURCE_DIR}/include/alpaka/blas/internal/api")
endif()
file(GLOB_RECURSE headers "${ALPAKAV_BLAS_GUARD_ROOT}/*.hpp")
if(NOT headers)
    message(FATAL_ERROR "No BLAS backend headers found under ${ALPAKAV_BLAS_GUARD_ROOT}")
endif()
set(violations "")
foreach(header ${headers})
    file(READ "${header}" content)
    # Only `int(status)` (the vendor error-enum formatting in the host/cuda/hip error helpers) is allowed; strip it
    # before scanning so the allow-list is explicit and local.
    string(REGEX REPLACE "int[ \t]*\\([ \t]*status[ \t]*\\)" "" content "${content}")
    # Scan physical lines one at a time instead of splitting into a CMake list: list semantics collapse empty
    # elements (and would also treat ';' in a source line as a separator), so a list-based loop reports the
    # non-empty-line ordinal rather than the real file line number. Semicolons are ordinary characters here.
    set(remaining "${content}")
    set(lineNo 0)
    while(NOT remaining STREQUAL "")
        string(FIND "${remaining}" "\n" nlPos)
        if(nlPos EQUAL -1)
            set(line "${remaining}")
            set(remaining "")
        else()
            string(SUBSTRING "${remaining}" 0 ${nlPos} line)
            math(EXPR next "${nlPos} + 1")
            string(SUBSTRING "${remaining}" ${next} -1 remaining)
        endif()
        math(EXPR lineNo "${lineNo} + 1")
        set(found "")
        if(line MATCHES "static_cast[ \t]*<[ \t]*int[ \t]*>")
            set(found "static_cast<int>")
        elseif(line MATCHES "static_cast[ \t]*<[ \t]*(std::)?int32_t[ \t]*>")
            set(found "static_cast<int32_t>")
        elseif(line MATCHES "static_cast[ \t]*<[ \t]*(unsigned|signed)[ \t]+int[ \t]*>")
            set(found "static_cast<unsigned/signed int>")
        elseif(line MATCHES "\\([ \t]*(std::)?int[ \t]*\\)")
            # C-style cast `(int)x` (the char after `int` is `)`, not `(`, so the function-call pattern below
            # cannot match it).
            set(found "(int) C-style cast")
        elseif(line MATCHES "\\([ \t]*(std::)?int32_t[ \t]*\\)")
            # C-style cast `(int32_t)x` / `(std::int32_t)x`.
            set(found "(int32_t) C-style cast")
        elseif(line MATCHES "\\([ \t]*(unsigned|signed)[ \t]+int[ \t]*\\)")
            set(found "(unsigned/signed int) C-style cast")
        elseif(line MATCHES "^int[ \t]*\\(" OR line MATCHES "[^A-Za-z0-9_]int[ \t]*\\(")
            set(found "int(")
        elseif(line MATCHES "^int32_t[ \t]*\\(" OR line MATCHES "[^A-Za-z0-9_]int32_t[ \t]*\\(")
            # Functional cast `int32_t(x)`; `int32_t` must be followed by `(` (modulo blanks) so a declaration like
            # `int32_t foo(...)` is not misflagged. `std::int32_t(...)` also matches here (the char before `int32_t`
            # is `:`, which is outside `[A-Za-z0-9_]`).
            set(found "int32_t(")
        endif()
        if(NOT found STREQUAL "")
            set(violations "${violations}\n  ${header}:${lineNo}: ${found} in: ${line}")
        endif()
    endwhile()
endforeach()
if(NOT violations STREQUAL "")
    message(FATAL_ERROR "Bare 32-bit narrowing to int/int32_t in a BLAS backend header (use checkedVendorInt/checkedCast):${violations}")
endif()
message(STATUS "blas descriptor narrowing guard: no bare int()/static_cast<int> found")
]==]
    )
    add_test(
        NAME blas_descriptor_narrowing_guard
        COMMAND ${CMAKE_COMMAND} -DALPAKAV_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/.. -P "${guard_script}"
    )
endfunction()

# Negative fixtures proving the descriptor-narrowing guard actually fires. The guard script is reused with
# ALPAKAV_BLAS_GUARD_ROOT pointed at a generated temp header tree, so a regression that stops detecting a
# `static_cast<int>(...)`, a C-style `(int)` narrowing, or an `int32_t(...)`/`(int32_t)` narrowing flips the
# matching WILL_FAIL test to "passed" and turns CI red.
function(alpakaV_add_blas_descriptor_narrowing_negative_fixtures)
    set(guard_script "${CMAKE_CURRENT_BINARY_DIR}/check_blas_descriptor_narrowing.cmake")
    set(fixture_root "${CMAKE_CURRENT_BINARY_DIR}/blas_narrowing_fixtures")
    file(MAKE_DIRECTORY "${fixture_root}/static_cast_int/include/alpaka/blas/internal/api")
    file(
        WRITE
        "${fixture_root}/static_cast_int/include/alpaka/blas/internal/api/fixture.hpp"
        [==[
// Generated negative fixture: a bare static-cast narrowing of a descriptor field must be flagged.
void fixture(auto const& xd)
{
    auto const n = static_cast<int>(xd.n);
    (void)n;
}
]==]
    )
    add_test(
        NAME blas_descriptor_narrowing_guard_static_cast_int
        COMMAND
            ${CMAKE_COMMAND} -DALPAKAV_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/..
            -DALPAKAV_BLAS_GUARD_ROOT=${fixture_root}/static_cast_int/include/alpaka/blas/internal/api -P
            "${guard_script}"
    )
    set_tests_properties(blas_descriptor_narrowing_guard_static_cast_int PROPERTIES WILL_FAIL TRUE)

    file(MAKE_DIRECTORY "${fixture_root}/c_style_int/include/alpaka/blas/internal/api")
    file(
        WRITE
        "${fixture_root}/c_style_int/include/alpaka/blas/internal/api/fixture.hpp"
        [==[
// Generated negative fixture: a C-style narrowing cast of a descriptor field must be flagged.
void fixture(auto const& xd)
{
    auto const n = (int)xd.n;
    (void)n;
}
]==]
    )
    add_test(
        NAME blas_descriptor_narrowing_guard_c_style_int
        COMMAND
            ${CMAKE_COMMAND} -DALPAKAV_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/..
            -DALPAKAV_BLAS_GUARD_ROOT=${fixture_root}/c_style_int/include/alpaka/blas/internal/api -P "${guard_script}"
    )
    set_tests_properties(blas_descriptor_narrowing_guard_c_style_int PROPERTIES WILL_FAIL TRUE)

    # Third fixture: the two int32_t spellings the first two fixtures do not cover -- functional `int32_t(x)` and
    # C-style `(int32_t)x`. Both are emitted so the guard is proven to flag either form independently.
    file(MAKE_DIRECTORY "${fixture_root}/int32_t_casts/include/alpaka/blas/internal/api")
    file(
        WRITE
        "${fixture_root}/int32_t_casts/include/alpaka/blas/internal/api/fixture.hpp"
        [==[
// Generated negative fixture: functional and C-style int32_t narrowing of a descriptor field must be flagged,
// including the std::int32_t spellings.
void fixture(auto const& xd)
{
    auto const n = int32_t(xd.n);
    auto const m = (int32_t)xd.n;
    auto const s = std::int32_t(xd.n);
    auto const t = (std::int32_t)xd.n;
    (void)n;
    (void)m;
    (void)s;
    (void)t;
}
]==]
    )
    add_test(
        NAME blas_descriptor_narrowing_guard_int32_t_casts
        COMMAND
            ${CMAKE_COMMAND} -DALPAKAV_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/..
            -DALPAKAV_BLAS_GUARD_ROOT=${fixture_root}/int32_t_casts/include/alpaka/blas/internal/api -P
            "${guard_script}"
    )
    set_tests_properties(blas_descriptor_narrowing_guard_int32_t_casts PROPERTIES WILL_FAIL TRUE)
endfunction()

# Negative compile-time contracts for the sorting API (const outputs/indices, bool/non-integral indices,
# unsupported executor/API pair, 1D alias with ND view, invalid comparator). Each target is EXCLUDE_FROM_ALL;
# the CTest entry builds it and expects failure via WILL_FAIL.
function(alpakaV_add_sort_negative_compile_tests)
    # Expected diagnostic substrings prove each negative target fails for its intended contract. Targets without an
    # entry only require a compilation failure (constraint-based cases where overload diagnostics are compiler
    # specific).
    set(sort_negative_expect_unsupported_executor_api "executor is not supported on this queue API/device kind")
    set(sort_negative_expect_const_output "sortAll requires a writable view")
    set(sort_negative_expect_const_indices "argsort requires writable indices")
    set(sort_negative_expect_const_pair_outputs "sortByKey requires writable keys and values")
    set(sort_negative_expect_nontrivial_element "requires trivially copyable element types")
    # nvcc evaluates Less::operator()'s noexcept(noexcept(a < b)) before instantiating runSortAll's static_assert,
    # so for a non-trivially-copyable type without operator< it reports the missing comparison first.
    set(sort_negative_expect_nontrivial_element_alt "operand types are: const NonTrivialElement")
    set(sort_negative_expect_rank_mismatch "keys and values views must have the same rank")
    set(sort_negative_expect_rank_mismatch_argsort "keys and indices views must have the same rank")
    set(sort_negative_expect_bool_indices "non-bool integral element type")
    set(sort_negative_expect_non_integral_indices "non-bool integral element type")
    set(sort_negative_expect_one_d_alias_nd "requires a one-dimensional view")
    set(checker "${CMAKE_CURRENT_SOURCE_DIR}/negativeSort/negative_compile_check.cmake")
    file(GLOB sort_negative_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/negativeSort/*.cpp")
    foreach(source_file ${sort_negative_sources})
        get_filename_component(case_name "${source_file}" NAME_WE)
        set(test_target_name "sort_neg_${case_name}")
        add_executable(${test_target_name} EXCLUDE_FROM_ALL "${source_file}")
        target_link_libraries(${test_target_name} PRIVATE alpakaVendor::alpakaVendor alpaka::alpaka)
        target_include_directories(
            ${test_target_name}
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/unit ${CMAKE_CURRENT_SOURCE_DIR}/include
        )
        alpakav_apply_device_definitions(${test_target_name})
        alpaka_finalize(${test_target_name})
        set(expected_diagnostic "${sort_negative_expect_${case_name}}")
        set(expected_diagnostic_alt "${sort_negative_expect_${case_name}_alt}")
        add_test(
            NAME sort_negative_compile_${case_name}
            COMMAND
                ${CMAKE_COMMAND} -DBUILD_DIR=${CMAKE_BINARY_DIR} -DTARGET=${test_target_name}
                -DEXPECTED=${expected_diagnostic} -DEXPECTED_ALT=${expected_diagnostic_alt} -DCONFIG=$<CONFIG> -P
                "${checker}"
        )
        set_tests_properties(sort_negative_compile_${case_name} PROPERTIES LABELS "sort;sort-layout")
    endforeach()
endfunction()

alpakav_add_test_target(unit_test_ ${CMAKE_CURRENT_SOURCE_DIR}/unit)
alpakav_add_test_target(integr_test_ ${CMAKE_CURRENT_SOURCE_DIR}/integr)
if(alpakaV_SORT)
    if(alpakaV_SORT_THRUST_CUDA)
        alpakav_add_explicit_test_target(
            unit_test_sort_exec_cuda
            ${CMAKE_CURRENT_SOURCE_DIR}/unit/sort/exec_cuda.cu
        )
        alpakav_add_explicit_test_target(
            integr_test_integr_sort_stream_cuda
            ${CMAKE_CURRENT_SOURCE_DIR}/integr/sort_stream_cuda.cu
        )
    endif()
    if(alpakaV_SORT_ROCTHRUST)
        alpakav_add_explicit_test_target(
            unit_test_sort_exec_hip
            ${CMAKE_CURRENT_SOURCE_DIR}/unit/sort/exec_hip.hip
        )
        alpakav_add_explicit_test_target(
            integr_test_integr_sort_stream_hip
            ${CMAKE_CURRENT_SOURCE_DIR}/integr/sort_stream_hip.hip
        )
    endif()
endif()
if(alpakaV_TESTS)
    alpakav_add_negative_const_output_check()
    alpakav_add_blas_descriptor_narrowing_guard()
    alpakav_add_blas_descriptor_narrowing_negative_fixtures()
    if(alpakaV_SORT)
        alpakav_add_sort_negative_compile_tests()
        set(_sort_consumer_backend "serial")
        if(alpakaV_SORT_THRUST_OMP)
            set(_sort_consumer_backend "omp")
        endif()
        if(alpakaV_SORT_THRUST_TBB)
            set(_sort_consumer_backend "tbb")
        endif()
        if(alpakaV_SORT_ONEDPL)
            set(_sort_consumer_backend "oneapi")
        endif()
        if(alpakaV_SORT_ROCTHRUST)
            set(_sort_consumer_backend "hip")
        endif()
        if(alpakaV_SORT_THRUST_CUDA)
            set(_sort_consumer_backend "cuda")
        endif()
        add_test(
            NAME sort_install_consume
            COMMAND
                ${CMAKE_COMMAND} -DBUILD_DIR=${CMAKE_BINARY_DIR} -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/sortConsumer
                -DINSTALL_PREFIX=${CMAKE_CURRENT_BINARY_DIR}/sort_consumer_prefix
                -DCONSUMER_BACKEND=${_sort_consumer_backend} -DGENERATOR=${CMAKE_GENERATOR} -P
                ${CMAKE_CURRENT_SOURCE_DIR}/sortConsumer/install_consume.cmake
        )
        set_tests_properties(sort_install_consume PROPERTIES LABELS "sort;sort-consumer")
    endif()
endif()
