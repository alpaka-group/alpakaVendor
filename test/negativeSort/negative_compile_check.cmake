#
# SPDX-FileCopyrightText: René Widera
# SPDX-License-Identifier: MPL-2.0
#
# Build a negative-compile target and require a compiler failure. When EXPECTED is set, the combined compiler output
# must also contain that diagnostic substring, or the compiler-specific alternative in EXPECTED_ALT, so the test
# cannot pass for an unrelated overload/diagnostic failure.
if(NOT DEFINED BUILD_DIR OR NOT DEFINED TARGET)
    message(FATAL_ERROR "negative_compile_check.cmake requires BUILD_DIR and TARGET.")
endif()

set(build_command
    ${CMAKE_COMMAND}
    --build
    "${BUILD_DIR}"
    --target
    "${TARGET}"
)
if(DEFINED CONFIG AND NOT CONFIG STREQUAL "")
    list(APPEND build_command --config "${CONFIG}")
endif()

execute_process(
    COMMAND ${build_command}
    RESULT_VARIABLE build_result
    OUTPUT_VARIABLE build_output
    ERROR_VARIABLE build_error
)
set(combined_output "${build_output}\n${build_error}")
if(build_result EQUAL 0)
    message(FATAL_ERROR "Negative compile target ${TARGET} compiled successfully; it must fail.")
endif()
set(expected_diagnostics "")
if(DEFINED EXPECTED AND NOT EXPECTED STREQUAL "")
    list(APPEND expected_diagnostics "${EXPECTED}")
endif()
if(DEFINED EXPECTED_ALT AND NOT EXPECTED_ALT STREQUAL "")
    list(APPEND expected_diagnostics "${EXPECTED_ALT}")
endif()
if(expected_diagnostics)
    # Compilers wrap long diagnostics at their column limit, so collapse whitespace and line breaks before matching.
    string(REGEX REPLACE "[ \t\r\n]+" " " normalized_output "${combined_output}")
    set(matched FALSE)
    foreach(expected IN LISTS expected_diagnostics)
        string(REGEX REPLACE "[ \t\r\n]+" " " normalized_expected "${expected}")
        string(FIND "${normalized_output}" "${normalized_expected}" match_pos)
        if(NOT match_pos EQUAL -1)
            set(matched TRUE)
            break()
        endif()
    endforeach()
    if(NOT matched)
        string(SUBSTRING "${combined_output}" 0 4000 output_tail)
        message(
            FATAL_ERROR
            "Negative compile target ${TARGET} failed without any expected diagnostic (${expected_diagnostics}).\n${output_tail}"
        )
    endif()
endif()
message(STATUS "Negative compile target ${TARGET} failed as expected.")
