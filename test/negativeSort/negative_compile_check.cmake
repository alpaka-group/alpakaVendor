#
# SPDX-FileCopyrightText: René Widera
# SPDX-License-Identifier: MPL-2.0
#
# Build a negative-compile target and require a compiler failure. When EXPECTED is set, the combined compiler output
# must also contain that diagnostic substring so the test cannot pass for an unrelated overload/diagnostic failure.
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
if(DEFINED EXPECTED AND NOT EXPECTED STREQUAL "")
    string(FIND "${combined_output}" "${EXPECTED}" match_pos)
    if(match_pos EQUAL -1)
        string(SUBSTRING "${combined_output}" 0 4000 output_tail)
        message(
            FATAL_ERROR
            "Negative compile target ${TARGET} failed without the expected diagnostic '${EXPECTED}'.\n${output_tail}"
        )
    endif()
endif()
message(STATUS "Negative compile target ${TARGET} failed as expected.")
