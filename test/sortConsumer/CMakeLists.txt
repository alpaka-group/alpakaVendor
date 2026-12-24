#
# SPDX-FileCopyrightText: René Widera
# SPDX-License-Identifier: MPL-2.0
#

cmake_minimum_required(VERSION 3.25)

project(alpakaVendorSortConsumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ALPAKAV_CONSUMER_BACKEND
    "serial"
    CACHE STRING
    "Sorting vendor backend exercised by the consumer test (serial, omp, tbb, cuda, hip, oneapi)"
)

if(ALPAKAV_CONSUMER_BACKEND STREQUAL "cuda")
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    set(_consumer_source sort_consumer_cuda.cu)
elseif(ALPAKAV_CONSUMER_BACKEND STREQUAL "hip")
    enable_language(HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(_consumer_source sort_consumer_hip.hip)
else()
    set(_consumer_source sort_consumer.cpp)
endif()

find_package(alpakaVendor REQUIRED CONFIG)

add_executable(sort_consumer ${_consumer_source})
target_link_libraries(sort_consumer PRIVATE alpakaVendor::alpakaVendor)

# Verify that the installed package enabled the matching standalone alpaka device target for device backends.
if(ALPAKAV_CONSUMER_BACKEND STREQUAL "cuda")
    if(NOT TARGET alpaka::cuda)
        message(FATAL_ERROR "The installed alpakaVendor CUDA consumer requires the alpaka::cuda target.")
    endif()
    target_link_libraries(sort_consumer PRIVATE alpaka::cuda)
elseif(ALPAKAV_CONSUMER_BACKEND STREQUAL "hip")
    if(NOT TARGET alpaka::hip)
        message(FATAL_ERROR "The installed alpakaVendor HIP consumer requires the alpaka::hip target.")
    endif()
    target_link_libraries(sort_consumer PRIVATE alpaka::hip)
elseif(ALPAKAV_CONSUMER_BACKEND STREQUAL "oneapi")
    if(NOT TARGET alpaka::oneapi)
        message(FATAL_ERROR "The installed alpakaVendor oneDPL consumer requires the alpaka::oneapi target.")
    endif()
    target_link_libraries(sort_consumer PRIVATE alpaka::oneapi)
endif()

if(COMMAND alpaka_finalize)
    alpaka_finalize(sort_consumer)
endif()
