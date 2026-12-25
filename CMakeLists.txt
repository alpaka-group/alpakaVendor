#
# SPDX-FileCopyrightText: René Widera
# SPDX-License-Identifier: MPL-2.0
#

cmake_minimum_required(VERSION 3.25.2)

project(
    alpakaVendor
    VERSION 0.1.0
    DESCRIPTION "Header-only vendor FFT and BLAS abstractions on top of alpaka."
    HOMEPAGE_URL "https://github.com/alpaka-group/alpakaVendor"
    LANGUAGES CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(FetchContent)

option(alpakaV_TESTS "Build alpakaVendor tests." ${PROJECT_IS_TOP_LEVEL})
option(alpakaV_DEP_FFTW "Enable FFTW host backend." ON)
option(alpakaV_DEP_OPENBLAS "Enable OpenBLAS host backend." ON)
option(alpakaV_DEP_CUFFT "Enable cuFFT CUDA backend." OFF)
option(alpakaV_DEP_CUBLAS "Enable cuBLAS CUDA backend." OFF)
option(alpakaV_DEP_ROCFFT "Enable rocFFT HIP backend." OFF)
option(alpakaV_DEP_ROCBLAS "Enable rocBLAS HIP backend." OFF)
option(alpakaV_DEP_ONEMKL "Enable oneMKL DFT and BLAS oneAPI backends." OFF)
option(alpakaV_DOCS "Build documentation and code snippets." OFF)
# Sorting module options keep the guide's alpakaV_SORT* names (they select module capabilities, not FFT/BLAS
# vendor libraries); the ALPAKAV_SORT* compile definitions are derived from them below.
option(alpakaV_SORT "Enable the sorting module and its tests (requires alpakaV_TESTS for tests)." OFF)
option(
    alpakaV_SORT_THRUST_OMP
    "Enable the native OpenMP sorting backend via Thrust (guide option alpakaV_SORT_THRUST_OMP)."
    OFF
)
option(
    alpakaV_SORT_THRUST_TBB
    "Enable the optional native TBB sorting backend via Thrust (guide option alpakaV_SORT_THRUST_TBB)."
    OFF
)
option(alpakaV_SORT_THRUST_CUDA "Enable the CUDA Thrust sorting backend (guide option alpakaV_SORT_THRUST_CUDA)." OFF)
option(alpakaV_SORT_ROCTHRUST "Enable the HIP rocThrust sorting backend (guide option alpakaV_SORT_ROCTHRUST)." OFF)
option(
    alpakaV_SORT_ONEDPL
    "Enable the SYCL oneDPL sorting backend including SYCL CPU devices (guide option alpakaV_SORT_ONEDPL)."
    OFF
)
option(
    alpakaV_SORT_REQUIRE_DEVICES
    "Make sort tests fail instead of skipping when a configured device backend has no device (acceptance runs)."
    OFF
)

# Sorting module option guards (evaluated before any vendor language or package lookup).
foreach(
    _sort_option
    IN
    ITEMS THRUST_OMP THRUST_TBB THRUST_CUDA ROCTHRUST ONEDPL
)
    if(alpakaV_SORT_${_sort_option} AND NOT alpakaV_SORT)
        message(FATAL_ERROR "alpakaV_SORT_${_sort_option} requires alpakaV_SORT=ON.")
    endif()
endforeach()

if(alpakaV_SORT_THRUST_OMP AND alpakaV_SORT_THRUST_TBB)
    message(
        FATAL_ERROR
        "alpakaV_SORT_THRUST_OMP and alpakaV_SORT_THRUST_TBB configure different Thrust host systems; enable one "
        "per build target (Thrust configuration must be consistent across translation units)."
    )
endif()

if(alpakaV_SORT_ROCTHRUST AND (alpakaV_SORT_THRUST_OMP OR alpakaV_SORT_THRUST_TBB OR alpakaV_SORT_THRUST_CUDA))
    message(
        FATAL_ERROR
        "alpakaV_SORT_ROCTHRUST (rocThrust) cannot be combined with Thrust-based sort backends in one build: "
        "rocThrust ships its own Thrust headers and NVIDIA Thrust/rocThrust headers must never coexist in one "
        "translation unit or link set. Build HIP in a separate configuration."
    )
endif()

if(alpakaV_SORT_THRUST_CUDA AND NOT alpakaV_SORT_THRUST_OMP)
    message(
        FATAL_ERROR
        "alpakaV_SORT_THRUST_CUDA requires alpakaV_SORT_THRUST_OMP=ON for the verified HOST OMP DEVICE CUDA "
        "AlpakaSortThrust configuration."
    )
endif()

# Sorting backends need the matching bundled-alpaka device dependency enabled before alpaka's CMake runs so the
# device target, flags and libraries are created. Reject explicit inconsistent cache values instead of silently
# building without the device target.
if(alpakaV_SORT_THRUST_CUDA)
    if(DEFINED alpaka_DEP_CUDA AND NOT alpaka_DEP_CUDA)
        message(
            FATAL_ERROR
            "alpakaV_SORT_THRUST_CUDA=ON requires alpaka_DEP_CUDA=ON so the bundled alpaka provides the "
            "alpaka::cuda target. Remove -Dalpaka_DEP_CUDA=OFF or disable alpakaV_SORT_THRUST_CUDA."
        )
    endif()
    set(alpaka_DEP_CUDA ON CACHE BOOL "Enable the CUDA alpaka dependency (required by alpakaV_SORT_THRUST_CUDA)." FORCE)
endif()

if(alpakaV_SORT_THRUST_TBB)
    if(DEFINED alpaka_DEP_TBB AND NOT alpaka_DEP_TBB)
        message(
            FATAL_ERROR
            "alpakaV_SORT_THRUST_TBB=ON requires alpaka_DEP_TBB=ON so the bundled alpaka supports CpuTbbBlocks and "
            "the default executor can resolve to the TBB sorting backend. Remove -Dalpaka_DEP_TBB=OFF or disable "
            "alpakaV_SORT_THRUST_TBB."
        )
    endif()
    set(alpaka_DEP_TBB ON CACHE BOOL "Enable the TBB alpaka dependency (required by alpakaV_SORT_THRUST_TBB)." FORCE)
endif()

# ROCm location for the HIP Clang compiler (never hipcc); expose as a cache variable instead of a hardcoded path.
if(alpakaV_SORT_ROCTHRUST)
    set(alpakaV_ROCM_PATH
        "$ENV{ROCM_PATH}"
        CACHE PATH
        "ROCm installation root used to locate the HIP Clang compiler (never the hipcc wrapper)."
    )
    if(CMAKE_HIP_COMPILER)
        get_filename_component(_alpakaV_hip_compiler_name "${CMAKE_HIP_COMPILER}" NAME)
        if(_alpakaV_hip_compiler_name MATCHES "^hipcc")
            message(
                FATAL_ERROR
                "CMAKE_HIP_COMPILER='${CMAKE_HIP_COMPILER}' is the hipcc wrapper, which alpakaV_SORT_ROCTHRUST does "
                "not support. Configure the ROCm clang++ HIP compiler explicitly, for example "
                "-DCMAKE_HIP_COMPILER=<rocm root>/llvm/bin/clang++ (or set -DalpakaV_ROCM_PATH=<rocm root>)."
            )
        endif()
    elseif(alpakaV_ROCM_PATH)
        set(CMAKE_HIP_COMPILER
            "${alpakaV_ROCM_PATH}/llvm/bin/clang++"
            CACHE FILEPATH
            "HIP Clang compiler (never the hipcc wrapper)."
        )
    else()
        message(
            FATAL_ERROR
            "alpakaV_SORT_ROCTHRUST=ON requires a ROCm HIP compiler. Set -DalpakaV_ROCM_PATH=<rocm root> (uses "
            "<rocm root>/llvm/bin/clang++) or -DCMAKE_HIP_COMPILER=<rocm root>/llvm/bin/clang++. The hipcc wrapper "
            "is not supported."
        )
    endif()
    if(DEFINED alpaka_DEP_HIP AND NOT alpaka_DEP_HIP)
        message(
            FATAL_ERROR
            "alpakaV_SORT_ROCTHRUST=ON requires alpaka_DEP_HIP=ON so the bundled alpaka provides the alpaka::hip "
            "target. Remove -Dalpaka_DEP_HIP=OFF or disable alpakaV_SORT_ROCTHRUST."
        )
    endif()
    set(alpaka_DEP_HIP ON CACHE BOOL "Enable the HIP alpaka dependency (required by alpakaV_SORT_ROCTHRUST)." FORCE)
endif()

if(alpakaV_SORT_ONEDPL)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
        message(
            FATAL_ERROR
            "alpakaV_SORT_ONEDPL=ON requires the Intel oneAPI DPC++ compiler (icpx). Found C++ compiler "
            "'${CMAKE_CXX_COMPILER}' with id '${CMAKE_CXX_COMPILER_ID}'. Configure with -DCMAKE_CXX_COMPILER=icpx and "
            "source the oneAPI environment."
        )
    endif()
    if(DEFINED alpaka_DEP_ONEAPI AND NOT alpaka_DEP_ONEAPI)
        message(
            FATAL_ERROR
            "alpakaV_SORT_ONEDPL=ON requires alpaka_DEP_ONEAPI=ON so the bundled alpaka provides the alpaka::oneapi "
            "target. Remove -Dalpaka_DEP_ONEAPI=OFF or disable alpakaV_SORT_ONEDPL."
        )
    endif()
    set(alpaka_DEP_ONEAPI ON CACHE BOOL "Enable the oneAPI alpaka dependency (required by alpakaV_SORT_ONEDPL)." FORCE)
endif()

# Language enablement must happen in top-level scope before vendor targets and test sources are configured.
if(alpaka_DEP_HIP OR alpakaV_SORT_ROCTHRUST)
    enable_language(HIP)
endif()
if(alpakaV_SORT_ROCTHRUST)
    set(CMAKE_HIP_STANDARD 20)
endif()
if(alpaka_DEP_CUDA OR alpakaV_SORT_THRUST_CUDA)
    enable_language(CUDA)
endif()
if(alpakaV_SORT_THRUST_CUDA)
    set(CMAKE_CUDA_STANDARD 20)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/extern/alpaka/CMakeLists.txt")
    add_subdirectory(extern/alpaka)
else()
    FetchContent_Declare(
        alpaka
        GIT_REPOSITORY https://github.com/alpaka-group/alpaka.git
        GIT_TAG af77bd85f8df8ef814f03cc0cb4803c1f9d1b162
    )
    FetchContent_MakeAvailable(alpaka)
endif()

if(alpakaV_DEP_FFTW)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(FFTW3 REQUIRED IMPORTED_TARGET fftw3 fftw3f)
endif()

if(alpakaV_DEP_OPENBLAS)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(OPENBLAS REQUIRED IMPORTED_TARGET openblas)
endif()

if(alpakaV_DEP_CUFFT)
    find_package(CUDAToolkit REQUIRED)
endif()

if(alpakaV_DEP_CUBLAS)
    find_package(CUDAToolkit REQUIRED)
endif()

if(alpakaV_DEP_ROCFFT)
    find_package(
        rocfft
        REQUIRED
        CONFIG
        HINTS "$ENV{ROCM_PATH}" /opt/rocm /opt/rocm-6.3.4
        PATH_SUFFIXES lib/cmake/rocfft
    )
endif()

if(alpakaV_DEP_ROCBLAS)
    find_package(
        rocblas
        REQUIRED
        CONFIG
        HINTS "$ENV{ROCM_PATH}" /opt/rocm /opt/rocm-6.3.4
        PATH_SUFFIXES lib/cmake/rocblas
    )
endif()

if(alpakaV_DEP_ONEMKL)
    find_package(MKL REQUIRED CONFIG)
    if(NOT TARGET MKL::MKL_SYCL::DFT)
        message(FATAL_ERROR "Target MKL::MKL_SYCL::DFT is not available. You need OneApi MKL with TBB support.")
    endif()
endif()

add_library(alpakaVendor INTERFACE)
add_library(alpakaVendor::alpakaVendor ALIAS alpakaVendor)

target_compile_features(alpakaVendor INTERFACE cxx_std_20)
target_include_directories(
    alpakaVendor
    INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(alpakaVendor INTERFACE $<BUILD_INTERFACE:alpaka::alpaka>)
if(alpakaV_SORT)
    # Link the device target matching the selected sorting backend so consumers receive the device compile flags and
    # libraries. Installed consumers re-enable the same alpaka_DEP_* and append the target in
    # alpakaVendorConfig.cmake.in.
    if(alpakaV_SORT_THRUST_CUDA)
        if(NOT TARGET alpaka::cuda)
            message(FATAL_ERROR "alpakaV_SORT_THRUST_CUDA=ON requires the bundled alpaka target alpaka::cuda.")
        endif()
        target_link_libraries(alpakaVendor INTERFACE $<BUILD_INTERFACE:alpaka::cuda>)
    endif()
    if(alpakaV_SORT_ROCTHRUST)
        if(NOT TARGET alpaka::hip)
            message(FATAL_ERROR "alpakaV_SORT_ROCTHRUST=ON requires the bundled alpaka target alpaka::hip.")
        endif()
        target_link_libraries(alpakaVendor INTERFACE $<BUILD_INTERFACE:alpaka::hip>)
    endif()
    if(alpakaV_SORT_ONEDPL)
        if(NOT TARGET alpaka::oneapi)
            message(FATAL_ERROR "alpakaV_SORT_ONEDPL=ON requires the bundled alpaka target alpaka::oneapi.")
        endif()
        target_link_libraries(alpakaVendor INTERFACE $<BUILD_INTERFACE:alpaka::oneapi>)
    endif()
endif()
target_compile_definitions(
    alpakaVendor
    INTERFACE
        ALPAKAV_DEP_FFTW=$<BOOL:${alpakaV_DEP_FFTW}>
        ALPAKAV_DEP_OPENBLAS=$<BOOL:${alpakaV_DEP_OPENBLAS}>
        ALPAKAV_DEP_CUFFT=$<BOOL:${alpakaV_DEP_CUFFT}>
        ALPAKAV_DEP_CUBLAS=$<BOOL:${alpakaV_DEP_CUBLAS}>
        ALPAKAV_DEP_ROCFFT=$<BOOL:${alpakaV_DEP_ROCFFT}>
        ALPAKAV_DEP_ROCBLAS=$<BOOL:${alpakaV_DEP_ROCBLAS}>
        ALPAKAV_DEP_ONEMKL=$<BOOL:${alpakaV_DEP_ONEMKL}>
        ALPAKAV_SORT=$<BOOL:${alpakaV_SORT}>
        ALPAKAV_SORT_THRUST_OMP=$<BOOL:${alpakaV_SORT_THRUST_OMP}>
        ALPAKAV_SORT_THRUST_TBB=$<BOOL:${alpakaV_SORT_THRUST_TBB}>
        ALPAKAV_SORT_THRUST_CUDA=$<BOOL:${alpakaV_SORT_THRUST_CUDA}>
        ALPAKAV_SORT_ROCTHRUST=$<BOOL:${alpakaV_SORT_ROCTHRUST}>
        ALPAKAV_SORT_ONEDPL=$<BOOL:${alpakaV_SORT_ONEDPL}>
)
if(alpakaV_DEP_FFTW)
    target_link_libraries(alpakaVendor INTERFACE PkgConfig::FFTW3)
endif()
if(alpakaV_DEP_OPENBLAS)
    target_link_libraries(alpakaVendor INTERFACE PkgConfig::OPENBLAS)
endif()
if(alpakaV_DEP_CUFFT)
    target_link_libraries(alpakaVendor INTERFACE CUDA::cufft)
endif()
if(alpakaV_DEP_CUBLAS)
    target_link_libraries(alpakaVendor INTERFACE CUDA::cublas)
endif()
if(alpakaV_DEP_ROCFFT)
    target_link_libraries(alpakaVendor INTERFACE roc::rocfft)
endif()
if(alpakaV_DEP_ROCBLAS)
    target_link_libraries(alpakaVendor INTERFACE roc::rocblas)
endif()
if(alpakaV_DEP_ONEMKL)
    target_link_libraries(alpakaVendor INTERFACE MKL::MKL_SYCL::DFT)
    if(TARGET MKL::MKL_SYCL)
        target_link_libraries(alpakaVendor INTERFACE MKL::MKL_SYCL)
    endif()
endif()
if(alpakaV_SORT)
    # Thrust host OMP backend: no CUDA language, no CUDA library; OpenMP is the only extra runtime dependency.
    if(alpakaV_SORT_THRUST_OMP AND NOT alpakaV_SORT_THRUST_CUDA)
        find_package(OpenMP REQUIRED)
        find_package(Thrust REQUIRED CONFIG)
        thrust_create_target(AlpakaSortThrust HOST OMP DEVICE OMP)
        target_link_libraries(alpakaVendor INTERFACE AlpakaSortThrust OpenMP::OpenMP_CXX)
    endif()
    # Thrust host TBB backend. TBB is located through the user-provided TBB_DIR/CMAKE_PREFIX_PATH.
    if(alpakaV_SORT_THRUST_TBB)
        find_package(Thrust REQUIRED CONFIG)
        find_package(TBB CONFIG REQUIRED)
        thrust_create_target(AlpakaSortThrustTBB HOST TBB DEVICE TBB)
        target_link_libraries(alpakaVendor INTERFACE AlpakaSortThrustTBB)
    endif()
    # Thrust CUDA backend (mixed host OMP + CUDA; one target serves both OMP and CUDA translation units).
    if(alpakaV_SORT_THRUST_CUDA)
        find_package(OpenMP REQUIRED)
        find_package(Thrust REQUIRED CONFIG)
        thrust_create_target(AlpakaSortThrust HOST OMP DEVICE CUDA)
        target_link_libraries(alpakaVendor INTERFACE AlpakaSortThrust OpenMP::OpenMP_CXX)
        # Forward the host OpenMP flags to CUDA compilation when the OpenMP host runtime is available only through
        # this sorting configuration (alpaka_DEP_OMP may be OFF in a minimal CUDA+sort build).
        if(NOT alpaka_DEP_OMP)
            if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
                target_compile_options(alpakaVendor INTERFACE "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler -fopenmp>")
            elseif(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
                target_compile_options(alpakaVendor INTERFACE "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-fopenmp>")
            endif()
        endif()
    endif()
    # rocThrust HIP backend. The rocthrust package is located through CMAKE_PREFIX_PATH/rocthrust_DIR.
    if(alpakaV_SORT_ROCTHRUST)
        find_package(rocthrust REQUIRED CONFIG)
        target_link_libraries(alpakaVendor INTERFACE roc::rocthrust)
    endif()
    # oneDPL SYCL backend (CPU and Intel GPU). Configure with CMAKE_CXX_COMPILER=icpx and the oneAPI environment.
    if(alpakaV_SORT_ONEDPL)
        find_package(oneDPL REQUIRED CONFIG)
        target_link_libraries(alpakaVendor INTERFACE oneDPL)
    endif()
endif()

if(alpakaV_TESTS)
    include(CTest)
    enable_testing()
    add_subdirectory(test)
endif()

if(alpakaV_DOCS)
    add_subdirectory(doc)
endif()

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS alpakaVendor EXPORT alpakaVendorTargets)
install(EXPORT alpakaVendorTargets NAMESPACE alpakaVendor:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/alpakaVendor)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/alpakaVendorConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/alpakaVendorConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/alpakaVendorConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/alpakaVendor
)

install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/alpakaVendorConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/alpakaVendorConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/alpakaVendor
)
