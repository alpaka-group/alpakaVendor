/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

// Vendor sort backend availability. This header never includes a vendor header; it only derives availability from
// the CMake-provided option definitions, the active language mode and header presence.

// An enabled sorting backend must never silently degrade to throwing stubs because a vendor header is missing in one
// translation unit: when the language mode can use the backend and the header is absent, compilation fails with an
// actionable message. Translation units in another language mode (for example host C++ code in a mixed CUDA+OMP
// build) keep the documented stub that tells the caller to compile the call in the matching language mode.

// Mixed CUDA+OMP builds configure one Thrust target with THRUST_DEVICE_SYSTEM=CUDA. Only CUDA translation units
// may include those headers; host C++ translation units must not pull the device-system Thrust headers in.
#if defined(ALPAKAV_SORT_THRUST_OMP) && ALPAKAV_SORT_THRUST_OMP
#    if !__has_include(<thrust/sort.h>)
#        error                                                                                                        \
            "alpakaV_SORT_THRUST_OMP is enabled but <thrust/sort.h> is not available in this translation unit. Add the Thrust include directory or reconfigure with -DalpakaV_SORT_THRUST_OMP=OFF."
#    endif
#    if !(defined(ALPAKAV_SORT_THRUST_CUDA) && ALPAKAV_SORT_THRUST_CUDA)                                              \
        || (defined(ALPAKA_LANG_CUDA) && ALPAKA_LANG_CUDA)
#        define ALPAKAV_HAS_SORT_THRUST_OMP 1
#    else
#        define ALPAKAV_HAS_SORT_THRUST_OMP 0
#    endif
#else
#    define ALPAKAV_HAS_SORT_THRUST_OMP 0
#endif

#if defined(ALPAKAV_SORT_THRUST_TBB) && ALPAKAV_SORT_THRUST_TBB
#    if !__has_include(<thrust/sort.h>)
#        error                                                                                                        \
            "alpakaV_SORT_THRUST_TBB is enabled but <thrust/sort.h> is not available in this translation unit. Add the Thrust include directory or reconfigure with -DalpakaV_SORT_THRUST_TBB=OFF."
#    endif
#    define ALPAKAV_HAS_SORT_THRUST_TBB 1
#else
#    define ALPAKAV_HAS_SORT_THRUST_TBB 0
#endif

#if ALPAKAV_HAS_SORT_THRUST_OMP && ALPAKAV_HAS_SORT_THRUST_TBB
#    error "alpakaV_SORT_THRUST_OMP and alpakaV_SORT_THRUST_TBB configure different Thrust host systems and must " \
        "not be enabled in the same build."
#endif

#if defined(ALPAKAV_SORT_THRUST_CUDA) && ALPAKAV_SORT_THRUST_CUDA && defined(ALPAKA_LANG_CUDA) && ALPAKA_LANG_CUDA
#    if !__has_include(<thrust/sort.h>)
#        error                                                                                                        \
            "alpakaV_SORT_THRUST_CUDA is enabled in a CUDA translation unit but <thrust/sort.h> is not available. Add the CUDA Thrust include directory or reconfigure with -DalpakaV_SORT_THRUST_CUDA=OFF."
#    endif
#    define ALPAKAV_HAS_SORT_THRUST_CUDA 1
#else
#    define ALPAKAV_HAS_SORT_THRUST_CUDA 0
#endif

#if defined(ALPAKAV_SORT_ROCTHRUST) && ALPAKAV_SORT_ROCTHRUST && defined(ALPAKA_LANG_HIP) && ALPAKA_LANG_HIP
#    if !__has_include(<thrust/sort.h>)
#        error                                                                                                        \
            "alpakaV_SORT_ROCTHRUST is enabled in a HIP translation unit but <thrust/sort.h> is not available. Add the rocThrust include directory or reconfigure with -DalpakaV_SORT_ROCTHRUST=OFF."
#    endif
#    define ALPAKAV_HAS_SORT_ROCTHRUST 1
#else
#    define ALPAKAV_HAS_SORT_ROCTHRUST 0
#endif

#if defined(ALPAKAV_SORT_ONEDPL) && ALPAKAV_SORT_ONEDPL && defined(ALPAKA_LANG_ONEAPI) && ALPAKA_LANG_ONEAPI
#    if !__has_include(<oneapi/dpl/algorithm>)
#        error                                                                                                        \
            "alpakaV_SORT_ONEDPL is enabled in a DPC++ translation unit but <oneapi/dpl/algorithm> is not available. Add the oneDPL include directory or reconfigure with -DalpakaV_SORT_ONEDPL=OFF."
#    endif
#    define ALPAKAV_HAS_SORT_ONEDPL 1
#else
#    define ALPAKAV_HAS_SORT_ONEDPL 0
#endif
