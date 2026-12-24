/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

// Vendor sort backend availability. This header never includes a vendor header; it only derives availability from
// the CMake-provided option definitions, the active language mode and header presence.

// Mixed CUDA+OMP builds configure one Thrust target with THRUST_DEVICE_SYSTEM=CUDA. Only CUDA translation units
// may include those headers; host C++ translation units must not pull the device-system Thrust headers in.
#if defined(ALPAKAV_SORT_THRUST_OMP) && ALPAKAV_SORT_THRUST_OMP && __has_include(<thrust/sort.h>)                 \
    && ( !(defined(ALPAKAV_SORT_THRUST_CUDA) && ALPAKAV_SORT_THRUST_CUDA)                                         \
         || (defined(ALPAKA_LANG_CUDA) && ALPAKA_LANG_CUDA) )
#    define ALPAKAV_HAS_SORT_THRUST_OMP 1
#else
#    define ALPAKAV_HAS_SORT_THRUST_OMP 0
#endif

#if defined(ALPAKAV_SORT_THRUST_TBB) && ALPAKAV_SORT_THRUST_TBB && __has_include(<thrust/sort.h>)
#    define ALPAKAV_HAS_SORT_THRUST_TBB 1
#else
#    define ALPAKAV_HAS_SORT_THRUST_TBB 0
#endif

#if ALPAKAV_HAS_SORT_THRUST_OMP && ALPAKAV_HAS_SORT_THRUST_TBB
#    error "alpakaV_SORT_THRUST_OMP and alpakaV_SORT_THRUST_TBB configure different Thrust host systems and must " \
        "not be enabled in the same build."
#endif

#if defined(ALPAKAV_SORT_THRUST_CUDA) && ALPAKAV_SORT_THRUST_CUDA && defined(ALPAKA_LANG_CUDA) && ALPAKA_LANG_CUDA    \
    && __has_include(<thrust/sort.h>)
#    define ALPAKAV_HAS_SORT_THRUST_CUDA 1
#else
#    define ALPAKAV_HAS_SORT_THRUST_CUDA 0
#endif

#if defined(ALPAKAV_SORT_ROCTHRUST) && ALPAKAV_SORT_ROCTHRUST && defined(ALPAKA_LANG_HIP) && ALPAKA_LANG_HIP          \
    && __has_include(<thrust/sort.h>)
#    define ALPAKAV_HAS_SORT_ROCTHRUST 1
#else
#    define ALPAKAV_HAS_SORT_ROCTHRUST 0
#endif

#if defined(ALPAKAV_SORT_ONEDPL) && ALPAKAV_SORT_ONEDPL && defined(ALPAKA_LANG_ONEAPI) && ALPAKA_LANG_ONEAPI          \
    && __has_include(<oneapi/dpl/algorithm>)
#    define ALPAKAV_HAS_SORT_ONEDPL 1
#else
#    define ALPAKAV_HAS_SORT_ONEDPL 0
#endif
