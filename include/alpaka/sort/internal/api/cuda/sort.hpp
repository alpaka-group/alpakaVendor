/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <stdexcept>

#include "alpaka/sort/internal/api/config.hpp"
#include "alpaka/sort/internal/utility.hpp"

namespace alpaka::sort::internal
{
#if ALPAKA_LANG_CUDA
#    define ALPAKAV_SORT_CUDA_STUB_MESSAGE                                                                            \
        "alpaka::sort: executor 'GpuCuda' requires the CUDA Thrust sorting backend, but alpakaVendor was built "      \
        "without alpakaV_SORT_THRUST_CUDA. Reconfigure with -DalpakaV_SORT_THRUST_CUDA=ON."
#else
#    define ALPAKAV_SORT_CUDA_STUB_MESSAGE                                                                            \
        "alpaka::sort: executor 'GpuCuda' requires the CUDA Thrust sorting backend and must be called from a CUDA "   \
        "translation unit; alpakaVendor was built without alpakaV_SORT_THRUST_CUDA. Reconfigure with "                \
        "-DalpakaV_SORT_THRUST_CUDA=ON and compile the call in a CUDA translation unit."
#endif

    template<typename T_DeviceKind, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortFn::Spec<alpaka::api::Cuda, T_DeviceKind>,
        auto&&,
        alpaka::exec::GpuCuda,
        T_Descriptor,
        T_Scope,
        Stability,
        ComparatorWrapper<T_Compare>)
    {
        throw std::invalid_argument(ALPAKAV_SORT_CUDA_STUB_MESSAGE);
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_ValueDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortByKeyFn::Spec<alpaka::api::Cuda, T_DeviceKind>,
        auto&&,
        alpaka::exec::GpuCuda,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc>,
        T_Scope,
        Stability,
        ComparatorWrapper<T_Compare>)
    {
        throw std::invalid_argument(ALPAKAV_SORT_CUDA_STUB_MESSAGE);
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_IndexDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        ArgsortFn::Spec<alpaka::api::Cuda, T_DeviceKind>,
        auto&&,
        alpaka::exec::GpuCuda,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc>,
        T_Scope,
        Stability,
        ComparatorWrapper<T_Compare>)
    {
        throw std::invalid_argument(ALPAKAV_SORT_CUDA_STUB_MESSAGE);
    }

#undef ALPAKAV_SORT_CUDA_STUB_MESSAGE
} // namespace alpaka::sort::internal
