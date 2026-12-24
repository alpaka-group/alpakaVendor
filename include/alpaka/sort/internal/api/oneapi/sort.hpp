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
#if ALPAKA_LANG_ONEAPI
#    define ALPAKAV_SORT_ONEAPI_STUB_MESSAGE                                                                          \
        "alpaka::sort: executor 'OneApi' requires the oneDPL sorting backend, but alpakaVendor was built without "    \
        "alpakaV_SORT_ONEDPL. Reconfigure with -DalpakaV_SORT_ONEDPL=ON."
#else
#    define ALPAKAV_SORT_ONEAPI_STUB_MESSAGE                                                                          \
        "alpaka::sort: executor 'OneApi' requires the oneDPL sorting backend and must be called from a DPC++ "        \
        "translation unit; alpakaVendor was built without alpakaV_SORT_ONEDPL. Reconfigure with "                     \
        "-DalpakaV_SORT_ONEDPL=ON and compile the call in a DPC++ translation unit."
#endif

    template<typename T_DeviceKind, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortFn::Spec<alpaka::api::OneApi, T_DeviceKind>,
        auto&&,
        alpaka::exec::OneApi,
        T_Descriptor,
        T_Scope,
        Stability,
        ComparatorWrapper<T_Compare>)
    {
        throw std::invalid_argument(ALPAKAV_SORT_ONEAPI_STUB_MESSAGE);
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_ValueDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortByKeyFn::Spec<alpaka::api::OneApi, T_DeviceKind>,
        auto&&,
        alpaka::exec::OneApi,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc>,
        T_Scope,
        Stability,
        ComparatorWrapper<T_Compare>)
    {
        throw std::invalid_argument(ALPAKAV_SORT_ONEAPI_STUB_MESSAGE);
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_IndexDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        ArgsortFn::Spec<alpaka::api::OneApi, T_DeviceKind>,
        auto&&,
        alpaka::exec::OneApi,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc>,
        T_Scope,
        Stability,
        ComparatorWrapper<T_Compare>)
    {
        throw std::invalid_argument(ALPAKAV_SORT_ONEAPI_STUB_MESSAGE);
    }

#undef ALPAKAV_SORT_ONEAPI_STUB_MESSAGE
} // namespace alpaka::sort::internal
