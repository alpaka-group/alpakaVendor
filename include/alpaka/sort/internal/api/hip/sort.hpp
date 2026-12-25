/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <stdexcept>
#include <type_traits>

#include "alpaka/sort/internal/api/config.hpp"
#include "alpaka/sort/internal/testing.hpp"
#include "alpaka/sort/internal/utility.hpp"

namespace alpaka::sort::internal
{
    /** Backend tag for the rocThrust/HIP device backend. */
    struct RocThrustBackendTag
    {
    };

    template<>
    struct BackendTraits<RocThrustBackendTag>
    {
        static constexpr bool supportsCustomIterators = true;
        static constexpr bool supportsZipIterators = true;
        static constexpr bool supportsDeviceAccessibleZip = true;
        static constexpr bool supportsArgsortPermutationIterator = true;
        static constexpr bool supportsStableSort = true;
        static constexpr Fp64Support fp64Support = Fp64Support::always;
    };

    template<typename T_BackendTag>
    struct ThrustGpuBackendInfo;

    template<>
    struct ThrustGpuBackendInfo<RocThrustBackendTag>
    {
        static constexpr testing::Backend backend = testing::Backend::rocThrust;
        static constexpr char const* name = "rocThrust";
        static constexpr char const* api = "Hip";
        static constexpr char const* executorName = "GpuHip";
    };
} // namespace alpaka::sort::internal

#if ALPAKA_LANG_HIP && ALPAKAV_HAS_SORT_ROCTHRUST
#    include <thrust/execution_policy.h>
#    include <thrust/sort.h>
#    include <thrust/version.h>

#    include "alpaka/sort/internal/api/thrustDevice.hpp"

namespace alpaka::sort::internal::roc_thrust
{
    template<typename T_Stream>
    [[nodiscard]] inline auto makePolicy(T_Stream stream)
    {
#    if defined(THRUST_VERSION) && THRUST_VERSION >= 200000
        return thrust::hip::par_nosync.on(stream);
#    else
        return thrust::hip::par.on(stream);
#    endif
    }
} // namespace alpaka::sort::internal::roc_thrust

namespace alpaka::sort::internal
{
    template<typename T_DeviceKind, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortFn::Spec<alpaka::api::Hip, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::GpuHip,
        T_Descriptor descriptor,
        T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_Descriptor::writable, "alpaka::sort: sort requires a writable view descriptor.");
        thrustDeviceDispatchSort<RocThrustBackendTag, T_DeviceKind>(
            queue,
            descriptor,
            scope,
            stability,
            compare,
            [](auto stream) { return roc_thrust::makePolicy(stream); });
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_ValueDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortByKeyFn::Spec<alpaka::api::Hip, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::GpuHip,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> descriptor,
        T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(
            T_KeyDesc::writable && T_ValueDesc::writable,
            "alpaka::sort: sortByKey requires writable keys and values.");
        thrustDeviceDispatchSortByKey<RocThrustBackendTag, T_DeviceKind>(
            queue,
            descriptor,
            scope,
            stability,
            compare,
            [](auto stream) { return roc_thrust::makePolicy(stream); });
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_IndexDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        ArgsortFn::Spec<alpaka::api::Hip, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::GpuHip,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> descriptor,
        T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_IndexDesc::writable, "alpaka::sort: argsort requires writable indices.");
        thrustDeviceDispatchArgsort<RocThrustBackendTag, T_DeviceKind>(
            queue,
            descriptor,
            scope,
            stability,
            compare,
            [](auto stream) { return roc_thrust::makePolicy(stream); });
    }
} // namespace alpaka::sort::internal
#else
namespace alpaka::sort::internal
{
#    if ALPAKA_LANG_HIP
#        define ALPAKAV_SORT_HIP_STUB_MESSAGE                                                                         \
            "alpaka::sort: executor 'GpuHip' requires the rocThrust sorting backend, but alpakaVendor was built "     \
            "without alpakaV_SORT_ROCTHRUST. Reconfigure with -DalpakaV_SORT_ROCTHRUST=ON."
#    else
#        define ALPAKAV_SORT_HIP_STUB_MESSAGE                                                                         \
            "alpaka::sort: executor 'GpuHip' requires the rocThrust sorting backend and must be called from a HIP "   \
            "translation unit; alpakaVendor was built without alpakaV_SORT_ROCTHRUST. Reconfigure with "              \
            "-DalpakaV_SORT_ROCTHRUST=ON and compile the call in a HIP translation unit."
#    endif

    template<typename T_DeviceKind, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortFn::Spec<alpaka::api::Hip, T_DeviceKind>,
        auto&&,
        alpaka::exec::GpuHip,
        T_Descriptor,
        T_Scope,
        Stability,
        ComparatorWrapper<T_Compare>)
    {
        throw std::invalid_argument(ALPAKAV_SORT_HIP_STUB_MESSAGE);
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_ValueDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortByKeyFn::Spec<alpaka::api::Hip, T_DeviceKind>,
        auto&&,
        alpaka::exec::GpuHip,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc>,
        T_Scope,
        Stability,
        ComparatorWrapper<T_Compare>)
    {
        throw std::invalid_argument(ALPAKAV_SORT_HIP_STUB_MESSAGE);
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_IndexDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        ArgsortFn::Spec<alpaka::api::Hip, T_DeviceKind>,
        auto&&,
        alpaka::exec::GpuHip,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc>,
        T_Scope,
        Stability,
        ComparatorWrapper<T_Compare>)
    {
        throw std::invalid_argument(ALPAKAV_SORT_HIP_STUB_MESSAGE);
    }

#    undef ALPAKAV_SORT_HIP_STUB_MESSAGE
} // namespace alpaka::sort::internal
#endif
