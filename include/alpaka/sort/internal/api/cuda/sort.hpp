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
    /** Backend tag for the Thrust/CUDA device backend. */
    struct ThrustCudaBackendTag
    {
    };

    template<>
    struct BackendTraits<ThrustCudaBackendTag>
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
    struct ThrustGpuBackendInfo<ThrustCudaBackendTag>
    {
        static constexpr testing::Backend backend = testing::Backend::thrustCuda;
        static constexpr char const* name = "thrustCuda";
        static constexpr char const* api = "Cuda";
        static constexpr char const* executorName = "GpuCuda";
    };
} // namespace alpaka::sort::internal

#if ALPAKA_LANG_CUDA && ALPAKAV_HAS_SORT_THRUST_CUDA
#    include <thrust/execution_policy.h>
#    include <thrust/version.h>

#    include "alpaka/sort/internal/api/thrustDevice.hpp"

namespace alpaka::sort::internal::cuda_thrust
{
    [[nodiscard]] inline auto makePolicy(cudaStream_t stream)
    {
#    if defined(THRUST_VERSION) && THRUST_VERSION >= 200000
        return thrust::cuda::par_nosync.on(stream);
#    else
        return thrust::cuda::par.on(stream);
#    endif
    }
} // namespace alpaka::sort::internal::cuda_thrust

namespace alpaka::sort::internal
{
    template<typename T_DeviceKind, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortFn::Spec<alpaka::api::Cuda, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::GpuCuda,
        T_Descriptor descriptor,
        T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_Descriptor::writable, "alpaka::sort: sort requires a writable view descriptor.");
        thrustDeviceDispatchSort<ThrustCudaBackendTag, T_DeviceKind>(
            queue,
            descriptor,
            scope,
            stability,
            compare,
            [](cudaStream_t stream) { return cuda_thrust::makePolicy(stream); });
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_ValueDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortByKeyFn::Spec<alpaka::api::Cuda, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::GpuCuda,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> descriptor,
        T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(
            T_KeyDesc::writable && T_ValueDesc::writable,
            "alpaka::sort: sortByKey requires writable keys and values.");
        thrustDeviceDispatchSortByKey<ThrustCudaBackendTag, T_DeviceKind>(
            queue,
            descriptor,
            scope,
            stability,
            compare,
            [](cudaStream_t stream) { return cuda_thrust::makePolicy(stream); });
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_IndexDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        ArgsortFn::Spec<alpaka::api::Cuda, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::GpuCuda,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> descriptor,
        T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_IndexDesc::writable, "alpaka::sort: argsort requires writable indices.");
        thrustDeviceDispatchArgsort<ThrustCudaBackendTag, T_DeviceKind>(
            queue,
            descriptor,
            scope,
            stability,
            compare,
            [](cudaStream_t stream) { return cuda_thrust::makePolicy(stream); });
    }
} // namespace alpaka::sort::internal
#else
namespace alpaka::sort::internal
{
#    if ALPAKA_LANG_CUDA
#        define ALPAKAV_SORT_CUDA_STUB_MESSAGE                                                                        \
            "alpaka::sort: executor 'GpuCuda' requires the CUDA Thrust sorting backend, but alpakaVendor was built "  \
            "without alpakaV_SORT_THRUST_CUDA. Reconfigure with -DalpakaV_SORT_THRUST_CUDA=ON."
#    else
#        define ALPAKAV_SORT_CUDA_STUB_MESSAGE                                                                        \
            "alpaka::sort: executor 'GpuCuda' requires the CUDA Thrust sorting backend and must be called from a "    \
            "CUDA translation unit; alpakaVendor was built without alpakaV_SORT_THRUST_CUDA. Reconfigure with "       \
            "-DalpakaV_SORT_THRUST_CUDA=ON and compile the call in a CUDA translation unit."
#    endif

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

#    undef ALPAKAV_SORT_CUDA_STUB_MESSAGE
} // namespace alpaka::sort::internal
#endif
