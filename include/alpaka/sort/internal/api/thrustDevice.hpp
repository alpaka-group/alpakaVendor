/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "alpaka/sort/internal/api/config.hpp"
#include "alpaka/sort/internal/iterator.hpp"
#include "alpaka/sort/internal/layout.hpp"
#include "alpaka/sort/internal/testing.hpp"
#include "alpaka/sort/internal/utility.hpp"
#include "alpaka/sort/internal/workspace.hpp"

// This header is only included from the real CUDA/HIP backend branches after the backend header selected the
// corresponding Thrust system. It never selects a system on its own.
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

namespace alpaka::sort::internal
{
    /** Per-call scratch workspaces for device Thrust backends.
     *
     * Every member is default constructed (empty) unless the selected path needs it; ``keepAlive()`` enqueues the
     * deferred release markers after the sorting work on the same queue.
     */
    struct ThrustDeviceWorkspaces
    {
        Workspace keys;
        Workspace values;
        Workspace permutation;

        void keepAlive() const
        {
            keys.keepAlive();
            values.keepAlive();
            permutation.keepAlive();
        }
    };
} // namespace alpaka::sort::internal

namespace alpaka::sort::internal::thrust_device
{
    /** Key-only comparator that unwraps a zipped key/value record or reference. */
    template<typename T_Compare>
    struct PairKeyCompare
    {
        T_Compare compare;

        template<typename T_A, typename T_B>
        ALPAKA_FN_HOST_ACC bool operator()(T_A const& a, T_B const& b) const
        {
            return compare(a.key, b.key);
        }
    };

    /** Functor writing index zero to every axis slice base of an along-argsort descriptor. */
    template<typename T_IndexDesc, unsigned T_Axis>
    struct SliceBaseZeroFunctor
    {
        T_IndexDesc indices;

        ALPAKA_FN_HOST_ACC void operator()(std::size_t slice) const
        {
            *sliceBase<T_Axis>(indices, slice) = typename T_IndexDesc::element_type{0};
        }
    };

    template<typename T_Key, typename T_Compare>
    [[nodiscard]] constexpr auto makeNativeComparator(T_Compare const& compare)
    {
        using Compare = std::remove_cv_t<T_Compare>;
        if constexpr(std::same_as<Compare, alpaka::sort::Less>)
        {
            if constexpr(std::is_floating_point_v<T_Key>)
                return NativeLess<T_Key>{};
            else
                return thrust::less<T_Key>{};
        }
        else if constexpr(std::same_as<Compare, alpaka::sort::Greater>)
        {
            if constexpr(std::is_floating_point_v<T_Key>)
                return NativeGreater<T_Key>{};
            else
                return thrust::greater<T_Key>{};
        }
        else
            return compare;
    }

    template<typename T_Policy, typename T_Iterator, typename T_Compare>
    inline void thrustSortRange(
        T_Policy const& policy,
        T_Iterator first,
        std::ptrdiff_t count,
        Stability stability,
        T_Compare const& compare)
    {
        if(stability == Stability::stable)
            thrust::stable_sort(policy, first, first + count, compare);
        else
            thrust::sort(policy, first, first + count, compare);
    }

    template<typename T_Policy, typename T_Key, typename T_Value, typename T_Compare>
    inline void thrustSortByKeyRange(
        T_Policy const& policy,
        T_Key* keys,
        T_Value* values,
        std::ptrdiff_t count,
        Stability stability,
        T_Compare const& compare)
    {
        if(stability == Stability::stable)
            thrust::stable_sort_by_key(policy, keys, keys + count, values, compare);
        else
            thrust::sort_by_key(policy, keys, keys + count, values, compare);
    }

    template<typename T_Descriptor>
    [[nodiscard]] inline auto logicalBegin(T_Descriptor const& descriptor)
    {
        return LogicalIterator<typename T_Descriptor::value_type, T_Descriptor::rank>{descriptor, 0};
    }

    template<typename T_Policy, typename T_Descriptor, typename T_Dest>
    inline void gatherLogical(
        T_Policy const& policy,
        T_Descriptor const& descriptor,
        std::size_t count,
        T_Dest* destination)
    {
        auto first = logicalBegin(descriptor);
        thrust::copy(policy, first, first + static_cast<std::ptrdiff_t>(count), destination);
    }

    template<typename T_Policy, typename T_Source, typename T_Descriptor>
    inline void scatterLogical(
        T_Policy const& policy,
        T_Source const* source,
        std::size_t count,
        T_Descriptor const& descriptor)
    {
        auto first = logicalBegin(descriptor);
        thrust::copy(policy, source, source + static_cast<std::ptrdiff_t>(count), first);
    }

    template<typename T_Policy, typename T_Value, typename T_Dest>
    inline void gatherStrided(
        T_Policy const& policy,
        T_Value* base,
        std::ptrdiff_t stride,
        std::size_t count,
        T_Dest* destination)
    {
        using It = StridedIterator<T_Value>;
        It first{base, stride, 0};
        thrust::copy(policy, first, first + static_cast<std::ptrdiff_t>(count), destination);
    }

    template<typename T_Policy, typename T_Source, typename T_Value>
    inline void scatterStrided(
        T_Policy const& policy,
        T_Source const* source,
        std::size_t count,
        T_Value* base,
        std::ptrdiff_t stride)
    {
        using It = StridedIterator<T_Value>;
        It first{base, stride, 0};
        thrust::copy(policy, source, source + static_cast<std::ptrdiff_t>(count), first);
    }

    template<typename T_Policy, typename T_Descriptor, typename T_Compare>
    inline void executeSortAll(
        T_Policy const& policy,
        T_Descriptor const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path,
        ThrustDeviceWorkspaces const& workspaces)
    {
        using Key = typename T_Descriptor::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.count);

        if(path == testing::Path::contiguousPointer)
        {
            thrustSortRange(policy, descriptor.data, count, stability, nativeCompare);
        }
        else if(path == testing::Path::adapter)
        {
            auto first = logicalBegin(descriptor);
            thrustSortRange(policy, first, count, stability, nativeCompare);
        }
        else
        {
            Key* buffer = workspaces.keys.typed<Key>();
            gatherLogical(policy, descriptor, descriptor.count, buffer);
            thrustSortRange(policy, buffer, count, stability, nativeCompare);
            scatterLogical(policy, buffer, descriptor.count, descriptor);
        }
    }

    template<unsigned T_Axis, typename T_Policy, typename T_Descriptor, typename T_Compare>
    inline void executeSortAlong(
        T_Policy const& policy,
        T_Descriptor const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path,
        ThrustDeviceWorkspaces const& workspaces)
    {
        using Key = typename T_Descriptor::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const geometry = sliceGeometry<T_Axis>(descriptor);
        auto const sliceLength = static_cast<std::ptrdiff_t>(geometry.sliceLength);
        auto const sliceStride = static_cast<std::ptrdiff_t>(geometry.sliceStride);

        if(path == testing::Path::sliceLoopContiguous)
        {
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
                thrustSortRange(policy, sliceBase<T_Axis>(descriptor, slice), sliceLength, stability, nativeCompare);
        }
        else if(path == testing::Path::sliceLoopAdapter)
        {
            using KeyIt = StridedIterator<typename T_Descriptor::value_type>;
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
            {
                KeyIt first{sliceBase<T_Axis>(descriptor, slice), sliceStride, 0};
                thrustSortRange(policy, first, sliceLength, stability, nativeCompare);
            }
        }
        else
        {
            Key* buffer = workspaces.keys.typed<Key>();
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
            {
                auto* base = sliceBase<T_Axis>(descriptor, slice);
                gatherStrided(policy, base, sliceStride, geometry.sliceLength, buffer);
                thrustSortRange(policy, buffer, sliceLength, stability, nativeCompare);
                scatterStrided(policy, buffer, geometry.sliceLength, base, sliceStride);
            }
        }
    }

    template<typename T_Policy, typename T_KeyDesc, typename T_ValueDesc, typename T_Compare>
    inline void executeSortByKeyAll(
        T_Policy const& policy,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path,
        ThrustDeviceWorkspaces const& workspaces)
    {
        using Key = typename T_KeyDesc::element_type;
        using Value = typename T_ValueDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.keys.count);
        auto const keyCompare = PairKeyCompare<std::decay_t<decltype(nativeCompare)>>{nativeCompare};

        if(path == testing::Path::contiguousPointer)
        {
            thrustSortByKeyRange(
                policy,
                descriptor.keys.data,
                descriptor.values.data,
                count,
                stability,
                nativeCompare);
        }
        else if(path == testing::Path::adapter)
        {
            using KeyIt = LogicalIterator<typename T_KeyDesc::value_type, T_KeyDesc::rank>;
            using ValueIt = LogicalIterator<typename T_ValueDesc::value_type, T_ValueDesc::rank>;
            ZipIterator<KeyIt, ValueIt> first{KeyIt{descriptor.keys, 0}, ValueIt{descriptor.values, 0}};
            thrustSortRange(policy, first, count, stability, keyCompare);
        }
        else
        {
            Key* keyBuffer = workspaces.keys.typed<Key>();
            Value* valueBuffer = workspaces.values.typed<Value>();
            gatherLogical(policy, descriptor.keys, descriptor.keys.count, keyBuffer);
            gatherLogical(policy, descriptor.values, descriptor.values.count, valueBuffer);
            thrustSortByKeyRange(policy, keyBuffer, valueBuffer, count, stability, nativeCompare);
            scatterLogical(policy, keyBuffer, descriptor.keys.count, descriptor.keys);
            scatterLogical(policy, valueBuffer, descriptor.values.count, descriptor.values);
        }
    }

    template<unsigned T_Axis, typename T_Policy, typename T_KeyDesc, typename T_ValueDesc, typename T_Compare>
    inline void executeSortByKeyAlong(
        T_Policy const& policy,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path,
        ThrustDeviceWorkspaces const& workspaces)
    {
        using Key = typename T_KeyDesc::element_type;
        using Value = typename T_ValueDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const keyGeometry = sliceGeometry<T_Axis>(descriptor.keys);
        auto const valueGeometry = sliceGeometry<T_Axis>(descriptor.values);
        auto const sliceLength = static_cast<std::ptrdiff_t>(keyGeometry.sliceLength);
        auto const keyStride = static_cast<std::ptrdiff_t>(keyGeometry.sliceStride);
        auto const valueStride = static_cast<std::ptrdiff_t>(valueGeometry.sliceStride);
        auto const keyCompare = PairKeyCompare<std::decay_t<decltype(nativeCompare)>>{nativeCompare};

        if(path == testing::Path::sliceLoopContiguous)
        {
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                thrustSortByKeyRange(
                    policy,
                    sliceBase<T_Axis>(descriptor.keys, slice),
                    sliceBase<T_Axis>(descriptor.values, slice),
                    sliceLength,
                    stability,
                    nativeCompare);
            }
        }
        else if(path == testing::Path::sliceLoopAdapter)
        {
            using KeyIt = StridedIterator<typename T_KeyDesc::value_type>;
            using ValueIt = StridedIterator<typename T_ValueDesc::value_type>;
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                KeyIt keyIt{sliceBase<T_Axis>(descriptor.keys, slice), keyStride, 0};
                ValueIt valueIt{sliceBase<T_Axis>(descriptor.values, slice), valueStride, 0};
                ZipIterator<KeyIt, ValueIt> first{keyIt, valueIt};
                thrustSortRange(policy, first, sliceLength, stability, keyCompare);
            }
        }
        else
        {
            Key* keyBuffer = workspaces.keys.typed<Key>();
            Value* valueBuffer = workspaces.values.typed<Value>();
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* valueBase = sliceBase<T_Axis>(descriptor.values, slice);
                gatherStrided(policy, keyBase, keyStride, keyGeometry.sliceLength, keyBuffer);
                gatherStrided(policy, valueBase, valueStride, valueGeometry.sliceLength, valueBuffer);
                thrustSortByKeyRange(policy, keyBuffer, valueBuffer, sliceLength, stability, nativeCompare);
                scatterStrided(policy, keyBuffer, keyGeometry.sliceLength, keyBase, keyStride);
                scatterStrided(policy, valueBuffer, valueGeometry.sliceLength, valueBase, valueStride);
            }
        }
    }

    template<typename T_Policy, typename T_KeyDesc, typename T_IndexDesc, typename T_Compare>
    inline void executeArgsortAll(
        T_Policy const& policy,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path,
        ThrustDeviceWorkspaces const& workspaces)
    {
        using Key = typename T_KeyDesc::element_type;
        using Index = typename T_IndexDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.keys.count);

        auto sortIndices = [&](auto keyIterator)
        {
            using KeyIt = std::decay_t<decltype(keyIterator)>;
            IndirectCompare<KeyIt, std::decay_t<decltype(nativeCompare)>> indirect{keyIterator, nativeCompare};
            if(descriptor.indices.contiguous)
            {
                Index* indexBase = descriptor.indices.data;
                thrust::sequence(policy, indexBase, indexBase + count, Index{0});
                thrustSortRange(policy, indexBase, count, stability, indirect);
            }
            else
            {
                Index* permutation = workspaces.permutation.typed<Index>();
                thrust::sequence(policy, permutation, permutation + count, Index{0});
                thrustSortRange(policy, permutation, count, stability, indirect);
                scatterLogical(policy, permutation, descriptor.keys.count, descriptor.indices);
            }
        };

        if(path == testing::Path::argsortDirect)
        {
            sortIndices(descriptor.keys.data);
        }
        else if(path == testing::Path::argsortIndirect)
        {
            if(descriptor.keys.contiguous)
            {
                sortIndices(descriptor.keys.data);
            }
            else
            {
                using KeyIt = LogicalIterator<typename T_KeyDesc::value_type, T_KeyDesc::rank>;
                sortIndices(KeyIt{descriptor.keys, 0});
            }
        }
        else
        {
            Key* keyBuffer = workspaces.keys.typed<Key>();
            Index* permutation = workspaces.permutation.typed<Index>();
            gatherLogical(policy, descriptor.keys, descriptor.keys.count, keyBuffer);
            thrust::sequence(policy, permutation, permutation + count, Index{0});
            IndirectCompare<Key const*, std::decay_t<decltype(nativeCompare)>> indirect{keyBuffer, nativeCompare};
            thrustSortRange(policy, permutation, count, stability, indirect);
            scatterLogical(policy, permutation, descriptor.keys.count, descriptor.indices);
        }
    }

    template<unsigned T_Axis, typename T_Policy, typename T_KeyDesc, typename T_IndexDesc, typename T_Compare>
    inline void executeArgsortAlong(
        T_Policy const& policy,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path,
        ThrustDeviceWorkspaces const& workspaces)
    {
        using Key = typename T_KeyDesc::element_type;
        using Index = typename T_IndexDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const keyGeometry = sliceGeometry<T_Axis>(descriptor.keys);
        auto const indexGeometry = sliceGeometry<T_Axis>(descriptor.indices);
        auto const sliceLength = static_cast<std::ptrdiff_t>(keyGeometry.sliceLength);
        auto const keyStride = static_cast<std::ptrdiff_t>(keyGeometry.sliceStride);
        auto const indexStride = static_cast<std::ptrdiff_t>(indexGeometry.sliceStride);

        if(path == testing::Path::argsortDirect)
        {
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                thrust::sequence(policy, indexBase, indexBase + sliceLength, Index{0});
                IndirectCompare<decltype(keyBase), std::decay_t<decltype(nativeCompare)>> indirect{
                    keyBase,
                    nativeCompare};
                thrustSortRange(policy, indexBase, sliceLength, stability, indirect);
            }
        }
        else if(path == testing::Path::argsortIndirect)
        {
            auto processSlice = [&](auto keyIterator, std::size_t slice)
            {
                using KeyIt = std::decay_t<decltype(keyIterator)>;
                IndirectCompare<KeyIt, std::decay_t<decltype(nativeCompare)>> indirect{keyIterator, nativeCompare};
                auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                if(indexGeometry.sliceStride == 1u)
                {
                    thrust::sequence(policy, indexBase, indexBase + sliceLength, Index{0});
                    thrustSortRange(policy, indexBase, sliceLength, stability, indirect);
                }
                else
                {
                    Index* permutation = workspaces.permutation.typed<Index>();
                    thrust::sequence(policy, permutation, permutation + sliceLength, Index{0});
                    thrustSortRange(policy, permutation, sliceLength, stability, indirect);
                    scatterStrided(policy, permutation, keyGeometry.sliceLength, indexBase, indexStride);
                }
            };

            if(keyGeometry.sliceStride == 1u)
            {
                for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
                    processSlice(sliceBase<T_Axis>(descriptor.keys, slice), slice);
            }
            else
            {
                using KeyIt = StridedIterator<typename T_KeyDesc::value_type>;
                for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
                {
                    KeyIt first{sliceBase<T_Axis>(descriptor.keys, slice), keyStride, 0};
                    processSlice(first, slice);
                }
            }
        }
        else
        {
            Key* keyBuffer = workspaces.keys.typed<Key>();
            Index* permutation = workspaces.permutation.typed<Index>();
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                gatherStrided(policy, keyBase, keyStride, keyGeometry.sliceLength, keyBuffer);
                thrust::sequence(policy, permutation, permutation + sliceLength, Index{0});
                IndirectCompare<Key const*, std::decay_t<decltype(nativeCompare)>> indirect{keyBuffer, nativeCompare};
                thrustSortRange(policy, permutation, sliceLength, stability, indirect);
                scatterStrided(policy, permutation, keyGeometry.sliceLength, indexBase, indexStride);
            }
        }
    }

    template<typename T_Policy, typename T_Scope, typename T_IndexDesc>
    inline void executeTrivialIndexZero(T_Policy const& policy, T_IndexDesc const& indices)
    {
        using Index = typename T_IndexDesc::element_type;
        if constexpr(T_Scope::isAlong)
        {
            auto const geometry = sliceGeometry<T_Scope::axis>(indices);
            auto const begin = thrust::counting_iterator<std::size_t>(0u);
            thrust::for_each(
                policy,
                begin,
                begin + static_cast<std::ptrdiff_t>(geometry.sliceCount),
                SliceBaseZeroFunctor<T_IndexDesc, T_Scope::axis>{indices});
        }
        else
        {
            Index* base = indices.data + indices.offset(0u);
            thrust::fill(policy, base, base + 1, Index{0});
        }
    }
} // namespace alpaka::sort::internal::thrust_device

namespace alpaka::sort::internal
{
    /** Shared dispatch for the CUDA/HIP Thrust backends.
     *
     * @tparam T_BackendTag backend-specific tag defining ``BackendTraits`` and ``ThrustGpuBackendInfo``.
     */
    template<
        typename T_BackendTag,
        typename T_DeviceKind,
        typename T_Queue,
        typename T_Descriptor,
        typename T_Scope,
        typename T_Compare,
        typename T_MakePolicy>
    void thrustDeviceDispatchSort(
        T_Queue&& queue,
        T_Descriptor descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare,
        T_MakePolicy const& makePolicy)
    {
        using Traits = BackendTraits<T_BackendTag>;
        using Info = ThrustGpuBackendInfo<T_BackendTag>;
        std::uintptr_t const nativeHandle = testing::nativeHandleToken(queue.getNativeHandle());
        testing::Family const family
            = stability == Stability::stable ? testing::Family::stableSort : testing::Family::sort;
        testing::Path path{};
        if constexpr(T_Scope::isAlong)
        {
            auto const geometry = sliceGeometry<T_Scope::axis>(descriptor);
            if(descriptor.count == 0u || geometry.sliceCount == 0u || geometry.sliceLength <= 1u)
                return;
            auto const override_ = testing::pathOverride();
            if(override_ == testing::PathOverride::forcePacking)
                path = testing::Path::sliceLoopPacked;
            else if(override_ == testing::PathOverride::forceAdapter)
            {
                if constexpr(!Traits::supportsCustomIterators)
                    throw std::invalid_argument(
                        forcedAdapterUnsupportedMessage(testing::familyOperationName(family), Info::name));
                path = testing::Path::sliceLoopAdapter;
            }
            else
            {
                if(geometry.sliceContiguous)
                    path = testing::Path::sliceLoopContiguous;
                else if constexpr(Traits::supportsCustomIterators)
                    path = testing::Path::sliceLoopAdapter;
                else
                    path = testing::Path::sliceLoopPacked;
            }
        }
        else
        {
            if(descriptor.count <= 1u)
                return;
            auto const override_ = testing::pathOverride();
            if(override_ == testing::PathOverride::forcePacking)
                path = testing::Path::packed;
            else if(override_ == testing::PathOverride::forceAdapter)
            {
                if constexpr(!Traits::supportsCustomIterators)
                    throw std::invalid_argument(
                        forcedAdapterUnsupportedMessage(testing::familyOperationName(family), Info::name));
                path = testing::Path::adapter;
            }
            else
            {
                if(descriptor.contiguous)
                    path = testing::Path::contiguousPointer;
                else if constexpr(Traits::supportsCustomIterators)
                    path = testing::Path::adapter;
                else
                    path = testing::Path::packed;
            }
        }

        std::size_t const sliceCount = [&]() -> std::size_t
        {
            if constexpr(T_Scope::isAlong)
                return sliceGeometry<T_Scope::axis>(descriptor).sliceCount;
            else
                return 1u;
        }();

        testing::emit(
            testing::DispatchRecord{
                .family = family,
                .backend = Info::backend,
                .path = path,
                .api = Info::api,
                .deviceKind = deviceKindName<T_DeviceKind>(),
                .executor = Info::executorName,
                .rank = T_Descriptor::rank,
                .along = T_Scope::isAlong,
                .axis = scopeAxis<T_Scope>(),
                .keysContiguous = descriptor.contiguous,
                .valuesContiguous = true,
                .elements = descriptor.count,
                .sliceCount = sliceCount,
                .nativeHandle = nativeHandle});

        using Key = typename T_Descriptor::element_type;
        char const* const opName = testing::familyOperationName(family);
        ThrustDeviceWorkspaces workspaces{};
        if(path == testing::Path::packed)
            workspaces.keys = Workspace::allocate<Key>(queue, descriptor.count, opName, "sort packing");
        else if constexpr(T_Scope::isAlong)
        {
            if(path == testing::Path::sliceLoopPacked)
                workspaces.keys = Workspace::allocate<Key>(
                    queue,
                    sliceGeometry<T_Scope::axis>(descriptor).sliceLength,
                    opName,
                    "sort slice packing");
        }

        queue.enqueueNativeFn(
            [descriptor, stability, compare, path, workspaces, makePolicy](auto nativeStream)
            {
                auto policy = makePolicy(nativeStream);
                if constexpr(T_Scope::isAlong)
                    thrust_device::executeSortAlong<T_Scope::axis>(
                        policy,
                        descriptor,
                        stability,
                        compare,
                        path,
                        workspaces);
                else
                    thrust_device::executeSortAll(policy, descriptor, stability, compare, path, workspaces);
            });
        workspaces.keepAlive();
    }

    template<
        typename T_BackendTag,
        typename T_DeviceKind,
        typename T_Queue,
        typename T_KeyDesc,
        typename T_ValueDesc,
        typename T_Scope,
        typename T_Compare,
        typename T_MakePolicy>
    void thrustDeviceDispatchSortByKey(
        T_Queue&& queue,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare,
        T_MakePolicy const& makePolicy)
    {
        using Traits = BackendTraits<T_BackendTag>;
        using Info = ThrustGpuBackendInfo<T_BackendTag>;
        std::uintptr_t const nativeHandle = testing::nativeHandleToken(queue.getNativeHandle());
        testing::Family const family
            = stability == Stability::stable ? testing::Family::stableSortByKey : testing::Family::sortByKey;
        testing::Path path{};
        std::size_t sliceCount = 1u;
        if constexpr(T_Scope::isAlong)
        {
            auto const keyGeometry = sliceGeometry<T_Scope::axis>(descriptor.keys);
            if(descriptor.keys.count == 0u || keyGeometry.sliceCount == 0u || keyGeometry.sliceLength <= 1u)
                return;
            sliceCount = keyGeometry.sliceCount;
            auto const valueGeometry = sliceGeometry<T_Scope::axis>(descriptor.values);
            auto const override_ = testing::pathOverride();
            if(override_ == testing::PathOverride::forcePacking)
                path = testing::Path::sliceLoopPacked;
            else if(override_ == testing::PathOverride::forceAdapter)
            {
                if constexpr(!Traits::supportsZipIterators)
                    throw std::invalid_argument(
                        forcedAdapterUnsupportedMessage(testing::familyOperationName(family), Info::name));
                path = testing::Path::sliceLoopAdapter;
            }
            else if(keyGeometry.sliceStride == 1u && valueGeometry.sliceStride == 1u)
                path = testing::Path::sliceLoopContiguous;
            else if constexpr(Traits::supportsZipIterators)
                path = testing::Path::sliceLoopAdapter;
            else
                path = testing::Path::sliceLoopPacked;
        }
        else
        {
            if(descriptor.keys.count <= 1u)
                return;
            auto const override_ = testing::pathOverride();
            if(override_ == testing::PathOverride::forcePacking)
                path = testing::Path::packed;
            else if(override_ == testing::PathOverride::forceAdapter)
            {
                if constexpr(!Traits::supportsZipIterators)
                    throw std::invalid_argument(
                        forcedAdapterUnsupportedMessage(testing::familyOperationName(family), Info::name));
                path = testing::Path::adapter;
            }
            else if(descriptor.keys.contiguous && descriptor.values.contiguous)
                path = testing::Path::contiguousPointer;
            else if constexpr(Traits::supportsZipIterators)
                path = testing::Path::adapter;
            else
                path = testing::Path::packed;
        }

        testing::emit(
            testing::DispatchRecord{
                .family = family,
                .backend = Info::backend,
                .path = path,
                .api = Info::api,
                .deviceKind = deviceKindName<T_DeviceKind>(),
                .executor = Info::executorName,
                .rank = T_KeyDesc::rank,
                .along = T_Scope::isAlong,
                .axis = scopeAxis<T_Scope>(),
                .keysContiguous = descriptor.keys.contiguous,
                .valuesContiguous = descriptor.values.contiguous,
                .elements = descriptor.keys.count,
                .sliceCount = sliceCount,
                .nativeHandle = nativeHandle});

        using Key = typename T_KeyDesc::element_type;
        using Value = typename T_ValueDesc::element_type;
        char const* const opName = testing::familyOperationName(family);
        ThrustDeviceWorkspaces workspaces{};
        if(path == testing::Path::packed)
        {
            workspaces.keys = Workspace::allocate<Key>(queue, descriptor.keys.count, opName, "sortByKey key packing");
            workspaces.values
                = Workspace::allocate<Value>(queue, descriptor.values.count, opName, "sortByKey value packing");
        }
        else if constexpr(T_Scope::isAlong)
        {
            if(path == testing::Path::sliceLoopPacked)
            {
                auto const keyGeometry = sliceGeometry<T_Scope::axis>(descriptor.keys);
                auto const valueGeometry = sliceGeometry<T_Scope::axis>(descriptor.values);
                workspaces.keys
                    = Workspace::allocate<Key>(queue, keyGeometry.sliceLength, opName, "sortByKey key slice packing");
                workspaces.values = Workspace::allocate<Value>(
                    queue,
                    valueGeometry.sliceLength,
                    opName,
                    "sortByKey value slice packing");
            }
        }

        queue.enqueueNativeFn(
            [descriptor, stability, compare, path, workspaces, makePolicy](auto nativeStream)
            {
                auto policy = makePolicy(nativeStream);
                if constexpr(T_Scope::isAlong)
                    thrust_device::executeSortByKeyAlong<T_Scope::axis>(
                        policy,
                        descriptor,
                        stability,
                        compare,
                        path,
                        workspaces);
                else
                    thrust_device::executeSortByKeyAll(policy, descriptor, stability, compare, path, workspaces);
            });
        workspaces.keepAlive();
    }

    template<
        typename T_BackendTag,
        typename T_DeviceKind,
        typename T_Queue,
        typename T_KeyDesc,
        typename T_IndexDesc,
        typename T_Scope,
        typename T_Compare,
        typename T_MakePolicy>
    void thrustDeviceDispatchArgsort(
        T_Queue&& queue,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare,
        T_MakePolicy const& makePolicy)
    {
        using Traits = BackendTraits<T_BackendTag>;
        using Info = ThrustGpuBackendInfo<T_BackendTag>;
        std::uintptr_t const nativeHandle = testing::nativeHandleToken(queue.getNativeHandle());
        testing::Family const family
            = stability == Stability::stable ? testing::Family::stableArgsort : testing::Family::argsort;
        testing::Path path{};
        std::size_t sliceCount = 1u;
        if constexpr(T_Scope::isAlong)
        {
            auto const keyGeometry = sliceGeometry<T_Scope::axis>(descriptor.keys);
            if(descriptor.keys.count == 0u)
                return;
            sliceCount = keyGeometry.sliceCount;
            if(keyGeometry.sliceLength <= 1u)
            {
                testing::emit(
                    testing::DispatchRecord{
                        .family = family,
                        .backend = Info::backend,
                        .path = testing::Path::trivialIndexZero,
                        .api = Info::api,
                        .deviceKind = deviceKindName<T_DeviceKind>(),
                        .executor = Info::executorName,
                        .rank = T_KeyDesc::rank,
                        .along = true,
                        .axis = T_Scope::axis,
                        .keysContiguous = descriptor.keys.contiguous,
                        .valuesContiguous = descriptor.indices.contiguous,
                        .elements = descriptor.keys.count,
                        .sliceCount = sliceCount,
                        .nativeHandle = nativeHandle});
                queue.enqueueNativeFn(
                    [indices = descriptor.indices, makePolicy](auto nativeStream)
                    {
                        auto policy = makePolicy(nativeStream);
                        thrust_device::executeTrivialIndexZero<decltype(policy), T_Scope>(policy, indices);
                    });
                return;
            }
            auto const indexGeometry = sliceGeometry<T_Scope::axis>(descriptor.indices);
            auto const override_ = testing::pathOverride();
            if(override_ == testing::PathOverride::forcePacking)
                path = testing::Path::argsortPacked;
            else if(override_ == testing::PathOverride::forceAdapter)
            {
                if constexpr(!Traits::supportsCustomIterators)
                    throw std::invalid_argument(
                        forcedAdapterUnsupportedMessage(testing::familyOperationName(family), Info::name));
                path = testing::Path::argsortIndirect;
            }
            else if(keyGeometry.sliceStride == 1u && indexGeometry.sliceStride == 1u)
                path = testing::Path::argsortDirect;
            else if constexpr(Traits::supportsCustomIterators)
                path = testing::Path::argsortIndirect;
            else
                path = testing::Path::argsortPacked;
        }
        else
        {
            if(descriptor.keys.count == 0u)
                return;
            if(descriptor.keys.count == 1u)
            {
                testing::emit(
                    testing::DispatchRecord{
                        .family = family,
                        .backend = Info::backend,
                        .path = testing::Path::trivialIndexZero,
                        .api = Info::api,
                        .deviceKind = deviceKindName<T_DeviceKind>(),
                        .executor = Info::executorName,
                        .rank = T_KeyDesc::rank,
                        .along = false,
                        .axis = 0u,
                        .keysContiguous = descriptor.keys.contiguous,
                        .valuesContiguous = descriptor.indices.contiguous,
                        .elements = descriptor.keys.count,
                        .sliceCount = 1u,
                        .nativeHandle = nativeHandle});
                queue.enqueueNativeFn(
                    [indices = descriptor.indices, makePolicy](auto nativeStream)
                    {
                        auto policy = makePolicy(nativeStream);
                        thrust_device::executeTrivialIndexZero<decltype(policy), T_Scope>(policy, indices);
                    });
                return;
            }
            auto const override_ = testing::pathOverride();
            if(override_ == testing::PathOverride::forcePacking)
                path = testing::Path::argsortPacked;
            else if(override_ == testing::PathOverride::forceAdapter)
            {
                if constexpr(!Traits::supportsCustomIterators)
                    throw std::invalid_argument(
                        forcedAdapterUnsupportedMessage(testing::familyOperationName(family), Info::name));
                path = testing::Path::argsortIndirect;
            }
            else if(descriptor.keys.contiguous && descriptor.indices.contiguous)
                path = testing::Path::argsortDirect;
            else if constexpr(Traits::supportsCustomIterators)
                path = testing::Path::argsortIndirect;
            else
                path = testing::Path::argsortPacked;
        }

        testing::emit(
            testing::DispatchRecord{
                .family = family,
                .backend = Info::backend,
                .path = path,
                .api = Info::api,
                .deviceKind = deviceKindName<T_DeviceKind>(),
                .executor = Info::executorName,
                .rank = T_KeyDesc::rank,
                .along = T_Scope::isAlong,
                .axis = scopeAxis<T_Scope>(),
                .keysContiguous = descriptor.keys.contiguous,
                .valuesContiguous = descriptor.indices.contiguous,
                .elements = descriptor.keys.count,
                .sliceCount = sliceCount,
                .nativeHandle = nativeHandle});

        using Key = typename T_KeyDesc::element_type;
        using Index = typename T_IndexDesc::element_type;
        char const* const opName = testing::familyOperationName(family);
        ThrustDeviceWorkspaces workspaces{};
        if(path == testing::Path::argsortIndirect)
        {
            if constexpr(T_Scope::isAlong)
            {
                auto const indexGeometry = sliceGeometry<T_Scope::axis>(descriptor.indices);
                if(indexGeometry.sliceStride != 1u)
                    workspaces.permutation = Workspace::allocate<Index>(
                        queue,
                        sliceGeometry<T_Scope::axis>(descriptor.keys).sliceLength,
                        opName,
                        "argsort permutation");
            }
            else if(!descriptor.indices.contiguous)
            {
                workspaces.permutation
                    = Workspace::allocate<Index>(queue, descriptor.keys.count, opName, "argsort permutation");
            }
        }
        else if(path == testing::Path::argsortPacked)
        {
            if constexpr(T_Scope::isAlong)
            {
                auto const geometry = sliceGeometry<T_Scope::axis>(descriptor.keys);
                workspaces.keys
                    = Workspace::allocate<Key>(queue, geometry.sliceLength, opName, "argsort key slice packing");
                workspaces.permutation
                    = Workspace::allocate<Index>(queue, geometry.sliceLength, opName, "argsort permutation");
            }
            else
            {
                workspaces.keys
                    = Workspace::allocate<Key>(queue, descriptor.keys.count, opName, "argsort key packing");
                workspaces.permutation
                    = Workspace::allocate<Index>(queue, descriptor.keys.count, opName, "argsort permutation");
            }
        }

        queue.enqueueNativeFn(
            [descriptor, stability, compare, path, workspaces, makePolicy](auto nativeStream)
            {
                auto policy = makePolicy(nativeStream);
                if constexpr(T_Scope::isAlong)
                    thrust_device::executeArgsortAlong<T_Scope::axis>(
                        policy,
                        descriptor,
                        stability,
                        compare,
                        path,
                        workspaces);
                else
                    thrust_device::executeArgsortAll(policy, descriptor, stability, compare, path, workspaces);
            });
        workspaces.keepAlive();
    }
} // namespace alpaka::sort::internal
