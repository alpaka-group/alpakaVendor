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

namespace alpaka::sort::internal
{
    /** Backend tag for the oneDPL/SYCL device backend. */
    struct OneDplBackendTag
    {
    };

    template<>
    struct BackendTraits<OneDplBackendTag>
    {
        // Without the ADL friend is_onedpl_indirectly_device_accessible, oneDPL silently corrupts data or crashes
        // on custom iterators, so custom iterators are disabled in v1 and automatic path selection packs.
        static constexpr bool supportsCustomIterators = false;
        static constexpr bool supportsZipIterators = false;
        static constexpr bool supportsDeviceAccessibleZip = true;
        static constexpr bool supportsArgsortPermutationIterator = true;
        static constexpr bool supportsStableSort = true;
        static constexpr Fp64Support fp64Support = Fp64Support::deviceQuery;
    };

    struct OneDplBackendInfo
    {
        static constexpr testing::Backend backend = testing::Backend::oneDplDevice;
        static constexpr char const* name = "oneDplDevice";
        static constexpr char const* api = "OneApi";
        static constexpr char const* executorName = "OneApi";
    };

    struct OneDplWorkspaces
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

#if ALPAKA_LANG_ONEAPI && ALPAKAV_HAS_SORT_ONEDPL
#    include <oneapi/dpl/algorithm>
#    include <oneapi/dpl/execution>
#    include <oneapi/dpl/iterator>
#    include <sycl/sycl.hpp>

namespace alpaka::sort::internal::oneapi_device
{
    inline void requireInOrderQueue(sycl::queue const& queue)
    {
        if(!queue.has_property<sycl::property::queue::in_order>())
            throw std::invalid_argument(
                "alpaka::sort: OneApi backend requires an in-order sycl::queue; "
                "an out-of-order queue needs explicit event dependencies, which are not implemented.");
    }

    inline sycl::event submitCompletionMarker(sycl::queue& queue)
    {
        // Submitted outside any handler on the in-order queue after all sorting, index and scatter work.
        return queue.submit([&](sycl::handler& cgh) { cgh.single_task([=]() {}); });
    }

    template<typename T_Key, typename T_Compare>
    [[nodiscard]] constexpr auto makeNativeComparator(T_Compare const& compare)
    {
        // Less/Greater and user-defined comparators are ALPAKA_FN_HOST_ACC device-callable functors. Floating-point
        // defaults use an opaque comparer so a vendor floating radix path cannot order signed zeros by bit pattern.
        using Compare = std::remove_cv_t<T_Compare>;
        if constexpr(std::same_as<Compare, alpaka::sort::Less> && std::is_floating_point_v<T_Key>)
            return NativeLess<T_Key>{};
        else if constexpr(std::same_as<Compare, alpaka::sort::Greater> && std::is_floating_point_v<T_Key>)
            return NativeGreater<T_Key>{};
        else
            return compare;
    }

    template<typename T_Policy, typename T_Key, typename T_Compare>
    inline void oneapiSortRange(
        T_Policy& policy,
        T_Key* first,
        std::ptrdiff_t count,
        Stability stability,
        T_Compare const& compare)
    {
        if(stability == Stability::stable)
            oneapi::dpl::stable_sort(policy, first, first + count, compare);
        else
            oneapi::dpl::sort(policy, first, first + count, compare);
    }

    template<typename T_Policy, typename T_Key, typename T_Value, typename T_Compare>
    inline void oneapiSortByKeyRange(
        T_Policy& policy,
        T_Key* keys,
        T_Value* values,
        std::ptrdiff_t count,
        Stability stability,
        T_Compare const& compare)
    {
        if(stability == Stability::stable)
            oneapi::dpl::stable_sort_by_key(policy, keys, keys + count, values, compare);
        else
            oneapi::dpl::sort_by_key(policy, keys, keys + count, values, compare);
    }

    template<typename T_Descriptor, typename T_Destination>
    inline void gatherLogical(
        sycl::queue& queue,
        T_Descriptor const& descriptor,
        std::size_t count,
        T_Destination* destination)
    {
        queue.parallel_for(
            sycl::range<1>(count),
            [=](sycl::id<1> idx)
            {
                std::size_t const flat = idx[0];
                destination[flat] = descriptor.data[descriptor.offset(flat)];
            });
    }

    template<typename T_Source, typename T_Descriptor>
    inline void scatterLogical(
        sycl::queue& queue,
        T_Source const* source,
        std::size_t count,
        T_Descriptor const& descriptor)
    {
        queue.parallel_for(
            sycl::range<1>(count),
            [=](sycl::id<1> idx)
            {
                std::size_t const flat = idx[0];
                descriptor.data[descriptor.offset(flat)] = source[flat];
            });
    }

    template<typename T_Value, typename T_Destination>
    inline void gatherStrided(
        sycl::queue& queue,
        T_Value* base,
        std::size_t stride,
        std::size_t count,
        T_Destination* destination)
    {
        queue.parallel_for(
            sycl::range<1>(count),
            [=](sycl::id<1> idx)
            {
                std::size_t const k = idx[0];
                destination[k] = base[k * stride];
            });
    }

    template<typename T_Source, typename T_Value>
    inline void scatterStrided(
        sycl::queue& queue,
        T_Source const* source,
        std::size_t count,
        T_Value* base,
        std::size_t stride)
    {
        queue.parallel_for(
            sycl::range<1>(count),
            [=](sycl::id<1> idx)
            {
                std::size_t const k = idx[0];
                base[k * stride] = source[k];
            });
    }

    template<typename T_Policy, typename T_Descriptor, typename T_Compare>
    inline void executeSortAll(
        T_Policy& policy,
        sycl::queue& queue,
        T_Descriptor const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path,
        OneDplWorkspaces const& workspaces)
    {
        using Key = typename T_Descriptor::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.count);

        if(path == testing::Path::contiguousPointer)
        {
            oneapiSortRange(policy, descriptor.data, count, stability, nativeCompare);
        }
        else
        {
            Key* buffer = workspaces.keys.typed<Key>();
            gatherLogical(queue, descriptor, descriptor.count, buffer);
            oneapiSortRange(policy, buffer, count, stability, nativeCompare);
            scatterLogical(queue, buffer, descriptor.count, descriptor);
        }
    }

    template<unsigned T_Axis, typename T_Policy, typename T_Descriptor, typename T_Compare>
    inline void executeSortAlong(
        T_Policy& policy,
        sycl::queue& queue,
        T_Descriptor const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path,
        OneDplWorkspaces const& workspaces)
    {
        using Key = typename T_Descriptor::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const geometry = sliceGeometry<T_Axis>(descriptor);
        auto const sliceLength = static_cast<std::ptrdiff_t>(geometry.sliceLength);

        if(path == testing::Path::sliceLoopContiguous)
        {
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
                oneapiSortRange(policy, sliceBase<T_Axis>(descriptor, slice), sliceLength, stability, nativeCompare);
        }
        else
        {
            Key* buffer = workspaces.keys.typed<Key>();
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
            {
                auto* base = sliceBase<T_Axis>(descriptor, slice);
                gatherStrided(queue, base, geometry.sliceStride, geometry.sliceLength, buffer);
                oneapiSortRange(policy, buffer, sliceLength, stability, nativeCompare);
                scatterStrided(queue, buffer, geometry.sliceLength, base, geometry.sliceStride);
            }
        }
    }

    template<typename T_Policy, typename T_KeyDesc, typename T_ValueDesc, typename T_Compare>
    inline void executeSortByKeyAll(
        T_Policy& policy,
        sycl::queue& queue,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path,
        OneDplWorkspaces const& workspaces)
    {
        using Key = typename T_KeyDesc::element_type;
        using Value = typename T_ValueDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.keys.count);

        if(path == testing::Path::contiguousPointer)
        {
            oneapiSortByKeyRange(
                policy,
                descriptor.keys.data,
                descriptor.values.data,
                count,
                stability,
                nativeCompare);
        }
        else
        {
            Key* keyBuffer = workspaces.keys.typed<Key>();
            Value* valueBuffer = workspaces.values.typed<Value>();
            gatherLogical(queue, descriptor.keys, descriptor.keys.count, keyBuffer);
            gatherLogical(queue, descriptor.values, descriptor.values.count, valueBuffer);
            oneapiSortByKeyRange(policy, keyBuffer, valueBuffer, count, stability, nativeCompare);
            scatterLogical(queue, keyBuffer, descriptor.keys.count, descriptor.keys);
            scatterLogical(queue, valueBuffer, descriptor.values.count, descriptor.values);
        }
    }

    template<unsigned T_Axis, typename T_Policy, typename T_KeyDesc, typename T_ValueDesc, typename T_Compare>
    inline void executeSortByKeyAlong(
        T_Policy& policy,
        sycl::queue& queue,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path,
        OneDplWorkspaces const& workspaces)
    {
        using Key = typename T_KeyDesc::element_type;
        using Value = typename T_ValueDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const keyGeometry = sliceGeometry<T_Axis>(descriptor.keys);
        auto const valueGeometry = sliceGeometry<T_Axis>(descriptor.values);
        auto const sliceLength = static_cast<std::ptrdiff_t>(keyGeometry.sliceLength);

        if(path == testing::Path::sliceLoopContiguous)
        {
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                oneapiSortByKeyRange(
                    policy,
                    sliceBase<T_Axis>(descriptor.keys, slice),
                    sliceBase<T_Axis>(descriptor.values, slice),
                    sliceLength,
                    stability,
                    nativeCompare);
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
                gatherStrided(queue, keyBase, keyGeometry.sliceStride, keyGeometry.sliceLength, keyBuffer);
                gatherStrided(queue, valueBase, valueGeometry.sliceStride, valueGeometry.sliceLength, valueBuffer);
                oneapiSortByKeyRange(policy, keyBuffer, valueBuffer, sliceLength, stability, nativeCompare);
                scatterStrided(queue, keyBuffer, keyGeometry.sliceLength, keyBase, keyGeometry.sliceStride);
                scatterStrided(queue, valueBuffer, valueGeometry.sliceLength, valueBase, valueGeometry.sliceStride);
            }
        }
    }

    template<typename T_Policy, typename T_KeyDesc, typename T_IndexDesc, typename T_Compare>
    inline void executeArgsortAll(
        T_Policy& policy,
        sycl::queue& queue,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path,
        OneDplWorkspaces const& workspaces)
    {
        using Key = typename T_KeyDesc::element_type;
        using Index = typename T_IndexDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.keys.count);

        if(path == testing::Path::argsortDirect)
        {
            Index* indexBase = descriptor.indices.data;
            queue.parallel_for(
                sycl::range<1>(descriptor.keys.count),
                [=](sycl::id<1> idx) { indexBase[idx[0]] = static_cast<Index>(idx[0]); });
            IndirectCompare<decltype(descriptor.keys.data), std::decay_t<decltype(nativeCompare)>> indirect{
                descriptor.keys.data,
                nativeCompare};
            oneapiSortRange(policy, indexBase, count, stability, indirect);
        }
        else
        {
            Key* keyBuffer = workspaces.keys.typed<Key>();
            Index* permutation = workspaces.permutation.typed<Index>();
            gatherLogical(queue, descriptor.keys, descriptor.keys.count, keyBuffer);
            queue.parallel_for(
                sycl::range<1>(descriptor.keys.count),
                [=](sycl::id<1> idx) { permutation[idx[0]] = static_cast<Index>(idx[0]); });
            IndirectCompare<Key const*, std::decay_t<decltype(nativeCompare)>> indirect{keyBuffer, nativeCompare};
            oneapiSortRange(policy, permutation, count, stability, indirect);
            scatterLogical(queue, permutation, descriptor.keys.count, descriptor.indices);
        }
    }

    template<unsigned T_Axis, typename T_Policy, typename T_KeyDesc, typename T_IndexDesc, typename T_Compare>
    inline void executeArgsortAlong(
        T_Policy& policy,
        sycl::queue& queue,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path,
        OneDplWorkspaces const& workspaces)
    {
        using Key = typename T_KeyDesc::element_type;
        using Index = typename T_IndexDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const keyGeometry = sliceGeometry<T_Axis>(descriptor.keys);
        auto const sliceLength = static_cast<std::ptrdiff_t>(keyGeometry.sliceLength);

        if(path == testing::Path::argsortDirect)
        {
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                queue.parallel_for(
                    sycl::range<1>(keyGeometry.sliceLength),
                    [=](sycl::id<1> idx) { indexBase[idx[0]] = static_cast<Index>(idx[0]); });
                IndirectCompare<decltype(keyBase), std::decay_t<decltype(nativeCompare)>> indirect{
                    keyBase,
                    nativeCompare};
                oneapiSortRange(policy, indexBase, sliceLength, stability, indirect);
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
                gatherStrided(queue, keyBase, keyGeometry.sliceStride, keyGeometry.sliceLength, keyBuffer);
                queue.parallel_for(
                    sycl::range<1>(keyGeometry.sliceLength),
                    [=](sycl::id<1> idx) { permutation[idx[0]] = static_cast<Index>(idx[0]); });
                IndirectCompare<Key const*, std::decay_t<decltype(nativeCompare)>> indirect{keyBuffer, nativeCompare};
                oneapiSortRange(policy, permutation, sliceLength, stability, indirect);
                scatterStrided(
                    queue,
                    permutation,
                    keyGeometry.sliceLength,
                    indexBase,
                    sliceGeometry<T_Axis>(descriptor.indices).sliceStride);
            }
        }
    }

    template<typename T_Scope, typename T_IndexDesc>
    inline void executeTrivialIndexZero(sycl::queue& queue, T_IndexDesc const& indices)
    {
        using Index = typename T_IndexDesc::element_type;
        if constexpr(T_Scope::isAlong)
        {
            auto const geometry = sliceGeometry<T_Scope::axis>(indices);
            queue.parallel_for(
                sycl::range<1>(geometry.sliceCount),
                [=](sycl::id<1> idx) { *indices.sliceBase(idx[0], T_Scope::axis) = Index{0}; });
        }
        else
        {
            queue.parallel_for(sycl::range<1>(1u), [=](sycl::id<1>) { indices.data[indices.offset(0u)] = Index{0}; });
        }
    }
} // namespace alpaka::sort::internal::oneapi_device

namespace alpaka::sort::internal
{
    template<typename T_DeviceKind, typename T_Queue, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void oneapiDispatchSort(
        T_Queue&& queue,
        T_Descriptor descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        // Reject an out-of-order queue before path selection or workspace allocation.
        oneapi_device::requireInOrderQueue(queue.getNativeHandle());
        using Traits = BackendTraits<OneDplBackendTag>;
        using Info = OneDplBackendInfo;
        std::uintptr_t const nativeHandle = testing::nativeHandleToken(queue.get());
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
            else if(geometry.sliceContiguous)
                path = testing::Path::sliceLoopContiguous;
            else if constexpr(Traits::supportsCustomIterators)
                path = testing::Path::sliceLoopAdapter;
            else
                path = testing::Path::sliceLoopPacked;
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
            else if(descriptor.contiguous)
                path = testing::Path::contiguousPointer;
            else if constexpr(Traits::supportsCustomIterators)
                path = testing::Path::adapter;
            else
                path = testing::Path::packed;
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
        OneDplWorkspaces workspaces{};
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
            [=](sycl::queue nq) -> sycl::event
            {
                auto policy = oneapi::dpl::execution::make_device_policy(nq);
                if constexpr(T_Scope::isAlong)
                    oneapi_device::executeSortAlong<T_Scope::axis>(
                        policy,
                        nq,
                        descriptor,
                        stability,
                        compare,
                        path,
                        workspaces);
                else
                    oneapi_device::executeSortAll(policy, nq, descriptor, stability, compare, path, workspaces);
                return oneapi_device::submitCompletionMarker(nq);
            });
        workspaces.keepAlive();
    }

    template<
        typename T_DeviceKind,
        typename T_Queue,
        typename T_KeyDesc,
        typename T_ValueDesc,
        typename T_Scope,
        typename T_Compare>
    void oneapiDispatchSortByKey(
        T_Queue&& queue,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        // Reject an out-of-order queue before path selection or workspace allocation.
        oneapi_device::requireInOrderQueue(queue.getNativeHandle());
        using Traits = BackendTraits<OneDplBackendTag>;
        using Info = OneDplBackendInfo;
        std::uintptr_t const nativeHandle = testing::nativeHandleToken(queue.get());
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
        OneDplWorkspaces workspaces{};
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
            [=](sycl::queue nq) -> sycl::event
            {
                auto policy = oneapi::dpl::execution::make_device_policy(nq);
                if constexpr(T_Scope::isAlong)
                    oneapi_device::executeSortByKeyAlong<T_Scope::axis>(
                        policy,
                        nq,
                        descriptor,
                        stability,
                        compare,
                        path,
                        workspaces);
                else
                    oneapi_device::executeSortByKeyAll(policy, nq, descriptor, stability, compare, path, workspaces);
                return oneapi_device::submitCompletionMarker(nq);
            });
        workspaces.keepAlive();
    }

    template<
        typename T_DeviceKind,
        typename T_Queue,
        typename T_KeyDesc,
        typename T_IndexDesc,
        typename T_Scope,
        typename T_Compare>
    void oneapiDispatchArgsort(
        T_Queue&& queue,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        // Reject an out-of-order queue before path selection or workspace allocation.
        oneapi_device::requireInOrderQueue(queue.getNativeHandle());
        using Traits = BackendTraits<OneDplBackendTag>;
        using Info = OneDplBackendInfo;
        std::uintptr_t const nativeHandle = testing::nativeHandleToken(queue.get());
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
                    [indices = descriptor.indices](sycl::queue nq) -> sycl::event
                    {
                        oneapi_device::executeTrivialIndexZero<T_Scope>(nq, indices);
                        return oneapi_device::submitCompletionMarker(nq);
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
                    [indices = descriptor.indices](sycl::queue nq) -> sycl::event
                    {
                        oneapi_device::executeTrivialIndexZero<T_Scope>(nq, indices);
                        return oneapi_device::submitCompletionMarker(nq);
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
        OneDplWorkspaces workspaces{};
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
            [=](sycl::queue nq) -> sycl::event
            {
                auto policy = oneapi::dpl::execution::make_device_policy(nq);
                if constexpr(T_Scope::isAlong)
                    oneapi_device::executeArgsortAlong<T_Scope::axis>(
                        policy,
                        nq,
                        descriptor,
                        stability,
                        compare,
                        path,
                        workspaces);
                else
                    oneapi_device::executeArgsortAll(policy, nq, descriptor, stability, compare, path, workspaces);
                return oneapi_device::submitCompletionMarker(nq);
            });
        workspaces.keepAlive();
    }

    template<typename T_DeviceKind, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortFn::Spec<alpaka::api::OneApi, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::OneApi,
        T_Descriptor descriptor,
        T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_Descriptor::writable, "alpaka::sort: sort requires a writable view descriptor.");
        oneapiDispatchSort<T_DeviceKind>(queue, descriptor, scope, stability, compare);
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_ValueDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortByKeyFn::Spec<alpaka::api::OneApi, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::OneApi,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> descriptor,
        T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(
            T_KeyDesc::writable && T_ValueDesc::writable,
            "alpaka::sort: sortByKey requires writable keys and values.");
        oneapiDispatchSortByKey<T_DeviceKind>(queue, descriptor, scope, stability, compare);
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_IndexDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        ArgsortFn::Spec<alpaka::api::OneApi, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::OneApi,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> descriptor,
        T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_IndexDesc::writable, "alpaka::sort: argsort requires writable indices.");
        oneapiDispatchArgsort<T_DeviceKind>(queue, descriptor, scope, stability, compare);
    }
} // namespace alpaka::sort::internal
#else
namespace alpaka::sort::internal
{
#    if ALPAKA_LANG_ONEAPI
#        define ALPAKAV_SORT_ONEAPI_STUB_MESSAGE                                                                      \
            "alpaka::sort: executor 'OneApi' requires the oneDPL sorting backend, but alpakaVendor was built "        \
            "without alpakaV_SORT_ONEDPL. Reconfigure with -DalpakaV_SORT_ONEDPL=ON."
#    else
#        define ALPAKAV_SORT_ONEAPI_STUB_MESSAGE                                                                      \
            "alpaka::sort: executor 'OneApi' requires the oneDPL sorting backend and must be called from a DPC++ "    \
            "translation unit; alpakaVendor was built without alpakaV_SORT_ONEDPL. Reconfigure with "                 \
            "-DalpakaV_SORT_ONEDPL=ON and compile the call in a DPC++ translation unit."
#    endif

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

#    undef ALPAKAV_SORT_ONEAPI_STUB_MESSAGE
} // namespace alpaka::sort::internal
#endif
