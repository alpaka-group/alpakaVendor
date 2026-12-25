/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <concepts>
#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>

#include "alpaka/sort/common.hpp"
#include "alpaka/sort/internal/api/sort.hpp"
#include "alpaka/sort/internal/layout.hpp"
#include "alpaka/sort/internal/testing.hpp"
#include "alpaka/sort/internal/utility.hpp"

namespace alpaka::sort::internal
{
    template<typename T_View>
    inline constexpr bool viewHasApi_v = requires(T_View const& view) {
        { view.getApi() } -> alpaka::concepts::Api;
    };

    template<typename T_Queue, typename T_View>
    inline void validateViewApi(T_Queue const& queue, T_View const& view, char const* opName, char const* operandName)
    {
        using View = std::remove_cvref_t<T_View>;
        if constexpr(viewHasApi_v<View>)
        {
            auto const viewApi = alpaka::getApi(view);
            auto const queueApi = alpaka::getApi(queue);
            using ViewApi = std::remove_cvref_t<decltype(viewApi)>;
            using QueueApi = std::remove_cvref_t<decltype(queueApi)>;
            if constexpr(!std::same_as<ViewApi, QueueApi>)
            {
                fail(
                    opName,
                    std::string{operandName} + " belongs to API '" + apiName<ViewApi>() + "' but the queue uses API '"
                        + apiName<QueueApi>() + "'; allocate operands on the queue's device.");
            }
        }
        else
        {
            fail(
                opName,
                std::string{operandName} + " is a view without API metadata (for example alpaka::MdSpan); create it "
                    + "with alpaka::makeView on the queue's device so operand accessibility can be validated.");
        }
    }

    template<typename T_Exec, typename T_Queue>
    constexpr void validateExecutorForQueue()
    {
        using Exec = std::remove_cvref_t<T_Exec>;
        using Queue = std::remove_cvref_t<T_Queue>;
        using Api = std::remove_cvref_t<decltype(alpaka::getApi(std::declval<Queue const&>()))>;
        using Kind = std::remove_cvref_t<decltype(alpaka::getDeviceKind(std::declval<Queue const&>()))>;
        static_assert(
            isKnownSortExecutor<Exec>,
            "alpaka::sort: unknown executor tag; only the alpaka standard executors cpuSerial, cpuOmpBlocks, "
            "cpuTbbBlocks, gpuCuda, gpuHip and oneApi are supported.");
        static_assert(
            isSupportedExecutorFor<Exec, Api, Kind>,
            "alpaka::sort: executor is not supported on this queue API/device kind; use a native Host queue for "
            "cpuSerial/cpuOmpBlocks/cpuTbbBlocks, a Cuda queue for gpuCuda, a Hip queue for gpuHip and an OneApi "
            "queue for oneApi.");
    }

    template<typename T_Queue, typename T_Exec, typename T_Fn>
    inline void withResolvedExecutor(T_Queue& queue, T_Exec const exec, T_Fn&& fn)
    {
        using Exec = std::remove_cvref_t<T_Exec>;
        if constexpr(std::same_as<Exec, alpaka::exec::AnyExecutor>)
        {
            withResolvedExecutor(queue, alpaka::onHost::defaultExecutor(queue.getDevice()), std::forward<T_Fn>(fn));
        }
        else
        {
            validateExecutorForQueue<Exec, T_Queue>();
            fn(exec);
        }
    }

    template<Stability T_Stability, typename T_Queue, typename T_Exec, typename T_View, typename T_Compare>
    inline void runSortAll(
        T_Queue& queue,
        T_Exec const exec,
        T_View& view,
        T_Compare const& compare,
        char const* opName)
    {
        static_assert(
            detail::SortElement<detail::Element_t<T_View>>,
            "alpaka::sort: sorting requires trivially copyable element types; non-trivial host-only types are not "
            "supported.");
        static_assert(
            !std::is_const_v<detail::Value_t<T_View>>,
            "alpaka::sort: sortAll requires a writable view (element type must not be const).");
        static_assert(!detail::SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

        constexpr std::size_t rank = detail::rank_v<T_View>;
        if constexpr(rank == 0u)
        {
            fail(opName, "zero-dimensional views are not supported.");
        }
        else
        {
            auto keyDescriptor = makeViewDescriptor<Access::writable>(view, opName, "data");
            validateViewApi(queue, view, opName, "data");
            SortFn::call(
                queue,
                exec,
                keyDescriptor,
                ScopeAll{},
                T_Stability,
                ComparatorWrapper<std::decay_t<T_Compare>>{compare});
        }
    }

    template<
        unsigned T_Axis,
        Stability T_Stability,
        typename T_Queue,
        typename T_Exec,
        typename T_View,
        typename T_Compare>
    inline void runSortAlong(
        T_Queue& queue,
        T_Exec const exec,
        T_View& view,
        T_Compare const& compare,
        char const* opName)
    {
        static_assert(
            detail::SortElement<detail::Element_t<T_View>>,
            "alpaka::sort: sorting requires trivially copyable element types; non-trivial host-only types are not "
            "supported.");
        static_assert(
            !std::is_const_v<detail::Value_t<T_View>>,
            "alpaka::sort: sortAlong requires a writable view (element type must not be const).");
        static_assert(!detail::SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

        constexpr std::size_t rank = detail::rank_v<T_View>;
        if constexpr(rank == 0u)
        {
            fail(opName, "zero-dimensional views are not supported.");
        }
        else if constexpr(T_Axis >= rank)
        {
            fail(opName, "Axis<" + toText(T_Axis) + "> is out of range for a " + toText(rank) + "-dimensional view.");
        }
        else
        {
            auto keyDescriptor = makeViewDescriptor<Access::writable>(view, opName, "data");
            (void) checkedSliceCount<T_Axis>(keyDescriptor, opName, "data");
            validateViewApi(queue, view, opName, "data");
            SortFn::call(
                queue,
                exec,
                keyDescriptor,
                ScopeAlong<T_Axis>{},
                T_Stability,
                ComparatorWrapper<std::decay_t<T_Compare>>{compare});
        }
    }

    template<
        Stability T_Stability,
        typename T_Queue,
        typename T_Exec,
        typename T_Keys,
        typename T_Values,
        typename T_Compare>
    inline void runSortByKeyAll(
        T_Queue& queue,
        T_Exec const exec,
        T_Keys& keys,
        T_Values& values,
        T_Compare const& compare,
        char const* opName)
    {
        static_assert(
            detail::rank_v<T_Keys> == detail::rank_v<T_Values>,
            "alpaka::sort: keys and values views must have the same rank.");
        static_assert(
            detail::SortElement<detail::Element_t<T_Keys>> && detail::SortElement<detail::Element_t<T_Values>>,
            "alpaka::sort: sortByKey requires trivially copyable key and value element types.");
        static_assert(
            !std::is_const_v<detail::Value_t<T_Keys>> && !std::is_const_v<detail::Value_t<T_Values>>,
            "alpaka::sort: sortByKey requires writable keys and values views (element types must not be const).");
        static_assert(!detail::SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

        constexpr std::size_t rank = detail::rank_v<T_Keys>;
        if constexpr(rank == 0u)
        {
            fail(opName, "zero-dimensional views are not supported.");
        }
        else
        {
            auto keyDescriptor = makeViewDescriptor<Access::writable>(keys, opName, "keys");
            auto valueDescriptor = makeViewDescriptor<Access::writable>(values, opName, "values");
            validateSameShape(keyDescriptor, "keys", valueDescriptor, "values", opName);
            validateNoOperandOverlap(
                keyDescriptor,
                valueDescriptor,
                opName,
                "keys and values overlap in memory; in-place key/value sorting requires disjoint storage.");
            validateViewApi(queue, keys, opName, "keys");
            validateViewApi(queue, values, opName, "values");
            using KeyDesc = decltype(keyDescriptor);
            using ValueDesc = decltype(valueDescriptor);
            SortByKeyFn::call(
                queue,
                exec,
                KeyValueDescriptor<KeyDesc, ValueDesc>{keyDescriptor, valueDescriptor},
                ScopeAll{},
                T_Stability,
                ComparatorWrapper<std::decay_t<T_Compare>>{compare});
        }
    }

    template<
        unsigned T_Axis,
        Stability T_Stability,
        typename T_Queue,
        typename T_Exec,
        typename T_Keys,
        typename T_Values,
        typename T_Compare>
    inline void runSortByKeyAlong(
        T_Queue& queue,
        T_Exec const exec,
        T_Keys& keys,
        T_Values& values,
        T_Compare const& compare,
        char const* opName)
    {
        static_assert(
            detail::rank_v<T_Keys> == detail::rank_v<T_Values>,
            "alpaka::sort: keys and values views must have the same rank.");
        static_assert(
            detail::SortElement<detail::Element_t<T_Keys>> && detail::SortElement<detail::Element_t<T_Values>>,
            "alpaka::sort: sortByKey requires trivially copyable key and value element types.");
        static_assert(
            !std::is_const_v<detail::Value_t<T_Keys>> && !std::is_const_v<detail::Value_t<T_Values>>,
            "alpaka::sort: sortByKey requires writable keys and values views (element types must not be const).");
        static_assert(!detail::SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

        constexpr std::size_t rank = detail::rank_v<T_Keys>;
        if constexpr(rank == 0u)
        {
            fail(opName, "zero-dimensional views are not supported.");
        }
        else if constexpr(T_Axis >= rank)
        {
            fail(opName, "Axis<" + toText(T_Axis) + "> is out of range for a " + toText(rank) + "-dimensional view.");
        }
        else
        {
            auto keyDescriptor = makeViewDescriptor<Access::writable>(keys, opName, "keys");
            auto valueDescriptor = makeViewDescriptor<Access::writable>(values, opName, "values");
            validateSameShape(keyDescriptor, "keys", valueDescriptor, "values", opName);
            (void) checkedSliceCount<T_Axis>(keyDescriptor, opName, "keys");
            validateNoOperandOverlap(
                keyDescriptor,
                valueDescriptor,
                opName,
                "keys and values overlap in memory; in-place key/value sorting requires disjoint storage.");
            validateViewApi(queue, keys, opName, "keys");
            validateViewApi(queue, values, opName, "values");
            using KeyDesc = decltype(keyDescriptor);
            using ValueDesc = decltype(valueDescriptor);
            SortByKeyFn::call(
                queue,
                exec,
                KeyValueDescriptor<KeyDesc, ValueDesc>{keyDescriptor, valueDescriptor},
                ScopeAlong<T_Axis>{},
                T_Stability,
                ComparatorWrapper<std::decay_t<T_Compare>>{compare});
        }
    }

    template<
        Stability T_Stability,
        typename T_Queue,
        typename T_Exec,
        typename T_Keys,
        typename T_Indices,
        typename T_Compare>
    inline void runArgsortAll(
        T_Queue& queue,
        T_Exec const exec,
        T_Keys const& keys,
        T_Indices& indices,
        T_Compare const& compare,
        char const* opName)
    {
        static_assert(
            detail::rank_v<T_Keys> == detail::rank_v<T_Indices>,
            "alpaka::sort: keys and indices views must have the same rank.");
        static_assert(
            detail::SortElement<detail::Element_t<T_Keys>>,
            "alpaka::sort: argsort requires trivially copyable key element types.");
        static_assert(
            detail::SortIndex<detail::Element_t<T_Indices>>,
            "alpaka::sort: argsort requires indices with a non-bool integral element type.");
        static_assert(
            !std::is_const_v<detail::Value_t<T_Indices>>,
            "alpaka::sort: argsort requires writable indices (element type must not be const).");
        static_assert(
            sizeof(detail::Element_t<T_Indices>) <= sizeof(std::uint64_t),
            "alpaka::sort: index types wider than 64 bits are not supported.");
        static_assert(!detail::SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

        constexpr std::size_t rank = detail::rank_v<T_Keys>;
        if constexpr(rank == 0u)
        {
            fail(opName, "zero-dimensional views are not supported.");
        }
        else
        {
            auto keyDescriptor = makeViewDescriptor<Access::readOnly>(keys, opName, "keys");
            auto indexDescriptor = makeViewDescriptor<Access::writable>(indices, opName, "indices");
            validateSameShape(keyDescriptor, "keys", indexDescriptor, "indices", opName);
            if(keyDescriptor.count > 0u)
                validateIndexRange<detail::Element_t<T_Indices>>(
                    static_cast<std::uint64_t>(keyDescriptor.count - 1u),
                    opName);
            validateNoOperandOverlap(
                keyDescriptor,
                indexDescriptor,
                opName,
                "keys and indices overlap in memory; argsort requires the keys to remain unchanged.");
            validateViewApi(queue, keys, opName, "keys");
            validateViewApi(queue, indices, opName, "indices");
            using KeyDesc = decltype(keyDescriptor);
            using IndexDesc = decltype(indexDescriptor);
            ArgsortFn::call(
                queue,
                exec,
                ArgsortDescriptor<KeyDesc, IndexDesc>{keyDescriptor, indexDescriptor},
                ScopeAll{},
                T_Stability,
                ComparatorWrapper<std::decay_t<T_Compare>>{compare});
        }
    }

    template<
        unsigned T_Axis,
        Stability T_Stability,
        typename T_Queue,
        typename T_Exec,
        typename T_Keys,
        typename T_Indices,
        typename T_Compare>
    inline void runArgsortAlong(
        T_Queue& queue,
        T_Exec const exec,
        T_Keys const& keys,
        T_Indices& indices,
        T_Compare const& compare,
        char const* opName)
    {
        static_assert(
            detail::rank_v<T_Keys> == detail::rank_v<T_Indices>,
            "alpaka::sort: keys and indices views must have the same rank.");
        static_assert(
            detail::SortElement<detail::Element_t<T_Keys>>,
            "alpaka::sort: argsort requires trivially copyable key element types.");
        static_assert(
            detail::SortIndex<detail::Element_t<T_Indices>>,
            "alpaka::sort: argsort requires indices with a non-bool integral element type.");
        static_assert(
            !std::is_const_v<detail::Value_t<T_Indices>>,
            "alpaka::sort: argsort requires writable indices (element type must not be const).");
        static_assert(
            sizeof(detail::Element_t<T_Indices>) <= sizeof(std::uint64_t),
            "alpaka::sort: index types wider than 64 bits are not supported.");
        static_assert(!detail::SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

        constexpr std::size_t rank = detail::rank_v<T_Keys>;
        if constexpr(rank == 0u)
        {
            fail(opName, "zero-dimensional views are not supported.");
        }
        else if constexpr(T_Axis >= rank)
        {
            fail(opName, "Axis<" + toText(T_Axis) + "> is out of range for a " + toText(rank) + "-dimensional view.");
        }
        else
        {
            auto keyDescriptor = makeViewDescriptor<Access::readOnly>(keys, opName, "keys");
            auto indexDescriptor = makeViewDescriptor<Access::writable>(indices, opName, "indices");
            validateSameShape(keyDescriptor, "keys", indexDescriptor, "indices", opName);
            (void) checkedSliceCount<T_Axis>(keyDescriptor, opName, "keys");
            if(keyDescriptor.count > 0u)
            {
                auto const geometry = sliceGeometry<T_Axis>(keyDescriptor);
                validateIndexRange<detail::Element_t<T_Indices>>(
                    static_cast<std::uint64_t>(geometry.sliceLength - 1u),
                    opName);
            }
            validateNoOperandOverlap(
                keyDescriptor,
                indexDescriptor,
                opName,
                "keys and indices overlap in memory; argsort requires the keys to remain unchanged.");
            validateViewApi(queue, keys, opName, "keys");
            validateViewApi(queue, indices, opName, "indices");
            using KeyDesc = decltype(keyDescriptor);
            using IndexDesc = decltype(indexDescriptor);
            ArgsortFn::call(
                queue,
                exec,
                ArgsortDescriptor<KeyDesc, IndexDesc>{keyDescriptor, indexDescriptor},
                ScopeAlong<T_Axis>{},
                T_Stability,
                ComparatorWrapper<std::decay_t<T_Compare>>{compare});
        }
    }
} // namespace alpaka::sort::internal

namespace alpaka::sort::onHost
{
    // ------------------------------------------------------------------------
    // sort / stableSort
    // ------------------------------------------------------------------------

    template<detail::SortView T_Data, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Data>>
    void sortAll(auto& queue, T_Data& data, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            { internal::runSortAll<internal::Stability::unstable>(queue, resolvedExec, data, compare, "sortAll"); });
    }

    template<typename T_Exec, detail::SortView T_Data, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Data>>
    void sortAll(auto& queue, T_Exec const exec, T_Data& data, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            { internal::runSortAll<internal::Stability::unstable>(queue, resolvedExec, data, compare, "sortAll"); });
    }

    template<unsigned T_Axis, detail::SortView T_Data, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Data>>
    void sortAlong(auto& queue, T_Data& data, Axis<T_Axis>, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortAlong<T_Axis, internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    data,
                    compare,
                    "sortAlong");
            });
    }

    template<unsigned T_Axis, typename T_Exec, detail::SortView T_Data, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Data>>
    void sortAlong(auto& queue, T_Exec const exec, T_Data& data, Axis<T_Axis>, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortAlong<T_Axis, internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    data,
                    compare,
                    "sortAlong");
            });
    }

    template<detail::SortView T_Data, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Data>>
    void sort(auto& queue, T_Data& data, T_Compare compare = Less{})
    {
        static_assert(
            detail::rank_v<T_Data> == 1u,
            "alpaka::sort::onHost::sort requires a one-dimensional view; use sortAll or sortAlong for "
            "multidimensional views.");
        sortAll(queue, data, compare);
    }

    template<typename T_Exec, detail::SortView T_Data, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Data>>
    void sort(auto& queue, T_Exec const exec, T_Data& data, T_Compare compare = Less{})
    {
        static_assert(
            detail::rank_v<T_Data> == 1u,
            "alpaka::sort::onHost::sort requires a one-dimensional view; use sortAll or sortAlong for "
            "multidimensional views.");
        sortAll(queue, exec, data, compare);
    }

    template<detail::SortView T_Data, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Data>>
    void stableSortAll(auto& queue, T_Data& data, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortAll<internal::Stability::stable>(queue, resolvedExec, data, compare, "stableSortAll");
            });
    }

    template<typename T_Exec, detail::SortView T_Data, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Data>>
    void stableSortAll(auto& queue, T_Exec const exec, T_Data& data, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortAll<internal::Stability::stable>(queue, resolvedExec, data, compare, "stableSortAll");
            });
    }

    template<unsigned T_Axis, detail::SortView T_Data, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Data>>
    void stableSortAlong(auto& queue, T_Data& data, Axis<T_Axis>, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortAlong<T_Axis, internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    data,
                    compare,
                    "stableSortAlong");
            });
    }

    template<unsigned T_Axis, typename T_Exec, detail::SortView T_Data, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Data>>
    void stableSortAlong(auto& queue, T_Exec const exec, T_Data& data, Axis<T_Axis>, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortAlong<T_Axis, internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    data,
                    compare,
                    "stableSortAlong");
            });
    }

    template<detail::SortView T_Data, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Data>>
    void stableSort(auto& queue, T_Data& data, T_Compare compare = Less{})
    {
        static_assert(
            detail::rank_v<T_Data> == 1u,
            "alpaka::sort::onHost::stableSort requires a one-dimensional view; use stableSortAll or "
            "stableSortAlong for multidimensional views.");
        stableSortAll(queue, data, compare);
    }

    template<typename T_Exec, detail::SortView T_Data, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Data>>
    void stableSort(auto& queue, T_Exec const exec, T_Data& data, T_Compare compare = Less{})
    {
        static_assert(
            detail::rank_v<T_Data> == 1u,
            "alpaka::sort::onHost::stableSort requires a one-dimensional view; use stableSortAll or "
            "stableSortAlong for multidimensional views.");
        stableSortAll(queue, exec, data, compare);
    }

    // ------------------------------------------------------------------------
    // sortByKey / stableSortByKey
    // ------------------------------------------------------------------------

    template<detail::SortView T_Keys, detail::SortView T_Values, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void sortByKeyAll(auto& queue, T_Keys& keys, T_Values& values, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAll<internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "sortByKeyAll");
            });
    }

    template<typename T_Exec, detail::SortView T_Keys, detail::SortView T_Values, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void sortByKeyAll(auto& queue, T_Exec const exec, T_Keys& keys, T_Values& values, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAll<internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "sortByKeyAll");
            });
    }

    template<unsigned T_Axis, detail::SortView T_Keys, detail::SortView T_Values, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void sortByKeyAlong(auto& queue, T_Keys& keys, T_Values& values, Axis<T_Axis>, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAlong<T_Axis, internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "sortByKeyAlong");
            });
    }

    template<
        unsigned T_Axis,
        typename T_Exec,
        detail::SortView T_Keys,
        detail::SortView T_Values,
        typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void sortByKeyAlong(
        auto& queue,
        T_Exec const exec,
        T_Keys& keys,
        T_Values& values,
        Axis<T_Axis>,
        T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAlong<T_Axis, internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "sortByKeyAlong");
            });
    }

    template<detail::SortView T_Keys, detail::SortView T_Values, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void sortByKey(auto& queue, T_Keys& keys, T_Values& values, T_Compare compare = Less{})
    {
        static_assert(
            detail::rank_v<T_Keys> == 1u && detail::rank_v<T_Values> == 1u,
            "alpaka::sort::onHost::sortByKey requires one-dimensional views; use sortByKeyAll or sortByKeyAlong "
            "for multidimensional views.");
        sortByKeyAll(queue, keys, values, compare);
    }

    template<typename T_Exec, detail::SortView T_Keys, detail::SortView T_Values, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void sortByKey(auto& queue, T_Exec const exec, T_Keys& keys, T_Values& values, T_Compare compare = Less{})
    {
        static_assert(
            detail::rank_v<T_Keys> == 1u && detail::rank_v<T_Values> == 1u,
            "alpaka::sort::onHost::sortByKey requires one-dimensional views; use sortByKeyAll or sortByKeyAlong "
            "for multidimensional views.");
        sortByKeyAll(queue, exec, keys, values, compare);
    }

    template<detail::SortView T_Keys, detail::SortView T_Values, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void stableSortByKeyAll(auto& queue, T_Keys& keys, T_Values& values, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAll<internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "stableSortByKeyAll");
            });
    }

    template<typename T_Exec, detail::SortView T_Keys, detail::SortView T_Values, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void stableSortByKeyAll(auto& queue, T_Exec const exec, T_Keys& keys, T_Values& values, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAll<internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "stableSortByKeyAll");
            });
    }

    template<unsigned T_Axis, detail::SortView T_Keys, detail::SortView T_Values, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void stableSortByKeyAlong(auto& queue, T_Keys& keys, T_Values& values, Axis<T_Axis>, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAlong<T_Axis, internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "stableSortByKeyAlong");
            });
    }

    template<
        unsigned T_Axis,
        typename T_Exec,
        detail::SortView T_Keys,
        detail::SortView T_Values,
        typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void stableSortByKeyAlong(
        auto& queue,
        T_Exec const exec,
        T_Keys& keys,
        T_Values& values,
        Axis<T_Axis>,
        T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAlong<T_Axis, internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "stableSortByKeyAlong");
            });
    }

    template<detail::SortView T_Keys, detail::SortView T_Values, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void stableSortByKey(auto& queue, T_Keys& keys, T_Values& values, T_Compare compare = Less{})
    {
        static_assert(
            detail::rank_v<T_Keys> == 1u && detail::rank_v<T_Values> == 1u,
            "alpaka::sort::onHost::stableSortByKey requires one-dimensional views; use stableSortByKeyAll or "
            "stableSortByKeyAlong for multidimensional views.");
        stableSortByKeyAll(queue, keys, values, compare);
    }

    template<typename T_Exec, detail::SortView T_Keys, detail::SortView T_Values, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void stableSortByKey(auto& queue, T_Exec const exec, T_Keys& keys, T_Values& values, T_Compare compare = Less{})
    {
        static_assert(
            detail::rank_v<T_Keys> == 1u && detail::rank_v<T_Values> == 1u,
            "alpaka::sort::onHost::stableSortByKey requires one-dimensional views; use stableSortByKeyAll or "
            "stableSortByKeyAlong for multidimensional views.");
        stableSortByKeyAll(queue, exec, keys, values, compare);
    }

    // ------------------------------------------------------------------------
    // argsort / stableArgsort
    // ------------------------------------------------------------------------

    template<detail::SortView T_Keys, detail::SortView T_Indices, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void argsortAll(auto& queue, T_Keys const& keys, T_Indices& indices, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runArgsortAll<internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "argsortAll");
            });
    }

    template<typename T_Exec, detail::SortView T_Keys, detail::SortView T_Indices, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void argsortAll(auto& queue, T_Exec const exec, T_Keys const& keys, T_Indices& indices, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runArgsortAll<internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "argsortAll");
            });
    }

    template<unsigned T_Axis, detail::SortView T_Keys, detail::SortView T_Indices, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void argsortAlong(auto& queue, T_Keys const& keys, T_Indices& indices, Axis<T_Axis>, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runArgsortAlong<T_Axis, internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "argsortAlong");
            });
    }

    template<
        unsigned T_Axis,
        typename T_Exec,
        detail::SortView T_Keys,
        detail::SortView T_Indices,
        typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void argsortAlong(
        auto& queue,
        T_Exec const exec,
        T_Keys const& keys,
        T_Indices& indices,
        Axis<T_Axis>,
        T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runArgsortAlong<T_Axis, internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "argsortAlong");
            });
    }

    template<detail::SortView T_Keys, detail::SortView T_Indices, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void argsort(auto& queue, T_Keys const& keys, T_Indices& indices, T_Compare compare = Less{})
    {
        static_assert(
            detail::rank_v<T_Keys> == 1u && detail::rank_v<T_Indices> == 1u,
            "alpaka::sort::onHost::argsort requires one-dimensional views; use argsortAll or argsortAlong for "
            "multidimensional views.");
        argsortAll(queue, keys, indices, compare);
    }

    template<typename T_Exec, detail::SortView T_Keys, detail::SortView T_Indices, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void argsort(auto& queue, T_Exec const exec, T_Keys const& keys, T_Indices& indices, T_Compare compare = Less{})
    {
        static_assert(
            detail::rank_v<T_Keys> == 1u && detail::rank_v<T_Indices> == 1u,
            "alpaka::sort::onHost::argsort requires one-dimensional views; use argsortAll or argsortAlong for "
            "multidimensional views.");
        argsortAll(queue, exec, keys, indices, compare);
    }

    template<detail::SortView T_Keys, detail::SortView T_Indices, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void stableArgsortAll(auto& queue, T_Keys const& keys, T_Indices& indices, T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runArgsortAll<internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "stableArgsortAll");
            });
    }

    template<typename T_Exec, detail::SortView T_Keys, detail::SortView T_Indices, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void stableArgsortAll(
        auto& queue,
        T_Exec const exec,
        T_Keys const& keys,
        T_Indices& indices,
        T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runArgsortAll<internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "stableArgsortAll");
            });
    }

    template<unsigned T_Axis, detail::SortView T_Keys, detail::SortView T_Indices, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void stableArgsortAlong(
        auto& queue,
        T_Keys const& keys,
        T_Indices& indices,
        Axis<T_Axis>,
        T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runArgsortAlong<T_Axis, internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "stableArgsortAlong");
            });
    }

    template<
        unsigned T_Axis,
        typename T_Exec,
        detail::SortView T_Keys,
        detail::SortView T_Indices,
        typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void stableArgsortAlong(
        auto& queue,
        T_Exec const exec,
        T_Keys const& keys,
        T_Indices& indices,
        Axis<T_Axis>,
        T_Compare compare = Less{})
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runArgsortAlong<T_Axis, internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "stableArgsortAlong");
            });
    }

    template<detail::SortView T_Keys, detail::SortView T_Indices, typename T_Compare = Less>
    requires detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void stableArgsort(auto& queue, T_Keys const& keys, T_Indices& indices, T_Compare compare = Less{})
    {
        static_assert(
            detail::rank_v<T_Keys> == 1u && detail::rank_v<T_Indices> == 1u,
            "alpaka::sort::onHost::stableArgsort requires one-dimensional views; use stableArgsortAll or "
            "stableArgsortAlong for multidimensional views.");
        stableArgsortAll(queue, keys, indices, compare);
    }

    template<typename T_Exec, detail::SortView T_Keys, detail::SortView T_Indices, typename T_Compare = Less>
    requires alpaka::concepts::Executor<std::remove_cvref_t<T_Exec>>
             && detail::SortCompare<T_Compare, detail::Element_t<T_Keys>>
    void stableArgsort(
        auto& queue,
        T_Exec const exec,
        T_Keys const& keys,
        T_Indices& indices,
        T_Compare compare = Less{})
    {
        static_assert(
            detail::rank_v<T_Keys> == 1u && detail::rank_v<T_Indices> == 1u,
            "alpaka::sort::onHost::stableArgsort requires one-dimensional views; use stableArgsortAll or "
            "stableArgsortAlong for multidimensional views.");
        stableArgsortAll(queue, exec, keys, indices, compare);
    }
} // namespace alpaka::sort::onHost
