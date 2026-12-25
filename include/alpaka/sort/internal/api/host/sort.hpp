/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "alpaka/sort/internal/api/config.hpp"
#include "alpaka/sort/internal/iterator.hpp"
#include "alpaka/sort/internal/layout.hpp"
#include "alpaka/sort/internal/testing.hpp"
#include "alpaka/sort/internal/utility.hpp"

#if ALPAKAV_HAS_SORT_THRUST_OMP || ALPAKAV_HAS_SORT_THRUST_TBB
#    include <thrust/execution_policy.h>
#    include <thrust/functional.h>
#    include <thrust/sequence.h>
#    include <thrust/sort.h>
#    if ALPAKAV_HAS_SORT_THRUST_OMP
#        include <thrust/system/omp/execution_policy.h>
#    elif ALPAKAV_HAS_SORT_THRUST_TBB
#        include <thrust/system/tbb/execution_policy.h>
#    endif
#endif

// In a mixed CUDA+OMP build the single Thrust target selects THRUST_DEVICE_SYSTEM=CUDA; a host C++ translation
// unit that asks for cpuOmpBlocks receives an actionable diagnostic instead of pulling in CUDA Thrust headers.
#if defined(ALPAKAV_SORT_THRUST_CUDA) && ALPAKAV_SORT_THRUST_CUDA && !(defined(ALPAKA_LANG_CUDA) && ALPAKA_LANG_CUDA)
#    define ALPAKAV_SORT_HOST_OMP_MIXED_CUDA_TU 1
#else
#    define ALPAKAV_SORT_HOST_OMP_MIXED_CUDA_TU 0
#endif

namespace alpaka::sort::internal
{
    /** Backend tag for the standard-library serial CPU backend. */
    struct StdSerialBackendTag
    {
    };

    /** Backend tag for the Thrust/OpenMP host backend. */
    struct ThrustOmpBackendTag
    {
    };

    /** Backend tag for the Thrust/TBB host backend. */
    struct ThrustTbbBackendTag
    {
    };

    /** Actionable diagnostic for a CpuOmpBlocks call that cannot reach the Thrust/OpenMP backend. */
    [[nodiscard]] inline std::string hostOmpUnavailableMessage()
    {
#if ALPAKAV_SORT_HOST_OMP_MIXED_CUDA_TU
        return "alpaka::sort: executor 'CpuOmpBlocks' requires the Thrust/OpenMP sorting backend. This build enables "
               "alpakaV_SORT_THRUST_CUDA with alpakaV_SORT_THRUST_OMP and uses THRUST_DEVICE_SYSTEM=CUDA, so the call "
               "must be compiled in a CUDA translation unit; compile this host translation unit as CUDA or call from "
               "a CUDA source file.";
#else
        return "alpaka::sort: executor 'CpuOmpBlocks' requires the Thrust/OpenMP sorting backend, but alpakaVendor "
               "was "
               "built without alpakaV_SORT_THRUST_OMP. Reconfigure with -DalpakaV_SORT_THRUST_OMP=ON.";
#endif
    }

    template<>
    struct BackendTraits<StdSerialBackendTag>
    {
        static constexpr bool supportsCustomIterators = true;
        static constexpr bool supportsZipIterators = true;
        static constexpr bool supportsDeviceAccessibleZip = true;
        static constexpr bool supportsArgsortPermutationIterator = true;
        static constexpr bool supportsStableSort = true;
        static constexpr Fp64Support fp64Support = Fp64Support::always;
    };

    template<>
    struct BackendTraits<ThrustOmpBackendTag>
    {
        static constexpr bool supportsCustomIterators = true;
        static constexpr bool supportsZipIterators = true;
        static constexpr bool supportsDeviceAccessibleZip = true;
        static constexpr bool supportsArgsortPermutationIterator = true;
        static constexpr bool supportsStableSort = true;
        static constexpr Fp64Support fp64Support = Fp64Support::always;
    };

    template<>
    struct BackendTraits<ThrustTbbBackendTag>
    {
        static constexpr bool supportsCustomIterators = true;
        static constexpr bool supportsZipIterators = true;
        static constexpr bool supportsDeviceAccessibleZip = true;
        static constexpr bool supportsArgsortPermutationIterator = true;
        static constexpr bool supportsStableSort = true;
        static constexpr Fp64Support fp64Support = Fp64Support::always;
    };

    /** Mapping from a host Thrust backend tag to its instrumentation identity. */
    template<typename T_BackendTag>
    struct ThrustBackendInfo;

    template<>
    struct ThrustBackendInfo<ThrustOmpBackendTag>
    {
        static constexpr testing::Backend backend = testing::Backend::thrustOmp;
        static constexpr char const* name = "thrustOmp";
        static constexpr char const* executorName = "CpuOmpBlocks";
    };

    template<>
    struct ThrustBackendInfo<ThrustTbbBackendTag>
    {
        static constexpr testing::Backend backend = testing::Backend::thrustTbb;
        static constexpr char const* name = "thrustTbb";
        static constexpr char const* executorName = "CpuTbbBlocks";
    };

} // namespace alpaka::sort::internal

namespace alpaka::sort::internal::host_serial
{
    template<typename T_Key, typename T_Compare>
    [[nodiscard]] constexpr auto makeNativeComparator(T_Compare const& compare)
    {
        using Compare = std::remove_cv_t<T_Compare>;
        if constexpr(std::same_as<Compare, alpaka::sort::Less>)
            return std::less<T_Key>{};
        else if constexpr(std::same_as<Compare, alpaka::sort::Greater>)
            return std::greater<T_Key>{};
        else
            return compare;
    }

    template<typename T_Descriptor>
    [[nodiscard]] ALPAKA_FN_HOST_ACC constexpr auto elementPtr(
        T_Descriptor const& descriptor,
        std::size_t flat) noexcept -> typename T_Descriptor::pointer
    {
        if(descriptor.contiguous)
            return descriptor.data + flat;
        return descriptor.data + descriptor.offset(flat);
    }

    template<typename T_Descriptor, unsigned T_Axis>
    [[nodiscard]] ALPAKA_FN_HOST_ACC constexpr auto sliceElementPtr(
        T_Descriptor const& descriptor,
        std::size_t sliceIndex,
        std::size_t elementIndex) noexcept -> typename T_Descriptor::pointer
    {
        auto* base = sliceBase<T_Axis>(descriptor, sliceIndex);
        return base + elementIndex * descriptor.strides[T_Axis];
    }

    template<typename T_Iter, typename T_Compare>
    inline void sortRange(T_Iter first, std::ptrdiff_t count, Stability stability, T_Compare compare)
    {
        if(stability == Stability::stable)
            std::stable_sort(first, first + count, compare);
        else
            std::sort(first, first + count, compare);
    }

    template<typename T_Key, typename T_Value>
    struct KeyValuePair
    {
        T_Key key;
        T_Value value;
    };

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

    template<typename T_Descriptor, typename T_Compare>
    inline void executeSortAll(
        T_Descriptor const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path)
    {
        using Key = typename T_Descriptor::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.count);

        if(path == testing::Path::contiguousPointer)
        {
            sortRange(descriptor.data, count, stability, nativeCompare);
        }
        else if(path == testing::Path::adapter)
        {
            using KeyIt = LogicalIterator<typename T_Descriptor::value_type, T_Descriptor::rank>;
            KeyIt first{descriptor, 0};
            sortRange(first, count, stability, nativeCompare);
        }
        else
        {
            std::vector<Key> buffer;
            buffer.reserve(descriptor.count);
            for(std::size_t i = 0u; i < descriptor.count; ++i)
                buffer.push_back(descriptor.data[descriptor.offset(i)]);
            sortRange(buffer.data(), count, stability, nativeCompare);
            for(std::size_t i = 0u; i < descriptor.count; ++i)
                descriptor.data[descriptor.offset(i)] = buffer[i];
        }
    }

    template<unsigned T_Axis, typename T_Descriptor, typename T_Compare>
    inline void executeSortAlong(
        T_Descriptor const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path)
    {
        using Key = typename T_Descriptor::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const geometry = sliceGeometry<T_Axis>(descriptor);
        auto const sliceLength = static_cast<std::ptrdiff_t>(geometry.sliceLength);
        auto const sliceStride = static_cast<std::ptrdiff_t>(geometry.sliceStride);

        if(path == testing::Path::sliceLoopContiguous)
        {
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
                sortRange(sliceBase<T_Axis>(descriptor, slice), sliceLength, stability, nativeCompare);
        }
        else if(path == testing::Path::sliceLoopAdapter)
        {
            using KeyIt = StridedIterator<typename T_Descriptor::value_type>;
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
            {
                KeyIt first{sliceBase<T_Axis>(descriptor, slice), sliceStride, 0};
                sortRange(first, sliceLength, stability, nativeCompare);
            }
        }
        else
        {
            std::vector<Key> buffer;
            buffer.reserve(geometry.sliceLength);
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
            {
                buffer.clear();
                auto* base = sliceBase<T_Axis>(descriptor, slice);
                for(std::size_t k = 0u; k < geometry.sliceLength; ++k)
                    buffer.push_back(base[k * geometry.sliceStride]);
                sortRange(buffer.data(), sliceLength, stability, nativeCompare);
                for(std::size_t k = 0u; k < geometry.sliceLength; ++k)
                    base[k * geometry.sliceStride] = buffer[k];
            }
        }
    }

    template<typename T_KeyDesc, typename T_ValueDesc, typename T_Compare>
    inline void executeSortByKeyAll(
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path)
    {
        using Key = typename T_KeyDesc::element_type;
        using Value = typename T_ValueDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.keys.count);
        auto const keyCompare = PairKeyCompare<std::decay_t<decltype(nativeCompare)>>{nativeCompare};

        if(path == testing::Path::contiguousPointer)
        {
            using KeyIt = typename T_KeyDesc::pointer;
            using ValueIt = typename T_ValueDesc::pointer;
            ZipIterator<KeyIt, ValueIt> first{descriptor.keys.data, descriptor.values.data};
            sortRange(first, count, stability, keyCompare);
        }
        else if(path == testing::Path::adapter)
        {
            using KeyIt = LogicalIterator<typename T_KeyDesc::value_type, T_KeyDesc::rank>;
            using ValueIt = LogicalIterator<typename T_ValueDesc::value_type, T_ValueDesc::rank>;
            ZipIterator<KeyIt, ValueIt> first{KeyIt{descriptor.keys, 0}, ValueIt{descriptor.values, 0}};
            sortRange(first, count, stability, keyCompare);
        }
        else
        {
            std::vector<KeyValuePair<Key, Value>> buffer;
            buffer.reserve(descriptor.keys.count);
            for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
            {
                buffer.push_back(
                    KeyValuePair<Key, Value>{*elementPtr(descriptor.keys, i), *elementPtr(descriptor.values, i)});
            }
            sortRange(buffer.data(), count, stability, keyCompare);
            for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
            {
                *elementPtr(descriptor.keys, i) = buffer[i].key;
                *elementPtr(descriptor.values, i) = buffer[i].value;
            }
        }
    }

    template<unsigned T_Axis, typename T_KeyDesc, typename T_ValueDesc, typename T_Compare>
    inline void executeSortByKeyAlong(
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path)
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
            using KeyIt = typename T_KeyDesc::pointer;
            using ValueIt = typename T_ValueDesc::pointer;
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                ZipIterator<KeyIt, ValueIt> first{
                    sliceBase<T_Axis>(descriptor.keys, slice),
                    sliceBase<T_Axis>(descriptor.values, slice)};
                sortRange(first, sliceLength, stability, keyCompare);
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
                sortRange(first, sliceLength, stability, keyCompare);
            }
        }
        else
        {
            std::vector<KeyValuePair<Key, Value>> buffer;
            buffer.reserve(keyGeometry.sliceLength);
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                buffer.clear();
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* valueBase = sliceBase<T_Axis>(descriptor.values, slice);
                for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                {
                    buffer.push_back(
                        KeyValuePair<Key, Value>{
                            keyBase[k * keyGeometry.sliceStride],
                            valueBase[k * valueGeometry.sliceStride]});
                }
                sortRange(buffer.data(), sliceLength, stability, keyCompare);
                for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                {
                    keyBase[k * keyGeometry.sliceStride] = buffer[k].key;
                    valueBase[k * valueGeometry.sliceStride] = buffer[k].value;
                }
            }
        }
    }

    template<typename T_KeyDesc, typename T_IndexDesc, typename T_Compare>
    inline void executeArgsortAll(
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path)
    {
        using Key = typename T_KeyDesc::element_type;
        using Index = typename T_IndexDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.keys.count);

        if(path == testing::Path::argsortDirect)
        {
            using KeyIt = typename T_KeyDesc::pointer;
            auto* indexBase = descriptor.indices.data;
            for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
                indexBase[i] = static_cast<Index>(i);
            IndirectCompare<KeyIt, std::decay_t<decltype(nativeCompare)>> indirect{
                descriptor.keys.data,
                nativeCompare};
            sortRange(indexBase, count, stability, indirect);
        }
        else if(path == testing::Path::argsortIndirect)
        {
            using KeyIt = LogicalIterator<typename T_KeyDesc::value_type, T_KeyDesc::rank>;
            IndirectCompare<KeyIt, std::decay_t<decltype(nativeCompare)>> indirect{
                KeyIt{descriptor.keys, 0},
                nativeCompare};
            if(descriptor.indices.contiguous)
            {
                auto* indexBase = descriptor.indices.data;
                for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
                    indexBase[i] = static_cast<Index>(i);
                sortRange(indexBase, count, stability, indirect);
            }
            else
            {
                std::vector<Index> permutation(descriptor.keys.count);
                for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
                    permutation[i] = static_cast<Index>(i);
                sortRange(permutation.data(), count, stability, indirect);
                for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
                    descriptor.indices.data[descriptor.indices.offset(i)] = permutation[i];
            }
        }
        else
        {
            std::vector<Key> packedKeys;
            packedKeys.reserve(descriptor.keys.count);
            for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
                packedKeys.push_back(*elementPtr(descriptor.keys, i));
            std::vector<Index> permutation(descriptor.keys.count);
            for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
                permutation[i] = static_cast<Index>(i);
            IndirectCompare<Key const*, std::decay_t<decltype(nativeCompare)>> indirect{
                static_cast<Key const*>(packedKeys.data()),
                nativeCompare};
            sortRange(permutation.data(), count, stability, indirect);
            for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
                descriptor.indices.data[descriptor.indices.offset(i)] = permutation[i];
        }
    }

    template<unsigned T_Axis, typename T_KeyDesc, typename T_IndexDesc, typename T_Compare>
    inline void executeArgsortAlong(
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path)
    {
        using Key = typename T_KeyDesc::element_type;
        using Index = typename T_IndexDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const keyGeometry = sliceGeometry<T_Axis>(descriptor.keys);
        auto const indexGeometry = sliceGeometry<T_Axis>(descriptor.indices);
        auto const sliceLength = static_cast<std::ptrdiff_t>(keyGeometry.sliceLength);
        auto const keyStride = static_cast<std::ptrdiff_t>(keyGeometry.sliceStride);

        if(path == testing::Path::argsortDirect)
        {
            using KeyIt = typename T_KeyDesc::pointer;
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                    indexBase[k] = static_cast<Index>(k);
                IndirectCompare<KeyIt, std::decay_t<decltype(nativeCompare)>> indirect{keyBase, nativeCompare};
                sortRange(indexBase, sliceLength, stability, indirect);
            }
        }
        else if(path == testing::Path::argsortIndirect)
        {
            using KeyIt = StridedIterator<typename T_KeyDesc::value_type>;
            if(indexGeometry.sliceStride == 1u)
            {
                for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
                {
                    auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                    auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                    for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                        indexBase[k] = static_cast<Index>(k);
                    IndirectCompare<KeyIt, std::decay_t<decltype(nativeCompare)>> indirect{
                        KeyIt{keyBase, keyStride, 0},
                        nativeCompare};
                    sortRange(indexBase, sliceLength, stability, indirect);
                }
            }
            else
            {
                std::vector<Index> permutation(keyGeometry.sliceLength);
                for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
                {
                    auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                    auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                    for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                        permutation[k] = static_cast<Index>(k);
                    IndirectCompare<KeyIt, std::decay_t<decltype(nativeCompare)>> indirect{
                        KeyIt{keyBase, keyStride, 0},
                        nativeCompare};
                    sortRange(permutation.data(), sliceLength, stability, indirect);
                    for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                        indexBase[k * indexGeometry.sliceStride] = permutation[k];
                }
            }
        }
        else
        {
            std::vector<Key> packedKeys;
            packedKeys.reserve(keyGeometry.sliceLength);
            std::vector<Index> permutation(keyGeometry.sliceLength);
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                packedKeys.clear();
                for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                    packedKeys.push_back(keyBase[k * keyGeometry.sliceStride]);
                for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                    permutation[k] = static_cast<Index>(k);
                IndirectCompare<Key const*, std::decay_t<decltype(nativeCompare)>> indirect{
                    static_cast<Key const*>(packedKeys.data()),
                    nativeCompare};
                sortRange(permutation.data(), sliceLength, stability, indirect);
                for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                    indexBase[k * indexGeometry.sliceStride] = permutation[k];
            }
        }
    }

    template<typename T_Scope, typename T_IndexDesc>
    inline void executeTrivialIndexZero(T_IndexDesc const& indices)
    {
        using Index = typename T_IndexDesc::element_type;
        if constexpr(T_Scope::isAlong)
        {
            auto const geometry = sliceGeometry<T_Scope::axis>(indices);
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
                *sliceBase<T_Scope::axis>(indices, slice) = static_cast<Index>(0);
        }
        else
        {
            indices.data[indices.offset(0u)] = static_cast<Index>(0);
        }
    }
} // namespace alpaka::sort::internal::host_serial

#if ALPAKAV_HAS_SORT_THRUST_OMP || ALPAKAV_HAS_SORT_THRUST_TBB
namespace alpaka::sort::internal::host_thrust
{
    [[nodiscard]] inline auto hostPolicy() noexcept
    {
#    if ALPAKAV_HAS_SORT_THRUST_OMP
        return thrust::omp::par;
#    elif ALPAKAV_HAS_SORT_THRUST_TBB
        return thrust::tbb::par;
#    endif
    }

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

    template<typename T_Iterator, typename T_Compare>
    inline void thrustSortRange(T_Iterator first, std::ptrdiff_t count, Stability stability, T_Compare const& compare)
    {
        auto policy = hostPolicy();
        if(stability == Stability::stable)
            thrust::stable_sort(policy, first, first + count, compare);
        else
            thrust::sort(policy, first, first + count, compare);
    }

    template<typename T_Key, typename T_Value, typename T_Compare>
    inline void thrustSortByKeyRange(
        T_Key* keys,
        T_Value* values,
        std::ptrdiff_t count,
        Stability stability,
        T_Compare const& compare)
    {
        auto policy = hostPolicy();
        if(stability == Stability::stable)
            thrust::stable_sort_by_key(policy, keys, keys + count, values, compare);
        else
            thrust::sort_by_key(policy, keys, keys + count, values, compare);
    }

    template<typename T_Descriptor, typename T_Compare>
    inline void executeSortAll(
        T_Descriptor const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path)
    {
        using Key = typename T_Descriptor::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.count);

        if(path == testing::Path::contiguousPointer)
        {
            thrustSortRange(descriptor.data, count, stability, nativeCompare);
        }
        else if(path == testing::Path::adapter)
        {
            using KeyIt = LogicalIterator<typename T_Descriptor::value_type, T_Descriptor::rank>;
            KeyIt first{descriptor, 0};
            thrustSortRange(first, count, stability, nativeCompare);
        }
        else
        {
            std::vector<Key> buffer;
            buffer.reserve(descriptor.count);
            for(std::size_t i = 0u; i < descriptor.count; ++i)
                buffer.push_back(descriptor.data[descriptor.offset(i)]);
            thrustSortRange(buffer.data(), count, stability, nativeCompare);
            for(std::size_t i = 0u; i < descriptor.count; ++i)
                descriptor.data[descriptor.offset(i)] = buffer[i];
        }
    }

    template<unsigned T_Axis, typename T_Descriptor, typename T_Compare>
    inline void executeSortAlong(
        T_Descriptor const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path)
    {
        using Key = typename T_Descriptor::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const geometry = sliceGeometry<T_Axis>(descriptor);
        auto const sliceLength = static_cast<std::ptrdiff_t>(geometry.sliceLength);
        auto const sliceStride = static_cast<std::ptrdiff_t>(geometry.sliceStride);

        if(path == testing::Path::sliceLoopContiguous)
        {
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
                thrustSortRange(sliceBase<T_Axis>(descriptor, slice), sliceLength, stability, nativeCompare);
        }
        else if(path == testing::Path::sliceLoopAdapter)
        {
            using KeyIt = StridedIterator<typename T_Descriptor::value_type>;
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
            {
                KeyIt first{sliceBase<T_Axis>(descriptor, slice), sliceStride, 0};
                thrustSortRange(first, sliceLength, stability, nativeCompare);
            }
        }
        else
        {
            std::vector<Key> buffer;
            buffer.reserve(geometry.sliceLength);
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
            {
                buffer.clear();
                auto* base = sliceBase<T_Axis>(descriptor, slice);
                for(std::size_t k = 0u; k < geometry.sliceLength; ++k)
                    buffer.push_back(base[k * geometry.sliceStride]);
                thrustSortRange(buffer.data(), sliceLength, stability, nativeCompare);
                for(std::size_t k = 0u; k < geometry.sliceLength; ++k)
                    base[k * geometry.sliceStride] = buffer[k];
            }
        }
    }

    template<typename T_KeyDesc, typename T_ValueDesc, typename T_Compare>
    inline void executeSortByKeyAll(
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path)
    {
        using Key = typename T_KeyDesc::element_type;
        using Value = typename T_ValueDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.keys.count);
        auto const keyCompare = host_serial::PairKeyCompare<std::decay_t<decltype(nativeCompare)>>{nativeCompare};

        if(path == testing::Path::contiguousPointer)
        {
            thrustSortByKeyRange(descriptor.keys.data, descriptor.values.data, count, stability, nativeCompare);
        }
        else if(path == testing::Path::adapter)
        {
            using KeyIt = LogicalIterator<typename T_KeyDesc::value_type, T_KeyDesc::rank>;
            using ValueIt = LogicalIterator<typename T_ValueDesc::value_type, T_ValueDesc::rank>;
            ZipIterator<KeyIt, ValueIt> first{KeyIt{descriptor.keys, 0}, ValueIt{descriptor.values, 0}};
            thrustSortRange(first, count, stability, keyCompare);
        }
        else
        {
            std::vector<host_serial::KeyValuePair<Key, Value>> buffer;
            buffer.reserve(descriptor.keys.count);
            for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
            {
                buffer.push_back(
                    host_serial::KeyValuePair<Key, Value>{
                        descriptor.keys.data[descriptor.keys.offset(i)],
                        descriptor.values.data[descriptor.values.offset(i)]});
            }
            thrustSortRange(buffer.data(), count, stability, keyCompare);
            for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
            {
                descriptor.keys.data[descriptor.keys.offset(i)] = buffer[i].key;
                descriptor.values.data[descriptor.values.offset(i)] = buffer[i].value;
            }
        }
    }

    template<unsigned T_Axis, typename T_KeyDesc, typename T_ValueDesc, typename T_Compare>
    inline void executeSortByKeyAlong(
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path)
    {
        using Key = typename T_KeyDesc::element_type;
        using Value = typename T_ValueDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const keyGeometry = sliceGeometry<T_Axis>(descriptor.keys);
        auto const valueGeometry = sliceGeometry<T_Axis>(descriptor.values);
        auto const sliceLength = static_cast<std::ptrdiff_t>(keyGeometry.sliceLength);
        auto const keyStride = static_cast<std::ptrdiff_t>(keyGeometry.sliceStride);
        auto const valueStride = static_cast<std::ptrdiff_t>(valueGeometry.sliceStride);
        auto const keyCompare = host_serial::PairKeyCompare<std::decay_t<decltype(nativeCompare)>>{nativeCompare};

        if(path == testing::Path::sliceLoopContiguous)
        {
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                thrustSortByKeyRange(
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
                thrustSortRange(first, sliceLength, stability, keyCompare);
            }
        }
        else
        {
            std::vector<host_serial::KeyValuePair<Key, Value>> buffer;
            buffer.reserve(keyGeometry.sliceLength);
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                buffer.clear();
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* valueBase = sliceBase<T_Axis>(descriptor.values, slice);
                for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                {
                    buffer.push_back(
                        host_serial::KeyValuePair<Key, Value>{
                            keyBase[k * keyGeometry.sliceStride],
                            valueBase[k * valueGeometry.sliceStride]});
                }
                thrustSortRange(buffer.data(), sliceLength, stability, keyCompare);
                for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                {
                    keyBase[k * keyGeometry.sliceStride] = buffer[k].key;
                    valueBase[k * valueGeometry.sliceStride] = buffer[k].value;
                }
            }
        }
    }

    template<typename T_KeyDesc, typename T_IndexDesc, typename T_Compare>
    inline void executeArgsortAll(
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path)
    {
        using Key = typename T_KeyDesc::element_type;
        using Index = typename T_IndexDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.keys.count);
        auto policy = hostPolicy();

        auto sortIndices = [&](auto keyIterator)
        {
            using KeyIt = std::decay_t<decltype(keyIterator)>;
            IndirectCompare<KeyIt, std::decay_t<decltype(nativeCompare)>> indirect{keyIterator, nativeCompare};
            if(descriptor.indices.contiguous)
            {
                auto* indexBase = descriptor.indices.data;
                thrust::sequence(policy, indexBase, indexBase + count, Index{0});
                thrustSortRange(indexBase, count, stability, indirect);
            }
            else
            {
                std::vector<Index> permutation(descriptor.keys.count);
                thrust::sequence(policy, permutation.data(), permutation.data() + count, Index{0});
                thrustSortRange(permutation.data(), count, stability, indirect);
                for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
                    descriptor.indices.data[descriptor.indices.offset(i)] = permutation[i];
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
            std::vector<Key> packedKeys;
            packedKeys.reserve(descriptor.keys.count);
            for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
                packedKeys.push_back(descriptor.keys.data[descriptor.keys.offset(i)]);
            std::vector<Index> permutation(descriptor.keys.count);
            thrust::sequence(policy, permutation.data(), permutation.data() + count, Index{0});
            IndirectCompare<Key const*, std::decay_t<decltype(nativeCompare)>> indirect{
                static_cast<Key const*>(packedKeys.data()),
                nativeCompare};
            thrustSortRange(permutation.data(), count, stability, indirect);
            for(std::size_t i = 0u; i < descriptor.keys.count; ++i)
                descriptor.indices.data[descriptor.indices.offset(i)] = permutation[i];
        }
    }

    template<unsigned T_Axis, typename T_KeyDesc, typename T_IndexDesc, typename T_Compare>
    inline void executeArgsortAlong(
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        testing::Path path)
    {
        using Key = typename T_KeyDesc::element_type;
        using Index = typename T_IndexDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const keyGeometry = sliceGeometry<T_Axis>(descriptor.keys);
        auto const indexGeometry = sliceGeometry<T_Axis>(descriptor.indices);
        auto const sliceLength = static_cast<std::ptrdiff_t>(keyGeometry.sliceLength);
        auto const keyStride = static_cast<std::ptrdiff_t>(keyGeometry.sliceStride);
        auto policy = hostPolicy();

        if(path == testing::Path::argsortDirect)
        {
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                thrust::sequence(policy, indexBase, indexBase + sliceLength, Index{0});
                IndirectCompare<Key const*, std::decay_t<decltype(nativeCompare)>> indirect{keyBase, nativeCompare};
                thrustSortRange(indexBase, sliceLength, stability, indirect);
            }
        }
        else if(path == testing::Path::argsortIndirect)
        {
            std::vector<Index> permutation;
            if(indexGeometry.sliceStride != 1u)
                permutation.resize(keyGeometry.sliceLength);

            auto processSlice = [&](auto keyIterator, std::size_t slice)
            {
                using KeyIt = std::decay_t<decltype(keyIterator)>;
                auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                IndirectCompare<KeyIt, std::decay_t<decltype(nativeCompare)>> indirect{keyIterator, nativeCompare};
                if(indexGeometry.sliceStride == 1u)
                {
                    thrust::sequence(policy, indexBase, indexBase + sliceLength, Index{0});
                    thrustSortRange(indexBase, sliceLength, stability, indirect);
                }
                else
                {
                    thrust::sequence(policy, permutation.data(), permutation.data() + sliceLength, Index{0});
                    thrustSortRange(permutation.data(), sliceLength, stability, indirect);
                    for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                        indexBase[k * indexGeometry.sliceStride] = permutation[k];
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
            std::vector<Key> packedKeys;
            packedKeys.reserve(keyGeometry.sliceLength);
            std::vector<Index> permutation(keyGeometry.sliceLength);
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                packedKeys.clear();
                for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                    packedKeys.push_back(keyBase[k * keyGeometry.sliceStride]);
                thrust::sequence(policy, permutation.data(), permutation.data() + sliceLength, Index{0});
                IndirectCompare<Key const*, std::decay_t<decltype(nativeCompare)>> indirect{
                    static_cast<Key const*>(packedKeys.data()),
                    nativeCompare};
                thrustSortRange(permutation.data(), sliceLength, stability, indirect);
                for(std::size_t k = 0u; k < keyGeometry.sliceLength; ++k)
                    indexBase[k * indexGeometry.sliceStride] = permutation[k];
            }
        }
    }
} // namespace alpaka::sort::internal::host_thrust
#endif

namespace alpaka::sort::internal
{
    template<typename T_DeviceKind, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortFn::Spec<alpaka::api::Host, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::CpuSerial,
        T_Descriptor descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_Descriptor::writable, "alpaka::sort: sort requires a writable view descriptor.");
        using SerialTraits = BackendTraits<StdSerialBackendTag>;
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
                if constexpr(!SerialTraits::supportsCustomIterators)
                    throw std::invalid_argument(
                        forcedAdapterUnsupportedMessage(testing::familyOperationName(family), "stdSerial"));
                path = testing::Path::sliceLoopAdapter;
            }
            else
            {
                if(geometry.sliceContiguous)
                    path = testing::Path::sliceLoopContiguous;
                else if constexpr(SerialTraits::supportsCustomIterators)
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
                if constexpr(!SerialTraits::supportsCustomIterators)
                    throw std::invalid_argument(
                        forcedAdapterUnsupportedMessage(testing::familyOperationName(family), "stdSerial"));
                path = testing::Path::adapter;
            }
            else
            {
                if(descriptor.contiguous)
                    path = testing::Path::contiguousPointer;
                else if constexpr(SerialTraits::supportsCustomIterators)
                    path = testing::Path::adapter;
                else
                    path = testing::Path::packed;
            }
        }

        auto const sliceCount = [&]() -> std::size_t
        {
            if constexpr(T_Scope::isAlong)
                return sliceGeometry<T_Scope::axis>(descriptor).sliceCount;
            else
                return 1u;
        }();

        testing::emit(
            testing::DispatchRecord{
                .family = family,
                .backend = testing::Backend::stdSerial,
                .path = path,
                .api = "Host",
                .deviceKind = deviceKindName<T_DeviceKind>(),
                .executor = "CpuSerial",
                .rank = T_Descriptor::rank,
                .along = T_Scope::isAlong,
                .axis = scopeAxis<T_Scope>(),
                .keysContiguous = descriptor.contiguous,
                .valuesContiguous = true,
                .elements = descriptor.count,
                .sliceCount = sliceCount});

        queue.enqueueNativeFn(
            [descriptor, stability, compare, path](auto const&)
            {
                if constexpr(T_Scope::isAlong)
                    host_serial::executeSortAlong<T_Scope::axis>(descriptor, stability, compare, path);
                else
                    host_serial::executeSortAll(descriptor, stability, compare, path);
            });
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_ValueDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortByKeyFn::Spec<alpaka::api::Host, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::CpuSerial,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(
            T_KeyDesc::writable && T_ValueDesc::writable,
            "alpaka::sort: sortByKey requires writable keys and values.");
        using SerialTraits = BackendTraits<StdSerialBackendTag>;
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
                if constexpr(!SerialTraits::supportsZipIterators)
                    throw std::invalid_argument(
                        forcedAdapterUnsupportedMessage(testing::familyOperationName(family), "stdSerial"));
                path = testing::Path::sliceLoopAdapter;
            }
            else if(keyGeometry.sliceStride == 1u && valueGeometry.sliceStride == 1u)
                path = testing::Path::sliceLoopContiguous;
            else if constexpr(SerialTraits::supportsZipIterators)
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
                if constexpr(!SerialTraits::supportsZipIterators)
                    throw std::invalid_argument(
                        forcedAdapterUnsupportedMessage(testing::familyOperationName(family), "stdSerial"));
                path = testing::Path::adapter;
            }
            else if(descriptor.keys.contiguous && descriptor.values.contiguous)
                path = testing::Path::contiguousPointer;
            else if constexpr(SerialTraits::supportsZipIterators)
                path = testing::Path::adapter;
            else
                path = testing::Path::packed;
        }

        testing::emit(
            testing::DispatchRecord{
                .family = family,
                .backend = testing::Backend::stdSerial,
                .path = path,
                .api = "Host",
                .deviceKind = deviceKindName<T_DeviceKind>(),
                .executor = "CpuSerial",
                .rank = T_KeyDesc::rank,
                .along = T_Scope::isAlong,
                .axis = scopeAxis<T_Scope>(),
                .keysContiguous = descriptor.keys.contiguous,
                .valuesContiguous = descriptor.values.contiguous,
                .elements = descriptor.keys.count,
                .sliceCount = sliceCount});

        queue.enqueueNativeFn(
            [descriptor, stability, compare, path](auto const&)
            {
                if constexpr(T_Scope::isAlong)
                    host_serial::executeSortByKeyAlong<T_Scope::axis>(descriptor, stability, compare, path);
                else
                    host_serial::executeSortByKeyAll(descriptor, stability, compare, path);
            });
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_IndexDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        ArgsortFn::Spec<alpaka::api::Host, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::CpuSerial,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_IndexDesc::writable, "alpaka::sort: argsort requires writable indices.");
        using SerialTraits = BackendTraits<StdSerialBackendTag>;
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
                        .backend = testing::Backend::stdSerial,
                        .path = testing::Path::trivialIndexZero,
                        .api = "Host",
                        .deviceKind = deviceKindName<T_DeviceKind>(),
                        .executor = "CpuSerial",
                        .rank = T_KeyDesc::rank,
                        .along = true,
                        .axis = T_Scope::axis,
                        .keysContiguous = descriptor.keys.contiguous,
                        .valuesContiguous = descriptor.indices.contiguous,
                        .elements = descriptor.keys.count,
                        .sliceCount = sliceCount});
                queue.enqueueNativeFn([indices = descriptor.indices](auto const&)
                                      { host_serial::executeTrivialIndexZero<T_Scope>(indices); });
                return;
            }
            auto const indexGeometry = sliceGeometry<T_Scope::axis>(descriptor.indices);
            auto const override_ = testing::pathOverride();
            if(override_ == testing::PathOverride::forcePacking)
                path = testing::Path::argsortPacked;
            else if(override_ == testing::PathOverride::forceAdapter)
            {
                if constexpr(!SerialTraits::supportsCustomIterators)
                    throw std::invalid_argument(
                        forcedAdapterUnsupportedMessage(testing::familyOperationName(family), "stdSerial"));
                path = testing::Path::argsortIndirect;
            }
            else if(keyGeometry.sliceStride == 1u && indexGeometry.sliceStride == 1u)
                path = testing::Path::argsortDirect;
            else if constexpr(SerialTraits::supportsCustomIterators)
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
                        .backend = testing::Backend::stdSerial,
                        .path = testing::Path::trivialIndexZero,
                        .api = "Host",
                        .deviceKind = deviceKindName<T_DeviceKind>(),
                        .executor = "CpuSerial",
                        .rank = T_KeyDesc::rank,
                        .along = false,
                        .axis = 0u,
                        .keysContiguous = descriptor.keys.contiguous,
                        .valuesContiguous = descriptor.indices.contiguous,
                        .elements = descriptor.keys.count,
                        .sliceCount = 1u});
                queue.enqueueNativeFn([indices = descriptor.indices](auto const&)
                                      { host_serial::executeTrivialIndexZero<T_Scope>(indices); });
                return;
            }
            auto const override_ = testing::pathOverride();
            if(override_ == testing::PathOverride::forcePacking)
                path = testing::Path::argsortPacked;
            else if(override_ == testing::PathOverride::forceAdapter)
            {
                if constexpr(!SerialTraits::supportsCustomIterators)
                    throw std::invalid_argument(
                        forcedAdapterUnsupportedMessage(testing::familyOperationName(family), "stdSerial"));
                path = testing::Path::argsortIndirect;
            }
            else if(descriptor.keys.contiguous && descriptor.indices.contiguous)
                path = testing::Path::argsortDirect;
            else if constexpr(SerialTraits::supportsCustomIterators)
                path = testing::Path::argsortIndirect;
            else
                path = testing::Path::argsortPacked;
        }

        testing::emit(
            testing::DispatchRecord{
                .family = family,
                .backend = testing::Backend::stdSerial,
                .path = path,
                .api = "Host",
                .deviceKind = deviceKindName<T_DeviceKind>(),
                .executor = "CpuSerial",
                .rank = T_KeyDesc::rank,
                .along = T_Scope::isAlong,
                .axis = scopeAxis<T_Scope>(),
                .keysContiguous = descriptor.keys.contiguous,
                .valuesContiguous = descriptor.indices.contiguous,
                .elements = descriptor.keys.count,
                .sliceCount = sliceCount});

        queue.enqueueNativeFn(
            [descriptor, stability, compare, path](auto const&)
            {
                if constexpr(T_Scope::isAlong)
                    host_serial::executeArgsortAlong<T_Scope::axis>(descriptor, stability, compare, path);
                else
                    host_serial::executeArgsortAll(descriptor, stability, compare, path);
            });
    }

#if ALPAKAV_HAS_SORT_THRUST_OMP || ALPAKAV_HAS_SORT_THRUST_TBB
    template<
        typename T_BackendTag,
        typename T_DeviceKind,
        typename T_Queue,
        typename T_Descriptor,
        typename T_Scope,
        typename T_Compare>
    void thrustDispatchSort(
        T_Queue&& queue,
        T_Descriptor descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        using Traits = BackendTraits<T_BackendTag>;
        using Info = ThrustBackendInfo<T_BackendTag>;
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

        auto const sliceCount = [&]() -> std::size_t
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
                .api = "Host",
                .deviceKind = deviceKindName<T_DeviceKind>(),
                .executor = Info::executorName,
                .rank = T_Descriptor::rank,
                .along = T_Scope::isAlong,
                .axis = scopeAxis<T_Scope>(),
                .keysContiguous = descriptor.contiguous,
                .valuesContiguous = true,
                .elements = descriptor.count,
                .sliceCount = sliceCount});

        queue.enqueueNativeFn(
            [descriptor, stability, compare, path](auto const&)
            {
                if constexpr(T_Scope::isAlong)
                    host_thrust::executeSortAlong<T_Scope::axis>(descriptor, stability, compare, path);
                else
                    host_thrust::executeSortAll(descriptor, stability, compare, path);
            });
    }

    template<
        typename T_BackendTag,
        typename T_DeviceKind,
        typename T_Queue,
        typename T_KeyDesc,
        typename T_ValueDesc,
        typename T_Scope,
        typename T_Compare>
    void thrustDispatchSortByKey(
        T_Queue&& queue,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        using Traits = BackendTraits<T_BackendTag>;
        using Info = ThrustBackendInfo<T_BackendTag>;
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
                .api = "Host",
                .deviceKind = deviceKindName<T_DeviceKind>(),
                .executor = Info::executorName,
                .rank = T_KeyDesc::rank,
                .along = T_Scope::isAlong,
                .axis = scopeAxis<T_Scope>(),
                .keysContiguous = descriptor.keys.contiguous,
                .valuesContiguous = descriptor.values.contiguous,
                .elements = descriptor.keys.count,
                .sliceCount = sliceCount});

        queue.enqueueNativeFn(
            [descriptor, stability, compare, path](auto const&)
            {
                if constexpr(T_Scope::isAlong)
                    host_thrust::executeSortByKeyAlong<T_Scope::axis>(descriptor, stability, compare, path);
                else
                    host_thrust::executeSortByKeyAll(descriptor, stability, compare, path);
            });
    }

    template<
        typename T_BackendTag,
        typename T_DeviceKind,
        typename T_Queue,
        typename T_KeyDesc,
        typename T_IndexDesc,
        typename T_Scope,
        typename T_Compare>
    void thrustDispatchArgsort(
        T_Queue&& queue,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        using Traits = BackendTraits<T_BackendTag>;
        using Info = ThrustBackendInfo<T_BackendTag>;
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
                        .api = "Host",
                        .deviceKind = deviceKindName<T_DeviceKind>(),
                        .executor = Info::executorName,
                        .rank = T_KeyDesc::rank,
                        .along = true,
                        .axis = T_Scope::axis,
                        .keysContiguous = descriptor.keys.contiguous,
                        .valuesContiguous = descriptor.indices.contiguous,
                        .elements = descriptor.keys.count,
                        .sliceCount = sliceCount});
                queue.enqueueNativeFn([indices = descriptor.indices](auto const&)
                                      { host_serial::executeTrivialIndexZero<T_Scope>(indices); });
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
                        .api = "Host",
                        .deviceKind = deviceKindName<T_DeviceKind>(),
                        .executor = Info::executorName,
                        .rank = T_KeyDesc::rank,
                        .along = false,
                        .axis = 0u,
                        .keysContiguous = descriptor.keys.contiguous,
                        .valuesContiguous = descriptor.indices.contiguous,
                        .elements = descriptor.keys.count,
                        .sliceCount = 1u});
                queue.enqueueNativeFn([indices = descriptor.indices](auto const&)
                                      { host_serial::executeTrivialIndexZero<T_Scope>(indices); });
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
                .api = "Host",
                .deviceKind = deviceKindName<T_DeviceKind>(),
                .executor = Info::executorName,
                .rank = T_KeyDesc::rank,
                .along = T_Scope::isAlong,
                .axis = scopeAxis<T_Scope>(),
                .keysContiguous = descriptor.keys.contiguous,
                .valuesContiguous = descriptor.indices.contiguous,
                .elements = descriptor.keys.count,
                .sliceCount = sliceCount});

        queue.enqueueNativeFn(
            [descriptor, stability, compare, path](auto const&)
            {
                if constexpr(T_Scope::isAlong)
                    host_thrust::executeArgsortAlong<T_Scope::axis>(descriptor, stability, compare, path);
                else
                    host_thrust::executeArgsortAll(descriptor, stability, compare, path);
            });
    }
#endif

    // Host Thrust backends are selected by executor tag, never by IsSeqExecutor. A backend that was not built
    // resolves to an overload that throws an actionable diagnostic on the caller thread before enqueueing work.
    template<typename T_DeviceKind, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortFn::Spec<alpaka::api::Host, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::CpuOmpBlocks,
        T_Descriptor descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_Descriptor::writable, "alpaka::sort: sort requires a writable view descriptor.");
#if ALPAKAV_HAS_SORT_THRUST_OMP
        thrustDispatchSort<ThrustOmpBackendTag, T_DeviceKind>(queue, descriptor, scope, stability, compare);
#else
        (void) queue;
        (void) descriptor;
        (void) stability;
        (void) compare;
        throw std::invalid_argument(hostOmpUnavailableMessage());
#endif
    }

    template<typename T_DeviceKind, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortFn::Spec<alpaka::api::Host, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::CpuTbbBlocks,
        T_Descriptor descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_Descriptor::writable, "alpaka::sort: sort requires a writable view descriptor.");
#if ALPAKAV_HAS_SORT_THRUST_TBB
        thrustDispatchSort<ThrustTbbBackendTag, T_DeviceKind>(queue, descriptor, scope, stability, compare);
#else
        (void) queue;
        (void) descriptor;
        (void) stability;
        (void) compare;
        throw std::invalid_argument(
            "alpaka::sort: executor 'CpuTbbBlocks' requires the Thrust/TBB sorting backend, but alpakaVendor was "
            "built without alpakaV_SORT_THRUST_TBB. Reconfigure with -DalpakaV_SORT_THRUST_TBB=ON.");
#endif
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_ValueDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortByKeyFn::Spec<alpaka::api::Host, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::CpuOmpBlocks,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(
            T_KeyDesc::writable && T_ValueDesc::writable,
            "alpaka::sort: sortByKey requires writable keys and values.");
#if ALPAKAV_HAS_SORT_THRUST_OMP
        thrustDispatchSortByKey<ThrustOmpBackendTag, T_DeviceKind>(queue, descriptor, scope, stability, compare);
#else
        (void) queue;
        (void) descriptor;
        (void) stability;
        (void) compare;
        throw std::invalid_argument(hostOmpUnavailableMessage());
#endif
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_ValueDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortByKeyFn::Spec<alpaka::api::Host, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::CpuTbbBlocks,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(
            T_KeyDesc::writable && T_ValueDesc::writable,
            "alpaka::sort: sortByKey requires writable keys and values.");
#if ALPAKAV_HAS_SORT_THRUST_TBB
        thrustDispatchSortByKey<ThrustTbbBackendTag, T_DeviceKind>(queue, descriptor, scope, stability, compare);
#else
        (void) queue;
        (void) descriptor;
        (void) stability;
        (void) compare;
        throw std::invalid_argument(
            "alpaka::sort: executor 'CpuTbbBlocks' requires the Thrust/TBB sorting backend, but alpakaVendor was "
            "built without alpakaV_SORT_THRUST_TBB. Reconfigure with -DalpakaV_SORT_THRUST_TBB=ON.");
#endif
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_IndexDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        ArgsortFn::Spec<alpaka::api::Host, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::CpuOmpBlocks,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_IndexDesc::writable, "alpaka::sort: argsort requires writable indices.");
#if ALPAKAV_HAS_SORT_THRUST_OMP
        thrustDispatchArgsort<ThrustOmpBackendTag, T_DeviceKind>(queue, descriptor, scope, stability, compare);
#else
        (void) queue;
        (void) descriptor;
        (void) stability;
        (void) compare;
        throw std::invalid_argument(hostOmpUnavailableMessage());
#endif
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_IndexDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        ArgsortFn::Spec<alpaka::api::Host, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::CpuTbbBlocks,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_IndexDesc::writable, "alpaka::sort: argsort requires writable indices.");
#if ALPAKAV_HAS_SORT_THRUST_TBB
        thrustDispatchArgsort<ThrustTbbBackendTag, T_DeviceKind>(queue, descriptor, scope, stability, compare);
#else
        (void) queue;
        (void) descriptor;
        (void) stability;
        (void) compare;
        throw std::invalid_argument(
            "alpaka::sort: executor 'CpuTbbBlocks' requires the Thrust/TBB sorting backend, but alpakaVendor was "
            "built without alpakaV_SORT_THRUST_TBB. Reconfigure with -DalpakaV_SORT_THRUST_TBB=ON.");
#endif
    }
} // namespace alpaka::sort::internal
