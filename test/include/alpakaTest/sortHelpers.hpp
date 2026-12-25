/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>
#include <alpaka/sort/internal/testing.hpp>

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace alpakaVendor::test::sort
{
    constexpr std::array<std::size_t, 13> SortSizes = {0, 1, 2, 3, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025};
    constexpr std::size_t LargeSeededSize = 65537;
    constexpr std::size_t VeryLargeSeededSize = 1'048'579;

    enum class Distribution
    {
        Ascending,
        Descending,
        AllEqual,
        DuplicateHeavy,
        AlternatingExtremes,
        RandomSeeded,
        NearlySorted
    };

    constexpr std::array<Distribution, 7> AllDistributions
        = {Distribution::Ascending,
           Distribution::Descending,
           Distribution::AllEqual,
           Distribution::DuplicateHeavy,
           Distribution::AlternatingExtremes,
           Distribution::RandomSeeded,
           Distribution::NearlySorted};

    template<typename T>
    std::vector<T> makeData(Distribution distribution, std::size_t count, std::uint64_t seed = 0x5EED'1234u)
    {
        std::vector<T> values(count);
        std::mt19937_64 rng(seed);
        switch(distribution)
        {
        case Distribution::Ascending:
            for(std::size_t i = 0u; i < count; ++i)
                values[i] = static_cast<T>(i);
            break;
        case Distribution::Descending:
            for(std::size_t i = 0u; i < count; ++i)
                values[i] = static_cast<T>(count - i);
            break;
        case Distribution::AllEqual:
            for(std::size_t i = 0u; i < count; ++i)
                values[i] = static_cast<T>(42);
            break;
        case Distribution::DuplicateHeavy:
            for(std::size_t i = 0u; i < count; ++i)
                values[i] = static_cast<T>(rng() % 5u);
            break;
        case Distribution::AlternatingExtremes:
            for(std::size_t i = 0u; i < count; ++i)
            {
                if constexpr(std::is_floating_point_v<T>)
                    values[i] = (i % 2u == 0u) ? static_cast<T>(-1.0e6) : static_cast<T>(1.0e6);
                else
                    values[i] = (i % 2u == 0u) ? std::numeric_limits<T>::lowest() : std::numeric_limits<T>::max();
            }
            break;
        case Distribution::RandomSeeded:
            for(std::size_t i = 0u; i < count; ++i)
                values[i] = static_cast<T>(rng());
            break;
        case Distribution::NearlySorted:
            for(std::size_t i = 0u; i < count; ++i)
                values[i] = static_cast<T>(i);
            for(std::size_t i = 1u; i + 1u < count; i += 97u)
                std::swap(values[i], values[i + 1u]);
            if(count > 3u)
                std::swap(values[0], values[count - 1u]);
            break;
        }
        return values;
    }

    struct RecordKey
    {
        std::uint32_t tag = 0u;
        std::int16_t payload = 0;
    };

    struct RecordTagLess
    {
        ALPAKA_FN_HOST_ACC bool operator()(RecordKey const& a, RecordKey const& b) const
        {
            if(a.tag != b.tag)
                return a.tag < b.tag;
            return a.payload < b.payload;
        }
    };

    struct RecordPayloadLess
    {
        ALPAKA_FN_HOST_ACC bool operator()(RecordKey const& a, RecordKey const& b) const
        {
            if(a.payload != b.payload)
                return a.payload < b.payload;
            return a.tag < b.tag;
        }
    };

    /** Device-safe NaN-last ascending comparator: all NaNs are equivalent and sort after all numbers. */
    struct NaNLastLess
    {
        template<typename T>
        ALPAKA_FN_HOST_ACC bool operator()(T const& a, T const& b) const
        {
            bool const aNaN = a != a;
            bool const bNaN = b != b;
            if(aNaN || bNaN)
                return !aNaN && bNaN;
            return a < b;
        }
    };

    /** Device-safe NaN-last descending comparator: all NaNs are equivalent and sort after all numbers. */
    struct NaNLastGreater
    {
        template<typename T>
        ALPAKA_FN_HOST_ACC bool operator()(T const& a, T const& b) const
        {
            bool const aNaN = a != a;
            bool const bNaN = b != b;
            if(aNaN || bNaN)
                return !aNaN && bNaN;
            return a > b;
        }
    };

    /** Custom bucket order comparator: order by bucket 2, then 0, then 1, then by value. */
    struct BucketOrderLess
    {
        static constexpr int bucket(int value)
        {
            int remainder = value % 3;
            if(remainder < 0)
                remainder += 3;
            return remainder == 2 ? 0 : remainder == 0 ? 1 : 2;
        }

        ALPAKA_FN_HOST_ACC bool operator()(int a, int b) const
        {
            int const bucketA = bucket(a);
            int const bucketB = bucket(b);
            if(bucketA != bucketB)
                return bucketA < bucketB;
            return a < b;
        }
    };

    template<typename T_View>
    using ViewElement_t = std::remove_cv_t<alpaka::GetValueType_t<std::remove_cvref_t<T_View>>>;

    /** Independent logical element offsets (in elements) computed directly from extents and byte pitches. */
    template<typename T_View>
    std::vector<std::size_t> logicalOffsets(T_View const& view)
    {
        constexpr std::size_t rank = std::remove_cvref_t<T_View>::dim();
        using Element = ViewElement_t<T_View>;
        auto extentsVec = alpaka::onHost::getExtents(view);
        auto pitchesVec = alpaka::onHost::getPitches(view);
        std::size_t count = 1u;
        for(std::size_t d = 0u; d < rank; ++d)
            count *= static_cast<std::size_t>(extentsVec[d]);
        std::vector<std::size_t> offsets;
        offsets.reserve(count);
        for(std::size_t flat = 0u; flat < count; ++flat)
        {
            std::size_t remaining = flat;
            std::size_t offset = 0u;
            for(std::size_t d = rank; d-- > 0u;)
            {
                std::size_t const extent = static_cast<std::size_t>(extentsVec[d]);
                if(extent == 1u)
                    continue;
                std::size_t const coordinate = remaining % extent;
                remaining /= extent;
                offset += coordinate * (static_cast<std::size_t>(pitchesVec[d]) / sizeof(Element));
            }
            offsets.push_back(offset);
        }
        return offsets;
    }

    template<typename T_View>
    std::vector<ViewElement_t<T_View>> readLogical(T_View const& view)
    {
        using Element = ViewElement_t<T_View>;
        auto const* base = view.data();
        std::vector<Element> values;
        auto offsets = logicalOffsets(view);
        values.reserve(offsets.size());
        for(auto offset : offsets)
            values.push_back(base[offset]);
        return values;
    }

    template<typename T_View>
    void writeLogical(T_View& view, std::vector<ViewElement_t<T_View>> const& values)
    {
        auto* base = view.data();
        auto offsets = logicalOffsets(view);
        REQUIRE(offsets.size() == values.size());
        for(std::size_t i = 0u; i < offsets.size(); ++i)
            base[offsets[i]] = values[i];
    }

    /** Independent per-slice logical offsets for an axis; slices enumerate non-axis coordinates row-major. */
    template<unsigned T_Axis, typename T_View>
    std::vector<std::vector<std::size_t>> logicalSliceOffsets(T_View const& view)
    {
        constexpr std::size_t rank = std::remove_cvref_t<T_View>::dim();
        using Element = ViewElement_t<T_View>;
        auto extentsVec = alpaka::onHost::getExtents(view);
        auto pitchesVec = alpaka::onHost::getPitches(view);
        std::size_t sliceCount = 1u;
        for(std::size_t d = 0u; d < rank; ++d)
        {
            if(d != T_Axis)
                sliceCount *= static_cast<std::size_t>(extentsVec[d]);
        }
        std::size_t const sliceLength = static_cast<std::size_t>(extentsVec[T_Axis]);
        std::vector<std::vector<std::size_t>> slices(sliceCount);
        for(std::size_t slice = 0u; slice < sliceCount; ++slice)
        {
            std::size_t remaining = slice;
            std::size_t baseOffset = 0u;
            for(std::size_t d = rank; d-- > 0u;)
            {
                if(d == T_Axis)
                    continue;
                std::size_t const extent = static_cast<std::size_t>(extentsVec[d]);
                if(extent == 1u)
                    continue;
                std::size_t const coordinate = remaining % extent;
                remaining /= extent;
                baseOffset += coordinate * (static_cast<std::size_t>(pitchesVec[d]) / sizeof(Element));
            }
            slices[slice].reserve(sliceLength);
            std::size_t const axisPitch = static_cast<std::size_t>(pitchesVec[T_Axis]) / sizeof(Element);
            for(std::size_t k = 0u; k < sliceLength; ++k)
                slices[slice].push_back(baseOffset + k * axisPitch);
        }
        return slices;
    }

    /** Host-to-device copy into a 1D SharedBuffer, completed before returning.
     *
     * Callers often pass temporary vectors and the host staging pointer would otherwise dangle while an asynchronous
     * queue (for example SYCL) is still copying. Waiting here keeps the staging storage alive for the copy.
     */
    template<typename T_Queue, typename T_HostDevice, typename T_Buffer, typename T>
    void uploadToDevice(T_Queue& queue, T_HostDevice const& hostDevice, T_Buffer& buffer, std::vector<T> const& values)
    {
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        auto hostView = alpaka::makeView(hostDevice, const_cast<T*>(values.data()), Vec1{values.size()});
        auto deviceView = alpaka::makeView(buffer);
        alpaka::onHost::memcpy(queue, deviceView, hostView);
        alpaka::onHost::wait(queue);
    }

    /** Queue-ordered device-to-host copy from a 1D SharedBuffer; waits on the queue before returning. */
    template<typename T, typename T_Queue, typename T_HostDevice, typename T_Buffer>
    std::vector<T> downloadFromDevice(
        T_Queue& queue,
        T_HostDevice const& hostDevice,
        T_Buffer& buffer,
        std::size_t count)
    {
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        std::vector<T> values(count);
        auto hostView = alpaka::makeView(hostDevice, values.data(), Vec1{count});
        auto deviceView = alpaka::makeView(buffer);
        alpaka::onHost::memcpy(queue, hostView, deviceView);
        alpaka::onHost::wait(queue);
        return values;
    }

    template<typename T_View>
    std::vector<std::uint8_t> snapshotBytes(T_View const& view, std::size_t byteCount)
    {
        if(byteCount == 0u)
            return {};
        auto const* begin = reinterpret_cast<std::uint8_t const*>(view.data());
        return std::vector<std::uint8_t>(begin, begin + byteCount);
    }

    /** Assert that every allocation byte that is not part of a logical element kept its sentinel value. */
    template<typename T_View>
    void checkPaddingUntouched(
        T_View const& view,
        void const* allocationBegin,
        std::size_t allocationBytes,
        std::vector<std::uint8_t> const& snapshotBefore)
    {
        using Element = ViewElement_t<T_View>;
        REQUIRE(snapshotBefore.size() == allocationBytes);
        auto const* current = reinterpret_cast<std::uint8_t const*>(allocationBegin);
        auto const* viewBegin = reinterpret_cast<std::uint8_t const*>(view.data());
        std::size_t const baseOffset = static_cast<std::size_t>(viewBegin - current);
        std::vector<bool> logical(allocationBytes, false);
        auto offsets = logicalOffsets(view);
        for(auto offset : offsets)
        {
            std::size_t const byteStart = baseOffset + offset * sizeof(Element);
            REQUIRE(byteStart + sizeof(Element) <= allocationBytes);
            for(std::size_t b = 0u; b < sizeof(Element); ++b)
                logical[byteStart + b] = true;
        }
        for(std::size_t i = 0u; i < allocationBytes; ++i)
        {
            if(!logical[i] && current[i] != snapshotBefore[i])
            {
                INFO("padding byte " << i << " was modified");
                CHECK(current[i] == snapshotBefore[i]);
            }
        }
    }

    template<typename T, typename T_Compare>
    std::vector<T> sortedCopy(std::vector<T> values, T_Compare compare, bool stable = false)
    {
        if(stable)
            std::stable_sort(values.begin(), values.end(), compare);
        else
            std::sort(values.begin(), values.end(), compare);
        return values;
    }

    template<typename T_Key, typename T_Compare>
    std::vector<std::size_t> stableOrderOfKeys(std::vector<T_Key> const& keys, T_Compare compare)
    {
        std::vector<std::size_t> order(keys.size());
        for(std::size_t i = 0u; i < keys.size(); ++i)
            order[i] = i;
        std::stable_sort(
            order.begin(),
            order.end(),
            [&](std::size_t a, std::size_t b) { return compare(keys[a], keys[b]); });
        return order;
    }

    inline void checkSameBytes(std::vector<std::uint8_t> const& a, std::vector<std::uint8_t> const& b)
    {
        REQUIRE(a.size() == b.size());
        if(a.empty())
            return;
        CHECK(std::memcmp(a.data(), b.data(), a.size()) == 0);
    }

    /** Wait briefly for deferred workspace release markers to run before asserting balanced statistics.
     *
     * Deferred host tasks are not synchronised by wait() on every queue backend (for example SYCL host tasks), so a
     * bounded spin lets the callback thread finish while a real leak still fails the following CHECK.
     */
    inline void waitForWorkspaceBalance(std::size_t maxSpins = 2'000'000u)
    {
        auto const& stats = alpaka::sort::internal::testing::workspaceStats();
        for(std::size_t spin = 0u; spin < maxSpins && stats.allocations.load() != stats.deallocations.load(); ++spin)
            std::this_thread::yield();
    }
} // namespace alpakaVendor::test::sort
