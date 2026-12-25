/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <algorithm>
#include <alpakaTest/sortHelpers.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace alpakaVendor::test::sort;

namespace
{
    constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);
    constexpr std::uint64_t Sentinel64 = 0xA5A5'A5A5'A5A5'A5A5ull;

    template<typename T_Key, typename T_Value>
    void runPairSizeMatrix()
    {
        auto device = alpaka::onHost::makeHostDevice();
        auto queue = device.makeQueue();
        for(std::size_t size : SortSizes)
        {
            for(auto distribution : AllDistributions)
            {
                auto keysOriginal = makeData<T_Key>(distribution, size, 0x900du + size);
                std::vector<T_Value> valuesOriginal(size);
                for(std::size_t i = 0u; i < size; ++i)
                    valuesOriginal[i] = static_cast<T_Value>(i);

                auto keys = keysOriginal;
                auto values = valuesOriginal;
                auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{size});
                auto valueView = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{size});

                if(distribution == Distribution::Ascending || distribution == Distribution::RandomSeeded)
                    alpaka::sort::onHost::sortByKey(queue, alpaka::exec::cpuSerial, keyView, valueView);
                else
                    alpaka::sort::onHost::sortByKey(
                        queue,
                        alpaka::exec::cpuSerial,
                        keyView,
                        valueView,
                        alpaka::sort::Greater{});
                alpaka::onHost::wait(queue);

                bool const descending
                    = !(distribution == Distribution::Ascending || distribution == Distribution::RandomSeeded);
                auto expectedKeys = descending ? sortedCopy(keysOriginal, std::greater<T_Key>{})
                                               : sortedCopy(keysOriginal, std::less<T_Key>{});
                CHECK(keys == expectedKeys);
                // Values are unique IDs referencing the original key at the same logical position.
                std::vector<bool> seen(size, false);
                for(std::size_t i = 0u; i < size; ++i)
                {
                    auto id = static_cast<std::size_t>(values[i]);
                    REQUIRE(id < size);
                    CHECK(!seen[id]);
                    seen[id] = true;
                    CHECK(keys[i] == keysOriginal[id]);
                }
            }
        }
    }

    template<typename T_Key, typename T_Value>
    void checkStablePairs1D(std::size_t size)
    {
        auto device = alpaka::onHost::makeHostDevice();
        auto queue = device.makeQueue();
        auto keysOriginal = makeData<T_Key>(Distribution::DuplicateHeavy, size, 77u);
        std::vector<T_Value> valuesOriginal(size);
        for(std::size_t i = 0u; i < size; ++i)
            valuesOriginal[i] = static_cast<T_Value>(i);
        auto keys = keysOriginal;
        auto values = valuesOriginal;
        auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{size});
        auto valueView = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{size});
        alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::cpuSerial, keyView, valueView);
        alpaka::onHost::wait(queue);
        auto order = stableOrderOfKeys(keysOriginal, std::less<T_Key>{});
        auto expectedKeys = sortedCopy(keysOriginal, std::less<T_Key>{}, true);
        CHECK(keys == expectedKeys);
        REQUIRE(values.size() == order.size());
        for(std::size_t i = 0u; i < size; ++i)
            CHECK(static_cast<std::size_t>(values[i]) == order[i]);

        // Descending stable ordering.
        keys = keysOriginal;
        values = valuesOriginal;
        alpaka::sort::onHost::stableSortByKey(
            queue,
            alpaka::exec::cpuSerial,
            keyView,
            valueView,
            alpaka::sort::Greater{});
        alpaka::onHost::wait(queue);
        auto orderDesc = stableOrderOfKeys(keysOriginal, std::greater<T_Key>{});
        for(std::size_t i = 0u; i < size; ++i)
            CHECK(static_cast<std::size_t>(values[i]) == orderDesc[i]);
    }

    template<unsigned T_Axis, typename T_KeyView, typename T_ValueView>
    void checkPairAlong(T_KeyView& keyView, T_ValueView& valueView, T_KeyView const& originalKeyView)
    {
        // valueView holds unique IDs (row-major logical flat indices of the original arrays).
        auto keyOffsets = logicalSliceOffsets<T_Axis>(keyView);
        auto valueOffsets = logicalSliceOffsets<T_Axis>(valueView);
        REQUIRE(keyOffsets.size() == valueOffsets.size());
        auto const keyOrig = readLogical(originalKeyView);
        auto const* keyBase = keyView.data();
        auto const* valueBase = valueView.data();
        using Key = ViewElement_t<T_KeyView>;
        for(std::size_t s = 0u; s < keyOffsets.size(); ++s)
        {
            REQUIRE(keyOffsets[s].size() == valueOffsets[s].size());
            std::vector<Key> sliceKeys;
            for(std::size_t k = 0u; k < keyOffsets[s].size(); ++k)
            {
                Key const key = keyBase[keyOffsets[s][k]];
                auto const id = static_cast<std::size_t>(valueBase[valueOffsets[s][k]]);
                REQUIRE(id < keyOrig.size());
                CHECK(key == keyOrig[id]);
                sliceKeys.push_back(key);
            }
            CHECK(std::is_sorted(sliceKeys.begin(), sliceKeys.end()));
        }
    }
} // namespace

TEST_CASE("serial sortByKey sizes and distributions", "[unit][sort][sort-serial]")
{
    runPairSizeMatrix<std::int32_t, std::uint64_t>();
    runPairSizeMatrix<std::uint32_t, std::int32_t>();
    runPairSizeMatrix<std::int64_t, std::uint32_t>();
    runPairSizeMatrix<std::uint64_t, std::uint64_t>();
    runPairSizeMatrix<float, std::uint32_t>();
    runPairSizeMatrix<double, std::uint64_t>();
}

TEST_CASE("serial stable sortByKey duplicate ids", "[unit][sort][sort-serial]")
{
    checkStablePairs1D<std::int32_t, std::uint32_t>(257u);
    checkStablePairs1D<std::uint64_t, std::uint64_t>(1025u);
    checkStablePairs1D<float, std::uint32_t>(255u);
}

TEST_CASE("serial sortByKey differing pitches and padding guards", "[unit][sort][sort-serial][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    constexpr std::size_t rows = 3u;
    constexpr std::size_t cols = 4u;
    constexpr std::size_t count = rows * cols;

    auto keysOriginal = makeData<std::int32_t>(Distribution::DuplicateHeavy, count, 101u);
    std::vector<std::uint64_t> valuesOriginal(count);
    for(std::size_t i = 0u; i < count; ++i)
        valuesOriginal[i] = i;

    // Keys padded rows, values contiguous.
    {
        std::size_t const keyRowPitch = 7u;
        std::vector<std::int32_t> keyStorage(rows * keyRowPitch, Sentinel);
        // prefix/suffix guard elements around the logical matrix rows are not expressible with a single row pitch;
        // guard the trailing padding of the last row and the full padding cells.
        std::vector<std::uint64_t> valueStorage(count, 0u);
        auto keyView = alpaka::makeView(
            device,
            keyStorage.data(),
            Vec2{rows, cols},
            Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
        auto valueView = alpaka::makeView(device, valueStorage.data(), Vec2{rows, cols});
        writeLogical(keyView, keysOriginal);
        writeLogical(valueView, valuesOriginal);
        auto keySnapshot = snapshotBytes(
            alpaka::makeView(device, keyStorage.data(), alpaka::Vec<std::size_t, 1u>{keyStorage.size()}),
            keyStorage.size() * sizeof(std::int32_t));

        alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keyView, valueView);
        alpaka::onHost::wait(queue);

        auto keysNow = readLogical(keyView);
        auto valuesNow = readLogical(valueView);
        CHECK(keysNow == sortedCopy(keysOriginal, std::less<std::int32_t>{}));
        for(std::size_t i = 0u; i < count; ++i)
            CHECK(keysNow[i] == keysOriginal[static_cast<std::size_t>(valuesNow[i])]);
        checkPaddingUntouched(keyView, keyStorage.data(), keyStorage.size() * sizeof(std::int32_t), keySnapshot);
    }

    // Keys contiguous, values padded with different pitch.
    {
        std::size_t const valueRowPitch = 6u;
        std::vector<std::int32_t> keyStorage(count, 0);
        std::vector<std::uint64_t> valueStorage(rows * valueRowPitch, Sentinel64);
        auto keyView = alpaka::makeView(device, keyStorage.data(), Vec2{rows, cols});
        auto valueView = alpaka::makeView(
            device,
            valueStorage.data(),
            Vec2{rows, cols},
            Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
        writeLogical(keyView, keysOriginal);
        writeLogical(valueView, valuesOriginal);
        auto valueSnapshot = snapshotBytes(
            alpaka::makeView(device, valueStorage.data(), alpaka::Vec<std::size_t, 1u>{valueStorage.size()}),
            valueStorage.size() * sizeof(std::uint64_t));

        alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keyView, valueView);
        alpaka::onHost::wait(queue);
        auto keysNow = readLogical(keyView);
        auto valuesNow = readLogical(valueView);
        CHECK(keysNow == sortedCopy(keysOriginal, std::less<std::int32_t>{}));
        for(std::size_t i = 0u; i < count; ++i)
            CHECK(keysNow[i] == keysOriginal[static_cast<std::size_t>(valuesNow[i])]);
        checkPaddingUntouched(
            valueView,
            valueStorage.data(),
            valueStorage.size() * sizeof(std::uint64_t),
            valueSnapshot);
    }

    // Both padded with different pitches.
    {
        std::size_t const keyRowPitch = 7u;
        std::size_t const valueRowPitch = 5u;
        std::vector<std::int32_t> keyStorage(rows * keyRowPitch, Sentinel);
        std::vector<std::uint64_t> valueStorage(rows * valueRowPitch, Sentinel64);
        auto keyView = alpaka::makeView(
            device,
            keyStorage.data(),
            Vec2{rows, cols},
            Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
        auto valueView = alpaka::makeView(
            device,
            valueStorage.data(),
            Vec2{rows, cols},
            Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
        writeLogical(keyView, keysOriginal);
        writeLogical(valueView, valuesOriginal);
        auto keySnapshot = snapshotBytes(
            alpaka::makeView(device, keyStorage.data(), alpaka::Vec<std::size_t, 1u>{keyStorage.size()}),
            keyStorage.size() * sizeof(std::int32_t));
        auto valueSnapshot = snapshotBytes(
            alpaka::makeView(device, valueStorage.data(), alpaka::Vec<std::size_t, 1u>{valueStorage.size()}),
            valueStorage.size() * sizeof(std::uint64_t));

        alpaka::sort::onHost::stableSortByKeyAll(queue, alpaka::exec::cpuSerial, keyView, valueView);
        alpaka::onHost::wait(queue);
        auto keysNow = readLogical(keyView);
        auto valuesNow = readLogical(valueView);
        auto order = stableOrderOfKeys(keysOriginal, std::less<std::int32_t>{});
        for(std::size_t i = 0u; i < count; ++i)
        {
            CHECK(keysNow[i] == keysOriginal[order[i]]);
            CHECK(static_cast<std::size_t>(valuesNow[i]) == order[i]);
        }
        checkPaddingUntouched(keyView, keyStorage.data(), keyStorage.size() * sizeof(std::int32_t), keySnapshot);
        checkPaddingUntouched(
            valueView,
            valueStorage.data(),
            valueStorage.size() * sizeof(std::uint64_t),
            valueSnapshot);
    }
}

TEST_CASE("serial sortByKey axis", "[unit][sort][sort-serial][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    constexpr std::size_t rows = 3u;
    constexpr std::size_t cols = 4u;
    constexpr std::size_t count = rows * cols;
    auto keysOriginal = makeData<std::int32_t>(Distribution::DuplicateHeavy, count, 131u);
    std::vector<std::uint64_t> valuesOriginal(count);
    for(std::size_t i = 0u; i < count; ++i)
        valuesOriginal[i] = i;

    std::size_t const keyRowPitch = 7u;
    std::size_t const valueRowPitch = 5u;

    // Axis 1: rows are contiguous slices (padded matrices with different pitches).
    {
        std::vector<std::int32_t> keyStorage(rows * keyRowPitch, Sentinel);
        std::vector<std::uint64_t> valueStorage(rows * valueRowPitch, Sentinel64);
        auto keyView = alpaka::makeView(
            device,
            keyStorage.data(),
            Vec2{rows, cols},
            Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
        auto valueView = alpaka::makeView(
            device,
            valueStorage.data(),
            Vec2{rows, cols},
            Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
        writeLogical(keyView, keysOriginal);
        writeLogical(valueView, valuesOriginal);
        // Copy original data to a separate buffer for the oracle access.
        std::vector<std::int32_t> keyOrigStorage(rows * keyRowPitch, 0);
        std::vector<std::uint64_t> valueOrigStorage(rows * valueRowPitch, 0);
        auto origKeyView = alpaka::makeView(
            device,
            keyOrigStorage.data(),
            Vec2{rows, cols},
            Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
        auto origValueView = alpaka::makeView(
            device,
            valueOrigStorage.data(),
            Vec2{rows, cols},
            Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
        writeLogical(origKeyView, keysOriginal);
        writeLogical(origValueView, valuesOriginal);

        alpaka::sort::onHost::sortByKeyAlong(
            queue,
            alpaka::exec::cpuSerial,
            keyView,
            valueView,
            alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
        checkPairAlong<1u>(keyView, valueView, origKeyView);
    }

    // Axis 0: columns are strided slices.
    {
        std::vector<std::int32_t> keyStorage(rows * keyRowPitch, Sentinel);
        std::vector<std::uint64_t> valueStorage(rows * valueRowPitch, Sentinel64);
        auto keyView = alpaka::makeView(
            device,
            keyStorage.data(),
            Vec2{rows, cols},
            Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
        auto valueView = alpaka::makeView(
            device,
            valueStorage.data(),
            Vec2{rows, cols},
            Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
        std::vector<std::int32_t> keyOrigStorage(rows * keyRowPitch, 0);
        std::vector<std::uint64_t> valueOrigStorage(rows * valueRowPitch, 0);
        auto origKeyView = alpaka::makeView(
            device,
            keyOrigStorage.data(),
            Vec2{rows, cols},
            Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
        auto origValueView = alpaka::makeView(
            device,
            valueOrigStorage.data(),
            Vec2{rows, cols},
            Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
        writeLogical(keyView, keysOriginal);
        writeLogical(valueView, valuesOriginal);
        writeLogical(origKeyView, keysOriginal);
        writeLogical(origValueView, valuesOriginal);

        alpaka::sort::onHost::sortByKeyAlong(
            queue,
            alpaka::exec::cpuSerial,
            keyView,
            valueView,
            alpaka::sort::Axis<0>{});
        alpaka::onHost::wait(queue);
        checkPairAlong<0u>(keyView, valueView, origKeyView);
    }
}

TEST_CASE("serial sortByKey differing value sizes", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();

    {
        std::vector<std::int32_t> keys{4, 1, 3, 1, 2, 4};
        std::vector<std::uint64_t> values{100, 200, 300, 400, 500, 600};
        auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{keys.size()});
        auto valueView = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{values.size()});
        alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::cpuSerial, keyView, valueView);
        alpaka::onHost::wait(queue);
        CHECK((keys == std::vector<std::int32_t>{1, 1, 2, 3, 4, 4}));
        CHECK((values == std::vector<std::uint64_t>{200, 400, 500, 300, 100, 600}));
    }

    {
        std::vector<RecordKey> keys{RecordKey{3u, 1}, RecordKey{1u, 2}, RecordKey{2u, 0}, RecordKey{1u, 1}};
        std::vector<std::uint16_t> values{10, 20, 30, 40};
        auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{keys.size()});
        auto valueView = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{values.size()});
        alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::cpuSerial, keyView, valueView, RecordTagLess{});
        alpaka::onHost::wait(queue);
        CHECK(keys[0].tag == 1u);
        CHECK(keys[1].tag == 1u);
        CHECK(keys[2].tag == 2u);
        CHECK(keys[3].tag == 3u);
        CHECK(values[0] == 40u);
        CHECK(values[1] == 20u);
        CHECK(values[2] == 30u);
        CHECK(values[3] == 10u);
    }
}
