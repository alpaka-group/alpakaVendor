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
#include <limits>
#include <string>
#include <vector>

using namespace alpakaVendor::test::sort;

namespace
{
    template<typename T>
    void runSizeAndDistributionMatrix()
    {
        auto device = alpaka::onHost::makeHostDevice();
        auto queue = device.makeQueue();
        for(std::size_t size : SortSizes)
        {
            for(auto distribution : AllDistributions)
            {
                auto original = makeData<T>(distribution, size);
                for(bool descending : {false, true})
                {
                    std::vector<T> storage = original;
                    auto view = alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{storage.size()});
                    if(descending)
                        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view, alpaka::sort::Greater{});
                    else
                        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
                    alpaka::onHost::wait(queue);
                    auto expected
                        = descending ? sortedCopy(original, std::greater<T>{}) : sortedCopy(original, std::less<T>{});
                    if(storage != expected)
                    {
                        FAIL(
                            "mismatch for size=" << size << " distribution=" << static_cast<int>(distribution)
                                                 << " descending=" << descending);
                    }
                }
            }
        }
    }

    template<typename T_View>
    void checkLogicalSorted(T_View const& view, std::vector<ViewElement_t<T_View>> const& original, bool descending)
    {
        auto actual = readLogical(view);
        using Element = ViewElement_t<T_View>;
        auto expected
            = descending ? sortedCopy(original, std::greater<Element>{}) : sortedCopy(original, std::less<Element>{});
        CHECK(actual == expected);
    }

    template<unsigned Axis, typename T_View>
    void checkAxisSorted(T_View& view, bool descending)
    {
        auto const slices = logicalSliceOffsets<Axis>(view);
        auto const* base = view.data();
        using Element = ViewElement_t<T_View>;
        for(auto const& offsets : slices)
        {
            std::vector<Element> original;
            original.reserve(offsets.size());
            for(auto offset : offsets)
                original.push_back(base[offset]);
            auto expected = descending ? sortedCopy(original, std::greater<Element>{})
                                       : sortedCopy(original, std::less<Element>{});
            std::vector<Element> actual;
            actual.reserve(offsets.size());
            for(auto offset : offsets)
                actual.push_back(base[offset]);
            CHECK(actual == expected);
        }
    }

    template<typename T>
    std::vector<T> makePaddedStorage(std::size_t count, T initial)
    {
        return std::vector<T>(count, initial);
    }

    constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);
} // namespace

TEST_CASE("serial sort sizes and distributions", "[unit][sort][sort-serial]")
{
    runSizeAndDistributionMatrix<std::int32_t>();
    runSizeAndDistributionMatrix<std::uint32_t>();
    runSizeAndDistributionMatrix<std::int64_t>();
    runSizeAndDistributionMatrix<std::uint64_t>();
    runSizeAndDistributionMatrix<float>();
    runSizeAndDistributionMatrix<double>();
}

TEST_CASE("serial sort large seeded cases", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();

    for(auto distribution : AllDistributions)
    {
        auto original
            = makeData<std::int32_t>(distribution, LargeSeededSize, 0x1234u + static_cast<unsigned>(distribution));
        auto storage = original;
        auto view = alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{storage.size()});
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        CHECK(storage == sortedCopy(original, std::less<std::int32_t>{}));
    }

    auto original = makeData<std::uint64_t>(Distribution::RandomSeeded, VeryLargeSeededSize, 0xBEEFu);
    auto storage = original;
    auto view = alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{storage.size()});
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
    alpaka::onHost::wait(queue);
    CHECK(storage == sortedCopy(original, std::less<std::uint64_t>{}));
}

TEST_CASE("serial stable sort duplicate records", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::vector<RecordKey> records;
    for(std::int16_t i = 0; i < 40; ++i)
        records.push_back(RecordKey{static_cast<std::uint32_t>(i % 4), static_cast<std::int16_t>(39 - i)});
    auto original = records;
    auto view = alpaka::makeView(device, records.data(), alpaka::Vec<std::size_t, 1u>{records.size()});
    alpaka::sort::onHost::stableSort(queue, alpaka::exec::cpuSerial, view, RecordTagLess{});
    alpaka::onHost::wait(queue);
    auto expected = sortedCopy(original, RecordTagLess{}, true);
    REQUIRE(records.size() == expected.size());
    for(std::size_t i = 0u; i < records.size(); ++i)
    {
        CHECK(records[i].tag == expected[i].tag);
        CHECK(records[i].payload == expected[i].payload);
    }
}

TEST_CASE("serial sort layouts with padding offsets and singletons", "[unit][sort][sort-serial][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();

    // 2D row-padded view with prefix/suffix guards and byte-for-byte padding check.
    {
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        constexpr std::size_t rows = 3u;
        constexpr std::size_t cols = 4u;
        constexpr std::size_t rowPitch = 7u;
        constexpr std::size_t prefix = 5u;
        constexpr std::size_t suffix = 4u;
        auto storage = makePaddedStorage<int>(prefix + rows * rowPitch + suffix, Sentinel);
        auto view = alpaka::makeView(
            device,
            storage.data() + prefix,
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto values = makeData<int>(Distribution::RandomSeeded, rows * cols, 11u);
        writeLogical(view, values);
        auto snapshot = snapshotBytes(
            alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{storage.size()}),
            storage.size() * sizeof(int));
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        checkLogicalSorted(view, values, false);
        checkPaddingUntouched(view, storage.data(), storage.size() * sizeof(int), snapshot);
    }

    // 3D plane-padded view.
    {
        using Vec3 = alpaka::Vec<std::size_t, 3u>;
        constexpr std::size_t d0 = 2u;
        constexpr std::size_t d1 = 3u;
        constexpr std::size_t d2 = 4u;
        constexpr std::size_t rowPitch = 6u;
        constexpr std::size_t planePitch = 3u * rowPitch + 2u;
        auto storage = makePaddedStorage<int>(d0 * planePitch + 3u, Sentinel);
        auto view = alpaka::makeView(
            device,
            storage.data(),
            Vec3{d0, d1, d2},
            Vec3{planePitch * sizeof(int), rowPitch * sizeof(int), sizeof(int)});
        auto values = makeData<int>(Distribution::DuplicateHeavy, d0 * d1 * d2, 13u);
        writeLogical(view, values);
        auto snapshot = snapshotBytes(
            alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{storage.size()}),
            storage.size() * sizeof(int));
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        checkLogicalSorted(view, values, false);
        checkPaddingUntouched(view, storage.data(), storage.size() * sizeof(int), snapshot);
    }

    // Offset subview of a contiguous 2D matrix with prefix/suffix guards.
    {
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        constexpr std::size_t rows = 4u;
        constexpr std::size_t cols = 5u;
        std::vector<int> storage(rows * cols, Sentinel);
        auto fullView = alpaka::makeView(device, storage.data(), Vec2{rows, cols});
        auto subView = fullView.getSubView(Vec2{1u, 1u}, Vec2{2u, 3u});
        auto values = makeData<int>(Distribution::Descending, 2u * 3u, 17u);
        writeLogical(subView, values);
        auto snapshot = snapshotBytes(
            alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{storage.size()}),
            storage.size() * sizeof(int));
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, subView);
        alpaka::onHost::wait(queue);
        checkLogicalSorted(subView, values, false);
        checkPaddingUntouched(subView, storage.data(), storage.size() * sizeof(int), snapshot);
    }

    // Contiguous 4D view with leading/trailing guard elements.
    {
        using Vec4 = alpaka::Vec<std::size_t, 4u>;
        constexpr std::size_t n = 2u * 3u * 2u * 5u;
        std::vector<int> storage(n + 7u, Sentinel);
        auto view = alpaka::makeView(device, storage.data() + 3u, Vec4{2u, 3u, 2u, 5u});
        auto values = makeData<int>(Distribution::AlternatingExtremes, n, 19u);
        writeLogical(view, values);
        auto snapshot = snapshotBytes(
            alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{storage.size()}),
            storage.size() * sizeof(int));
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        checkLogicalSorted(view, values, false);
        checkPaddingUntouched(view, storage.data(), storage.size() * sizeof(int), snapshot);
    }

    // Singleton dimensions.
    {
        using Vec3 = alpaka::Vec<std::size_t, 3u>;
        std::vector<int> storage{9, 2, 7, 4, 8, 3};
        auto view = alpaka::makeView(device, storage.data(), Vec3{1u, 2u, 3u});
        auto values = readLogical(view);
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        checkLogicalSorted(view, values, false);
    }

    // Padded row matrix forces LogicalIterator adapter on whole-view sort (no padding read).
    {
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        auto storage = makePaddedStorage<int>(3u * 5u, Sentinel);
        auto view = alpaka::makeView(device, storage.data(), Vec2{3u, 4u}, Vec2{5u * sizeof(int), sizeof(int)});
        auto values = makeData<int>(Distribution::RandomSeeded, 12u, 23u);
        writeLogical(view, values);
        auto snapshot = snapshotBytes(
            alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{storage.size()}),
            storage.size() * sizeof(int));
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        checkLogicalSorted(view, values, false);
        checkPaddingUntouched(view, storage.data(), storage.size() * sizeof(int), snapshot);
    }
}

TEST_CASE("serial sort axis every axis", "[unit][sort][sort-serial][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    using Vec3 = alpaka::Vec<std::size_t, 3u>;

    // Guide example matrix [[9,2,7],[4,8,3]].
    {
        std::vector<int> storage{9, 2, 7, 4, 8, 3};
        auto matrix = alpaka::makeView(device, storage.data(), Vec2{2u, 3u});
        auto const expectedRows = std::vector<int>{2, 7, 9, 3, 4, 8};
        auto const expectedColumns = std::vector<int>{4, 2, 3, 9, 8, 7};
        auto const expectedAll = std::vector<int>{2, 3, 4, 7, 8, 9};

        auto view = matrix;
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, view, alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
        CHECK(storage == expectedRows);

        storage = {9, 2, 7, 4, 8, 3};
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, view, alpaka::sort::Axis<0>{});
        alpaka::onHost::wait(queue);
        CHECK(storage == expectedColumns);

        storage = {9, 2, 7, 4, 8, 3};
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        CHECK(storage == expectedAll);
    }

    // 2D padded all axes.
    for(auto distribution : AllDistributions)
    {
        auto values = makeData<int>(distribution, 2u * 5u, 31u);
        {
            using VecP = alpaka::Vec<std::size_t, 2u>;
            std::vector<int> storage(2u * 8u, Sentinel);
            auto view = alpaka::makeView(device, storage.data(), VecP{2u, 5u}, VecP{8u * sizeof(int), sizeof(int)});
            writeLogical(view, values);
            alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, view, alpaka::sort::Axis<1>{});
            alpaka::onHost::wait(queue);
            checkAxisSorted<1u>(view, false);
        }
        {
            using VecP = alpaka::Vec<std::size_t, 2u>;
            std::vector<int> storage(5u * 3u, Sentinel);
            auto view = alpaka::makeView(device, storage.data(), VecP{5u, 2u}, VecP{3u * sizeof(int), sizeof(int)});
            writeLogical(view, values);
            // For axis 0 slice length is 5? Here shape is 5x2; use values size 10; okay.
            alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, view, alpaka::sort::Axis<0>{});
            alpaka::onHost::wait(queue);
            checkAxisSorted<0u>(view, false);
        }
    }

    // 3D all axes and descending comparator.
    {
        constexpr std::size_t d0 = 2u;
        constexpr std::size_t d1 = 3u;
        constexpr std::size_t d2 = 4u;
        auto values = makeData<int>(Distribution::RandomSeeded, d0 * d1 * d2, 37u);
        std::vector<int> storage(d0 * d1 * d2, 0);
        auto view = alpaka::makeView(device, storage.data(), Vec3{d0, d1, d2});

        {
            writeLogical(view, values);
            alpaka::sort::onHost::sortAlong(
                queue,
                alpaka::exec::cpuSerial,
                view,
                alpaka::sort::Axis<0>{},
                alpaka::sort::Greater{});
            alpaka::onHost::wait(queue);
            checkAxisSorted<0u>(view, true);
        }
        {
            writeLogical(view, values);
            alpaka::sort::onHost::sortAlong(
                queue,
                alpaka::exec::cpuSerial,
                view,
                alpaka::sort::Axis<1>{},
                alpaka::sort::Greater{});
            alpaka::onHost::wait(queue);
            checkAxisSorted<1u>(view, true);
        }
        {
            writeLogical(view, values);
            alpaka::sort::onHost::sortAlong(
                queue,
                alpaka::exec::cpuSerial,
                view,
                alpaka::sort::Axis<2>{},
                alpaka::sort::Greater{});
            alpaka::onHost::wait(queue);
            checkAxisSorted<2u>(view, true);
        }
    }

    // Length-one axis, zero-axis extents and zero slice counts are no-ops.
    {
        std::vector<int> storage{3, 1, 2, 5};
        auto row = alpaka::makeView(device, storage.data(), Vec2{1u, 4u});
        auto const original = storage;
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, row, alpaka::sort::Axis<0>{});
        alpaka::onHost::wait(queue);
        CHECK(storage == original);

        std::vector<int> emptyStorage(4u, Sentinel);
        auto empty = alpaka::makeView(device, emptyStorage.data(), Vec2{0u, 3u}, Vec2{3u * sizeof(int), sizeof(int)});
        REQUIRE_NOTHROW(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, empty));
        REQUIRE_NOTHROW(
            alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, empty, alpaka::sort::Axis<0>{}));
        REQUIRE_NOTHROW(
            alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, empty, alpaka::sort::Axis<1>{}));
        alpaka::onHost::wait(queue);
        CHECK((emptyStorage == std::vector<int>(4u, Sentinel)));
    }
}

TEST_CASE("serial sort numeric extremes", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();

    {
        std::vector<std::int32_t> values{
            std::numeric_limits<std::int32_t>::max(),
            std::numeric_limits<std::int32_t>::min(),
            0,
            -1,
            1,
            std::numeric_limits<std::int32_t>::max(),
            std::numeric_limits<std::int32_t>::min()};
        auto original = values;
        auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{values.size()});
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        CHECK(values == sortedCopy(original, std::less<std::int32_t>{}));
    }
    {
        float const inf = std::numeric_limits<float>::infinity();
        float const lowest = std::numeric_limits<float>::lowest();
        float const max = std::numeric_limits<float>::max();
        std::vector<double> values{
            static_cast<double>(inf),
            static_cast<double>(-inf),
            static_cast<double>(lowest),
            static_cast<double>(max),
            0.0,
            -0.0};
        auto original = values;
        auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{values.size()});
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        CHECK(values == sortedCopy(original, std::less<double>{}));
    }
}
