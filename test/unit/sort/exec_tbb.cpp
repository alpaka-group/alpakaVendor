/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/sort/internal/testing.hpp>

#include <algorithm>
#include <alpakaTest/sortBackendMatrix.hpp>
#include <alpakaTest/sortHelpers.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if !defined(ALPAKAV_SORT_THRUST_TBB) || !ALPAKAV_SORT_THRUST_TBB
#    error "exec_tbb.cpp must only be compiled when alpakaV_SORT_THRUST_TBB is enabled."
#endif
static_assert(ALPAKAV_HAS_SORT_THRUST_TBB == 1, "Thrust/TBB headers must be available.");
#if !defined(THRUST_DEVICE_SYSTEM) || !defined(THRUST_DEVICE_SYSTEM_TBB)
#    error "The Thrust target must define THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_TBB."
#endif
static_assert(THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_TBB, "AlpakaSortThrustTBB must select the TBB system.");

using namespace alpakaVendor::test::sort;

namespace
{
    struct Recorder
    {
        std::vector<alpaka::sort::internal::testing::DispatchRecord> records;

        static void observe(alpaka::sort::internal::testing::DispatchRecord const& record)
        {
            active()->records.push_back(record);
        }

        static Recorder*& active()
        {
            static Recorder* instance = nullptr;
            return instance;
        }
    };

    constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);
} // namespace

TEST_CASE("sort explicit cpuTbbBlocks selects the Thrust TBB backend for all families", "[unit][sort][sort-layout]")
{
    using namespace alpaka::sort::internal;
    static_assert(BackendTraits<ThrustTbbBackendTag>::supportsCustomIterators);
    static_assert(BackendTraits<ThrustTbbBackendTag>::supportsZipIterators);
    static_assert(BackendTraits<ThrustTbbBackendTag>::supportsDeviceAccessibleZip);
    static_assert(BackendTraits<ThrustTbbBackendTag>::supportsArgsortPermutationIterator);
    static_assert(BackendTraits<ThrustTbbBackendTag>::supportsStableSort);
    static_assert(BackendTraits<ThrustTbbBackendTag>::fp64Support == Fp64Support::always);

    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    using Vec2 = alpaka::Vec<std::size_t, 2u>;

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

    auto checkTbbRecord = [&](alpaka::sort::internal::testing::Family family)
    {
        REQUIRE(!recorder.records.empty());
        auto const& record = recorder.records.back();
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustTbb);
        CHECK(record.executor == "CpuTbbBlocks");
        CHECK(record.api == "Host");
        CHECK(record.family == family);
    };

    {
        std::vector<int> values{4, 1, 3, 2};
        auto view = alpaka::makeView(device, values.data(), Vec1{4u});
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuTbbBlocks, view);
        alpaka::onHost::wait(queue);
        checkTbbRecord(alpaka::sort::internal::testing::Family::sort);
        CHECK((values == std::vector<int>{1, 2, 3, 4}));

        values = {4, 1, 3, 2};
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuTbbBlocks, view, BucketOrderLess{});
        alpaka::onHost::wait(queue);
        CHECK(values == sortedCopy(std::vector<int>{4, 1, 3, 2}, BucketOrderLess{}));

        values = {4, 1, 3, 2};
        alpaka::sort::onHost::stableSort(queue, alpaka::exec::cpuTbbBlocks, view, alpaka::sort::Greater{});
        alpaka::onHost::wait(queue);
        checkTbbRecord(alpaka::sort::internal::testing::Family::stableSort);
        CHECK((values == std::vector<int>{4, 3, 2, 1}));
    }

    {
        std::vector<int> keys{2, 1, 2, 1, 3};
        std::vector<std::uint32_t> values{0u, 1u, 2u, 3u, 4u};
        auto keyView = alpaka::makeView(device, keys.data(), Vec1{keys.size()});
        auto valueView = alpaka::makeView(device, values.data(), Vec1{values.size()});
        alpaka::sort::onHost::sortByKey(queue, alpaka::exec::cpuTbbBlocks, keyView, valueView);
        alpaka::onHost::wait(queue);
        checkTbbRecord(alpaka::sort::internal::testing::Family::sortByKey);
        std::vector<bool> seen(5u, false);
        for(std::size_t i = 0u; i < 5u; ++i)
        {
            REQUIRE(values[i] < 5u);
            CHECK(!seen[values[i]]);
            seen[values[i]] = true;
            CHECK(keys[i] == std::vector<int>{2, 1, 2, 1, 3}[values[i]]);
        }

        keys = {2, 1, 2, 1, 3};
        values = {0u, 1u, 2u, 3u, 4u};
        alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::cpuTbbBlocks, keyView, valueView);
        alpaka::onHost::wait(queue);
        checkTbbRecord(alpaka::sort::internal::testing::Family::stableSortByKey);
        CHECK((keys == std::vector<int>{1, 1, 2, 2, 3}));
        CHECK((values == std::vector<std::uint32_t>{1u, 3u, 0u, 2u, 4u}));
    }

    {
        std::vector<int> keys{40, 10, 30, 10};
        std::vector<std::uint32_t> indices(4u, 0u);
        auto keyView = alpaka::makeView(device, keys.data(), Vec1{4u});
        auto indexView = alpaka::makeView(device, indices.data(), Vec1{4u});
        alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuTbbBlocks, keyView, indexView);
        alpaka::onHost::wait(queue);
        checkTbbRecord(alpaka::sort::internal::testing::Family::argsort);
        std::vector<bool> seen(4u, false);
        for(std::size_t i = 0u; i < 4u; ++i)
        {
            REQUIRE(indices[i] < 4u);
            CHECK(!seen[indices[i]]);
            seen[indices[i]] = true;
            if(i > 0u)
                CHECK(keys[indices[i - 1u]] <= keys[indices[i]]);
        }
        CHECK((keys == std::vector<int>{40, 10, 30, 10}));

        indices.assign(4u, 0u);
        alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::cpuTbbBlocks, keyView, indexView);
        alpaka::onHost::wait(queue);
        checkTbbRecord(alpaka::sort::internal::testing::Family::stableArgsort);
        CHECK((indices == std::vector<std::uint32_t>{1u, 3u, 2u, 0u}));
    }

    {
        std::vector<int> matrix{9, 2, 7, 4, 8, 3};
        auto view = alpaka::makeView(device, matrix.data(), Vec2{2u, 3u});
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuTbbBlocks, view, alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
        checkTbbRecord(alpaka::sort::internal::testing::Family::sort);
        CHECK(recorder.records.back().along);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::sliceLoopContiguous);
        CHECK((matrix == std::vector<int>{2, 7, 9, 3, 4, 8}));

        matrix = {9, 2, 7, 4, 8, 3};
        alpaka::sort::onHost::stableSortAlong(queue, alpaka::exec::cpuTbbBlocks, view, alpaka::sort::Axis<0>{});
        alpaka::onHost::wait(queue);
        checkTbbRecord(alpaka::sort::internal::testing::Family::stableSort);
        CHECK((matrix == std::vector<int>{4, 2, 3, 9, 8, 7}));

        std::vector<int> keys{9, 2, 7, 4, 8, 3};
        std::vector<std::uint32_t> values{0u, 1u, 2u, 3u, 4u, 5u};
        auto keyView = alpaka::makeView(device, keys.data(), Vec2{2u, 3u});
        auto valueView = alpaka::makeView(device, values.data(), Vec2{2u, 3u});
        alpaka::sort::onHost::sortByKeyAlong(
            queue,
            alpaka::exec::cpuTbbBlocks,
            keyView,
            valueView,
            alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
        checkTbbRecord(alpaka::sort::internal::testing::Family::sortByKey);
        CHECK((keys == std::vector<int>{2, 7, 9, 3, 4, 8}));
        CHECK((values == std::vector<std::uint32_t>{1u, 2u, 0u, 5u, 3u, 4u}));

        keys = {9, 2, 7, 4, 8, 3};
        values = {0u, 1u, 2u, 3u, 4u, 5u};
        alpaka::sort::onHost::stableSortByKeyAlong(
            queue,
            alpaka::exec::cpuTbbBlocks,
            keyView,
            valueView,
            alpaka::sort::Axis<0>{});
        alpaka::onHost::wait(queue);
        checkTbbRecord(alpaka::sort::internal::testing::Family::stableSortByKey);
        CHECK((keys == std::vector<int>{4, 2, 3, 9, 8, 7}));
        CHECK((values == std::vector<std::uint32_t>{3u, 1u, 5u, 0u, 4u, 2u}));

        std::vector<int> argKeys{9, 2, 7, 4, 8, 3};
        std::vector<std::uint32_t> indices(6u, 0xFFFF'FFFFu);
        auto argKeyView = alpaka::makeView(device, argKeys.data(), Vec2{2u, 3u});
        auto indexView = alpaka::makeView(device, indices.data(), Vec2{2u, 3u});
        alpaka::sort::onHost::argsortAlong(
            queue,
            alpaka::exec::cpuTbbBlocks,
            argKeyView,
            indexView,
            alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
        checkTbbRecord(alpaka::sort::internal::testing::Family::argsort);
        CHECK((indices == std::vector<std::uint32_t>{1u, 2u, 0u, 2u, 0u, 1u}));

        indices.assign(6u, 0xFFFF'FFFFu);
        alpaka::sort::onHost::stableArgsortAlong(
            queue,
            alpaka::exec::cpuTbbBlocks,
            argKeyView,
            indexView,
            alpaka::sort::Axis<0>{});
        alpaka::onHost::wait(queue);
        checkTbbRecord(alpaka::sort::internal::testing::Family::stableArgsort);
        CHECK((indices == std::vector<std::uint32_t>{1u, 0u, 1u, 0u, 1u, 0u}));
    }

    Recorder::active() = nullptr;
}

TEST_CASE("sort cpuTbbBlocks layouts sizes and large seeded workload", "[unit][sort][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    using Vec2 = alpaka::Vec<std::size_t, 2u>;

    for(std::size_t size : SortSizes)
    {
        for(auto distribution : AllDistributions)
        {
            auto original = makeData<std::int32_t>(distribution, size);
            std::vector<std::int32_t> storage = original;
            auto view = alpaka::makeView(device, storage.data(), Vec1{storage.size()});
            alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuTbbBlocks, view);
            alpaka::onHost::wait(queue);
            if(storage != sortedCopy(original, std::less<std::int32_t>{}))
            {
                FAIL("mismatch for size=" << size << " distribution=" << static_cast<int>(distribution));
            }
        }
    }

    // Padded layout uses the adapter path and preserves padding bytes.
    {
        constexpr std::size_t rows = 3u;
        constexpr std::size_t cols = 4u;
        constexpr std::size_t rowPitch = 7u;
        std::vector<int> storage(rows * rowPitch, Sentinel);
        auto view
            = alpaka::makeView(device, storage.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto values = makeData<int>(Distribution::RandomSeeded, rows * cols, 71u);
        writeLogical(view, values);
        auto snapshot = snapshotBytes(
            alpaka::makeView(device, storage.data(), Vec1{storage.size()}),
            storage.size() * sizeof(int));
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuTbbBlocks, view);
        alpaka::onHost::wait(queue);
        CHECK(readLogical(view) == sortedCopy(values, std::less<int>{}));
        checkPaddingUntouched(view, storage.data(), storage.size() * sizeof(int), snapshot);

        // Forced packing for the Along scope reports sliceLoopPacked and preserves semantics.
        auto keysOriginal = makeData<int>(Distribution::DuplicateHeavy, rows * cols, 73u);
        std::vector<int> keys = keysOriginal;
        std::vector<std::uint32_t> pairValues{0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u};
        auto keyView = alpaka::makeView(device, keys.data(), Vec2{rows, cols});
        auto valueView = alpaka::makeView(device, pairValues.data(), Vec2{rows, cols});
        std::vector<int> matrix = keys;
        auto matrixView = alpaka::makeView(device, matrix.data(), Vec2{rows, cols});
        Recorder recorder;
        Recorder::active() = &recorder;
        {
            alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
            alpaka::sort::internal::testing::ScopedPathOverride force{
                alpaka::sort::internal::testing::PathOverride::forcePacking};
            alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuTbbBlocks, matrixView, alpaka::sort::Axis<1>{});
            alpaka::sort::onHost::stableSortByKeyAlong(
                queue,
                alpaka::exec::cpuTbbBlocks,
                keyView,
                valueView,
                alpaka::sort::Axis<1>{});
            alpaka::onHost::wait(queue);
        }
        Recorder::active() = nullptr;
        REQUIRE(recorder.records.size() == 2u);
        for(auto const& record : recorder.records)
        {
            CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustTbb);
            CHECK(record.path == alpaka::sort::internal::testing::Path::sliceLoopPacked);
        }
        auto expectedKeys = keysOriginal;
        for(std::size_t row = 0u; row < rows; ++row)
        {
            auto const keyBegin = expectedKeys.begin() + static_cast<std::ptrdiff_t>(row * cols);
            auto const keyEnd = keyBegin + static_cast<std::ptrdiff_t>(cols);
            std::stable_sort(keyBegin, keyEnd, std::less<int>{});
            auto const matrixBegin = matrix.begin() + static_cast<std::ptrdiff_t>(row * cols);
            CHECK(std::is_sorted(matrixBegin, matrixBegin + static_cast<std::ptrdiff_t>(cols)));

            std::vector<int> rowKeys(
                keysOriginal.begin() + static_cast<std::ptrdiff_t>(row * cols),
                keysOriginal.begin() + static_cast<std::ptrdiff_t>((row + 1u) * cols));
            auto const rowOrder = stableOrderOfKeys(rowKeys, std::less<int>{});
            for(std::size_t col = 0u; col < cols; ++col)
            {
                auto const flat = row * cols + col;
                CHECK(keys[flat] == expectedKeys[flat]);
                CHECK(pairValues[flat] == static_cast<std::uint32_t>(row * cols + rowOrder[col]));
            }
        }
    }

    auto original = makeData<std::uint64_t>(Distribution::RandomSeeded, LargeSeededSize, 0x4321u);
    std::vector<std::uint64_t> storage = original;
    auto view = alpaka::makeView(device, storage.data(), Vec1{storage.size()});
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuTbbBlocks, view);
    alpaka::onHost::wait(queue);
    CHECK(storage == sortedCopy(original, std::less<std::uint64_t>{}));
}

TEST_CASE("sort cpuTbbBlocks backend matrix sizes and distributions", "[unit][sort]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendMatrixSizesAndDistributions(device, queue, alpaka::exec::cpuTbbBlocks);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustTbb);
    Recorder::active() = nullptr;
}

TEST_CASE("sort cpuTbbBlocks backend matrix types and comparators", "[unit][sort]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendMatrixTypesAndComparators(device, queue, alpaka::exec::cpuTbbBlocks, true);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustTbb);
    Recorder::active() = nullptr;
}

TEST_CASE("sort cpuTbbBlocks backend matrix along layouts and pitches", "[unit][sort][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendMatrixAlongAndLayouts(device, queue, alpaka::exec::cpuTbbBlocks, true, false);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustTbb);
    Recorder::active() = nullptr;
}

TEST_CASE("sort cpuTbbBlocks omitted executor and anyExecutor resolution", "[unit][sort]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using DefaultExec = std::decay_t<decltype(alpaka::onHost::defaultExecutor(queue.getDevice()))>;
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendOmittedAndAnyExecutor(
            device,
            queue,
            alpaka::exec::cpuTbbBlocks,
            [&](auto expectedBackend)
            {
                REQUIRE(!recorder.records.empty());
                CHECK(recorder.records.back().backend == expectedBackend);
            });
    }
    if constexpr(defaultExecutorBackendBuilt<DefaultExec>())
    {
        REQUIRE(!recorder.records.empty());
        for(auto const& record : recorder.records)
            CHECK(record.backend == defaultExecutorBackend<DefaultExec>());
    }
    else
    {
        CHECK(recorder.records.empty());
    }
    Recorder::active() = nullptr;
}

TEST_CASE("sort cpuTbbBlocks comparator lifetime and signed zero stability", "[unit][sort]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    runBackendComparatorLifetimeAndSignedZero(device, queue, alpaka::exec::cpuTbbBlocks);
}

TEST_CASE("sort cpuTbbBlocks queued fill copy sort consumer ordering", "[unit][sort][sort-queue]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto nonBlocking = device.makeQueue();
    runBackendQueueOrdering(device, nonBlocking, alpaka::exec::cpuTbbBlocks);
    auto blocking = device.makeQueue(alpaka::queueKind::blocking);
    runBackendQueueOrdering(device, blocking, alpaka::exec::cpuTbbBlocks);
}
