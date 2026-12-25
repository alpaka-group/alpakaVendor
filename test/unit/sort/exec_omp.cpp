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
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if !defined(ALPAKAV_SORT_THRUST_OMP) || !ALPAKAV_SORT_THRUST_OMP
#    error "exec_omp.cpp must only be compiled when alpakaV_SORT_THRUST_OMP is enabled."
#endif
static_assert(ALPAKAV_HAS_SORT_THRUST_OMP == 1, "Thrust/OpenMP headers must be available.");
#if !defined(THRUST_DEVICE_SYSTEM) || !defined(THRUST_DEVICE_SYSTEM_OMP)
#    error "The Thrust target must define THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_OMP."
#endif
#if defined(ALPAKAV_SORT_THRUST_CUDA) && ALPAKAV_SORT_THRUST_CUDA
// Mixed CUDA+OMP uses one Thrust target with THRUST_DEVICE_SYSTEM=CUDA; the host system is still OMP.
static_assert(
    THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA,
    "Mixed AlpakaSortThrust must select the CUDA system.");
#    if !defined(THRUST_HOST_SYSTEM) || !defined(THRUST_HOST_SYSTEM_OMP)
#        error "The mixed Thrust target must define THRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_OMP."
#    endif
static_assert(THRUST_HOST_SYSTEM == THRUST_HOST_SYSTEM_OMP, "AlpakaSortThrust must select the OMP host system.");
#else
static_assert(THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_OMP, "AlpakaSortThrust must select the OMP system.");
#endif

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

    template<typename T_Key, typename T_Index>
    void checkArgsortResult(
        std::vector<T_Key> const& keys,
        std::vector<T_Index> const& indices,
        std::vector<T_Key> const& originalKeys,
        bool stable)
    {
        REQUIRE(keys == originalKeys);
        std::size_t const count = keys.size();
        REQUIRE(indices.size() == count);
        std::vector<bool> seen(count, false);
        for(std::size_t i = 0u; i < count; ++i)
        {
            auto const index = static_cast<std::size_t>(indices[i]);
            REQUIRE(index < count);
            CHECK(!seen[index]);
            seen[index] = true;
            if(i > 0u)
                CHECK(!std::less<T_Key>{}(keys[index], keys[static_cast<std::size_t>(indices[i - 1u])]));
        }
        if(stable)
        {
            auto order = stableOrderOfKeys(originalKeys, std::less<T_Key>{});
            for(std::size_t i = 0u; i < count; ++i)
                CHECK(static_cast<std::size_t>(indices[i]) == order[i]);
        }
    }
} // namespace

TEST_CASE(
    "sort explicit cpuOmpBlocks selects the Thrust OpenMP backend for all families",
    "[unit][sort][sort-omp][sort-layout]")
{
    using namespace alpaka::sort::internal;
    static_assert(BackendTraits<ThrustOmpBackendTag>::supportsCustomIterators);
    static_assert(BackendTraits<ThrustOmpBackendTag>::supportsZipIterators);
    static_assert(BackendTraits<ThrustOmpBackendTag>::supportsDeviceAccessibleZip);
    static_assert(BackendTraits<ThrustOmpBackendTag>::supportsArgsortPermutationIterator);
    static_assert(BackendTraits<ThrustOmpBackendTag>::supportsStableSort);
    static_assert(BackendTraits<ThrustOmpBackendTag>::fp64Support == Fp64Support::always);

    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    using Vec2 = alpaka::Vec<std::size_t, 2u>;

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

    auto checkOmpRecord = [&](alpaka::sort::internal::testing::Family family)
    {
        REQUIRE(!recorder.records.empty());
        auto const& record = recorder.records.back();
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustOmp);
        CHECK(record.executor == "CpuOmpBlocks");
        CHECK(record.api == "Host");
        CHECK(record.family == family);
    };

    // sort / stableSort with Less, Greater and a custom comparator.
    {
        std::vector<int> values{4, 1, 3, 2};
        auto view = alpaka::makeView(device, values.data(), Vec1{4u});
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuOmpBlocks, view);
        alpaka::onHost::wait(queue);
        checkOmpRecord(alpaka::sort::internal::testing::Family::sort);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::contiguousPointer);
        CHECK((values == std::vector<int>{1, 2, 3, 4}));

        values = {4, 1, 3, 2};
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuOmpBlocks, view, alpaka::sort::Greater{});
        alpaka::onHost::wait(queue);
        CHECK((values == std::vector<int>{4, 3, 2, 1}));

        values = {4, 1, 3, 2};
        alpaka::sort::onHost::stableSort(queue, alpaka::exec::cpuOmpBlocks, view, BucketOrderLess{});
        alpaka::onHost::wait(queue);
        checkOmpRecord(alpaka::sort::internal::testing::Family::stableSort);
        CHECK(values == sortedCopy(std::vector<int>{4, 1, 3, 2}, BucketOrderLess{}));
    }

    // sortByKey / stableSortByKey preserve pairing and stability.
    {
        std::vector<int> keys{2, 1, 2, 1, 3};
        std::vector<std::uint32_t> values{0u, 1u, 2u, 3u, 4u};
        auto keyView = alpaka::makeView(device, keys.data(), Vec1{keys.size()});
        auto valueView = alpaka::makeView(device, values.data(), Vec1{values.size()});
        alpaka::sort::onHost::sortByKey(queue, alpaka::exec::cpuOmpBlocks, keyView, valueView);
        alpaka::onHost::wait(queue);
        checkOmpRecord(alpaka::sort::internal::testing::Family::sortByKey);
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
        alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::cpuOmpBlocks, keyView, valueView);
        alpaka::onHost::wait(queue);
        checkOmpRecord(alpaka::sort::internal::testing::Family::stableSortByKey);
        CHECK((keys == std::vector<int>{1, 1, 2, 2, 3}));
        CHECK((values == std::vector<std::uint32_t>{1u, 3u, 0u, 2u, 4u}));
    }

    // argsort / stableArgsort keep keys unchanged and emit valid local indices.
    {
        std::vector<int> keys{40, 10, 30, 10};
        std::vector<std::uint32_t> indices(4u, 0u);
        auto keyView = alpaka::makeView(device, keys.data(), Vec1{4u});
        auto indexView = alpaka::makeView(device, indices.data(), Vec1{4u});
        alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuOmpBlocks, keyView, indexView);
        alpaka::onHost::wait(queue);
        checkOmpRecord(alpaka::sort::internal::testing::Family::argsort);
        checkArgsortResult(keys, indices, std::vector<int>{40, 10, 30, 10}, false);

        indices.assign(4u, 0u);
        alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::cpuOmpBlocks, keyView, indexView);
        alpaka::onHost::wait(queue);
        checkOmpRecord(alpaka::sort::internal::testing::Family::stableArgsort);
        CHECK((indices == std::vector<std::uint32_t>{1u, 3u, 2u, 0u}));
        CHECK((keys == std::vector<int>{40, 10, 30, 10}));
    }

    // Along scope for all six families.
    {
        std::vector<int> matrix{9, 2, 7, 4, 8, 3};
        auto view = alpaka::makeView(device, matrix.data(), Vec2{2u, 3u});
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuOmpBlocks, view, alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
        checkOmpRecord(alpaka::sort::internal::testing::Family::sort);
        CHECK(recorder.records.back().along);
        CHECK(recorder.records.back().axis == 1u);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::sliceLoopContiguous);
        CHECK((matrix == std::vector<int>{2, 7, 9, 3, 4, 8}));

        matrix = {9, 2, 7, 4, 8, 3};
        alpaka::sort::onHost::stableSortAlong(queue, alpaka::exec::cpuOmpBlocks, view, alpaka::sort::Axis<0>{});
        alpaka::onHost::wait(queue);
        checkOmpRecord(alpaka::sort::internal::testing::Family::stableSort);
        CHECK((matrix == std::vector<int>{4, 2, 3, 9, 8, 7}));

        std::vector<int> keys{9, 2, 7, 4, 8, 3};
        std::vector<std::uint32_t> values{0u, 1u, 2u, 3u, 4u, 5u};
        auto keyView = alpaka::makeView(device, keys.data(), Vec2{2u, 3u});
        auto valueView = alpaka::makeView(device, values.data(), Vec2{2u, 3u});
        alpaka::sort::onHost::sortByKeyAlong(
            queue,
            alpaka::exec::cpuOmpBlocks,
            keyView,
            valueView,
            alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
        checkOmpRecord(alpaka::sort::internal::testing::Family::sortByKey);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::sliceLoopContiguous);
        CHECK((keys == std::vector<int>{2, 7, 9, 3, 4, 8}));
        CHECK((values == std::vector<std::uint32_t>{1u, 2u, 0u, 5u, 3u, 4u}));

        keys = {9, 2, 7, 4, 8, 3};
        values = {0u, 1u, 2u, 3u, 4u, 5u};
        alpaka::sort::onHost::stableSortByKeyAlong(
            queue,
            alpaka::exec::cpuOmpBlocks,
            keyView,
            valueView,
            alpaka::sort::Axis<0>{});
        alpaka::onHost::wait(queue);
        checkOmpRecord(alpaka::sort::internal::testing::Family::stableSortByKey);
        CHECK((keys == std::vector<int>{4, 2, 3, 9, 8, 7}));
        CHECK((values == std::vector<std::uint32_t>{3u, 1u, 5u, 0u, 4u, 2u}));

        std::vector<int> argKeys{9, 2, 7, 4, 8, 3};
        std::vector<std::uint32_t> indices(6u, 0xFFFF'FFFFu);
        auto argKeyView = alpaka::makeView(device, argKeys.data(), Vec2{2u, 3u});
        auto indexView = alpaka::makeView(device, indices.data(), Vec2{2u, 3u});
        alpaka::sort::onHost::argsortAlong(
            queue,
            alpaka::exec::cpuOmpBlocks,
            argKeyView,
            indexView,
            alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
        checkOmpRecord(alpaka::sort::internal::testing::Family::argsort);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::argsortDirect);
        CHECK((indices == std::vector<std::uint32_t>{1u, 2u, 0u, 2u, 0u, 1u}));

        indices.assign(6u, 0xFFFF'FFFFu);
        alpaka::sort::onHost::stableArgsortAlong(
            queue,
            alpaka::exec::cpuOmpBlocks,
            argKeyView,
            indexView,
            alpaka::sort::Axis<0>{});
        alpaka::onHost::wait(queue);
        checkOmpRecord(alpaka::sort::internal::testing::Family::stableArgsort);
        CHECK((indices == std::vector<std::uint32_t>{1u, 0u, 1u, 0u, 1u, 0u}));
        CHECK((argKeys == std::vector<int>{9, 2, 7, 4, 8, 3}));
    }

    Recorder::active() = nullptr;
}

TEST_CASE("sort cpuOmpBlocks layouts padding records and paths", "[unit][sort][sort-omp][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    constexpr std::size_t rows = 3u;
    constexpr std::size_t cols = 4u;
    constexpr std::size_t rowPitch = 7u;

    auto keysOriginal = makeData<int>(Distribution::DuplicateHeavy, rows * cols, 419u);
    std::vector<int> valuesOriginal(rows * cols);
    for(std::size_t i = 0u; i < rows * cols; ++i)
        valuesOriginal[i] = static_cast<int>(i);

    auto runSortByKey = [&](alpaka::sort::internal::testing::PathOverride override_)
    {
        std::vector<int> keyStorage(rows * rowPitch, Sentinel);
        std::vector<int> valueStorage(rows * rowPitch, Sentinel);
        auto keyView
            = alpaka::makeView(device, keyStorage.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto valueView = alpaka::makeView(
            device,
            valueStorage.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});
        writeLogical(keyView, keysOriginal);
        writeLogical(valueView, valuesOriginal);
        auto keySnapshot = snapshotBytes(
            alpaka::makeView(device, keyStorage.data(), alpaka::Vec<std::size_t, 1u>{keyStorage.size()}),
            keyStorage.size() * sizeof(int));
        auto valueSnapshot = snapshotBytes(
            alpaka::makeView(device, valueStorage.data(), alpaka::Vec<std::size_t, 1u>{valueStorage.size()}),
            valueStorage.size() * sizeof(int));

        Recorder recorder;
        Recorder::active() = &recorder;
        {
            alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
            alpaka::sort::internal::testing::ScopedPathOverride force{override_};
            alpaka::sort::onHost::stableSortByKeyAll(queue, alpaka::exec::cpuOmpBlocks, keyView, valueView);
        }
        alpaka::onHost::wait(queue);
        Recorder::active() = nullptr;

        REQUIRE(!recorder.records.empty());
        CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::thrustOmp);
        CHECK(!recorder.records.back().keysContiguous);
        CHECK(!recorder.records.back().valuesContiguous);
        auto keysNow = readLogical(keyView);
        auto valuesNow = readLogical(valueView);
        auto order = stableOrderOfKeys(keysOriginal, std::less<int>{});
        for(std::size_t i = 0u; i < rows * cols; ++i)
        {
            CHECK(keysNow[i] == keysOriginal[order[i]]);
            CHECK(valuesNow[i] == static_cast<int>(order[i]));
        }
        checkPaddingUntouched(keyView, keyStorage.data(), keyStorage.size() * sizeof(int), keySnapshot);
        checkPaddingUntouched(valueView, valueStorage.data(), valueStorage.size() * sizeof(int), valueSnapshot);
        return recorder.records.back().path;
    };

    CHECK(
        runSortByKey(alpaka::sort::internal::testing::PathOverride::automatic)
        == alpaka::sort::internal::testing::Path::adapter);
    CHECK(
        runSortByKey(alpaka::sort::internal::testing::PathOverride::forcePacking)
        == alpaka::sort::internal::testing::Path::packed);
    CHECK(
        runSortByKey(alpaka::sort::internal::testing::PathOverride::forceAdapter)
        == alpaka::sort::internal::testing::Path::adapter);

    // Records and custom records with custom comparators.
    {
        std::vector<RecordKey> records;
        for(std::int16_t i = 0; i < 48; ++i)
            records.push_back(RecordKey{static_cast<std::uint32_t>(i % 4), static_cast<std::int16_t>(47 - i)});
        auto original = records;
        auto view = alpaka::makeView(device, records.data(), alpaka::Vec<std::size_t, 1u>{records.size()});
        alpaka::sort::onHost::stableSort(queue, alpaka::exec::cpuOmpBlocks, view, RecordTagLess{});
        alpaka::onHost::wait(queue);
        auto expected = sortedCopy(original, RecordTagLess{}, true);
        REQUIRE(records.size() == expected.size());
        for(std::size_t i = 0u; i < records.size(); ++i)
        {
            CHECK(records[i].tag == expected[i].tag);
            CHECK(records[i].payload == expected[i].payload);
        }
    }
    {
        float const nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> values{nan, 2.0f, -1.0f, nan, 0.0f};
        auto original = values;
        auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{values.size()});
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuOmpBlocks, view, NaNLastLess{});
        alpaka::onHost::wait(queue);
        auto expected = sortedCopy(original, NaNLastLess{}, false);
        REQUIRE(values.size() == expected.size());
        CHECK(values[0] == -1.0f);
        CHECK(values[1] == 0.0f);
        CHECK(values[2] == 2.0f);
        CHECK(values[3] != values[3]);
        CHECK(values[4] != values[4]);
    }

    // Forced packing for the Along scope reports sliceLoopPacked and preserves semantics for all families.
    {
        std::vector<int> matrix{9, 2, 7, 4, 8, 3};
        auto matrixView = alpaka::makeView(device, matrix.data(), Vec2{2u, 3u});
        std::vector<int> keys = matrix;
        std::vector<std::uint32_t> values{0u, 1u, 2u, 3u, 4u, 5u};
        auto keyView = alpaka::makeView(device, keys.data(), Vec2{2u, 3u});
        auto valueView = alpaka::makeView(device, values.data(), Vec2{2u, 3u});
        std::vector<std::uint32_t> indices(6u, 0u);
        auto indexView = alpaka::makeView(device, indices.data(), Vec2{2u, 3u});

        Recorder recorder;
        Recorder::active() = &recorder;
        {
            alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
            alpaka::sort::internal::testing::ScopedPathOverride force{
                alpaka::sort::internal::testing::PathOverride::forcePacking};

            alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuOmpBlocks, matrixView, alpaka::sort::Axis<1>{});
            alpaka::onHost::wait(queue);
            CHECK((matrix == std::vector<int>{2, 7, 9, 3, 4, 8}));

            alpaka::sort::onHost::stableSortByKeyAlong(
                queue,
                alpaka::exec::cpuOmpBlocks,
                keyView,
                valueView,
                alpaka::sort::Axis<1>{});
            alpaka::onHost::wait(queue);
            CHECK((keys == std::vector<int>{2, 7, 9, 3, 4, 8}));
            CHECK((values == std::vector<std::uint32_t>{1u, 2u, 0u, 5u, 3u, 4u}));

            alpaka::sort::onHost::stableArgsortAlong(
                queue,
                alpaka::exec::cpuOmpBlocks,
                keyView,
                indexView,
                alpaka::sort::Axis<1>{});
            alpaka::onHost::wait(queue);
            CHECK((indices == std::vector<std::uint32_t>{0u, 1u, 2u, 0u, 1u, 2u}));
        }
        Recorder::active() = nullptr;
        REQUIRE(recorder.records.size() == 3u);
        for(auto const& record : recorder.records)
            CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustOmp);
        CHECK(recorder.records[0].path == alpaka::sort::internal::testing::Path::sliceLoopPacked);
        CHECK(recorder.records[1].path == alpaka::sort::internal::testing::Path::sliceLoopPacked);
        CHECK(recorder.records[2].path == alpaka::sort::internal::testing::Path::argsortPacked);
    }
}

TEST_CASE("sort cpuOmpBlocks sizes types and large seeded workload", "[unit][sort][sort-omp]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;

    for(std::size_t size : SortSizes)
    {
        for(auto distribution : AllDistributions)
        {
            auto original = makeData<std::int32_t>(distribution, size);
            std::vector<std::int32_t> storage = original;
            auto view = alpaka::makeView(device, storage.data(), Vec1{storage.size()});
            alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuOmpBlocks, view);
            alpaka::onHost::wait(queue);
            if(storage != sortedCopy(original, std::less<std::int32_t>{}))
            {
                FAIL("mismatch for size=" << size << " distribution=" << static_cast<int>(distribution));
            }
        }
    }

    auto checkType = [&](auto typeTag)
    {
        using T = decltype(typeTag);
        auto original = makeData<T>(Distribution::RandomSeeded, 1025u, 0x77u);
        std::vector<T> storage = original;
        auto view = alpaka::makeView(device, storage.data(), Vec1{storage.size()});
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuOmpBlocks, view);
        alpaka::onHost::wait(queue);
        CHECK(storage == sortedCopy(original, std::less<T>{}));
    };
    checkType(std::int32_t{});
    checkType(std::uint32_t{});
    checkType(std::int64_t{});
    checkType(std::uint64_t{});
    checkType(float{});
    checkType(double{});

    auto largeOriginal = makeData<std::int32_t>(Distribution::RandomSeeded, LargeSeededSize, 0x1234u);
    auto largeStorage = largeOriginal;
    auto largeView = alpaka::makeView(device, largeStorage.data(), Vec1{largeStorage.size()});
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuOmpBlocks, largeView);
        alpaka::onHost::wait(queue);
    }
    Recorder::active() = nullptr;
    CHECK(largeStorage == sortedCopy(largeOriginal, std::less<std::int32_t>{}));
    REQUIRE(recorder.records.size() == 1u);
    CHECK(recorder.records[0].backend == alpaka::sort::internal::testing::Backend::thrustOmp);
    CHECK(recorder.records[0].elements == LargeSeededSize);
}

TEST_CASE("sort mixed cpuSerial and cpuOmpBlocks backends in one binary", "[unit][sort][sort-serial][sort-omp]")
{
    static_assert(alpaka::exec::trait::IsSeqExecutor<alpaka::exec::CpuSerial>::value);
    static_assert(alpaka::exec::trait::IsSeqExecutor<alpaka::exec::CpuOmpBlocks>::value);

    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

    std::vector<int> serialValues{5, 2, 4, 1, 3};
    std::vector<int> ompValues = serialValues;
    auto serialView = alpaka::makeView(device, serialValues.data(), Vec1{serialValues.size()});
    auto ompView = alpaka::makeView(device, ompValues.data(), Vec1{ompValues.size()});

    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, serialView);
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuOmpBlocks, ompView);
    alpaka::onHost::wait(queue);

    REQUIRE(recorder.records.size() == 2u);
    CHECK(recorder.records[0].backend == alpaka::sort::internal::testing::Backend::stdSerial);
    CHECK(recorder.records[0].executor == "CpuSerial");
    CHECK(recorder.records[1].backend == alpaka::sort::internal::testing::Backend::thrustOmp);
    CHECK(recorder.records[1].executor == "CpuOmpBlocks");
    CHECK(recorder.records[1].backend != recorder.records[0].backend);
    CHECK((serialValues == std::vector<int>{1, 2, 3, 4, 5}));
    CHECK((ompValues == std::vector<int>{1, 2, 3, 4, 5}));

    // Explicit serial selection must never be rerouted through the OpenMP backend in the same binary.
    std::vector<int> keys{2, 1, 2, 1};
    std::vector<std::uint32_t> values{0u, 1u, 2u, 3u};
    auto keyView = alpaka::makeView(device, keys.data(), Vec1{keys.size()});
    auto valueView = alpaka::makeView(device, values.data(), Vec1{values.size()});
    alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::cpuSerial, keyView, valueView);
    alpaka::onHost::wait(queue);
    CHECK((keys == std::vector<int>{1, 1, 2, 2}));
    CHECK((values == std::vector<std::uint32_t>{1u, 3u, 0u, 2u}));
    CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::stdSerial);

    std::vector<int> argKeys{40, 10, 30, 10};
    std::vector<std::uint32_t> indices(4u, 0u);
    auto argKeyView = alpaka::makeView(device, argKeys.data(), Vec1{4u});
    auto indexView = alpaka::makeView(device, indices.data(), Vec1{4u});
    alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::cpuSerial, argKeyView, indexView);
    alpaka::onHost::wait(queue);
    CHECK((indices == std::vector<std::uint32_t>{1u, 3u, 2u, 0u}));
    CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::stdSerial);

    // anyExecutor resolves through alpaka::onHost::defaultExecutor for the host device.
    using DefaultExec = std::decay_t<decltype(alpaka::onHost::defaultExecutor(queue.getDevice()))>;
    std::vector<int> anyValues{4, 2, 3, 1};
    auto anyView = alpaka::makeView(device, anyValues.data(), Vec1{anyValues.size()});
    alpaka::sort::onHost::sort(queue, alpaka::exec::anyExecutor, anyView);
    alpaka::onHost::wait(queue);
    CHECK((anyValues == std::vector<int>{1, 2, 3, 4}));
    if constexpr(std::same_as<DefaultExec, alpaka::exec::CpuOmpBlocks>)
        CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::thrustOmp);
    else if constexpr(std::same_as<DefaultExec, alpaka::exec::CpuSerial>)
        CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::stdSerial);

    Recorder::active() = nullptr;
}

TEST_CASE(
    "sort explicit cpuSerial selects STD even when OpenMP backend is built",
    "[unit][sort][sort-serial][sort-omp]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    std::vector<int> values{3, 1, 2};
    auto view = alpaka::makeView(device, values.data(), Vec1{3u});

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view);
    alpaka::onHost::wait(queue);
    REQUIRE(recorder.records.size() == 1u);
    CHECK(recorder.records[0].backend == alpaka::sort::internal::testing::Backend::stdSerial);
    CHECK(recorder.records[0].executor == "CpuSerial");
    CHECK((values == std::vector<int>{1, 2, 3}));
    Recorder::active() = nullptr;
}

TEST_CASE("sort cpuOmpBlocks backend matrix sizes and distributions", "[unit][sort][sort-omp]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendMatrixSizesAndDistributions(device, queue, alpaka::exec::cpuOmpBlocks);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustOmp);
    Recorder::active() = nullptr;
}

TEST_CASE("sort cpuOmpBlocks backend matrix types and comparators", "[unit][sort][sort-omp]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendMatrixTypesAndComparators(device, queue, alpaka::exec::cpuOmpBlocks, true);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustOmp);
    Recorder::active() = nullptr;
}

TEST_CASE("sort cpuOmpBlocks backend matrix along layouts and pitches", "[unit][sort][sort-omp][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendMatrixAlongAndLayouts(device, queue, alpaka::exec::cpuOmpBlocks, true, false);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustOmp);
    Recorder::active() = nullptr;
}

TEST_CASE("sort cpuOmpBlocks omitted executor and anyExecutor resolution", "[unit][sort][sort-omp]")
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
            alpaka::exec::cpuOmpBlocks,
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

TEST_CASE("sort cpuOmpBlocks comparator lifetime and signed zero stability", "[unit][sort][sort-omp]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    runBackendComparatorLifetimeAndSignedZero(device, queue, alpaka::exec::cpuOmpBlocks);
}

TEST_CASE("sort cpuOmpBlocks queued fill copy sort consumer ordering", "[unit][sort][sort-omp][sort-queue]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto nonBlocking = device.makeQueue();
    runBackendQueueOrdering(device, nonBlocking, alpaka::exec::cpuOmpBlocks);
    auto blocking = device.makeQueue(alpaka::queueKind::blocking);
    runBackendQueueOrdering(device, blocking, alpaka::exec::cpuOmpBlocks);
}
