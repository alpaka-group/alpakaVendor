/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/sort/internal/testing.hpp>

#include <algorithm>
#include <alpakaTest/sortHelpers.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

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

TEST_CASE("sort dispatch path selection for serial backend", "[unit][sort][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    using Vec3 = alpaka::Vec<std::size_t, 3u>;

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

    // Contiguous ND sortAll selects the pointer path.
    {
        std::vector<int> storage(2u * 3u * 4u, 0);
        auto view = alpaka::makeView(device, storage.data(), Vec3{2u, 3u, 4u});
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        REQUIRE(recorder.records.size() == 1u);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::contiguousPointer);
        CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::stdSerial);
    }

    // Padded whole view must not select the raw pointer path.
    {
        std::vector<int> storage(3u * 5u, Sentinel);
        auto view = alpaka::makeView(device, storage.data(), Vec2{3u, 4u}, Vec2{5u * sizeof(int), sizeof(int)});
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        REQUIRE(recorder.records.size() == 2u);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::adapter);
        CHECK(!recorder.records.back().keysContiguous);
    }

    // Padded matrix rows are contiguous slices; columns use the strided adapter.
    {
        std::vector<int> storage(3u * 5u, Sentinel);
        auto view = alpaka::makeView(device, storage.data(), Vec2{3u, 4u}, Vec2{5u * sizeof(int), sizeof(int)});
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, view, alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
        REQUIRE(recorder.records.size() == 3u);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::sliceLoopContiguous);
        CHECK(recorder.records.back().along);
        CHECK(recorder.records.back().axis == 1u);

        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, view, alpaka::sort::Axis<0>{});
        alpaka::onHost::wait(queue);
        REQUIRE(recorder.records.size() == 4u);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::sliceLoopAdapter);
        CHECK(recorder.records.back().axis == 0u);
    }

    // Keys and values with differing layouts preserve pairing and report contiguity flags.
    {
        std::vector<int> keyStorage(3u * 5u, Sentinel);
        std::vector<int> valueStorage(3u * 4u, 0);
        auto keyView = alpaka::makeView(device, keyStorage.data(), Vec2{3u, 4u}, Vec2{5u * sizeof(int), sizeof(int)});
        auto valueView = alpaka::makeView(device, valueStorage.data(), Vec2{3u, 4u});
        auto keys = makeData<int>(Distribution::DuplicateHeavy, 12u, 333u);
        std::vector<int> values(12u);
        for(std::size_t i = 0u; i < 12u; ++i)
            values[i] = static_cast<int>(i);
        writeLogical(keyView, keys);
        writeLogical(valueView, values);
        alpaka::sort::onHost::stableSortByKeyAll(queue, alpaka::exec::cpuSerial, keyView, valueView);
        alpaka::onHost::wait(queue);
        REQUIRE(recorder.records.size() == 5u);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::adapter);
        CHECK(!recorder.records.back().keysContiguous);
        CHECK(recorder.records.back().valuesContiguous);
        auto keysNow = readLogical(keyView);
        auto valuesNow = readLogical(valueView);
        auto order = stableOrderOfKeys(keys, std::less<int>{});
        for(std::size_t i = 0u; i < 12u; ++i)
        {
            CHECK(keysNow[i] == keys[order[i]]);
            CHECK(valuesNow[i] == static_cast<int>(order[i]));
        }
    }

    // Argsort direct, indirect and forced packed paths.
    {
        std::vector<int> keysOriginal = makeData<int>(Distribution::DuplicateHeavy, 12u, 341u);
        // direct
        {
            std::vector<int> keys = keysOriginal;
            std::vector<std::uint32_t> indices(12u, 0u);
            auto keyView = alpaka::makeView(device, keys.data(), Vec2{3u, 4u});
            auto indexView = alpaka::makeView(device, indices.data(), Vec2{3u, 4u});
            alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView, indexView);
            alpaka::onHost::wait(queue);
            CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::argsortDirect);
        }
        // indirect (padded keys)
        {
            std::vector<int> keyStorage(3u * 5u, Sentinel);
            std::vector<std::uint32_t> indices(12u, 0u);
            auto keyView
                = alpaka::makeView(device, keyStorage.data(), Vec2{3u, 4u}, Vec2{5u * sizeof(int), sizeof(int)});
            auto indexView = alpaka::makeView(device, indices.data(), Vec2{3u, 4u});
            writeLogical(keyView, keysOriginal);
            alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView, indexView);
            alpaka::onHost::wait(queue);
            CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::argsortIndirect);
        }
        // forced packing
        {
            std::vector<int> keys = keysOriginal;
            std::vector<std::uint32_t> indices(12u, 0u);
            auto keyView = alpaka::makeView(device, keys.data(), Vec2{3u, 4u});
            auto indexView = alpaka::makeView(device, indices.data(), Vec2{3u, 4u});
            alpaka::sort::internal::testing::ScopedPathOverride force{
                alpaka::sort::internal::testing::PathOverride::forcePacking};
            alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView, indexView);
            alpaka::onHost::wait(queue);
            CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::argsortPacked);
            auto order = stableOrderOfKeys(keysOriginal, std::less<int>{});
            for(std::size_t i = 0u; i < 12u; ++i)
                CHECK(static_cast<std::size_t>(indices[i]) == order[i]);
        }
    }

    Recorder::active() = nullptr;
}

TEST_CASE("sort dispatch forced adapter and packing produce the same semantics", "[unit][sort][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    constexpr std::size_t rows = 3u;
    constexpr std::size_t cols = 4u;
    std::size_t const rowPitch = 7u;

    auto keysOriginal = makeData<int>(Distribution::DuplicateHeavy, rows * cols, 401u);
    std::vector<int> valuesOriginal(rows * cols);
    for(std::size_t i = 0u; i < rows * cols; ++i)
        valuesOriginal[i] = static_cast<int>(i);

    auto runWithOverride = [&](alpaka::sort::internal::testing::PathOverride override_)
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
        alpaka::sort::internal::testing::ScopedPathOverride force{override_};
        alpaka::sort::onHost::stableSortByKeyAll(queue, alpaka::exec::cpuSerial, keyView, valueView);
        alpaka::onHost::wait(queue);
        return std::make_pair(readLogical(keyView), readLogical(valueView));
    };

    auto adapterResult = runWithOverride(alpaka::sort::internal::testing::PathOverride::forceAdapter);
    auto packedResult = runWithOverride(alpaka::sort::internal::testing::PathOverride::forcePacking);
    auto const expectedOrder = stableOrderOfKeys(keysOriginal, std::less<int>{});
    REQUIRE(adapterResult.first.size() == expectedOrder.size());
    REQUIRE(packedResult.first.size() == expectedOrder.size());
    for(std::size_t i = 0u; i < expectedOrder.size(); ++i)
    {
        auto const expectedKey = keysOriginal[expectedOrder[i]];
        auto const expectedValue = static_cast<int>(expectedOrder[i]);
        CHECK(adapterResult.first[i] == expectedKey);
        CHECK(adapterResult.second[i] == expectedValue);
        CHECK(packedResult.first[i] == expectedKey);
        CHECK(packedResult.second[i] == expectedValue);
    }

    // Forced adapter / packing paths are reported in the dispatch record.
    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
    {
        std::vector<int> storage(rows * rowPitch, Sentinel);
        auto view
            = alpaka::makeView(device, storage.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
        writeLogical(view, keysOriginal);
        {
            alpaka::sort::internal::testing::ScopedPathOverride force{
                alpaka::sort::internal::testing::PathOverride::forceAdapter};
            alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        }
        alpaka::onHost::wait(queue);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::adapter);
        writeLogical(view, keysOriginal);
        {
            alpaka::sort::internal::testing::ScopedPathOverride force{
                alpaka::sort::internal::testing::PathOverride::forcePacking};
            alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
        }
        alpaka::onHost::wait(queue);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::packed);
        CHECK(readLogical(view) == sortedCopy(keysOriginal, std::less<int>{}));
    }
    Recorder::active() = nullptr;
}

TEST_CASE("sort dispatch missing host executor dependencies throw synchronously", "[unit][sort][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::vector<int> values{3, 1, 2};
    auto original = values;
    auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{values.size()});

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
    alpaka::sort::internal::testing::resetWorkspaceStats();

    // CpuOmpBlocks/CpuTbbBlocks backends are not implemented by the serial node; they must resolve to the
    // missing-dependency stub and throw on the caller thread before enqueue.
    try
    {
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuOmpBlocks, view);
        FAIL("expected CpuOmpBlocks sorting backend to be unavailable");
    }
    catch(std::invalid_argument const& error)
    {
        CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring("alpakaV_SORT_THRUST_OMP"));
    }
    try
    {
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuTbbBlocks, view);
        FAIL("expected CpuTbbBlocks sorting backend to be unavailable");
    }
    catch(std::invalid_argument const& error)
    {
        CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring("alpakaV_SORT_THRUST_TBB"));
    }
    CHECK(values == original);
    CHECK(recorder.records.empty());
    CHECK(alpaka::sort::internal::testing::workspaceStats().allocations.load() == 0u);

    // sortByKey and argsort stubs behave the same way.
    {
        std::vector<int> keys{2, 1};
        std::vector<int> vals{0, 1};
        auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{2u});
        auto valView = alpaka::makeView(device, vals.data(), alpaka::Vec<std::size_t, 1u>{2u});
        CHECK_THROWS_AS(
            alpaka::sort::onHost::sortByKey(queue, alpaka::exec::cpuOmpBlocks, keyView, valView),
            std::invalid_argument);
        CHECK_THROWS_AS(
            alpaka::sort::onHost::sortByKey(queue, alpaka::exec::cpuTbbBlocks, keyView, valView),
            std::invalid_argument);
    }
    {
        std::vector<int> keys{2, 1};
        std::vector<std::uint32_t> idx(2u, 0u);
        auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{2u});
        auto idxView = alpaka::makeView(device, idx.data(), alpaka::Vec<std::size_t, 1u>{2u});
        CHECK_THROWS_AS(
            alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuOmpBlocks, keyView, idxView),
            std::invalid_argument);
        CHECK_THROWS_AS(
            alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuTbbBlocks, keyView, idxView),
            std::invalid_argument);
    }
    Recorder::active() = nullptr;
}

TEST_CASE("sort dispatch default and anyExecutor resolution", "[unit][sort][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using DefaultExec = std::decay_t<decltype(alpaka::onHost::defaultExecutor(queue.getDevice()))>;

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

    std::vector<int> values{4, 2, 3, 1};
    auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{values.size()});
    if constexpr(std::same_as<DefaultExec, alpaka::exec::CpuSerial>)
    {
        alpaka::sort::onHost::sort(queue, view);
        alpaka::onHost::wait(queue);
        REQUIRE(recorder.records.size() == 1u);
        CHECK(recorder.records[0].executor == "CpuSerial");
        values = {4, 2, 3, 1};
        alpaka::sort::onHost::sort(queue, alpaka::exec::anyExecutor, view);
        alpaka::onHost::wait(queue);
        REQUIRE(recorder.records.size() == 2u);
        CHECK(recorder.records[1].executor == "CpuSerial");
        CHECK((values == std::vector<int>{1, 2, 3, 4}));
    }
    else
    {
        CHECK_THROWS_AS(alpaka::sort::onHost::sort(queue, view), std::invalid_argument);
        CHECK_THROWS_AS(alpaka::sort::onHost::sort(queue, alpaka::exec::anyExecutor, view), std::invalid_argument);
        CHECK(recorder.records.empty());
    }
    Recorder::active() = nullptr;
}

TEST_CASE("sort serial backend traits declaration", "[unit][sort][sort-serial][sort-layout]")
{
    using namespace alpaka::sort::internal;
    using Traits = BackendTraits<StdSerialBackendTag>;
    static_assert(Traits::supportsCustomIterators);
    static_assert(Traits::supportsZipIterators);
    static_assert(Traits::supportsDeviceAccessibleZip);
    static_assert(Traits::supportsArgsortPermutationIterator);
    static_assert(Traits::supportsStableSort);
    static_assert(Traits::fp64Support == Fp64Support::always);
    CHECK(Traits::supportsCustomIterators);
    CHECK(Traits::fp64Support == Fp64Support::always);
    CHECK(
        forcedAdapterUnsupportedMessage("sortAll", "testBackend")
        == "alpaka::sort: sortAll: forced adapter path is not supported by backend 'testBackend' in this build; "
           "use automatic path selection or forcePacking.");
}
