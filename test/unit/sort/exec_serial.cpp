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
} // namespace

TEST_CASE("sort explicit cpuSerial selects the STD backend for all families", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    using Vec2 = alpaka::Vec<std::size_t, 2u>;

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

    // sort / stableSort.
    {
        std::vector<int> values{4, 1, 3, 2};
        auto view = alpaka::makeView(device, values.data(), Vec1{4u});
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        CHECK((values == std::vector<int>{1, 2, 3, 4}));
        alpaka::sort::onHost::stableSort(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        REQUIRE(recorder.records.size() == 2u);
        CHECK(recorder.records[0].backend == alpaka::sort::internal::testing::Backend::stdSerial);
        CHECK(recorder.records[0].family == alpaka::sort::internal::testing::Family::sort);
        CHECK(recorder.records[0].path == alpaka::sort::internal::testing::Path::contiguousPointer);
        CHECK(recorder.records[0].api == "Host");
        CHECK(recorder.records[0].deviceKind == "Cpu");
        CHECK(recorder.records[0].executor == "CpuSerial");
        CHECK(recorder.records[1].family == alpaka::sort::internal::testing::Family::stableSort);
        CHECK(recorder.records[1].backend == alpaka::sort::internal::testing::Backend::stdSerial);
    }

    // sortByKey / stableSortByKey with differing layouts -> adapter path.
    {
        std::vector<int> keys{4, 1, 3, 1};
        std::vector<int> valueStorage(2u * 3u, 0);
        auto keyView = alpaka::makeView(device, keys.data(), Vec2{2u, 2u});
        auto valueView
            = alpaka::makeView(device, valueStorage.data(), Vec2{2u, 2u}, Vec2{3u * sizeof(int), sizeof(int)});
        writeLogical(valueView, std::vector<int>{40, 10, 30, 11});
        alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keyView, valueView);
        alpaka::onHost::wait(queue);
        alpaka::sort::onHost::stableSortByKeyAll(queue, alpaka::exec::cpuSerial, keyView, valueView);
        alpaka::onHost::wait(queue);
        REQUIRE(recorder.records.size() == 4u);
        auto const& byKey = recorder.records[2];
        CHECK(byKey.family == alpaka::sort::internal::testing::Family::sortByKey);
        CHECK(byKey.backend == alpaka::sort::internal::testing::Backend::stdSerial);
        CHECK(byKey.path == alpaka::sort::internal::testing::Path::adapter);
        CHECK(byKey.keysContiguous);
        CHECK(!byKey.valuesContiguous);
        auto const& stableByKey = recorder.records[3];
        CHECK(stableByKey.family == alpaka::sort::internal::testing::Family::stableSortByKey);
        CHECK(stableByKey.backend == alpaka::sort::internal::testing::Backend::stdSerial);
    }

    // argsort / stableArgsort.
    {
        std::vector<int> keys{40, 10, 30, 10};
        std::vector<std::uint32_t> indices(4u, 0u);
        auto keyView = alpaka::makeView(device, keys.data(), Vec1{4u});
        auto indexView = alpaka::makeView(device, indices.data(), Vec1{4u});
        alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuSerial, keyView, indexView);
        alpaka::onHost::wait(queue);
        alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::cpuSerial, keyView, indexView);
        alpaka::onHost::wait(queue);
        REQUIRE(recorder.records.size() == 6u);
        CHECK(recorder.records[4].family == alpaka::sort::internal::testing::Family::argsort);
        CHECK(recorder.records[4].backend == alpaka::sort::internal::testing::Backend::stdSerial);
        CHECK(recorder.records[4].path == alpaka::sort::internal::testing::Path::argsortDirect);
        CHECK(recorder.records[5].family == alpaka::sort::internal::testing::Family::stableArgsort);
        CHECK(recorder.records[5].backend == alpaka::sort::internal::testing::Backend::stdSerial);
        CHECK((indices == std::vector<std::uint32_t>{1u, 3u, 2u, 0u}));
        CHECK((keys == std::vector<int>{40, 10, 30, 10}));
    }

    // Along scope records the axis.
    {
        std::vector<int> values{9, 2, 7, 4, 8, 3};
        auto view = alpaka::makeView(device, values.data(), Vec2{2u, 3u});
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, view, alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
        REQUIRE(recorder.records.size() == 7u);
        CHECK(recorder.records[6].along);
        CHECK(recorder.records[6].axis == 1u);
        CHECK(recorder.records[6].path == alpaka::sort::internal::testing::Path::sliceLoopContiguous);
        CHECK((values == std::vector<int>{2, 7, 9, 3, 4, 8}));
    }

    Recorder::active() = nullptr;
}

TEST_CASE("sort explicit serial executes even when OMP/TBB/Alpaka executors are enabled", "[unit][sort][sort-serial]")
{
    // The dispatch is selected by the executor tag type, never by IsSeqExecutor (which is true for OMP/TBB too).
    static_assert(alpaka::exec::trait::IsSeqExecutor<alpaka::exec::CpuSerial>::value);
    static_assert(alpaka::exec::trait::IsSeqExecutor<alpaka::exec::CpuOmpBlocks>::value);
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::vector<int> values{3, 1, 2};
    auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{3u});

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view);
    alpaka::onHost::wait(queue);
    REQUIRE(recorder.records.size() == 1u);
    CHECK(recorder.records[0].backend == alpaka::sort::internal::testing::Backend::stdSerial);
    CHECK((values == std::vector<int>{1, 2, 3}));
    Recorder::active() = nullptr;
}

TEST_CASE("sort omitted executor follows alpaka default executor", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using DefaultExec = std::decay_t<decltype(alpaka::onHost::defaultExecutor(queue.getDevice()))>;
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    using Vec2 = alpaka::Vec<std::size_t, 2u>;

    [[maybe_unused]] auto runBuiltDefaults = [&]()
    {
        {
            std::vector<int> values{5, 2, 4, 1, 3};
            auto view = alpaka::makeView(device, values.data(), Vec1{values.size()});
            alpaka::sort::onHost::sort(queue, view);
            alpaka::onHost::wait(queue);
            CHECK((values == std::vector<int>{1, 2, 3, 4, 5}));

            values = {5, 2, 4, 1, 3};
            alpaka::sort::onHost::sort(queue, alpaka::exec::anyExecutor, view);
            alpaka::onHost::wait(queue);
            CHECK((values == std::vector<int>{1, 2, 3, 4, 5}));
        }
        {
            std::vector<int> keys{2, 1, 2, 1};
            std::vector<int> values{0, 1, 2, 3};
            auto keyView = alpaka::makeView(device, keys.data(), Vec1{4u});
            auto valueView = alpaka::makeView(device, values.data(), Vec1{4u});
            alpaka::sort::onHost::stableSortByKey(queue, keyView, valueView);
            alpaka::onHost::wait(queue);
            CHECK((keys == std::vector<int>{1, 1, 2, 2}));
            CHECK((values == std::vector<int>{1, 3, 0, 2}));

            keys = {2, 1, 2, 1};
            values = {0, 1, 2, 3};
            alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::anyExecutor, keyView, valueView);
            alpaka::onHost::wait(queue);
            CHECK((keys == std::vector<int>{1, 1, 2, 2}));
            CHECK((values == std::vector<int>{1, 3, 0, 2}));
        }
        {
            std::vector<int> keys{40, 10, 30, 10};
            std::vector<std::uint32_t> indices(4u, 0u);
            auto keyView = alpaka::makeView(device, keys.data(), Vec1{4u});
            auto indexView = alpaka::makeView(device, indices.data(), Vec1{4u});
            alpaka::sort::onHost::stableArgsort(queue, keyView, indexView);
            alpaka::onHost::wait(queue);
            CHECK((indices == std::vector<std::uint32_t>{1u, 3u, 2u, 0u}));
            CHECK((keys == std::vector<int>{40, 10, 30, 10}));

            std::fill(indices.begin(), indices.end(), 0u);
            alpaka::sort::onHost::argsort(queue, alpaka::exec::anyExecutor, keyView, indexView);
            alpaka::onHost::wait(queue);
            CHECK((indices == std::vector<std::uint32_t>{1u, 3u, 2u, 0u}));
        }
        {
            std::vector<int> values{9, 2, 7, 4, 8, 3};
            auto view = alpaka::makeView(device, values.data(), Vec2{2u, 3u});
            alpaka::sort::onHost::sortAlong(queue, view, alpaka::sort::Axis<1>{});
            alpaka::onHost::wait(queue);
            CHECK((values == std::vector<int>{2, 7, 9, 3, 4, 8}));
        }
    };

    [[maybe_unused]] auto checkMissingDefault = [&](char const* optionName)
    {
        // The alpaka default executor is enabled but its sorting backend was not built: default resolution
        // must not silently fall back to serial and must throw the actionable diagnostic.
        std::vector<int> values{3, 1, 2};
        auto const before = values;
        auto view = alpaka::makeView(device, values.data(), Vec1{values.size()});

        Recorder recorder;
        Recorder::active() = &recorder;
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

        REQUIRE_THROWS_AS(alpaka::sort::onHost::sort(queue, view), std::invalid_argument);
        REQUIRE_THROWS_AS(alpaka::sort::onHost::sort(queue, alpaka::exec::anyExecutor, view), std::invalid_argument);
        try
        {
            alpaka::sort::onHost::sort(queue, view);
            FAIL("expected the unavailable default sorting backend to throw");
        }
        catch(std::invalid_argument const& error)
        {
            CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring(optionName));
        }
        CHECK(values == before);
        CHECK(recorder.records.empty());
        Recorder::active() = nullptr;
    };

    if constexpr(std::same_as<DefaultExec, alpaka::exec::CpuSerial>)
    {
        runBuiltDefaults();
    }
    else if constexpr(std::same_as<DefaultExec, alpaka::exec::CpuOmpBlocks>)
    {
#if ALPAKAV_HAS_SORT_THRUST_OMP
        runBuiltDefaults();
#else
        checkMissingDefault("alpakaV_SORT_THRUST_OMP");
#endif
    }
    else if constexpr(std::same_as<DefaultExec, alpaka::exec::CpuTbbBlocks>)
    {
#if ALPAKAV_HAS_SORT_THRUST_TBB
        runBuiltDefaults();
#else
        checkMissingDefault("alpakaV_SORT_THRUST_TBB");
#endif
    }
}
