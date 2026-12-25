/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/sort/internal/testing.hpp>

#include <algorithm>
#include <alpakaTest/sortBackendMatrix.hpp>
#include <alpakaTest/sortDeviceGate.hpp>
#include <alpakaTest/sortHelpers.hpp>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if !defined(ALPAKA_LANG_HIP) || !ALPAKA_LANG_HIP
#    error "exec_hip.hip must only be compiled by a HIP compiler."
#endif
#if !defined(ALPAKAV_SORT_ROCTHRUST) || !ALPAKAV_SORT_ROCTHRUST
#    error "exec_hip.hip must only be compiled when alpakaV_SORT_ROCTHRUST is enabled."
#endif
static_assert(ALPAKAV_HAS_SORT_ROCTHRUST == 1, "rocThrust headers must be available.");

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

TEST_CASE(
    "sort explicit gpuHip selects the rocThrust backend for all families",
    "[unit][sort][sort-hip][sort-layout]")
{
    using namespace alpaka::sort::internal;
    static_assert(BackendTraits<RocThrustBackendTag>::supportsCustomIterators);
    static_assert(BackendTraits<RocThrustBackendTag>::supportsZipIterators);
    static_assert(BackendTraits<RocThrustBackendTag>::supportsDeviceAccessibleZip);
    static_assert(BackendTraits<RocThrustBackendTag>::supportsArgsortPermutationIterator);
    static_assert(BackendTraits<RocThrustBackendTag>::supportsStableSort);
    static_assert(BackendTraits<RocThrustBackendTag>::fp64Support == Fp64Support::always);

    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::hip, alpaka::deviceKind::amdGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_HIP", "HIP device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    auto hostDevice = alpaka::onHost::makeHostDevice();

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    using Vec2 = alpaka::Vec<std::size_t, 2u>;

    auto checkRecord = [&](alpaka::sort::internal::testing::Family family)
    {
        REQUIRE(!recorder.records.empty());
        auto const& record = recorder.records.back();
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::rocThrust);
        CHECK(record.executor == "GpuHip");
        CHECK(record.api == "Hip");
        CHECK(record.family == family);
    };

    // Host serial path in the same executable as HIP.
    {
        auto hostQueue = hostDevice.makeQueue();
        std::vector<int> values{4, 1, 3, 2};
        auto view = alpaka::makeView(hostDevice, values.data(), Vec1{values.size()});
        alpaka::sort::onHost::sort(hostQueue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(hostQueue);
        CHECK((values == std::vector<int>{1, 2, 3, 4}));
        CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::stdSerial);
    }

    // sort / stableSort with Less, Greater and a custom comparator.
    {
        auto buffer = alpaka::onHost::alloc<int>(device, Vec1{4u});
        auto view = alpaka::makeView(buffer);
        uploadToDevice(queue, hostDevice, buffer, std::vector<int>{4, 1, 3, 2});
        alpaka::sort::onHost::sort(queue, alpaka::exec::gpuHip, view);
        auto values = downloadFromDevice<int>(queue, hostDevice, buffer, 4u);
        checkRecord(alpaka::sort::internal::testing::Family::sort);
        CHECK(values == std::vector<int>{1, 2, 3, 4});

        uploadToDevice(queue, hostDevice, buffer, std::vector<int>{4, 1, 3, 2});
        alpaka::sort::onHost::sort(queue, alpaka::exec::gpuHip, view, alpaka::sort::Greater{});
        values = downloadFromDevice<int>(queue, hostDevice, buffer, 4u);
        CHECK(values == std::vector<int>{4, 3, 2, 1});

        uploadToDevice(queue, hostDevice, buffer, std::vector<int>{4, 1, 3, 2});
        alpaka::sort::onHost::stableSort(queue, alpaka::exec::gpuHip, view, BucketOrderLess{});
        values = downloadFromDevice<int>(queue, hostDevice, buffer, 4u);
        checkRecord(alpaka::sort::internal::testing::Family::stableSort);
        CHECK(values == sortedCopy(std::vector<int>{4, 1, 3, 2}, BucketOrderLess{}));
    }

    // sortByKey / stableSortByKey.
    {
        std::vector<int> keys{2, 1, 2, 1, 3};
        std::vector<std::uint32_t> ids{0u, 1u, 2u, 3u, 4u};
        auto keyBuffer = alpaka::onHost::alloc<int>(device, Vec1{keys.size()});
        auto valueBuffer = alpaka::onHost::alloc<std::uint32_t>(device, Vec1{ids.size()});
        auto keyView = alpaka::makeView(keyBuffer);
        auto valueView = alpaka::makeView(valueBuffer);
        uploadToDevice(queue, hostDevice, keyBuffer, keys);
        uploadToDevice(queue, hostDevice, valueBuffer, ids);
        alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::gpuHip, keyView, valueView);
        auto keysNow = downloadFromDevice<int>(queue, hostDevice, keyBuffer, keys.size());
        auto idsNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, valueBuffer, ids.size());
        checkRecord(alpaka::sort::internal::testing::Family::stableSortByKey);
        CHECK((keysNow == std::vector<int>{1, 1, 2, 2, 3}));
        CHECK((idsNow == std::vector<std::uint32_t>{1u, 3u, 0u, 2u, 4u}));

        uploadToDevice(queue, hostDevice, keyBuffer, keys);
        uploadToDevice(queue, hostDevice, valueBuffer, ids);
        alpaka::sort::onHost::sortByKey(queue, alpaka::exec::gpuHip, keyView, valueView);
        keysNow = downloadFromDevice<int>(queue, hostDevice, keyBuffer, keys.size());
        checkRecord(alpaka::sort::internal::testing::Family::sortByKey);
        CHECK(std::is_sorted(keysNow.begin(), keysNow.end()));
    }

    // argsort / stableArgsort.
    {
        std::vector<int> keys{40, 10, 30, 10};
        std::vector<std::uint32_t> indices(4u, 0u);
        auto keyBuffer = alpaka::onHost::alloc<int>(device, Vec1{4u});
        auto indexBuffer = alpaka::onHost::alloc<std::uint32_t>(device, Vec1{4u});
        auto keyView = alpaka::makeView(keyBuffer);
        auto indexView = alpaka::makeView(indexBuffer);
        uploadToDevice(queue, hostDevice, keyBuffer, keys);
        uploadToDevice(queue, hostDevice, indexBuffer, indices);
        alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::gpuHip, keyView, indexView);
        auto keysNow = downloadFromDevice<int>(queue, hostDevice, keyBuffer, 4u);
        auto indicesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, 4u);
        checkRecord(alpaka::sort::internal::testing::Family::stableArgsort);
        CHECK(keysNow == keys);
        CHECK((indicesNow == std::vector<std::uint32_t>{1u, 3u, 2u, 0u}));

        uploadToDevice(queue, hostDevice, indexBuffer, indices);
        alpaka::sort::onHost::argsort(queue, alpaka::exec::gpuHip, keyView, indexView);
        indicesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, 4u);
        checkRecord(alpaka::sort::internal::testing::Family::argsort);
        REQUIRE(indicesNow.size() == 4u);
        std::vector<bool> seen(4u, false);
        for(std::size_t i = 0u; i < 4u; ++i)
        {
            REQUIRE(indicesNow[i] < 4u);
            CHECK(!seen[indicesNow[i]]);
            seen[indicesNow[i]] = true;
        }
    }

    // Along scope: contiguous rows and strided columns, including forced packing.
    {
        std::vector<int> matrix{9, 2, 7, 4, 8, 3};
        auto buffer = alpaka::onHost::alloc<int>(device, Vec1{matrix.size()});
        auto matrixView = alpaka::makeView(device, buffer.data(), Vec2{2u, 3u});
        uploadToDevice(queue, hostDevice, buffer, matrix);
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::gpuHip, matrixView, alpaka::sort::Axis<1>{});
        auto result = downloadFromDevice<int>(queue, hostDevice, buffer, matrix.size());
        checkRecord(alpaka::sort::internal::testing::Family::sort);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::sliceLoopContiguous);
        CHECK((result == std::vector<int>{2, 7, 9, 3, 4, 8}));

        uploadToDevice(queue, hostDevice, buffer, matrix);
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::gpuHip, matrixView, alpaka::sort::Axis<0>{});
        result = downloadFromDevice<int>(queue, hostDevice, buffer, matrix.size());
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::sliceLoopAdapter);
        CHECK((result == std::vector<int>{4, 2, 3, 9, 8, 7}));

        uploadToDevice(queue, hostDevice, buffer, matrix);
        {
            alpaka::sort::internal::testing::ScopedPathOverride override{
                alpaka::sort::internal::testing::PathOverride::forcePacking};
            alpaka::sort::onHost::sortAlong(queue, alpaka::exec::gpuHip, matrixView, alpaka::sort::Axis<0>{});
        }
        result = downloadFromDevice<int>(queue, hostDevice, buffer, matrix.size());
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::sliceLoopPacked);
        CHECK((result == std::vector<int>{4, 2, 3, 9, 8, 7}));
    }

    // Sizes and double.
    {
        auto buffer = alpaka::onHost::alloc<double>(device, Vec1{257u});
        auto view = alpaka::makeView(buffer);
        std::vector<double> values(257u);
        for(std::size_t i = 0u; i < values.size(); ++i)
            values[i] = static_cast<double>((i * 131u) % 257u) - 100.5;
        uploadToDevice(queue, hostDevice, buffer, values);
        alpaka::sort::onHost::sort(queue, alpaka::exec::gpuHip, view);
        auto sorted = downloadFromDevice<double>(queue, hostDevice, buffer, values.size());
        CHECK(sorted == sortedCopy(values, std::less<double>{}));
    }
}


TEST_CASE("sort gpuHip backend matrix sizes and distributions", "[unit][sort][sort-hip]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::hip, alpaka::deviceKind::amdGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_HIP", "HIP device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendMatrixSizesAndDistributions(device, queue, alpaka::exec::gpuHip);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::rocThrust);
    Recorder::active() = nullptr;
}

TEST_CASE("sort gpuHip backend matrix types and comparators", "[unit][sort][sort-hip]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::hip, alpaka::deviceKind::amdGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_HIP", "HIP device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendMatrixTypesAndComparators(device, queue, alpaka::exec::gpuHip, true);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::rocThrust);
    Recorder::active() = nullptr;
}

TEST_CASE("sort gpuHip padded layouts pair pitches and sentinels", "[unit][sort][sort-hip][sort-layout]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::hip, alpaka::deviceKind::amdGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_HIP", "HIP device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendMatrixAlongAndLayouts(device, queue, alpaka::exec::gpuHip, true, true);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::rocThrust);
    Recorder::active() = nullptr;
}

TEST_CASE("sort gpuHip omitted executor and anyExecutor resolution", "[unit][sort][sort-hip]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::hip, alpaka::deviceKind::amdGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_HIP", "HIP device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendOmittedAndAnyExecutor(
            device,
            queue,
            alpaka::exec::gpuHip,
            [&](auto expectedBackend)
            {
                REQUIRE(!recorder.records.empty());
                CHECK(recorder.records.back().backend == expectedBackend);
            });
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::rocThrust);
    Recorder::active() = nullptr;
}

TEST_CASE("sort gpuHip comparator lifetime and signed zero stability", "[unit][sort][sort-hip]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::hip, alpaka::deviceKind::amdGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_HIP", "HIP device");
    auto device = selector.makeDevice(0);
    auto nonBlocking = device.makeQueue();
    runBackendComparatorLifetimeAndSignedZero(device, nonBlocking, alpaka::exec::gpuHip);
}

TEST_CASE("sort gpuHip queued fill copy sort consumer ordering", "[unit][sort][sort-hip][sort-queue]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::hip, alpaka::deviceKind::amdGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_HIP", "HIP device");
    auto device = selector.makeDevice(0);
    auto nonBlocking = device.makeQueue();
    runBackendQueueOrdering(device, nonBlocking, alpaka::exec::gpuHip);
    auto blocking = device.makeQueue(alpaka::queueKind::blocking);
    runBackendQueueOrdering(device, blocking, alpaka::exec::gpuHip);
}
