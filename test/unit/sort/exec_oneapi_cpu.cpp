/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpakaTest/oneapiSortChecks.hpp>
#include <alpakaTest/sortBackendMatrix.hpp>
#include <alpakaTest/sortDeviceGate.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(ALPAKA_LANG_ONEAPI) || !ALPAKA_LANG_ONEAPI
#    error "exec_oneapi_cpu.cpp must be compiled by the Intel DPC++ compiler with -fsycl."
#endif
#if !defined(ALPAKAV_SORT_ONEDPL) || !ALPAKAV_SORT_ONEDPL
#    error "exec_oneapi_cpu.cpp must only be compiled when alpakaV_SORT_ONEDPL is enabled."
#endif
static_assert(ALPAKAV_HAS_SORT_ONEDPL == 1, "oneDPL headers must be available.");

#include <sycl/sycl.hpp>

using namespace alpakaVendor::test::sort;

TEST_CASE(
    "sort explicit oneApi on SYCL CPU selects the oneDPL device backend",
    "[unit][sort][sort-oneapi-cpu][sort-layout]")
{
    using namespace alpaka::sort::internal;
    static_assert(!BackendTraits<OneDplBackendTag>::supportsCustomIterators);
    static_assert(!BackendTraits<OneDplBackendTag>::supportsZipIterators);
    static_assert(BackendTraits<OneDplBackendTag>::supportsDeviceAccessibleZip);
    static_assert(BackendTraits<OneDplBackendTag>::supportsArgsortPermutationIterator);
    static_assert(BackendTraits<OneDplBackendTag>::supportsStableSort);
    static_assert(BackendTraits<OneDplBackendTag>::fp64Support == Fp64Support::deviceQuery);

    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_CPU", "OneApi CPU device");
    auto device = selector.makeDevice(0);
    using DeviceKind = std::remove_cvref_t<decltype(alpaka::getDeviceKind(device))>;
    static_assert(std::same_as<DeviceKind, alpaka::deviceKind::Cpu>, "OneApi CPU test must select a CPU device.");

    auto nativeHandle = device.getNativeHandle();
    auto const& syclDevice = std::get<0>(nativeHandle);
    bool const fp64Supported = syclDevice.has(sycl::aspect::fp64);
    auto const deviceName = syclDevice.get_info<sycl::info::device::name>();
    std::cout << "sort_oneapi_cpu: device=" << deviceName << " is_cpu=" << syclDevice.is_cpu()
              << " fp64=" << fp64Supported << '\n';
    CHECK(syclDevice.is_cpu());

    runOneApiCoreChecks(device, "Cpu");
}

TEST_CASE("sort oneDpl oneapi cpu double is fp64 device gated", "[unit][sort][sort-oneapi-cpu]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_CPU", "OneApi CPU device");
    auto device = selector.makeDevice(0);
    auto nativeHandle = device.getNativeHandle();
    auto const& syclDevice = std::get<0>(nativeHandle);
    if(!syclDevice.has(sycl::aspect::fp64))
        SKIP("OneApi CPU device reports no fp64 aspect; double tests are skipped with record");

    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    auto hostDevice = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    auto buffer = alpaka::onHost::alloc<double>(device, Vec1{257u});
    std::vector<double> values(257u);
    for(std::size_t i = 0u; i < values.size(); ++i)
        values[i] = static_cast<double>((i * 131u) % 257u) - 100.5;
    uploadToDevice(queue, hostDevice, buffer, values);
    auto view = alpaka::makeView(buffer);
    alpaka::sort::onHost::sort(queue, alpaka::exec::oneApi, view);
    auto sorted = downloadFromDevice<double>(queue, hostDevice, buffer, values.size());
    CHECK(sorted == sortedCopy(values, std::less<double>{}));
}

TEST_CASE("sort oneDpl device policy rejects out-of-order queue", "[unit][sort][sort-oneapi-cpu]")
{
    // Alpaka's OneApi queue is constructed in-order; an out-of-order native queue is rejected by the backend check
    // before any sort/scatter submission.
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_CPU", "OneApi CPU device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    auto syclQueue = queue.getNativeHandle();
    CHECK(syclQueue.has_property<sycl::property::queue::in_order>());

    auto nativeHandle = device.getNativeHandle();
    sycl::queue outOfOrderQueue{std::get<1>(nativeHandle), std::get<0>(nativeHandle)};
    CHECK(!outOfOrderQueue.has_property<sycl::property::queue::in_order>());
    bool threw = false;
    try
    {
        alpaka::sort::internal::oneapi_device::requireInOrderQueue(outOfOrderQueue);
    }
    catch(std::invalid_argument const& error)
    {
        threw = true;
        CHECK(
            std::string{error.what()}
            == "alpaka::sort: OneApi backend requires an in-order sycl::queue; an out-of-order queue needs explicit "
               "event dependencies, which are not implemented.");
    }
    CHECK(threw);

    // Dispatch entry points reject an out-of-order queue before path selection or workspace allocation. An alpaka
    // queue is always constructed in-order, so wrap the real queue and expose the out-of-order native handle to the
    // dispatch template.
    {
        using Queue = std::remove_cvref_t<decltype(queue)>;

        struct OutOfOrderAlpakaQueue : Queue
        {
            sycl::queue outOfOrder;

            OutOfOrderAlpakaQueue(Queue const& base, sycl::queue native) : Queue{base}, outOfOrder{std::move(native)}
            {
            }

            [[nodiscard]] sycl::queue getNativeHandle() const noexcept
            {
                return outOfOrder;
            }
        };

        OutOfOrderAlpakaQueue wrapped{queue, outOfOrderQueue};
        using namespace alpaka::sort::internal;
        auto hostDevice = alpaka::onHost::makeHostDevice();
        std::vector<int> keyValues{3, 1, 2};
        std::vector<int> valueValues{0, 1, 2};
        std::vector<std::uint32_t> indexValues(3u, 0u);
        auto keyView = alpaka::makeView(hostDevice, keyValues.data(), Vec1{3u});
        auto valueView = alpaka::makeView(hostDevice, valueValues.data(), Vec1{3u});
        auto indexView = alpaka::makeView(hostDevice, indexValues.data(), Vec1{3u});
        auto keyDescriptor = makeViewDescriptor<Access::writable>(keyView, "test", "keys");
        auto valueDescriptor = makeViewDescriptor<Access::writable>(valueView, "test", "values");
        auto indexDescriptor = makeViewDescriptor<Access::writable>(indexView, "test", "indices");
        KeyValueDescriptor<decltype(keyDescriptor), decltype(valueDescriptor)> pairDescriptor{
            keyDescriptor,
            valueDescriptor};
        ArgsortDescriptor<decltype(keyDescriptor), decltype(indexDescriptor)> sortIndexDescriptor{
            keyDescriptor,
            indexDescriptor};

        OneApiRecorder recorder;
        OneApiRecorder::active() = &recorder;
        alpaka::sort::internal::testing::ScopedObserver observer{&OneApiRecorder::observe};
        alpaka::sort::internal::testing::resetWorkspaceStats();
        alpaka::sort::internal::testing::ScopedPathOverride force{
            alpaka::sort::internal::testing::PathOverride::forcePacking};
        auto const requiredMessage = std::string{
            "alpaka::sort: OneApi backend requires an in-order sycl::queue; an out-of-order queue needs explicit "
            "event dependencies, which are not implemented."};
        auto expectRejected = [&](auto&& call)
        {
            bool rejected = false;
            try
            {
                call();
            }
            catch(std::invalid_argument const& error)
            {
                rejected = true;
                CHECK(std::string{error.what()} == requiredMessage);
            }
            CHECK(rejected);
        };

        expectRejected(
            [&]()
            {
                oneapiDispatchSort<alpaka::deviceKind::Cpu>(
                    wrapped,
                    keyDescriptor,
                    ScopeAll{},
                    Stability::unstable,
                    ComparatorWrapper<alpaka::sort::Less>{alpaka::sort::Less{}});
            });
        expectRejected(
            [&]()
            {
                oneapiDispatchSortByKey<alpaka::deviceKind::Cpu>(
                    wrapped,
                    pairDescriptor,
                    ScopeAll{},
                    Stability::unstable,
                    ComparatorWrapper<alpaka::sort::Less>{alpaka::sort::Less{}});
            });
        expectRejected(
            [&]()
            {
                oneapiDispatchArgsort<alpaka::deviceKind::Cpu>(
                    wrapped,
                    sortIndexDescriptor,
                    ScopeAll{},
                    Stability::unstable,
                    ComparatorWrapper<alpaka::sort::Less>{alpaka::sort::Less{}});
            });

        CHECK(recorder.records.empty());
        auto const& stats = alpaka::sort::internal::testing::workspaceStats();
        CHECK(stats.allocations.load() == 0u);
        OneApiRecorder::active() = nullptr;
    }
}

TEST_CASE("sort oneDpl oneapi cpu backend matrix sizes and distributions", "[unit][sort][sort-oneapi-cpu]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_CPU", "OneApi CPU device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    OneApiRecorder recorder;
    OneApiRecorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&OneApiRecorder::observe};
        runBackendMatrixSizesAndDistributions(device, queue, alpaka::exec::oneApi);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
    {
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::oneDplDevice);
        CHECK(record.executor == "OneApi");
        CHECK(record.api == "OneApi");
        CHECK(record.deviceKind == std::string_view{"Cpu"});
        CHECK(record.nativeHandle == reinterpret_cast<std::uintptr_t>(queue.get()));
    }
    OneApiRecorder::active() = nullptr;
}

TEST_CASE(
    "sort oneDpl oneapi cpu backend matrix types comparators along layouts and pitches",
    "[unit][sort][sort-oneapi-cpu][sort-layout]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_CPU", "OneApi CPU device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    auto nativeHandle = device.getNativeHandle();
    auto const& syclDevice = std::get<0>(nativeHandle);
    bool const fp64Supported = syclDevice.has(sycl::aspect::fp64);

    OneApiRecorder recorder;
    OneApiRecorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&OneApiRecorder::observe};
        runBackendMatrixTypesAndComparators(device, queue, alpaka::exec::oneApi, fp64Supported);
        runBackendMatrixAlongAndLayouts(device, queue, alpaka::exec::oneApi, false, true);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::oneDplDevice);
    OneApiRecorder::active() = nullptr;
}

TEST_CASE(
    "sort oneDpl oneapi cpu omitted executor queue ordering and two queues",
    "[unit][sort][sort-oneapi-cpu][sort-queue]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_CPU", "OneApi CPU device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    OneApiRecorder recorder;
    OneApiRecorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&OneApiRecorder::observe};
        runBackendOmittedAndAnyExecutor(
            device,
            queue,
            alpaka::exec::oneApi,
            [&](auto expectedBackend)
            {
                REQUIRE(!recorder.records.empty());
                CHECK(recorder.records.back().backend == expectedBackend);
            });
        runBackendQueueOrdering(device, queue, alpaka::exec::oneApi);
    }
    for(auto const& record : recorder.records)
    {
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::oneDplDevice);
        CHECK(record.nativeHandle == reinterpret_cast<std::uintptr_t>(queue.get()));
    }
    OneApiRecorder::active() = nullptr;

    runOneApiTwoQueueDisjointScratch(device, "Cpu");
}

TEST_CASE("sort oneDpl oneapi cpu comparator lifetime and signed zero stability", "[unit][sort][sort-oneapi-cpu]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_CPU", "OneApi CPU device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    runBackendComparatorLifetimeAndSignedZero(device, queue, alpaka::exec::oneApi);
}
