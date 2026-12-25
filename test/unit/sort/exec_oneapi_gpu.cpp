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
#include <tuple>
#include <type_traits>
#include <vector>

#if !defined(ALPAKA_LANG_ONEAPI) || !ALPAKA_LANG_ONEAPI
#    error "exec_oneapi_gpu.cpp must be compiled by the Intel DPC++ compiler with -fsycl."
#endif
#if !defined(ALPAKAV_SORT_ONEDPL) || !ALPAKAV_SORT_ONEDPL
#    error "exec_oneapi_gpu.cpp must only be compiled when alpakaV_SORT_ONEDPL is enabled."
#endif
static_assert(ALPAKAV_HAS_SORT_ONEDPL == 1, "oneDPL headers must be available.");

#include <sycl/sycl.hpp>

using namespace alpakaVendor::test::sort;

TEST_CASE(
    "sort explicit oneApi on Intel GPU selects the oneDPL device backend",
    "[unit][sort][sort-oneapi-gpu][sort-layout]")
{
    using namespace alpaka::sort::internal;
    static_assert(!BackendTraits<OneDplBackendTag>::supportsCustomIterators);
    static_assert(!BackendTraits<OneDplBackendTag>::supportsZipIterators);
    static_assert(BackendTraits<OneDplBackendTag>::supportsDeviceAccessibleZip);
    static_assert(BackendTraits<OneDplBackendTag>::supportsArgsortPermutationIterator);
    static_assert(BackendTraits<OneDplBackendTag>::supportsStableSort);
    static_assert(BackendTraits<OneDplBackendTag>::fp64Support == Fp64Support::deviceQuery);

    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::intelGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_GPU", "OneApi Intel GPU device");
    auto device = selector.makeDevice(0);
    using DeviceKind = std::remove_cvref_t<decltype(alpaka::getDeviceKind(device))>;
    static_assert(
        std::same_as<DeviceKind, alpaka::deviceKind::IntelGpu>,
        "OneApi GPU test must select an Intel GPU device.");

    auto nativeHandle = device.getNativeHandle();
    auto const& syclDevice = std::get<0>(nativeHandle);
    bool const fp64Supported = syclDevice.has(sycl::aspect::fp64);
    auto const deviceName = syclDevice.get_info<sycl::info::device::name>();
    std::cout << "sort_oneapi_gpu: device=" << deviceName << " is_gpu=" << syclDevice.is_gpu()
              << " fp64=" << fp64Supported << '\n';
    CHECK(syclDevice.is_gpu());

    runOneApiCoreChecks(device, "IntelGpu");
}

TEST_CASE("sort oneDpl intel gpu double is fp64 device gated", "[unit][sort][sort-oneapi-gpu]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::intelGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_GPU", "OneApi Intel GPU device");
    auto device = selector.makeDevice(0);
    auto nativeHandle = device.getNativeHandle();
    auto const& syclDevice = std::get<0>(nativeHandle);
    if(!syclDevice.has(sycl::aspect::fp64))
        SKIP("OneApi Intel GPU device reports no fp64 aspect; double tests are skipped with record");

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

TEST_CASE("sort oneDpl oneapi intel gpu backend matrix sizes and distributions", "[unit][sort][sort-oneapi-gpu]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::intelGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_GPU", "OneApi Intel GPU device");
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
        CHECK(record.deviceKind == std::string_view{"IntelGpu"});
        CHECK(record.nativeHandle == reinterpret_cast<std::uintptr_t>(queue.get()));
    }
    OneApiRecorder::active() = nullptr;
}

TEST_CASE(
    "sort oneDpl oneapi intel gpu backend matrix types comparators along layouts and pitches",
    "[unit][sort][sort-oneapi-gpu][sort-layout]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::intelGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_GPU", "OneApi Intel GPU device");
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
    "sort oneDpl oneapi intel gpu omitted executor queue ordering and two queues",
    "[unit][sort][sort-oneapi-gpu][sort-queue]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::intelGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_GPU", "OneApi Intel GPU device");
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

    runOneApiTwoQueueDisjointScratch(device, "IntelGpu");
}

TEST_CASE(
    "sort oneDpl oneapi intel gpu comparator lifetime and signed zero stability",
    "[unit][sort][sort-oneapi-gpu]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::intelGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_GPU", "OneApi Intel GPU device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    runBackendComparatorLifetimeAndSignedZero(device, queue, alpaka::exec::oneApi);
}
