/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpakaTest/oneapiSortChecks.hpp>
#include <concepts>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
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

TEST_CASE("sort explicit oneApi on SYCL CPU selects the oneDPL device backend", "[unit][sort][sort-oneapi-cpu]")
{
    using namespace alpaka::sort::internal;
    static_assert(!BackendTraits<OneDplBackendTag>::supportsCustomIterators);
    static_assert(!BackendTraits<OneDplBackendTag>::supportsZipIterators);
    static_assert(BackendTraits<OneDplBackendTag>::supportsDeviceAccessibleZip);
    static_assert(BackendTraits<OneDplBackendTag>::supportsArgsortPermutationIterator);
    static_assert(BackendTraits<OneDplBackendTag>::supportsStableSort);
    static_assert(BackendTraits<OneDplBackendTag>::fp64Support == Fp64Support::deviceQuery);

    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
    if(!selector.isAvailable())
        SKIP("No OneApi CPU device available");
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

    // The SYCL CPU device policy must not route through STD or host par; the recorded backend is oneDplDevice.
    if(fp64Supported)
    {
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
    else
    {
        WARN("OneApi CPU device reports no fp64 aspect; skipping double sort");
    }
}

TEST_CASE("sort oneDpl device policy rejects out-of-order queue", "[unit][sort][sort-oneapi-cpu]")
{
    // Alpaka's OneApi queue is constructed in-order; an out-of-order native queue is rejected by the backend check
    // before any sort/scatter submission.
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
    if(!selector.isAvailable())
        SKIP("No OneApi CPU device available");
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
}
