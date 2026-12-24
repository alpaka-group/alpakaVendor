/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/sort/internal/testing.hpp>

#include <algorithm>
#include <alpakaTest/sortHelpers.hpp>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <tuple>
#include <vector>

#if !defined(ALPAKA_LANG_ONEAPI) || !ALPAKA_LANG_ONEAPI
#    error "sort_sycl_event.cpp must be compiled by the Intel DPC++ compiler with -fsycl."
#endif
#if !defined(ALPAKAV_SORT_ONEDPL) || !ALPAKAV_SORT_ONEDPL
#    error "sort_sycl_event.cpp must only be compiled when alpakaV_SORT_ONEDPL is enabled."
#endif
static_assert(ALPAKAV_HAS_SORT_ONEDPL == 1, "oneDPL headers must be available.");

#include <sycl/sycl.hpp>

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

    template<typename T_Device>
    void runSyclEventChecks(T_Device& device)
    {
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        auto nativeHandle = device.getNativeHandle();
        auto const& syclDevice = std::get<0>(nativeHandle);
        bool const fp64Supported = syclDevice.has(sycl::aspect::fp64);
        auto const deviceName = syclDevice.template get_info<sycl::info::device::name>();
        std::cout << "sort_sycl_event: device=" << deviceName << " fp64=" << fp64Supported << '\n';

        auto hostDevice = alpaka::onHost::makeHostDevice();
        Recorder recorder;
        Recorder::active() = &recorder;
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

        auto runForQueue = [&](auto& queue)
        {
            // Contiguous sort through queued copy -> sort -> consumer copy -> single wait.
            {
                constexpr std::size_t count = 257u;
                std::vector<int> source(count);
                for(std::size_t i = 0u; i < count; ++i)
                    source[i] = static_cast<int>((i * 37u) % 131u);
                auto keyBuffer = alpaka::onHost::alloc<int>(device, Vec1{count});
                auto outBuffer = alpaka::onHost::alloc<int>(device, Vec1{count});
                auto sourceBuffer = alpaka::onHost::alloc<int>(device, Vec1{count});
                auto keyView = alpaka::makeView(keyBuffer);
                auto outView = alpaka::makeView(outBuffer);
                auto sourceView = alpaka::makeView(sourceBuffer);
                uploadToDevice(queue, hostDevice, sourceBuffer, source);
                alpaka::onHost::memcpy(queue, keyView, sourceView);
                alpaka::sort::onHost::sort(queue, alpaka::exec::oneApi, keyView);
                alpaka::onHost::memcpy(queue, outView, keyView);
                auto out = downloadFromDevice<int>(queue, hostDevice, outBuffer, count);
                auto keys = downloadFromDevice<int>(queue, hostDevice, keyBuffer, count);
                auto expected = sortedCopy(source, std::less<int>{});
                CHECK(out == expected);
                CHECK(keys == expected);
                REQUIRE(!recorder.records.empty());
                CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::oneDplDevice);
                CHECK(recorder.records.back().executor == "OneApi");
                CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::contiguousPointer);
            }

            // Padded whole-view sort packs into USM scratch and scatters back; the returned terminal event must
            // cover both the oneDPL sort and the scatter kernel.
            {
                constexpr std::size_t rows = 3u;
                constexpr std::size_t cols = 4u;
                constexpr std::size_t rowPitch = 6u;
                constexpr std::size_t storageSize = rows * rowPitch;
                constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);
                std::vector<int> hostStorage(storageSize, Sentinel);
                auto hostPadded = alpaka::makeView(
                    hostDevice,
                    hostStorage.data(),
                    Vec2{rows, cols},
                    Vec2{rowPitch * sizeof(int), sizeof(int)});
                writeLogical(hostPadded, std::vector<int>{9, 2, 7, 4, 1, 8, 3, 6, 5, 0, 11, 10});
                auto expected = readLogical(hostPadded);
                std::sort(expected.begin(), expected.end());
                auto snapshot = snapshotBytes(hostPadded, storageSize * sizeof(int));

                auto deviceBuffer = alpaka::onHost::alloc<int>(device, Vec1{storageSize});
                auto deviceStorage = alpaka::makeView(deviceBuffer);
                auto hostStorageView = alpaka::makeView(hostDevice, hostStorage.data(), Vec1{storageSize});
                alpaka::onHost::memcpy(queue, deviceStorage, hostStorageView);
                auto devicePadded = alpaka::makeView(
                    device,
                    deviceBuffer.data(),
                    Vec2{rows, cols},
                    Vec2{rowPitch * sizeof(int), sizeof(int)});
                alpaka::sort::onHost::sortAll(queue, alpaka::exec::oneApi, devicePadded);
                alpaka::onHost::memcpy(queue, hostStorageView, deviceStorage);
                alpaka::onHost::wait(queue);
                CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::packed);
                CHECK(!recorder.records.back().keysContiguous);
                CHECK(readLogical(hostPadded) == expected);
                checkPaddingUntouched(hostPadded, hostStorage.data(), storageSize * sizeof(int), snapshot);
            }
        };

        auto nonBlocking = device.makeQueue();
        runForQueue(nonBlocking);
        auto blocking = device.makeQueue(alpaka::queueKind::blocking);
        runForQueue(blocking);
    }
} // namespace

TEST_CASE(
    "sort sycl terminal event covers sort and scatter on oneapi cpu",
    "[integr][sort][sort-oneapi-cpu][sort-queue]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
    if(!selector.isAvailable())
        SKIP("No OneApi CPU device available");
    auto device = selector.makeDevice(0);
    runSyclEventChecks(device);
}

TEST_CASE(
    "sort sycl terminal event covers sort and scatter on oneapi intel gpu",
    "[integr][sort][sort-oneapi-gpu][sort-queue]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::intelGpu);
    if(!selector.isAvailable())
        SKIP("No OneApi Intel GPU device available");
    auto device = selector.makeDevice(0);
    runSyclEventChecks(device);
}
