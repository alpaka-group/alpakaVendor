/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/sort/internal/testing.hpp>

#include <algorithm>
#include <alpakaTest/sortDeviceGate.hpp>
#include <alpakaTest/sortHelpers.hpp>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string_view>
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

    /** Direct host readback through USM shared storage without any queue copy after completion. */
    template<typename T_Device>
    void runSyclEventChecks(T_Device& device, char const* expectedDeviceKind)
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

        auto checkRecord = [&]()
        {
            REQUIRE(!recorder.records.empty());
            CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::oneDplDevice);
            CHECK(recorder.records.back().executor == "OneApi");
            CHECK(recorder.records.back().deviceKind == std::string_view{expectedDeviceKind});
        };

        // Immediate wait on a nonblocking queue followed by a direct read from shared USM storage, with no further
        // queue operation in between. A backend that does not register its work with the queue or returns before
        // the scatter is queued leaves the host view stale.
        {
            constexpr std::size_t count = 257u;
            std::vector<int> source(count);
            for(std::size_t i = 0u; i < count; ++i)
                source[i] = static_cast<int>((i * 37u) % 131u);
            auto buffer = alpaka::onHost::allocUnified<int>(device, Vec1{count});
            auto setupQueue = device.makeQueue();
            uploadToDevice(setupQueue, hostDevice, buffer, source);
            auto queue = device.makeQueue();
            auto view = alpaka::makeView(buffer);
            alpaka::sort::onHost::sort(queue, alpaka::exec::oneApi, view);
            // No queue operation between sort and this wait.
            alpaka::onHost::wait(queue);
            auto const expected = sortedCopy(source, std::less<int>{});
            for(std::size_t i = 0u; i < count; ++i)
                CHECK(buffer.data()[i] == expected[i]);
            checkRecord();
            CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::contiguousPointer);
            CHECK(recorder.records.back().nativeHandle == reinterpret_cast<std::uintptr_t>(queue.get()));
        }

        // The same direct readback for the packed padded path, so the terminal event must also cover the scatter.
        {
            constexpr std::size_t rows = 3u;
            constexpr std::size_t cols = 4u;
            constexpr std::size_t rowPitch = 6u;
            constexpr std::size_t storageSize = rows * rowPitch;
            constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);
            auto buffer = alpaka::onHost::allocUnified<int>(device, Vec1{storageSize});
            auto hostStorage = alpaka::makeView(hostDevice, buffer.data(), Vec1{storageSize});
            auto hostPadded = alpaka::makeView(
                hostDevice,
                buffer.data(),
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(int), sizeof(int)});
            for(std::size_t i = 0u; i < storageSize; ++i)
                buffer.data()[i] = Sentinel;
            std::vector<int> const originalValues{9, 2, 7, 4, 1, 8, 3, 6, 5, 0, 11, 10};
            writeLogical(hostPadded, originalValues);
            auto const expected = sortedCopy(originalValues, std::less<int>{});
            auto snapshot = snapshotBytes(hostStorage, storageSize * sizeof(int));

            auto queue = device.makeQueue();
            auto devicePadded
                = alpaka::makeView(device, buffer.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
            alpaka::sort::onHost::sortAll(queue, alpaka::exec::oneApi, devicePadded);
            alpaka::onHost::wait(queue);
            CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::packed);
            CHECK(readLogical(hostPadded) == expected);
            checkPaddingUntouched(hostPadded, buffer.data(), storageSize * sizeof(int), snapshot);
        }

        // Nonblocking queue with a native SYCL consumer chained directly behind sort, without an intermediate
        // wait. The consumer must observe the scattered result, so the backend's sort work is bridged onto the
        // native in-order queue before sort() returns, and one onHost::wait(queue) followed by direct shared
        // storage reads is sufficient. oneDPL blocks at submission behind an active host_task, so this uses a
        // native kernel instead of a host_task gate.
        {
            constexpr std::size_t count = 64u;
            std::vector<int> source(count);
            for(std::size_t i = 0u; i < count; ++i)
                source[i] = static_cast<int>((i * 29u) % 97u);
            auto buffer = alpaka::onHost::allocUnified<int>(device, Vec1{count});
            auto consumer = alpaka::onHost::allocUnified<int>(device, Vec1{count});
            std::vector<int> const sentinel(count, -1);
            auto setupQueue = device.makeQueue();
            uploadToDevice(setupQueue, hostDevice, buffer, source);
            uploadToDevice(setupQueue, hostDevice, consumer, sentinel);
            auto queue = device.makeQueue();
            auto view = alpaka::makeView(buffer);

            alpaka::sort::onHost::sort(queue, alpaka::exec::oneApi, view);
            int* sortedPtr = buffer.data();
            int* consumerPtr = consumer.data();
            auto nativeQueue = queue.getNativeHandle();
            nativeQueue.parallel_for(
                sycl::range<1>(count),
                [=](sycl::id<1> idx) { consumerPtr[idx[0]] = sortedPtr[idx[0]]; });
            alpaka::onHost::wait(queue);
            auto const expected = sortedCopy(source, std::less<int>{});
            for(std::size_t i = 0u; i < count; ++i)
            {
                CHECK(buffer.data()[i] == expected[i]);
                CHECK(consumer.data()[i] == expected[i]);
            }
            checkRecord();
            CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::contiguousPointer);
        }

        // Blocking padded sort: sort() must return with the scatter complete, read directly from shared storage.
        {
            constexpr std::size_t rows = 4u;
            constexpr std::size_t cols = 5u;
            constexpr std::size_t rowPitch = 7u;
            constexpr std::size_t storageSize = rows * rowPitch;
            constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);
            auto buffer = alpaka::onHost::allocUnified<int>(device, Vec1{storageSize});
            auto hostStorage = alpaka::makeView(hostDevice, buffer.data(), Vec1{storageSize});
            auto hostPadded = alpaka::makeView(
                hostDevice,
                buffer.data(),
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(int), sizeof(int)});
            for(std::size_t i = 0u; i < storageSize; ++i)
                buffer.data()[i] = Sentinel;
            std::vector<int> const originalValues{9,  2,  7,  4,  1,  8,  3,  6,  5,  0,
                                                  11, 10, 13, 12, 15, 14, 17, 16, 19, 18};
            writeLogical(hostPadded, originalValues);
            auto const expected = sortedCopy(originalValues, std::less<int>{});
            auto snapshot = snapshotBytes(hostStorage, storageSize * sizeof(int));

            auto queue = device.makeQueue(alpaka::queueKind::blocking);
            auto devicePadded
                = alpaka::makeView(device, buffer.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
            alpaka::sort::onHost::sortAll(queue, alpaka::exec::oneApi, devicePadded);
            CHECK(readLogical(hostPadded) == expected);
            checkPaddingUntouched(hostPadded, buffer.data(), storageSize * sizeof(int), snapshot);
        }

        // Blocking queue with a prior native SYCL kernel queued without a wait: sort() must not return before
        // both the prior native work and its own scatter complete. A backend with an early or default completion
        // event returns before the copy kernel and leaves the sentinel in place.
        {
            constexpr std::size_t count = 64u;
            std::vector<int> source(count);
            for(std::size_t i = 0u; i < count; ++i)
                source[i] = static_cast<int>((i * 29u) % 97u);
            auto sourceBuffer = alpaka::onHost::allocUnified<int>(device, Vec1{count});
            auto buffer = alpaka::onHost::allocUnified<int>(device, Vec1{count});
            std::vector<int> const sentinel(count, -1);
            auto setupQueue = device.makeQueue();
            uploadToDevice(setupQueue, hostDevice, sourceBuffer, source);
            uploadToDevice(setupQueue, hostDevice, buffer, sentinel);
            auto queue = device.makeQueue(alpaka::queueKind::blocking);

            int* sourcePtr = sourceBuffer.data();
            int* bufferPtr = buffer.data();
            auto nativeQueue = queue.getNativeHandle();
            nativeQueue.parallel_for(
                sycl::range<1>(count),
                [=](sycl::id<1> idx) { bufferPtr[idx[0]] = sourcePtr[idx[0]]; });
            auto view = alpaka::makeView(buffer);
            alpaka::sort::onHost::sort(queue, alpaka::exec::oneApi, view);
            auto const expected = sortedCopy(source, std::less<int>{});
            for(std::size_t i = 0u; i < count; ++i)
                CHECK(buffer.data()[i] == expected[i]);
            checkRecord();
            CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::contiguousPointer);
        }

        Recorder::active() = nullptr;
    }
} // namespace

TEST_CASE(
    "sort sycl terminal event covers sort and scatter on oneapi cpu",
    "[integr][sort][sort-oneapi-cpu][sort-queue]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_CPU", "OneApi CPU device");
    auto device = selector.makeDevice(0);
    runSyclEventChecks(device, "Cpu");
}

TEST_CASE(
    "sort sycl terminal event covers sort and scatter on oneapi intel gpu",
    "[integr][sort][sort-oneapi-gpu][sort-queue]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::intelGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_ONEAPI_GPU", "OneApi Intel GPU device");
    auto device = selector.makeDevice(0);
    runSyclEventChecks(device, "IntelGpu");
}
