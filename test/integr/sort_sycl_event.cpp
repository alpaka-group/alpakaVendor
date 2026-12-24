/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/sort/internal/testing.hpp>

#include <algorithm>
#include <alpakaTest/sortDeviceGate.hpp>
#include <alpakaTest/sortHelpers.hpp>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <thread>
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

    /** Submit a native host_task gate on the SYCL queue. The task holds the in-order queue until release is set. */
    template<typename T_Queue>
    void submitNativeGate(T_Queue& queue, std::atomic<bool>& started, std::atomic<bool>& release)
    {
        auto nativeQueue = queue.getNativeHandle();
        nativeQueue.submit(
            [&started, &release](sycl::handler& cgh)
            {
                cgh.host_task(
                    [&started, &release]()
                    {
                        started.store(true, std::memory_order_release);
                        while(!release.load(std::memory_order_acquire))
                            std::this_thread::yield();
                    });
            });
    }

    void waitForFlag(std::atomic<bool>& flag)
    {
        while(!flag.load(std::memory_order_acquire))
            std::this_thread::yield();
    }

    /** Wait a bounded number of scheduler yields so an erroneously non-blocking call is caught before release. */
    void giveEarlyReturnChance()
    {
        for(int i = 0; i < 20000; ++i)
            std::this_thread::yield();
    }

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

        // Nonblocking queue with a native gate task: onHost::wait(queue) must block behind the gate and observe the
        // completed sort/scatter as soon as the gate is released.
        {
            constexpr std::size_t count = 64u;
            std::vector<int> source(count);
            for(std::size_t i = 0u; i < count; ++i)
                source[i] = static_cast<int>((i * 29u) % 97u);
            auto buffer = alpaka::onHost::allocUnified<int>(device, Vec1{count});
            auto setupQueue = device.makeQueue();
            uploadToDevice(setupQueue, hostDevice, buffer, source);
            auto queue = device.makeQueue();
            auto view = alpaka::makeView(buffer);

            std::atomic<bool> gateStarted{false};
            std::atomic<bool> release{false};
            submitNativeGate(queue, gateStarted, release);
            alpaka::sort::onHost::sort(queue, alpaka::exec::oneApi, view);

            std::atomic<bool> waitStarted{false};
            std::atomic<bool> waitDone{false};
            std::thread waiter(
                [&]()
                {
                    waitStarted.store(true, std::memory_order_release);
                    alpaka::onHost::wait(queue);
                    waitDone.store(true, std::memory_order_release);
                });
            waitForFlag(gateStarted);
            waitForFlag(waitStarted);
            giveEarlyReturnChance();
            CHECK(!waitDone.load(std::memory_order_acquire));
            release.store(true, std::memory_order_release);
            waiter.join();
            auto const expected = sortedCopy(source, std::less<int>{});
            for(std::size_t i = 0u; i < count; ++i)
                CHECK(buffer.data()[i] == expected[i]);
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

        // Blocking queue with a native gate task: sort() must not return while the gate holds. A backend that
        // returns a default or otherwise early completion event returns here before the gate is released.
        {
            constexpr std::size_t count = 64u;
            std::vector<int> source(count);
            for(std::size_t i = 0u; i < count; ++i)
                source[i] = static_cast<int>((i * 29u) % 97u);
            auto buffer = alpaka::onHost::allocUnified<int>(device, Vec1{count});
            auto setupQueue = device.makeQueue();
            uploadToDevice(setupQueue, hostDevice, buffer, source);
            auto queue = device.makeQueue(alpaka::queueKind::blocking);
            auto view = alpaka::makeView(buffer);

            std::atomic<bool> gateStarted{false};
            std::atomic<bool> release{false};
            submitNativeGate(queue, gateStarted, release);

            std::atomic<bool> sortStarted{false};
            std::atomic<bool> sortDone{false};
            std::thread sorter(
                [&]()
                {
                    sortStarted.store(true, std::memory_order_release);
                    alpaka::sort::onHost::sort(queue, alpaka::exec::oneApi, view);
                    sortDone.store(true, std::memory_order_release);
                });
            waitForFlag(gateStarted);
            waitForFlag(sortStarted);
            giveEarlyReturnChance();
            CHECK(!sortDone.load(std::memory_order_acquire));
            release.store(true, std::memory_order_release);
            sorter.join();
            auto const expected = sortedCopy(source, std::less<int>{});
            for(std::size_t i = 0u; i < count; ++i)
                CHECK(buffer.data()[i] == expected[i]);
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
