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
#include <type_traits>
#include <vector>

#if !defined(ALPAKA_LANG_CUDA) || !ALPAKA_LANG_CUDA
#    error "sort_stream_cuda.cu must only be compiled by a CUDA compiler."
#endif
#if !defined(ALPAKAV_SORT_THRUST_CUDA) || !ALPAKAV_SORT_THRUST_CUDA
#    error "sort_stream_cuda.cu must only be compiled when alpakaV_SORT_THRUST_CUDA is enabled."
#endif
static_assert(ALPAKAV_HAS_SORT_THRUST_CUDA == 1, "Thrust/CUDA headers must be available.");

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

TEST_CASE("sort gpuCuda non-default stream queued producer consumer ordering", "[integr][sort][sort-cuda][sort-queue]")
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto device = selector.makeDevice(0);
    auto hostDevice = alpaka::onHost::makeHostDevice();

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

    auto runForQueue = [&](auto& queue)
    {
        auto nativeStream = queue.getNativeHandle();
        using NativeStream = std::remove_cvref_t<decltype(nativeStream)>;
        CHECK(nativeStream != NativeStream{});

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

        // Queued producer copy -> sort -> queued consumer copy-back -> single wait.
        uploadToDevice(queue, hostDevice, sourceBuffer, source);
        alpaka::onHost::memcpy(queue, keyView, sourceView);
        alpaka::sort::onHost::sort(queue, alpaka::exec::gpuCuda, keyView);
        alpaka::onHost::memcpy(queue, outView, keyView);
        auto out = downloadFromDevice<int>(queue, hostDevice, outBuffer, count);
        auto keys = downloadFromDevice<int>(queue, hostDevice, keyBuffer, count);
        auto expected = sortedCopy(source, std::less<int>{});
        CHECK(out == expected);
        CHECK(keys == expected);
        REQUIRE(!recorder.records.empty());
        CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::thrustCuda);
        CHECK(recorder.records.back().nativeHandle == reinterpret_cast<std::uintptr_t>(nativeStream));
    };

    auto nonBlocking = device.makeQueue();
    runForQueue(nonBlocking);
    auto blocking = device.makeQueue(alpaka::queueKind::blocking);
    runForQueue(blocking);
}

TEST_CASE("sort gpuCuda independent queues and repeated pack scatter", "[integr][sort][sort-cuda][sort-queue]")
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto device = selector.makeDevice(0);
    auto hostDevice = alpaka::onHost::makeHostDevice();
    auto queueA = device.makeQueue();
    auto queueB = device.makeQueue();

    constexpr std::size_t const rows = 4u;
    constexpr std::size_t cols = 5u;
    constexpr std::size_t rowPitch = 7u;
    constexpr std::size_t storageSize = rows * rowPitch;
    constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);

    auto bufferA = alpaka::onHost::alloc<int>(device, Vec1{storageSize});
    auto bufferB = alpaka::onHost::alloc<int>(device, Vec1{storageSize});
    auto viewA = alpaka::makeView(device, bufferA.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
    auto viewB = alpaka::makeView(device, bufferB.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});

    std::vector<int> hostA(storageSize, Sentinel);
    std::vector<int> hostB(storageSize, Sentinel);
    auto hostViewA
        = alpaka::makeView(hostDevice, hostA.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
    auto hostViewB
        = alpaka::makeView(hostDevice, hostB.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
    writeLogical(hostViewA, std::vector<int>{4, 1, 3, 2, 9, 8, 7, 6, 5, 0, 12, 11, 10, 14, 13, 16, 15, 19, 18, 17});
    writeLogical(hostViewB, std::vector<int>{19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0});

    auto hostStorageA = alpaka::makeView(hostDevice, hostA.data(), Vec1{storageSize});
    auto hostStorageB = alpaka::makeView(hostDevice, hostB.data(), Vec1{storageSize});
    auto deviceStorageA = alpaka::makeView(bufferA);
    auto deviceStorageB = alpaka::makeView(bufferB);
    alpaka::onHost::memcpy(queueA, deviceStorageA, hostStorageA);
    alpaka::onHost::memcpy(queueB, deviceStorageB, hostStorageB);

    // Multiple outstanding sorts on two independent queues with disjoint buffers.
    alpaka::sort::onHost::sortAll(queueA, alpaka::exec::gpuCuda, viewA);
    alpaka::sort::onHost::sortAll(queueB, alpaka::exec::gpuCuda, viewB);
    alpaka::onHost::memcpy(queueA, hostStorageA, deviceStorageA);
    alpaka::onHost::memcpy(queueB, hostStorageB, deviceStorageB);
    alpaka::onHost::wait(queueA);
    alpaka::onHost::wait(queueB);

    auto valuesA = readLogical(hostViewA);
    auto valuesB = readLogical(hostViewB);
    std::sort(valuesA.begin(), valuesA.end());
    std::sort(valuesB.begin(), valuesB.end());
    CHECK(readLogical(hostViewA) == valuesA);
    CHECK(readLogical(hostViewB) == valuesB);

    // Repeated pack/sort/scatter cycles reuse workspaces safely.
    for(int iteration = 0; iteration < 5; ++iteration)
    {
        alpaka::sort::internal::testing::ScopedPathOverride override{
            alpaka::sort::internal::testing::PathOverride::forcePacking};
        auto refreshed = readLogical(hostViewA);
        for(std::size_t i = 0u; i < refreshed.size(); ++i)
            refreshed[i] = static_cast<int>((refreshed.size() - i) * 3u + static_cast<std::size_t>(iteration));
        writeLogical(hostViewA, refreshed);
        alpaka::onHost::memcpy(queueA, deviceStorageA, hostStorageA);
        alpaka::sort::onHost::sortAll(queueA, alpaka::exec::gpuCuda, viewA);
        alpaka::onHost::memcpy(queueA, hostStorageA, deviceStorageA);
        alpaka::onHost::wait(queueA);
        std::sort(refreshed.begin(), refreshed.end());
        CHECK(readLogical(hostViewA) == refreshed);
    }
}


TEST_CASE("sort gpuCuda two non-default streams use their own stream", "[integr][sort][sort-cuda][sort-queue]")
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto device = selector.makeDevice(0);
    auto hostDevice = alpaka::onHost::makeHostDevice();
    auto queueA = device.makeQueue();
    auto queueB = device.makeQueue();
    auto streamA = queueA.getNativeHandle();
    auto streamB = queueB.getNativeHandle();
    using NativeStream = std::remove_cvref_t<decltype(streamA)>;
    CHECK(streamA != NativeStream{});
    CHECK(streamB != NativeStream{});
    CHECK(streamA != streamB);

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

    std::vector<int> valuesA{9, 2, 7, 4, 8, 3};
    std::vector<int> valuesB{5, 1, 4, 2, 3};
    auto expectedA = sortedCopy(valuesA, std::less<int>{});
    auto expectedB = sortedCopy(valuesB, std::less<int>{});
    auto bufferA = alpaka::onHost::alloc<int>(device, Vec1{valuesA.size()});
    auto bufferB = alpaka::onHost::alloc<int>(device, Vec1{valuesB.size()});
    auto storageA = alpaka::makeView(bufferA);
    auto storageB = alpaka::makeView(bufferB);
    auto hostViewA = alpaka::makeView(hostDevice, valuesA.data(), Vec1{valuesA.size()});
    auto hostViewB = alpaka::makeView(hostDevice, valuesB.data(), Vec1{valuesB.size()});
    alpaka::onHost::memcpy(queueA, storageA, hostViewA);
    alpaka::onHost::memcpy(queueB, storageB, hostViewB);
    alpaka::sort::onHost::sort(queueA, alpaka::exec::gpuCuda, storageA);
    alpaka::sort::onHost::sort(queueB, alpaka::exec::gpuCuda, storageB);
    alpaka::onHost::memcpy(queueA, hostViewA, storageA);
    alpaka::onHost::memcpy(queueB, hostViewB, storageB);
    alpaka::onHost::wait(queueA);
    alpaka::onHost::wait(queueB);
    CHECK(valuesA == expectedA);
    CHECK(valuesB == expectedB);

    REQUIRE(recorder.records.size() == 2u);
    CHECK(recorder.records[0].nativeHandle == reinterpret_cast<std::uintptr_t>(streamA));
    CHECK(recorder.records[1].nativeHandle == reinterpret_cast<std::uintptr_t>(streamB));
    CHECK(recorder.records[0].nativeHandle != recorder.records[1].nativeHandle);
    Recorder::active() = nullptr;
}
