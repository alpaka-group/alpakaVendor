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
#include <type_traits>
#include <vector>

#if !defined(ALPAKA_LANG_HIP) || !ALPAKA_LANG_HIP
#    error "sort_stream_hip.hip must only be compiled by a HIP compiler."
#endif
#if !defined(ALPAKAV_SORT_ROCTHRUST) || !ALPAKAV_SORT_ROCTHRUST
#    error "sort_stream_hip.hip must only be compiled when alpakaV_SORT_ROCTHRUST is enabled."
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

TEST_CASE("sort gpuHip non-default stream queued producer consumer ordering", "[integr][sort][sort-hip][sort-queue]")
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::hip, alpaka::deviceKind::amdGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_HIP", "HIP device");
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

        uploadToDevice(queue, hostDevice, sourceBuffer, source);
        alpaka::onHost::memcpy(queue, keyView, sourceView);
        alpaka::sort::onHost::sort(queue, alpaka::exec::gpuHip, keyView);
        alpaka::onHost::memcpy(queue, outView, keyView);
        auto out = downloadFromDevice<int>(queue, hostDevice, outBuffer, count);
        auto keys = downloadFromDevice<int>(queue, hostDevice, keyBuffer, count);
        auto expected = sortedCopy(source, std::less<int>{});
        CHECK(out == expected);
        CHECK(keys == expected);
        REQUIRE(!recorder.records.empty());
        CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::rocThrust);
        CHECK(recorder.records.back().nativeHandle == reinterpret_cast<std::uintptr_t>(nativeStream));
    };

    auto nonBlocking = device.makeQueue();
    runForQueue(nonBlocking);
    auto blocking = device.makeQueue(alpaka::queueKind::blocking);
    runForQueue(blocking);
    Recorder::active() = nullptr;
}

TEST_CASE("sort gpuHip independent queues and repeated pack scatter", "[integr][sort][sort-hip][sort-queue]")
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::hip, alpaka::deviceKind::amdGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_HIP", "HIP device");
    auto device = selector.makeDevice(0);
    auto hostDevice = alpaka::onHost::makeHostDevice();
    auto queueA = device.makeQueue();
    auto queueB = device.makeQueue();

    constexpr std::size_t const rows = 3u;
    constexpr std::size_t cols = 4u;
    constexpr std::size_t rowPitch = 6u;
    constexpr std::size_t storageSize = rows * rowPitch;

    auto bufferA = alpaka::onHost::alloc<int>(device, Vec1{storageSize});
    auto bufferB = alpaka::onHost::alloc<int>(device, Vec1{storageSize});
    auto viewA = alpaka::makeView(device, bufferA.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
    auto viewB = alpaka::makeView(device, bufferB.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});

    std::vector<int> hostA(storageSize, 0);
    std::vector<int> hostB(storageSize, 0);
    auto hostStorageA = alpaka::makeView(hostDevice, hostA.data(), Vec1{storageSize});
    auto hostStorageB = alpaka::makeView(hostDevice, hostB.data(), Vec1{storageSize});
    auto hostViewA
        = alpaka::makeView(hostDevice, hostA.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
    auto hostViewB
        = alpaka::makeView(hostDevice, hostB.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
    for(std::size_t i = 0u; i < rows; ++i)
        for(std::size_t j = 0u; j < cols; ++j)
        {
            hostA[i * rowPitch + j] = static_cast<int>((i * 7u + j * 3u) % 13u);
            hostB[i * rowPitch + j] = static_cast<int>((i * 11u + j * 5u) % 17u);
        }
    auto expectedA = readLogical(hostViewA);
    auto expectedB = readLogical(hostViewB);
    std::sort(expectedA.begin(), expectedA.end());
    std::sort(expectedB.begin(), expectedB.end());
    auto deviceStorageA = alpaka::makeView(bufferA);
    auto deviceStorageB = alpaka::makeView(bufferB);
    alpaka::onHost::memcpy(queueA, deviceStorageA, hostStorageA);
    alpaka::onHost::memcpy(queueB, deviceStorageB, hostStorageB);

    alpaka::sort::onHost::sortAll(queueA, alpaka::exec::gpuHip, viewA);
    alpaka::sort::onHost::sortAll(queueB, alpaka::exec::gpuHip, viewB);
    alpaka::onHost::memcpy(queueA, hostStorageA, deviceStorageA);
    alpaka::onHost::memcpy(queueB, hostStorageB, deviceStorageB);
    alpaka::onHost::wait(queueA);
    alpaka::onHost::wait(queueB);

    CHECK(readLogical(hostViewA) == expectedA);
    CHECK(readLogical(hostViewB) == expectedB);
}


TEST_CASE("sort gpuHip two non-default streams use their own stream", "[integr][sort][sort-hip][sort-queue]")
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::hip, alpaka::deviceKind::amdGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_HIP", "HIP device");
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
    alpaka::sort::onHost::sort(queueA, alpaka::exec::gpuHip, storageA);
    alpaka::sort::onHost::sort(queueB, alpaka::exec::gpuHip, storageB);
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
