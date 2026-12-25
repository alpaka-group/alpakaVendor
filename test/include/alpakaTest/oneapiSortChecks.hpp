/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <alpaka/sort/internal/testing.hpp>

#include <algorithm>
#include <alpakaTest/sortHelpers.hpp>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace alpakaVendor::test::sort
{
    struct OneApiRecorder
    {
        std::vector<alpaka::sort::internal::testing::DispatchRecord> records;

        static void observe(alpaka::sort::internal::testing::DispatchRecord const& record)
        {
            active()->records.push_back(record);
        }

        static OneApiRecorder*& active()
        {
            static OneApiRecorder* instance = nullptr;
            return instance;
        }
    };

    inline void checkOneApiArgsortResult(
        std::vector<int> const& keys,
        std::vector<std::uint32_t> const& indices,
        std::vector<int> const& originalKeys,
        bool stable)
    {
        REQUIRE(keys == originalKeys);
        std::size_t const count = keys.size();
        REQUIRE(indices.size() == count);
        std::vector<bool> seen(count, false);
        for(std::size_t i = 0u; i < count; ++i)
        {
            auto const index = static_cast<std::size_t>(indices[i]);
            REQUIRE(index < count);
            CHECK(!seen[index]);
            seen[index] = true;
            if(i > 0u)
                CHECK(!std::less<int>{}(keys[index], keys[static_cast<std::size_t>(indices[i - 1u])]));
        }
        if(stable)
        {
            auto order = stableOrderOfKeys(originalKeys, std::less<int>{});
            for(std::size_t i = 0u; i < count; ++i)
                CHECK(static_cast<std::size_t>(indices[i]) == order[i]);
        }
    }

    template<typename T_Device>
    void runOneApiCoreChecks(T_Device& device, char const* expectedDeviceKind)
    {
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        using Family = alpaka::sort::internal::testing::Family;
        using Path = alpaka::sort::internal::testing::Path;

        auto hostDevice = alpaka::onHost::makeHostDevice();
        auto queue = device.makeQueue();

        OneApiRecorder recorder;
        OneApiRecorder::active() = &recorder;
        alpaka::sort::internal::testing::ScopedObserver observer{&OneApiRecorder::observe};

        auto lastRecord = [&]() -> alpaka::sort::internal::testing::DispatchRecord const&
        {
            REQUIRE(!recorder.records.empty());
            return recorder.records.back();
        };
        auto checkRecord = [&](Family family)
        {
            auto const& record = lastRecord();
            CHECK(record.backend == alpaka::sort::internal::testing::Backend::oneDplDevice);
            CHECK(record.executor == "OneApi");
            CHECK(record.api == "OneApi");
            CHECK(record.deviceKind == std::string_view{expectedDeviceKind});
            CHECK(record.family == family);
        };

        // A host-backed view must be rejected before any oneDPL launch.
        {
            std::vector<int> hostValues{3, 1, 2};
            auto hostView = alpaka::makeView(hostDevice, hostValues.data(), Vec1{hostValues.size()});
            CHECK_THROWS_AS(alpaka::sort::onHost::sort(queue, alpaka::exec::oneApi, hostView), std::invalid_argument);
            CHECK((hostValues == std::vector<int>{3, 1, 2}));
            CHECK(recorder.records.empty());
        }

        auto expectAdapterRejected = [&](auto&& call, char const* op)
        {
            std::size_t const recordCountBefore = recorder.records.size();
            alpaka::sort::internal::testing::ScopedPathOverride override{
                alpaka::sort::internal::testing::PathOverride::forceAdapter};
            bool threw = false;
            try
            {
                call();
            }
            catch(std::invalid_argument const& error)
            {
                threw = true;
                std::string const expected = std::string{"alpaka::sort: "} + op
                                             + ": forced adapter path is not supported by backend 'oneDplDevice' in "
                                               "this build; use automatic path selection or forcePacking.";
                CHECK(std::string{error.what()} == expected);
            }
            CHECK(threw);
            CHECK(recorder.records.size() == recordCountBefore);
        };

        // sort / stableSort with Less, Greater and custom comparator.
        {
            auto buffer = alpaka::onHost::alloc<int>(device, Vec1{4u});
            auto view = alpaka::makeView(buffer);
            uploadToDevice(queue, hostDevice, buffer, std::vector<int>{4, 1, 3, 2});
            alpaka::sort::onHost::sort(queue, alpaka::exec::oneApi, view);
            auto values = downloadFromDevice<int>(queue, hostDevice, buffer, 4u);
            checkRecord(Family::sort);
            CHECK(lastRecord().path == Path::contiguousPointer);
            CHECK(values == std::vector<int>{1, 2, 3, 4});

            uploadToDevice(queue, hostDevice, buffer, std::vector<int>{4, 1, 3, 2});
            alpaka::sort::onHost::sort(queue, alpaka::exec::oneApi, view, alpaka::sort::Greater{});
            values = downloadFromDevice<int>(queue, hostDevice, buffer, 4u);
            CHECK(values == std::vector<int>{4, 3, 2, 1});

            uploadToDevice(queue, hostDevice, buffer, std::vector<int>{4, 1, 3, 2});
            alpaka::sort::onHost::stableSort(queue, alpaka::exec::oneApi, view, BucketOrderLess{});
            values = downloadFromDevice<int>(queue, hostDevice, buffer, 4u);
            checkRecord(Family::stableSort);
            CHECK(values == sortedCopy(std::vector<int>{4, 1, 3, 2}, BucketOrderLess{}));

            uploadToDevice(queue, hostDevice, buffer, std::vector<int>{4, 1, 3, 2});
            expectAdapterRejected([&]() { alpaka::sort::onHost::sort(queue, alpaka::exec::oneApi, view); }, "sort");
            values = downloadFromDevice<int>(queue, hostDevice, buffer, 4u);
            CHECK(values == std::vector<int>{4, 1, 3, 2});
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
            alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::oneApi, keyView, valueView);
            auto keysNow = downloadFromDevice<int>(queue, hostDevice, keyBuffer, keys.size());
            auto idsNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, valueBuffer, ids.size());
            checkRecord(Family::stableSortByKey);
            CHECK(lastRecord().path == Path::contiguousPointer);
            CHECK((keysNow == std::vector<int>{1, 1, 2, 2, 3}));
            CHECK((idsNow == std::vector<std::uint32_t>{1u, 3u, 0u, 2u, 4u}));

            uploadToDevice(queue, hostDevice, keyBuffer, keys);
            uploadToDevice(queue, hostDevice, valueBuffer, ids);
            alpaka::sort::onHost::sortByKey(queue, alpaka::exec::oneApi, keyView, valueView);
            keysNow = downloadFromDevice<int>(queue, hostDevice, keyBuffer, keys.size());
            idsNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, valueBuffer, ids.size());
            checkRecord(Family::sortByKey);
            std::vector<bool> seen(5u, false);
            for(std::size_t i = 0u; i < 5u; ++i)
            {
                REQUIRE(idsNow[i] < 5u);
                CHECK(!seen[idsNow[i]]);
                seen[idsNow[i]] = true;
                CHECK(keysNow[i] == keys[idsNow[i]]);
            }

            expectAdapterRejected(
                [&]() { alpaka::sort::onHost::sortByKey(queue, alpaka::exec::oneApi, keyView, valueView); },
                "sortByKey");
        }

        // argsort / stableArgsort.
        {
            std::vector<int> keys{40, 10, 30, 10};
            std::vector<std::uint32_t> indices(4u, 0u);
            auto keyBuffer = alpaka::onHost::alloc<int>(device, Vec1{keys.size()});
            auto indexBuffer = alpaka::onHost::alloc<std::uint32_t>(device, Vec1{indices.size()});
            auto keyView = alpaka::makeView(keyBuffer);
            auto indexView = alpaka::makeView(indexBuffer);

            uploadToDevice(queue, hostDevice, keyBuffer, keys);
            uploadToDevice(queue, hostDevice, indexBuffer, indices);
            alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::oneApi, keyView, indexView);
            auto keysNow = downloadFromDevice<int>(queue, hostDevice, keyBuffer, keys.size());
            auto indicesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indices.size());
            checkRecord(Family::stableArgsort);
            CHECK(lastRecord().path == Path::argsortDirect);
            checkOneApiArgsortResult(keysNow, indicesNow, keys, true);

            uploadToDevice(queue, hostDevice, indexBuffer, indices);
            alpaka::sort::onHost::argsort(queue, alpaka::exec::oneApi, keyView, indexView);
            keysNow = downloadFromDevice<int>(queue, hostDevice, keyBuffer, keys.size());
            indicesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indices.size());
            checkRecord(Family::argsort);
            checkOneApiArgsortResult(keysNow, indicesNow, keys, false);

            expectAdapterRejected(
                [&]() { alpaka::sort::onHost::argsort(queue, alpaka::exec::oneApi, keyView, indexView); },
                "argsort");
        }

        // Padded whole view: automatic selection packs because custom iterators are disabled in v1.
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
            checkRecord(Family::sort);
            CHECK(lastRecord().path == Path::packed);
            CHECK(!lastRecord().keysContiguous);
            CHECK(readLogical(hostPadded) == expected);
            checkPaddingUntouched(hostPadded, hostStorage.data(), storageSize * sizeof(int), snapshot);

            // Force packing must produce the same result and preserve padding.
            writeLogical(hostPadded, std::vector<int>{9, 2, 7, 4, 1, 8, 3, 6, 5, 0, 11, 10});
            snapshot = snapshotBytes(hostPadded, storageSize * sizeof(int));
            alpaka::onHost::memcpy(queue, deviceStorage, hostStorageView);
            {
                alpaka::sort::internal::testing::ScopedPathOverride override{
                    alpaka::sort::internal::testing::PathOverride::forcePacking};
                alpaka::sort::onHost::sortAll(queue, alpaka::exec::oneApi, devicePadded);
            }
            alpaka::onHost::memcpy(queue, hostStorageView, deviceStorage);
            alpaka::onHost::wait(queue);
            CHECK(lastRecord().path == Path::packed);
            CHECK(readLogical(hostPadded) == expected);
            checkPaddingUntouched(hostPadded, hostStorage.data(), storageSize * sizeof(int), snapshot);

            // Along axis 1 rows are contiguous slices; axis 0 columns require slice packing.
            std::vector<int> matrix{9, 2, 7, 4, 8, 3};
            auto matrixBuffer = alpaka::onHost::alloc<int>(device, Vec1{matrix.size()});
            auto matrixView = alpaka::makeView(device, matrixBuffer.data(), Vec2{2u, 3u});
            uploadToDevice(queue, hostDevice, matrixBuffer, matrix);
            alpaka::sort::onHost::sortAlong(queue, alpaka::exec::oneApi, matrixView, alpaka::sort::Axis<1>{});
            auto matrixNow = downloadFromDevice<int>(queue, hostDevice, matrixBuffer, matrix.size());
            checkRecord(Family::sort);
            CHECK(lastRecord().along);
            CHECK(lastRecord().axis == 1u);
            CHECK(lastRecord().path == Path::sliceLoopContiguous);
            CHECK((matrixNow == std::vector<int>{2, 7, 9, 3, 4, 8}));

            uploadToDevice(queue, hostDevice, matrixBuffer, matrix);
            alpaka::sort::onHost::sortAlong(queue, alpaka::exec::oneApi, matrixView, alpaka::sort::Axis<0>{});
            matrixNow = downloadFromDevice<int>(queue, hostDevice, matrixBuffer, matrix.size());
            checkRecord(Family::sort);
            CHECK(lastRecord().axis == 0u);
            CHECK(lastRecord().path == Path::sliceLoopPacked);
            CHECK((matrixNow == std::vector<int>{4, 2, 3, 9, 8, 7}));

            // sortByKey along contiguous rows and argsort along packed columns.
            std::vector<std::uint32_t> ids{0u, 1u, 2u, 3u, 4u, 5u};
            auto valueBuffer = alpaka::onHost::alloc<std::uint32_t>(device, Vec1{ids.size()});
            uploadToDevice(queue, hostDevice, matrixBuffer, matrix);
            uploadToDevice(queue, hostDevice, valueBuffer, ids);
            auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec2{2u, 3u});
            alpaka::sort::onHost::stableSortByKeyAlong(
                queue,
                alpaka::exec::oneApi,
                matrixView,
                valueView,
                alpaka::sort::Axis<1>{});
            matrixNow = downloadFromDevice<int>(queue, hostDevice, matrixBuffer, matrix.size());
            auto idsNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, valueBuffer, ids.size());
            checkRecord(Family::stableSortByKey);
            CHECK(lastRecord().path == Path::sliceLoopContiguous);
            CHECK((matrixNow == std::vector<int>{2, 7, 9, 3, 4, 8}));
            CHECK((idsNow == std::vector<std::uint32_t>{1u, 2u, 0u, 5u, 3u, 4u}));

            std::vector<std::uint32_t> indexValues(6u, 0u);
            auto indexBuffer = alpaka::onHost::alloc<std::uint32_t>(device, Vec1{indexValues.size()});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec2{2u, 3u});
            uploadToDevice(queue, hostDevice, matrixBuffer, matrix);
            uploadToDevice(queue, hostDevice, indexBuffer, indexValues);
            alpaka::sort::onHost::argsortAlong(
                queue,
                alpaka::exec::oneApi,
                matrixView,
                indexView,
                alpaka::sort::Axis<0>{});
            matrixNow = downloadFromDevice<int>(queue, hostDevice, matrixBuffer, matrix.size());
            auto indicesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indexValues.size());
            checkRecord(Family::argsort);
            CHECK(lastRecord().path == Path::argsortPacked);
            CHECK((matrixNow == matrix));
            CHECK((indicesNow == std::vector<std::uint32_t>{1u, 0u, 1u, 0u, 1u, 0u}));
        }

        // Trivial index zero writes: length 1 whole view and length 1 axis of a 2x1 matrix.
        {
            auto keyBuffer = alpaka::onHost::alloc<int>(device, Vec1{1u});
            auto indexBuffer = alpaka::onHost::alloc<std::uint32_t>(device, Vec1{1u});
            uploadToDevice(queue, hostDevice, keyBuffer, std::vector<int>{7});
            uploadToDevice(queue, hostDevice, indexBuffer, std::vector<std::uint32_t>{9u});
            auto keyView = alpaka::makeView(keyBuffer);
            auto indexView = alpaka::makeView(indexBuffer);
            alpaka::sort::onHost::argsort(queue, alpaka::exec::oneApi, keyView, indexView);
            auto indicesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, 1u);
            checkRecord(Family::argsort);
            CHECK(lastRecord().path == Path::trivialIndexZero);
            CHECK((indicesNow == std::vector<std::uint32_t>{0u}));

            auto keyBuffer2 = alpaka::onHost::alloc<int>(device, Vec1{2u});
            auto indexBuffer2 = alpaka::onHost::alloc<std::uint32_t>(device, Vec1{2u});
            uploadToDevice(queue, hostDevice, keyBuffer2, std::vector<int>{5, 3});
            uploadToDevice(queue, hostDevice, indexBuffer2, std::vector<std::uint32_t>{8u, 8u});
            auto keyView2 = alpaka::makeView(device, keyBuffer2.data(), Vec2{2u, 1u});
            auto indexView2 = alpaka::makeView(device, indexBuffer2.data(), Vec2{2u, 1u});
            alpaka::sort::onHost::argsortAlong(
                queue,
                alpaka::exec::oneApi,
                keyView2,
                indexView2,
                alpaka::sort::Axis<1>{});
            indicesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer2, 2u);
            checkRecord(Family::argsort);
            CHECK(lastRecord().path == Path::trivialIndexZero);
            CHECK((indicesNow == std::vector<std::uint32_t>{0u, 0u}));
        }
    }

    /** Two oneDPL queues with disjoint padded buffers allocate independent workspaces and preserve padding. */
    template<typename T_Device>
    void runOneApiTwoQueueDisjointScratch(T_Device& device, char const* expectedDeviceKind)
    {
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        using Family = alpaka::sort::internal::testing::Family;
        using Path = alpaka::sort::internal::testing::Path;

        auto hostDevice = alpaka::onHost::makeHostDevice();
        auto queueA = device.makeQueue();
        auto queueB = device.makeQueue();

        constexpr std::size_t rows = 4u;
        constexpr std::size_t cols = 5u;
        constexpr std::size_t rowPitch = 7u;
        constexpr std::size_t storageSize = rows * rowPitch;
        constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);
        std::vector<int> hostStorageA(storageSize, Sentinel);
        std::vector<int> hostStorageB(storageSize, Sentinel);
        std::vector<int> const originalA{9, 2, 7, 4, 1, 8, 3, 6, 5, 0, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18};
        std::vector<int> const originalB{20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1};
        auto hostPaddedA = alpaka::makeView(
            hostDevice,
            hostStorageA.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto hostPaddedB = alpaka::makeView(
            hostDevice,
            hostStorageB.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});
        writeLogical(hostPaddedA, originalA);
        writeLogical(hostPaddedB, originalB);
        auto snapshotA = snapshotBytes(hostPaddedA, storageSize * sizeof(int));
        auto snapshotB = snapshotBytes(hostPaddedB, storageSize * sizeof(int));

        auto deviceBufferA = alpaka::onHost::alloc<int>(device, Vec1{storageSize});
        auto deviceBufferB = alpaka::onHost::alloc<int>(device, Vec1{storageSize});
        auto deviceStorageA = alpaka::makeView(deviceBufferA);
        auto deviceStorageB = alpaka::makeView(deviceBufferB);
        auto hostStorageViewA = alpaka::makeView(hostDevice, hostStorageA.data(), Vec1{storageSize});
        auto hostStorageViewB = alpaka::makeView(hostDevice, hostStorageB.data(), Vec1{storageSize});
        auto devicePaddedA = alpaka::makeView(
            device,
            deviceBufferA.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto devicePaddedB = alpaka::makeView(
            device,
            deviceBufferB.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});

        OneApiRecorder recorder;
        OneApiRecorder::active() = &recorder;
        {
            alpaka::sort::internal::testing::ScopedObserver observer{&OneApiRecorder::observe};
            alpaka::sort::internal::testing::resetWorkspaceStats();
            {
                alpaka::sort::internal::testing::ScopedPathOverride force{
                    alpaka::sort::internal::testing::PathOverride::forcePacking};
                alpaka::onHost::memcpy(queueA, deviceStorageA, hostStorageViewA);
                alpaka::sort::onHost::sortAll(queueA, alpaka::exec::oneApi, devicePaddedA);
                alpaka::onHost::memcpy(queueB, deviceStorageB, hostStorageViewB);
                alpaka::sort::onHost::sortAll(queueB, alpaka::exec::oneApi, devicePaddedB);
                CHECK(alpaka::sort::internal::testing::workspaceStats().allocations.load() >= 2u);
            }
            alpaka::onHost::memcpy(queueA, hostStorageViewA, deviceStorageA);
            alpaka::onHost::memcpy(queueB, hostStorageViewB, deviceStorageB);
            alpaka::onHost::wait(queueA);
            alpaka::onHost::wait(queueB);
        }
        OneApiRecorder::active() = nullptr;
        REQUIRE(recorder.records.size() == 2u);
        for(auto const& record : recorder.records)
        {
            CHECK(record.backend == alpaka::sort::internal::testing::Backend::oneDplDevice);
            CHECK(record.executor == "OneApi");
            CHECK(record.deviceKind == std::string_view{expectedDeviceKind});
            CHECK(record.family == Family::sort);
            CHECK(record.path == Path::packed);
        }
        CHECK(recorder.records[0].nativeHandle == reinterpret_cast<std::uintptr_t>(queueA.get()));
        CHECK(recorder.records[1].nativeHandle == reinterpret_cast<std::uintptr_t>(queueB.get()));
        CHECK(recorder.records[0].nativeHandle != recorder.records[1].nativeHandle);
        waitForWorkspaceBalance();
        auto const& stats = alpaka::sort::internal::testing::workspaceStats();
        CHECK(stats.allocations.load() == stats.deallocations.load());
        CHECK(readLogical(hostPaddedA) == sortedCopy(originalA, std::less<int>{}));
        CHECK(readLogical(hostPaddedB) == sortedCopy(originalB, std::less<int>{}));
        checkPaddingUntouched(hostPaddedA, hostStorageA.data(), storageSize * sizeof(int), snapshotA);
        checkPaddingUntouched(hostPaddedB, hostStorageB.data(), storageSize * sizeof(int), snapshotB);
    }
} // namespace alpakaVendor::test::sort
