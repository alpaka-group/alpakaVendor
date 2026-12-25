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
#include <iostream>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace alpakaVendor::test::sort
{
    template<typename T, typename T_Device>
    [[nodiscard]] inline auto allocCount(T_Device const& device, std::size_t count)
    {
        // Always allocate at least one element so the pointer is valid for empty logical views.
        return alpaka::onHost::alloc<T>(device, alpaka::Vec<std::size_t, 1u>{count == 0u ? 1u : count});
    }

    /** Allocate a buffer that both the device and the host can access directly when the platform supports it.
     *
     * ROCm 7.2.0 on gfx1100 rejects hipMallocManaged with hipErrorOutOfMemory, so HIP uses a device allocation
     * and the queue-ordering test stages host data with explicit queue copies.
     */
    template<typename T, typename T_Device>
    [[nodiscard]] inline auto allocHostVisible(T_Device const& device, std::size_t count)
    {
        using Api = std::remove_cvref_t<decltype(alpaka::getApi(device))>;
        auto const extents = alpaka::Vec<std::size_t, 1u>{count == 0u ? 1u : count};
        if constexpr(std::same_as<Api, alpaka::api::Cuda> || std::same_as<Api, alpaka::api::OneApi>)
            return alpaka::onHost::allocUnified<T>(device, extents);
        else
            return alpaka::onHost::alloc<T>(device, extents);
    }

    template<typename T, typename T_Device, typename T_Queue, typename T_Buffer>
    inline void uploadValues(T_Device const& device, T_Queue& queue, T_Buffer& buffer, std::vector<T> const& values)
    {
        std::size_t const count = values.size();
        if(count == 0u)
            return;
        auto hostDevice = alpaka::onHost::makeHostDevice();
        auto deviceView = alpaka::makeView(device, buffer.data(), alpaka::Vec<std::size_t, 1u>{count});
        auto hostView
            = alpaka::makeView(hostDevice, const_cast<T*>(values.data()), alpaka::Vec<std::size_t, 1u>{count});
        alpaka::onHost::memcpy(queue, deviceView, hostView);
        alpaka::onHost::wait(queue);
    }

    template<typename T, typename T_Device, typename T_Queue>
    inline std::vector<T> readFromDevice(T_Queue& queue, T_Device const& device, T const* data, std::size_t count)
    {
        if(count == 0u)
            return {};
        auto hostDevice = alpaka::onHost::makeHostDevice();
        std::vector<T> values(count);
        auto hostView = alpaka::makeView(hostDevice, values.data(), alpaka::Vec<std::size_t, 1u>{count});
        auto deviceView = alpaka::makeView(device, const_cast<T*>(data), alpaka::Vec<std::size_t, 1u>{count});
        alpaka::onHost::memcpy(queue, hostView, deviceView);
        alpaka::onHost::wait(queue);
        return values;
    }

    /** Full size set and distribution matrix for sortAll on one backend. */
    template<typename T_Device, typename T_Queue, typename T_Exec>
    void runBackendMatrixSizesAndDistributions(T_Device const& device, T_Queue& queue, T_Exec const exec)
    {
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        for(std::size_t size : SortSizes)
        {
            for(auto distribution : AllDistributions)
            {
                auto original = makeData<std::int32_t>(distribution, size);
                auto buffer = allocCount<std::int32_t>(device, size);
                uploadValues(device, queue, buffer, original);
                auto view = alpaka::makeView(device, buffer.data(), Vec1{size});
                alpaka::sort::onHost::sortAll(queue, exec, view);
                auto storage = readFromDevice(queue, device, buffer.data(), size);
                if(storage != sortedCopy(original, std::less<std::int32_t>{}))
                {
                    FAIL(
                        "backend matrix mismatch for size=" << size
                                                            << " distribution=" << static_cast<int>(distribution));
                }
            }
        }

        auto largeOriginal = makeData<std::int32_t>(Distribution::RandomSeeded, LargeSeededSize, 0x1234u);
        auto largeBuffer = allocCount<std::int32_t>(device, LargeSeededSize);
        uploadValues(device, queue, largeBuffer, largeOriginal);
        auto largeView = alpaka::makeView(device, largeBuffer.data(), Vec1{LargeSeededSize});
        alpaka::sort::onHost::sortAll(queue, exec, largeView);
        auto largeStorage = readFromDevice(queue, device, largeBuffer.data(), LargeSeededSize);
        CHECK(largeStorage == sortedCopy(largeOriginal, std::less<std::int32_t>{}));
    }

    /** Element types, record keys, custom comparators, NaN-last and signed-zero stability on one backend. */
    template<typename T_Device, typename T_Queue, typename T_Exec>
    void runBackendMatrixTypesAndComparators(
        T_Device const& device,
        T_Queue& queue,
        T_Exec const exec,
        bool includeDouble)
    {
        using Vec1 = alpaka::Vec<std::size_t, 1u>;

        auto checkType = [&](auto typeTag)
        {
            using T = decltype(typeTag);
            auto original = makeData<T>(Distribution::RandomSeeded, 1025u, 0x77u);
            auto buffer = allocCount<T>(device, original.size());
            uploadValues(device, queue, buffer, original);
            auto view = alpaka::makeView(device, buffer.data(), Vec1{original.size()});
            alpaka::sort::onHost::sortAll(queue, exec, view);
            auto storage = readFromDevice(queue, device, buffer.data(), original.size());
            CHECK(storage == sortedCopy(original, std::less<T>{}));
        };
        checkType(std::int32_t{});
        checkType(std::uint32_t{});
        checkType(std::int64_t{});
        checkType(std::uint64_t{});
        checkType(float{});
        if(includeDouble)
        {
            checkType(double{});
        }
        else
        {
            std::cout << "SKIP-RECORD: device fp64=0, double sort skipped by designed fp64 device gate\n";
        }

        // Record keys with a custom field comparator and stable duplicate handling.
        {
            std::vector<RecordKey> records;
            for(std::int16_t i = 0; i < 48; ++i)
                records.push_back(RecordKey{static_cast<std::uint32_t>(i % 4), static_cast<std::int16_t>(47 - i)});
            auto original = records;
            auto buffer = allocCount<RecordKey>(device, records.size());
            uploadValues(device, queue, buffer, records);
            auto view = alpaka::makeView(device, buffer.data(), Vec1{records.size()});
            alpaka::sort::onHost::stableSort(queue, exec, view, RecordTagLess{});
            auto sorted = readFromDevice(queue, device, buffer.data(), records.size());
            auto expected = sortedCopy(original, RecordTagLess{}, true);
            REQUIRE(sorted.size() == expected.size());
            for(std::size_t i = 0u; i < sorted.size(); ++i)
            {
                CHECK(sorted[i].tag == expected[i].tag);
                CHECK(sorted[i].payload == expected[i].payload);
            }
        }

        // NaN-last custom comparator.
        {
            float const nan = std::numeric_limits<float>::quiet_NaN();
            float const inf = std::numeric_limits<float>::infinity();
            std::vector<float> values{nan, 2.0f, -inf, nan, 0.0f, inf, -1.0f, nan, -0.0f};
            auto original = values;
            auto buffer = allocCount<float>(device, values.size());
            uploadValues(device, queue, buffer, values);
            auto view = alpaka::makeView(device, buffer.data(), Vec1{values.size()});
            alpaka::sort::onHost::sort(queue, exec, view, NaNLastLess{});
            auto sorted = readFromDevice(queue, device, buffer.data(), values.size());
            auto expected = sortedCopy(original, NaNLastLess{});
            REQUIRE(sorted.size() == expected.size());
            for(std::size_t i = 0u; i < sorted.size(); ++i)
            {
                if(expected[i] != expected[i])
                    CHECK(sorted[i] != sorted[i]);
                else
                    CHECK(sorted[i] == expected[i]);
            }
        }
    }

    /** Stateful comparator at namespace scope because nvcc cannot mangle function-local types in device kernels. */
    struct DescendingLess
    {
        bool descending = false;

        ALPAKA_FN_HOST_ACC bool operator()(int a, int b) const
        {
            return descending ? a > b : a < b;
        }
    };

    /** Comparator capture by value and stable signed-zero ties on one backend. */
    template<typename T_Device, typename T_Queue, typename T_Exec>
    void runBackendComparatorLifetimeAndSignedZero(T_Device const& device, T_Queue& queue, T_Exec const exec)
    {
        using Vec1 = alpaka::Vec<std::size_t, 1u>;

        // Stateful comparator created in an inner scope, submitted, destroyed, then waited.
        {
            std::vector<int> values{5, 1, 4, 2, 3};
            auto buffer = allocCount<int>(device, values.size());
            uploadValues(device, queue, buffer, values);
            auto view = alpaka::makeView(device, buffer.data(), Vec1{values.size()});
            {
                DescendingLess comparator{true};
                alpaka::sort::onHost::sort(queue, exec, view, comparator);
            }
            alpaka::onHost::wait(queue);
            auto sorted = readFromDevice(queue, device, buffer.data(), values.size());
            CHECK((sorted == std::vector<int>{5, 4, 3, 2, 1}));
        }

        // Stable sort and stable argsort keep original order among equivalent signed zeros.
        {
            float const negZero = -0.0f;
            float const posZero = 0.0f;
            std::vector<float> keys{posZero, 1.0f, negZero, posZero, -1.0f, negZero};
            std::vector<std::uint32_t> ids{0u, 1u, 2u, 3u, 4u, 5u};
            auto expectedIds = std::vector<std::uint32_t>{4u, 0u, 2u, 3u, 5u, 1u};

            auto keyBuffer = allocCount<float>(device, keys.size());
            auto valueBuffer = allocCount<std::uint32_t>(device, ids.size());
            uploadValues(device, queue, keyBuffer, keys);
            uploadValues(device, queue, valueBuffer, ids);
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{keys.size()});
            auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{ids.size()});
            alpaka::sort::onHost::stableSortByKey(queue, exec, keyView, valueView);
            auto keysNow = readFromDevice(queue, device, keyBuffer.data(), keys.size());
            auto idsNow = readFromDevice(queue, device, valueBuffer.data(), ids.size());
            CHECK(idsNow == expectedIds);
            REQUIRE(keysNow.size() == 6u);
            CHECK(keysNow[0] == -1.0f);
            CHECK(keysNow[5] == 1.0f);
            CHECK(!std::signbit(keysNow[1]));
            CHECK(std::signbit(keysNow[2]));
            CHECK(!std::signbit(keysNow[3]));
            CHECK(std::signbit(keysNow[4]));

            uploadValues(device, queue, keyBuffer, keys);
            auto indexBuffer = allocCount<std::uint32_t>(device, keys.size());
            uploadValues(device, queue, indexBuffer, std::vector<std::uint32_t>(keys.size(), 0u));
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{keys.size()});
            alpaka::sort::onHost::stableArgsort(queue, exec, keyView, indexView);
            auto indicesNow = readFromDevice(queue, device, indexBuffer.data(), keys.size());
            CHECK(indicesNow == expectedIds);
        }
    }

    /** All six families for every axis of a 2D/3D matrix, argsort layouts and padded layouts with sentinels. */
    template<typename T_Device, typename T_Queue, typename T_Exec>
    void runBackendMatrixAlongAndLayouts(
        T_Device const& device,
        T_Queue& queue,
        T_Exec const exec,
        bool forceAdapterSupported,
        bool expectWorkspace)
    {
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        using Vec3 = alpaka::Vec<std::size_t, 3u>;
        using Vec4 = alpaka::Vec<std::size_t, 4u>;
        auto hostDevice = alpaka::onHost::makeHostDevice();

        // Contiguous 2D/3D/4D sortAll.
        {
            std::vector<int> values{9, 2, 7, 4, 8, 3, 6, 5, 1, 0, 11, 10};
            auto buffer = allocCount<int>(device, values.size());
            uploadValues(device, queue, buffer, values);
            auto view2 = alpaka::makeView(device, buffer.data(), Vec2{3u, 4u});
            alpaka::sort::onHost::sortAll(queue, exec, view2);
            auto sorted1 = readFromDevice(queue, device, buffer.data(), values.size());
            CHECK(sorted1 == sortedCopy(values, std::less<int>{}));

            uploadValues(device, queue, buffer, values);
            auto view3 = alpaka::makeView(device, buffer.data(), Vec3{2u, 2u, 3u});
            alpaka::sort::onHost::sortAll(queue, exec, view3);
            auto sorted2 = readFromDevice(queue, device, buffer.data(), values.size());
            CHECK(sorted2 == sortedCopy(values, std::less<int>{}));

            std::vector<int> values24{9,  2,  7,  4,  8,  3,  6,  5,  1,  0,  11, 10,
                                      12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23};
            auto buffer24 = allocCount<int>(device, values24.size());
            uploadValues(device, queue, buffer24, values24);
            auto view4 = alpaka::makeView(device, buffer24.data(), Vec4{2u, 2u, 2u, 3u});
            alpaka::sort::onHost::sortAll(queue, exec, view4);
            auto sorted3 = readFromDevice(queue, device, buffer24.data(), values24.size());
            CHECK(sorted3 == sortedCopy(values24, std::less<int>{}));
        }

        // Padded whole view: automatic path, forced packing, padding sentinel guards and workspace lifetime.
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
            std::vector<int> const originalValues{9, 2, 7, 4, 1, 8, 3, 6, 5, 0, 11, 10};
            writeLogical(hostPadded, originalValues);
            auto expected = sortedCopy(originalValues, std::less<int>{});
            auto snapshot = snapshotBytes(hostPadded, storageSize * sizeof(int));

            auto deviceBuffer = allocCount<int>(device, storageSize);
            auto deviceStorage = alpaka::makeView(device, deviceBuffer.data(), Vec1{storageSize});
            auto hostStorageView = alpaka::makeView(hostDevice, hostStorage.data(), Vec1{storageSize});
            auto devicePadded = alpaka::makeView(
                device,
                deviceBuffer.data(),
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(int), sizeof(int)});

            auto runPadded = [&](alpaka::sort::internal::testing::PathOverride override_)
            {
                writeLogical(hostPadded, originalValues);
                snapshot = snapshotBytes(hostPadded, storageSize * sizeof(int));
                alpaka::onHost::memcpy(queue, deviceStorage, hostStorageView);
                {
                    alpaka::sort::internal::testing::ScopedPathOverride force{override_};
                    alpaka::sort::onHost::sortAll(queue, exec, devicePadded);
                }
                alpaka::onHost::memcpy(queue, hostStorageView, deviceStorage);
                alpaka::onHost::wait(queue);
                CHECK(readLogical(hostPadded) == expected);
                checkPaddingUntouched(hostPadded, hostStorage.data(), storageSize * sizeof(int), snapshot);
            };

            alpaka::sort::internal::testing::resetWorkspaceStats();
            runPadded(alpaka::sort::internal::testing::PathOverride::automatic);
            runPadded(alpaka::sort::internal::testing::PathOverride::forcePacking);
            if(forceAdapterSupported)
                runPadded(alpaka::sort::internal::testing::PathOverride::forceAdapter);
            if(expectWorkspace)
            {
                waitForWorkspaceBalance();
                auto const& stats = alpaka::sort::internal::testing::workspaceStats();
                CHECK(stats.allocations.load() > 0u);
                CHECK(stats.allocations.load() == stats.deallocations.load());
            }
        }

        // Offset subview with prefix and suffix padding sentinels.
        {
            constexpr std::size_t rows = 2u;
            constexpr std::size_t cols = 4u;
            constexpr std::size_t rowPitch = 6u;
            constexpr std::size_t prefix = 3u;
            constexpr std::size_t storageSize = prefix + rows * rowPitch + 2u;
            constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);
            std::vector<int> hostStorage(storageSize, Sentinel);
            auto hostBase = alpaka::makeView(hostDevice, hostStorage.data(), Vec1{storageSize});
            auto hostPadded = alpaka::makeView(
                hostDevice,
                hostStorage.data() + prefix,
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(int), sizeof(int)});
            std::vector<int> const originalValues{8, 1, 5, 2, 7, 3, 6, 4};
            writeLogical(hostPadded, originalValues);
            auto expected = sortedCopy(originalValues, std::less<int>{});
            auto snapshot = snapshotBytes(hostBase, storageSize * sizeof(int));

            auto deviceBuffer = allocCount<int>(device, storageSize);
            auto deviceStorage = alpaka::makeView(device, deviceBuffer.data(), Vec1{storageSize});
            auto devicePadded = alpaka::makeView(
                device,
                deviceBuffer.data() + prefix,
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(int), sizeof(int)});
            alpaka::onHost::memcpy(queue, deviceStorage, hostBase);
            alpaka::sort::onHost::sortAll(queue, exec, devicePadded);
            alpaka::onHost::memcpy(queue, hostBase, deviceStorage);
            alpaka::onHost::wait(queue);
            CHECK(readLogical(hostPadded) == expected);
            checkPaddingUntouched(hostPadded, hostStorage.data(), storageSize * sizeof(int), snapshot);
        }

        // Singleton dimensions.
        {
            std::vector<int> values{4, 2, 3};
            auto buffer = allocCount<int>(device, values.size());
            uploadValues(device, queue, buffer, values);
            auto view = alpaka::makeView(device, buffer.data(), Vec2{3u, 1u});
            alpaka::sort::onHost::sortAll(queue, exec, view);
            CHECK(readFromDevice(queue, device, buffer.data(), values.size()) == sortedCopy(values, std::less<int>{}));

            uploadValues(device, queue, buffer, values);
            auto viewRow = alpaka::makeView(device, buffer.data(), Vec2{1u, 3u});
            alpaka::sort::onHost::sortAll(queue, exec, viewRow);
            CHECK(readFromDevice(queue, device, buffer.data(), values.size()) == sortedCopy(values, std::less<int>{}));

            uploadValues(device, queue, buffer, values);
            auto view3 = alpaka::makeView(device, buffer.data(), Vec3{1u, 3u, 1u});
            alpaka::sort::onHost::sortAll(queue, exec, view3);
            CHECK(readFromDevice(queue, device, buffer.data(), values.size()) == sortedCopy(values, std::less<int>{}));
        }

        // All six families for both axes of a 2D matrix (contiguous rows and strided columns).
        {
            std::vector<int> const matrix{9, 2, 7, 4, 8, 3};
            std::vector<int> const ids{0u, 1u, 2u, 3u, 4u, 5u};
            auto keyBuffer = allocCount<int>(device, matrix.size());
            auto valueBuffer = allocCount<std::uint32_t>(device, ids.size());
            auto indexBuffer = allocCount<std::uint32_t>(device, ids.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec2{2u, 3u});
            auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec2{2u, 3u});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec2{2u, 3u});

            auto rowSorted = std::vector<int>{2, 7, 9, 3, 4, 8};
            auto colSorted = std::vector<int>{4, 2, 3, 9, 8, 7};
            auto rowPermutation = std::vector<std::uint32_t>{1u, 2u, 0u, 2u, 0u, 1u};
            auto colPermutation = std::vector<std::uint32_t>{1u, 0u, 1u, 0u, 1u, 0u};

            uploadValues(device, queue, keyBuffer, matrix);
            alpaka::sort::onHost::sortAlong(queue, exec, keyView, alpaka::sort::Axis<1>{});
            CHECK(readFromDevice(queue, device, keyBuffer.data(), matrix.size()) == rowSorted);

            uploadValues(device, queue, keyBuffer, matrix);
            alpaka::sort::onHost::sortAlong(queue, exec, keyView, alpaka::sort::Axis<0>{});
            CHECK(readFromDevice(queue, device, keyBuffer.data(), matrix.size()) == colSorted);

            uploadValues(device, queue, keyBuffer, matrix);
            alpaka::sort::onHost::stableSortAlong(queue, exec, keyView, alpaka::sort::Axis<1>{});
            CHECK(readFromDevice(queue, device, keyBuffer.data(), matrix.size()) == rowSorted);

            uploadValues(device, queue, keyBuffer, matrix);
            alpaka::sort::onHost::stableSortAlong(queue, exec, keyView, alpaka::sort::Axis<0>{});
            CHECK(readFromDevice(queue, device, keyBuffer.data(), matrix.size()) == colSorted);

            uploadValues(device, queue, keyBuffer, matrix);
            uploadValues(device, queue, valueBuffer, ids);
            alpaka::sort::onHost::sortByKeyAlong(queue, exec, keyView, valueView, alpaka::sort::Axis<1>{});
            CHECK(readFromDevice(queue, device, keyBuffer.data(), matrix.size()) == rowSorted);
            CHECK(
                readFromDevice(queue, device, valueBuffer.data(), ids.size())
                == std::vector<std::uint32_t>{1u, 2u, 0u, 5u, 3u, 4u});

            uploadValues(device, queue, keyBuffer, matrix);
            uploadValues(device, queue, valueBuffer, ids);
            alpaka::sort::onHost::stableSortByKeyAlong(queue, exec, keyView, valueView, alpaka::sort::Axis<0>{});
            CHECK(readFromDevice(queue, device, keyBuffer.data(), matrix.size()) == colSorted);
            CHECK(
                readFromDevice(queue, device, valueBuffer.data(), ids.size())
                == std::vector<std::uint32_t>{3u, 1u, 5u, 0u, 4u, 2u});

            uploadValues(device, queue, keyBuffer, matrix);
            uploadValues(device, queue, indexBuffer, std::vector<std::uint32_t>(matrix.size(), 0xFFFF'FFFFu));
            alpaka::sort::onHost::argsortAlong(queue, exec, keyView, indexView, alpaka::sort::Axis<1>{});
            CHECK(readFromDevice(queue, device, keyBuffer.data(), matrix.size()) == matrix);
            CHECK(readFromDevice(queue, device, indexBuffer.data(), matrix.size()) == rowPermutation);

            uploadValues(device, queue, keyBuffer, matrix);
            uploadValues(device, queue, indexBuffer, std::vector<std::uint32_t>(matrix.size(), 0xFFFF'FFFFu));
            alpaka::sort::onHost::stableArgsortAlong(queue, exec, keyView, indexView, alpaka::sort::Axis<0>{});
            CHECK(readFromDevice(queue, device, keyBuffer.data(), matrix.size()) == matrix);
            CHECK(readFromDevice(queue, device, indexBuffer.data(), matrix.size()) == colPermutation);
        }

        // Every axis of a 3D view for sortAlong and argsortAlong.
        {
            std::vector<int> const values{5, 1, 4, 2, 3, 0, 9, 7, 8, 6, 11, 10};
            auto keyBuffer = allocCount<int>(device, values.size());
            auto indexBuffer = allocCount<std::uint32_t>(device, values.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec3{2u, 2u, 3u});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec3{2u, 2u, 3u});
            uploadValues(device, queue, keyBuffer, values);
            alpaka::sort::onHost::sortAlong(queue, exec, keyView, alpaka::sort::Axis<2>{});
            auto sorted = readFromDevice(queue, device, keyBuffer.data(), values.size());
            for(std::size_t start = 0u; start < sorted.size(); start += 3u)
                CHECK(std::is_sorted(sorted.begin() + start, sorted.begin() + start + 3u));

            uploadValues(device, queue, keyBuffer, values);
            alpaka::sort::onHost::sortAlong(queue, exec, keyView, alpaka::sort::Axis<1>{});
            auto sorted1 = readFromDevice(queue, device, keyBuffer.data(), values.size());
            for(std::size_t a0 = 0u; a0 < 2u; ++a0)
                for(std::size_t a2 = 0u; a2 < 3u; ++a2)
                {
                    std::size_t const base = a0 * 6u + a2;
                    CHECK(sorted1[base] <= sorted1[base + 3u]);
                }

            uploadValues(device, queue, keyBuffer, values);
            alpaka::sort::onHost::sortAlong(queue, exec, keyView, alpaka::sort::Axis<0>{});
            auto sorted0 = readFromDevice(queue, device, keyBuffer.data(), values.size());
            for(std::size_t base = 0u; base < 6u; ++base)
                CHECK(sorted0[base] <= sorted0[base + 6u]);
            auto expectedAll = sortedCopy(values, std::less<int>{});
            auto sortedCopy0 = sorted0;
            auto sortedCopy1 = sorted1;
            std::sort(sortedCopy0.begin(), sortedCopy0.end());
            std::sort(sortedCopy1.begin(), sortedCopy1.end());
            CHECK(sortedCopy0 == expectedAll);
            CHECK(sortedCopy1 == expectedAll);

            auto checkSlicePermutation = [&](std::vector<std::uint32_t> const& indices,
                                             std::vector<std::size_t> const& sliceBases,
                                             std::size_t sliceLength)
            {
                for(auto base : sliceBases)
                {
                    std::vector<bool> seen(sliceLength, false);
                    for(std::size_t k = 0u; k < sliceLength; ++k)
                    {
                        auto const index = indices[base + k];
                        REQUIRE(index < sliceLength);
                        CHECK(!seen[index]);
                        seen[index] = true;
                    }
                }
            };
            // Axis 2: rows of three contiguous elements.
            std::vector<std::size_t> bases2{0u, 3u, 6u, 9u};
            // Axis 1: pairs at (axis0*6 + axis2) and +3.
            std::vector<std::size_t> bases1{0u, 1u, 2u, 6u, 7u, 8u};
            // Axis 0: pairs at (axis1*3 + axis2) and +6.
            std::vector<std::size_t> bases0{0u, 1u, 2u, 3u, 4u, 5u};

            uploadValues(device, queue, keyBuffer, values);
            uploadValues(device, queue, indexBuffer, std::vector<std::uint32_t>(values.size(), 0u));
            alpaka::sort::onHost::argsortAlong(queue, exec, keyView, indexView, alpaka::sort::Axis<2>{});
            auto indices2 = readFromDevice(queue, device, indexBuffer.data(), values.size());
            checkSlicePermutation(indices2, bases2, 3u);

            uploadValues(device, queue, keyBuffer, values);
            uploadValues(device, queue, indexBuffer, std::vector<std::uint32_t>(values.size(), 0u));
            alpaka::sort::onHost::argsortAlong(queue, exec, keyView, indexView, alpaka::sort::Axis<1>{});
            auto indices1 = readFromDevice(queue, device, indexBuffer.data(), values.size());
            for(auto base : bases1)
            {
                std::vector<bool> seen(2u, false);
                for(std::size_t k = 0u; k < 2u; ++k)
                {
                    auto const index = indices1[base + k * 3u];
                    REQUIRE(index < 2u);
                    CHECK(!seen[index]);
                    seen[index] = true;
                }
            }

            uploadValues(device, queue, keyBuffer, values);
            uploadValues(device, queue, indexBuffer, std::vector<std::uint32_t>(values.size(), 0u));
            alpaka::sort::onHost::argsortAlong(queue, exec, keyView, indexView, alpaka::sort::Axis<0>{});
            auto indices0 = readFromDevice(queue, device, indexBuffer.data(), values.size());
            for(auto base : bases0)
            {
                std::vector<bool> seen(2u, false);
                for(std::size_t k = 0u; k < 2u; ++k)
                {
                    auto const index = indices0[base + k * 6u];
                    REQUIRE(index < 2u);
                    CHECK(!seen[index]);
                    seen[index] = true;
                }
            }
            (void) indices0;
        }

        // Padded argsort layout guards and differing key/value pitches with padding sentinels.
        {
            constexpr std::size_t rows = 3u;
            constexpr std::size_t cols = 4u;
            constexpr std::size_t keyPitch = 6u;
            constexpr std::size_t valuePitch = 8u;
            constexpr int KeySentinel = static_cast<int>(0xA5A5'A5A5u);
            constexpr std::uint32_t ValueSentinel = 0xDEAD'BEEFu;
            constexpr std::size_t keyStorageSize = rows * keyPitch;
            constexpr std::size_t valueStorageSize = rows * valuePitch;
            std::vector<int> hostKeys(keyStorageSize, KeySentinel);
            std::vector<std::uint32_t> hostValues(valueStorageSize, ValueSentinel);
            auto hostKeyView = alpaka::makeView(
                hostDevice,
                hostKeys.data(),
                Vec2{rows, cols},
                Vec2{keyPitch * sizeof(int), sizeof(int)});
            auto hostValueView = alpaka::makeView(
                hostDevice,
                hostValues.data(),
                Vec2{rows, cols},
                Vec2{valuePitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});
            std::vector<int> const keyValues{9, 2, 7, 4, 1, 8, 3, 6, 5, 0, 11, 10};
            std::vector<std::uint32_t> const valueValues{0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u};
            writeLogical(hostKeyView, keyValues);
            writeLogical(hostValueView, valueValues);
            auto keySnapshot = snapshotBytes(hostKeyView, keyStorageSize * sizeof(int));
            auto valueSnapshot = snapshotBytes(hostValueView, valueStorageSize * sizeof(std::uint32_t));

            auto keyBuffer = allocCount<int>(device, keyStorageSize);
            auto valueBuffer = allocCount<std::uint32_t>(device, valueStorageSize);
            auto keyStorage = alpaka::makeView(device, keyBuffer.data(), Vec1{keyStorageSize});
            auto valueStorage = alpaka::makeView(device, valueBuffer.data(), Vec1{valueStorageSize});
            auto hostKeyStorage = alpaka::makeView(hostDevice, hostKeys.data(), Vec1{keyStorageSize});
            auto hostValueStorage = alpaka::makeView(hostDevice, hostValues.data(), Vec1{valueStorageSize});
            auto deviceKeyView = alpaka::makeView(
                device,
                keyBuffer.data(),
                Vec2{rows, cols},
                Vec2{keyPitch * sizeof(int), sizeof(int)});
            auto deviceValueView = alpaka::makeView(
                device,
                valueBuffer.data(),
                Vec2{rows, cols},
                Vec2{valuePitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});

            for(auto override_ :
                {alpaka::sort::internal::testing::PathOverride::automatic,
                 alpaka::sort::internal::testing::PathOverride::forcePacking})
            {
                writeLogical(hostKeyView, keyValues);
                writeLogical(hostValueView, valueValues);
                keySnapshot = snapshotBytes(hostKeyView, keyStorageSize * sizeof(int));
                valueSnapshot = snapshotBytes(hostValueView, valueStorageSize * sizeof(std::uint32_t));
                alpaka::onHost::memcpy(queue, keyStorage, hostKeyStorage);
                alpaka::onHost::memcpy(queue, valueStorage, hostValueStorage);
                {
                    alpaka::sort::internal::testing::ScopedPathOverride force{override_};
                    alpaka::sort::onHost::stableSortByKeyAll(queue, exec, deviceKeyView, deviceValueView);
                }
                alpaka::onHost::memcpy(queue, hostKeyStorage, keyStorage);
                alpaka::onHost::memcpy(queue, hostValueStorage, valueStorage);
                alpaka::onHost::wait(queue);
                auto order = stableOrderOfKeys(keyValues, std::less<int>{});
                auto keysNow = readLogical(hostKeyView);
                auto valuesNow = readLogical(hostValueView);
                for(std::size_t i = 0u; i < order.size(); ++i)
                {
                    CHECK(keysNow[i] == keyValues[order[i]]);
                    CHECK(valuesNow[i] == valueValues[order[i]]);
                }
                checkPaddingUntouched(hostKeyView, hostKeys.data(), keyStorageSize * sizeof(int), keySnapshot);
                checkPaddingUntouched(
                    hostValueView,
                    hostValues.data(),
                    valueStorageSize * sizeof(std::uint32_t),
                    valueSnapshot);
            }

            // Padded argsort: keys and indices keep their padding sentinels and keys are unchanged.
            constexpr std::uint32_t IndexSentinel = 0xFFFF'FFFFu;
            std::vector<std::uint32_t> hostIndices(keyStorageSize, IndexSentinel);
            auto hostIndexView = alpaka::makeView(
                hostDevice,
                hostIndices.data(),
                Vec2{rows, cols},
                Vec2{keyPitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});
            writeLogical(hostKeyView, keyValues);
            auto indexSnapshot = snapshotBytes(hostIndexView, keyStorageSize * sizeof(std::uint32_t));
            auto hostKeyStorage2 = alpaka::makeView(hostDevice, hostKeys.data(), Vec1{keyStorageSize});
            auto hostIndexStorage = alpaka::makeView(hostDevice, hostIndices.data(), Vec1{keyStorageSize});
            auto indexBuffer = allocCount<std::uint32_t>(device, keyStorageSize);
            auto deviceIndexView = alpaka::makeView(
                device,
                indexBuffer.data(),
                Vec2{rows, cols},
                Vec2{keyPitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});
            auto deviceIndexStorage = alpaka::makeView(device, indexBuffer.data(), Vec1{keyStorageSize});
            alpaka::onHost::memcpy(queue, keyStorage, hostKeyStorage2);
            alpaka::onHost::memcpy(queue, deviceIndexStorage, hostIndexStorage);
            alpaka::sort::onHost::argsortAll(queue, exec, deviceKeyView, deviceIndexView);
            alpaka::onHost::memcpy(queue, hostKeyStorage2, keyStorage);
            alpaka::onHost::memcpy(queue, hostIndexStorage, deviceIndexStorage);
            alpaka::onHost::wait(queue);
            CHECK(readLogical(hostKeyView) == keyValues);
            auto indicesLogical = readLogical(hostIndexView);
            std::vector<bool> seen(keyValues.size(), false);
            for(auto index : indicesLogical)
            {
                REQUIRE(index < keyValues.size());
                CHECK(!seen[index]);
                seen[index] = true;
            }
            checkPaddingUntouched(hostKeyView, hostKeys.data(), keyStorageSize * sizeof(int), keySnapshot);
            checkPaddingUntouched(
                hostIndexView,
                hostIndices.data(),
                keyStorageSize * sizeof(std::uint32_t),
                indexSnapshot);
        }
    }

    /** Backend that serves an alpaka default executor for the host API. */
    template<typename T_Exec>
    [[nodiscard]] constexpr auto defaultExecutorBackend()
    {
        using alpaka::sort::internal::testing::Backend;
        if constexpr(std::same_as<T_Exec, alpaka::exec::CpuSerial>)
            return Backend::stdSerial;
        else if constexpr(std::same_as<T_Exec, alpaka::exec::CpuOmpBlocks>)
            return Backend::thrustOmp;
        else if constexpr(std::same_as<T_Exec, alpaka::exec::CpuTbbBlocks>)
            return Backend::thrustTbb;
        else if constexpr(std::same_as<T_Exec, alpaka::exec::GpuCuda>)
            return Backend::thrustCuda;
        else if constexpr(std::same_as<T_Exec, alpaka::exec::GpuHip>)
            return Backend::rocThrust;
        else
            return Backend::oneDplDevice;
    }

    /** Whether the default executor has a sorting backend in this build. */
    template<typename T_Exec>
    [[nodiscard]] consteval bool defaultExecutorBackendBuilt()
    {
        if constexpr(std::same_as<T_Exec, alpaka::exec::CpuSerial>)
            return true;
        else if constexpr(std::same_as<T_Exec, alpaka::exec::CpuOmpBlocks>)
            return ALPAKAV_HAS_SORT_THRUST_OMP == 1;
        else if constexpr(std::same_as<T_Exec, alpaka::exec::CpuTbbBlocks>)
            return ALPAKAV_HAS_SORT_THRUST_TBB == 1;
        else
            return true;
    }

    /** CMake option that enables the sorting backend for the default executor. */
    template<typename T_Exec>
    [[nodiscard]] constexpr char const* defaultExecutorRequiredOption()
    {
        if constexpr(std::same_as<T_Exec, alpaka::exec::CpuOmpBlocks>)
            return "alpakaV_SORT_THRUST_OMP";
        else if constexpr(std::same_as<T_Exec, alpaka::exec::CpuTbbBlocks>)
            return "alpakaV_SORT_THRUST_TBB";
        else
            return "alpakaV_SORT";
    }

    /** Omitted executor and anyExecutor resolve through alpaka::onHost::defaultExecutor on one backend.
     *
     * The resolved default executor determines the expectation: a built backend must succeed and emit its own
     * record; an enabled default executor without a built sorting backend must reject with the actionable
     * std::invalid_argument naming the required CMake option and emit no record.
     */
    template<typename T_Device, typename T_Queue, typename T_Exec, typename T_CheckBackend>
    void runBackendOmittedAndAnyExecutor(
        T_Device const& device,
        T_Queue& queue,
        T_Exec const exec,
        T_CheckBackend&& checkBackend)
    {
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        using DefaultExec = std::decay_t<decltype(alpaka::onHost::defaultExecutor(queue.getDevice()))>;
        [[maybe_unused]] auto checkResolved = [&]() { checkBackend(defaultExecutorBackend<DefaultExec>()); };

        if constexpr(defaultExecutorBackendBuilt<DefaultExec>())
        {
            {
                std::vector<int> values{5, 2, 4, 1, 3};
                auto buffer = allocCount<int>(device, values.size());
                uploadValues(device, queue, buffer, values);
                auto view = alpaka::makeView(device, buffer.data(), Vec1{values.size()});
                alpaka::sort::onHost::sort(queue, view);
                alpaka::onHost::wait(queue);
                CHECK(readFromDevice(queue, device, buffer.data(), values.size()) == std::vector<int>{1, 2, 3, 4, 5});
                checkResolved();
            }
            {
                std::vector<int> keys{2, 1, 2, 1};
                std::vector<int> values{0, 1, 2, 3};
                auto keyBuffer = allocCount<int>(device, keys.size());
                auto valueBuffer = allocCount<int>(device, values.size());
                uploadValues(device, queue, keyBuffer, keys);
                uploadValues(device, queue, valueBuffer, values);
                auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{keys.size()});
                auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{values.size()});
                alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::anyExecutor, keyView, valueView);
                alpaka::onHost::wait(queue);
                CHECK(readFromDevice(queue, device, keyBuffer.data(), keys.size()) == std::vector<int>{1, 1, 2, 2});
                CHECK(
                    readFromDevice(queue, device, valueBuffer.data(), values.size()) == std::vector<int>{1, 3, 0, 2});
                checkResolved();
            }
            {
                std::vector<int> keys{40, 10, 30, 10};
                std::vector<std::uint32_t> indices(4u, 0u);
                auto keyBuffer = allocCount<int>(device, keys.size());
                auto indexBuffer = allocCount<std::uint32_t>(device, indices.size());
                uploadValues(device, queue, keyBuffer, keys);
                uploadValues(device, queue, indexBuffer, indices);
                auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{keys.size()});
                auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{indices.size()});
                alpaka::sort::onHost::stableArgsort(queue, keyView, indexView);
                alpaka::onHost::wait(queue);
                CHECK(
                    readFromDevice(queue, device, indexBuffer.data(), indices.size())
                    == std::vector<std::uint32_t>{1u, 3u, 2u, 0u});
                checkResolved();
            }
            {
                std::vector<int> values{9, 2, 7, 4, 8, 3};
                auto buffer = allocCount<int>(device, values.size());
                uploadValues(device, queue, buffer, values);
                auto view = alpaka::makeView(device, buffer.data(), Vec2{2u, 3u});
                alpaka::sort::onHost::sortAlong(queue, view, alpaka::sort::Axis<1>{});
                alpaka::onHost::wait(queue);
                CHECK(
                    readFromDevice(queue, device, buffer.data(), values.size()) == std::vector<int>{2, 7, 9, 3, 4, 8});
                checkResolved();
            }
        }
        else
        {
            // The alpaka default executor is enabled but its sorting backend was not built. Omitted and anyExecutor
            // resolution must not silently select another backend or allocate workspace; it must throw the
            // actionable diagnostic naming the required CMake option and emit no dispatch record.
            char const* const requiredOption = defaultExecutorRequiredOption<DefaultExec>();
            auto expectUnavailable = [&](auto&& call)
            {
                try
                {
                    call();
                    FAIL("expected omitted executor resolution to reject the missing sorting backend");
                }
                catch(std::invalid_argument const& error)
                {
                    CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring(requiredOption));
                }
            };

            {
                std::vector<int> values{5, 2, 4, 1, 3};
                auto buffer = allocCount<int>(device, values.size());
                uploadValues(device, queue, buffer, values);
                auto view = alpaka::makeView(device, buffer.data(), Vec1{values.size()});
                expectUnavailable([&]() { alpaka::sort::onHost::sort(queue, view); });
                expectUnavailable([&]() { alpaka::sort::onHost::sort(queue, alpaka::exec::anyExecutor, view); });
                alpaka::onHost::wait(queue);
                CHECK(readFromDevice(queue, device, buffer.data(), values.size()) == values);
            }
            {
                std::vector<int> keys{2, 1, 2, 1};
                std::vector<int> values{0, 1, 2, 3};
                auto keyBuffer = allocCount<int>(device, keys.size());
                auto valueBuffer = allocCount<int>(device, values.size());
                uploadValues(device, queue, keyBuffer, keys);
                uploadValues(device, queue, valueBuffer, values);
                auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{keys.size()});
                auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{values.size()});
                expectUnavailable([&]() { alpaka::sort::onHost::stableSortByKey(queue, keyView, valueView); });
                expectUnavailable(
                    [&]()
                    { alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::anyExecutor, keyView, valueView); });
                alpaka::onHost::wait(queue);
                CHECK(readFromDevice(queue, device, keyBuffer.data(), keys.size()) == keys);
                CHECK(readFromDevice(queue, device, valueBuffer.data(), values.size()) == values);
            }
            {
                std::vector<int> keys{40, 10, 30, 10};
                std::vector<std::uint32_t> indices(4u, 0u);
                auto keyBuffer = allocCount<int>(device, keys.size());
                auto indexBuffer = allocCount<std::uint32_t>(device, indices.size());
                uploadValues(device, queue, keyBuffer, keys);
                uploadValues(device, queue, indexBuffer, indices);
                auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{keys.size()});
                auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{indices.size()});
                expectUnavailable([&]() { alpaka::sort::onHost::stableArgsort(queue, keyView, indexView); });
                expectUnavailable(
                    [&]()
                    { alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::anyExecutor, keyView, indexView); });
                alpaka::onHost::wait(queue);
                CHECK(readFromDevice(queue, device, indexBuffer.data(), indices.size()) == indices);
            }
            {
                std::vector<int> values{9, 2, 7, 4, 8, 3};
                auto buffer = allocCount<int>(device, values.size());
                uploadValues(device, queue, buffer, values);
                auto view = alpaka::makeView(device, buffer.data(), Vec2{2u, 3u});
                expectUnavailable([&]() { alpaka::sort::onHost::sortAlong(queue, view, alpaka::sort::Axis<1>{}); });
                expectUnavailable(
                    [&]()
                    {
                        alpaka::sort::onHost::sortAlong(
                            queue,
                            alpaka::exec::anyExecutor,
                            view,
                            alpaka::sort::Axis<1>{});
                    });
                alpaka::onHost::wait(queue);
                CHECK(readFromDevice(queue, device, buffer.data(), values.size()) == values);
            }
        }
        (void) exec;
    }

    /** Queued fill/copy -> sort -> consumer copy with one final wait; host-visible where supported. */
    template<typename T_Device, typename T_Queue, typename T_Exec>
    void runBackendQueueOrdering(T_Device const& device, T_Queue& queue, T_Exec const exec)
    {
        using Api = std::remove_cvref_t<decltype(alpaka::getApi(device))>;
        constexpr bool hostVisible = !std::same_as<Api, alpaka::api::Hip>;
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        constexpr std::size_t count = 64u;
        std::vector<std::int32_t> source(count);
        for(std::size_t i = 0u; i < count; ++i)
            source[i] = static_cast<std::int32_t>((i * 37u) % 101u);

        auto hostDevice = alpaka::onHost::makeHostDevice();
        auto keyBuffer = allocHostVisible<std::int32_t>(device, count);
        auto outBuffer = allocHostVisible<std::int32_t>(device, count);
        auto sourceBuffer = allocHostVisible<std::int32_t>(device, count);
        auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{count});
        auto outView = alpaka::makeView(device, outBuffer.data(), Vec1{count});
        auto sourceView = alpaka::makeView(device, sourceBuffer.data(), Vec1{count});
        if constexpr(hostVisible)
        {
            for(std::size_t i = 0u; i < count; ++i)
                sourceBuffer.data()[i] = source[i];
        }
        else
        {
            uploadToDevice(queue, hostDevice, sourceBuffer, source);
        }

        alpaka::onHost::fill(queue, keyView, 0);
        alpaka::onHost::memcpy(queue, keyView, sourceView);
        alpaka::sort::onHost::sort(queue, exec, keyView);
        alpaka::onHost::memcpy(queue, outView, keyView);
        alpaka::onHost::wait(queue);

        auto expected = sortedCopy(source, std::less<std::int32_t>{});
        auto readHost = [&](auto& buffer)
        {
            using T = std::remove_cvref_t<decltype(*buffer.data())>;
            if constexpr(hostVisible)
            {
                std::vector<T> values(count);
                for(std::size_t i = 0u; i < count; ++i)
                    values[i] = buffer.data()[i];
                return values;
            }
            else
                return downloadFromDevice<T>(queue, hostDevice, buffer, count);
        };
        CHECK(readHost(outBuffer) == expected);
        CHECK(readHost(keyBuffer) == expected);

        // Key/value ordering on the same queue.
        std::vector<std::int32_t> duplicateKeys(count);
        std::vector<std::uint32_t> ids(count);
        for(std::size_t i = 0u; i < count; ++i)
        {
            duplicateKeys[i] = static_cast<std::int32_t>(i % 7u);
            ids[i] = static_cast<std::uint32_t>(i);
        }
        auto keyBuffer2 = allocHostVisible<std::int32_t>(device, count);
        auto valueBuffer = allocHostVisible<std::uint32_t>(device, count);
        auto keyView2 = alpaka::makeView(device, keyBuffer2.data(), Vec1{count});
        auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{count});
        auto duplicateKeyView = alpaka::makeView(hostDevice, duplicateKeys.data(), Vec1{count});
        auto idView = alpaka::makeView(hostDevice, ids.data(), Vec1{count});
        alpaka::onHost::fill(queue, keyView2, 0);
        alpaka::onHost::fill(queue, valueView, 0u);
        alpaka::onHost::memcpy(queue, keyView2, duplicateKeyView);
        alpaka::onHost::memcpy(queue, valueView, idView);
        alpaka::sort::onHost::stableSortByKey(queue, exec, keyView2, valueView);
        alpaka::onHost::memcpy(queue, outView, keyView2);
        alpaka::onHost::wait(queue);

        auto expectedDuplicateKeys = sortedCopy(duplicateKeys, std::less<std::int32_t>{});
        CHECK(readHost(keyBuffer2) == expectedDuplicateKeys);
        auto const outValues = readHost(outBuffer);
        auto const valueValues = readHost(valueBuffer);
        for(std::size_t i = 0u; i < count; ++i)
        {
            if(i > 0u)
                CHECK(outValues[i - 1u] <= outValues[i]);
            std::uint32_t const id = valueValues[i];
            REQUIRE(id < count);
            CHECK(outValues[i] == static_cast<std::int32_t>(id % 7u));
        }
        // Stable pairing: equal keys keep increasing ids within each key group.
        for(std::size_t i = 1u; i < count; ++i)
        {
            if(outValues[i - 1u] == outValues[i])
                CHECK(valueValues[i - 1u] < valueValues[i]);
        }
    }
} // namespace alpakaVendor::test::sort
