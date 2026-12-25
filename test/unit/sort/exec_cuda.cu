/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/sort/internal/testing.hpp>

#include <algorithm>
#include <alpakaTest/sortBackendMatrix.hpp>
#include <alpakaTest/sortDeviceGate.hpp>
#include <alpakaTest/sortHelpers.hpp>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if !defined(ALPAKA_LANG_CUDA) || !ALPAKA_LANG_CUDA
#    error "exec_cuda.cu must only be compiled by a CUDA compiler."
#endif
#if !defined(ALPAKAV_SORT_THRUST_CUDA) || !ALPAKAV_SORT_THRUST_CUDA
#    error "exec_cuda.cu must only be compiled when alpakaV_SORT_THRUST_CUDA is enabled."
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

    template<typename T_Key, typename T_Index>
    void checkArgsortResult(
        std::vector<T_Key> const& keys,
        std::vector<T_Index> const& indices,
        std::vector<T_Key> const& originalKeys,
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
                CHECK(!std::less<T_Key>{}(keys[index], keys[static_cast<std::size_t>(indices[i - 1u])]));
        }
        if(stable)
        {
            auto order = stableOrderOfKeys(originalKeys, std::less<T_Key>{});
            for(std::size_t i = 0u; i < count; ++i)
                CHECK(static_cast<std::size_t>(indices[i]) == order[i]);
        }
    }

    template<typename T_Queue, typename T_HostDevice, typename T_Device, typename T_Key>
    void runArgsortCase(
        T_Device const& device,
        T_Queue& queue,
        T_HostDevice const& hostDevice,
        std::vector<T_Key> const& keys,
        bool stable)
    {
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        std::vector<std::uint32_t> indices(keys.size(), 0u);
        auto keyBuffer = alpaka::onHost::alloc<T_Key>(device, Vec1{keys.size()});
        auto indexBuffer = alpaka::onHost::alloc<std::uint32_t>(device, Vec1{indices.size()});
        uploadToDevice(queue, hostDevice, keyBuffer, keys);
        uploadToDevice(queue, hostDevice, indexBuffer, indices);
        auto keyView = alpaka::makeView(keyBuffer);
        auto indexView = alpaka::makeView(indexBuffer);
        if(stable)
            alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::gpuCuda, keyView, indexView);
        else
            alpaka::sort::onHost::argsort(queue, alpaka::exec::gpuCuda, keyView, indexView);
        auto keysNow = downloadFromDevice<T_Key>(queue, hostDevice, keyBuffer, keys.size());
        auto indicesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indices.size());
        checkArgsortResult(keysNow, indicesNow, keys, stable);
    }

    template<typename T_Device, typename T_Queue, typename T_HostDevice>
    void runCoreFamilies(T_Device const& device, T_Queue& queue, T_HostDevice const& hostDevice, Recorder& recorder)
    {
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        using Vec2 = alpaka::Vec<std::size_t, 2u>;

        auto lastRecord = [&]() -> alpaka::sort::internal::testing::DispatchRecord const&
        {
            REQUIRE(!recorder.records.empty());
            return recorder.records.back();
        };
        auto checkRecord = [&](alpaka::sort::internal::testing::Family family)
        {
            auto const& record = lastRecord();
            CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustCuda);
            CHECK(record.executor == "GpuCuda");
            CHECK(record.api == "Cuda");
            CHECK(record.family == family);
        };

        // sort / stableSort with Less, Greater and a custom comparator.
        {
            auto buffer = alpaka::onHost::alloc<int>(device, Vec1{4u});
            auto view = alpaka::makeView(buffer);
            uploadToDevice(queue, hostDevice, buffer, std::vector<int>{4, 1, 3, 2});
            alpaka::sort::onHost::sort(queue, alpaka::exec::gpuCuda, view);
            auto values = downloadFromDevice<int>(queue, hostDevice, buffer, 4u);
            checkRecord(alpaka::sort::internal::testing::Family::sort);
            CHECK(lastRecord().path == alpaka::sort::internal::testing::Path::contiguousPointer);
            CHECK((values == std::vector<int>{1, 2, 3, 4}));

            uploadToDevice(queue, hostDevice, buffer, std::vector<int>{4, 1, 3, 2});
            alpaka::sort::onHost::sort(queue, alpaka::exec::gpuCuda, view, alpaka::sort::Greater{});
            values = downloadFromDevice<int>(queue, hostDevice, buffer, 4u);
            CHECK((values == std::vector<int>{4, 3, 2, 1}));

            uploadToDevice(queue, hostDevice, buffer, std::vector<int>{4, 1, 3, 2});
            alpaka::sort::onHost::stableSort(queue, alpaka::exec::gpuCuda, view, BucketOrderLess{});
            values = downloadFromDevice<int>(queue, hostDevice, buffer, 4u);
            checkRecord(alpaka::sort::internal::testing::Family::stableSort);
            CHECK(values == sortedCopy(std::vector<int>{4, 1, 3, 2}, BucketOrderLess{}));
        }

        // sortByKey / stableSortByKey preserve pairing and stability.
        {
            std::vector<int> keys{2, 1, 2, 1, 3};
            std::vector<std::uint32_t> values{0u, 1u, 2u, 3u, 4u};
            auto keyBuffer = alpaka::onHost::alloc<int>(device, Vec1{keys.size()});
            auto valueBuffer = alpaka::onHost::alloc<std::uint32_t>(device, Vec1{values.size()});
            auto keyView = alpaka::makeView(keyBuffer);
            auto valueView = alpaka::makeView(valueBuffer);
            uploadToDevice(queue, hostDevice, keyBuffer, keys);
            uploadToDevice(queue, hostDevice, valueBuffer, values);
            alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::gpuCuda, keyView, valueView);
            auto keysNow = downloadFromDevice<int>(queue, hostDevice, keyBuffer, keys.size());
            auto valuesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, valueBuffer, values.size());
            checkRecord(alpaka::sort::internal::testing::Family::stableSortByKey);
            CHECK((keysNow == std::vector<int>{1, 1, 2, 2, 3}));
            CHECK((valuesNow == std::vector<std::uint32_t>{1u, 3u, 0u, 2u, 4u}));

            uploadToDevice(queue, hostDevice, keyBuffer, keys);
            uploadToDevice(queue, hostDevice, valueBuffer, values);
            alpaka::sort::onHost::sortByKey(queue, alpaka::exec::gpuCuda, keyView, valueView);
            keysNow = downloadFromDevice<int>(queue, hostDevice, keyBuffer, keys.size());
            valuesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, valueBuffer, values.size());
            checkRecord(alpaka::sort::internal::testing::Family::sortByKey);
            std::vector<bool> seen(5u, false);
            for(std::size_t i = 0u; i < 5u; ++i)
            {
                REQUIRE(valuesNow[i] < 5u);
                CHECK(!seen[valuesNow[i]]);
                seen[valuesNow[i]] = true;
                CHECK(keysNow[i] == keys[valuesNow[i]]);
            }
        }

        // argsort / stableArgsort keep keys unchanged and emit valid indices.
        {
            std::vector<int> keys{40, 10, 30, 10};
            runArgsortCase(device, queue, hostDevice, keys, false);
            checkRecord(alpaka::sort::internal::testing::Family::argsort);
            runArgsortCase(device, queue, hostDevice, keys, true);
            checkRecord(alpaka::sort::internal::testing::Family::stableArgsort);
        }

        // Along scope for all six families (contiguous rows and strided columns).
        {
            std::vector<int> matrix{9, 2, 7, 4, 8, 3};
            auto buffer = alpaka::onHost::alloc<int>(device, Vec1{matrix.size()});
            auto matrixView = alpaka::makeView(device, buffer.data(), Vec2{2u, 3u});
            uploadToDevice(queue, hostDevice, buffer, matrix);
            alpaka::sort::onHost::sortAlong(queue, alpaka::exec::gpuCuda, matrixView, alpaka::sort::Axis<1>{});
            auto matrixNow = downloadFromDevice<int>(queue, hostDevice, buffer, matrix.size());
            checkRecord(alpaka::sort::internal::testing::Family::sort);
            CHECK(lastRecord().along);
            CHECK(lastRecord().axis == 1u);
            CHECK(lastRecord().path == alpaka::sort::internal::testing::Path::sliceLoopContiguous);
            CHECK((matrixNow == std::vector<int>{2, 7, 9, 3, 4, 8}));

            // A 2D view over the same contiguous storage exercises the strided-column adapter.
            uploadToDevice(queue, hostDevice, buffer, matrix);
            alpaka::sort::onHost::sortAlong(queue, alpaka::exec::gpuCuda, matrixView, alpaka::sort::Axis<0>{});
            matrixNow = downloadFromDevice<int>(queue, hostDevice, buffer, matrix.size());
            checkRecord(alpaka::sort::internal::testing::Family::sort);
            CHECK(lastRecord().axis == 0u);
            CHECK(lastRecord().path == alpaka::sort::internal::testing::Path::sliceLoopAdapter);
            CHECK((matrixNow == std::vector<int>{4, 2, 3, 9, 8, 7}));

            std::vector<std::uint32_t> ids{0u, 1u, 2u, 3u, 4u, 5u};
            auto valueBuffer = alpaka::onHost::alloc<std::uint32_t>(device, Vec1{ids.size()});
            uploadToDevice(queue, hostDevice, buffer, matrix);
            uploadToDevice(queue, hostDevice, valueBuffer, ids);
            auto keyView = alpaka::makeView(device, buffer.data(), Vec2{2u, 3u});
            auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec2{2u, 3u});
            alpaka::sort::onHost::stableSortByKeyAlong(
                queue,
                alpaka::exec::gpuCuda,
                keyView,
                valueView,
                alpaka::sort::Axis<1>{});
            matrixNow = downloadFromDevice<int>(queue, hostDevice, buffer, matrix.size());
            auto idsNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, valueBuffer, ids.size());
            checkRecord(alpaka::sort::internal::testing::Family::stableSortByKey);
            CHECK((matrixNow == std::vector<int>{2, 7, 9, 3, 4, 8}));
            CHECK((idsNow == std::vector<std::uint32_t>{1u, 2u, 0u, 5u, 3u, 4u}));
        }
    }
} // namespace

TEST_CASE(
    "sort explicit gpuCuda selects the Thrust CUDA backend for all families",
    "[unit][sort][sort-cuda][sort-layout]")
{
    using namespace alpaka::sort::internal;
    static_assert(BackendTraits<ThrustCudaBackendTag>::supportsCustomIterators);
    static_assert(BackendTraits<ThrustCudaBackendTag>::supportsZipIterators);
    static_assert(BackendTraits<ThrustCudaBackendTag>::supportsDeviceAccessibleZip);
    static_assert(BackendTraits<ThrustCudaBackendTag>::supportsArgsortPermutationIterator);
    static_assert(BackendTraits<ThrustCudaBackendTag>::supportsStableSort);
    static_assert(BackendTraits<ThrustCudaBackendTag>::fp64Support == Fp64Support::always);

    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    auto hostDevice = alpaka::onHost::makeHostDevice();

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

    runCoreFamilies(device, queue, hostDevice, recorder);
}

TEST_CASE("sort gpuCuda layouts padding paths sizes and double", "[unit][sort][sort-cuda][sort-layout]")
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    auto hostDevice = alpaka::onHost::makeHostDevice();

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

    // Padded whole view: automatic adapter path and forced packing path preserve padding.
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
        std::vector<int> const expected = sortedCopy(originalValues, std::less<int>{});
        auto snapshot = snapshotBytes(hostPadded, storageSize * sizeof(int));

        auto deviceBuffer = alpaka::onHost::alloc<int>(device, Vec1{storageSize});
        auto deviceStorageView = alpaka::makeView(deviceBuffer);
        auto hostStorageView = alpaka::makeView(hostDevice, hostStorage.data(), Vec1{storageSize});
        alpaka::onHost::memcpy(queue, deviceStorageView, hostStorageView);
        auto devicePadded = alpaka::makeView(
            device,
            deviceBuffer.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});

        alpaka::sort::onHost::sortAll(queue, alpaka::exec::gpuCuda, devicePadded);
        alpaka::onHost::memcpy(queue, hostStorageView, deviceStorageView);
        alpaka::onHost::wait(queue);
        REQUIRE(recorder.records.size() == 1u);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::adapter);
        CHECK(!recorder.records.back().keysContiguous);
        CHECK(readLogical(hostPadded) == expected);
        checkPaddingUntouched(hostPadded, hostStorage.data(), storageSize * sizeof(int), snapshot);

        // Restore input and exercise the forced packing path.
        writeLogical(hostPadded, originalValues);
        snapshot = snapshotBytes(hostPadded, storageSize * sizeof(int));
        alpaka::onHost::memcpy(queue, deviceStorageView, hostStorageView);
        {
            alpaka::sort::internal::testing::ScopedPathOverride override{
                alpaka::sort::internal::testing::PathOverride::forcePacking};
            alpaka::sort::onHost::sortAll(queue, alpaka::exec::gpuCuda, devicePadded);
        }
        alpaka::onHost::memcpy(queue, hostStorageView, deviceStorageView);
        alpaka::onHost::wait(queue);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::packed);
        CHECK(readLogical(hostPadded) == expected);
        checkPaddingUntouched(hostPadded, hostStorage.data(), storageSize * sizeof(int), snapshot);
    }

    // Many sizes and types, including double (fp64 always on the CUDA backend).
    {
        auto buffer = alpaka::onHost::alloc<double>(device, Vec1{257u});
        auto view = alpaka::makeView(buffer);
        std::vector<double> values(257u);
        for(std::size_t i = 0u; i < values.size(); ++i)
            values[i] = static_cast<double>((i * 131u) % 257u) - 100.5;
        uploadToDevice(queue, hostDevice, buffer, values);
        alpaka::sort::onHost::sort(queue, alpaka::exec::gpuCuda, view);
        auto sorted = downloadFromDevice<double>(queue, hostDevice, buffer, values.size());
        auto expected = sortedCopy(values, std::less<double>{});
        CHECK(sorted == expected);
    }

    // Argsort of a matrix column exercises the indirect and packed argsort paths.
    {
        constexpr std::size_t rows = 4u;
        constexpr std::size_t cols = 3u;
        constexpr std::size_t rowPitch = 5u;
        constexpr std::size_t storageSize = rows * rowPitch;
        std::vector<int> hostKeys(storageSize, 999);
        std::vector<std::uint32_t> hostIndices(storageSize, 777u);
        auto hostKeyView = alpaka::makeView(
            hostDevice,
            hostKeys.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto hostIndexView = alpaka::makeView(
            hostDevice,
            hostIndices.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});
        writeLogical(hostKeyView, std::vector<int>{9, 2, 7, 4, 8, 3, 6, 5, 1, 0, 11, 10});
        auto keySnapshot = snapshotBytes(hostKeyView, storageSize * sizeof(int));
        auto indexSnapshot = snapshotBytes(hostIndexView, storageSize * sizeof(std::uint32_t));

        auto deviceKeys = alpaka::onHost::alloc<int>(device, Vec1{storageSize});
        auto deviceIndices = alpaka::onHost::alloc<std::uint32_t>(device, Vec1{storageSize});
        auto deviceKeyStorage = alpaka::makeView(deviceKeys);
        auto deviceIndexStorage = alpaka::makeView(deviceIndices);
        auto hostKeyStorage = alpaka::makeView(hostDevice, hostKeys.data(), Vec1{storageSize});
        auto hostIndexStorage = alpaka::makeView(hostDevice, hostIndices.data(), Vec1{storageSize});
        alpaka::onHost::memcpy(queue, deviceKeyStorage, hostKeyStorage);
        alpaka::onHost::memcpy(queue, deviceIndexStorage, hostIndexStorage);
        auto deviceKeyView
            = alpaka::makeView(device, deviceKeys.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto deviceIndexView = alpaka::makeView(
            device,
            deviceIndices.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});

        alpaka::sort::onHost::argsortAlong(
            queue,
            alpaka::exec::gpuCuda,
            deviceKeyView,
            deviceIndexView,
            alpaka::sort::Axis<0>{});
        alpaka::onHost::memcpy(queue, hostKeyStorage, deviceKeyStorage);
        alpaka::onHost::memcpy(queue, hostIndexStorage, deviceIndexStorage);
        alpaka::onHost::wait(queue);
        CHECK(recorder.records.back().path == alpaka::sort::internal::testing::Path::argsortIndirect);
        CHECK((
            readLogical(hostIndexView) == std::vector<std::uint32_t>{3u, 0u, 2u, 1u, 2u, 1u, 2u, 1u, 0u, 0u, 3u, 3u}));
        checkSameBytes(snapshotBytes(hostKeyView, storageSize * sizeof(int)), keySnapshot);
        checkPaddingUntouched(hostKeyView, hostKeys.data(), storageSize * sizeof(int), keySnapshot);
        checkPaddingUntouched(hostIndexView, hostIndices.data(), storageSize * sizeof(std::uint32_t), indexSnapshot);
    }
}

TEST_CASE("sort gpuCuda rejects host view API mismatch", "[unit][sort][sort-cuda]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    auto hostDevice = alpaka::onHost::makeHostDevice();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;

    std::vector<int> values{3, 1, 2};
    auto hostView = alpaka::makeView(hostDevice, values.data(), Vec1{values.size()});
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sort(queue, alpaka::exec::gpuCuda, hostView),
        std::invalid_argument);
    CHECK((values == std::vector<int>{3, 1, 2}));
}

TEST_CASE("sort mixed gpuCuda and cpuOmpBlocks in one executable", "[unit][sort][sort-cuda][sort-omp]")
{
#if ALPAKAV_HAS_SORT_THRUST_OMP
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto cudaDevice = selector.makeDevice(0);
    auto cudaQueue = cudaDevice.makeQueue();
    auto hostDevice = alpaka::onHost::makeHostDevice();
    auto hostQueue = hostDevice.makeQueue();

    Recorder recorder;
    Recorder::active() = &recorder;
    alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};

    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    // Host OMP path in the same binary.
    {
        std::vector<int> values{4, 1, 3, 2};
        auto view = alpaka::makeView(hostDevice, values.data(), Vec1{values.size()});
        alpaka::sort::onHost::sort(hostQueue, alpaka::exec::cpuOmpBlocks, view);
        alpaka::onHost::wait(hostQueue);
        REQUIRE(!recorder.records.empty());
        CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::thrustOmp);
        CHECK((values == std::vector<int>{1, 2, 3, 4}));
    }
    // Host serial path selects STD, never a vendor backend.
    {
        std::vector<int> values{4, 1, 3, 2};
        auto view = alpaka::makeView(hostDevice, values.data(), Vec1{values.size()});
        alpaka::sort::onHost::sort(hostQueue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(hostQueue);
        CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::stdSerial);
        CHECK((values == std::vector<int>{1, 2, 3, 4}));
    }
    // CUDA device path in the same executable.
    {
        auto buffer = alpaka::onHost::alloc<int>(cudaDevice, Vec1{4u});
        auto view = alpaka::makeView(buffer);
        uploadToDevice(cudaQueue, hostDevice, buffer, std::vector<int>{4, 1, 3, 2});
        alpaka::sort::onHost::sort(cudaQueue, alpaka::exec::gpuCuda, view);
        auto values = downloadFromDevice<int>(cudaQueue, hostDevice, buffer, 4u);
        CHECK(recorder.records.back().backend == alpaka::sort::internal::testing::Backend::thrustCuda);
        CHECK((values == std::vector<int>{1, 2, 3, 4}));
    }
#else
    SKIP("mixed CUDA+OMP test requires ALPAKAV_HAS_SORT_THRUST_OMP");
#endif
}


TEST_CASE("sort gpuCuda backend matrix sizes and distributions", "[unit][sort][sort-cuda]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendMatrixSizesAndDistributions(device, queue, alpaka::exec::gpuCuda);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustCuda);
    Recorder::active() = nullptr;
}

TEST_CASE("sort gpuCuda backend matrix types and comparators", "[unit][sort][sort-cuda]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendMatrixTypesAndComparators(device, queue, alpaka::exec::gpuCuda, true);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustCuda);
    Recorder::active() = nullptr;
}

TEST_CASE(
    "sort gpuCuda backend matrix along layouts and pitches",
    "[unit][sort][sort-cuda][sort-layout]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendMatrixAlongAndLayouts(device, queue, alpaka::exec::gpuCuda, true, true);
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustCuda);
    Recorder::active() = nullptr;
}

TEST_CASE("sort gpuCuda omitted executor and anyExecutor resolution", "[unit][sort][sort-cuda]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        runBackendOmittedAndAnyExecutor(
            device,
            queue,
            alpaka::exec::gpuCuda,
            [&](auto expectedBackend)
            {
                REQUIRE(!recorder.records.empty());
                CHECK(recorder.records.back().backend == expectedBackend);
            });
    }
    REQUIRE(!recorder.records.empty());
    for(auto const& record : recorder.records)
        CHECK(record.backend == alpaka::sort::internal::testing::Backend::thrustCuda);
    Recorder::active() = nullptr;
}

TEST_CASE("sort gpuCuda comparator lifetime and signed zero stability", "[unit][sort][sort-cuda]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto device = selector.makeDevice(0);
    auto nonBlocking = device.makeQueue();
    runBackendComparatorLifetimeAndSignedZero(device, nonBlocking, alpaka::exec::gpuCuda);
}

TEST_CASE("sort gpuCuda queued fill copy sort consumer ordering", "[unit][sort][sort-cuda][sort-queue]")
{
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    requireDeviceOrSkip(selector, "ALPAKAV_SORT_REQUIRE_CUDA", "CUDA device");
    auto device = selector.makeDevice(0);
    auto nonBlocking = device.makeQueue();
    runBackendQueueOrdering(device, nonBlocking, alpaka::exec::gpuCuda);
    auto blocking = device.makeQueue(alpaka::queueKind::blocking);
    runBackendQueueOrdering(device, blocking, alpaka::exec::gpuCuda);
}
