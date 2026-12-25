/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <iostream>
#include <optional>
#include <vector>

#if !defined(ALPAKAV_SORT) || !ALPAKAV_SORT
#    error "The installed alpakaVendor target must export ALPAKAV_SORT=1."
#endif
#if !defined(ALPAKAV_SORT_THRUST_CUDA) || !ALPAKAV_SORT_THRUST_CUDA
#    error "The installed alpakaVendor target must export ALPAKAV_SORT_THRUST_CUDA=1."
#endif
static_assert(ALPAKAV_HAS_SORT_THRUST_CUDA == 1, "The CUDA Thrust sorting headers must be available.");

int main()
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    auto hostDevice = alpaka::onHost::makeHostDevice();
    auto hostQueue = hostDevice.makeQueue();

    {
        std::array<int, 6> storage{9, 2, 7, 4, 8, 3};
        auto view = alpaka::makeView(hostDevice, storage.data(), Vec1{storage.size()});
        alpaka::sort::onHost::sort(hostQueue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(hostQueue);
        if(!std::is_sorted(storage.begin(), storage.end()))
        {
            std::cerr << "sort_consumer: serial sort failed\n";
            return 1;
        }
        std::cout << "sort_consumer: serial=ok\n";
    }

#if defined(ALPAKAV_SORT_THRUST_OMP) && ALPAKAV_SORT_THRUST_OMP
    {
        std::array<int, 6> storage{9, 2, 7, 4, 8, 3};
        auto view = alpaka::makeView(hostDevice, storage.data(), Vec1{storage.size()});
        alpaka::sort::onHost::sort(hostQueue, alpaka::exec::cpuOmpBlocks, view);
        alpaka::onHost::wait(hostQueue);
        if(!std::is_sorted(storage.begin(), storage.end()))
        {
            std::cerr << "sort_consumer: OpenMP Thrust sort failed\n";
            return 1;
        }
        std::cout << "sort_consumer: omp=ok\n";
    }
#endif

    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu);
    if(!selector.isAvailable())
    {
        std::cerr << "sort_consumer: no CUDA device available\n";
        return 2;
    }
    std::optional<decltype(selector.makeDevice(0))> cudaDeviceStorage;
    try
    {
        cudaDeviceStorage.emplace(selector.makeDevice(0));
    }
    catch(std::exception const& e)
    {
        std::cerr << "sort_consumer: CUDA device is not usable: " << e.what() << '\n';
        return 2;
    }
    auto& cudaDevice = *cudaDeviceStorage;
    auto cudaQueue = cudaDevice.makeQueue();
    std::vector<int> source{9, 2, 7, 4, 8, 3};
    auto hostView = alpaka::makeView(hostDevice, source.data(), Vec1{source.size()});
    auto deviceBuffer = alpaka::onHost::alloc<int>(cudaDevice, Vec1{source.size()});
    auto deviceView = alpaka::makeView(deviceBuffer);
    alpaka::onHost::memcpy(cudaQueue, deviceView, hostView);
    alpaka::sort::onHost::sort(cudaQueue, alpaka::exec::gpuCuda, deviceView);
    alpaka::onHost::memcpy(cudaQueue, hostView, deviceView);
    alpaka::onHost::wait(cudaQueue);
    if(!std::is_sorted(source.begin(), source.end()))
    {
        std::cerr << "sort_consumer: CUDA Thrust sort failed\n";
        return 1;
    }
    std::cout << "sort_consumer: cuda=ok\n";
    return 0;
}
