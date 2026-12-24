/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <vector>

#if !defined(ALPAKAV_SORT) || !ALPAKAV_SORT
#    error "The installed alpakaVendor target must export ALPAKAV_SORT=1."
#endif

namespace
{
    template<std::size_t T_Size>
    bool checkSortedHost(std::array<int, T_Size> const& values)
    {
        return std::is_sorted(values.begin(), values.end());
    }
} // namespace

int main()
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();

    // Serial STD backend: the mandatory baseline that must work in every configuration.
    {
        std::array<int, 6> storage{9, 2, 7, 4, 8, 3};
        auto view = alpaka::makeView(device, storage.data(), Vec1{storage.size()});
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view);
        alpaka::onHost::wait(queue);
        if(!checkSortedHost(storage))
        {
            std::cerr << "sort_consumer: serial sort failed\n";
            return 1;
        }
        std::cout << "sort_consumer: serial=ok\n";
    }

#if defined(ALPAKAV_SORT_THRUST_OMP) && ALPAKAV_SORT_THRUST_OMP
    {
        std::array<int, 6> storage{9, 2, 7, 4, 8, 3};
        auto view = alpaka::makeView(device, storage.data(), Vec1{storage.size()});
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuOmpBlocks, view);
        alpaka::onHost::wait(queue);
        if(!checkSortedHost(storage))
        {
            std::cerr << "sort_consumer: OpenMP Thrust sort failed\n";
            return 1;
        }
        std::cout << "sort_consumer: omp=ok\n";
    }
#endif

#if defined(ALPAKAV_SORT_THRUST_TBB) && ALPAKAV_SORT_THRUST_TBB
    {
        std::array<int, 6> storage{9, 2, 7, 4, 8, 3};
        auto view = alpaka::makeView(device, storage.data(), Vec1{storage.size()});
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuTbbBlocks, view);
        alpaka::onHost::wait(queue);
        if(!checkSortedHost(storage))
        {
            std::cerr << "sort_consumer: TBB Thrust sort failed\n";
            return 1;
        }
        std::cout << "sort_consumer: tbb=ok\n";
    }
#endif

#if defined(ALPAKAV_SORT_ONEDPL) && ALPAKAV_SORT_ONEDPL && defined(ALPAKA_LANG_ONEAPI) && ALPAKA_LANG_ONEAPI
    {
        auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
        if(!selector.isAvailable())
        {
            std::cerr << "sort_consumer: no OneApi CPU device available\n";
            return 2;
        }
        auto oneApiDevice = selector.makeDevice(0);
        auto oneApiQueue = oneApiDevice.makeQueue();
        std::vector<int> source{9, 2, 7, 4, 8, 3};
        auto hostView = alpaka::makeView(device, source.data(), Vec1{source.size()});
        auto deviceBuffer = alpaka::onHost::alloc<int>(oneApiDevice, Vec1{source.size()});
        auto deviceView = alpaka::makeView(deviceBuffer);
        alpaka::onHost::memcpy(oneApiQueue, deviceView, hostView);
        alpaka::sort::onHost::sort(oneApiQueue, alpaka::exec::oneApi, deviceView);
        alpaka::onHost::memcpy(oneApiQueue, hostView, deviceView);
        alpaka::onHost::wait(oneApiQueue);
        if(!std::is_sorted(source.begin(), source.end()))
        {
            std::cerr << "sort_consumer: OneApi CPU sort failed\n";
            return 1;
        }
        std::cout << "sort_consumer: oneapi-cpu=ok\n";
    }
#endif

    return 0;
}
