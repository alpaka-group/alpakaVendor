/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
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

    // The consumer harness configures alpaka_DEP_OMP=OFF for the TBB backend so the omitted default executor
    // resolves to CpuTbbBlocks.
    {
        using DefaultExec = std::decay_t<decltype(alpaka::onHost::defaultExecutor(queue.getDevice()))>;
        if constexpr(std::same_as<DefaultExec, alpaka::exec::CpuTbbBlocks>)
        {
            std::array<int, 6> storage{9, 2, 7, 4, 8, 3};
            auto view = alpaka::makeView(device, storage.data(), Vec1{storage.size()});
            alpaka::sort::onHost::sort(queue, view);
            alpaka::onHost::wait(queue);
            if(!checkSortedHost(storage))
            {
                std::cerr << "sort_consumer: omitted-executor TBB sort failed\n";
                return 1;
            }
            std::cout << "sort_consumer: tbb-omitted=ok\n";
        }
        else
        {
            // Without the CpuTbbBlocks default the omitted call must reject with an actionable diagnostic
            // instead of silently selecting an executor without a built sorting backend.
            std::array<int, 6> storage{9, 2, 7, 4, 8, 3};
            auto view = alpaka::makeView(device, storage.data(), Vec1{storage.size()});
            bool rejected = false;
            try
            {
                alpaka::sort::onHost::sort(queue, view);
            }
            catch(std::invalid_argument const& error)
            {
                rejected = true;
                std::string const message{error.what()};
                if(message.find("alpakaV_SORT_THRUST_TBB") == std::string::npos
                   && message.find("alpakaV_SORT_THRUST_OMP") == std::string::npos)
                {
                    std::cerr << "sort_consumer: unexpected omitted-executor diagnostic: " << message << '\n';
                    return 1;
                }
            }
            if(!rejected)
            {
                std::cerr << "sort_consumer: omitted executor unexpectedly succeeded without a built TBB default\n";
                return 1;
            }
            std::cout << "sort_consumer: tbb-omitted-actionable-reject=ok\n";
        }
    }
#endif

#if defined(ALPAKAV_SORT_ONEDPL) && ALPAKAV_SORT_ONEDPL && defined(ALPAKA_LANG_ONEAPI) && ALPAKA_LANG_ONEAPI
    {
        // Accept whichever oneAPI device the environment selector exposes: prefer CPU (opencl:cpu/default), fall
        // back to an Intel GPU when ONEAPI_DEVICE_SELECTOR=level_zero:gpu hides the CPU device.
        auto cpuSelector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
        auto gpuSelector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::intelGpu);
        auto runOneApi = [&](auto& oneApiDevice, char const* kindName) -> bool
        {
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
                std::cerr << "sort_consumer: OneApi " << kindName << " sort failed\n";
                return false;
            }
            std::cout << "sort_consumer: oneapi-" << kindName << "=ok\n";
            return true;
        };
        if(cpuSelector.isAvailable())
        {
            std::optional<decltype(cpuSelector.makeDevice(0))> oneApiDeviceStorage;
            try
            {
                oneApiDeviceStorage.emplace(cpuSelector.makeDevice(0));
            }
            catch(std::exception const& e)
            {
                std::cerr << "sort_consumer: OneApi CPU device is not usable: " << e.what() << '\n';
                return 2;
            }
            auto& oneApiDevice = *oneApiDeviceStorage;
            if(!runOneApi(oneApiDevice, "cpu"))
                return 1;
        }
        else if(gpuSelector.isAvailable())
        {
            std::optional<decltype(gpuSelector.makeDevice(0))> oneApiDeviceStorage;
            try
            {
                oneApiDeviceStorage.emplace(gpuSelector.makeDevice(0));
            }
            catch(std::exception const& e)
            {
                std::cerr << "sort_consumer: OneApi Intel GPU device is not usable: " << e.what() << '\n';
                return 2;
            }
            auto& oneApiDevice = *oneApiDeviceStorage;
            if(!runOneApi(oneApiDevice, "gpu"))
                return 1;
        }
        else
        {
            std::cerr << "sort_consumer: no OneApi CPU or Intel GPU device available\n";
            return 2;
        }
    }
#endif

    return 0;
}
