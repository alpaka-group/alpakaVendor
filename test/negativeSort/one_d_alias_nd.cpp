/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::array<int, 4> values{4, 3, 2, 1};
    auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 2u>{2u, 2u});
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view);
    return 0;
}
