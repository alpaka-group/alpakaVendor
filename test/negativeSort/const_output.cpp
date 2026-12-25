/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    int const* ptr = nullptr;
    auto view = alpaka::makeView(device, ptr, alpaka::Vec<std::size_t, 1u>{2u});
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
    return 0;
}
