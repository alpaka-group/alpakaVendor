/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>

struct BadComparator
{
    bool operator()(int, int, int) const
    {
        return false;
    }
};

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::array<int, 2> values{2, 1};
    auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{2u});
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view, BadComparator{});
    return 0;
}
