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
    std::array<int, 2> keys{2, 1};
    std::array<int, 2> const values{0, 1};
    auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{2u});
    auto valueView = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{2u});
    alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keyView, valueView);
    return 0;
}
