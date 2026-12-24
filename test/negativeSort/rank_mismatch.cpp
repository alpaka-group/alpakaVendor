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
    std::array<int, 4> keys{4, 3, 2, 1};
    std::array<int, 4> values{0, 1, 2, 3};
    auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{4u});
    auto valueView = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 2u>{2u, 2u});
    alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keyView, valueView);
    return 0;
}
