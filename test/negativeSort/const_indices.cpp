/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>
#include <cstdint>

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::array<int, 2> keys{2, 1};
    std::array<std::uint32_t, 2> const indices{0u, 1u};
    auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{2u});
    auto indexView = alpaka::makeView(device, indices.data(), alpaka::Vec<std::size_t, 1u>{2u});
    alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView, indexView);
    return 0;
}
