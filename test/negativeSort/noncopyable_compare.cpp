/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>

struct NonCopyableComparator
{
    NonCopyableComparator() = default;
    NonCopyableComparator(NonCopyableComparator const&) = delete;
    NonCopyableComparator& operator=(NonCopyableComparator const&) = delete;

    bool operator()(int const& a, int const& b) const
    {
        return a < b;
    }
};

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::array<int, 2> values{2, 1};
    auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{2u});
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view, NonCopyableComparator{});
    return 0;
}
