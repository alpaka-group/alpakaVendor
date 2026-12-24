/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>

struct NonTrivialElement
{
    int value = 0;

    NonTrivialElement() = default;

    NonTrivialElement(NonTrivialElement const& other) : value{other.value}
    {
    }

    NonTrivialElement& operator=(NonTrivialElement const& other)
    {
        value = other.value;
        return *this;
    }

    ~NonTrivialElement()
    {
    }
};

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::array<NonTrivialElement, 2> values{};
    auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{2u});
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, view);
    return 0;
}
