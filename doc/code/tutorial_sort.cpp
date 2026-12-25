/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 *
 * Tutorial: sorting walkthrough with small, tested examples.
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <type_traits>

namespace
{
    //! [sort-tutorial-nan-last-comparator]
    // Documented custom NaN-last comparator: all NaNs compare equivalent and sort after every number.
    struct NaNLastLess
    {
        template<typename T>
        ALPAKA_FN_HOST_ACC bool operator()(T const& a, T const& b) const
        {
            bool const aNaN = a != a;
            bool const bNaN = b != b;
            if(aNaN || bNaN)
                return !aNaN && bNaN;
            return a < b;
        }
    };

    //! [sort-tutorial-nan-last-comparator]
} // namespace

TEST_CASE("Tutorial: sorting walkthrough", "[doc][tutorial][sort]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::cout << "API: Host, device: " << device.getName() << ", executor: CpuSerial\n";

    //! [sort-tutorial-serial]
    {
        auto keys = alpaka::onHost::allocHost<int>(alpaka::Vec<std::size_t, 1u>{6u});
        std::array<int, 6> hostValues{9, 2, 7, 4, 8, 3};
        auto hostView = alpaka::makeView(device, hostValues.data(), alpaka::Vec<std::size_t, 1u>{hostValues.size()});
        alpaka::onHost::memcpy(queue, keys, hostView);
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, keys);
        alpaka::onHost::memcpy(queue, hostView, keys);
        alpaka::onHost::wait(queue);
        CHECK((hostValues == std::array<int, 6>{2, 3, 4, 7, 8, 9}));
    }
    //! [sort-tutorial-serial]

    //! [sort-tutorial-default-executor]
    {
        using DefaultExec = std::decay_t<decltype(alpaka::onHost::defaultExecutor(queue.getDevice()))>;
        if constexpr(std::same_as<DefaultExec, alpaka::exec::CpuSerial>)
        {
            auto keys = alpaka::onHost::allocHost<int>(alpaka::Vec<std::size_t, 1u>{4u});
            std::array<int, 4> hostValues{4, 1, 3, 2};
            auto hostView
                = alpaka::makeView(device, hostValues.data(), alpaka::Vec<std::size_t, 1u>{hostValues.size()});
            alpaka::onHost::memcpy(queue, keys, hostView);
            // The omitted executor resolves through alpaka::onHost::defaultExecutor(device).
            alpaka::sort::onHost::sort(queue, keys);
            alpaka::onHost::memcpy(queue, hostView, keys);
            alpaka::onHost::wait(queue);
            CHECK((hostValues == std::array<int, 4>{1, 2, 3, 4}));
            // exec::anyExecutor uses the same resolution path.
            std::array<int, 4> hostInput{5, 2, 4, 1};
            auto inputView
                = alpaka::makeView(device, hostInput.data(), alpaka::Vec<std::size_t, 1u>{hostInput.size()});
            alpaka::onHost::memcpy(queue, keys, inputView);
            alpaka::sort::onHost::sort(queue, alpaka::exec::anyExecutor, keys);
            alpaka::onHost::memcpy(queue, hostView, keys);
            alpaka::onHost::wait(queue);
            CHECK((hostValues == std::array<int, 4>{1, 2, 4, 5}));
        }
        else
        {
            // In an OMP/TBB-enabled configuration without the corresponding sorting backend the default
            // resolution throws an actionable diagnostic instead of silently selecting serial.
            INFO("Default executor is not cpuSerial in this configuration; explicit cpuSerial examples are verified.");
            SUCCEED();
        }
    }
    //! [sort-tutorial-default-executor]

    //! [sort-tutorial-nan-last]
    {
        float const nan = std::numeric_limits<float>::quiet_NaN();
        std::array<float, 5> hostValues{nan, 2.0f, -1.0f, nan, 0.0f};
        auto keys = alpaka::onHost::allocHost<float>(alpaka::Vec<std::size_t, 1u>{hostValues.size()});
        auto hostView = alpaka::makeView(device, hostValues.data(), alpaka::Vec<std::size_t, 1u>{hostValues.size()});
        alpaka::onHost::memcpy(queue, keys, hostView);
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, keys, NaNLastLess{});
        alpaka::onHost::memcpy(queue, hostView, keys);
        alpaka::onHost::wait(queue);
        CHECK(hostValues[0] == -1.0f);
        CHECK(hostValues[1] == 0.0f);
        CHECK(hostValues[2] == 2.0f);
        CHECK(hostValues[3] != hostValues[3]);
        CHECK(hostValues[4] != hostValues[4]);
    }
    //! [sort-tutorial-nan-last]

    //! [sort-tutorial-stable-key-value]
    {
        auto keys = alpaka::onHost::allocHost<int>(alpaka::Vec<std::size_t, 1u>{4u});
        auto values = alpaka::onHost::allocHost<int>(alpaka::Vec<std::size_t, 1u>{4u});
        std::array<int, 4> hostKeys{2, 1, 2, 1};
        std::array<int, 4> hostValues{0, 1, 2, 3};
        auto hostKeyView = alpaka::makeView(device, hostKeys.data(), alpaka::Vec<std::size_t, 1u>{hostKeys.size()});
        auto hostValueView
            = alpaka::makeView(device, hostValues.data(), alpaka::Vec<std::size_t, 1u>{hostValues.size()});
        alpaka::onHost::memcpy(queue, keys, hostKeyView);
        alpaka::onHost::memcpy(queue, values, hostValueView);
        alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::cpuSerial, keys, values);
        alpaka::onHost::memcpy(queue, hostKeyView, keys);
        alpaka::onHost::memcpy(queue, hostValueView, values);
        alpaka::onHost::wait(queue);
        CHECK((hostKeys == std::array<int, 4>{1, 1, 2, 2}));
        CHECK((hostValues == std::array<int, 4>{1, 3, 0, 2}));
    }
    //! [sort-tutorial-stable-key-value]

    //! [sort-tutorial-argsort]
    {
        auto keys = alpaka::onHost::allocHost<int>(alpaka::Vec<std::size_t, 1u>{4u});
        auto indices = alpaka::onHost::allocHost<std::uint64_t>(alpaka::Vec<std::size_t, 1u>{4u});
        std::array<int, 4> hostKeys{40, 10, 30, 10};
        std::array<std::uint64_t, 4> hostIndices{};
        auto hostKeyView = alpaka::makeView(device, hostKeys.data(), alpaka::Vec<std::size_t, 1u>{hostKeys.size()});
        auto hostIndexView
            = alpaka::makeView(device, hostIndices.data(), alpaka::Vec<std::size_t, 1u>{hostIndices.size()});
        alpaka::onHost::memcpy(queue, keys, hostKeyView);
        alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::cpuSerial, keys, indices);
        alpaka::onHost::memcpy(queue, hostKeyView, keys);
        alpaka::onHost::memcpy(queue, hostIndexView, indices);
        alpaka::onHost::wait(queue);
        CHECK((hostKeys == std::array<int, 4>{40, 10, 30, 10}));
        CHECK((hostIndices == std::array<std::uint64_t, 4>{1u, 3u, 2u, 0u}));
    }
    //! [sort-tutorial-argsort]

    //! [sort-tutorial-matrix]
    {
        using namespace alpaka::sort::onHost;
        using MatExtents = alpaka::Vec<std::size_t, 2u>;
        auto matrix23 = alpaka::onHost::allocHost<int>(MatExtents{2u, 3u});
        std::array<int, 6> input{9, 2, 7, 4, 8, 3};
        auto indices23 = alpaka::onHost::allocHost<std::uint32_t>(MatExtents{2u, 3u});
        auto inputView = alpaka::makeView(device, input.data(), MatExtents{2u, 3u});
        auto outputStorage = std::array<int, 6>{};
        auto outputView = alpaka::makeView(device, outputStorage.data(), MatExtents{2u, 3u});
        auto indexStorage = std::array<std::uint32_t, 6>{};
        auto indexPath = alpaka::makeView(device, indexStorage.data(), MatExtents{2u, 3u});

        // Whole matrix sort (row-major logical order).
        alpaka::onHost::memcpy(queue, matrix23, inputView);
        sortAll(queue, alpaka::exec::cpuSerial, matrix23);
        alpaka::onHost::memcpy(queue, outputView, matrix23);
        alpaka::onHost::wait(queue);
        CHECK((outputStorage == std::array<int, 6>{2, 3, 4, 7, 8, 9}));

        // Row-wise sort.
        alpaka::onHost::memcpy(queue, matrix23, inputView);
        sortAlong(queue, alpaka::exec::cpuSerial, matrix23, alpaka::sort::Axis<1>{});
        alpaka::onHost::memcpy(queue, outputView, matrix23);
        alpaka::onHost::wait(queue);
        CHECK((outputStorage == std::array<int, 6>{2, 7, 9, 3, 4, 8}));

        // Column-wise sort.
        alpaka::onHost::memcpy(queue, matrix23, inputView);
        sortAlong(queue, alpaka::exec::cpuSerial, matrix23, alpaka::sort::Axis<0>{});
        alpaka::onHost::memcpy(queue, outputView, matrix23);
        alpaka::onHost::wait(queue);
        CHECK((outputStorage == std::array<int, 6>{4, 2, 3, 9, 8, 7}));

        // Argsort rows: local source indices [0, extent[1]) with keys unchanged.
        alpaka::onHost::memcpy(queue, matrix23, inputView);
        alpaka::sort::onHost::argsortAlong(
            queue,
            alpaka::exec::cpuSerial,
            matrix23,
            indices23,
            alpaka::sort::Axis<1>{});
        alpaka::onHost::memcpy(queue, outputView, matrix23);
        alpaka::onHost::memcpy(queue, indexPath, indices23);
        alpaka::onHost::wait(queue);
        CHECK((outputStorage == std::array<int, 6>{9, 2, 7, 4, 8, 3}));
        CHECK((indexStorage == std::array<std::uint32_t, 6>{1u, 2u, 0u, 2u, 0u, 1u}));
    }
    //! [sort-tutorial-matrix]
}
