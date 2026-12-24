/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/sort/internal/testing.hpp>

#include <algorithm>
#include <alpakaTest/sortHelpers.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace alpakaVendor::test::sort;

TEST_CASE("sort queued fill copy sort consumer ordering", "[integr][sort][sort-queue]")
{
    auto device = alpaka::onHost::makeHostDevice();

    auto runForQueue = [&](auto& queue)
    {
        constexpr std::size_t count = 64u;
        std::array<std::int32_t, count> source{};
        for(std::size_t i = 0u; i < count; ++i)
            source[i] = static_cast<std::int32_t>((i * 37u) % 101u);
        std::vector<std::int32_t> keysStorage(count, 0);
        std::vector<std::int32_t> outStorage(count, 0);
        auto keyView = alpaka::makeView(device, keysStorage.data(), alpaka::Vec<std::size_t, 1u>{count});
        auto outView = alpaka::makeView(device, outStorage.data(), alpaka::Vec<std::size_t, 1u>{count});
        auto sourceView = alpaka::makeView(device, source.data(), alpaka::Vec<std::size_t, 1u>{count});

        // Queued producer fill/copy -> sort -> queued consumer copy-back -> single wait.
        alpaka::onHost::fill(queue, keyView, 0);
        alpaka::onHost::memcpy(queue, keyView, sourceView);
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, keyView);
        alpaka::onHost::memcpy(queue, outView, keyView);
        alpaka::onHost::wait(queue);

        auto expected = std::vector<std::int32_t>(source.begin(), source.end());
        std::sort(expected.begin(), expected.end());
        CHECK(outStorage == expected);
        CHECK(keysStorage == expected);

        // sortByKey ordering on the same queue: queued keys/values copy -> stable sort -> copy-back -> wait.
        std::array<std::int32_t, count> duplicateKeys{};
        std::array<std::uint32_t, count> ids{};
        for(std::size_t i = 0u; i < count; ++i)
        {
            duplicateKeys[i] = static_cast<std::int32_t>(i % 7u);
            ids[i] = static_cast<std::uint32_t>(i);
        }
        std::vector<std::uint32_t> valueStorage(count, 0u);
        auto valueView = alpaka::makeView(device, valueStorage.data(), alpaka::Vec<std::size_t, 1u>{count});
        auto duplicateKeyView = alpaka::makeView(device, duplicateKeys.data(), alpaka::Vec<std::size_t, 1u>{count});
        auto idView = alpaka::makeView(device, ids.data(), alpaka::Vec<std::size_t, 1u>{count});

        alpaka::onHost::fill(queue, keyView, 0);
        alpaka::onHost::fill(queue, valueView, 0u);
        alpaka::onHost::memcpy(queue, keyView, duplicateKeyView);
        alpaka::onHost::memcpy(queue, valueView, idView);
        alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::cpuSerial, keyView, valueView);
        alpaka::onHost::memcpy(queue, outView, keyView);
        alpaka::onHost::wait(queue);

        CHECK(std::is_sorted(outStorage.begin(), outStorage.end()));
        std::vector<bool> seen(count, false);
        for(std::size_t i = 0u; i < count; ++i)
        {
            std::uint32_t const id = valueStorage[i];
            REQUIRE(id < count);
            CHECK(!seen[id]);
            seen[id] = true;
            CHECK(keysStorage[i] == static_cast<std::int32_t>(id % 7u));
        }
    };

    auto nonBlocking = device.makeQueue();
    runForQueue(nonBlocking);
    auto blocking = device.makeQueue(alpaka::queueKind::blocking);
    runForQueue(blocking);
}

TEST_CASE("sort queued metadata failures are synchronous and leave data untouched", "[integr][sort][sort-queue]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::vector<int> storage(16u, 12345);
    auto snapshot = snapshotBytes(
        alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{storage.size()}),
        storage.size() * sizeof(int));
    auto keys = alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 2u>{2u, 4u});
    auto values = alpaka::makeView(device, storage.data() + 4u, alpaka::Vec<std::size_t, 2u>{2u, 4u});
    // Overlapping keys/values metadata failure must throw synchronously before any enqueue.
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keys, values),
        std::invalid_argument);
    // Wait must not change the guarded data either.
    alpaka::onHost::wait(queue);
    auto after = snapshotBytes(
        alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{storage.size()}),
        storage.size() * sizeof(int));
    checkSameBytes(snapshot, after);
}
