/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/sort/internal/testing.hpp>
#include <alpaka/sort/internal/workspace.hpp>

#include <algorithm>
#include <alpakaTest/sortHelpers.hpp>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

using namespace alpakaVendor::test::sort;

namespace
{
    constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);
} // namespace

TEST_CASE("sort repeated pack sort scatter keeps padding and balances workspace stats", "[integr][sort][sort-queue]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    constexpr std::size_t rows = 4u;
    constexpr std::size_t cols = 5u;
    constexpr std::size_t rowPitch = 8u;
    auto keyOriginal = makeData<int>(Distribution::DuplicateHeavy, rows * cols, 501u);
    std::vector<int> valueOriginal(rows * cols);
    for(std::size_t i = 0u; i < rows * cols; ++i)
        valueOriginal[i] = static_cast<int>(i);

    std::vector<int> keyStorage(rows * rowPitch, Sentinel);
    std::vector<int> valueStorage(rows * rowPitch, Sentinel);
    auto keyView
        = alpaka::makeView(device, keyStorage.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
    auto valueView
        = alpaka::makeView(device, valueStorage.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
    auto keySnapshot = snapshotBytes(
        alpaka::makeView(device, keyStorage.data(), alpaka::Vec<std::size_t, 1u>{keyStorage.size()}),
        keyStorage.size() * sizeof(int));

    alpaka::sort::internal::testing::resetWorkspaceStats();
    for(std::size_t iteration = 0u; iteration < 32u; ++iteration)
    {
        writeLogical(keyView, keyOriginal);
        writeLogical(valueView, valueOriginal);
        alpaka::sort::internal::testing::ScopedPathOverride force{
            alpaka::sort::internal::testing::PathOverride::forcePacking};
        alpaka::sort::onHost::stableSortByKeyAll(queue, alpaka::exec::cpuSerial, keyView, valueView);
        alpaka::onHost::wait(queue);
        auto keysNow = readLogical(keyView);
        auto valuesNow = readLogical(valueView);
        auto order = stableOrderOfKeys(keyOriginal, std::less<int>{});
        for(std::size_t i = 0u; i < rows * cols; ++i)
        {
            CHECK(keysNow[i] == keyOriginal[order[i]]);
            CHECK(valuesNow[i] == static_cast<int>(order[i]));
        }
        // checkPaddingUntouched only compares non-logical bytes, so the initial sentinel snapshot stays valid
        // across iterations.
        checkPaddingUntouched(keyView, keyStorage.data(), keyStorage.size() * sizeof(int), keySnapshot);
    }
    alpaka::onHost::wait(queue);
    auto const& stats = alpaka::sort::internal::testing::workspaceStats();
    CHECK(stats.allocations.load() == stats.deallocations.load());

    // Argsort repeated calls: indices are produced from logical keys; keys and index padding stay untouched.
    std::vector<std::uint32_t> indexStorage(rows * rowPitch, 0xFFFF'FFFFu);
    auto indexView = alpaka::makeView(
        device,
        indexStorage.data(),
        Vec2{rows, cols},
        Vec2{rowPitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});
    auto indexPaddingSnapshot = snapshotBytes(
        alpaka::makeView(device, indexStorage.data(), alpaka::Vec<std::size_t, 1u>{indexStorage.size()}),
        indexStorage.size() * sizeof(std::uint32_t));
    for(std::size_t iteration = 0u; iteration < 16u; ++iteration)
    {
        writeLogical(keyView, keyOriginal);
        writeLogical(indexView, std::vector<std::uint32_t>(rows * cols, 0u));
        alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView, indexView);
        alpaka::onHost::wait(queue);
        auto keysNow = readLogical(keyView);
        auto indicesNow = readLogical(indexView);
        CHECK(keysNow == keyOriginal);
        std::vector<bool> seen(rows * cols, false);
        for(std::size_t i = 0u; i < rows * cols; ++i)
        {
            REQUIRE(indicesNow[i] < rows * cols);
            CHECK(!seen[indicesNow[i]]);
            seen[indicesNow[i]] = true;
        }
        checkPaddingUntouched(
            indexView,
            indexStorage.data(),
            indexStorage.size() * sizeof(std::uint32_t),
            indexPaddingSnapshot);
    }
    auto const& statsAfterArgsort = alpaka::sort::internal::testing::workspaceStats();
    CHECK(statsAfterArgsort.allocations.load() == statsAfterArgsort.deallocations.load());
}

TEST_CASE("sort Workspace deferred release on nonblocking queue", "[integr][sort][sort-queue]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    alpaka::sort::internal::testing::resetWorkspaceStats();

    auto workspace = alpaka::sort::internal::Workspace::allocate<std::uint32_t>(queue, 32u, "test", "scratch");
    REQUIRE(static_cast<bool>(workspace));
    CHECK(workspace.bytes() == 32u * sizeof(std::uint32_t));
    REQUIRE(workspace.data() != nullptr);
    auto* typed = workspace.typed<std::uint32_t>();
    REQUIRE(typed != nullptr);
    typed[0] = 7u;
    typed[31] = 9u;
    CHECK(alpaka::sort::internal::testing::workspaceStats().allocations.load() == 1u);
    CHECK(alpaka::sort::internal::testing::workspaceStats().bytesRequested.load() == 32u * sizeof(std::uint32_t));
    CHECK(alpaka::sort::internal::testing::workspaceStats().deallocations.load() == 0u);

    // Hold the queue's worker thread at a gate so the deferred release marker cannot run yet. Destroying the
    // workspace handle must not be counted as the release; only the deferred marker queued by keepAlive may count.
    std::atomic<bool> gateStarted{false};
    std::atomic<bool> releaseGate{false};
    queue.enqueueNativeFn(
        [&](auto const&)
        {
            gateStarted.store(true, std::memory_order_release);
            while(!releaseGate.load(std::memory_order_acquire))
                std::this_thread::yield();
        });
    while(!gateStarted.load(std::memory_order_acquire))
        std::this_thread::yield();

    workspace.keepAlive();
    workspace.keepAlive(); // idempotent: only one deferred release marker is queued
    workspace = alpaka::sort::internal::Workspace{};
    CHECK(alpaka::sort::internal::testing::workspaceStats().deallocations.load() == 0u);

    releaseGate.store(true, std::memory_order_release);
    alpaka::onHost::wait(queue);
    CHECK(alpaka::sort::internal::testing::workspaceStats().allocations.load() == 1u);
    CHECK(alpaka::sort::internal::testing::workspaceStats().deallocations.load() == 1u);

    // Empty allocation returns an empty workspace without calling the allocator.
    auto empty = alpaka::sort::internal::Workspace::allocate<std::uint32_t>(queue, 0u, "test", "scratch");
    CHECK(!static_cast<bool>(empty));
    CHECK(empty.data() == nullptr);
    CHECK(empty.bytes() == 0u);
    empty.keepAlive();
    CHECK(alpaka::sort::internal::testing::workspaceStats().allocations.load() == 1u);
    CHECK(alpaka::sort::internal::testing::workspaceStats().deallocations.load() == 1u);
}

TEST_CASE("sort independent queues and disjoint buffers", "[integr][sort][sort-queue]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queueA = device.makeQueue();
    auto queueB = device.makeQueue();

    auto dataA = makeData<int>(Distribution::RandomSeeded, 4096u, 601u);
    auto dataB = makeData<int>(Distribution::RandomSeeded, 4096u, 607u);
    auto expectedA = sortedCopy(dataA, std::less<int>{});
    auto expectedB = sortedCopy(dataB, std::less<int>{});

    auto viewA = alpaka::makeView(device, dataA.data(), alpaka::Vec<std::size_t, 1u>{dataA.size()});
    auto viewB = alpaka::makeView(device, dataB.data(), alpaka::Vec<std::size_t, 1u>{dataB.size()});
    alpaka::sort::onHost::sort(queueA, alpaka::exec::cpuSerial, viewA);
    alpaka::sort::onHost::sort(queueB, alpaka::exec::cpuSerial, viewB);
    alpaka::onHost::wait(queueA);
    alpaka::onHost::wait(queueB);
    CHECK(dataA == expectedA);
    CHECK(dataB == expectedB);
}

TEST_CASE("sort comparator and index buffers survive submission", "[integr][sort][sort-queue]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::vector<int> keys{5, 1, 4, 1, 3};
    std::vector<std::uint32_t> indices(keys.size(), 0u);
    auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{keys.size()});
    auto indexView = alpaka::makeView(device, indices.data(), alpaka::Vec<std::size_t, 1u>{indices.size()});
    {
        struct AbsoluteLess
        {
            ALPAKA_FN_HOST_ACC bool operator()(int a, int b) const
            {
                return a < b;
            }
        };

        AbsoluteLess comparator;
        alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::cpuSerial, keyView, indexView, comparator);
    }
    alpaka::onHost::wait(queue);
    CHECK((indices == std::vector<std::uint32_t>{1u, 3u, 4u, 2u, 0u}));
    CHECK((keys == std::vector<int>{5, 1, 4, 1, 3}));
}
