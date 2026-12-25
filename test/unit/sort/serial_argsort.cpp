/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <algorithm>
#include <alpakaTest/sortHelpers.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace alpakaVendor::test::sort;

namespace
{
    constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);

    template<typename T_Key, typename T_Index>
    void checkArgsortResult(
        std::vector<T_Key> const& keys,
        std::vector<T_Index> const& indices,
        std::vector<T_Key> const& originalKeys,
        bool stable)
    {
        REQUIRE(keys == originalKeys);
        std::size_t const count = keys.size();
        REQUIRE(indices.size() == count);
        std::vector<bool> seen(count, false);
        for(std::size_t i = 0u; i < count; ++i)
        {
            auto const index = static_cast<std::size_t>(indices[i]);
            REQUIRE(index < count);
            CHECK(!seen[index]);
            seen[index] = true;
            if(i > 0u)
                CHECK(!std::less<T_Key>{}(keys[index], keys[static_cast<std::size_t>(indices[i - 1u])]));
        }
        if(stable)
        {
            auto order = stableOrderOfKeys(originalKeys, std::less<T_Key>{});
            REQUIRE(order.size() == count);
            for(std::size_t i = 0u; i < count; ++i)
                CHECK(static_cast<std::size_t>(indices[i]) == order[i]);
        }
    }

    template<typename T_Key, typename T_Index>
    void runArgsortSizeMatrix(bool stable)
    {
        auto device = alpaka::onHost::makeHostDevice();
        auto queue = device.makeQueue();
        for(std::size_t size : SortSizes)
        {
            for(auto distribution : AllDistributions)
            {
                auto keysOriginal = makeData<T_Key>(distribution, size, 0x55aa'0000u + size);
                std::vector<T_Key> keys = keysOriginal;
                std::vector<T_Index> indices(size, static_cast<T_Index>(0));
                auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{size});
                auto indexView = alpaka::makeView(device, indices.data(), alpaka::Vec<std::size_t, 1u>{size});
                auto keySnapshot = snapshotBytes(keyView, size * sizeof(T_Key));
                if(stable)
                    alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::cpuSerial, keyView, indexView);
                else
                    alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuSerial, keyView, indexView);
                alpaka::onHost::wait(queue);
                checkArgsortResult(keys, indices, keysOriginal, stable);
                checkSameBytes(keySnapshot, snapshotBytes(keyView, size * sizeof(T_Key)));
            }
        }
    }
} // namespace

TEST_CASE("serial argsort sizes and distributions", "[unit][sort][sort-serial]")
{
    runArgsortSizeMatrix<std::int32_t, std::uint32_t>(true);
    runArgsortSizeMatrix<std::uint32_t, std::uint64_t>(true);
    runArgsortSizeMatrix<std::int64_t, std::uint32_t>(true);
    runArgsortSizeMatrix<std::uint64_t, std::uint64_t>(true);
    runArgsortSizeMatrix<float, std::uint32_t>(true);
    runArgsortSizeMatrix<double, std::uint64_t>(true);
}

TEST_CASE("serial unstable argsort sizes and distributions", "[unit][sort][sort-serial]")
{
    runArgsortSizeMatrix<std::int32_t, std::uint32_t>(false);
    runArgsortSizeMatrix<std::uint32_t, std::uint32_t>(false);
}

TEST_CASE("serial argsort layouts and padding guards", "[unit][sort][sort-serial][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    constexpr std::size_t rows = 3u;
    constexpr std::size_t cols = 4u;
    constexpr std::size_t count = rows * cols;
    auto keysOriginal = makeData<std::int32_t>(Distribution::DuplicateHeavy, count, 177u);

    auto runCase = [&](std::size_t keyPitch, std::size_t indexPitch)
    {
        std::vector<std::int32_t> keyStorage(rows * keyPitch, Sentinel);
        std::vector<std::uint32_t> indexStorage(rows * indexPitch, static_cast<std::uint32_t>(Sentinel));
        auto keyView = alpaka::makeView(
            device,
            keyStorage.data(),
            Vec2{rows, cols},
            Vec2{keyPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
        auto indexView = alpaka::makeView(
            device,
            indexStorage.data(),
            Vec2{rows, cols},
            Vec2{indexPitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});
        writeLogical(keyView, keysOriginal);
        writeLogical(indexView, std::vector<std::uint32_t>(count, 0xFFFF'FFFFu));
        auto keySnapshot = snapshotBytes(
            alpaka::makeView(device, keyStorage.data(), alpaka::Vec<std::size_t, 1u>{keyStorage.size()}),
            keyStorage.size() * sizeof(std::int32_t));
        auto indexSnapshot = snapshotBytes(
            alpaka::makeView(device, indexStorage.data(), alpaka::Vec<std::size_t, 1u>{indexStorage.size()}),
            indexStorage.size() * sizeof(std::uint32_t));

        alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView, indexView);
        alpaka::onHost::wait(queue);

        auto keysNow = readLogical(keyView);
        auto indicesNow = readLogical(indexView);
        CHECK(keysNow == keysOriginal);
        std::vector<bool> seen(count, false);
        for(std::size_t i = 0u; i < count; ++i)
        {
            auto index = indicesNow[i];
            REQUIRE(index < count);
            CHECK(!seen[index]);
            seen[index] = true;
            if(i > 0u)
                CHECK(!std::less<std::int32_t>{}(keysNow[index], keysNow[indicesNow[i - 1u]]));
        }
        checkPaddingUntouched(keyView, keyStorage.data(), keyStorage.size() * sizeof(std::int32_t), keySnapshot);
        checkPaddingUntouched(
            indexView,
            indexStorage.data(),
            indexStorage.size() * sizeof(std::uint32_t),
            indexSnapshot);
    };

    runCase(7u, 6u); // keys padded, indices padded different pitch
    runCase(7u, cols); // keys padded, indices contiguous
    runCase(cols, 6u); // keys contiguous, indices padded
}

TEST_CASE("serial argsort axis local indices", "[unit][sort][sort-serial][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;

    // Guide example [[9,2,7],[4,8,3]].
    std::vector<std::int32_t> keys{9, 2, 7, 4, 8, 3};
    std::vector<std::uint32_t> indices(6u, 0xFFFF'FFFFu);
    auto keyView = alpaka::makeView(device, keys.data(), Vec2{2u, 3u});
    auto indexView = alpaka::makeView(device, indices.data(), Vec2{2u, 3u});

    alpaka::sort::onHost::argsortAlong(queue, alpaka::exec::cpuSerial, keyView, indexView, alpaka::sort::Axis<1>{});
    alpaka::onHost::wait(queue);
    CHECK((keys == std::vector<std::int32_t>{9, 2, 7, 4, 8, 3}));
    CHECK((indices == std::vector<std::uint32_t>{1u, 2u, 0u, 2u, 0u, 1u}));

    // Axis 0 emits local column positions (0..1), never global flat indices (0..5).
    std::fill(indices.begin(), indices.end(), 0xFFFF'FFFFu);
    alpaka::sort::onHost::argsortAlong(queue, alpaka::exec::cpuSerial, keyView, indexView, alpaka::sort::Axis<0>{});
    alpaka::onHost::wait(queue);
    CHECK((indices == std::vector<std::uint32_t>{1u, 0u, 1u, 0u, 1u, 0u}));
    for(auto index : indices)
        CHECK(index < 2u);

    // 3D axis local ranges.
    using Vec3 = alpaka::Vec<std::size_t, 3u>;
    constexpr std::size_t d0 = 2u;
    constexpr std::size_t d1 = 3u;
    constexpr std::size_t d2 = 4u;
    auto keys3 = makeData<std::int32_t>(Distribution::RandomSeeded, d0 * d1 * d2, 191u);
    std::vector<std::uint32_t> indices3(d0 * d1 * d2, 0u);
    auto keyView3 = alpaka::makeView(device, keys3.data(), Vec3{d0, d1, d2});
    auto indexView3 = alpaka::makeView(device, indices3.data(), Vec3{d0, d1, d2});
    {
        std::fill(indices3.begin(), indices3.end(), 0u);
        alpaka::sort::onHost::argsortAlong(
            queue,
            alpaka::exec::cpuSerial,
            keyView3,
            indexView3,
            alpaka::sort::Axis<0>{});
        alpaka::onHost::wait(queue);
        for(auto index : indices3)
            CHECK(index < d0);
    }
    {
        std::fill(indices3.begin(), indices3.end(), 0u);
        alpaka::sort::onHost::argsortAlong(
            queue,
            alpaka::exec::cpuSerial,
            keyView3,
            indexView3,
            alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
        for(auto index : indices3)
            CHECK(index < d1);
    }
    {
        std::fill(indices3.begin(), indices3.end(), 0u);
        alpaka::sort::onHost::argsortAlong(
            queue,
            alpaka::exec::cpuSerial,
            keyView3,
            indexView3,
            alpaka::sort::Axis<2>{});
        alpaka::onHost::wait(queue);
        for(auto index : indices3)
            CHECK(index < d2);
    }
}

TEST_CASE("serial argsort length one writes zero", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();

    // 1D length-one.
    {
        std::vector<std::int32_t> keys{7};
        std::vector<std::uint32_t> indices{0xFFFF'FFFFu};
        auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{1u});
        auto indexView = alpaka::makeView(device, indices.data(), alpaka::Vec<std::size_t, 1u>{1u});
        alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuSerial, keyView, indexView);
        alpaka::onHost::wait(queue);
        CHECK(indices == std::vector<std::uint32_t>{0u});
        alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::cpuSerial, keyView, indexView);
        alpaka::onHost::wait(queue);
        CHECK(indices == std::vector<std::uint32_t>{0u});
    }

    // Along a length-one axis with multiple slices and padded index storage.
    {
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        std::vector<std::int32_t> keyStorage(2u * 3u, 0);
        std::vector<std::uint32_t> indexStorage(2u * 3u, 0xFFFF'FFFFu);
        auto keyView = alpaka::makeView(
            device,
            keyStorage.data(),
            Vec2{2u, 1u},
            Vec2{3u * sizeof(std::int32_t), sizeof(std::int32_t)});
        auto indexView = alpaka::makeView(
            device,
            indexStorage.data(),
            Vec2{2u, 1u},
            Vec2{3u * sizeof(std::uint32_t), sizeof(std::uint32_t)});
        auto snapshot = snapshotBytes(
            alpaka::makeView(device, indexStorage.data(), alpaka::Vec<std::size_t, 1u>{indexStorage.size()}),
            indexStorage.size() * sizeof(std::uint32_t));
        alpaka::sort::onHost::argsortAlong(
            queue,
            alpaka::exec::cpuSerial,
            keyView,
            indexView,
            alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
        CHECK(indexStorage[0] == 0u);
        CHECK(indexStorage[3] == 0u);
        CHECK(indexStorage[1] == 0xFFFF'FFFFu);
        CHECK(indexStorage[2] == 0xFFFF'FFFFu);
        CHECK(indexStorage[4] == 0xFFFF'FFFFu);
        CHECK(indexStorage[5] == 0xFFFF'FFFFu);
        checkPaddingUntouched(indexView, indexStorage.data(), indexStorage.size() * sizeof(std::uint32_t), snapshot);
    }
}

TEST_CASE("serial argsort empty no-op", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::vector<std::int32_t> keyStorage(4u, 0);
    std::vector<std::uint32_t> indexStorage(4u, 0xFFFF'FFFFu);
    auto keyView = alpaka::makeView(device, keyStorage.data(), alpaka::Vec<std::size_t, 1u>{0u});
    auto indexView = alpaka::makeView(device, indexStorage.data(), alpaka::Vec<std::size_t, 1u>{0u});
    REQUIRE_NOTHROW(alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuSerial, keyView, indexView));
    alpaka::onHost::wait(queue);
    for(auto value : indexStorage)
        CHECK(value == 0xFFFF'FFFFu);
}

TEST_CASE("serial argsort uint32 uint64 and narrow valid index types", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();

    {
        auto keysOriginal = makeData<std::int32_t>(Distribution::RandomSeeded, 1025u, 211u);
        std::vector<std::uint16_t> indices(1025u, 0u);
        auto keys = keysOriginal;
        auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{1025u});
        auto indexView = alpaka::makeView(device, indices.data(), alpaka::Vec<std::size_t, 1u>{1025u});
        alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuSerial, keyView, indexView);
        alpaka::onHost::wait(queue);
        checkArgsortResult(keys, indices, keysOriginal, false);
    }
    {
        auto keysOriginal = makeData<std::int32_t>(Distribution::RandomSeeded, 256u, 223u);
        std::vector<std::uint8_t> indices(256u, 0u);
        auto keys = keysOriginal;
        auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{256u});
        auto indexView = alpaka::makeView(device, indices.data(), alpaka::Vec<std::size_t, 1u>{256u});
        alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::cpuSerial, keyView, indexView);
        alpaka::onHost::wait(queue);
        checkArgsortResult(keys, indices, keysOriginal, true);
    }
    {
        auto keysOriginal = makeData<std::int32_t>(Distribution::RandomSeeded, 257u, 227u);
        std::vector<std::uint8_t> indices(257u, 0u);
        auto keys = keysOriginal;
        auto keyView = alpaka::makeView(device, keys.data(), alpaka::Vec<std::size_t, 1u>{257u});
        auto indexView = alpaka::makeView(device, indices.data(), alpaka::Vec<std::size_t, 1u>{257u});
        CHECK_THROWS_AS(
            alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuSerial, keyView, indexView),
            std::invalid_argument);
    }
}
