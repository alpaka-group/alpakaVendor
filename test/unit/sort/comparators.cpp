/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <algorithm>
#include <alpakaTest/sortHelpers.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace alpakaVendor::test::sort;

#if defined(__NVCC__)
// The helper type is only used in noexcept specifications; suppress nvcc #177-D for its unreferenced operator.
#    pragma nv_diag_suppress 177
#endif

namespace
{
    struct OffsetComparator
    {
        int offset = 0;

        ALPAKA_FN_HOST_ACC bool operator()(int a, int b) const
        {
            return offset + a < offset + b;
        }
    };

    struct NoexceptLessThrowingGreater
    {
        bool operator<(NoexceptLessThrowingGreater const&) const noexcept
        {
            return true;
        }

        bool operator>(NoexceptLessThrowingGreater const&) const
        {
            return false;
        }
    };

    static_assert(
        noexcept(alpaka::sort::Less{}(
            std::declval<NoexceptLessThrowingGreater const&>(),
            std::declval<NoexceptLessThrowingGreater const&>()))
        == true);
    static_assert(
        noexcept(alpaka::sort::Greater{}(
            std::declval<NoexceptLessThrowingGreater const&>(),
            std::declval<NoexceptLessThrowingGreater const&>()))
        == false);
} // namespace

TEST_CASE("sort default less and greater comparators", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();

    std::vector<int> values{5, 1, 4, 2, 3, 2};
    auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{values.size()});
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view);
    alpaka::onHost::wait(queue);
    CHECK(sortedCopy(values, std::less<int>{}) == values);

    values = {5, 1, 4, 2, 3, 2};
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view, alpaka::sort::Greater{});
    alpaka::onHost::wait(queue);
    CHECK(sortedCopy(values, std::greater<int>{}) == values);
}

TEST_CASE("sort custom bucket order comparator", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::vector<int> values{-5, 4, 3, 2, 1, 0, -1, -2, 9, 8};
    auto original = values;
    auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{values.size()});
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view, BucketOrderLess{});
    alpaka::onHost::wait(queue);
    CHECK(sortedCopy(original, BucketOrderLess{}) == values);

    // Argsort uses the same comparator on keys; restore the original keys first.
    values = original;
    std::vector<std::uint32_t> indices(values.size(), 0u);
    auto idxView = alpaka::makeView(device, indices.data(), alpaka::Vec<std::size_t, 1u>{indices.size()});
    alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuSerial, view, idxView, BucketOrderLess{});
    alpaka::onHost::wait(queue);
    auto order = stableOrderOfKeys(original, BucketOrderLess{});
    std::vector<std::uint32_t> expectedIndices(order.begin(), order.end());
    CHECK(indices == expectedIndices);
}

TEST_CASE("sort custom record field comparator", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::vector<RecordKey>
        records{RecordKey{2u, 5}, RecordKey{1u, 9}, RecordKey{2u, -1}, RecordKey{1u, 2}, RecordKey{3u, 0}};
    auto original = records;
    auto view = alpaka::makeView(device, records.data(), alpaka::Vec<std::size_t, 1u>{records.size()});
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view, RecordPayloadLess{});
    alpaka::onHost::wait(queue);
    auto expected = sortedCopy(original, RecordPayloadLess{});
    REQUIRE(expected.size() == records.size());
    for(std::size_t i = 0u; i < records.size(); ++i)
    {
        CHECK(records[i].tag == expected[i].tag);
        CHECK(records[i].payload == expected[i].payload);
    }

    // Stable record sort by tag preserves payload order among equal tags.
    records = original;
    alpaka::sort::onHost::stableSort(queue, alpaka::exec::cpuSerial, view, RecordTagLess{});
    alpaka::onHost::wait(queue);
    auto stableExpected = sortedCopy(original, RecordTagLess{}, true);
    for(std::size_t i = 0u; i < records.size(); ++i)
    {
        CHECK(records[i].tag == stableExpected[i].tag);
        CHECK(records[i].payload == stableExpected[i].payload);
    }
}

TEST_CASE("sort nan last comparator", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    float const nan = std::numeric_limits<float>::quiet_NaN();
    float const inf = std::numeric_limits<float>::infinity();
    std::vector<float> values{nan, 2.0f, -inf, nan, 0.0f, inf, -1.0f, nan, -0.0f};
    auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{values.size()});

    auto original = values;
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view, NaNLastLess{});
    alpaka::onHost::wait(queue);
    auto expected = sortedCopy(original, NaNLastLess{});
    REQUIRE(values.size() == expected.size());
    for(std::size_t i = 0u; i < values.size(); ++i)
    {
        if(expected[i] != expected[i])
            CHECK(values[i] != values[i]);
        else
            CHECK(values[i] == expected[i]);
    }
    // All NaNs are at the end.
    for(std::size_t i = 0u; i < 6u; ++i)
        CHECK(values[i] == values[i]);
    for(std::size_t i = 6u; i < values.size(); ++i)
        CHECK(values[i] != values[i]);

    // Descending with NaN-last.
    values = original;
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view, NaNLastGreater{});
    alpaka::onHost::wait(queue);
    auto expectedGreater = sortedCopy(original, NaNLastGreater{});
    for(std::size_t i = 0u; i < values.size(); ++i)
    {
        if(expectedGreater[i] != expectedGreater[i])
            CHECK(values[i] != values[i]);
        else
            CHECK(values[i] == expectedGreater[i]);
    }

    // Stable argsort with NaN-last preserves original order among NaNs.
    values = original;
    std::vector<std::uint32_t> indices(values.size(), 0u);
    auto idxView = alpaka::makeView(device, indices.data(), alpaka::Vec<std::size_t, 1u>{indices.size()});
    alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::cpuSerial, view, idxView, NaNLastLess{});
    alpaka::onHost::wait(queue);
    auto expectedOrder = stableOrderOfKeys(original, NaNLastLess{});
    std::vector<std::uint32_t> expectedIdx(expectedOrder.begin(), expectedOrder.end());
    CHECK(indices == expectedIdx);
}

TEST_CASE("sort signed zero equivalence and stability", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    float const negZero = -0.0f;
    float const posZero = 0.0f;
    std::vector<float> values{posZero, 1.0f, negZero, posZero, -1.0f, negZero};
    auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{values.size()});

    // Stable argsort must keep original order among zeros (which are equivalent under std::less).
    std::vector<std::uint32_t> indices(values.size(), 0u);
    auto idxView = alpaka::makeView(device, indices.data(), alpaka::Vec<std::size_t, 1u>{indices.size()});
    alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::cpuSerial, view, idxView);
    alpaka::onHost::wait(queue);
    std::vector<float> const originalValues{posZero, 1.0f, negZero, posZero, -1.0f, negZero};
    // Expected stable order: -1, then zeros in original order [0,2,3,5], then 1.0.
    CHECK(indices == std::vector<std::uint32_t>{4u, 0u, 2u, 3u, 5u, 1u});
    // Signed zero bit patterns are preserved.
    CHECK(std::signbit(originalValues[0]) == false);
    CHECK(std::signbit(originalValues[2]) == true);
    CHECK(std::signbit(originalValues[3]) == false);
    CHECK(std::signbit(originalValues[5]) == true);

    // Stable sort of the values preserves zero ordering.
    alpaka::sort::onHost::stableSort(queue, alpaka::exec::cpuSerial, view);
    alpaka::onHost::wait(queue);
    REQUIRE(values.size() == 6u);
    CHECK(values[0] == -1.0f);
    CHECK(values[5] == 1.0f);
    CHECK(!std::signbit(values[1])); // original posZero at index 0
    CHECK(std::signbit(values[2])); // original negZero at index 2
    CHECK(!std::signbit(values[3])); // original posZero at index 3
    CHECK(std::signbit(values[4])); // original negZero at index 5
}

TEST_CASE("sort comparator copy lifetime", "[unit][sort][sort-serial]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::vector<int> values{5, 2, 8, 1, 9};
    auto view = alpaka::makeView(device, values.data(), alpaka::Vec<std::size_t, 1u>{values.size()});
    {
        OffsetComparator comparator{10};
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view, comparator);
    }
    // Comparator was copied into the queued task; original stack instance is gone.
    alpaka::onHost::wait(queue);
    CHECK(std::is_sorted(values.begin(), values.end()));
    CHECK((values == std::vector<int>{1, 2, 5, 8, 9}));
}
