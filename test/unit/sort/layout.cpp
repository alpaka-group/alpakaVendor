/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/sort/internal/iterator.hpp>
#include <alpaka/sort/internal/layout.hpp>

#include <algorithm>
#include <alpakaTest/sortHelpers.hpp>
#include <array>
#include <cstddef>
#include <iterator>
#include <type_traits>
#include <vector>

using namespace alpakaVendor::test::sort;

namespace
{
    template<typename T>
    auto makeContiguousView(auto& device, std::vector<T>& storage, alpaka::Vec<std::size_t, 1u> extents)
    {
        return alpaka::makeView(device, storage.data(), extents);
    }
} // namespace

TEST_CASE("sort layout logical offset mapping", "[unit][sort][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    using namespace alpaka::sort::internal;

    // 1D contiguous.
    {
        std::vector<int> storage(5u, 0);
        auto view = makeContiguousView(device, storage, alpaka::Vec<std::size_t, 1u>{5u});
        auto descriptor = makeViewDescriptor<Access::writable>(view, "test", "data");
        REQUIRE(descriptor.rank == 1u);
        CHECK(descriptor.count == 5u);
        CHECK(descriptor.contiguous);
        for(std::size_t i = 0u; i < 5u; ++i)
            CHECK(descriptor.offset(i) == i);
    }

    // 2D padded row pitch.
    {
        constexpr std::size_t rows = 3u;
        constexpr std::size_t cols = 4u;
        constexpr std::size_t pitch = 7u;
        std::vector<int> storage(rows * pitch, 0);
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        auto view = alpaka::makeView(device, storage.data(), Vec2{rows, cols}, Vec2{pitch * sizeof(int), sizeof(int)});
        auto descriptor = makeViewDescriptor<Access::writable>(view, "test", "data");
        REQUIRE(descriptor.count == rows * cols);
        CHECK(!descriptor.contiguous);
        std::size_t flat = 0u;
        for(std::size_t r = 0u; r < rows; ++r)
        {
            for(std::size_t c = 0u; c < cols; ++c)
            {
                CHECK(descriptor.offset(flat) == r * pitch + c);
                ++flat;
            }
        }
        CHECK(descriptor.offset(0u) == 0u);
        CHECK(descriptor.offset(rows * cols - 1u) == (rows - 1u) * pitch + cols - 1u);
    }

    // 3D padded plane pitch and singleton dimension.
    {
        using Vec3 = alpaka::Vec<std::size_t, 3u>;
        constexpr std::size_t d0 = 2u;
        constexpr std::size_t d1 = 3u;
        constexpr std::size_t d2 = 4u;
        constexpr std::size_t rowPitch = 6u;
        constexpr std::size_t planePitch = 3u * rowPitch + 2u;
        std::vector<int> storage(d0 * planePitch, 0);
        auto view = alpaka::makeView(
            device,
            storage.data(),
            Vec3{d0, d1, d2},
            Vec3{planePitch * sizeof(int), rowPitch * sizeof(int), sizeof(int)});
        auto descriptor = makeViewDescriptor<Access::writable>(view, "test", "data");
        CHECK(!descriptor.contiguous);
        std::size_t flat = 0u;
        for(std::size_t a = 0u; a < d0; ++a)
        {
            for(std::size_t b = 0u; b < d1; ++b)
            {
                for(std::size_t c = 0u; c < d2; ++c)
                {
                    CHECK(descriptor.offset(flat) == a * planePitch + b * rowPitch + c);
                    ++flat;
                }
            }
        }

        using VecS = alpaka::Vec<std::size_t, 3u>;
        auto singletonView = alpaka::makeView(
            device,
            storage.data(),
            VecS{1u, 3u, 4u},
            VecS{999u * sizeof(int), 4u * sizeof(int), sizeof(int)});
        auto singletonDescriptor = makeViewDescriptor<Access::writable>(singletonView, "test", "data");
        CHECK(singletonDescriptor.strides[0] == 0u);
        CHECK(singletonDescriptor.strides[1] == 4u);
        CHECK(singletonDescriptor.count == 12u);
        CHECK(singletonDescriptor.offset(3u) == 3u);
        CHECK(singletonDescriptor.contiguous);
    }

    // 4D contiguous mapping equals flat index.
    {
        using Vec4 = alpaka::Vec<std::size_t, 4u>;
        constexpr std::size_t n = 2u * 3u * 2u * 5u;
        std::vector<int> storage(n, 0);
        auto view = alpaka::makeView(device, storage.data(), Vec4{2u, 3u, 2u, 5u});
        auto descriptor = makeViewDescriptor<Access::writable>(view, "test", "data");
        CHECK(descriptor.contiguous);
        for(std::size_t flat = 0u; flat < n; ++flat)
            CHECK(descriptor.offset(flat) == flat);
    }
}

TEST_CASE("sort layout contiguity predicate", "[unit][sort][sort-layout]")
{
    using namespace alpaka::sort::internal;
    CHECK(isLogicallyContiguous<1>({5u}, {1u}));
    CHECK(isLogicallyContiguous<2>({3u, 4u}, {4u, 1u}));
    CHECK(isLogicallyContiguous<3>({2u, 3u, 4u}, {12u, 4u, 1u}));
    CHECK(isLogicallyContiguous<2>({1u, 4u}, {0u, 1u}));
    CHECK(isLogicallyContiguous<2>({0u, 4u}, {99u, 1u}));
    CHECK(isLogicallyContiguous<3>({2u, 1u, 3u}, {3u, 0u, 1u}));
    CHECK(!isLogicallyContiguous<2>({3u, 4u}, {5u, 1u}));
    CHECK(!isLogicallyContiguous<3>({2u, 3u, 4u}, {13u, 4u, 1u}));
    CHECK(!isLogicallyContiguous<2>({3u, 4u}, {1u, 1u}));

    auto device = alpaka::onHost::makeHostDevice();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    std::vector<int> storage(3u * 5u, 0);
    auto padded = alpaka::makeView(device, storage.data(), Vec2{3u, 4u}, Vec2{5u * sizeof(int), sizeof(int)});
    auto paddedDesc = makeViewDescriptor<Access::writable>(padded, "test", "data");
    CHECK(!paddedDesc.contiguous);
}

TEST_CASE("sort layout stride and logical iterators", "[unit][sort][sort-layout]")
{
    using namespace alpaka::sort::internal;
    static_assert(std::random_access_iterator<StridedIterator<int>>);
    static_assert(std::random_access_iterator<LogicalIterator<int, 2u>>);
    using ZipIt = ZipIterator<int*, long*>;
    static_assert(std::random_access_iterator<ZipIt>);
    static_assert(std::permutable<ZipIt>);

    std::array<int, 8> storage{0, 1, 2, 3, 4, 5, 6, 7};
    StridedIterator<int> first{storage.data(), 2, 0};
    StridedIterator<int> last{storage.data(), 2, 4};
    CHECK(last - first == 4);
    CHECK(first[0] == 0);
    CHECK(first[2] == 4);
    CHECK(*(first + 3) == 6);
    CHECK(*(3 + first) == 6);
    CHECK(++first == StridedIterator<int>{storage.data(), 2, 1});
    CHECK(first++ == StridedIterator<int>{storage.data(), 2, 1});
    CHECK(first == StridedIterator<int>{storage.data(), 2, 2});
    CHECK(--first == StridedIterator<int>{storage.data(), 2, 1});
    CHECK(first-- == StridedIterator<int>{storage.data(), 2, 1});
    CHECK(first == StridedIterator<int>{storage.data(), 2, 0});
    first += 2;
    CHECK(*first == 4);
    first -= 1;
    CHECK(*first == 2);
    auto swapped = first;
    std::iter_swap(swapped, last - 1);
    CHECK(storage[2] == 6);
    CHECK(storage[6] == 2);

    // Logical iterator over a padded 2D view.
    auto device = alpaka::onHost::makeHostDevice();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    std::vector<int> matrix(2u * 5u, -1);
    for(std::size_t r = 0u; r < 2u; ++r)
        for(std::size_t c = 0u; c < 3u; ++c)
            matrix[r * 5u + c] = static_cast<int>(r * 10u + c);
    auto view = alpaka::makeView(device, matrix.data(), Vec2{2u, 3u}, Vec2{5u * sizeof(int), sizeof(int)});
    auto descriptor = makeViewDescriptor<Access::writable>(view, "test", "data");
    LogicalIterator<int, 2u> begin{descriptor, 0};
    LogicalIterator<int, 2u> end = begin + static_cast<std::ptrdiff_t>(descriptor.count);
    CHECK(end - begin == 6);
    std::vector<int> read;
    for(auto it = begin; it != end; ++it)
        read.push_back(*it);
    CHECK(read == std::vector<int>{0, 1, 2, 10, 11, 12});
    CHECK(begin[5] == 12);
    CHECK(*(begin + 3) == 10);
    std::sort(begin, end, std::greater<int>{});
    CHECK(readLogical(view) == std::vector<int>{12, 11, 10, 2, 1, 0});

    // Zip iterator swap and sort.
    std::array<int, 4> keys{3, 1, 2, 1};
    std::array<long, 4> values{30, 10, 20, 11};
    ZipIt zipBegin{keys.data(), values.data()};
    ZipIt zipEnd{keys.data() + 4, values.data() + 4};
    CHECK(zipEnd - zipBegin == 4);
    std::stable_sort(zipBegin, zipEnd, [](auto const& a, auto const& b) { return a.key < b.key; });
    CHECK((keys == std::array<int, 4>{1, 1, 2, 3}));
    CHECK((values == std::array<long, 4>{10, 11, 20, 30}));
    auto zipRef = *zipBegin;
    auto zipValue = static_cast<ZipValue<int, long>>(zipRef);
    CHECK(zipValue.key == 1);
    CHECK(zipValue.value == 10);
    zipRef = ZipValue<int, long>{7, 70};
    CHECK(keys[0] == 7);
    CHECK(values[0] == 70);
}

TEST_CASE("sort layout slice enumeration", "[unit][sort][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    using namespace alpaka::sort::internal;

    // 2D padded matrix all axes.
    {
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        constexpr std::size_t rows = 2u;
        constexpr std::size_t cols = 3u;
        constexpr std::size_t pitch = 5u;
        std::vector<int> storage(rows * pitch, 0);
        auto view = alpaka::makeView(device, storage.data(), Vec2{rows, cols}, Vec2{pitch * sizeof(int), sizeof(int)});
        auto descriptor = makeViewDescriptor<Access::writable>(view, "test", "data");

        auto geomLast = sliceGeometry<1u>(descriptor);
        CHECK(geomLast.sliceCount == 2u);
        CHECK(geomLast.sliceLength == 3u);
        CHECK(geomLast.sliceStride == 1u);
        CHECK(geomLast.sliceContiguous);
        CHECK(sliceBase<1u>(descriptor, 0u) == storage.data());
        CHECK(sliceBase<1u>(descriptor, 1u) == storage.data() + pitch);

        auto geomFirst = sliceGeometry<0u>(descriptor);
        CHECK(geomFirst.sliceCount == 3u);
        CHECK(geomFirst.sliceLength == 2u);
        CHECK(geomFirst.sliceStride == pitch);
        CHECK(!geomFirst.sliceContiguous);
        CHECK(sliceBase<0u>(descriptor, 0u) == storage.data());
        CHECK(sliceBase<0u>(descriptor, 1u) == storage.data() + 1);
        CHECK(sliceBase<0u>(descriptor, 2u) == storage.data() + 2);
    }

    // 3D all axes.
    {
        using Vec3 = alpaka::Vec<std::size_t, 3u>;
        constexpr std::size_t d0 = 2u;
        constexpr std::size_t d1 = 2u;
        constexpr std::size_t d2 = 3u;
        std::vector<int> storage(d0 * d1 * d2, 0);
        auto view = alpaka::makeView(device, storage.data(), Vec3{d0, d1, d2});
        auto descriptor = makeViewDescriptor<Access::writable>(view, "test", "data");
        auto g0 = sliceGeometry<0u>(descriptor);
        CHECK(g0.sliceCount == 6u);
        CHECK(g0.sliceLength == 2u);
        CHECK(!g0.sliceContiguous);
        auto g1 = sliceGeometry<1u>(descriptor);
        CHECK(g1.sliceCount == 6u);
        CHECK(g1.sliceLength == 2u);
        auto g2 = sliceGeometry<2u>(descriptor);
        CHECK(g2.sliceCount == 4u);
        CHECK(g2.sliceLength == 3u);
        CHECK(g2.sliceContiguous);
        for(std::size_t s = 0u; s < 4u; ++s)
            CHECK(sliceBase<2u>(descriptor, s) == storage.data() + s * 3u);
        for(std::size_t s = 0u; s < 6u; ++s)
        {
            std::size_t const expectedOffset = (s / 3u) * 6u + (s % 3u);
            CHECK(sliceBase<1u>(descriptor, s) == storage.data() + expectedOffset);
        }
    }

    // Length-one axis and zero extents.
    {
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        std::vector<int> storage(3u, 0);
        auto row = alpaka::makeView(device, storage.data(), Vec2{1u, 3u});
        auto desc = makeViewDescriptor<Access::writable>(row, "test", "data");
        auto g = sliceGeometry<0u>(desc);
        CHECK(g.sliceCount == 3u);
        CHECK(g.sliceLength == 1u);
        CHECK(g.sliceStride == 0u);
        CHECK(g.sliceContiguous);

        std::vector<int> emptyStorage(8u, 0);
        auto empty = alpaka::makeView(device, emptyStorage.data(), Vec2{0u, 3u}, Vec2{3u * sizeof(int), sizeof(int)});
        auto emptyDesc = makeViewDescriptor<Access::writable>(empty, "test", "data");
        CHECK(emptyDesc.count == 0u);
        CHECK(emptyDesc.beginAddress == emptyDesc.endAddress);
        auto ge = sliceGeometry<0u>(emptyDesc);
        CHECK(ge.sliceCount == 3u);
        CHECK(ge.sliceLength == 0u);
        auto ge1 = sliceGeometry<1u>(emptyDesc);
        CHECK(ge1.sliceCount == 0u);
        CHECK(ge1.sliceLength == 3u);
    }
}

TEST_CASE("sort layout descriptor invariants", "[unit][sort][sort-layout]")
{
    auto device = alpaka::onHost::makeHostDevice();
    using namespace alpaka::sort::internal;
    using Vec2 = alpaka::Vec<std::size_t, 2u>;

    std::vector<int> storage(3u * 5u, 0);
    auto padded = alpaka::makeView(device, storage.data(), Vec2{3u, 4u}, Vec2{5u * sizeof(int), sizeof(int)});
    auto descriptor = makeViewDescriptor<Access::writable>(padded, "test", "data");
    CHECK(descriptor.count == 12u);
    CHECK(descriptor.strides[0] == 5u);
    CHECK(descriptor.strides[1] == 1u);
    CHECK(descriptor.beginAddress == reinterpret_cast<std::uintptr_t>(storage.data()));
    // span elements = 1 + 2*5 + 3*1 = 14 elements = 56 bytes.
    CHECK(descriptor.endAddress - descriptor.beginAddress == 14u * sizeof(int));

    // Singleton axis stride is canonicalized to zero.
    auto singleton = alpaka::makeView(device, storage.data(), Vec2{1u, 4u}, Vec2{5u * sizeof(int), sizeof(int)});
    auto singletonDesc = makeViewDescriptor<Access::writable>(singleton, "test", "data");
    CHECK(singletonDesc.strides[0] == 0u);
    CHECK(singletonDesc.strides[1] == 1u);
    CHECK(singletonDesc.contiguous);

    // Read-only descriptor forces a const element type.
    std::vector<int> const constStorage{1, 2, 3};
    auto constView = alpaka::makeView(device, constStorage.data(), alpaka::Vec<std::size_t, 1u>{3u});
    auto constDesc = makeViewDescriptor<Access::readOnly>(constView, "test", "keys");
    static_assert(!decltype(constDesc)::writable);
    static_assert(std::is_const_v<typename decltype(constDesc)::value_type>);
    CHECK(constDesc.count == 3u);
}
