/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "alpaka/sort/internal/utility.hpp"

namespace alpaka::sort::internal
{
    /** Whether the descriptor layout maps logical flat indices to contiguous memory offsets. */
    template<std::size_t T_Rank>
    [[nodiscard]] ALPAKA_FN_HOST_ACC constexpr bool isLogicallyContiguous(
        std::array<std::size_t, T_Rank> const& extents,
        std::array<std::size_t, T_Rank> const& strides) noexcept
    {
        for(std::size_t i = 0u; i < T_Rank; ++i)
        {
            if(extents[i] == 0u)
                return true;
        }
        std::uint64_t suffixProduct = 1u;
        for(std::size_t i = T_Rank; i-- > 0u;)
        {
            if(extents[i] > 1u)
            {
                if(static_cast<std::uint64_t>(strides[i]) != suffixProduct)
                    return false;
            }
            suffixProduct *= static_cast<std::uint64_t>(extents[i]);
        }
        return true;
    }

    /** Validated layout descriptor of a logical sorting operand.
     *
     * @tparam T_Value element type, cv-qualified (``T`` or ``T const``).
     * @tparam T_Rank compile-time rank.
     */
    template<typename T_Value, std::size_t T_Rank>
    struct ViewDescriptor
    {
        static_assert(T_Rank >= 1u, "alpaka::sort ViewDescriptor requires rank >= 1.");

        using value_type = T_Value;
        using element_type = std::remove_const_t<T_Value>;
        using pointer = std::add_pointer_t<T_Value>;
        using difference_type = std::ptrdiff_t;

        static constexpr std::size_t rank = T_Rank;
        static constexpr bool writable = !std::is_const_v<T_Value>;

        pointer data = nullptr;
        std::array<std::size_t, T_Rank> extents{};
        std::array<std::size_t, T_Rank> strides{};
        std::size_t count = 0u;
        bool contiguous = false;
        std::uintptr_t beginAddress = 0u;
        std::uintptr_t endAddress = 0u;

        /** Map a row-major logical flat index (last axis fastest) to an element offset. */
        [[nodiscard]] ALPAKA_FN_HOST_ACC constexpr std::size_t offset(std::size_t flat) const noexcept
        {
            std::size_t remaining = flat;
            std::size_t result = 0u;
            for(std::size_t i = T_Rank; i-- > 0u;)
            {
                if(extents[i] == 1u)
                    continue;
                std::size_t const coordinate = remaining % extents[i];
                remaining /= extents[i];
                result += coordinate * strides[i];
            }
            return result;
        }

        /** Number of independent slices along an axis (product of all other extents). */
        [[nodiscard]] ALPAKA_FN_HOST_ACC constexpr std::size_t sliceCount(unsigned axis) const noexcept
        {
            if(axis >= T_Rank)
                return 0u;
            std::size_t result = 1u;
            for(std::size_t i = 0u; i < T_Rank; ++i)
            {
                if(i != axis)
                    result *= extents[i];
            }
            return result;
        }

        /** Number of elements in one slice along an axis. */
        [[nodiscard]] ALPAKA_FN_HOST_ACC constexpr std::size_t sliceLength(unsigned axis) const noexcept
        {
            return axis < T_Rank ? extents[axis] : 0u;
        }

        /** Pointer to the first element of a slice, enumerating non-axis coordinates row-major. */
        [[nodiscard]] ALPAKA_FN_HOST_ACC constexpr pointer sliceBase(std::size_t sliceIndex, unsigned axis)
            const noexcept
        {
            if(axis >= T_Rank || data == nullptr)
                return data;
            std::size_t remaining = sliceIndex;
            std::size_t elementOffset = 0u;
            for(std::size_t i = T_Rank; i-- > 0u;)
            {
                if(i == axis)
                    continue;
                if(extents[i] == 0u)
                    return data;
                std::size_t const coordinate = remaining % extents[i];
                remaining /= extents[i];
                elementOffset += coordinate * strides[i];
            }
            return data + elementOffset;
        }

        template<unsigned T_Axis>
        [[nodiscard]] ALPAKA_FN_HOST_ACC constexpr pointer sliceBase(std::size_t sliceIndex) const noexcept
            requires(T_Axis < T_Rank)
        {
            return sliceBase(sliceIndex, T_Axis);
        }
    };

    /** Geometry of one axis-slice family. */
    struct SliceGeometry
    {
        std::size_t sliceCount = 0u;
        std::size_t sliceLength = 0u;
        std::size_t sliceStride = 0u;
        bool sliceContiguous = false;
    };

    /** Validate the product of all non-axis extents with checked arithmetic before slice planning. */
    template<unsigned T_Axis, typename T_Descriptor>
    [[nodiscard]] inline std::size_t checkedSliceCount(
        T_Descriptor const& descriptor,
        char const* opName,
        char const* operandName) requires(T_Axis < T_Descriptor::rank)
    {
        std::string const what = std::string{operandName} + " slice count along axis " + toText(T_Axis);
        std::uint64_t result = 1u;
        for(std::size_t axis = 0u; axis < T_Descriptor::rank; ++axis)
        {
            if(axis != T_Axis)
                result
                    = checkedMul(result, static_cast<std::uint64_t>(descriptor.extents[axis]), opName, what.c_str());
        }
        if(result > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            fail(opName, what + " overflows size_t.");
        return static_cast<std::size_t>(result);
    }

    template<unsigned T_Axis, typename T_Descriptor>
    [[nodiscard]] ALPAKA_FN_HOST_ACC constexpr SliceGeometry sliceGeometry(T_Descriptor const& descriptor) noexcept
        requires(T_Axis < T_Descriptor::rank)
    {
        SliceGeometry geometry{};
        geometry.sliceCount = descriptor.sliceCount(T_Axis);
        geometry.sliceLength = descriptor.extents[T_Axis];
        geometry.sliceStride = descriptor.strides[T_Axis];
        geometry.sliceContiguous = geometry.sliceLength <= 1u || geometry.sliceStride == 1u;
        return geometry;
    }

    template<unsigned T_Axis, typename T_Descriptor>
    [[nodiscard]] ALPAKA_FN_HOST_ACC constexpr typename T_Descriptor::pointer sliceBase(
        T_Descriptor const& descriptor,
        std::size_t sliceIndex) noexcept requires(T_Axis < T_Descriptor::rank)
    {
        return descriptor.template sliceBase<T_Axis>(sliceIndex);
    }

    /** Build and fully validate a view descriptor from an alpaka view on the caller thread. */
    template<Access T_Access, typename T_View>
    [[nodiscard]] auto makeViewDescriptor(T_View&& view, char const* opName, char const* operandName)
        -> ViewDescriptor<
            std::conditional_t<
                T_Access == Access::writable,
                detail::Value_t<T_View>,
                std::add_const_t<detail::Value_t<T_View>>>,
            detail::rank_v<T_View>>
    {
        constexpr std::size_t rank = detail::rank_v<T_View>;
        using Desc = ViewDescriptor<
            std::conditional_t<
                T_Access == Access::writable,
                detail::Value_t<T_View>,
                std::add_const_t<detail::Value_t<T_View>>>,
            rank>;
        using Element = typename Desc::element_type;
        using Value = typename Desc::value_type;

        static_assert(rank >= 1u, "alpaka::sort: zero-dimensional views are not supported.");
        static_assert(
            T_Access != Access::writable || !std::is_const_v<detail::Value_t<T_View>>,
            "alpaka::sort: writable sorting operands must have a non-const element type.");

        auto extentsVec = alpaka::onHost::getExtents(view);
        auto pitchesVec = alpaka::onHost::getPitches(view);
        auto* rawPointer = alpaka::onHost::data(std::forward<T_View>(view));

        using ExtentType = typename decltype(extentsVec)::value_type;
        using PitchType = typename decltype(pitchesVec)::value_type;

        std::string const operand{operandName};
        std::array<std::size_t, rank> extents{};
        std::array<std::size_t, rank> strides{};

        // V2a: extent extraction.
        for(std::size_t axis = 0u; axis < rank; ++axis)
        {
            auto const extent = extentsVec[axis];
            if constexpr(std::is_signed_v<ExtentType>)
            {
                if(extent < 0)
                    fail(
                        opName,
                        operand + " extent on axis " + toText(axis) + " is negative (" + toText(extent) + ").");
            }
            std::uint64_t const extent64 = static_cast<std::uint64_t>(extent);
            if(extent64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                fail(opName, operand + " extent on axis " + toText(axis) + " exceeds the size_t range.");
            extents[axis] = static_cast<std::size_t>(extent64);
        }

        // V2b: negative pitches.
        for(std::size_t axis = 0u; axis < rank; ++axis)
        {
            auto const pitch = pitchesVec[axis];
            if constexpr(std::is_signed_v<PitchType>)
            {
                if(pitch < 0)
                    fail(
                        opName,
                        operand + " pitch on axis " + toText(axis) + " is negative (" + toText(pitch)
                            + " bytes); negative strides are not supported.");
            }
        }

        // V2c: pitch divisibility. Singleton and zero-extent axes are canonicalized to zero stride below, so their
        // pitch carries no element alignment requirement.
        for(std::size_t axis = 0u; axis < rank; ++axis)
        {
            if(extents[axis] <= 1u)
                continue;
            auto const pitch = pitchesVec[axis];
            std::uint64_t const pitch64 = static_cast<std::uint64_t>(pitch);
            if(pitch64 % static_cast<std::uint64_t>(sizeof(Element)) != 0u)
                fail(
                    opName,
                    operand + " pitch on axis " + toText(axis) + " (" + toText(pitch)
                        + " bytes) is not a multiple of the element size (" + toText(sizeof(Element)) + " bytes).");
        }

        // V2d: zero/broadcast strides and stride canonicalization.
        for(std::size_t axis = 0u; axis < rank; ++axis)
        {
            auto const pitch = pitchesVec[axis];
            std::uint64_t const pitch64 = static_cast<std::uint64_t>(pitch);
            if(pitch64 == 0u)
            {
                if(extents[axis] > 1u)
                    fail(
                        opName,
                        operand + " requires a positive pitch on axis " + toText(axis)
                            + "; zero-stride or broadcast layouts are not supported.");
                strides[axis] = 0u;
            }
            else
            {
                std::uint64_t const stride64 = pitch64 / static_cast<std::uint64_t>(sizeof(Element));
                if(stride64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                    fail(opName, operand + " pitch arithmetic overflows size_t.");
                if(extents[axis] <= 1u)
                {
                    strides[axis] = 0u;
                }
                else
                {
                    std::string const what = operand + " element stride on axis " + toText(axis);
                    (void) checkedToDifference(stride64, opName, what.c_str());
                    strides[axis] = static_cast<std::size_t>(stride64);
                }
            }
        }

        // V2e: checked element count.
        std::uint64_t count64 = 1u;
        for(std::size_t axis = 0u; axis < rank; ++axis)
        {
            std::string const what = operand + " total element count";
            count64 = checkedMul(count64, static_cast<std::uint64_t>(extents[axis]), opName, what.c_str());
        }
        if(count64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            fail(opName, operand + " total element count overflows size_t.");
        std::size_t const count = static_cast<std::size_t>(count64);

        // V2f: non-overlap / row-major layout (only meaningful for non-empty descriptors).
        std::uint64_t fasterSpan = 0u;
        if(count > 0u)
        {
            for(std::size_t i = rank; i-- > 0u;)
            {
                if(extents[i] > 1u)
                {
                    std::uint64_t const stride = static_cast<std::uint64_t>(strides[i]);
                    if(stride <= fasterSpan)
                        fail(
                            opName,
                            operand + " has overlapping or non-row-major elements on axis " + toText(i)
                                + " (element stride " + toText(stride) + " does not exceed the span "
                                + toText(fasterSpan) + " of the faster axes).");
                    std::string const what = operand + " pitch arithmetic";
                    std::uint64_t const axisSpan
                        = checkedMul(static_cast<std::uint64_t>(extents[i] - 1u), stride, opName, what.c_str());
                    fasterSpan = checkedAdd(fasterSpan, axisSpan, opName, what.c_str());
                }
            }
        }

        // V2g: null/alignment, count range and byte span.
        std::uintptr_t const beginAddress = reinterpret_cast<std::uintptr_t>(rawPointer);
        std::uintptr_t endAddress = beginAddress;
        if(count > 0u)
        {
            if(rawPointer == nullptr)
                fail(opName, operand + " has null storage for " + toText(count) + " elements.");
            constexpr std::size_t alignment = alignof(Element);
            if(beginAddress % alignment != 0u)
                fail(opName, operand + " data pointer is not aligned to " + toText(alignment) + " bytes.");
            std::string const countWhat = operand + " element count";
            (void) checkedToDifference(count64, opName, countWhat.c_str());
            std::string const offsetWhat = operand + " element offset";
            (void) checkedToDifference(fasterSpan, opName, offsetWhat.c_str());
            std::string const spanWhat = operand + " byte span";
            std::uint64_t const spanElements = checkedAdd(1u, fasterSpan, opName, spanWhat.c_str());
            (void) checkedToDifference(spanElements, opName, offsetWhat.c_str());
            std::uint64_t const spanBytes64
                = checkedMul(spanElements, static_cast<std::uint64_t>(sizeof(Element)), opName, spanWhat.c_str());
            if(spanBytes64 > static_cast<std::uint64_t>(std::numeric_limits<std::uintptr_t>::max()))
                fail(opName, operand + " byte span overflows.");
            auto const spanBytes = static_cast<std::uintptr_t>(spanBytes64);
            if(spanBytes > std::numeric_limits<std::uintptr_t>::max() - beginAddress)
                fail(opName, operand + " address range wraps.");
            endAddress = beginAddress + spanBytes;
        }

        Desc descriptor{};
        descriptor.data = static_cast<Value*>(rawPointer);
        descriptor.extents = extents;
        descriptor.strides = strides;
        descriptor.count = count;
        descriptor.contiguous = isLogicallyContiguous(extents, strides);
        descriptor.beginAddress = beginAddress;
        descriptor.endAddress = endAddress;
        return descriptor;
    }

    /** Paired descriptors for key/value sorting. */
    template<typename T_KeyDesc, typename T_ValueDesc>
    struct KeyValueDescriptor
    {
        static_assert(
            T_KeyDesc::rank == T_ValueDesc::rank,
            "alpaka::sort: keys and values views must have the same rank.");
        static_assert(
            T_KeyDesc::writable && T_ValueDesc::writable,
            "alpaka::sort: keys and values must be writable views.");
        T_KeyDesc keys;
        T_ValueDesc values;
    };

    /** Paired descriptors for index sorting. */
    template<typename T_KeyDesc, typename T_IndexDesc>
    struct ArgsortDescriptor
    {
        static_assert(
            T_KeyDesc::rank == T_IndexDesc::rank,
            "alpaka::sort: keys and indices views must have the same rank.");
        static_assert(T_IndexDesc::writable, "alpaka::sort: indices must be a writable view.");
        static_assert(
            std::integral<typename T_IndexDesc::element_type>
                && !std::same_as<typename T_IndexDesc::element_type, bool>,
            "alpaka::sort: indices must have a non-bool integral element type.");
        static_assert(
            sizeof(typename T_IndexDesc::element_type) <= sizeof(std::uint64_t),
            "alpaka::sort: index types wider than 64 bits are not supported.");
        T_KeyDesc keys;
        T_IndexDesc indices;
    };

    /** Reject paired descriptors with any differing logical extent (including empty shapes). */
    template<typename T_A, typename T_B>
    inline void validateSameShape(T_A const& a, char const* aName, T_B const& b, char const* bName, char const* opName)
    {
        static_assert(T_A::rank == T_B::rank);
        for(std::size_t axis = 0u; axis < T_A::rank; ++axis)
        {
            if(a.extents[axis] != b.extents[axis])
                fail(
                    opName,
                    std::string{aName} + " and " + bName + " shapes do not match on axis " + toText(axis) + " ("
                        + toText(a.extents[axis]) + " vs " + toText(b.extents[axis]) + ").");
        }
    }

    /** Conservatively reject two operands whose bounding byte intervals intersect. */
    template<typename T_A, typename T_B>
    inline void validateNoOperandOverlap(T_A const& a, T_B const& b, char const* opName, char const* message)
    {
        if(a.count == 0u || b.count == 0u)
            return;
        bool const intersects = !(a.endAddress <= b.beginAddress || b.endAddress <= a.beginAddress);
        if(intersects)
            fail(opName, message);
    }

    /** Validate that a non-bool integral index type can represent 0..maxIndex. */
    template<typename T_Index>
    inline void validateIndexRange(std::uint64_t maxIndex, char const* opName)
    {
        using Index = std::remove_const_t<T_Index>;
        std::uint64_t const maxRepresentable = static_cast<std::uint64_t>(std::numeric_limits<Index>::max());
        if(maxIndex > maxRepresentable)
            fail(
                opName,
                "index type " + toText(sizeof(Index) * 8u) + "-bit "
                    + (std::is_signed_v<Index> ? "signed" : "unsigned") + " cannot represent the largest index "
                    + toText(maxIndex) + "; use a wider index type.");
    }
} // namespace alpaka::sort::internal
