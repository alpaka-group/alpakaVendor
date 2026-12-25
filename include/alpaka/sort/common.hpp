/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <alpaka/alpaka.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace alpaka::sort
{
    /** Compile-time axis selector for the along-axis sorting variants.
     *
     * Axis indices are zero based and follow the alpaka vector layout: the last axis is the fastest (row-major)
     * dimension.
     */
    template<unsigned AxisIndex>
    struct Axis
    {
    };

    /** Transparent ascending comparator that compares values with ``operator<``.
     *
     * Precondition: the input contains no NaN values for floating-point element types. IEEE NaN compares false
     * against every value, so a strict weak ordering is violated and sorting results are unspecified. Use a
     * NaN-aware comparator such as the NaN-last example in the sorting documentation when NaNs may be present.
     */
    struct Less
    {
        using is_transparent = void;

        template<typename T, typename U>
        ALPAKA_FN_HOST_ACC constexpr bool operator()(T const& a, U const& b) const noexcept(noexcept(a < b))
        {
            return a < b;
        }
    };

    /** Transparent descending comparator that compares values with ``operator>``.
     *
     * Precondition: the input contains no NaN values for floating-point element types. Use a NaN-aware comparator
     * such as the NaN-last example in the sorting documentation when NaNs may be present.
     */
    struct Greater
    {
        using is_transparent = void;

        template<typename T, typename U>
        ALPAKA_FN_HOST_ACC constexpr bool operator()(T const& a, U const& b) const noexcept(noexcept(a > b))
        {
            return a > b;
        }
    };

    /** Recommended default index type for argsort examples and helper allocations. */
    using DefaultIndex = std::uint64_t;

    namespace detail
    {
        /** Any alpaka mdspan-like view usable as a sorting operand. */
        template<typename T>
        concept SortView = alpaka::concepts::IMdSpan<std::remove_cvref_t<T>>;

        /** Element type of a view, preserving cv-qualifiers. */
        template<typename T_View>
        using Value_t = alpaka::GetValueType_t<std::remove_cvref_t<T_View>>;

        /** Element type of a view without cv-qualifiers. */
        template<typename T_View>
        using Element_t = std::remove_cv_t<Value_t<T_View>>;

        /** Compile-time rank of a view. */
        template<typename T_View>
        inline constexpr std::size_t rank_v = std::remove_cvref_t<T_View>::dim();

        /** Trivially copyable, non-void, destructible value type. */
        template<typename T>
        concept SortElement = !std::is_void_v<T> && std::is_trivially_copyable_v<std::remove_cv_t<T>>;

        /** Writable non-bool integral index type. */
        template<typename T>
        concept SortIndex = std::integral<std::remove_cv_t<T>> && !std::same_as<std::remove_cv_t<T>, bool>
                            && SortElement<std::remove_cv_t<T>>;

        /** Comparator that can be copied and invoked on two const key references. */
        template<typename T, typename T_Key>
        concept SortCompare = std::copy_constructible<std::remove_cvref_t<T>>
                              && std::invocable<std::remove_cvref_t<T> const&, T_Key const&, T_Key const&>;
    } // namespace detail
} // namespace alpaka::sort
