/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <concepts>
#include <cstddef>
#include <iterator>
#include <type_traits>
#include <utility>

#include "alpaka/sort/internal/layout.hpp"

namespace alpaka::sort::internal
{
    /** Constant-stride random-access iterator over a single slice. */
    template<typename T_Value>
    struct StridedIterator
    {
        using value_type = std::remove_const_t<T_Value>;
        using reference = T_Value&;
        using pointer = T_Value*;
        using difference_type = std::ptrdiff_t;
        using iterator_category = std::random_access_iterator_tag;
        using iterator_concept = std::random_access_iterator_tag;

        T_Value* base = nullptr;
        difference_type stride = 0;
        difference_type pos = 0;

        [[nodiscard]] ALPAKA_FN_HOST_ACC reference operator*() const noexcept
        {
            return base[pos * stride];
        }

        [[nodiscard]] ALPAKA_FN_HOST_ACC reference operator[](difference_type n) const noexcept
        {
            return base[(pos + n) * stride];
        }

        ALPAKA_FN_HOST_ACC StridedIterator& operator++() noexcept
        {
            ++pos;
            return *this;
        }

        ALPAKA_FN_HOST_ACC StridedIterator operator++(int) noexcept
        {
            StridedIterator copy{*this};
            ++pos;
            return copy;
        }

        ALPAKA_FN_HOST_ACC StridedIterator& operator--() noexcept
        {
            --pos;
            return *this;
        }

        ALPAKA_FN_HOST_ACC StridedIterator operator--(int) noexcept
        {
            StridedIterator copy{*this};
            --pos;
            return copy;
        }

        ALPAKA_FN_HOST_ACC StridedIterator& operator+=(difference_type n) noexcept
        {
            pos += n;
            return *this;
        }

        ALPAKA_FN_HOST_ACC StridedIterator& operator-=(difference_type n) noexcept
        {
            pos -= n;
            return *this;
        }

        friend ALPAKA_FN_HOST_ACC StridedIterator operator+(StridedIterator iterator, difference_type n) noexcept
        {
            iterator.pos += n;
            return iterator;
        }

        friend ALPAKA_FN_HOST_ACC StridedIterator operator+(difference_type n, StridedIterator iterator) noexcept
        {
            iterator.pos += n;
            return iterator;
        }

        friend ALPAKA_FN_HOST_ACC StridedIterator operator-(StridedIterator iterator, difference_type n) noexcept
        {
            iterator.pos -= n;
            return iterator;
        }

        friend ALPAKA_FN_HOST_ACC difference_type operator-(
            StridedIterator const& lhs,
            StridedIterator const& rhs) noexcept
        {
            return lhs.pos - rhs.pos;
        }

        friend ALPAKA_FN_HOST_ACC bool operator==(StridedIterator const& lhs, StridedIterator const& rhs) noexcept
        {
            return lhs.pos == rhs.pos;
        }

        friend ALPAKA_FN_HOST_ACC bool operator!=(StridedIterator const& lhs, StridedIterator const& rhs) noexcept
        {
            return lhs.pos != rhs.pos;
        }

        friend ALPAKA_FN_HOST_ACC bool operator<(StridedIterator const& lhs, StridedIterator const& rhs) noexcept
        {
            return lhs.pos < rhs.pos;
        }

        friend ALPAKA_FN_HOST_ACC bool operator<=(StridedIterator const& lhs, StridedIterator const& rhs) noexcept
        {
            return lhs.pos <= rhs.pos;
        }

        friend ALPAKA_FN_HOST_ACC bool operator>(StridedIterator const& lhs, StridedIterator const& rhs) noexcept
        {
            return lhs.pos > rhs.pos;
        }

        friend ALPAKA_FN_HOST_ACC bool operator>=(StridedIterator const& lhs, StridedIterator const& rhs) noexcept
        {
            return lhs.pos >= rhs.pos;
        }
    };

    /** Random-access iterator implementing the row-major logical mapping of a descriptor. */
    template<typename T_Value, std::size_t T_Rank>
    struct LogicalIterator
    {
        using value_type = std::remove_const_t<T_Value>;
        using reference = T_Value&;
        using pointer = T_Value*;
        using difference_type = std::ptrdiff_t;
        using iterator_category = std::random_access_iterator_tag;
        using iterator_concept = std::random_access_iterator_tag;

        ViewDescriptor<T_Value, T_Rank> layout{};
        difference_type pos = 0;

        [[nodiscard]] ALPAKA_FN_HOST_ACC reference operator*() const noexcept
        {
            return layout.data[layout.offset(static_cast<std::size_t>(pos))];
        }

        [[nodiscard]] ALPAKA_FN_HOST_ACC reference operator[](difference_type n) const noexcept
        {
            return *(*this + n);
        }

        ALPAKA_FN_HOST_ACC LogicalIterator& operator++() noexcept
        {
            ++pos;
            return *this;
        }

        ALPAKA_FN_HOST_ACC LogicalIterator operator++(int) noexcept
        {
            LogicalIterator copy{*this};
            ++pos;
            return copy;
        }

        ALPAKA_FN_HOST_ACC LogicalIterator& operator--() noexcept
        {
            --pos;
            return *this;
        }

        ALPAKA_FN_HOST_ACC LogicalIterator operator--(int) noexcept
        {
            LogicalIterator copy{*this};
            --pos;
            return copy;
        }

        ALPAKA_FN_HOST_ACC LogicalIterator& operator+=(difference_type n) noexcept
        {
            pos += n;
            return *this;
        }

        ALPAKA_FN_HOST_ACC LogicalIterator& operator-=(difference_type n) noexcept
        {
            pos -= n;
            return *this;
        }

        friend ALPAKA_FN_HOST_ACC LogicalIterator operator+(LogicalIterator iterator, difference_type n) noexcept
        {
            iterator.pos += n;
            return iterator;
        }

        friend ALPAKA_FN_HOST_ACC LogicalIterator operator+(difference_type n, LogicalIterator iterator) noexcept
        {
            iterator.pos += n;
            return iterator;
        }

        friend ALPAKA_FN_HOST_ACC LogicalIterator operator-(LogicalIterator iterator, difference_type n) noexcept
        {
            iterator.pos -= n;
            return iterator;
        }

        friend ALPAKA_FN_HOST_ACC difference_type operator-(
            LogicalIterator const& lhs,
            LogicalIterator const& rhs) noexcept
        {
            return lhs.pos - rhs.pos;
        }

        friend ALPAKA_FN_HOST_ACC bool operator==(LogicalIterator const& lhs, LogicalIterator const& rhs) noexcept
        {
            return lhs.pos == rhs.pos;
        }

        friend ALPAKA_FN_HOST_ACC bool operator!=(LogicalIterator const& lhs, LogicalIterator const& rhs) noexcept
        {
            return lhs.pos != rhs.pos;
        }

        friend ALPAKA_FN_HOST_ACC bool operator<(LogicalIterator const& lhs, LogicalIterator const& rhs) noexcept
        {
            return lhs.pos < rhs.pos;
        }

        friend ALPAKA_FN_HOST_ACC bool operator<=(LogicalIterator const& lhs, LogicalIterator const& rhs) noexcept
        {
            return lhs.pos <= rhs.pos;
        }

        friend ALPAKA_FN_HOST_ACC bool operator>(LogicalIterator const& lhs, LogicalIterator const& rhs) noexcept
        {
            return lhs.pos > rhs.pos;
        }

        friend ALPAKA_FN_HOST_ACC bool operator>=(LogicalIterator const& lhs, LogicalIterator const& rhs) noexcept
        {
            return lhs.pos >= rhs.pos;
        }
    };

    /** Value snapshot produced when dereferencing a ZipIterator. */
    template<typename T_Key, typename T_Value>
    struct ZipValue
    {
        T_Key key;
        T_Value value;
    };

    /** Proxy reference exposing paired key/value references. */
    template<typename T_KeyReference, typename T_ValueReference>
    struct ZipReference
    {
        using key_value_type = std::remove_cvref_t<T_KeyReference>;
        using mapped_value_type = std::remove_cvref_t<T_ValueReference>;
        using value_type = ZipValue<key_value_type, mapped_value_type>;

        T_KeyReference key;
        T_ValueReference value;

        ALPAKA_FN_HOST_ACC constexpr ZipReference(T_KeyReference key_, T_ValueReference value_)
            : key(key_)
            , value(value_)
        {
        }

        ALPAKA_FN_HOST_ACC constexpr ZipReference(ZipReference const& other) : key(other.key), value(other.value)
        {
        }

        ALPAKA_FN_HOST_ACC ZipReference const& operator=(ZipReference const& other) const
        {
            key = other.key;
            value = other.value;
            return *this;
        }

        ALPAKA_FN_HOST_ACC ZipReference const& operator=(value_type const& other) const
        {
            key = other.key;
            value = other.value;
            return *this;
        }

        ALPAKA_FN_HOST_ACC ZipReference const& operator=(value_type&& other) const
        {
            key = other.key;
            value = other.value;
            return *this;
        }

        [[nodiscard]] ALPAKA_FN_HOST_ACC operator value_type() const
        {
            return value_type{key, value};
        }
    };

    template<typename T_KeyReference, typename T_ValueReference>
    ALPAKA_FN_HOST_ACC inline void swap(
        ZipReference<T_KeyReference, T_ValueReference> lhs,
        ZipReference<T_KeyReference, T_ValueReference> rhs) noexcept
    {
        using std::swap;
        swap(lhs.key, rhs.key);
        swap(lhs.value, rhs.value);
    }

    /** Random-access iterator zipping key and value iterators in lockstep. */
    template<typename T_KeyIt, typename T_ValueIt>
    struct ZipIterator
    {
        using key_reference = decltype(*std::declval<T_KeyIt const&>());
        using value_reference = decltype(*std::declval<T_ValueIt const&>());
        using reference = ZipReference<key_reference, value_reference>;
        using value_type = ZipValue<std::remove_const_t<std::iter_value_t<T_KeyIt>>, std::iter_value_t<T_ValueIt>>;
        using difference_type = std::ptrdiff_t;
        using pointer = void;
        using iterator_category = std::random_access_iterator_tag;
        using iterator_concept = std::random_access_iterator_tag;

        T_KeyIt keys{};
        T_ValueIt values{};

        [[nodiscard]] ALPAKA_FN_HOST_ACC reference operator*() const
        {
            return reference{*keys, *values};
        }

        [[nodiscard]] ALPAKA_FN_HOST_ACC reference operator[](difference_type n) const
        {
            return *(*this + n);
        }

        ALPAKA_FN_HOST_ACC ZipIterator& operator++()
        {
            ++keys;
            ++values;
            return *this;
        }

        ALPAKA_FN_HOST_ACC ZipIterator operator++(int)
        {
            ZipIterator copy{*this};
            ++keys;
            ++values;
            return copy;
        }

        ALPAKA_FN_HOST_ACC ZipIterator& operator--()
        {
            --keys;
            --values;
            return *this;
        }

        ALPAKA_FN_HOST_ACC ZipIterator operator--(int)
        {
            ZipIterator copy{*this};
            --keys;
            --values;
            return copy;
        }

        ALPAKA_FN_HOST_ACC ZipIterator& operator+=(difference_type n)
        {
            keys += n;
            values += n;
            return *this;
        }

        ALPAKA_FN_HOST_ACC ZipIterator& operator-=(difference_type n)
        {
            keys -= n;
            values -= n;
            return *this;
        }

        friend ALPAKA_FN_HOST_ACC ZipIterator operator+(ZipIterator iterator, difference_type n)
        {
            iterator += n;
            return iterator;
        }

        friend ALPAKA_FN_HOST_ACC ZipIterator operator+(difference_type n, ZipIterator iterator)
        {
            iterator += n;
            return iterator;
        }

        friend ALPAKA_FN_HOST_ACC ZipIterator operator-(ZipIterator iterator, difference_type n)
        {
            iterator -= n;
            return iterator;
        }

        friend ALPAKA_FN_HOST_ACC difference_type operator-(ZipIterator const& lhs, ZipIterator const& rhs)
        {
            return lhs.keys - rhs.keys;
        }

        friend ALPAKA_FN_HOST_ACC bool operator==(ZipIterator const& lhs, ZipIterator const& rhs)
        {
            return lhs.keys == rhs.keys;
        }

        friend ALPAKA_FN_HOST_ACC bool operator!=(ZipIterator const& lhs, ZipIterator const& rhs)
        {
            return !(lhs == rhs);
        }

        friend ALPAKA_FN_HOST_ACC bool operator<(ZipIterator const& lhs, ZipIterator const& rhs)
        {
            return lhs.keys < rhs.keys;
        }

        friend ALPAKA_FN_HOST_ACC bool operator<=(ZipIterator const& lhs, ZipIterator const& rhs)
        {
            return lhs.keys <= rhs.keys;
        }

        friend ALPAKA_FN_HOST_ACC bool operator>(ZipIterator const& lhs, ZipIterator const& rhs)
        {
            return lhs.keys > rhs.keys;
        }

        friend ALPAKA_FN_HOST_ACC bool operator>=(ZipIterator const& lhs, ZipIterator const& rhs)
        {
            return lhs.keys >= rhs.keys;
        }
    };

    /** Indirect comparator that orders source positions by the key values they reference. */
    template<typename T_KeyIt, typename T_Compare>
    struct IndirectCompare
    {
        T_KeyIt keys{};
        T_Compare compare{};

        using key_value_type = std::iter_value_t<T_KeyIt>;

        ALPAKA_FN_HOST_ACC bool operator()(std::ptrdiff_t a, std::ptrdiff_t b) const
        {
            return compare(static_cast<key_value_type const&>(keys[a]), static_cast<key_value_type const&>(keys[b]));
        }
    };
} // namespace alpaka::sort::internal

namespace std
{
    template<
        typename T_KeyReference,
        typename T_ValueReference,
        typename T_Key,
        typename T_Value,
        template<typename> class T_Qual1,
        template<typename> class T_Qual2>
    requires std::same_as<std::remove_cvref_t<T_KeyReference>, T_Key>
             && std::same_as<std::remove_cvref_t<T_ValueReference>, T_Value>
    struct basic_common_reference<
        alpaka::sort::internal::ZipReference<T_KeyReference, T_ValueReference>,
        alpaka::sort::internal::ZipValue<T_Key, T_Value>,
        T_Qual1,
        T_Qual2>
    {
        using type = alpaka::sort::internal::ZipValue<T_Key, T_Value>;
    };

    template<
        typename T_KeyReference,
        typename T_ValueReference,
        typename T_Key,
        typename T_Value,
        template<typename> class T_Qual1,
        template<typename> class T_Qual2>
    requires std::same_as<std::remove_cvref_t<T_KeyReference>, T_Key>
             && std::same_as<std::remove_cvref_t<T_ValueReference>, T_Value>
    struct basic_common_reference<
        alpaka::sort::internal::ZipValue<T_Key, T_Value>,
        alpaka::sort::internal::ZipReference<T_KeyReference, T_ValueReference>,
        T_Qual1,
        T_Qual2>
    {
        using type = alpaka::sort::internal::ZipValue<T_Key, T_Value>;
    };
} // namespace std
