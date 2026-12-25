/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "alpaka/sort/common.hpp"

namespace alpaka::sort::internal
{
    /** Whether the operation must preserve the relative order of equivalent keys. */
    enum class Stability : bool
    {
        unstable = false,
        stable = true
    };

    /** Access mode of an operand descriptor. */
    enum class Access
    {
        readOnly,
        writable
    };

    /** Classification of a user comparator for backend-native translation. */
    enum class ComparatorKind : std::uint8_t
    {
        less,
        greater,
        custom
    };

    /** Comparator stored by value and forwarded into the queued sorting task. */
    template<typename T_Compare>
    struct ComparatorWrapper
    {
        T_Compare compare;

        static constexpr ComparatorKind kind
            = std::same_as<std::remove_cv_t<T_Compare>, alpaka::sort::Less>      ? ComparatorKind::less
              : std::same_as<std::remove_cv_t<T_Compare>, alpaka::sort::Greater> ? ComparatorKind::greater
                                                                                 : ComparatorKind::custom;

        ALPAKA_FN_HOST_ACC constexpr bool operator()(auto const& a, auto const& b) const
        {
            return compare(a, b);
        }
    };

    /** Explicit comparison functors for vendor backends that must not dispatch to a radix fast path.
     *
     * Translating the default Less/Greater to thrust::less/thrust::greater lets Thrust select a floating-point
     * radix fast path on some backends; signed zeros are then ordered by bit pattern instead of being equivalent
     * under operator<. Using an opaque comparer keeps the comparator semantics required by the public contract.
     */
    template<typename T_Key>
    struct NativeLess
    {
        ALPAKA_FN_HOST_ACC constexpr bool operator()(T_Key const& a, T_Key const& b) const
        {
            return a < b;
        }
    };

    template<typename T_Key>
    struct NativeGreater
    {
        ALPAKA_FN_HOST_ACC constexpr bool operator()(T_Key const& a, T_Key const& b) const
        {
            return a > b;
        }
    };

    /** Device fp64 capability reporting class for a sorting backend. */
    enum class Fp64Support : std::uint8_t
    {
        always,
        deviceQuery,
        never
    };

    /** Backend capability traits; specialized per backend tag in the backend header that implements it.
     *
     * New vendor backends declare their own tag type and a ``BackendTraits<Tag>`` specialization with the exact
     * member set below without modifying the serial backend or the shared validation layer.
     */
    template<typename T_BackendTag>
    struct BackendTraits;

    /** Compile-time scope tags passed to the backend dispatch. */
    struct ScopeAll
    {
        static constexpr bool isAlong = false;
    };

    template<unsigned T_Axis>
    struct ScopeAlong
    {
        static constexpr bool isAlong = true;
        static constexpr unsigned axis = T_Axis;
    };

    /** Axis recorded by dispatch instrumentation for a scope tag. */
    template<typename T_Scope>
    [[nodiscard]] constexpr unsigned scopeAxis() noexcept
    {
        if constexpr(T_Scope::isAlong)
            return T_Scope::axis;
        else
            return 0u;
    }

    /** Prefix shared by all validation error messages. */
    [[nodiscard]] inline std::string errorPrefix(char const* opName)
    {
        return std::string{"alpaka::sort: "} + opName + ": ";
    }

    /** Throw ``std::invalid_argument`` with the canonical sort error prefix. */
    [[noreturn]] inline void fail(char const* opName, std::string const& message)
    {
        throw std::invalid_argument(errorPrefix(opName) + message);
    }

    /** Exact error message for a forced adapter request on a backend without adapter support. */
    [[nodiscard]] inline std::string forcedAdapterUnsupportedMessage(char const* opName, char const* backendName)
    {
        return errorPrefix(opName) + "forced adapter path is not supported by backend '" + backendName
               + "' in this build; use automatic path selection or forcePacking.";
    }

    /** Convert an integral value to text for diagnostics. */
    template<typename T>
    [[nodiscard]] inline std::string toText(T const& value)
    {
        std::ostringstream stream;
        stream << value;
        return stream.str();
    }

    /** Defensive runtime axis range check used by validation-layer unit tests. */
    inline void validateAxis(unsigned axis, unsigned rank, char const* opName)
    {
        if(axis >= rank)
            fail(
                opName,
                "axis " + toText(axis) + " is out of range for rank " + toText(rank) + ". The valid range is [0, "
                    + toText(rank) + ").");
    }

    /** Backend-independent element and index type predicates. */
    template<typename T>
    inline constexpr bool isSortableElement = detail::SortElement<std::remove_cv_t<T>>;

    template<typename T>
    inline constexpr bool isValidIndexType = detail::SortIndex<std::remove_cv_t<T>> && !std::is_const_v<T>
                                             && sizeof(std::remove_cv_t<T>) <= sizeof(std::uint64_t);

    /** Overflow-checked addition in the 64-bit metadata arithmetic domain. */
    [[nodiscard]] constexpr std::uint64_t checkedAdd(
        std::uint64_t a,
        std::uint64_t b,
        char const* opName,
        char const* what)
    {
        if(a > std::numeric_limits<std::uint64_t>::max() - b)
            throw std::invalid_argument(
                std::string{"alpaka::sort: "} + opName + ": " + what + " overflows 64-bit arithmetic.");
        return a + b;
    }

    /** Overflow-checked multiplication in the 64-bit metadata arithmetic domain. */
    [[nodiscard]] constexpr std::uint64_t checkedMul(
        std::uint64_t a,
        std::uint64_t b,
        char const* opName,
        char const* what)
    {
        if(a != 0u && b > std::numeric_limits<std::uint64_t>::max() / a)
            throw std::invalid_argument(
                std::string{"alpaka::sort: "} + opName + ": " + what + " overflows 64-bit arithmetic.");
        return a * b;
    }

    /** Checked conversion of an integral metadata value to ``std::uint64_t``. */
    template<std::integral T_Value>
    [[nodiscard]] constexpr std::uint64_t checkedCast(T_Value value, char const* opName, char const* what)
    {
        if constexpr(std::is_signed_v<T_Value>)
        {
            if(value < 0)
                throw std::invalid_argument(
                    std::string{"alpaka::sort: "} + opName + ": " + what + " must not be negative.");
        }
        return static_cast<std::uint64_t>(value);
    }

    /** Checked conversion of a metadata value to ``std::size_t``. */
    template<std::integral T_Value>
    [[nodiscard]] constexpr std::size_t checkedToSize(T_Value value, char const* opName, char const* what)
    {
        std::uint64_t const converted = checkedCast(value, opName, what);
        if(converted > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            throw std::invalid_argument(
                std::string{"alpaka::sort: "} + opName + ": " + what + " exceeds the size_t range.");
        return static_cast<std::size_t>(converted);
    }

    /** Checked conversion of a count/offset to ``std::ptrdiff_t``. */
    [[nodiscard]] inline std::ptrdiff_t checkedToDifference(std::uint64_t value, char const* opName, char const* what)
    {
        if(value > static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()))
            throw std::invalid_argument(
                std::string{"alpaka::sort: "} + opName + ": " + what + " (" + toText(value)
                + ") exceeds ptrdiff_t range.");
        return static_cast<std::ptrdiff_t>(value);
    }

    /** Known alpaka executor tags supported by the sorting module. */
    template<typename T>
    inline constexpr bool isKnownSortExecutor = std::same_as<std::remove_cvref_t<T>, alpaka::exec::CpuSerial>
                                                || std::same_as<std::remove_cvref_t<T>, alpaka::exec::CpuOmpBlocks>
                                                || std::same_as<std::remove_cvref_t<T>, alpaka::exec::CpuTbbBlocks>
                                                || std::same_as<std::remove_cvref_t<T>, alpaka::exec::GpuCuda>
                                                || std::same_as<std::remove_cvref_t<T>, alpaka::exec::GpuHip>
                                                || std::same_as<std::remove_cvref_t<T>, alpaka::exec::OneApi>;

    /** Whether an executor tag is valid for a given queue API and device kind. */
    template<typename T_Exec, typename T_Api, typename T_DeviceKind>
    inline constexpr bool isSupportedExecutorFor = []() consteval
    {
        using Exec = std::remove_cvref_t<T_Exec>;
        using Api = std::remove_cvref_t<T_Api>;
        using Kind = std::remove_cvref_t<T_DeviceKind>;
        if constexpr(std::same_as<Api, alpaka::api::Host>)
            return (std::same_as<Kind, alpaka::deviceKind::Cpu> || std::same_as<Kind, alpaka::deviceKind::NumaCpu>)
                   && (std::same_as<Exec, alpaka::exec::CpuSerial> || std::same_as<Exec, alpaka::exec::CpuOmpBlocks>
                       || std::same_as<Exec, alpaka::exec::CpuTbbBlocks>);
        else if constexpr(std::same_as<Api, alpaka::api::Cuda>)
            return std::same_as<Kind, alpaka::deviceKind::NvidiaGpu> && std::same_as<Exec, alpaka::exec::GpuCuda>;
        else if constexpr(std::same_as<Api, alpaka::api::Hip>)
            return std::same_as<Kind, alpaka::deviceKind::AmdGpu> && std::same_as<Exec, alpaka::exec::GpuHip>;
        else if constexpr(std::same_as<Api, alpaka::api::OneApi>)
            return (std::same_as<Kind, alpaka::deviceKind::Cpu> || std::same_as<Kind, alpaka::deviceKind::IntelGpu>)
                   && std::same_as<Exec, alpaka::exec::OneApi>;
        else
            return false;
    }();

    /** Text name of an alpaka API tag for diagnostics. */
    template<typename T_Api>
    [[nodiscard]] inline std::string apiName()
    {
        using Api = std::remove_cvref_t<T_Api>;
        if constexpr(std::same_as<Api, alpaka::api::Host>)
            return "Host";
        else if constexpr(std::same_as<Api, alpaka::api::Cuda>)
            return "Cuda";
        else if constexpr(std::same_as<Api, alpaka::api::Hip>)
            return "Hip";
        else if constexpr(std::same_as<Api, alpaka::api::OneApi>)
            return "OneApi";
        else
            return "Unknown";
    }

    /** Text name of an alpaka device-kind tag for instrumentation records. */
    template<typename T_DeviceKind>
    [[nodiscard]] constexpr std::string_view deviceKindName() noexcept
    {
        using Kind = std::remove_cvref_t<T_DeviceKind>;
        if constexpr(std::same_as<Kind, alpaka::deviceKind::Cpu>)
            return "Cpu";
        else if constexpr(std::same_as<Kind, alpaka::deviceKind::NumaCpu>)
            return "NumaCpu";
        else if constexpr(std::same_as<Kind, alpaka::deviceKind::NvidiaGpu>)
            return "NvidiaGpu";
        else if constexpr(std::same_as<Kind, alpaka::deviceKind::AmdGpu>)
            return "AmdGpu";
        else if constexpr(std::same_as<Kind, alpaka::deviceKind::IntelGpu>)
            return "IntelGpu";
        else
            return "Unknown";
    }
} // namespace alpaka::sort::internal
