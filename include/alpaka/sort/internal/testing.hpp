/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

namespace alpaka::sort::internal::testing
{
    /** Backend selected for a sorting operation (test-only diagnostics). */
    enum class Backend : std::uint8_t
    {
        stdSerial,
        thrustOmp,
        thrustTbb,
        thrustCuda,
        rocThrust,
        oneDplDevice
    };

    /** Internal execution path selected for a sorting operation (test-only diagnostics). */
    enum class Path : std::uint8_t
    {
        contiguousPointer,
        adapter,
        packed,
        sliceLoopContiguous,
        sliceLoopAdapter,
        sliceLoopPacked,
        argsortDirect,
        argsortIndirect,
        argsortPacked,
        trivialIndexZero
    };

    /** Public sorting family recorded by the dispatch hook. */
    enum class Family : std::uint8_t
    {
        sort,
        stableSort,
        sortByKey,
        stableSortByKey,
        argsort,
        stableArgsort
    };

    /** Public operation name for a recorded family used in backend diagnostics. */
    [[nodiscard]] inline constexpr char const* familyOperationName(Family family) noexcept
    {
        switch(family)
        {
        case Family::sort:
            return "sort";
        case Family::stableSort:
            return "stableSort";
        case Family::sortByKey:
            return "sortByKey";
        case Family::stableSortByKey:
            return "stableSortByKey";
        case Family::argsort:
            return "argsort";
        case Family::stableArgsort:
            return "stableArgsort";
        }
        return "sort";
    }

    /** Record emitted on the caller thread after validation and path planning, before enqueue. */
    struct DispatchRecord
    {
        Family family{};
        Backend backend{};
        Path path{};
        std::string_view api{};
        std::string_view deviceKind{};
        std::string_view executor{};
        std::size_t rank = 0;
        bool along = false;
        unsigned axis = 0;
        bool keysContiguous = false;
        bool valuesContiguous = false;
        std::size_t elements = 0;
        std::size_t sliceCount = 0;
        /** Native stream/queue token selected for the dispatch (0 when the backend has no stream handle).
         *
         * CUDA and HIP record the stream handle value. The OneApi backend records the alpaka queue handle address
         * because sycl::queue is a value handle without a portable unique identity.
         */
        std::uintptr_t nativeHandle = 0;
    };

    /** Convert a backend native handle (pointer or integral) to a comparable integer token. */
    template<typename T>
    [[nodiscard]] inline std::uintptr_t nativeHandleToken(T const& handle) noexcept
    {
        if constexpr(std::is_pointer_v<T>)
            return reinterpret_cast<std::uintptr_t>(handle);
        else if constexpr(std::is_integral_v<T>)
            return static_cast<std::uintptr_t>(handle);
        else
            return 0u;
    }

    using Observer = void (*)(DispatchRecord const&);

    inline std::atomic<Observer> g_observer{nullptr};

    inline void setObserver(Observer observer) noexcept
    {
        g_observer.store(observer, std::memory_order_release);
    }

    inline void emit(DispatchRecord const& record) noexcept
    {
        Observer observer = g_observer.load(std::memory_order_acquire);
        if(observer != nullptr)
            observer(record);
    }

    /** RAII guard installing a dispatch observer for the current thread. */
    struct ScopedObserver
    {
        Observer previous = nullptr;

        explicit ScopedObserver(Observer observer) noexcept
            : previous(g_observer.exchange(observer, std::memory_order_acq_rel))
        {
        }

        ~ScopedObserver()
        {
            g_observer.store(previous, std::memory_order_release);
        }

        ScopedObserver(ScopedObserver const&) = delete;
        ScopedObserver& operator=(ScopedObserver const&) = delete;
    };

    /** Test-only override of the automatic direct/adapter/packing path selection. */
    enum class PathOverride : std::uint8_t
    {
        automatic,
        forceAdapter,
        forcePacking
    };

    inline std::atomic<PathOverride> g_pathOverride{PathOverride::automatic};

    inline PathOverride pathOverride() noexcept
    {
        return g_pathOverride.load(std::memory_order_acquire);
    }

    /** RAII guard forcing an execution path for the current thread. */
    struct ScopedPathOverride
    {
        PathOverride previous = PathOverride::automatic;

        explicit ScopedPathOverride(PathOverride override_) noexcept
            : previous(g_pathOverride.exchange(override_, std::memory_order_acq_rel))
        {
        }

        ~ScopedPathOverride()
        {
            g_pathOverride.store(previous, std::memory_order_release);
        }

        ScopedPathOverride(ScopedPathOverride const&) = delete;
        ScopedPathOverride& operator=(ScopedPathOverride const&) = delete;
    };

    /** Workspace allocation statistics for lifetime tests.
     *
     * ``allocations`` counts workspace allocations on the caller thread. ``deallocations`` counts the deferred
     * release point reached on the queue after the sorting work, not the earlier destruction of the caller handle.
     */
    struct WorkspaceStats
    {
        std::atomic<std::uint64_t> allocations{0};
        std::atomic<std::uint64_t> deallocations{0};
        std::atomic<std::uint64_t> bytesRequested{0};
    };

    inline WorkspaceStats g_workspaceStats{};

    inline WorkspaceStats const& workspaceStats() noexcept
    {
        return g_workspaceStats;
    }

    inline void noteWorkspaceAllocation(std::uint64_t bytes) noexcept
    {
        g_workspaceStats.allocations.fetch_add(1, std::memory_order_relaxed);
        g_workspaceStats.bytesRequested.fetch_add(bytes, std::memory_order_relaxed);
    }

    inline void noteWorkspaceDeallocation() noexcept
    {
        g_workspaceStats.deallocations.fetch_add(1, std::memory_order_relaxed);
    }

    inline void resetWorkspaceStats() noexcept
    {
        g_workspaceStats.allocations.store(0, std::memory_order_relaxed);
        g_workspaceStats.deallocations.store(0, std::memory_order_relaxed);
        g_workspaceStats.bytesRequested.store(0, std::memory_order_relaxed);
    }
} // namespace alpaka::sort::internal::testing
