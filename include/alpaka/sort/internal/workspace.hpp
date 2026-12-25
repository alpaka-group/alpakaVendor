/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <alpaka/alpaka.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "alpaka/sort/internal/testing.hpp"
#include "alpaka/sort/internal/utility.hpp"

namespace alpaka::sort::internal
{
    /** Type-erased owner of backend-accessible temporary storage.
     *
     * The workspace copies share ownership of the deferred allocation; ``keepAlive()`` extends the buffer lifetime
     * to the current queue point. There is no global scratch buffer: every sorting call owns independent
     * workspaces.
     */
    class Workspace
    {
    private:
        struct HolderBase
        {
            HolderBase() = default;
            HolderBase(HolderBase const&) = delete;
            HolderBase& operator=(HolderBase const&) = delete;

            virtual ~HolderBase() = default;
        };

        template<typename T_Buffer>
        struct Holder final : HolderBase
        {
            T_Buffer buffer;

            explicit Holder(T_Buffer&& bufferIn) : buffer{std::move(bufferIn)}
            {
            }
        };

        std::shared_ptr<void> m_owner;
        void* m_ptr = nullptr;
        std::size_t m_bytes = 0u;
        std::function<void()> m_keepAlive;

        /** Allocate the workspace storage for a queue API.
         *
         * Host, CUDA and oneAPI use the deferred queue allocator so scratch memory is stream ordered. ROCm 7.2.0
         * on gfx1100 rejects both hipMallocAsync and hipMallocManaged with hipErrorOutOfMemory even when memory is
         * available, so HIP uses the synchronous device allocator and relies on keepAlive() to release it only after
         * the queue passed the sorting work. The public queue semantics do not change: no device synchronize is
         * issued.
         */
        template<typename T_Element, typename T_Queue>
        [[nodiscard]] static auto allocateBuffer(T_Queue const& queue, std::size_t count)
        {
            using QueueApi = std::remove_cvref_t<decltype(alpaka::getApi(queue))>;
            if constexpr(std::same_as<QueueApi, alpaka::api::Hip>)
                return alpaka::onHost::alloc<T_Element>(queue.getDevice(), alpaka::Vec<std::size_t, 1u>{count});
            else
                return alpaka::onHost::allocDeferred<T_Element>(queue, alpaka::Vec<std::size_t, 1u>{count});
        }

    public:
        Workspace() = default;

        /** Allocate a deferred typed workspace on the queue. */
        template<typename T_Value, typename T_Queue>
        [[nodiscard]] static Workspace allocate(
            T_Queue const& queue,
            std::size_t count,
            char const* opName,
            char const* purpose)
        {
            using Element = std::remove_const_t<T_Value>;
            if(count == 0u)
                return Workspace{};
            if(count > std::numeric_limits<std::size_t>::max() / sizeof(Element))
                fail(opName, std::string{purpose} + " workspace size overflows size_t.");
            std::size_t const bytes = count * sizeof(Element);

            auto buffer = allocateBuffer<Element>(queue, count);
            auto holder = std::make_shared<Holder<decltype(buffer)>>(std::move(buffer));

            Workspace workspace{};
            workspace.m_owner = holder;
            workspace.m_ptr = static_cast<void*>(holder->buffer.data());
            workspace.m_bytes = bytes;

            // Keep a copy of the buffer and queue so the deferred release task is enqueued strictly after the
            // sorting work on the same queue. The task destroys its buffer copy at that queue point (triggering the
            // deferred allocator deleter) and only then counts the deallocation, instead of counting the holder
            // destructor which runs as soon as the caller drops its workspace handle.
            auto keepAliveBuffer = holder->buffer;
            T_Queue queueCopy = queue;
            auto releaseNoted = std::make_shared<std::atomic<bool>>(false);
            workspace.m_keepAlive = [keepAliveBuffer, queueCopy, releaseNoted]()
            {
                if(releaseNoted->exchange(true, std::memory_order_acq_rel))
                    return;
                auto queueRef = queueCopy;
                // The deferred task is stored and invoked through a const callable by several queue backends
                // (for example syclGeneric::Queue captures the task as const). Keep the mutable buffer owner
                // behind a shared pointer so the queued lambda itself stays const-invocable and still owns the
                // buffer copy until the queue reaches this point.
                auto deferredBuffer
                    = std::make_shared<std::optional<decltype(keepAliveBuffer)>>(std::in_place, keepAliveBuffer);
                queueRef.enqueueHostFnDeferred(
                    [deferredBuffer, releaseNoted]()
                    {
                        deferredBuffer->reset();
                        (void) releaseNoted;
                        testing::noteWorkspaceDeallocation();
                    });
            };

            testing::noteWorkspaceAllocation(static_cast<std::uint64_t>(bytes));
            return workspace;
        }

        [[nodiscard]] void* data() const noexcept
        {
            return m_ptr;
        }

        template<typename T_Value>
        [[nodiscard]] T_Value* typed() const noexcept
        {
            return static_cast<T_Value*>(m_ptr);
        }

        [[nodiscard]] std::size_t bytes() const noexcept
        {
            return m_bytes;
        }

        [[nodiscard]] explicit operator bool() const noexcept
        {
            return m_ptr != nullptr;
        }

        /** Enqueue the deferred release marker on the creating queue; a no-op for empty workspaces. */
        void keepAlive() const
        {
            if(m_keepAlive)
                m_keepAlive();
        }
    };
} // namespace alpaka::sort::internal
