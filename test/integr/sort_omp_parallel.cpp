/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/sort/internal/testing.hpp>

#include <algorithm>
#include <alpakaTest/sortHelpers.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#if !defined(_OPENMP)
#    error "sort_omp_parallel.cpp requires the OpenMP compiler flag provided by AlpakaSortThrust."
#endif
#include <omp.h>

using namespace alpakaVendor::test::sort;

namespace
{
    struct Recorder
    {
        std::vector<alpaka::sort::internal::testing::DispatchRecord> records;

        static void observe(alpaka::sort::internal::testing::DispatchRecord const& record)
        {
            active()->records.push_back(record);
        }

        static Recorder*& active()
        {
            static Recorder* instance = nullptr;
            return instance;
        }
    };
} // namespace

TEST_CASE("sort OpenMP runtime probe and large Thrust OMP sort", "[integr][sort][sort-omp]")
{
    CHECK(_OPENMP >= 201307);
    CHECK(omp_get_max_threads() >= 1);

    int observedTeam = 0;
    int threadCount = 0;
#pragma omp parallel
    {
#pragma omp single
        observedTeam = omp_get_num_threads();
#pragma omp atomic
        ++threadCount;
    }
    CHECK(observedTeam >= 1);
    CHECK(threadCount == observedTeam);

    if(char const* envThreads = std::getenv("OMP_NUM_THREADS"))
    {
        char* end = nullptr;
        long const requested = std::strtol(envThreads, &end, 10);
        if(end != envThreads && *end == '\0' && requested > 0)
        {
            INFO("OMP_NUM_THREADS=" << requested << " observedTeam=" << observedTeam);
            CHECK(observedTeam == static_cast<int>(requested));
        }
    }

    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    auto original = makeData<std::int32_t>(Distribution::RandomSeeded, LargeSeededSize, 0x2468u);
    std::vector<std::int32_t> storage = original;
    auto view = alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{storage.size()});

    Recorder recorder;
    Recorder::active() = &recorder;
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuOmpBlocks, view);
        alpaka::onHost::wait(queue);
    }

    CHECK(storage == sortedCopy(original, std::less<std::int32_t>{}));
    REQUIRE(recorder.records.size() == 1u);
    CHECK(recorder.records[0].backend == alpaka::sort::internal::testing::Backend::thrustOmp);
    CHECK(recorder.records[0].executor == "CpuOmpBlocks");
    CHECK(recorder.records[0].elements == LargeSeededSize);

    // Many short contiguous slices exercise the serial outer slice loop around Thrust calls.
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    constexpr std::size_t rows = 128u;
    constexpr std::size_t cols = 8u;
    std::vector<std::int32_t> matrix = makeData<std::int32_t>(Distribution::RandomSeeded, rows * cols, 0x1357u);
    auto matrixView = alpaka::makeView(device, matrix.data(), Vec2{rows, cols});
    {
        alpaka::sort::internal::testing::ScopedObserver observer{&Recorder::observe};
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuOmpBlocks, matrixView, alpaka::sort::Axis<1>{});
        alpaka::onHost::wait(queue);
    }
    REQUIRE(recorder.records.size() == 2u);
    CHECK(recorder.records[1].backend == alpaka::sort::internal::testing::Backend::thrustOmp);
    CHECK(recorder.records[1].path == alpaka::sort::internal::testing::Path::sliceLoopContiguous);
    CHECK(recorder.records[1].sliceCount == rows);
    for(std::size_t row = 0u; row < rows; ++row)
    {
        auto const begin = matrix.begin() + static_cast<std::ptrdiff_t>(row * cols);
        CHECK(std::is_sorted(begin, begin + static_cast<std::ptrdiff_t>(cols)));
    }
    Recorder::active() = nullptr;
}
