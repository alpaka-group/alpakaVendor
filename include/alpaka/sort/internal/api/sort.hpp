/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/sort/internal/api/config.hpp"
#include "alpaka/sort/internal/iterator.hpp"
#include "alpaka/sort/internal/layout.hpp"
#include "alpaka/sort/internal/testing.hpp"
#include "alpaka/sort/internal/utility.hpp"
#include "alpaka/sort/internal/workspace.hpp"

namespace alpaka::sort::internal
{
    ALPAKA_FN_SYMBOL(SortFn, alpaka::fn::Fallback::none);
    ALPAKA_FN_SYMBOL(SortByKeyFn, alpaka::fn::Fallback::none);
    ALPAKA_FN_SYMBOL(ArgsortFn, alpaka::fn::Fallback::none);
} // namespace alpaka::sort::internal

#include "alpaka/sort/internal/api/cuda/sort.hpp"
#include "alpaka/sort/internal/api/hip/sort.hpp"
#include "alpaka/sort/internal/api/host/sort.hpp"
#include "alpaka/sort/internal/api/oneapi/sort.hpp"
