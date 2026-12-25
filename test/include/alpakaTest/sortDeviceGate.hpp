/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <catch2/catch_test_macros.hpp>
#include <cstdlib>
#include <exception>
#include <string_view>

namespace alpakaVendor::test::sort
{
    /** Whether a required-device gate is active for a backend.
     *
     * Acceptance runs set the CMake option alpakaV_SORT_REQUIRE_DEVICES or the per-backend environment variable
     * (for example ALPAKAV_SORT_REQUIRE_CUDA=1) so a missing device fails instead of silently skipping every test.
     * Developer runs leave both unset and keep the Catch2 SKIP behaviour.
     */
    [[nodiscard]] inline bool deviceIsRequired([[maybe_unused]] char const* envName) noexcept
    {
#if defined(ALPAKAV_SORT_REQUIRE_DEVICES) && ALPAKAV_SORT_REQUIRE_DEVICES
        return true;
#else
        auto const truthy = [](char const* value) noexcept
        { return value != nullptr && value[0] != '\0' && std::string_view{value} != "0"; };
        return truthy(std::getenv(envName)) || truthy(std::getenv("ALPAKAV_SORT_REQUIRE_DEVICES"));
#endif
    }

    /** Return device 0 or fail/skip the test when the selector has no usable device.
     *
     * A device that is enumerated but cannot be initialised (for example a CUDA GPU in exclusive-process access mode
     * that is already occupied) makes makeDevice(0) throw. Fail when the backend is required and skip otherwise,
     * matching the behaviour for an absent device.
     *
     * The selector is taken by non-const reference because DeviceSelector::makeDevice is not const-qualified.
     */
    template<typename T_Selector>
    [[nodiscard]] inline auto requireDeviceOrSkip(T_Selector& selector, char const* envName, char const* description)
    {
        if(!selector.isAvailable())
        {
            if(deviceIsRequired(envName))
                FAIL(
                    "Required device unavailable: " << description << " (" << envName
                                                    << " or ALPAKAV_SORT_REQUIRE_DEVICES is set).");
            SKIP("No " << description << " available");
        }

        try
        {
            return selector.makeDevice(0);
        }
        catch(std::exception const& e)
        {
            if(deviceIsRequired(envName))
                FAIL(
                    "Required device unavailable: " << description << " (" << envName
                                                    << " or ALPAKAV_SORT_REQUIRE_DEVICES is set): " << e.what());
            SKIP(description << " is not usable: " << e.what());
        }
    }
} // namespace alpakaVendor::test::sort
