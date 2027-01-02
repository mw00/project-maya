// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once

#include "src/exec/runtime_policy.h"

#include <string_view>

namespace maya::policy {

struct PrefixSharingPolicy {
    bool explicit_set = false;
    bool cli_value = false;

    // A bare --prefix-sharing enables sharing. An empty operand is invalid.
    bool set_cli(const char *value) {
        const std::string_view v = value ? value : "on";
        if (v == "on" || v == "1" || v == "true") cli_value = true;
        else if (v == "off" || v == "0" || v == "false") cli_value = false;
        else return false;
        explicit_set = true;
        return true;
    }

    bool resolve(const char *env_value) const {
        return explicit_set ? cli_value : parse_tri_flag(env_value) == 1;
    }
};

}  // namespace maya::policy
