#pragma once

namespace strata::core {

// Value-checked environment flag helpers for boolean/mode switches where a bare
// presence check (std::getenv(name) != nullptr) would treat "=0" as ON and
// disagree with sibling sites that check the value explicitly.

// Matches sibling sites using `v != nullptr && v[0] == '1'`.
inline bool env_flag_is_1(const char* v) {
    return v != nullptr && v[0] == '1';
}

// Matches sibling sites using `v != nullptr && v[0] == '1' && v[1] == '\0'`.
inline bool env_flag_is_exact_1(const char* v) {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Matches sibling sites using `v != nullptr && (v[0] == '1' || v[0] == '2')`.
inline bool env_flag_is_1_or_2(const char* v) {
    return v != nullptr && (v[0] == '1' || v[0] == '2');
}

}  // namespace strata::core
