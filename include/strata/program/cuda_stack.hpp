#pragma once

#include <charconv>
#include <string_view>

namespace strata::program {

// strtoull accepts negative values and saturates on overflow. Both would
// turn a malformed setting into the largest allowed per-thread stack.
inline bool parse_cuda_stack_bytes(std::string_view text, unsigned long long& bytes) {
    if (text.empty()) return false;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, bytes);
    return result.ec == std::errc{} && result.ptr == end;
}

}  // namespace strata::program
