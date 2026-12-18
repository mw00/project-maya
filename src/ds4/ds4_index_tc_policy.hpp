#pragma once
// The indexer's tensor-core scorer takes a single base. A decode of several
// conversations can keep its rows launch if no decode window can select it.
#include <climits>
#include <cstdlib>

namespace maya::ds4 {

inline int index_tc_parse_min(const char* value) {
    if (value == nullptr) return 0;
    char* end = nullptr;
    const long n = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || n <= 0) return 0;
    return n > INT_MAX ? INT_MAX : (int) n;
}

inline int index_tc_min_t() {
    static const int limit = [] {
        const char* v = std::getenv("MAYA_DS4_INDEX_TC_MIN_T");
        return index_tc_parse_min(v ? v : std::getenv("DS4_INDEX_TC_MIN_T"));
    }();
    return limit;
}

inline bool index_tc_admits_t(bool tc_base_on, int T, int min_t) {
    return tc_base_on && (min_t <= 0 || T >= min_t);
}

inline bool index_rows_admits_decode(bool tc_base_on, int min_t, int kwin_max) {
    return !tc_base_on || min_t > kwin_max;
}

}  // namespace maya::ds4
