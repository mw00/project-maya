#include "../src/ds4/ds4_index_tc_policy.hpp"
#include <cstdio>
#include <initializer_list>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using namespace maya::ds4;
    CHECK(index_tc_parse_min(nullptr) == 0);
    CHECK(index_tc_parse_min("") == 0);
    CHECK(index_tc_parse_min("0") == 0);
    CHECK(index_tc_parse_min("-1") == 0);
    CHECK(index_tc_parse_min("64") == 64);
    CHECK(index_tc_parse_min("64x") == 0);
    CHECK(index_tc_parse_min("2147483648") == INT_MAX);
    CHECK(index_tc_parse_min("-2147483649") == 0);
    int cases = 0;
    for (bool on : {false, true})
        for (int window : {16, 32})
            for (int minimum : {-1, 0, 16, 17, 32, 33, 64}) {
                // Independently enumerate the possible decode windows.
                bool eligible = true;
                for (int n = 1; n <= window; ++n)
                    if (on && n >= minimum) eligible = false;
                CHECK(index_rows_admits_decode(on, minimum, window) == eligible);
                for (int T : {1, 6, 16, 32, 63, 64, 5120}) {
                    CHECK(index_tc_admits_t(on, T, minimum) == (on && T >= minimum));
                    ++cases;
                }
            }
    CHECK(cases == 196);
    std::printf("index TC policy: %d cases passed\n", cases);
    return 0;
}
