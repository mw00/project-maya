// ds4 engram header checks (src/ds4/ds4_engram_check.hpp): the engram.bin header's shape and byte length.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_engram_check.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

using maya::ds4::engram_header_ok;

int main() {
    uint64_t cols = 0;
    // the real DS4-V4.1 engram.bin: vocab 129280, layers 2, ngram 4, heads 8, hd 256, pad 2, bytes 517980 (= 28 +
    // 4*129280 + 8*2*4 + 16*2*24)
    assert(engram_header_ok(129280, 2, 4, 8, 256, 2, 517980, cols));
    assert(cols == 24);
    assert(!engram_header_ok(129280, 2, 4, 8, 256, 2, 517979, cols));
    assert(!engram_header_ok(129280, 2, 4, 8, 256, 2, 517981, cols));
    assert(!engram_header_ok(-1, 2, 4, 8, 256, 2, 517980, cols));       // negative vocab: length_error before
    assert(!engram_header_ok(0, 2, 4, 8, 256, 2, 517980, cols));
    assert(!engram_header_ok(129280, 2, 9, 8, 256, 2, 517980, cols));   // ngram 9: past prod[8] before
    assert(!engram_header_ok(129280, 2, 1, 8, 256, 2, 517980, cols));
    assert(!engram_header_ok(129280, 2, 4, 0, 256, 2, 517980, cols));
    assert(!engram_header_ok(129280, 2, 4, 8, 0, 2, 517980, cols));
    assert(!engram_header_ok(129280, 2, 4, 8, 256, 129280, 517980, cols));
    assert(!engram_header_ok(129280, 2, 4, 8, 256, 2, 27, cols));
    std::printf("ds4_engram_check_test: OK\n");
    return 0;
}
