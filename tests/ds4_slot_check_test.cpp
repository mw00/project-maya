// ds4 slot checks (src/ds4/ds4_slot_check.hpp): a slot's token ids stay inside the model's vocabulary, and a
// picture's mark (start, span) lies in the conversation without its sum wrapping.  No GPU, no model.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_slot_check.hpp"

#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>

using maya::ds4::slot_mark_ok;
using maya::ds4::slot_token_ok;

int main() {
    // tokens: a valid id is 0 .. vocab - 1; a negative one used to index eg_map before the range check
    assert(slot_token_ok(0, 10));
    assert(slot_token_ok(9, 10));
    assert(!slot_token_ok(10, 10));
    assert(!slot_token_ok(-1, 10));
    assert(!slot_token_ok(INT32_MIN, 10));
    assert(!slot_token_ok(INT32_MAX, 10));
    assert(!slot_token_ok(0, 0));

    // marks: start >= 0, len > 0, start + len <= pos; the overflow case the old start + (int64_t) len missed
    assert(slot_mark_ok(0, 1, 1));
    assert(slot_mark_ok(0, 5, 5));
    assert(slot_mark_ok(2, 3, 5));
    assert(!slot_mark_ok(-1, 1, 5));
    assert(!slot_mark_ok(0, 0, 5));
    assert(!slot_mark_ok(0, 6, 5));
    assert(!slot_mark_ok(5, 1, 5));
    assert(!slot_mark_ok(6, 1, 5));
    assert(!slot_mark_ok(1, UINT64_MAX, 10));          // (int64_t) UINT64_MAX == -1; 1 + -1 == 0 <= 10
    assert(!slot_mark_ok(10, UINT64_MAX - 9, 5));      // 10 + (-10) == 0 <= 5
    assert(!slot_mark_ok(0, UINT64_MAX, 1));
    assert(!slot_mark_ok(INT64_MAX, 2, 10));
    std::printf("ds4_slot_check_test: OK\n");
    return 0;
}
