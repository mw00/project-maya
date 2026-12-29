// Project Maya - nemochonk
//
// The P2P all-reduce's buffer slots (nc_gpu_backend.cu, tp_ar_p2p_push_kernel): a pass numbers its barriers in order and
// each all-reduce takes slot (offset & 1). Two all-reduces in a row on one slot are a fault: a GPU held up in the first
// sums the second's rows. An attention layer sets offsets aside for its selection broadcasts (MAYA_NC_TP_IDX0) with
// nc::ar_bc_reserve; the pass is modelled here as the backend lays it out. No GPU needed.
#include "nc_backend.h"

#include <cstdint>
#include <cstdio>

namespace {

int g_fail = 0;

void check(bool cond, const char * name, int rows) {
    if (!cond) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s (%d)\n", name, rows);
    }
}

// All-reduces that share a slot with the one before them, in a pass that sets `reserve` offsets aside per attention layer
int same_slot_pairs(uint32_t reserve) {
    uint32_t off = 0, prev = 0xffffffffu;
    int      bad = 0;
    auto ar = [&](uint32_t o) {
        if (prev != 0xffffffffu && ((prev ^ o) & 1u) == 0u) { ++bad; }
        prev = o;
    };
    ++off;   // the embedding broadcast
    for (int il = 0; il < 40; ++il) {
        if ((il % 5) == 4) { off += reserve; }
        // overlapped MoE: three all-reduces; mixer and FFN: two; one
        const int n = 3 - il % 3;
        for (int k = 0; k < n; ++k) { ar(off++); }
    }
    return bad;
}

}  // namespace

int main() {
    for (uint32_t n = 0; n <= 17; ++n) {
        const uint32_t r = nc::ar_bc_reserve(n);
        check((r & 1u) == 0u && r >= n && r <= n + 1u, "ar_bc_reserve: even, at most one more", (int) n);
    }
    for (int rows = 1; rows <= 8; ++rows) {
        const uint32_t n = (uint32_t) rows + 1u;   // decode: one broadcast a row and one more
        check(same_slot_pairs(nc::ar_bc_reserve(n)) == 0, "slots alternate in a step of n rows", rows);
        check((same_slot_pairs(n) != 0) == ((rows & 1) == 0), "model: the unrounded count reuses a slot for even rows", rows);
    }
    check(same_slot_pairs(nc::ar_bc_reserve(1u)) == 0, "slots alternate in a prompt chunk", 0);
    if (g_fail > 0) { return 1; }
    std::printf("nc_test_ar_slots: PASS\n");
    return 0;
}
