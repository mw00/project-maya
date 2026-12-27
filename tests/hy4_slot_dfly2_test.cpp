// Host CPU-only unit tests for Model::slot_load() DFly2 shadow-KV & cache-rebind invariants
// (src/hy4/hy4_slot_dfly2.hpp; no GPU).
#include "../src/hy4/hy4_slot_dfly2.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(expr)                                                                     \
    do {                                                                                \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                    \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

namespace {

struct MockLayer {
    bool swa = false;
    bool ext = false;
    int res = 0;
    std::int64_t hi = 0;
    std::vector<std::uint8_t>* kv = nullptr;
    std::vector<std::uint8_t>* pooled = nullptr;
    std::vector<std::uint8_t>* ivg = nullptr;
};

int test_truth_tables_and_cursor_reset() {
    // Only non-SWA, non-ext (trunk indexed / MTP indexed) layers own pooled + ivg buffers.
    CHECK(hy4::slot_layer_has_indexer_caches(false, false));
    CHECK(!hy4::slot_layer_has_indexer_caches(true, false));
    CHECK(!hy4::slot_layer_has_indexer_caches(false, true));
    CHECK(!hy4::slot_layer_has_indexer_caches(true, true));

    // Rebind is needed iff DFly2 is active in non-shadow mode or mixed-GPU layer-split has any local draft slot.
    CHECK(!hy4::slot_load_needs_ext_rebind(false, false));
    CHECK(!hy4::slot_load_needs_ext_rebind(false, true));
    CHECK(!hy4::slot_load_needs_ext_rebind(false, true, true));
    CHECK(hy4::slot_load_needs_ext_rebind(true, false));
    CHECK(!hy4::slot_load_needs_ext_rebind(true, true));
    CHECK(hy4::slot_load_needs_ext_rebind(true, true, true));

    // Cursor reset clears snap_p0, snap_T, and tp_snap_nr on both rollback and completion.
    std::int64_t snap_p0 = 4096;
    int snap_T = 16;
    int tp_snap_nr = 8;
    hy4::reset_dfly_slot_cursor(snap_p0, snap_T, tp_snap_nr);
    CHECK(snap_p0 == -1);
    CHECK(snap_T == 0);
    CHECK(tp_snap_nr == 0);
    return 0;
}

int test_tp_shadow_slot_load_skips_null_indexer_buffers() {
    constexpr std::size_t kKvb = 16, kPoolB = 8, kIvgB = 16;
    constexpr std::int64_t kN = 12, kKeep = 4, kKp = 4;
    const std::size_t block_bytes =
        static_cast<std::size_t>(kN) * kKvb +
        static_cast<std::size_t>(kN / kKp) * kPoolB +
        static_cast<std::size_t>(kKeep) * kIvgB;

    std::vector<std::uint8_t> saved(block_bytes);
    for (std::size_t i = 0; i < saved.size(); ++i) saved[i] = static_cast<std::uint8_t>((i * 29 + 7) & 0xff);

    // 2 TP trunk copies (full kv + pooled + ivg) + 1 DFly2 TP shadow layer (kv only, pooled/ivg == nullptr).
    std::vector<std::uint8_t> t0_kv(static_cast<std::size_t>(kN) * kKvb, 0), t1_kv = t0_kv, sh_kv = t0_kv;
    std::vector<std::uint8_t> t0_pool(static_cast<std::size_t>(kN / kKp) * kPoolB, 0), t1_pool = t0_pool;
    std::vector<std::uint8_t> t0_ivg(static_cast<std::size_t>(kKeep) * kIvgB, 0), t1_ivg = t0_ivg;

    MockLayer tl0{false, false, 0, 0, &t0_kv, &t0_pool, &t0_ivg};
    MockLayer tl1{false, false, 0, 0, &t1_kv, &t1_pool, &t1_ivg};
    MockLayer df_shadow{false, true, 0, 0, &sh_kv, nullptr, nullptr};

    std::vector<MockLayer*> copies = {&tl0, &tl1, &df_shadow};
    bool ok = true;
    auto put_rows = [&](std::vector<std::uint8_t>* dst, std::size_t bytes, std::size_t src_off) {
        if (dst == nullptr || dst->size() < bytes || src_off + bytes > saved.size()) {
            ok = false;
            return;
        }
        std::memcpy(dst->data(), saved.data() + src_off, bytes);
    };

    std::size_t off = 0;
    for (MockLayer* l : copies) {
        std::size_t src = off;
        if (l->swa) {
            put_rows(l->kv, static_cast<std::size_t>(kKeep) * kKvb, src);
        } else {
            put_rows(l->kv, static_cast<std::size_t>(kN) * kKvb, src);
            if (!hy4::slot_layer_has_indexer_caches(l->swa, l->ext)) continue;
            src += static_cast<std::size_t>(kN) * kKvb;
            put_rows(l->pooled, static_cast<std::size_t>(kN / kKp) * kPoolB, src);
            src += static_cast<std::size_t>(kN / kKp) * kPoolB;
            put_rows(l->ivg, static_cast<std::size_t>(kKeep) * kIvgB, src);
        }
    }
    off += block_bytes;

    CHECK(ok);
    CHECK(off == saved.size());
    const std::size_t kv_bytes = static_cast<std::size_t>(kN) * kKvb;
    const std::size_t pool_bytes = static_cast<std::size_t>(kN / kKp) * kPoolB;
    const std::size_t ivg_bytes = static_cast<std::size_t>(kKeep) * kIvgB;
    CHECK(std::memcmp(t0_kv.data(), saved.data(), kv_bytes) == 0);
    CHECK(std::memcmp(t1_kv.data(), saved.data(), kv_bytes) == 0);
    CHECK(std::memcmp(sh_kv.data(), saved.data(), kv_bytes) == 0);
    CHECK(std::memcmp(t0_pool.data(), saved.data() + kv_bytes, pool_bytes) == 0);
    CHECK(std::memcmp(t1_pool.data(), saved.data() + kv_bytes, pool_bytes) == 0);
    CHECK(std::memcmp(t0_ivg.data(), saved.data() + kv_bytes + pool_bytes, ivg_bytes) == 0);
    CHECK(std::memcmp(t1_ivg.data(), saved.data() + kv_bytes + pool_bytes, ivg_bytes) == 0);
    return 0;
}

int test_non_shadow_ext_rebind_and_failure_rollback() {
    // Non-shadow DFly2 with KV streaming: stream_rows sets trunk.hi = N (> res), and ext_rebind propagates hi.
    MockLayer trunk{false, false, 4096, 0, nullptr, nullptr, nullptr};
    MockLayer df_ext{false, true, 4096, 0, nullptr, nullptr, nullptr};
    trunk.hi = 10000;   // restored wrapped slot
    std::int64_t snap_p0 = 512;
    int snap_T = 8, tp_snap_nr = 1;

    hy4::reset_dfly_slot_cursor(snap_p0, snap_T, tp_snap_nr);
    if (hy4::slot_load_needs_ext_rebind(true, false)) {
        df_ext.res = trunk.res;
        df_ext.hi = trunk.hi;
    }
    CHECK(snap_p0 == -1 && snap_T == 0 && tp_snap_nr == 0);
    CHECK(df_ext.hi == 10000 && df_ext.hi > df_ext.res);

    // Partial-load failure rollback also clears armed DFly2 snapshot state.
    snap_p0 = 2048;
    snap_T = 4;
    tp_snap_nr = 6;
    hy4::reset_dfly_slot_cursor(snap_p0, snap_T, tp_snap_nr);
    CHECK(snap_p0 == -1 && snap_T == 0 && tp_snap_nr == 0);
    return 0;
}

}  // namespace

int main() {
    CHECK(test_truth_tables_and_cursor_reset() == 0);
    CHECK(test_tp_shadow_slot_load_skips_null_indexer_buffers() == 0);
    CHECK(test_non_shadow_ext_rebind_and_failure_rollback() == 0);
    std::printf("hy4_slot_dfly2_test: truth tables + TP shadow KV restore + ext_rebind + rollback checks passed\n");
    return 0;
}
