// tests/glm_tp_slice_test.cu - the tensor-parallel slice reads' byte math, no GPU and no model files.
//
// MAYA_GLM_TP_SLICE_READ (glm_fast_path.cu fast_warm) reads gate/up as tp_gate_up_ranges' contiguous ranges
// straight into the blob's layout and stages the down projection's whole source rows for tp_down_extract.
// Today's path stages all three whole and calls tp_compact. The two must assemble byte-for-byte the same
// Ly.blob bytes - this test is that contract, on synthetic patterned sources across shapes and types.
// Value 2 additionally reads the down through the buffered fd so the members' identical spans dedup in the
// page cache (read_slice_cached) and bumps a per-batch arrival counter for the eviction (tp_warm_batch_last);
// both are checked here too, host-only.

#include "core/glm_fast_state.hpp"
#include "maya/kernels/glm_fast.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

using maya::core::Glm5Model;
using Layer = Glm5Model::FastState::Layer;
namespace glmfast = maya::core::glmfast;   // tp_compact and the slice helpers live nested in maya::core
namespace gf = maya::kernels::glmf;

// the pack's quant types as glm_fast.cu row_bytes knows them (no exported names for these)
constexpr int kTypeIQ2_S = 22, kTypeQ4_K = 12;

int g_fails = 0, g_checks = 0;

uint8_t pat(uint64_t i, uint64_t seed) { return (uint8_t) (i * 131u + (i >> 7) * 7u + seed * 29u + 3u); }

// one shape: the model's n_embd / n_ff_exp, this member's rows [f0, f0 + ff), the pack's two expert types
void one(const char* what, int n_embd, int n_ff_exp, int gu_type, int d_type, int f0, int ff) {
    Layer Ly{};
    const size_t gu_row = gf::row_bytes(gu_type, n_embd), d_row_full = gf::row_bytes(d_type, n_ff_exp);
    if (gu_row == 0 || d_row_full == 0) { std::printf("glm_tp_slice_test: %s row_bytes=0, skip\n", what); return; }
    Ly.ff = ff, Ly.f0 = f0, Ly.gu_type = gu_type, Ly.d_type = d_type;
    Ly.gu_bytes = gu_row * (size_t) ff;
    Ly.d_row = ff == n_ff_exp ? d_row_full : gf::row_bytes(d_type, ff);
    Ly.dn_bytes = Ly.d_row * (size_t) n_embd;
    Ly.down_off = 2 * Ly.gu_bytes;
    Ly.blob = 2 * Ly.gu_bytes + Ly.dn_bytes;
    Ly.src_gu = gu_row * (size_t) n_ff_exp;
    Ly.src_d_row = d_row_full;
    Ly.src_dn = d_row_full * (size_t) n_embd;
    const size_t src_all = 2 * Ly.src_gu + Ly.src_dn;

    // the shard's three expert tensors, patterned so any wrong offset shows as wrong bytes
    std::vector<uint8_t> sg(Ly.src_gu), su(Ly.src_gu), sd(Ly.src_dn);
    for (size_t i = 0; i < Ly.src_gu; ++i) { sg[i] = pat(i, 1); su[i] = pat(i, 2); }
    for (size_t i = 0; i < Ly.src_dn; ++i) sd[i] = pat(i, 3);

    // today: stage [gate | up | down] whole, compact in place
    std::vector<uint8_t> legacy(src_all);
    std::memcpy(legacy.data(), sg.data(), Ly.src_gu);
    std::memcpy(legacy.data() + Ly.src_gu, su.data(), Ly.src_gu);
    std::memcpy(legacy.data() + 2 * Ly.src_gu, sd.data(), Ly.src_dn);
    glmfast::tp_compact(legacy.data(), Ly, n_embd);

    // slice reads: gate/up by range into the blob's layout, down whole then tp_down_extract in place
    glmfast::TpSliceRange r[2];
    ++g_checks;
    if (glmfast::tp_gate_up_ranges(Ly, r) != 2) { std::printf("FAIL %s: no ranges\n", what); ++g_fails; return; }
    if (r[0].len != Ly.gu_bytes || r[1].len != Ly.gu_bytes || r[0].dst_off != 0 || r[1].dst_off != Ly.gu_bytes ||
        r[0].src_off != (uint64_t) f0 * gu_row) {
        std::printf("FAIL %s: ranges wrong (src_off=%llu len=%zu)\n", what, (unsigned long long) r[0].src_off, r[0].len);
        ++g_fails;
    }
    std::vector<uint8_t> fresh(src_all, 0xEE);   // 0xEE: bytes outside the blob must never be compared, inside it would show
    std::memcpy(fresh.data() + r[0].dst_off, sg.data() + r[0].src_off, r[0].len);
    std::memcpy(fresh.data() + r[1].dst_off, su.data() + r[1].src_off, r[1].len);
    std::memcpy(fresh.data() + 2 * Ly.src_gu, sd.data(), Ly.src_dn);
    glmfast::tp_down_extract(fresh.data() + 2 * Ly.src_gu, fresh.data() + Ly.down_off, Ly, n_embd);
    ++g_checks;
    if (std::memcmp(fresh.data(), legacy.data(), Ly.blob) != 0) {
        size_t i = 0;
        while (i < Ly.blob && fresh[i] == legacy[i]) ++i;
        std::printf("FAIL %s: blob differs at byte %zu of %zu\n", what, i, Ly.blob);
        ++g_fails;
    }
}

#ifdef __linux__
// mode 2's reader (MAYA_GLM_TP_SLICE_READ=2): a temp file, patterned; the buffered fd must serve the same
// bytes at aligned and unaligned spans, before and after a DONTNEED sweep - eviction must never eat data
void io_spans() {
    char path[] = "/tmp/glm_tp_slice_testXXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) { std::printf("glm_tp_slice_test: mkstemp failed, IO checks skipped\n"); return; }
    const size_t n = 1u << 20;
    std::vector<uint8_t> src(n);
    for (size_t i = 0; i < n; ++i) src[i] = pat(i, 7);
    size_t put = 0;
    while (put < n) {
        const ssize_t w = ::write(fd, src.data() + put, n - put);
        if (w <= 0) break;
        put += (size_t) w;
    }
    ++g_checks;
    if (put != n) { std::printf("FAIL io: the temp file write\n"); ++g_fails; }
    Glm5Model::Shard sh;
    sh.path = path;
    sh.fd = fd;   // base/fd_direct stay null/-1: the buffered fd is the whole story here
    const uint64_t offs[] = {0, 4096, 12345, n - 1000};
    const size_t lens[] = {4096, 65536, 1000, 1000};
    for (int k = 0; k < 4; ++k) {
        std::vector<uint8_t> got(lens[k], 0);
        glmfast::read_slice_cached(sh, offs[k], lens[k], got.data());
        ++g_checks;
        if (std::memcmp(got.data(), src.data() + offs[k], lens[k]) != 0) {
            std::printf("FAIL io: span %llu+%zu reads wrong bytes\n", (unsigned long long) offs[k], lens[k]);
            ++g_fails;
        }
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);   // the load's sweep shape; reading again must change nothing
    std::vector<uint8_t> again(65536, 0);
    glmfast::read_slice_cached(sh, 4096, 65536, again.data());
    ++g_checks;
    if (std::memcmp(again.data(), src.data() + 4096, 65536) != 0) {
        std::printf("FAIL io: the post-eviction read\n");
        ++g_fails;
    }
    close(fd);
    std::remove(path);
}
#endif

// the mode-2 batch counters: exactly one member is last per batch, a batch past the count says false
// (the load's sweep then evicts), and reset leaves nothing alive
void warm_counters() {
    glmfast::tp_warm_batches(3);
    int last[3] = {0, 0, 0};
    for (int m = 0; m < 4; ++m)
        for (int bi = 0; bi < 3; ++bi) last[bi] += glmfast::tp_warm_batch_last((size_t) bi, 4) ? 1 : 0;
    ++g_checks;
    if (last[0] != 1 || last[1] != 1 || last[2] != 1) {
        std::printf("FAIL warm counters: last-per-batch %d/%d/%d, want 1/1/1\n", last[0], last[1], last[2]);
        ++g_fails;
    }
    ++g_checks;
    if (glmfast::tp_warm_batch_last(3, 4)) { std::printf("FAIL warm counters: a batch past the count said last\n"); ++g_fails; }
    glmfast::tp_warm_reset();   // a reload's window: nothing is last, nobody hangs on it
    ++g_checks;
    if (glmfast::tp_warm_batch_last(0, 4)) { std::printf("FAIL warm counters: alive after reset\n"); ++g_fails; }
}

}  // namespace

int main() {
    // linear types: any f0/ff splits a TP plan can hand out (TP=2/3/4 members over small shapes)
    one("f32 full", 8, 16, gf::kTypeF32, gf::kTypeF32, 0, 16);
    one("bf16 first quarter", 8, 16, gf::kTypeBF16, gf::kTypeBF16, 0, 4);
    one("bf16 middle third", 40, 96, gf::kTypeBF16, gf::kTypeF32, 32, 32);
    one("f32 last of four", 40, 96, gf::kTypeF32, gf::kTypeBF16, 72, 24);
    one("mixed odd", 64, 144, gf::kTypeBF16, gf::kTypeF32, 17, 100);
    // block-quantized types (Maya-M's family): f0 and ff on 256-value block boundaries, as tp_plan cuts
    one("iq2_s first of four", 512, 1024, kTypeIQ2_S, kTypeIQ2_S, 0, 256);
    one("iq2_s last odd member", 512, 1024, kTypeIQ2_S, kTypeQ4_K, 768, 256);
    one("q4_k middle of three", 512, 1024, kTypeQ4_K, kTypeIQ2_S, 256, 512);
    // the ff <= 0 guard: no slice, no ranges
    {
        Layer Ly{};
        glmfast::TpSliceRange r[2];
        ++g_checks;
        if (glmfast::tp_gate_up_ranges(Ly, r) != 0) { std::printf("FAIL ff=0 should give no ranges\n"); ++g_fails; }
    }
#ifdef __linux__
    io_spans();   // MAYA_GLM_TP_SLICE_READ=2's buffered reader
#endif
    warm_counters();   // ... and its eviction rendezvous
    if (g_fails != 0) {
        std::printf("glm_tp_slice_test: FAIL (%d of %d checks)\n", g_fails, g_checks);
        return 1;
    }
    std::printf("glm_tp_slice_test: OK (%d checks, the slice reads assemble what tp_compact assembles, byte for byte)\n",
                g_checks);
    return 0;
}
