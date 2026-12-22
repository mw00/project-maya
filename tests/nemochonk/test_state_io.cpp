// Project Maya - nemochonk
//
// Direct unit tests for backend state_io() (seq_write / seq_read / rp_write / rp_read) across CPU and GPU backends:
//   - standard VRAM KV (f16, q8, f32, auto crossing threshold)
//   - streamed host-RAM KV with VRAM ring wrap (--kv-streaming on --kv-resident 16)
//   - MTP state roundtrip (last_h + mtp_kv + draft parity)
//   - restore point export/import (rp_write / rp_read) + seq_restore
//   - seq_restore / seq_fork far behind the sequence's end (--kv seal4, resident and streamed): the logits after it are
//     those of a sequence that never went past the point
//   - error safety: truncated, trailing bytes, bad magic/version, KV mismatch, over-ctx leave live seq untouched
#include "nc_backend.h"
#include "nc_model.h"

#if defined(NC_WITH_CUDA) || defined(NC_WITH_HIP) || defined(NC_WITH_SYCL)
#include "nc_cuda.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

std::vector<float> append_and_logits(nc::backend & be, int32_t seq, const std::vector<int32_t> & toks) {
    std::vector<float> out;
    const nc::seq_input in{(int64_t) toks.size(), toks.data(), nullptr};
    nc::append_options ao{};
    ao.logits = nc::logits_mode::last;
    ao.logits_out = &out;
    (void) be.append(seq, in, ao);
    return out;
}

bool expect_throw(const char * label, const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return true;
    }
    std::cerr << "FAIL: expected exception for " << label << "\n";
    return false;
}

bool check_logits_exact(const char * tag, const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        std::cerr << "FAIL [" << tag << "]: logits size mismatch (" << a.size() << " vs " << b.size() << ")\n";
        return false;
    }
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
        float mx = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            mx = std::max(mx, std::fabs(a[i] - b[i]));
        }
        std::cerr << "FAIL [" << tag << "]: logits not bit-exact (max_abs_diff=" << mx << ")\n";
        return false;
    }
    return true;
}

bool run_suite(const std::string & tag, nc::backend & be, int64_t prompt_len, bool with_mtp) {
    if (!be.state_io()) {
        std::cerr << "FAIL [" << tag << "]: state_io() returned false\n";
        return false;
    }
    const int32_t V = (int32_t) be.info().n_vocab;
    std::vector<int32_t> sess_a((size_t) prompt_len);
    std::vector<int32_t> sess_b((size_t) (prompt_len / 2 + 3));
    std::vector<int32_t> turn_a = {3 % V, 7 % V, 11 % V, 13 % V};
    for (size_t i = 0; i < sess_a.size(); ++i) { sess_a[i] = 1 + (int32_t) ((i * 5 + 1) % (size_t) (V - 1)); }
    for (size_t i = 0; i < sess_b.size(); ++i) { sess_b[i] = 1 + (int32_t) ((i * 9 + 4) % (size_t) (V - 1)); }

    const int32_t s = be.seq_new();
    // 1. Empty sequence roundtrip
    std::vector<uint8_t> empty_bytes;
    be.seq_write(s, empty_bytes);
    be.seq_read(s, empty_bytes.data(), empty_bytes.size());
    if (be.seq_len(s) != 0) {
        std::cerr << "FAIL [" << tag << "]: empty seq roundtrip len=" << be.seq_len(s) << "\n";
        return false;
    }

    // 2. Uninterrupted baseline for Session A + turn_a
    const std::vector<float> a_prompt_lg = append_and_logits(be, s, sess_a);
    const nc::restore_point rp_mid = be.rp_take(s);
    std::vector<uint8_t> rp_bytes;
    be.rp_write(rp_mid.id, rp_bytes);

    std::vector<uint8_t> saved_a;
    const auto t0 = std::chrono::steady_clock::now();
    be.seq_write(s, saved_a);
    const auto t1 = std::chrono::steady_clock::now();

    std::vector<int32_t> draft_before;
    if (with_mtp) {
        be.draft(s, turn_a[0], 3, 0.0f, draft_before);
    }
    const std::vector<float> ref_turn_lg = append_and_logits(be, s, turn_a);

    // 3. Switch to Session B (overwriting the single live slot)
    be.seq_clear(s);
    (void) append_and_logits(be, s, sess_b);
    if (be.seq_len(s) != (int64_t) sess_b.size()) {
        std::cerr << "FAIL [" << tag << "]: session B len mismatch\n";
        return false;
    }

    // 4. Restore Session A from bytes and verify bit-exact continuation + MTP drafts
    const auto t2 = std::chrono::steady_clock::now();
    be.seq_read(s, saved_a.data(), saved_a.size());
    const auto t3 = std::chrono::steady_clock::now();
    if (be.seq_len(s) != (int64_t) sess_a.size()) {
        std::cerr << "FAIL [" << tag << "]: restored session A len mismatch\n";
        return false;
    }
    if (with_mtp) {
        std::vector<int32_t> draft_after;
        be.draft(s, turn_a[0], 3, 0.0f, draft_after);
        if (draft_after != draft_before) {
            std::cerr << "FAIL [" << tag << "]: MTP draft mismatch after seq_read\n";
            return false;
        }
    }
    const std::vector<float> got_turn_lg = append_and_logits(be, s, turn_a);
    if (!check_logits_exact((tag + ":turn_a").c_str(), ref_turn_lg, got_turn_lg)) {
        return false;
    }

    // 5. Re-import restore point from bytes and rewind back to end of sess_a, then re-run turn_a
    be.rp_free(rp_mid.id);
    const nc::restore_point rp_imp = be.rp_read(rp_bytes.data(), rp_bytes.size());
    if (rp_imp.pos != (int64_t) sess_a.size()) {
        std::cerr << "FAIL [" << tag << "]: imported rp pos mismatch\n";
        return false;
    }
    be.seq_restore(s, rp_imp.id);
    be.rp_free(rp_imp.id);
    const std::vector<float> rewind_lg = append_and_logits(be, s, turn_a);
    if (!check_logits_exact((tag + ":rp_rewind").c_str(), ref_turn_lg, rewind_lg)) {
        return false;
    }

    // 6. Error & corruption checks: seq must stay untouched when seq_read throws
    const int64_t len_before = be.seq_len(s);
    std::vector<uint8_t> bad_magic = saved_a;
    bad_magic[0] ^= 0xFFu;
    if (!expect_throw("bad magic", [&] { be.seq_read(s, bad_magic.data(), bad_magic.size()); })) { return false; }

    std::vector<uint8_t> bad_ver = saved_a;
    bad_ver[4] ^= 0x01u;
    if (!expect_throw("bad version", [&] { be.seq_read(s, bad_ver.data(), bad_ver.size()); })) { return false; }

    if (!expect_throw("truncated seq", [&] { be.seq_read(s, saved_a.data(), saved_a.size() - 1); })) { return false; }

    std::vector<uint8_t> trailing = saved_a;
    trailing.push_back(0xAAu);
    if (!expect_throw("trailing bytes", [&] { be.seq_read(s, trailing.data(), trailing.size()); })) { return false; }

    if (!expect_throw("truncated rp", [&] { (void) be.rp_read(rp_bytes.data(), rp_bytes.size() - 4); })) { return false; }
    std::vector<uint8_t> rp_trail = rp_bytes;
    rp_trail.push_back(0x55u);
    if (!expect_throw("trailing rp", [&] { (void) be.rp_read(rp_trail.data(), rp_trail.size()); })) { return false; }

    if (be.seq_len(s) != len_before) {
        std::cerr << "FAIL [" << tag << "]: seq length changed after failed seq_read\n";
        return false;
    }

    // Verify the untouched sequence still produces finite logits on one more token
    const std::vector<float> tail_lg = append_and_logits(be, s, {1});
    if (tail_lg.empty() || !std::isfinite(tail_lg[0])) {
        std::cerr << "FAIL [" << tag << "]: corrupted seq after failed seq_read\n";
        return false;
    }

    const double save_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double load_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    std::printf("[%s] PASS (len=%lld, bytes=%zu, save=%.2fms, load=%.2fms, bit-exact)\n",
                tag.c_str(), (long long) prompt_len, saved_a.size(), save_ms, load_ms);
    be.seq_free(s);
    return true;
}

std::vector<int32_t> tokens_of(int64_t n, uint32_t seed, int32_t V) {
    std::vector<int32_t> t((size_t) n);
    uint32_t x = seed * 2654435761u + 1u;
    for (auto & v : t) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        v = 1 + (int32_t) (x % (uint32_t) (V - 1));
    }
    return t;
}

// `turn` read in one call (the prefill path), then its first tokens again one at a time (the decode path)
std::vector<float> turn_logits(nc::backend & be, int32_t seq, const std::vector<int32_t> & turn, int decode) {
    std::vector<float> all;
    for (int i = 0; i < decode; ++i) {
        const std::vector<float> l = append_and_logits(be, seq, {turn[(size_t) i]});
        all.insert(all.end(), l.begin(), l.end());
    }
    const std::vector<float> l = append_and_logits(be, seq, turn);
    all.insert(all.end(), l.begin(), l.end());
    return all;
}

// A sequence cut back `over` inputs to a point at `at`, and a fork of it there, against one that ended there.
bool run_rewind(const std::string & tag, nc::backend & be, int64_t at, int64_t over) {
    const int32_t V = (int32_t) be.info().n_vocab;
    const std::vector<int32_t> head = tokens_of(at, 7, V), more = tokens_of(over, 11, V), turn = tokens_of(24, 13, V);
    const int32_t ref = be.seq_new(), s = be.seq_new(), f = be.seq_new();
    (void) append_and_logits(be, ref, head);
    const std::vector<float> want = turn_logits(be, ref, turn, 12);

    (void) append_and_logits(be, s, head);
    const nc::restore_point rp = be.rp_take(s);
    (void) append_and_logits(be, s, more);
    (void) append_and_logits(be, f, more);  // (the fork's target held something else)
    be.seq_fork(s, f, rp.id);
    bool ok = check_logits_exact((tag + ":fork").c_str(), want, turn_logits(be, f, turn, 12));
    // the source goes on as if nothing had happened
    be.seq_clear(ref);
    (void) append_and_logits(be, ref, head);
    (void) append_and_logits(be, ref, more);
    ok = check_logits_exact((tag + ":source").c_str(), turn_logits(be, ref, turn, 12), turn_logits(be, s, turn, 12)) && ok;
    be.seq_restore(s, rp.id);
    ok = check_logits_exact((tag + ":rewind").c_str(), want, turn_logits(be, s, turn, 12)) && ok;
    be.rp_free(rp.id);
    be.seq_free(ref);
    be.seq_free(s);
    be.seq_free(f);
    if (ok) { std::printf("[%s] PASS (point %lld, %lld past it, bit-exact)\n", tag.c_str(), (long long) at, (long long) over); }
    return ok;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "usage: nc_test_state_io <tiny_model.gguf> [--device ID]\n";
        return 2;
    }
    int dev_id = 0;
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--device" && i + 1 < argc) {
            dev_id = std::atoi(argv[++i]);
        }
    }
    nc::model_load_options lopt;
    lopt.require_mtp = false;
    std::unique_ptr<nc::model> m = nc::model::load(argv[1], lopt);

    // CPU baseline sanity
    {
        nc::cpu_backend_options copt;
        copt.n_ctx = 128;
        copt.n_seq_max = 1;
        copt.kv = "f16";
        copt.mtp = m->has_mtp();
        auto be = nc::make_cpu_backend(*m, copt);
        if (!run_suite("cpu:f16", *be, 24, m->has_mtp())) { return 1; }
    }

#if defined(NC_WITH_CUDA) || defined(NC_WITH_HIP) || defined(NC_WITH_SYCL)
    struct Case {
        const char * name;
        const char * kv;
        const char * stream;
        int64_t      res;
        int64_t      plen;
        bool         mtp;
    };
    const bool has_mtp = m->has_mtp();
    if (m->hp.head_dim == 256) {  // --kv seal4 needs 256-wide heads (make_tiny_gguf.py --head-dim 256)
        bool ok = true;
        struct S4 { const char * name; const char * stream; int64_t res; };
        for (const S4 & c : {S4{"seal4", "off", 0}, S4{"seal4-stream64", "on", 64}, S4{"seal4-stream256", "on", 256}}) {
            for (int mtp = 0; mtp <= (has_mtp ? 1 : 0); ++mtp) {
                nc::cuda_backend_options gopt;
                gopt.devices      = {dev_id};
                gopt.n_ctx        = 4096;
                gopt.n_seq_max    = 3;
                gopt.kv           = "seal4";
                gopt.kv_streaming = c.stream;
                gopt.kv_resident  = c.res;
                gopt.mtp          = mtp != 0;
                auto be = nc::make_cuda_backend(*m, gopt);
                const std::string tag = std::string("gpu:") + c.name + (mtp ? "+mtp" : "");
                for (const int64_t n : {24, 100, 130, 407, 1200}) { ok = run_suite(tag, *be, n, mtp != 0) && ok; }
                for (const int64_t at : {60, 128, 137, 400, 1003}) {
                    for (const int64_t over : {20, 300, 1500}) {
                        ok = run_rewind(tag + ":" + std::to_string(at) + "+" + std::to_string(over), *be, at, over) && ok;
                    }
                }
            }
        }
        std::cout << (ok ? "nc_test_state_io (seal4): PASS\n" : "nc_test_state_io (seal4): FAIL\n");
        return ok ? 0 : 1;
    }
    const std::vector<Case> cases = {
        {"gpu:f16",           "f16",  "off", 0,  24, false},
        {"gpu:q8",            "q8",   "off", 0,  24, false},
        {"gpu:f32",           "f32",  "off", 0,  24, false},
        {"gpu:auto-pre",      "auto", "off", 0,  20, false},
        {"gpu:auto-post",     "auto", "off", 0,  44, false},
        {"gpu:stream-wrap",   "f16",  "on",  16, 40, false},
        {"gpu:stream-q8wrap", "q8",   "on",  16, 40, false},
        {"gpu:stream-auto",   "auto", "on",  16, 44, false},
    };
    // Lower auto KV threshold so 44 tokens triggers in-place f16->q8 switch in tests.
#if defined(_WIN32)
    _putenv_s("MAYA_NC_KV_AUTO_THRESHOLD", "32");
#else
    setenv("MAYA_NC_KV_AUTO_THRESHOLD", "32", 1);
#endif
    for (const Case & c : cases) {
        nc::cuda_backend_options gopt;
        gopt.devices      = {dev_id};
        gopt.n_ctx        = 128;
        gopt.n_seq_max    = 1;
        gopt.kv           = c.kv;
        gopt.kv_streaming = c.stream;
        gopt.kv_resident  = c.res;
        gopt.mtp          = c.mtp;
        auto be = nc::make_cuda_backend(*m, gopt);
        if (!run_suite(c.name, *be, c.plen, c.mtp)) { return 1; }
    }
    if (has_mtp) {
        nc::cuda_backend_options gopt;
        gopt.devices      = {dev_id};
        gopt.n_ctx        = 128;
        gopt.n_seq_max    = 1;
        gopt.kv           = "f16";
        gopt.kv_streaming = "off";
        gopt.mtp          = true;
        auto be = nc::make_cuda_backend(*m, gopt);
        if (!run_suite("gpu:f16+mtp", *be, 24, true)) { return 1; }

        gopt.kv_streaming = "on";
        gopt.kv_resident  = 16;
        auto be_st = nc::make_cuda_backend(*m, gopt);
        if (!run_suite("gpu:stream+mtp", *be_st, 40, true)) { return 1; }
    }

    // Cross-KV-type rejection check (f16 bytes rejected by q8 backend)
    {
        nc::cuda_backend_options g1;
        g1.devices = {dev_id}; g1.n_ctx = 64; g1.n_seq_max = 1; g1.kv = "f16"; g1.kv_streaming = "off";
        auto be1 = nc::make_cuda_backend(*m, g1);
        const int32_t s1 = be1->seq_new();
        (void) append_and_logits(*be1, s1, {1, 2, 3, 4});
        std::vector<uint8_t> f16_bytes;
        be1->seq_write(s1, f16_bytes);
        be1->seq_free(s1);

        nc::cuda_backend_options g2 = g1;
        g2.kv = "q8";
        auto be2 = nc::make_cuda_backend(*m, g2);
        const int32_t s2 = be2->seq_new();
        if (!expect_throw("f16 state into q8 backend", [&] { be2->seq_read(s2, f16_bytes.data(), f16_bytes.size()); })) {
            return 1;
        }
        be2->seq_free(s2);

        nc::cuda_backend_options g3 = g1;
        g3.n_ctx = 2;
        auto be3 = nc::make_cuda_backend(*m, g3);
        const int32_t s3 = be3->seq_new();
        if (!expect_throw("over-ctx state", [&] { be3->seq_read(s3, f16_bytes.data(), f16_bytes.size()); })) {
            return 1;
        }
        be3->seq_free(s3);
    }
#endif
    std::cout << "nc_test_state_io: PASS\n";
    return 0;
}
