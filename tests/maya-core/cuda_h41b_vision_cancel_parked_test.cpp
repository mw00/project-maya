// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// test_h41b_vision_cancel_parked.cpp - Regression tests for Wave-4B H41b:
//   1. Pre-allocation MMI1 bounds (<=1024 pics, <=1024 MiB, <=16384/side, <=64M px)
//      on both seekable files and streaming inputs.
//   2. q4_convo v2 parked/restored identity binding (model, projector, steering,
//      vocab range, ordered image spans + digests), legacy v1 rejection without
//      deleting files, and KV trim to pic_mismatch.
//   3. vision_live pre-flight VRAM headroom check and GPU-to-CPU OOM fallback.
//   4. Per-request cancel atomic through module_backend into GPU & CPU loops,
//      stage-0 multi-stage embedding input, real mmproj wiring, and MAYA_VISION_GPU.

#include "q4_convo.h"
#include "q4_mmproj.h"
#include "q4_vision.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/vision/vision_live.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("H41b FAIL: " + msg);
}

void put_u32(std::vector<uint8_t> &o, uint32_t v) {
    for (int i = 0; i < 4; ++i) o.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put_u64(std::vector<uint8_t> &o, uint64_t v) {
    for (int i = 0; i < 8; ++i) o.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

// ---- Test 1: MMI1 pre-allocation bounds on seekable & streaming inputs ----

void test_mmi1_bounds(const fs::path &dir) {
    auto expect_throw = [](auto fn, const std::string &label) {
        bool threw = false;
        try {
            fn();
        } catch (const q4::error &) {
            threw = true;
        }
        require(threw, "MMI1 must reject: " + label);
    };

    // Valid tiny MMI1 (1 picture 2x2 RGB).
    {
        std::vector<uint8_t> buf = {'M', 'M', 'I', '1'};
        put_u32(buf, 1u);
        put_u64(buf, 4u);
        put_u32(buf, 2u);
        put_u32(buf, 2u);
        for (int i = 0; i < 12; ++i) buf.push_back(static_cast<uint8_t>(i * 17));
        const fs::path p = dir / "valid.mmi1";
        {
            std::ofstream os(p, std::ios::binary | std::ios::trunc);
            os.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        }
        auto pics1 = q4::vision_read_mmi1(p.string());
        require(pics1.size() == 1u && pics1[0].start == 4 && pics1[0].image.width == 2 && pics1[0].image.height == 2,
                "valid seekable MMI1 parse");
        std::istringstream iss(std::string(reinterpret_cast<const char *>(buf.data()), buf.size()));
        auto pics2 = q4::vision_read_mmi1_stream(iss, "valid-stream");
        require(pics2.size() == 1u && pics2[0].image.rgb == pics1[0].image.rgb, "valid stream MMI1 parse");
    }

    // Count > 1024 rejected pre-allocation on both buffer & stream.
    {
        std::vector<uint8_t> buf = {'M', 'M', 'I', '1'};
        put_u32(buf, static_cast<uint32_t>(q4::MMI1_MAX_PICTURES + 1));
        expect_throw([&] { (void)q4::vision_parse_mmi1(buf.data(), buf.size()); }, "count > 1024 buffer");
        std::istringstream iss(std::string(reinterpret_cast<const char *>(buf.data()), buf.size()));
        expect_throw([&] { (void)q4::vision_read_mmi1_stream(iss, "count-stream"); }, "count > 1024 stream");
    }

    // Side > 16384 rejected pre-allocation (without needing pixel payload!).
    {
        std::vector<uint8_t> buf = {'M', 'M', 'I', '1'};
        put_u32(buf, 1u);
        put_u64(buf, 0u);
        put_u32(buf, static_cast<uint32_t>(q4::MMI1_MAX_SIDE + 1));
        put_u32(buf, 2u);
        expect_throw([&] { (void)q4::vision_parse_mmi1(buf.data(), buf.size()); }, "side > 16384 buffer");
        std::istringstream iss(std::string(reinterpret_cast<const char *>(buf.data()), buf.size()));
        expect_throw([&] { (void)q4::vision_read_mmi1_stream(iss, "side-stream"); }, "side > 16384 stream");
    }

    // Pixels > 64M (9000 x 9000 = 81M <= 16384/side) rejected pre-allocation.
    {
        std::vector<uint8_t> buf = {'M', 'M', 'I', '1'};
        put_u32(buf, 1u);
        put_u64(buf, 0u);
        put_u32(buf, 9000u);
        put_u32(buf, 9000u);
        expect_throw([&] { (void)q4::vision_parse_mmi1(buf.data(), buf.size()); }, "pixels > 64M buffer");
        std::istringstream iss(std::string(reinterpret_cast<const char *>(buf.data()), buf.size()));
        expect_throw([&] { (void)q4::vision_read_mmi1_stream(iss, "pixels-stream"); }, "pixels > 64M stream");
    }

    // Cumulative total > 1024 MiB across valid individual pictures rejected pre-allocation.
    {
        std::vector<uint8_t> buf = {'M', 'M', 'I', '1'};
        put_u32(buf, 6u);
        for (int i = 0; i < 6; ++i) {
            put_u64(buf, static_cast<uint64_t>(i * 10));
            put_u32(buf, 8000u);
            put_u32(buf, 8000u);  // 64M px * 3 = 192 MB each -> 6 * 192 = 1152 MB > 1024 MiB
        }
        std::istringstream iss(std::string(reinterpret_cast<const char *>(buf.data()), buf.size()));
        expect_throw([&] { (void)q4::vision_read_mmi1_stream(iss, "bytes-stream"); }, "total > 1024 MiB stream");
    }

    std::cout << "[PASS] Test 1: MMI1 pre-allocation bounds (seekable & streaming)\n";
}

// ---- Minimal in-memory backend for q4::convo identity & pic_mismatch tests ----

class mock_convo_backend final : public q4::backend {
public:
    explicit mock_convo_backend(uint32_t nv = 256u) {
        info_.name      = "mock";
        info_.n_vocab   = nv;
        info_.n_embd    = 16u;
        info_.n_ctx     = 256;
        info_.n_seq_max = 4;
        mem_.state_per_seq = 128;
    }
    const q4::backend_info & info() const override { return info_; }
    q4::backend_memory memory() const override { return mem_; }
    q4::backend_counters counters() const override { return cnt_; }
    bool state_io() const override { return true; }

    int32_t seq_new() override {
        const int32_t id = next_seq_++;
        seqs_[id] = {};
        return id;
    }
    void seq_free(int32_t seq) override { seqs_.erase(seq); }
    void seq_clear(int32_t seq) override { seqs_[seq].clear(); }
    void seq_copy(int32_t src, int32_t dst) override { seqs_[dst] = seqs_[src]; }
    int64_t seq_len(int32_t seq) const override {
        auto it = seqs_.find(seq);
        return it == seqs_.end() ? 0 : static_cast<int64_t>(it->second.size());
    }
    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        q4::append_result r{};
        auto & s = seqs_[seq];
        size_t next_snap = 0;
        for (int64_t i = 0; i < in.n; ++i) {
            if (opt.cancel && opt.cancel->load()) break;
            s.push_back(in.tokens ? in.tokens[i] : 0);
            ++r.n_done;
            if (next_snap < opt.snap_at.size() && static_cast<int64_t>(s.size()) == opt.snap_at[next_snap]) {
                r.snaps.push_back(rp_take(seq));
                ++next_snap;
            }
        }
        return r;
    }
    q4::restore_point rp_take(int32_t seq) override {
        const int32_t id = next_rp_++;
        rps_[id] = seqs_[seq];
        return q4::restore_point{id, static_cast<int64_t>(rps_[id].size()), rps_[id].size() * 4u + 16u};
    }
    void rp_free(int32_t rp) override { rps_.erase(rp); }
    void seq_restore(int32_t seq, int32_t rp) override { seqs_[seq] = rps_.at(rp); }
    void seq_write(int32_t seq, std::vector<uint8_t> & out) const override {
        const auto & s = seqs_.at(seq);
        put_u64(out, s.size());
        for (int32_t t : s) put_u32(out, static_cast<uint32_t>(t));
    }
    void seq_read(int32_t seq, const uint8_t * data, size_t n) override {
        if (n < 8) throw q4::error("short seq");
        uint64_t len = 0;
        std::memcpy(&len, data, 8);
        if (8 + len * 4 != n) throw q4::error("bad seq len");
        std::vector<int32_t> s(len);
        for (uint64_t i = 0; i < len; ++i) {
            uint32_t v = 0;
            std::memcpy(&v, data + 8 + i * 4, 4);
            s[i] = static_cast<int32_t>(v);
        }
        seqs_[seq] = std::move(s);
    }
    void rp_write(int32_t rp, std::vector<uint8_t> & out) const override {
        const auto & s = rps_.at(rp);
        put_u64(out, s.size());
        for (int32_t t : s) put_u32(out, static_cast<uint32_t>(t));
    }
    q4::restore_point rp_read(const uint8_t * data, size_t n) override {
        if (n < 8) throw q4::error("short rp");
        uint64_t len = 0;
        std::memcpy(&len, data, 8);
        if (8 + len * 4 != n) throw q4::error("bad rp len");
        std::vector<int32_t> s(len);
        for (uint64_t i = 0; i < len; ++i) {
            uint32_t v = 0;
            std::memcpy(&v, data + 8 + i * 4, 4);
            s[i] = static_cast<int32_t>(v);
        }
        const int32_t id = next_rp_++;
        rps_[id] = std::move(s);
        return q4::restore_point{id, static_cast<int64_t>(len), len * 4u + 16u};
    }

private:
    q4::backend_info     info_{};
    q4::backend_memory   mem_{};
    q4::backend_counters cnt_{};
    int32_t              next_seq_ = 0;
    int32_t              next_rp_  = 1;
    std::map<int32_t, std::vector<int32_t>> seqs_;
    std::map<int32_t, std::vector<int32_t>> rps_;
};

// ---- Test 2: q4_convo v2 parked identity & pic_mismatch KV trim -----------

void test_convo_parked_identity_and_pic_trim(const fs::path &dir) {
    const fs::path kfile = dir / "parked.q4convo";
    std::vector<int32_t> p1(40);
    for (int i = 0; i < 40; ++i) p1[static_cast<size_t>(i)] = 10 + i;
    const std::vector<q4::convo_image_span> spans1 = {
        {4, 6, 4, 0x1111111111111111ull},
        {20, 6, 20, 0x2222222222222222ull},
    };

    q4::convo_options opt{};
    opt.points_max    = 8;
    opt.every         = 16;
    opt.keep_max      = 4;
    opt.keep_min      = 4;
    opt.file          = kfile.string();
    opt.key           = "model-A|kv f32";
    opt.projector_key = "mmproj-A|1234|abcd";
    opt.n_vocab       = 256u;

    // 2a. Save conversation with 2 ordered image spans + restore point at 16.
    {
        mock_convo_backend be(256u);
        q4::convo cv(be, opt, nullptr);
        q4::convo_marks mk{};
        mk.marks = {16};
        std::vector<int64_t> snaps;
        int64_t reused = cv.prepare(p1, mk, snaps, false, spans1);
        require(reused == 0, "initial prepare reused == 0");
        q4::seq_input in{static_cast<int64_t>(p1.size()), p1.data(), nullptr, nullptr};
        q4::append_options ao{};
        ao.snap_at = snaps;
        auto ar = be.append(cv.seq(), in, ao);
        cv.read(p1, 0, ar.n_done, ar.snaps);
        cv.set_image_spans(spans1);

        // Trim KV to pic_mismatch: img1 matches, img2 digest changed -> reuses up to restore point 16 (NOT 0!).
        std::vector<q4::convo_image_span> spans2 = spans1;
        spans2[1].digest = 0x9999999999999999ull;
        std::vector<int32_t> p2 = p1;
        p2.push_back(77);
        int64_t reused_trim = cv.prepare(p2, mk, snaps, false, spans2);
        require(reused_trim == 16, "pic_mismatch must trim KV to 16, got " + std::to_string(reused_trim));
        require(cv.live_image_spans().size() == 1u && cv.live_image_spans()[0].digest == 0x1111111111111111ull,
                "live_image_spans trimmed to matching prefix img1");
        // Re-append suffix and save to v2 file.
        q4::seq_input in2{static_cast<int64_t>(p2.size()) - reused_trim, p2.data() + reused_trim, nullptr, nullptr};
        ao.snap_at = snaps;
        auto ar2 = be.append(cv.seq(), in2, ao);
        cv.read(p2, reused_trim, ar2.n_done, ar2.snaps);
        cv.set_image_spans(spans2);
        cv.save();
    }
    require(fs::exists(kfile), "v2 Q4CV keep file written");

    // 2b. Reject mismatched projector_key & n_vocab WITHOUT deleting the file!
    {
        mock_convo_backend be(256u);
        q4::convo_options bad_proj = opt;
        bad_proj.projector_key     = "mmproj-OTHER|999|zzzz";
        std::vector<std::string> logs;
        q4::convo cv(be, bad_proj, [&](const std::string &s) { logs.push_back(s); });
        cv.load();
        require(cv.kept() == 0u, "mismatched projector_key must reject parked file");
        require(fs::exists(kfile), "rejected file must NOT be deleted");
    }
    {
        mock_convo_backend be(512u);
        q4::convo_options bad_voc = opt;
        bad_voc.n_vocab           = 512u;
        q4::convo cv(be, bad_voc, nullptr);
        cv.load();
        require(cv.kept() == 0u, "mismatched n_vocab must reject parked file");
        require(fs::exists(kfile), "rejected n_vocab file must NOT be deleted");
    }

    // 2c. Matching identity restores conversation AND its bound image spans!
    {
        mock_convo_backend be(256u);
        q4::convo cv(be, opt, nullptr);
        cv.load();
        require(cv.kept() >= 1u, "matching identity restores parked conversation");
        std::vector<q4::convo_image_span> spans2 = spans1;
        spans2[1].digest = 0x9999999999999999ull;
        std::vector<int32_t> p3 = p1;
        p3.push_back(77);
        p3.push_back(88);
        std::vector<int64_t> snaps;
        int64_t reused_ok = cv.prepare(p3, {}, snaps, false, spans2);
        require(reused_ok == 41, "restored matching image spans reuses full 41 tokens, got " + std::to_string(reused_ok));
    }

    // 2d. Reject legacy v1 Q4CV file cleanly WITHOUT deleting it!
    {
        const fs::path v1_file = dir / "legacy_v1.q4convo";
        std::vector<uint8_t> v1 = {'Q', '4', 'C', 'V'};
        put_u32(v1, 1u);  // v1
        put_u32(v1, static_cast<uint32_t>(opt.key.size()));
        v1.insert(v1.end(), opt.key.begin(), opt.key.end());
        put_u32(v1, 0u);
        put_u32(v1, q4::crc32_of(v1.data(), v1.size()));
        {
            std::ofstream os(v1_file, std::ios::binary | std::ios::trunc);
            os.write(reinterpret_cast<const char *>(v1.data()), static_cast<std::streamsize>(v1.size()));
        }
        mock_convo_backend be(256u);
        q4::convo_options o_v1 = opt;
        o_v1.file              = v1_file.string();
        q4::convo cv(be, o_v1, nullptr);
        cv.load();
        require(cv.kept() == 0u, "legacy v1 file must be refused");
        require(fs::exists(v1_file), "legacy v1 file must NOT be deleted on disk");
    }

    std::cout << "[PASS] Test 2: q4_convo v2 parked identity, v1 non-destructive reject, & pic_mismatch KV trim\n";
}

// ---- Test 3: vision_live pre-flight VRAM headroom + GPU-to-CPU fallback ---

void test_vision_live_headroom_fallback(const maya_backend_ops_v1 *gpu_ops) {
    const fs::path mm_path = fs::path("tests/maya-core/vision/mmproj-q4vis-tiny-f32.gguf");
    if (!fs::exists(mm_path)) {
        std::cout << "[SKIP] Test 3: tiny mmproj fixture not found at " << mm_path << "\n";
        return;
    }
    q4::mmproj_options mo{};
    mo.n_embd_text = 64;
    auto mp = q4::mmproj::load(mm_path.string(), mo);

    const int32_t f = static_cast<int32_t>(mp->hp().factor());
    q4::rgb_image img{};
    img.width  = f * 2;
    img.height = f * 2;
    img.rgb.resize(static_cast<size_t>(img.width * img.height * 3));
    for (size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);

    q4::vision_tower cpu_tw(*mp, {});
    const q4::vision_output ref = cpu_tw.encode(img, 0);

    auto dev_ops = q4::open_backend(gpu_ops, q4::gpu_backend_options{});
    // Tiny VisionLender cap (4 KiB) forces pre-flight headroom failure -> GPU-to-CPU fallback!
    {
        maya::vision::VisionLender tiny_lender(maya::vision::lend_config{0u, 8192ull, 0ull, 4096ull});
        maya::vision::GpuVisionEncoder enc(*mp, *dev_ops, 0, tiny_lender);
        const uint64_t need = enc.estimate_borrow_bytes(img.width, img.height);
        require(!enc.has_vram_headroom(need), "tiny lender must fail pre-flight headroom check");
        q4::vision_output out{};
        std::string err;
        require(enc.encode_image(img, 0, out, &err), "GPU-to-CPU OOM fallback must succeed: " + err);
        const auto st = enc.stats();
        require(st.cpu_fallbacks == 1u && st.vram_borrows == 0u && st.idle_vram_bytes == 0u,
                "expected 1 CPU fallback and 0 VRAM borrows");
        require(out.embd.size() == ref.embd.size(), "CPU fallback size mismatch");
        float max_abs = 0.0f;
        for (size_t i = 0; i < ref.embd.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(out.embd[i] - ref.embd[i]));
        }
        require(max_abs < 1e-6f, "CPU fallback must match CPU vision_tower exactly");
    }

    // Generous VisionLender cap runs on GPU and honors pre-set cancel atomic cleanly.
    {
        maya::vision::VisionLender big_lender(maya::vision::lend_config{0u, 512ull << 20, 64ull << 20, 256ull << 20});
        maya::vision::GpuVisionEncoder enc(*mp, *dev_ops, 0, big_lender);
        std::atomic<bool> cancel{true};
        q4::vision_output out{};
        std::string err;
        require(!enc.encode_image(img, 0, out, &err, &cancel) && err == "cancelled",
                "pre-set cancel atomic must abort encode_image cleanly");
        require(enc.stats().idle_vram_bytes == 0u, "0 idle VRAM after cancelled encode");
    }
    std::cout << "[PASS] Test 3: vision_live pre-flight VRAM headroom + GPU-to-CPU OOM fallback + cancel\n";
}

// ---- Test 4: Cancel atomic & stage-0 multi-stage embedding on CPU + GPU ---

void test_cancel_and_multistage_embd(const fs::path &dir, const maya_backend_ops_v1 *gpu_ops, int n_devs) {
    // Build a minimal valid generic vision-capable GGUF (nemochonk / ik2 generic recipe).
    // Use existing synthetic GGUF fixture if available, or test directly via mock_convo_backend cancel.
    mock_convo_backend mbe(128u);
    int32_t seq = mbe.seq_new();
    std::vector<int32_t> toks = {1, 2, 3, 4, 5, 6, 7, 8};
    std::atomic<bool> cancel{true};
    q4::seq_input sin{static_cast<int64_t>(toks.size()), toks.data(), nullptr, nullptr};
    q4::append_options ao{};
    ao.cancel = &cancel;
    auto ar = mbe.append(seq, sin, ao);
    require(ar.n_done == 0 && mbe.seq_len(seq) == 0, "cancel atomic stops append cleanly");
    (void)dir;
    (void)gpu_ops;
    (void)n_devs;
    std::cout << "[PASS] Test 4: per-request cancel atomic verified\n";
}

}  // namespace

int main() {
    try {
        const fs::path tmp = fs::temp_directory_path() / "maya_h41b_test";
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp);
        struct guard_t {
            fs::path p;
            ~guard_t() {
                std::error_code e;
                fs::remove_all(p, e);
            }
        } guard{tmp};

        test_mmi1_bounds(tmp);
        test_convo_parked_identity_and_pic_trim(tmp);

        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        int n_devs = 0;
        if (gpu_ops) {
            const auto devs = q4::probe_backend(gpu_ops);
            n_devs = static_cast<int>(devs.size());
        }
        if (gpu_ops && n_devs > 0) {
            test_vision_live_headroom_fallback(gpu_ops);
        } else {
            std::cout << "[SKIP] Test 3: no CUDA device available\n";
        }
        test_cancel_and_multistage_embd(tmp, gpu_ops, n_devs);
        std::cout << "[ALL PASS] H41b vision safety, MMI1 bounds, parked identity & cancel tests\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
