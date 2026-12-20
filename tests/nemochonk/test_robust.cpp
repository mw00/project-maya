// Project Maya - nemochonk
//
// Robustness unit tests for GGUF/mmproj/model/MMI1 parsers, serve_session error/parallel paths, and DirectFile.
#include "nc_backend.h"
#include "nc_gguf.h"
#include "nc_mmproj.h"
#include "nc_model.h"
#include "nc_serve.h"
#include "nc_vision.h"
#include "gpu/nc_tiers.h"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * name, const std::string & detail = "") {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "FAIL: " << name << (detail.empty() ? "" : (" (" + detail + ")")) << "\n";
    }
}

struct BufWriter {
    std::vector<uint8_t> b;
    template <typename T>
    void pod(T v) {
        const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
        b.insert(b.end(), p, p + sizeof(T));
    }
    void str(const std::string & s) {
        pod<uint64_t>((uint64_t) s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void kv_u32(const std::string & k, uint32_t v) {
        str(k);
        pod<uint32_t>(4u);  // u32
        pod<uint32_t>(v);
    }
    void kv_f32(const std::string & k, float v) {
        str(k);
        pod<uint32_t>(6u);  // f32
        pod<float>(v);
    }
    void kv_str(const std::string & k, const std::string & v) {
        str(k);
        pod<uint32_t>(8u);  // str
        str(v);
    }
    void kv_f32_arr(const std::string & k, const std::vector<float> & v) {
        str(k);
        pod<uint32_t>(9u);  // arr
        pod<uint32_t>(6u);  // f32
        pod<uint64_t>((uint64_t) v.size());
        for (float x : v) { pod<float>(x); }
    }
    void align(size_t a) {
        while (b.size() % a != 0) { b.push_back(0); }
    }
};

std::filesystem::path write_tmp(const std::filesystem::path & dir, const std::string & name,
                                const std::vector<uint8_t> & data) {
    const auto p = dir / name;
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!data.empty()) {
        f.write(reinterpret_cast<const char *>(data.data()), (std::streamsize) data.size());
    }
    f.close();
    return p;
}

void test_gguf_guards(const std::filesystem::path & dir) {
    // 1. Corrupt string-array length (must fail fast with nc::error, never std::bad_alloc)
    {
        BufWriter w;
        w.b.insert(w.b.end(), {'G', 'G', 'U', 'F'});
        w.pod<uint32_t>(3u);   // version
        w.pod<uint64_t>(0u);   // n_tensors
        w.pod<uint64_t>(1u);   // n_kv
        w.str("tokenizer.ggml.tokens");
        w.pod<uint32_t>(9u);   // arr
        w.pod<uint32_t>(8u);   // str
        w.pod<uint64_t>(100000000ull);  // huge length in tiny file
        w.align(32);
        const auto p = write_tmp(dir, "bad_str_arr.gguf", w.b);
        bool caught_nc = false;
        try {
            (void) nc::gguf_model_file::open(p.string());
        } catch (const nc::error & e) {
            caught_nc = std::string(e.what()).find("implausible") != std::string::npos;
        }
        check(caught_nc, "gguf_corrupt_string_array_no_oom");
    }

    // 2. Tensor byte-size overflow (ne[0]=16 F32 => 64 bytes/row, ne[1]*ne[2]*ne[3] overflows uint64/int64)
    {
        BufWriter w;
        w.b.insert(w.b.end(), {'G', 'G', 'U', 'F'});
        w.pod<uint32_t>(3u);
        w.pod<uint64_t>(1u);   // n_tensors
        w.pod<uint64_t>(0u);   // n_kv
        w.str("bad_tensor");
        w.pod<uint32_t>(3u);   // 3 dims
        w.pod<int64_t>(16);
        w.pod<int64_t>(1LL << 31);
        w.pod<int64_t>(1LL << 31);
        w.pod<uint32_t>(0u);   // T_F32
        w.pod<uint64_t>(0u);   // offset
        w.align(32);
        const auto p = write_tmp(dir, "bad_tensor_ovf.gguf", w.b);
        bool caught = false;
        try {
            (void) nc::gguf_model_file::open(p.string());
        } catch (const nc::error &) {
            caught = true;
        }
        check(caught, "gguf_tensor_size_overflow_rejected");
    }

    // 3. Directory & empty file rejected cleanly
    {
        bool caught_dir = false;
        try {
            (void) nc::gguf_model_file::open(dir.string());
        } catch (const nc::error & e) {
            caught_dir = std::string(e.what()).find("directory") != std::string::npos;
        }
        check(caught_dir, "gguf_directory_rejected");

        const auto ep = write_tmp(dir, "empty.gguf", {});
        bool caught_empty = false;
        try {
            (void) nc::gguf_model_file::open(ep.string());
        } catch (const nc::error & e) {
            caught_empty = std::string(e.what()).find("empty") != std::string::npos;
        }
        check(caught_empty, "gguf_empty_file_rejected");
    }
}

void test_mmproj_guards(const std::filesystem::path & dir) {
    auto make_mmproj_gguf = [&](const std::string & name, float eps, float theta, std::vector<float> stds) {
        BufWriter w;
        w.b.insert(w.b.end(), {'G', 'G', 'U', 'F'});
        w.pod<uint32_t>(3u);
        w.pod<uint64_t>(0u);
        w.pod<uint64_t>(11u);
        w.kv_str("clip.projector_type", "pixtral");
        w.kv_u32("clip.vision.embedding_length", 16);
        w.kv_u32("clip.vision.feed_forward_length", 32);
        w.kv_u32("clip.vision.block_count", 1);
        w.kv_u32("clip.vision.attention.head_count", 4);
        w.kv_u32("clip.vision.patch_size", 14);
        w.kv_u32("clip.vision.spatial_merge_size", 2);
        w.kv_u32("clip.vision.image_size", 28);
        w.kv_f32("clip.vision.attention.layer_norm_epsilon", eps);
        w.kv_f32("clip.vision.rope_theta", theta);
        w.kv_f32_arr("clip.vision.image_std", stds);
        w.align(32);
        return write_tmp(dir, name, w.b);
    };

    for (const auto & tc : std::vector<std::tuple<std::string, float, float, std::vector<float>>>{
             {"mmproj_neg_eps.gguf", -1e-5f, 10000.0f, {0.5f, 0.5f, 0.5f}},
             {"mmproj_zero_theta.gguf", 1e-5f, 0.0f, {0.5f, 0.5f, 0.5f}},
             {"mmproj_zero_std.gguf", 1e-5f, 10000.0f, {0.5f, 0.0f, 0.5f}},
         }) {
        const auto p = make_mmproj_gguf(std::get<0>(tc), std::get<1>(tc), std::get<2>(tc), std::get<3>(tc));
        bool caught = false;
        try {
            (void) nc::mmproj::load(p.string());
        } catch (const nc::error &) {
            caught = true;
        }
        check(caught, ("mmproj_reject_" + std::get<0>(tc)).c_str());
    }
}

void test_mmi1_guards() {
    auto build_mmi1 = [](int32_t count, int64_t start, int32_t w, int32_t h, size_t body_bytes) {
        BufWriter bw;
        bw.b.insert(bw.b.end(), {'M', 'M', 'I', '1'});
        bw.pod<int32_t>(count);
        if (count > 0) {
            bw.pod<int64_t>(start);
            bw.pod<int32_t>(w);
            bw.pod<int32_t>(h);
            bw.b.resize(bw.b.size() + body_bytes, 0x7f);
        }
        return bw.b;
    };

    // Valid 4x4 image
    {
        auto b = build_mmi1(1, 5, 4, 4, 4 * 4 * 3);
        auto pics = nc::vision_parse_mmi1(b.data(), b.size());
        check(pics.size() == 1 && pics[0].start == 5 && pics[0].image.width == 4 && pics[0].image.height == 4,
              "mmi1_valid_small");
    }
    // Huge dimensions (> 16384 or > 64 MP)
    {
        auto b = build_mmi1(1, 0, 20000, 20000, 0);
        bool caught = false;
        try { (void) nc::vision_parse_mmi1(b.data(), b.size()); } catch (const nc::error &) { caught = true; }
        check(caught, "mmi1_huge_dims_rejected");
    }
    // Negative start
    {
        auto b = build_mmi1(1, -1, 4, 4, 4 * 4 * 3);
        bool caught = false;
        try { (void) nc::vision_parse_mmi1(b.data(), b.size()); } catch (const nc::error &) { caught = true; }
        check(caught, "mmi1_negative_start_rejected");
    }
    // Too many pictures (> 64)
    {
        auto b = build_mmi1(65, 0, 1, 1, 3);
        bool caught = false;
        try { (void) nc::vision_parse_mmi1(b.data(), b.size()); } catch (const nc::error &) { caught = true; }
        check(caught, "mmi1_too_many_pictures_rejected");
    }
}

// Lightweight mock backend to exercise serve_session error handling, --parallel, and unwind safety.
class MockBackend final : public nc::backend {
  public:
    int fail_seq_after = -1;
    int fail_counters_after = -1;
    int seq_calls = 0;
    mutable int counters_calls = 0;

    MockBackend() {
        info_.name = "mock";
        info_.n_vocab = 16;
        info_.n_embd = 8;
        info_.n_ctx = 64;
        info_.n_seq_max = 4;
        info_.n_threads = 1;
        info_.kv_type = "f16";
        mem_.state_per_seq = 1024;
        mem_.kv_per_input = 64;
    }
    const nc::backend_info & info() const override { return info_; }
    nc::backend_memory memory() const override { return mem_; }
    nc::backend_counters counters() const override {
        ++counters_calls;
        if (fail_counters_after >= 0 && counters_calls > fail_counters_after) {
            throw nc::error("simulated counters failure inside work()");
        }
        return counters_;
    }
    int32_t seq_new() override {
        ++seq_calls;
        if (fail_seq_after >= 0 && seq_calls > fail_seq_after) {
            throw nc::error("simulated GPU OOM on seq_new");
        }
        int32_t id = (int32_t) seq_lens_.size();
        seq_lens_.push_back(0);
        return id;
    }
    void seq_free(int32_t s) override { if (s >= 0 && (size_t) s < seq_lens_.size()) { seq_lens_[(size_t) s] = 0; } }
    void seq_clear(int32_t s) override { if (s >= 0 && (size_t) s < seq_lens_.size()) { seq_lens_[(size_t) s] = 0; } }
    void seq_copy(int32_t src, int32_t dst) override { seq_lens_[(size_t) dst] = seq_lens_[(size_t) src]; }
    int64_t seq_len(int32_t s) const override { return seq_lens_[(size_t) s]; }
    nc::append_result append(int32_t seq, const nc::seq_input & in, const nc::append_options & opt) override {
        seq_lens_[(size_t) seq] += in.n;
        counters_.inputs += (uint64_t) in.n;
        nc::append_result r;
        r.n_done = in.n;
        if (opt.logits_out && opt.logits != nc::logits_mode::none) {
            const size_t rows = opt.logits == nc::logits_mode::all ? (size_t) in.n : 1u;
            opt.logits_out->assign(rows * info_.n_vocab, 0.0f);
            for (size_t j = 0; j < rows; ++j) {
                (*opt.logits_out)[j * info_.n_vocab + 2] = 5.0f;  // always pick token 2 (non-EOS)
            }
        }
        return r;
    }
    nc::restore_point rp_take(int32_t seq) override { return nc::restore_point{++rp_id_, seq_lens_[(size_t) seq], 64}; }
    void rp_free(int32_t) override {}
    void seq_restore(int32_t, int32_t) override {}

  private:
    nc::backend_info     info_;
    nc::backend_memory   mem_;
    nc::backend_counters counters_;
    std::vector<int64_t> seq_lens_;
    int32_t              rp_id_ = 0;
};

// Synchronized output/input pair so reader_main doesn't send QUIT/EOF before queued GEN requests emit DONE.
struct SyncGate {
    std::mutex              mu;
    std::condition_variable cv;
    int                     dones = 0;
    bool                    closed = false;

    void on_text(const std::string & s) {
        size_t pos = 0;
        int add = 0;
        while ((pos = s.find("DONE ", pos)) != std::string::npos) {
            ++add;
            pos += 5;
        }
        if (add > 0) {
            std::lock_guard<std::mutex> lk(mu);
            dones += add;
            cv.notify_all();
        }
    }
    void wait_dones(int target) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return dones >= target || closed; });
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu);
        closed = true;
        cv.notify_all();
    }
};

class GatedOutBuf final : public std::streambuf {
  public:
    GatedOutBuf(std::string & dst, SyncGate & g) : dst_(dst), gate_(g) {}
  protected:
    int_type overflow(int_type ch) override {
        if (ch != traits_type::eof()) {
            const char c = (char) ch;
            dst_.push_back(c);
            line_.push_back(c);
            if (c == '\n') { gate_.on_text(line_); line_.clear(); }
        }
        return ch;
    }
    std::streamsize xsputn(const char * s, std::streamsize n) override {
        dst_.append(s, (size_t) n);
        line_.append(s, (size_t) n);
        if (line_.find('\n') != std::string::npos) { gate_.on_text(line_); line_.clear(); }
        return n;
    }
  private:
    std::string & dst_;
    SyncGate &    gate_;
    std::string   line_;
};

class GatedInBuf final : public std::streambuf {
  public:
    GatedInBuf(std::string head, int wait_for_dones, std::string tail, SyncGate & g) :
        head_(std::move(head)), tail_(std::move(tail)), target_(wait_for_dones), gate_(g) {
        setg(&head_[0], &head_[0], &head_[0] + head_.size());
    }
  protected:
    int_type underflow() override {
        if (gptr() < egptr()) { return traits_type::to_int_type(*gptr()); }
        if (sent_tail_) { return traits_type::eof(); }
        gate_.wait_dones(target_);
        sent_tail_ = true;
        setg(&tail_[0], &tail_[0], &tail_[0] + tail_.size());
        return tail_.empty() ? traits_type::eof() : traits_type::to_int_type(*gptr());
    }
  private:
    std::string head_, tail_;
    int         target_ = 0;
    SyncGate &  gate_;
    bool        sent_tail_ = false;
};

void test_serve_robustness() {
    // 1. Bad user inputs: empty prompt, max_new=0, OOB token id -> clean ERR + DONE, session stays alive
    {
        MockBackend be;
        nc::serve_options opt;
        opt.n_ctx = 64;
        opt.end_ids = {1};
        opt.watchdog_s = 0.0;
        SyncGate gate;
        std::string out_s;
        GatedOutBuf obuf(out_s, gate);
        GatedInBuf ibuf(
            "GEN 4\n"
            "GEN 0 2,3\n"
            "GEN 4 999\n"
            "GEN 2 temperature=0 2,3\n",
            4, "QUIT\n", gate);
        std::istream in(&ibuf);
        std::ostream out(&obuf);
        std::ostringstream log;
        nc::serve_session sess(be, opt, in, out, log);
        const int rc = sess.run();
        gate.close();
        check(rc == 0, "serve_bad_inputs_rc0");
        check(out_s.find("ERR GEN needs max_new") != std::string::npos, "serve_empty_prompt_refused");
        check(out_s.find("ERR max_new must be at least 1") != std::string::npos, "serve_zero_max_new_refused");
        check(out_s.find("outside the vocabulary") != std::string::npos, "serve_oob_token_refused");
        check(out_s.find("T 2\n") != std::string::npos && out_s.find("DONE 2 2") != std::string::npos,
              "serve_recovers_after_bad_inputs", out_s);
    }

    // 2. --parallel 2 with simulated OOM on 2nd slot's seq_new -> per-slot ERR, slot 1 still completes
    {
        MockBackend be;
        be.fail_seq_after = 1;
        nc::serve_options opt;
        opt.n_ctx = 64;
        opt.parallel = 2;
        opt.end_ids = {1};
        opt.watchdog_s = 0.0;
        SyncGate gate;
        std::string out_s;
        GatedOutBuf obuf(out_s, gate);
        GatedInBuf ibuf(
            "GEN 2 rid=10 temperature=0 2,3\n"
            "GEN 2 rid=11 temperature=0 4,5\n",
            2, "QUIT\n", gate);
        std::istream in(&ibuf);
        std::ostream out(&obuf);
        std::ostringstream log;
        nc::serve_session sess(be, opt, in, out, log);
        const int rc = sess.run();
        gate.close();
        check(rc == 0, "serve_parallel_oom_rc0");
        check(out_s.find("DONE 10 2 2") != std::string::npos, "serve_parallel_slot1_ok", out_s);
        check(out_s.find("ERR 11 simulated GPU OOM on seq_new") != std::string::npos,
              "serve_parallel_slot2_oom_err", out_s);
    }

    // 3. Exception propagating out of P.work() inside serve_session::run() does NOT std::terminate() on joinable rd
    {
        MockBackend be;
        be.fail_counters_after = 1;  // 1st call at gen() start succeeds; 2nd call after gen() try/catch throws out of work()
        nc::serve_options opt;
        opt.n_ctx = 64;
        opt.end_ids = {1};
        opt.watchdog_s = 0.0;
        std::istringstream in("GEN 2 temperature=0 2,3\nQUIT\n");
        std::ostringstream out, log;
        bool caught = false;
        try {
            nc::serve_session sess(be, opt, in, out, log);
            (void) sess.run();
        } catch (const nc::error & e) {
            caught = std::string(e.what()).find("simulated counters failure") != std::string::npos;
        }
        check(caught, "serve_run_unwind_no_terminate");
    }
}

void test_direct_file_and_profile(const std::filesystem::path & dir) {
    std::vector<uint8_t> payload(8192);
    for (size_t i = 0; i < payload.size(); ++i) { payload[i] = (uint8_t) ((i * 37u + 13u) & 0xffu); }
    const auto p = write_tmp(dir, "tier_blob.bin", payload);

    nc::tiers::DirectFile df;
    check(df.open(p.string(), payload.size(), true), "direct_file_open");
    std::vector<uint8_t> got(500);
    check(df.read_at(got.data(), got.size(), 123), "direct_file_unaligned_read");
    check(std::memcmp(got.data(), payload.data() + 123, got.size()) == 0, "direct_file_data_match");
    check(!df.read_at(got.data(), 10, payload.size() - 5), "direct_file_oob_rejected");
    // MAYA_NC_SSD_CACHED: the page-cache path reads the same bytes (twice: cold, then cached)
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<uint8_t> c(3000, 0);
        check(df.read_cached(c.data(), c.size(), 4001), "cached_read");
        check(std::memcmp(c.data(), payload.data() + 4001, c.size()) == 0, "cached_read_data_match");
    }
    check(!df.read_cached(got.data(), 10, payload.size() - 5), "cached_read_oob_rejected");
    {
        std::vector<uint8_t> a(4096, 0), b(4096, 0);
        std::vector<nc::tiers::SsdCopyJob> jobs;
        for (int i = 0; i < 4; ++i) {
            jobs.push_back({a.data() + i * 1024, payload.data() + 100 + i * 1024, &df, (uint64_t) (100 + i * 1024), 1024});
        }
        for (auto * c : {&nc::tiers::ReadStats::reads(), &nc::tiers::ReadStats::bytes(), &nc::tiers::ReadStats::ns(),
                         &nc::tiers::ReadStats::fast_reads(), &nc::tiers::ReadStats::fast_bytes(),
                         &nc::tiers::ReadStats::fast_ns()}) {
            c->store(0);
        }
        nc::tiers::run_ssd_jobs(jobs, true, /*cached=*/true);
        check(std::memcmp(a.data(), payload.data() + 100, a.size()) == 0, "ssd_jobs_cached_match");
        // MAYA_NC_TIER_STATS: every job counted once, its bytes; above 10 GB/s = fast (a read and its time)
        check(nc::tiers::ReadStats::reads().load() == 4 && nc::tiers::ReadStats::bytes().load() == 4096,
              "read_stats_counts_jobs");
        check(nc::tiers::ReadStats::fast_reads().load() <= 4 &&
              nc::tiers::ReadStats::fast_bytes().load() == 1024 * nc::tiers::ReadStats::fast_reads().load(),
              "read_stats_fast_subset");
        const uint64_t f0 = nc::tiers::ReadStats::fast_reads().load();
        nc::tiers::ReadStats::add(1u << 20, 1000);        // 1 MiB in 1 us: ~1 TB/s - the page cache
        nc::tiers::ReadStats::add(1u << 20, 1000000);     // 1 MiB in 1 ms: ~1 GB/s - the drive
        check(nc::tiers::ReadStats::reads().load() == 6 && nc::tiers::ReadStats::fast_reads().load() == f0 + 1,
              "read_stats_fast_vs_drive");
        for (auto & j : jobs) { j.dst = b.data() + (j.dst - a.data()); }
        nc::tiers::run_ssd_jobs(jobs, true, /*cached=*/false);
        check(std::memcmp(a.data(), b.data(), a.size()) == 0, "ssd_jobs_cached_equals_direct");
    }
    {   // MAYA_NC_SSD_KEEP_GIB: keep-class reads give the same bytes; each class counted; the others' pages dropped
        using KS = nc::tiers::KeepStats;
        for (auto * c : {&KS::keep_bytes(), &KS::keep_hit(), &KS::keep_fast(), &KS::other_bytes(), &KS::other_hit(),
                         &KS::other_fast(), &KS::dropped(), &KS::warmed()}) {
            c->store(0);
        }
        std::vector<uint8_t> a(6 * 1000, 0);
        std::vector<nc::tiers::SsdCopyJob> jobs;
        for (int i = 0; i < 6; ++i) {
            jobs.push_back({a.data() + i * 1000, payload.data() + 7 + i * 1000, &df, (uint64_t) (7 + i * 1000), 1000,
                            (int8_t) (i % 2)});
        }
        nc::tiers::run_ssd_jobs(jobs, true, /*cached=*/true);
        check(std::memcmp(a.data(), payload.data() + 7, a.size()) == 0, "keep_class_reads_match");
        check(KS::keep_bytes().load() == 3000 && KS::other_bytes().load() == 3000, "keep_class_bytes_split");
        check(KS::keep_hit().load() <= 3000 && KS::other_hit().load() <= 3000, "keep_class_hits_bounded");
        check(KS::active().load() == 0 && KS::last_ns().load() > 0, "keep_reads_inactive_after");
        // (only whole pages inside the range are dropped: a 1000-byte job holds none)
        check(KS::dropped().load() == 0, "keep_drop_partial_pages_kept");
#if defined(__linux__)
        check(df.drop_cached(100, 8000) == 4096 && df.drop_cached(4096, 4096) == 4096 && df.drop_cached(1, 4095) == 0,
              "keep_drop_whole_pages_only");
#else
        check(df.drop_cached(100, 8000) == 0, "keep_drop_noop_off_linux");
#endif
        // knob off (-1): no class counted
        jobs.resize(4);
        for (auto & j : jobs) { j.keep = -1; }
        nc::tiers::run_ssd_jobs(jobs, true, /*cached=*/true);
        check(KS::keep_bytes().load() == 3000 && KS::other_bytes().load() == 3000, "keep_off_not_counted");

        // the warm thread reads its ranges (through the cache, nothing dropped) and stops
        nc::tiers::KeepWarmer kw;
        kw.start({{&df, 0, 5000}, {&df, 6000, 2192}}, 0, /*quiet_ms=*/0, /*warm_piece=*/4096);
        for (int i = 0; i < 500 && !kw.done(); ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
        check(kw.done() && kw.why() == 0 && KS::warmed().load() == 5000 + 2192, "keep_warm_reads_list");
        kw.stop();
        nc::tiers::KeepWarmer kw2;   // a floor above any MemAvailable: stops at once (Linux); elsewhere unknown = no floor
        kw2.start({{&df, 0, 4096}}, UINT64_MAX - 1, 0, 4096);
        kw2.stop();
        check(kw2.done(), "keep_warm_stop_joins");
    }
    {   // MAYA_NC_SSD_KEEP_GIB: the keep set = the hottest (hits, then rank, block, id) that fit the budget
        using KC = nc::tiers::KeepCandidate;
        std::vector<KC> c = {
            {0, 5, 100, 7, 0}, {0, 9, 100, 3, 1}, {1, 2, 100, 7, 0}, {1, 4, 150, 0, 1}, {2, 1, 50, 0, 0},
        };
        auto sel = nc::tiers::select_keep_set(c, 250);   // 0, 2 (200); 1's 100 does not fit, 4's 50 does
        check(sel.size() == 3 && sel[0] == 0 && sel[1] == 2 && sel[2] == 4, "keep_select_hottest_fit",
              "n=" + std::to_string(sel.size()));
        sel = nc::tiers::select_keep_set(c, 360);   // 0, 2, 1 (300), then 4 (50 fits; 3's 150 does not)
        check(sel.size() == 4 && sel[2] == 1 && sel[3] == 4, "keep_select_skips_too_big");
        sel = nc::tiers::select_keep_set(c, 0);
        check(sel.empty(), "keep_select_zero_budget");
        sel = nc::tiers::select_keep_set(c, UINT64_MAX);
        check(sel.size() == c.size(), "keep_select_all");
        // no profile: hits all 0 - the blocks take turns by rank
        std::vector<KC> z = {{0, 1, 10, 0, 0}, {0, 2, 10, 0, 1}, {1, 3, 10, 0, 0}, {1, 4, 10, 0, 1}};
        sel = nc::tiers::select_keep_set(z, 20);
        check(sel.size() == 2 && z[sel[0]].layer == 0 && z[sel[1]].layer == 1, "keep_select_no_profile_spread");
    }
    {   // MAYA_NC_SSD_AHEAD: posts replace each other, stop joins, a post after stop is dropped
        nc::tiers::AheadReader ar;
        ar.post({{&df, 0, 4096}, {&df, 4096, 4096}});
        ar.post({{&df, 1000, 100}});
        ar.stop();
        ar.post({{&df, 0, 10}});
        check(df.read_cached(got.data(), got.size(), 123) &&
              std::memcmp(got.data(), payload.data() + 123, got.size()) == 0, "ahead_then_cached_read");
    }
    df.close();

    // save_expert_profile with undersized counts must not read OOB
    const auto prof = dir / "exp.prof";
    nc::tiers::save_expert_profile(prof.string(), 4, 8, {1, 2, 3});
    check(!std::filesystem::exists(prof), "save_profile_undersized_ignored");

    std::vector<uint64_t> counts(2 * 4, 0);
    counts[0 * 4 + 2] = 99;
    counts[1 * 4 + 1] = 42;
    nc::tiers::save_expert_profile(prof.string(), 2, 4, counts);
    const auto order = nc::tiers::load_expert_hot_order(prof.string(), 2, 4);
    check(order.size() == 8 && order[0] == 2 && order[4] == 1, "save_load_profile_roundtrip");
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "nc_test_robust_tmp";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    test_gguf_guards(dir);
    test_mmproj_guards(dir);
    test_mmi1_guards();
    test_serve_robustness();
    test_direct_file_and_profile(dir);

    std::filesystem::remove_all(dir, ec);
    std::cout << "nc_test_robust: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
