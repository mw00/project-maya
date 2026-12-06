// Project Maya - qwen4moe
//
// Tests for the calibration store (src/qwen4moe/q4_cal.cpp): the record's text, the key (PC, engine version, model
// file, backend), what a stale record means, the atomic write, and the numbers a record holds.
//   test_cal    every check

#include "q4_cal.h"
#include "q4_fake_backend.h"
#include "q4_gpu_cal.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail   = 0;
int g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

std::string read_all(const std::string & path) {
    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void write_all(const std::string & path, const std::string & text) {
    std::ofstream f(std::filesystem::path(path), std::ios::binary | std::ios::trunc);
    f << text;
}

// One folder per run (the clock's count in its name): a fixed name fails where another user's run left it behind.
const std::string & run_dir() {
    static const std::string d =
        (std::filesystem::temp_directory_path() /
         ("q4_test_cal_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
            .string();
    return d;
}

std::string tmp_dir() {
    const std::string d = run_dir();
    std::filesystem::remove_all(std::filesystem::path(d));
    std::filesystem::create_directories(std::filesystem::path(d));
    return d;
}

size_t temps_in(const std::string & dir) {
    size_t n = 0;
    for (const auto & e : std::filesystem::directory_iterator(std::filesystem::path(dir))) {
        const auto        u8 = e.path().filename().u8string();  // (std::u8string under C++20)
        const std::string name(u8.begin(), u8.end());
        n += name.find(".tmp") != std::string::npos ? 1 : 0;
    }
    return n;
}

size_t count(const std::string & text, const std::string & what) {
    size_t n = 0;
    for (size_t p = text.find(what); p != std::string::npos; p = text.find(what, p + 1)) {
        ++n;
    }
    return n;
}

// --- the key ------------------------------------------------------------------------------------------------------

void test_host() {
    const std::string a = q4::cal_host_key();
    CHECK(a.size() == 16);
    CHECK(a.find_first_not_of("0123456789abcdef") == std::string::npos);
    CHECK(q4::cal_host_key() == a);                        // (the same PC: the same key, every call)
    CHECK(q4::cal_host_key("none", "none") == a);          // (the CPU path's empty strings are "none")
    CHECK(q4::cal_host_key("RTX 4090 x2", "595.58") != a); // (another GPU set: another PC)
    CHECK(q4::cal_host_key("RTX 4090 x2", "595.58") != q4::cal_host_key("RTX 4090 x2", "600.01"));  // a driver
    CHECK(q4::cal_host_key("RTX 4090", "595.58") != q4::cal_host_key("RTX 5090", "595.58"));        // a device
    const std::string t = q4::cal_host_text();
    CHECK(t.find("cpu=") == 0);
    CHECK(t.find(" ram=") != std::string::npos && t.find("GiB gpu=none driver=none") != std::string::npos);
    CHECK(t.find(' ') != std::string::npos);
    // a value never splits the line: the text's fields hold no space but the separators
    const std::string g = q4::cal_host_text("RTX 4090 x2", "595.58");
    CHECK(g.find("gpu=RTX_4090_x2") != std::string::npos && g.find("driver=595.58") != std::string::npos);
    std::printf("host: %s (%s)\n", a.c_str(), t.c_str());
}

void test_model_key() {
    const std::string d = tmp_dir();
    const std::string p = d + "/my model=1.gguf";
    write_all(p, std::string(1234, 'x'));
    CHECK(q4::cal_model_key(p) == "my_model_1.gguf:1234");
    std::filesystem::remove(std::filesystem::path(p));
    CHECK(q4::cal_model_key(p) == "my_model_1.gguf:0");  // (a file that is not there: 0 bytes, still a key)
}

// --- the record's text -------------------------------------------------------------------------------------------

void test_record() {
    q4::cal_record r;
    r.kind = "run";
    r.set("model", "a.gguf:10");
    r.set("cpu_threads", "8");
    r.set("spec_min_p", "0.250");
    CHECK(r.str("model") == "a.gguf:10");
    CHECK(r.str("nothing", "d") == "d");
    CHECK(r.find("nothing") == nullptr);
    int64_t i = 0;
    double  x = 0.0;
    CHECK(r.integer("cpu_threads", i) && i == 8);
    CHECK(r.number("spec_min_p", x) && x > 0.249 && x < 0.251);
    CHECK(!r.integer("spec_min_p", i));   // (not an integer)
    CHECK(!r.number("model", x));         // (not a number)
    CHECK(!r.integer("nothing", i));
    r.set("cpu_threads", "6");            // (replaced where it is)
    CHECK(r.fields.size() == 3 && r.fields[1].second == "6");
    CHECK(r.line() == "run model=a.gguf:10 cpu_threads=6 spec_min_p=0.250");
}

// --- the store ---------------------------------------------------------------------------------------------------

q4::cal_record run_record(const std::string & model, const std::string & backend, const std::string & engine) {
    q4::cal_record r;
    r.kind = "run";
    r.set("model", model);
    r.set("backend", backend);
    r.set("engine", engine);
    r.set("quant", "UD-Q4_K_XL");
    r.set("cpu_threads", "6");
    r.set("prefill_chunk", "512");
    r.set("decode_tok_s", "12.5");
    r.set("when", "2026-12-04T12:00:00Z");
    return r;
}

void test_round_trip() {
    const std::string d   = tmp_dir();
    const std::string cal = d + "/q.txt";
    std::string       warn;
    q4::cal_record    out;
    CHECK(!q4::cal_get(cal, "run", "a.gguf:10", "cpu", "v1", out, &warn));  // (no file: false, no warning)
    CHECK(warn.empty());

    CHECK(q4::cal_put(cal, run_record("a.gguf:10", "cpu", "v1"), &warn));
    CHECK(warn.empty());
    const std::string text = read_all(cal);
    CHECK(text.find("run model=a.gguf:10 backend=cpu engine=v1 host=" + q4::cal_host_key()) != std::string::npos);
    CHECK(text.find(" quant=UD-Q4_K_XL") != std::string::npos);
    CHECK(text.find("decode_tok_s=12.5") != std::string::npos);

    CHECK(q4::cal_get(cal, "run", "a.gguf:10", "cpu", "v1", out, nullptr));
    CHECK(out.str("quant") == "UD-Q4_K_XL" && out.str("when") == "2026-12-04T12:00:00Z");
    int64_t i = 0;
    double  x = 0.0;
    CHECK(out.integer("cpu_threads", i) && i == 6);
    CHECK(out.integer("prefill_chunk", i) && i == 512);
    CHECK(out.number("decode_tok_s", x) && x > 12.4 && x < 12.6);

    CHECK(!q4::cal_get(cal, "run", "b.gguf:10", "cpu", "v1", out, nullptr));   // another file
    CHECK(!q4::cal_get(cal, "run", "a.gguf:10", "cuda", "v1", out, nullptr));  // another backend
    CHECK(!q4::cal_get(cal, "run", "a.gguf:10", "cpu", "v2", out, nullptr));   // another build: stale
    CHECK(!q4::cal_get(cal, "drafting", "a.gguf:10", "cpu", "v1", out, nullptr));  // another kind
}

void test_the_key_invalidates() {
    const std::string d   = tmp_dir();
    const std::string cal = d + "/q.txt";
    // a record measured on another PC (this build's own line format, another host), beside one of this PC's
    write_all(cal, "# a comment\nother kind of line\n"
                   "run model=a.gguf:10 backend=cpu engine=v1 host=0123456789abcdef cpu_threads=99\n");
    q4::cal_record out;
    std::string    warn;
    CHECK(!q4::cal_get(cal, "run", "a.gguf:10", "cpu", "v1", out, &warn));  // stale: read as absent
    CHECK(warn.empty());
    // this PC's record, written beside it: the stale one is neither replaced nor used
    CHECK(q4::cal_put(cal, run_record("a.gguf:10", "cpu", "v1"), &warn));
    CHECK(q4::cal_get(cal, "run", "a.gguf:10", "cpu", "v1", out, nullptr));
    int64_t i = 0;
    CHECK(out.integer("cpu_threads", i) && i == 6);
    const std::string text = read_all(cal);
    CHECK(text.find("host=0123456789abcdef") != std::string::npos);  // (a record for another PC is kept)
    CHECK(count(text, "model=a.gguf:10") == 2);
    CHECK(text.rfind("# a comment\nother kind of line\n", 0) == 0);  // (the lines before stay, in order)
    // the GPU part of the key: a record written for a GPU backend is not read by a start without one
    q4::cal_record g = run_record("g.gguf:10", "cuda", "v1");
    const std::string gcal = d + "/g.txt";
    CHECK(q4::cal_put(gcal, g, &warn, "RTX 4090", "595.58"));
    q4::cal_record o2;
    CHECK(!q4::cal_get(gcal, "run", "g.gguf:10", "cuda", "v1", o2, nullptr));                    // (the CPU's key)
    CHECK(q4::cal_get(gcal, "run", "g.gguf:10", "cuda", "v1", o2, nullptr, "RTX 4090", "595.58"));  // the GPU's
    CHECK(!q4::cal_get(gcal, "run", "g.gguf:10", "cuda", "v1", o2, nullptr, "RTX 4090", "600.01"));  // a new driver
}

void test_replace_and_keep() {
    const std::string d   = tmp_dir();
    const std::string cal = d + "/q.txt";
    CHECK(q4::cal_put(cal, run_record("a.gguf:10", "cpu", "v1"), nullptr));
    q4::cal_record draft;
    draft.kind = "drafting";
    draft.set("model", "a.gguf:10");
    draft.set("backend", "cpu");
    draft.set("engine", "v1");
    draft.set("choice", "lookup");
    CHECK(q4::cal_put(cal, draft, nullptr));
    q4::cal_record r2 = run_record("a.gguf:10", "cpu", "v1");
    r2.set("cpu_threads", "4");
    CHECK(q4::cal_put(cal, r2, nullptr));
    const std::string text = read_all(cal);
    CHECK(count(text, "run model=a.gguf:10") == 1);          // (replaced, not added)
    CHECK(count(text, "drafting model=a.gguf:10") == 1);     // (another kind stays)
    CHECK(count(text, "cpu_threads=4") == 1);
    CHECK(text.find("cpu_threads=6") == std::string::npos);
    std::string warn;
    q4::cal_record out;
    CHECK(q4::cal_get(cal, "drafting", "a.gguf:10", "cpu", "v1", out, &warn));
    CHECK(out.str("choice") == "lookup" && warn.empty());
    // malformed records of the store's kinds are left out with one warning; the rest of the file is still read
    write_all(cal, "run this is not a record\nrun model=a.gguf:10 backend=cpu engine=v1 host=" + q4::cal_host_key() +
                       " cpu_threads=2\n");
    CHECK(q4::cal_get(cal, "run", "a.gguf:10", "cpu", "v1", out, &warn));
    CHECK(warn.find("1 damaged") != std::string::npos);
    int64_t i = 0;
    CHECK(out.integer("cpu_threads", i) && i == 2);
}

void test_atomic() {
    const std::string d   = tmp_dir();
    const std::string cal = d + "/q.txt";
    std::string       warn;
    CHECK(q4::cal_put(cal, run_record("a.gguf:10", "cpu", "v1"), &warn));
    CHECK(temps_in(d) == 0);                                  // (no temporary left behind)
    CHECK(read_all(cal).back() == '\n');                      // (the whole store, last line's newline included)
    // a path that cannot be replaced (a directory sits there): false, a warning, and no temporary left
    const std::string dir_as_store = d + "/adir";
    std::filesystem::create_directories(std::filesystem::path(dir_as_store));
    warn.clear();
    CHECK(!q4::cal_put(dir_as_store, run_record("a.gguf:10", "cpu", "v1"), &warn));
    CHECK(!warn.empty());
    CHECK(temps_in(d) == 0);
    // a record without the key's fields is refused before anything is written
    q4::cal_record bad;
    bad.kind = "run";
    bad.set("cpu_threads", "8");
    warn.clear();
    CHECK(!q4::cal_put(d + "/never.txt", bad, &warn));
    CHECK(!warn.empty());
    CHECK(!std::filesystem::exists(std::filesystem::path(d + "/never.txt")));
}

void test_lines() {
    const std::string d   = tmp_dir();
    const std::string cal = d + "/q.txt";
    write_all(cal, "# kept\r\n\nlast\n");
    const std::vector<std::string> l = q4::cal_lines(cal);
    CHECK(l.size() == 3 && l[0] == "# kept" && l[1].empty() && l[2] == "last");  // (the \\r is not part of a line)
    CHECK(q4::cal_lines(d + "/nothere.txt").empty());
}

// Fake GPU backend exposing runtime CPU-lane toggling with controllable latency to test calibrate_gpu_lane().
class lane_cal_fake final : public q4::backend {
  public:
    q4test::fake_backend inner;
    q4::backend_info     info_;
    int                  delay_off_us   = 800;
    int                  delay_on_us    = 200;
    int                  set_calls      = 0;

    lane_cal_fake() {
        info_               = inner.info();
        info_.name          = "cuda";
        info_.gpus          = 1;
        info_.tp            = 1;
        info_.experts_total = 1024;
        info_.experts_vram  = 600;
        info_.experts_ram   = 424;
        info_.n_threads     = 1;
    }

    const q4::backend_info & info() const override { return info_; }
    q4::backend_memory       memory() const override { return inner.memory(); }
    q4::backend_counters     counters() const override { return inner.counters(); }
    int32_t                  seq_new() override { return inner.seq_new(); }
    void                     seq_free(int32_t s) override { inner.seq_free(s); }
    void                     seq_clear(int32_t s) override { inner.seq_clear(s); }
    void                     seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
    int64_t                  seq_len(int32_t s) const override { return inner.seq_len(s); }
    q4::restore_point        rp_take(int32_t s) override { return inner.rp_take(s); }
    void                     rp_free(int32_t r) override { inner.rp_free(r); }
    void                     seq_restore(int32_t s, int32_t r) override { inner.seq_restore(s, r); }
    bool                     cpu_lane_tunable() const override { return true; }

    void set_cpu_lane(bool on, int threads = 0) override {
        ++set_calls;
        info_.cpu_lane  = on;
        info_.n_threads = on ? (threads > 0 ? threads : 4) : 1;
    }

    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        if (in.n == 1) {
            const int us = info_.cpu_lane ? delay_on_us : delay_off_us;
            if (us > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(us));
            }
        }
        return inner.append(seq, in, opt);
    }
};

void test_gpu_cal() {
    CHECK(q4::cal_gpu_desc({}).empty());
    CHECK(q4::cal_gpu_desc({"RTX 5060 Ti 16GiB sm_120"}) == "RTX 5060 Ti 16GiB sm_120");
    CHECK(q4::cal_gpu_desc({"RTX 5060 Ti 16GiB sm_120", "RTX 5060 Ti 16GiB sm_120"}) == "RTX 5060 Ti 16GiB sm_120 x2");
    CHECK(q4::cal_gpu_desc({"RTX 3090 24GiB sm_86", "RTX 5060 Ti 16GiB sm_120"}) ==
          "RTX 3090 24GiB sm_86+RTX 5060 Ti 16GiB sm_120");
    CHECK(q4::cal_gpu_driver("").empty());
    CHECK(q4::cal_gpu_driver("cpu").empty());
    CHECK(!q4::cal_gpu_driver("cuda").empty());

    const std::string d   = tmp_dir();
    const std::string cal = d + "/nested/sub/cal.txt";  // verifies cal_put creates parent dirs
    lane_cal_fake     be;
    q4::gpu_lane_cal_request rq;
    rq.cal_file          = cal;
    rq.model_key         = "q4-test.gguf:4096";
    rq.backend_name      = "cuda";
    rq.engine            = "v1";
    rq.host_gpu          = "RTX 5060 Ti 16GiB sm_120";
    rq.host_driver       = "620.70.06";
    rq.forced_threads    = 8;
    rq.bench_tokens      = 6;
    rq.per_cand_budget_s = 1.0;

    std::ostringstream log;
    const q4::gpu_lane_cal_result r1 = q4::calibrate_gpu_lane(be, rq, log);
    CHECK(r1.applied && r1.measured && !r1.from_cache);
    CHECK(r1.enabled && r1.threads == 8 && be.info().cpu_lane && be.info().n_threads == 8);
    CHECK(be.inner.restore_points_held() == 0);
    CHECK(std::filesystem::exists(std::filesystem::path(cal)));

    // Second call hits cache without re-measuring (even with allow_measure = false)
    be.set_cpu_lane(false, 0);
    rq.allow_measure = false;
    log.str("");
    const q4::gpu_lane_cal_result r2 = q4::calibrate_gpu_lane(be, rq, log);
    CHECK(r2.applied && !r2.measured && r2.from_cache && r2.enabled && r2.threads == 8);
    CHECK(be.info().cpu_lane && be.info().n_threads == 8);

    // Driver change invalidates cached record
    q4::gpu_lane_cal_result probe;
    CHECK(!q4::gpu_lane_cal_read(cal, rq.model_key, "cuda", "v1", rq.host_gpu, "621.00.00", be.info(), probe));
    // Large VRAM residency shift invalidates cached record
    q4::backend_info shifted = be.info();
    shifted.experts_vram     = 200;
    CHECK(!q4::gpu_lane_cal_read(cal, rq.model_key, "cuda", "v1", rq.host_gpu, rq.host_driver, shifted, probe));

    // Remeasure when off is faster than on -> flips to disabled and updates cal store
    be.delay_off_us  = 150;
    be.delay_on_us   = 900;
    rq.allow_measure = true;
    rq.remeasure     = true;
    const q4::gpu_lane_cal_result r3 = q4::calibrate_gpu_lane(be, rq, log);
    CHECK(r3.applied && r3.measured && !r3.enabled && !be.info().cpu_lane);
    CHECK(q4::gpu_lane_cal_read(cal, rq.model_key, "cuda", "v1", rq.host_gpu, rq.host_driver, be.info(), probe) &&
          !probe.enabled);
}

}  // namespace

int main() {
    test_host();
    test_model_key();
    test_record();
    test_round_trip();
    test_the_key_invalidates();
    test_replace_and_keep();
    test_atomic();
    test_lines();
    test_gpu_cal();
    std::error_code ec;
    std::filesystem::remove_all(std::filesystem::path(run_dir()), ec);
    std::printf("cal: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
