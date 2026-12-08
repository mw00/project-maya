#include <filesystem>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <thread>
#include <mutex>
#include <deque>
#include <csignal>
#include <condition_variable>
#include <atomic>
#include <random>
#include <fstream>
#include <cstring>
// src/ling/ling_main.cu - maya-ling CLI for Ling-3.2-air (bailingmoe3).
#include "ling_cache.hpp"
#include "ling_drafting.hpp"
#include "ling_model.hpp"
#include "ling_parity.hpp"
#include "ling_hash.hpp"
#include "ling_kv_store.hpp"
#include "ling_kv_lock.hpp"
#include "ling_sys.hpp"
#include "ds4_watchdog.hpp"

#include "hy4_kernels.cuh"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cstring>
#include <numeric>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {


std::vector<int> parse_ints(const std::string& buf) {
    std::vector<int> ids;
    const char* p = buf.c_str();
    while (*p != '\0') {
        if (*p == '-' || std::isdigit((unsigned char) *p)) {
            char* end = nullptr;
            long v = std::strtol(p, &end, 10);
            if (end != p) {
                ids.push_back((int) v);
                p = end;
                continue;
            }
        }
        ++p;
    }
    return ids;
}

std::vector<int> read_ids(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string buf((size_t) std::max(0L, sz), '\0');
    if (sz > 0) {
        const size_t got = std::fread(buf.data(), 1, (size_t) sz, f);
        buf.resize(got);
    }
    std::fclose(f);
    return parse_ints(buf);
}

// Run a subprocess directly via argument-list execvp (no shell interpolation, safe with quotes and $(...)).
static bool run_argv_exec(const std::vector<std::string>& argv, std::string* captured_stdout, bool quiet_stderr,
                          int& exit_code, std::string& err) {
    exit_code = -1;
    if (argv.empty() || argv[0].empty()) {
        err = "empty argv";
        return false;
    }
#if defined(_WIN32)
    (void) captured_stdout;
    (void) quiet_stderr;
    err = "subprocess exec is not supported on Windows; pass --prompt-ids / --mmi1 directly";
    return false;
#else
    int pipefd[2] = {-1, -1};
    if (captured_stdout != nullptr) {
        captured_stdout->clear();
        if (::pipe(pipefd) != 0) {
            err = std::string("pipe failed: ") + std::strerror(errno);
            return false;
        }
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        const int e = errno;
        if (pipefd[0] >= 0) ::close(pipefd[0]);
        if (pipefd[1] >= 0) ::close(pipefd[1]);
        err = std::string("fork failed: ") + std::strerror(e);
        return false;
    }
    if (pid == 0) {
        if (pipefd[0] >= 0) ::close(pipefd[0]);
        if (pipefd[1] >= 0) {
            (void) ::dup2(pipefd[1], STDOUT_FILENO);
            ::close(pipefd[1]);
        }
        if (quiet_stderr) {
            const int devnull = ::open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                (void) ::dup2(devnull, STDERR_FILENO);
                ::close(devnull);
            }
        }
        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1);
        for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        ::_exit(127);
    }
    if (pipefd[1] >= 0) ::close(pipefd[1]);
    if (pipefd[0] >= 0) {
        char buf[4096];
        for (;;) {
            const ssize_t n = ::read(pipefd[0], buf, sizeof buf);
            if (n > 0) {
                captured_stdout->append(buf, (size_t) n);
            } else if (n == 0) {
                break;
            } else if (errno != EINTR) {
                break;
            }
        }
        ::close(pipefd[0]);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            err = std::string("waitpid failed: ") + std::strerror(errno);
            return false;
        }
    }
    if (WIFEXITED(status)) {
        exit_code = WEXITSTATUS(status);
        return true;
    }
    err = "child terminated by signal";
    return false;
#endif
}

std::vector<int> tokenize(const std::string& bin, const std::string& gguf, const std::string& text) {
    std::string out, err;
    int rc = -1;
    if (!run_argv_exec({bin, "--ids", "-m", gguf, "-p", text}, &out, true, rc, err)) {
        throw std::runtime_error("cannot run " + bin + ": " + err);
    }
    if (rc != 0) throw std::runtime_error(bin + " failed - use --prompt-ids");
    std::vector<int> ids = parse_ints(out);
    if (ids.empty()) throw std::runtime_error(bin + " returned no ids - use --prompt-ids");
    return ids;
}

int sample_host(std::vector<float>& logits, float temp, int top_k, float top_p, std::mt19937& rng) {
    const int V = (int) logits.size();
    if (temp <= 0.0f) return (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::vector<int> idx((size_t) V);
    std::iota(idx.begin(), idx.end(), 0);
    int k = (top_k > 0 && top_k < V) ? top_k : V;
    if (k < V) {
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                         [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
        idx.resize((size_t) k);
    }
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
    const float max_l = logits[(size_t) idx[0]];
    std::vector<float> probs((size_t) k);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[(size_t) i] = std::exp((logits[(size_t) idx[(size_t) i]] - max_l) / temp);
        sum += probs[(size_t) i];
    }
    for (int i = 0; i < k; ++i) probs[(size_t) i] = (float) (probs[(size_t) i] / sum);
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        int keep = 1;
        for (int i = 0; i < k; ++i) {
            cum += probs[(size_t) i];
            keep = i + 1;
            if (cum >= top_p) break;
        }
        probs.resize((size_t) keep);
        idx.resize((size_t) keep);
    }
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return idx[(size_t) dist(rng)];
}

void print_mem(const std::vector<int>& gpus) {
    for (int d : gpus) {
        cudaSetDevice(d);
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            std::fprintf(stderr, "GPU%d VRAM: %.2f / %.2f GiB used\n", d,
                         (double) (tot - fr) / (double) (1ULL << 30), (double) tot / (double) (1ULL << 30));
        }
    }
#ifdef __linux__
    if (FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        double rss_gib = 0.0, hwm_gib = 0.0;
        while (std::fgets(line, sizeof line, f)) {
            unsigned long kb = 0;
            if (std::sscanf(line, "VmRSS: %lu kB", &kb) == 1) rss_gib = (double) kb / (1024.0 * 1024.0);
            if (std::sscanf(line, "VmHWM: %lu kB", &kb) == 1) hwm_gib = (double) kb / (1024.0 * 1024.0);
        }
        std::fclose(f);
        if (rss_gib > 0.0) std::fprintf(stderr, "Host RAM: %.2f GiB RSS (peak %.2f GiB)\n", rss_gib, hwm_gib);
    }
#elif defined(_WIN32)
    {   // (Windows: the working set and its peak - the same line)
        PROCESS_MEMORY_COUNTERS pm{};
        pm.cb = sizeof pm;
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pm, pm.cb) && pm.WorkingSetSize > 0)
            std::fprintf(stderr, "Host RAM: %.2f GiB RSS (peak %.2f GiB)\n",
                         (double) pm.WorkingSetSize / (double) (1ULL << 30),
                         (double) pm.PeakWorkingSetSize / (double) (1ULL << 30));
    }
#endif
}

}  // namespace


#ifdef _WIN32
#include <io.h>
static long ling_read_stdin(char* buf, size_t n) { return (long) _read(0, buf, (unsigned) n); }
#else
static long ling_read_stdin(char* buf, size_t n) { return (long) ::read(0, buf, n); }
#endif

struct CliPic {
    int64_t start = 0;
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;
    uint64_t hash = 0;
};

// Cap total raw RGB bytes across all pictures in a single request (256 MiB ~= twenty-one 2048x2048 images).
static constexpr size_t kMaxRequestPicBytes = 256ULL << 20;

static bool path_within_temp_dir(const std::string& path, std::string& err) {
    std::error_code ec;
    const std::filesystem::path base = std::filesystem::weakly_canonical(std::filesystem::temp_directory_path(), ec);
    if (ec) {
        err = "cannot resolve temp directory";
        return false;
    }
    const std::filesystem::path target = std::filesystem::weakly_canonical(std::filesystem::path(path), ec);
    if (ec) {
        err = path + ": cannot resolve picture path";
        return false;
    }
    auto bi = base.begin(), ti = target.begin();
    for (; bi != base.end(); ++bi, ++ti) {
        if (ti == target.end() || *bi != *ti) {
            err = path + ": GENI picture file must reside inside temp directory";
            return false;
        }
    }
    return true;
}

static bool read_mmi1_file(const std::string& path, std::vector<CliPic>& out, std::string& err,
                           bool restrict_temp = false) {
    out.clear();
    if (restrict_temp && !path_within_temp_dir(path, err)) return false;
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    int32_t n = 0;
    if (!f.read(magic, 4) || std::memcmp(magic, "MMI1", 4) != 0 || !f.read((char*) &n, 4) || n < 0 || n > 4096) {
        err = path + ": invalid MMI1 picture file";
        return false;
    }
    size_t total_bytes = 0;
    for (int i = 0; i < n; ++i) {
        CliPic q;
        int64_t st = 0;
        int32_t wh[2] = {0, 0};
        if (!f.read((char*) &st, 8) || !f.read((char*) wh, 8) || wh[0] <= 0 || wh[1] <= 0 ||
            (int64_t) wh[0] * (int64_t) wh[1] > (1LL << 26)) {
            err = path + ": invalid or truncated picture " + std::to_string(i);
            return false;
        }
        const uint64_t px = (uint64_t) wh[0] * (uint64_t) wh[1];
        const uint64_t pic_bytes_u64 = px * 3ULL;
        if (pic_bytes_u64 > (uint64_t) (kMaxRequestPicBytes - total_bytes)) {
            err = path + ": total picture bytes exceed limit (" + std::to_string(kMaxRequestPicBytes >> 20) + " MiB)";
            return false;
        }
        total_bytes += (size_t) pic_bytes_u64;
        q.start = st;
        q.width = wh[0];
        q.height = wh[1];
        q.rgb.resize((size_t) pic_bytes_u64);
        if (!f.read((char*) q.rgb.data(), (std::streamsize) q.rgb.size())) {
            err = path + ": truncated pixel data for picture " + std::to_string(i);
            return false;
        }
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](const uint8_t* b, size_t k) { for (size_t j = 0; j < k; ++j) h = (h ^ b[j]) * 1099511628211ull; };
        mix((const uint8_t*) wh, 8);
        mix(q.rgb.data(), q.rgb.size());
        q.hash = h;
        out.push_back(std::move(q));
    }
    return true;
}

static bool read_ppm_or_image(const std::string& path, const ling::VisionGeo& g, CliPic& out, std::string& err) {
    // Fast native binary PPM (P6) reader; falls back to Python Pillow bicubic smart-resize via direct execvp (no shell).
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open image: " + path;
        return false;
    }
    char m[2] = {};
    f.read(m, 2);
    if (m[0] == 'P' && m[1] == '6') {
        auto next_tok = [&]() -> std::string {
            std::string s;
            char ch;
            while (f.get(ch)) {
                if (ch == '#') {
                    while (f.get(ch) && ch != '\n') {}
                } else if (!std::isspace((unsigned char) ch)) {
                    s.push_back(ch);
                    break;
                }
            }
            while (f.get(ch) && !std::isspace((unsigned char) ch)) s.push_back(ch);
            return s;
        };
        const int w = std::atoi(next_tok().c_str());
        const int h = std::atoi(next_tok().c_str());
        const int mv = std::atoi(next_tok().c_str());
        if (w <= 0 || h <= 0 || mv != 255) {
            err = path + ": invalid P6 PPM header";
            return false;
        }
        const uint64_t pic_bytes_u64 = (uint64_t) w * (uint64_t) h * 3ULL;
        if ((uint64_t) w * (uint64_t) h > (1ULL << 26) || pic_bytes_u64 > (uint64_t) kMaxRequestPicBytes) {
            err = path + ": picture bytes exceed limit (" + std::to_string(kMaxRequestPicBytes >> 20) + " MiB)";
            return false;
        }
        out.width = w;
        out.height = h;
        out.rgb.resize((size_t) pic_bytes_u64);
        if (!f.read((char*) out.rgb.data(), (std::streamsize) out.rgb.size())) {
            err = path + ": truncated P6 PPM";
            return false;
        }
        {
            int32_t wh[2] = {w, h};
            uint64_t hh = 1469598103934665603ull;
            auto mix = [&](const uint8_t* b, size_t k) {
                for (size_t j = 0; j < k; ++j) hh = (hh ^ b[j]) * 1099511628211ull;
            };
            mix((const uint8_t*) wh, 8);
            mix(out.rgb.data(), out.rgb.size());
            out.hash = hh;
        }
        return true;
    }
    f.close();
#if defined(_WIN32)
    err = "non-PPM --image decoding is not supported on Windows; pass a factor-32 P6 PPM / MMI1 file";
    return false;
#else
    std::string tmpl = (std::filesystem::temp_directory_path() / "ling_img_XXXXXX").string();
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    const int tmp_fd = ::mkstemp(tmpl_buf.data());
    if (tmp_fd < 0) {
        err = std::string("cannot create temp image file: ") + std::strerror(errno);
        return false;
    }
    ::close(tmp_fd);
    const std::string tmp(tmpl_buf.data());
    struct TempGuard {
        std::string p;
        ~TempGuard() { if (!p.empty()) std::remove(p.c_str()); }
    } tmp_guard{tmp};

    const char* py_code =
        "import math,struct,sys; from PIL import Image,ImageOps; "
        "im=ImageOps.exif_transpose(Image.open(sys.argv[1])); "
        "bg=Image.new('RGB',im.size,(255,255,255)); "
        "im=Image.alpha_composite(bg.convert('RGBA'),im.convert('RGBA')).convert('RGB') if im.mode in ('RGBA','LA','PA') else im.convert('RGB'); "
        "h,w=im.height,im.width; f=int(sys.argv[3]); mn,mx=int(sys.argv[4]),int(sys.argv[5]); "
        "rh=max(f,round(h/f)*f); rw=max(f,round(w/f)*f); "
        "s=math.sqrt(mx/(h*w)) if rh*rw>mx else (math.sqrt(mn/(h*w)) if rh*rw<mn else 1.0); "
        "rh=max(f,(math.floor(h*s/f) if rh*rw>mx else math.ceil(h*s/f))*f) if s!=1.0 else rh; "
        "rw=max(f,(math.floor(w*s/f) if rh*rw>mx else math.ceil(w*s/f))*f) if s!=1.0 else rw; "
        "im=im.resize((rw,rh),Image.BICUBIC) if (rw,rh)!=im.size else im; "
        "open(sys.argv[2],'wb').write(struct.pack('<4siqii',b'MMI1',1,0,rw,rh)+im.tobytes())";
    const char* py_exe = std::getenv("LING_PYTHON");
    const std::string py_bin = (py_exe && *py_exe) ? std::string(py_exe) : std::string("python3");
    int rc = -1;
    std::string exec_err;
    if (!run_argv_exec({py_bin, "-c", py_code, path, tmp, std::to_string(g.factor()),
                        std::to_string(g.min_pixels), std::to_string(g.max_pixels)},
                       nullptr, false, rc, exec_err) ||
        rc != 0) {
        err = "image decode failed (install Pillow or pass a factor-32 P6 PPM / MMI1 file)";
        return false;
    }
    std::vector<CliPic> pics;
    const bool ok = read_mmi1_file(tmp, pics, err);
    if (!ok || pics.empty()) return false;
    out = std::move(pics[0]);
    return true;
#endif
}



namespace {

static std::atomic<bool> g_sig_quit{false};
static std::atomic<bool> g_wd_busy{false};
static std::atomic<uint64_t> g_wd_beats{0};
static std::atomic<const char*> g_wd_stage{"idle"};

static void ling_sig_handler(int) {
    g_sig_quit.store(true);
}

static void beat(const char* stage = nullptr) {
    if (stage != nullptr) g_wd_stage.store(stage);
    g_wd_beats.fetch_add(1, std::memory_order_relaxed);
}

static void log_env_settings() {
    // Only variables something reads: the CUDA runtime reads CUDA_VISIBLE_DEVICES, the rest are read with getenv in
    // src/ling (the cache and drafting are the --kv / --drafting flags; MAYA_ENGINE_QUIT_S is the server's).
    // serve/test_ling_shared.py checks that every name here is read.
    static const char* kVars[] = {
        "CUDA_VISIBLE_DEVICES", "LING_PROFILE", "LING_CAL_FILE", "LING_SEAM_DIR",
        "LING_WATCHDOG_S", "LING_PYTHON"
    };
    std::ostringstream os;
    os << "ling env:";
    for (const char* k : kVars) {
        const char* v = std::getenv(k);
        os << " " << k << "=" << (v && *v ? v : "<unset>");
    }
    std::fprintf(stderr, "%s\n", os.str().c_str());
}

// Prompt lookup (suffix drafter): find longest recent suffix match of length [min_gram..8] in token history, propose up to max_k tokens.
static void suffix_draft(const std::vector<int>& hist, int max_k, int min_gram, std::vector<int>& out) {
    out.clear();
    if (max_k <= 0 || hist.size() < 4) return;
    const size_t n = hist.size();
    const size_t max_gram = std::min<size_t>(8, n - 1);
    const size_t scan_lo = n > 16384 ? n - 16384 : 0;
    for (size_t g = max_gram; g >= (size_t) std::max(2, min_gram); --g) {
        // Search backwards so most recent match wins (critical for code/text edits)
        if (n < g + 2) continue;
        for (size_t pos = n - g - 1; ; --pos) {
            bool eq = true;
            for (size_t j = 0; j < g; ++j) {
                if (hist[pos + j] != hist[n - g + j]) { eq = false; break; }
            }
            if (eq) {
                const size_t avail = n - (pos + g);
                const size_t take = std::min<size_t>((size_t) max_k, avail);
                for (size_t k = 0; k < take; ++k) out.push_back(hist[pos + g + k]);
                return;
            }
            if (pos <= scan_lo) break;
        }
    }
}

struct DraftDecision {
    bool use_mtp = false;
    bool use_lookup = true;
    int base_k = 1;
    int max_k = 2;
    float cum_min = 0.25f;
    double gain_pct = 0.0;
};

// Calibrate drafting once per PC on 3 short synthetic probes (chat / code / tool-call) and persist in keyed cal file.
static DraftDecision calibrate_drafting(ling::Model& model, bool force_recal) {
    DraftDecision dec;
    dec.use_lookup = true;
    if (!model.has_mtp() || model.opts().repeatable) {
        dec.use_mtp = false;
        return dec;
    }
    const std::string& cf = model.cal_file();
    const std::string& ck = model.cal_key();
    if (!force_recal && !cf.empty()) {
        auto rec = ling::sys::cal_load(cf, ck);
        if (rec.count("draft_mtp") && rec.count("draft_gain")) {
            dec.use_mtp = (rec["draft_mtp"] == "1");
            dec.base_k = rec.count("draft_k") ? std::max(1, std::atoi(rec["draft_k"].c_str())) : 1;
            dec.max_k = std::min(ling::Model::kMaxWin - 1, dec.base_k + 1);
            dec.gain_pct = std::atof(rec["draft_gain"].c_str());
            std::fprintf(stderr, "ling draft-cal: cached mtp=%d base_k=%d gain=%+.1f%% lookup=1 (key=%s)\n",
                         dec.use_mtp ? 1 : 0, dec.base_k, dec.gain_pct, ck.c_str());
            return dec;
        }
    }
    const int V = model.cfg().vocab;
    // 3 short domain probes (chat / code / tool-call style token patterns)
    const std::vector<std::vector<int>> probes = {
        {1, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100},
        {1, 150, 250, 350, 450, 150, 250, 350, 450, 550, 650, 750},
        {1, 120, 220, 320, 420, 520, 620, 720, 820, 920, 1020, 1120},
    };
    auto time_mode = [&](int mk) -> double {
        double tot_s = 0.0;
        int tot_tok = 0;
        for (const auto& raw : probes) {
            std::vector<int> pr;
            for (int x : raw) pr.push_back(x % std::max(16, V - 16));
            model.reset();
            const float* lg = model.prefill(pr.data(), (int) pr.size(), 0);
            int cur = model.argmax_logits(lg);
            int pos = (int) pr.size();
            const auto t0 = std::chrono::steady_clock::now();
            int prod = 0;
            std::vector<int> dr;
            std::vector<float> cfv;
            while (prod < 16 && pos < model.max_ctx() - 2) {
                if (mk == 0) {
                    lg = model.step(cur, pos++);
                    cur = model.argmax_logits(lg);
                    ++prod;
                } else {
                    model.mtp_draft(cur, pos, mk, 0.45f, dr, cfv, 0.25f, 0.25f);
                    const int K = (int) dr.size();
                    if (K == 0) {
                        lg = model.step(cur, pos++);
                        cur = model.argmax_logits(lg);
                        ++prod;
                    } else {
                        int wt[ling::Model::kMaxWin];
                        wt[0] = cur;
                        for (int i = 0; i < K; ++i) wt[1 + i] = dr[(size_t) i];
                        const float* wl = model.step_window(wt, 1 + K, pos);
                        int pred[ling::Model::kMaxWin];
                        model.argmax_rows(wl, 1 + K, pred);
                        int kept = 0;
                        while (kept < K && pred[kept] == dr[(size_t) kept]) ++kept;
                        model.commit_window(1 + kept, 1 + K, pos, wt);
                        pos += 1 + kept;
                        prod += 1 + kept;
                        cur = pred[kept];
                    }
                }
            }
            tot_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            tot_tok += prod;
        }
        model.reset();
        return tot_s > 0.0 ? (double) tot_tok / tot_s : 0.0;
    };
    const double tps0 = time_mode(0);
    const double tps1 = time_mode(1);
    const double tps2 = time_mode(2);
    const double best_mtp = std::max(tps1, tps2);
    const double gain = tps0 > 0.0 ? 100.0 * (best_mtp - tps0) / tps0 : 0.0;
    dec.gain_pct = gain;
    dec.use_mtp = (gain >= 3.0);
    dec.base_k = (tps2 > tps1 * 1.02) ? 2 : 1;
    dec.max_k = std::min(ling::Model::kMaxWin - 1, dec.base_k + 1);
    if (!cf.empty()) {
        auto rec = ling::sys::cal_load(cf, ck);
        char gb[32];
        std::snprintf(gb, sizeof gb, "%.2f", gain);
        rec["draft_mtp"] = dec.use_mtp ? "1" : "0";
        rec["draft_k"] = std::to_string(dec.base_k);
        rec["draft_gain"] = gb;
        ling::sys::cal_save(cf, ck, rec);
    }
    std::fprintf(stderr, "ling draft-cal: measured none=%.2f mtp1=%.2f mtp2=%.2f t/s -> gain=%+.1f%% keep_mtp=%d base_k=%d\n",
                 tps0, tps1, tps2, gain, dec.use_mtp ? 1 : 0, dec.base_k);
    return dec;
}

}  // namespace

namespace {

struct ServeLines {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    std::atomic<bool> stop{false};
    std::atomic<bool> wrap{false};
    std::atomic<bool> pause{false};
    bool eof = false;

    void start() {
        std::thread([this] {
            std::string buf;
            char chunk[4096];
            for (;;) {
                const long n = ling_read_stdin(chunk, sizeof chunk);
                if (n <= 0) break;
                buf.append(chunk, (size_t) n);
                for (size_t nl; (nl = buf.find('\n')) != std::string::npos;) {
                    std::string l = buf.substr(0, nl);
                    buf.erase(0, nl + 1);
                    if (!l.empty() && l.back() == '\r') l.pop_back();
                    if (l == "STOP" || l.rfind("STOP ", 0) == 0) {
                        if (l.size() <= 5 || l[4] != ' ') { stop.store(true); continue; }
                        // "STOP <rid>": this request alone - the multi loop reads it from the queue.
                    }
                    if (l == "PAUSE" || l.rfind("PAUSE ", 0) == 0) {
                        if (l.size() <= 6 || l[5] != ' ') { pause.store(true); continue; }
                        // "PAUSE <rid>": this request alone - the multi loop reads it from the queue.
                    }
                    if (l == "WRAP") {
                        wrap.store(true);
                        continue;
                    }
                    std::lock_guard<std::mutex> lk(mu);
                    q.push_back(std::move(l));
                    cv.notify_one();
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        }).detach();
    }

    bool try_next(std::string& out) {
        std::lock_guard<std::mutex> lk(mu);
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        return true;
    }

    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(mu);
        while (q.empty() && !eof && !g_sig_quit.load()) {
            cv.wait_for(lk, std::chrono::milliseconds(50));
        }
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
};

struct ServeReq {
    int rid = 0;             // --parallel: the request id the server tags GEN with
    int max_new = 256;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    uint64_t seed = 0;
    int pen_n = 64;
    float pen_repeat = 1.0f;
    float pen_freq = 0.0f;
    float pen_present = 0.0f;
    int64_t think_budget = 0;
    int think_end = -1;
    int spec = -2;         // -2 = inherit default, 0 = off, >0 = fixed, -1 = auto
    int suffix_draft = -1; // -1 = inherit default, 0 = off, 1 = on
    float spec_cum = -1.0f;
    std::vector<size_t> marks;
    size_t shared_mark = 0;
    size_t tail_mark = 0;
    std::string file;
    std::vector<int> ids;
};

static bool parse_serve_gen(const std::string& line, ServeReq& r) {
    const bool geni = line.rfind("GENI ", 0) == 0;
    std::istringstream is(line.substr(geni ? 5 : 4));
    if (!(is >> r.max_new)) return false;
    for (std::string tok; is >> tok;) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            if (geni && r.file.empty()) {
                r.file = tok;
                continue;
            }
            auto push_id = [&](const std::string& s_id) -> bool {
                if (s_id.empty()) return false;
                char* end = nullptr;
                errno = 0;
                const long long v = std::strtoll(s_id.c_str(), &end, 10);
                if (errno == ERANGE || end == s_id.c_str() || *end != '\0' || v < INT_MIN || v > INT_MAX)
                    return false;
                r.ids.push_back((int) v);
                return true;
            };
            std::string cur;
            for (char ch : tok) {
                if (ch == ',') {
                    if (!push_id(cur)) return false;
                    cur.clear();
                } else {
                    cur.push_back(ch);
                }
            }
            if (!push_id(cur)) return false;
            break;
        }
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if (k == "rid") r.rid = std::atoi(v.c_str());
        else if (k == "temperature") r.temperature = std::strtof(v.c_str(), nullptr);
        else if (k == "top_p") r.top_p = std::strtof(v.c_str(), nullptr);
        else if (k == "top_k") r.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.min_p = std::strtof(v.c_str(), nullptr);
        else if (k == "seed") r.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "penalty_last_n") r.pen_n = std::atoi(v.c_str());
        else if (k == "penalty_repeat") r.pen_repeat = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_freq") r.pen_freq = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_present") r.pen_present = std::strtof(v.c_str(), nullptr);
        else if (k == "think_budget") r.think_budget = std::atoll(v.c_str());
        else if (k == "think_end") r.think_end = std::atoi(v.c_str());
        else if (k == "spec") {
            const int sv = std::atoi(v.c_str());
            if (sv == 1) r.spec = -1;  // spec=1 enables engine drafting (spec=0 disables it)
            else if (sv <= 0) r.spec = 0;
            else r.spec = std::min(sv, ling::Model::kMaxWin - 1);
        } else if (k == "suffix_draft" || k == "lookup") {
            r.suffix_draft = std::atoi(v.c_str()) != 0 ? 1 : 0;
        } else if (k == "spec_cum") {
            r.spec_cum = std::strtof(v.c_str(), nullptr);
        } else if (k == "shared") {
            r.shared_mark = (size_t) std::max(0, std::atoi(v.c_str()));
        } else if (k == "tail") {
            r.tail_mark = (size_t) std::max(0, std::atoi(v.c_str()));
        } else if (k == "marks") {
            for (int mv : parse_ints(v)) if (mv > 0) r.marks.push_back((size_t) mv);
        }
    }
    return !r.ids.empty();
}

static bool has_penalties(const ServeReq& r) {
    return (r.pen_n != 0) &&
           (std::fabs(r.pen_repeat - 1.0f) > 1e-6f || std::fabs(r.pen_freq) > 1e-6f || std::fabs(r.pen_present) > 1e-6f);
}

// Compute filtered probability distribution over top candidates (returns sorted (id, prob) pairs summing to 1.0).
static std::vector<std::pair<int, double>> build_target_dist(const float* logits, int V, const ServeReq& r,
                                                             const std::vector<int>& hist) {
    std::vector<float> pen_buf;
    const float* lg = logits;
    if (has_penalties(r) && !hist.empty()) {
        pen_buf.assign(logits, logits + V);
        std::unordered_map<int, int> cnt;
        const size_t n_h = hist.size();
        const size_t start = (r.pen_n > 0 && (size_t) r.pen_n < n_h) ? (n_h - (size_t) r.pen_n) : 0;
        for (size_t i = start; i < n_h; ++i) {
            const int id = hist[i];
            if (id >= 0 && id < V) cnt[id]++;
        }
        for (const auto& kv : cnt) {
            float& v = pen_buf[(size_t) kv.first];
            if (std::fabs(r.pen_repeat - 1.0f) > 1e-6f) v = v > 0.0f ? (v / r.pen_repeat) : (v * r.pen_repeat);
            v -= (float) kv.second * r.pen_freq + r.pen_present;
        }
        lg = pen_buf.data();
    }

    int best_id = 0;
    float best_v = lg[0];
    for (int i = 1; i < V; ++i) {
        if (lg[i] > best_v) {
            best_v = lg[i];
            best_id = i;
        }
    }
    if (r.temperature <= 0.0f) return {{best_id, 1.0}};

    const float inv_t = 1.0f / r.temperature;
    const float cut = best_v - 40.0f * r.temperature;
    std::vector<std::pair<int, float>> cands;
    cands.reserve(256);
    for (int i = 0; i < V; ++i) {
        if (lg[i] >= cut) cands.push_back({i, lg[i]});
    }
    if (cands.empty()) return {{best_id, 1.0}};

    auto cmp_desc = [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
        return a.second > b.second || (a.second == b.second && a.first < b.first);
    };
    if (r.top_k > 0 && (int) cands.size() > r.top_k) {
        std::nth_element(cands.begin(), cands.begin() + r.top_k, cands.end(), cmp_desc);
        cands.resize((size_t) r.top_k);
    }
    std::sort(cands.begin(), cands.end(), cmp_desc);

    std::vector<std::pair<int, double>> dist;
    dist.reserve(cands.size());
    double sum = 0.0;
    const float m = cands[0].second;
    for (const auto& kv : cands) {
        const double p = std::exp((double) (kv.second - m) * (double) inv_t);
        dist.push_back({kv.first, p});
        sum += p;
    }
    if (sum <= 0.0) return {{best_id, 1.0}};
    for (auto& kv : dist) kv.second /= sum;

    if (r.min_p > 0.0f && dist.size() > 1) {
        const double thr = (double) r.min_p * dist[0].second;
        size_t keep = 1;
        while (keep < dist.size() && dist[keep].second >= thr) ++keep;
        dist.resize(keep);
    }
    if (r.top_p > 0.0f && r.top_p < 1.0f && dist.size() > 1) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < dist.size(); ++i) {
            cum += dist[i].second;
            keep = i + 1;
            if (cum >= (double) r.top_p) break;
        }
        dist.resize(std::max<size_t>(1, keep));
    }
    double norm = 0.0;
    for (const auto& kv : dist) norm += kv.second;
    if (norm > 0.0) {
        for (auto& kv : dist) kv.second /= norm;
    }
    return dist;
}

static int draw_from_dist(const std::vector<std::pair<int, double>>& dist, std::mt19937_64& rng, int exclude_id = -1) {
    if (dist.empty()) return 0;
    double total = 0.0;
    for (const auto& kv : dist)
        if (kv.first != exclude_id) total += kv.second;
    if (total <= 0.0) return dist[0].first;
    std::uniform_real_distribution<double> u(0.0, total);
    double r = u(rng);
    for (const auto& kv : dist) {
        if (kv.first == exclude_id) continue;
        r -= kv.second;
        if (r <= 0.0) return kv.first;
    }
    for (auto it = dist.rbegin(); it != dist.rend(); ++it)
        if (it->first != exclude_id) return it->first;
    return dist[0].first;
}
// p(id) from a truncated distribution (0 when the id was filtered out).
static double dist_prob(const std::vector<std::pair<int, double>>& d, int id) {
    for (const auto& kv : d)
        if (kv.first == id) return kv.second;
    return 0.0;
}
// (p - q)+ renormalised: the token after a rejected draft (speculative sampling's residual).
static std::vector<std::pair<int, double>> residual_dist(const std::vector<std::pair<int, double>>& p,
                                                         const std::vector<std::pair<int, double>>& q) {
    std::vector<std::pair<int, double>> d;
    for (const auto& [t, pt] : p) {
        double qt = 0.0;
        for (const auto& [u, qu] : q)
            if (u == t) { qt = qu; break; }
        if (pt > qt) d.push_back({t, pt - qt});
    }
    double sum = 0.0;
    for (const auto& kv : d) sum += kv.second;
    if (sum <= 0.0) return p;   // (q covers p: fall back to p's own draw)
    for (auto& kv : d) kv.second /= sum;
    return d;
}



// Picture-signature prefix match: every picture that starts inside the reused prefix must have
// the same (start, hash); pictures at or beyond the cut are not covered by the snapshot.
static bool pics_match_prefix(const std::vector<std::pair<int64_t, uint64_t>>& a,
                              const std::vector<std::pair<int64_t, uint64_t>>& b, size_t prefix_len) {
    std::vector<std::pair<int64_t, uint64_t>> fa, fb;
    for (const auto& p : a) if ((size_t) p.first < prefix_len) fa.push_back(p);
    for (const auto& p : b) if ((size_t) p.first < prefix_len) fb.push_back(p);
    return fa == fb;
}

static bool g_dbg_vis = [] {
    const char* v = std::getenv("MAYA_LING_DBG_VIS");
    return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
}();

static int multi_serve_loop(ling::Model& model, int default_spec_k, float default_floor, float default_cum,
                            int default_lookup, bool recalibrate_draft, bool draft_measure);


// Multi-conversation serve loop.  By default only the plain text path is offered with --parallel: the drafter,
// the vision encoder and the restore points keep one conversation's state and remain single-conversation features.
// A request owns a slot; each turn binds that slot's KDA/MLA state and advances it by one prefill or one token,
// so several conversations stay resident and interleaved instead of one blocking the others.
//
// Opt-in MTP multi (MAYA_LING_MULTI_MTP=1): when the pack has an MTP block (--mtp), each request that asks for
// speculation (spec>=0) runs a per-slot draft->verify->accept round.  All MTP state that used to be global
// (hidden ring, token history, prompt-final hidden) is per-conversation in Model::seq_ and swapped by seq_bind,
// so concurrently decoding conversations cannot contaminate each other.  This is the simple sequential path:
// one round advances a slot by 1+K tokens with its own sync; the cross-card two-stage pipeline stays off here.
static int multi_serve_loop(ling::Model& model, int default_spec_k, float default_floor, float default_cum,
                            int default_lookup, bool recalibrate_draft, bool draft_measure) {
    const ling::Config& c = model.cfg();
    const int nseq = model.n_seq();
    const bool has_mtp = model.has_mtp();
    const char* mm = std::getenv("MAYA_LING_MULTI_MTP");
    const bool mtp_multi_on = has_mtp && mm != nullptr && std::atoi(mm) == 1;
#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::signal(SIGINT, ling_sig_handler);
    std::signal(SIGTERM, ling_sig_handler);

    // The single-session path prints these before READY; the server only creates its vision helper
    // when it sees "INFO vision=ling", so the multi path must report them too or picture requests 400.
    // The base line is unconditional (text-only runs need engine.info as well).
    const int vis_on = model.vision() != nullptr ? 1 : 0;
    const int vis_lend = (vis_on && std::strcmp(model.vision_room(), "tail") == 0) ? 1 : 0;
    const size_t cache_mib = (model.experts_vram() > 0 && model.vram_gb() > 0.0)
                                 ? (size_t) std::llround(model.vram_gb() * 1024.0)
                                 : 0u;
    const bool mtp_loaded = has_mtp && default_spec_k != 0;   // same mtp= meaning as the single path
    const bool spec_on = mtp_multi_on || (has_mtp && default_spec_k > 0);
    const char* spec_str = spec_on ? "mtp" : "off";           // multi never runs prompt-lookup drafting
    std::printf("INFO engine=ling arch=bailingmoe3 engine_kind=ling model=Ling-3.2-air context=%d ctx=%d kv=%s "
                "vram_gb=%.2f ram_gb=%.2f ssd_gb=%.2f dspark=0 mtp=%d spec=%s vision=%d vision_lend=%d "
                "experts=%zu vram_slots=%zu ram_slots=%zu ssd_slots=%zu expert_slots=%zu expert_cache_mib=%zu "
                "cpu_threads=%d pcie_share=%.2f\n",
                model.max_ctx(), model.max_ctx(), ling::kv_fmt_name(model.kv_fmt(), model.kv_q8()),
                model.vram_gb(), model.ram_gb(), model.ssd_gb(),
                mtp_loaded ? 1 : 0, spec_str, vis_on, vis_lend,
                model.experts_all(), model.experts_vram(), model.experts_ram(), model.experts_ssd(),
                model.experts_vram(), cache_mib, model.cpu_threads(), model.pcie_share());
    if (const ling::VisionGeo* vg = model.vision()) {
        std::printf("INFO vision=ling image_token=%d image_start=%d image_end=%d vision_patch=%d vision_merge=%d "
                    "vision_max_pixels=%d vision_min_pixels=%d vision_room=%s vision_room_mib=%zu\n",
                    vg->image_token, vg->image_start, vg->image_end, vg->patch, vg->merge, vg->max_pixels,
                    vg->min_pixels, model.vision_room(), model.vision_room_bytes() >> 20);
    }
    std::printf("READY %d stop pause multi=%d\n", model.max_ctx(), nseq);
    std::fflush(stdout);
    std::fprintf(stderr, "maya generate: maya-ling multi serve (%d conversations, %d KV rows each; %s/vision/restore)\n",
                 nseq, model.seq_ctx(), mtp_multi_on ? "MTP multi" : "no draft");
    if (mtp_multi_on)
        std::fprintf(stderr, "maya-ling: MTP multi enabled (MAYA_LING_MULTI_MTP=1); per-conversation hring/token state\n");

    ServeLines& in = *new ServeLines;
    in.start();
    auto now_ms = []() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    // stats() does a device sync and CK() throws on a sticky CUDA error.  Error/cancel paths must never
    // throw from bookkeeping: return a zero snapshot and flag it so cumulative deltas can be skipped.
    bool stats_ok_now = true;
    auto safe_stats = [&]() -> ling::TierStats {
        try { stats_ok_now = true; return model.stats(); }
        catch (const std::exception&) { stats_ok_now = false; return ling::TierStats{}; }
    };
    auto is_eos = [&](int tok) -> bool { return c.is_stop_id(tok); };

    struct Req {
        int rid = 0, slot = -1, phase = 0;   // 0: prefill, 1: decode, 2: done
        size_t reused = 0;               // prefix tokens served from a shared snapshot

        ServeReq r;
        std::vector<CliPic> pics;        // decoded GENI pictures (encoded after the restore paths)
        std::vector<std::pair<int64_t, uint64_t>> pic_sig;
        std::vector<std::pair<int64_t, int64_t>> pic_spans;   // [start, start+ntok)
        std::vector<int> live;
        std::vector<float> hlog;
        std::vector<float> hwin;         // sampled-verify window logits (W x vocab)
        std::mt19937_64 rng;
        int produced = 0, pos = 0, max_new = 0;
        int last_ram_snap = 0;           // q.live.size() at the last KDA-only checkpoint
        double t0 = 0, t1 = 0, prompt_ms = 0;
        bool cancel = false, pause = false;
        const float* logits = nullptr;
        float* dlog = nullptr;           // own copy: the engine's logits buffer is shared across conversations
        // MTP multi (only used when mtp_multi_on && r.spec >= 0).
        bool mtp_on = false;
        int want_k = 0;                  // fixed draft count (spec>0) or auto base_k (spec==-1)
        int mtp_cur = -1;                // current base token (-1: sample from q.logits on first round)
        std::vector<int> drafts;
        std::vector<float> confs;
        std::vector<std::vector<std::pair<int, double>>> draft_dists;   // q per draft (sampled verify)
        int mtp_streak = 0;              // auto-spec adaptive streak
        unsigned long long d_acc = 0, d_off = 0, d_rounds = 0;
        unsigned long long hit0 = 0, look0 = 0;   // expert-tier baseline at admit, for DONE hit/lookup fields
        int round_produced = 0;                   // tokens this conversation produced in the current round
        ~Req() { if (dlog) cudaFree(dlog); }
    };
    std::vector<std::unique_ptr<Req>> reqs((size_t) nseq);
    std::vector<char> busy((size_t) nseq, 0);
    std::deque<ServeReq> waiting;
    uint64_t counter = 0;
    bool quit = false;
    bool kv_rotate_promotion_needed = false;   // set on HOT release; served at a safe slot boundary

    // Serve-side prefix-sharing cache (MAYA_LING_PAGING=1 only; no-op when paging is off).
    int max_share_snaps = 16;
    if (const char* ms = std::getenv("MAYA_LING_PAGING_SHARE_SNAPS")) {
        const long v = std::strtol(ms, nullptr, 10);
        if (v > 0 && v <= 1024) max_share_snaps = (int) v;
    }
    std::deque<ling::Model::PagingPrefixSnap> share_snaps;
    auto push_share_snap = [&](const std::vector<int>& toks, int slot,
                               const std::vector<std::pair<int64_t, uint64_t>>& pics) {
        if (!model.paging_enabled() || toks.size() < 8 || (int) toks.size() >= model.seq_ctx()) return;
        for (const auto& s : share_snaps)
            if (s.tokens == toks && s.pics == pics) return;
        ling::Model::PagingPrefixSnap sp;
        std::string perr;
        if (!model.paging_export_prefix(slot, toks, pics, sp, perr)) return;
        if (g_dbg_vis) std::fprintf(stderr, "[dbg] share snap n=%zu pics=%zu\n", sp.tokens.size(), sp.pics.size());
        if (!perr.empty()) std::fprintf(stderr, "ling paging share: %s\n", perr.c_str());
        if ((int) share_snaps.size() >= max_share_snaps) {
            model.paging_release_prefix(share_snaps.front());
            share_snaps.pop_front();
        }
        share_snaps.push_back(std::move(sp));
    };


    // Restore points under multi-serve.  paging-on still promotes eagerly (the
    // shared pool needs concrete segments); paging-off uses a lazy catalog: boot
    // reads only tokens/pictures/block refs, and admit() materializes a chosen
    // checkpoint (KDA + block payloads) on demand.
    const std::string rdir_multi = model.opts().restore_dir;
    std::deque<ling::Model::KdaSnapshot> disk_snaps;
    // Volatile RAM-side holders of disk blobs.  Rebuilt from live RAM state on
    // demand; never persisted, so a killed engine leaves no stale holders.
    ling::kv_index::RamHolderLedger holder_ledger;

    if (!rdir_multi.empty()) {
        std::vector<std::string> skipped;
        std::vector<ling::Model::KdaSnapshot> catalog;
        (void) model.load_restore_catalog(rdir_multi, catalog, &skipped);
        // The live catalog queue is small.  Keep the longest prefixes, not an
        // arbitrary directory-order tail, so a restart can still hit the deep
        // checkpoints that save the most prefill.
        std::stable_sort(catalog.begin(), catalog.end(),
                         [](const ling::Model::KdaSnapshot& a,
                            const ling::Model::KdaSnapshot& b) {
                             return a.tokens.size() > b.tokens.size();
                         });
        for (auto& ds : catalog) {
            if (disk_snaps.size() >= 16) disk_snaps.pop_back();
            disk_snaps.push_back(std::move(ds));
        }
        if (ling::cache::cache_dbg_enabled()) {
            std::fprintf(stderr, "ling dbg kv: catalog loaded=%zu top_tokens=%zu\n",
                         disk_snaps.size(),
                         disk_snaps.empty() ? (size_t) 0 : disk_snaps.front().tokens.size());
        }
        for (const auto& sline : skipped) std::fprintf(stderr, "%s\n", sline.c_str());
        std::fprintf(stderr, "ling restore: multi disk points at %s (cap %zu MiB, loaded %zu, lazy-catalog%s)\n",
                     rdir_multi.c_str(), model.opts().restore_dir_max_mb, disk_snaps.size(),
                     model.paging_enabled() ? ", paging" : "");

    }
    // RAM KV cache (MAYA_LING_RAM_SNAPS=1): KDA checkpoints kept in RAM.  The MLA latent is
    // append-only, so a checkpoint of this slot's arena resumes with only the KDA state
    // (zero-copy); a checkpoint from another slot (or one whose arena was overwritten) carries an
    // MLA copy and is restored by H2D.  Tail snapshots are taken at finish (q.live includes the
    // generated tokens); cold MLA blocks can later be spilled to the KV store.
    bool ram_snaps_on = false;
    if (const char* rs = std::getenv("MAYA_LING_RAM_SNAPS")) ram_snaps_on = rs[0] == '1';
    // Paged snapshots are opt-in until Phase 1 has its own regression pass.  They own
    // segment refs (never an MLA copy), so the cap only counts their KDA metadata.
    bool ram_snaps_paging = false;
    if (const char* rp = std::getenv("MAYA_LING_RAM_SNAPS_PAGING")) ram_snaps_paging = rp[0] == '1';
    if (model.paging_enabled()) {
        ram_snaps_on = ram_snaps_on && ram_snaps_paging;
        std::fprintf(stderr, "ling ram: paging snap %s (refs, no MLA copy)\n",
                     ram_snaps_on ? "on" : "off");
    }
    size_t ram_snaps_cap_b = 24ull << 30;
    if (const char* g = std::getenv("MAYA_LING_RAM_SNAPS_GB")) {
        const long v = std::strtol(g, nullptr, 10);
        if (v > 0) ram_snaps_cap_b = (size_t) v << 30;
    }
    // Paged snapshots pin physical segments even though their host bytes are only KDA.
    // Budget refs separately; default is 25% of the per-layer pool capacity times the
    // number of MLA layers (i.e. the whole pool is never allowed to be pinned by cache).
    size_t ram_paged_ref_budget = 0;
    if (model.paging_enabled()) {
        const size_t total = (size_t) model.paging_segment_capacity() *
                             (size_t) model.restore_expect().n_mla_layers;
        ram_paged_ref_budget = total / 4;
        if (const char* rb = std::getenv("MAYA_LING_RAM_SNAP_REFS")) {
            const long v = std::strtol(rb, nullptr, 10);
            if (v > 0) ram_paged_ref_budget = (size_t) v;
        }
        if (ram_paged_ref_budget == 0) ram_paged_ref_budget = total;
    }
    int ram_snap_every = 512;   // decode interval for KDA-only checkpoints (0: off, finish only)
    if (const char* e = std::getenv("MAYA_LING_RAM_SNAP_EVERY")) {
        const int v = std::atoi(e);
        if (v >= 0) ram_snap_every = v;
    }
    int ram_snap_prompt_max = 0;  // opt-in: also checkpoint text prompts up to this many tokens
    if (const char* e = std::getenv("MAYA_LING_RAM_SNAP_PROMPT_MAX_TOK")) {
        const int v = std::atoi(e);
        if (v > 0) ram_snap_prompt_max = v;
    }
    int ram_snap_keep = 16;     // KDA-only checkpoints kept per slot (the finish snapshot with MLA is separate)
    if (const char* k = std::getenv("MAYA_LING_RAM_SNAP_KEEP")) {
        const int v = std::atoi(k);
        if (v >= 0) ram_snap_keep = v;
    }
    // RAM shard pool: only MLA-bearing snapshots are segmented.  KDA-only
    // checkpoints keep the old compact representation (their MLA is empty).
    struct RamBlock {
        std::vector<uint8_t> lat;
        std::vector<uint16_t> kpe;
        uint32_t n_tokens = 0;
        uint32_t refs = 0;
        uint64_t prefix_hash = 0;   // cumulative tokens+pictures at this block's end
        std::string disk_id;        // non-empty once the payload has been flushed
    };
    struct RamBlockRef {
        std::string id;
        uint32_t block = 0;
        uint32_t layer = 0;
        uint32_t n_tokens = 0;
    };
    struct RamSnap {
        ling::Model::KdaSnapshot snap;       // metadata + KDA; MLA in the pool
        ling::cache::RamSnapKind kind = ling::cache::RamSnapKind::kContiguousMla;
        int slot = -1;
        uint64_t epoch = 0;
        uint64_t used = 0;
        bool has_mla = true;
        std::vector<RamBlockRef> blocks;     // kContiguousMla
        // kPagedRefs: the snapshot owns these segment refs; no MLA copy lives here.
        ling::Model::PagingPrefixSnap paged;
        std::string kda_id;                  // cached hash for the volatile holder ledger
    };
    std::deque<RamSnap> ram_snaps;
    std::unordered_map<std::string, RamBlock> ram_blocks;
    size_t ram_block_bytes = 0;
    auto ram_block_payload_bytes = [](const RamBlock& b) {
        return b.lat.size() + b.kpe.size() * sizeof(uint16_t);
    };
    std::mt19937_64 ram_rng(
        (uint64_t) std::random_device{}() ^
        (uint64_t) std::chrono::high_resolution_clock::now().time_since_epoch().count());
    // Cold RAM snapshots are spilled to the same KV store root the restore path
    // reads (MAYA_LING_PAGING_DIR wins, otherwise --restore-dir).  Disabled when
    // no root is configured; the old LRU drop remains the fallback.
    std::string ram_flush_dir;
    if (const char* pd = std::getenv("MAYA_LING_PAGING_DIR"); pd && *pd) ram_flush_dir = pd;
    else ram_flush_dir = rdir_multi;
    int ram_flush_pct = 20;
    if (const char* fp = std::getenv("MAYA_LING_RAM_FLUSH_PCT")) {
        // A configured percentage is a floor, not a disable switch: 0/negative
        // becomes 1%, so a full RAM cache always attempts at least one spill.
        // Use MAYA_LING_RAM_FLUSH=0 for an explicit opt-out.
        const int v = std::atoi(fp);
        ram_flush_pct = std::max(1, std::min(v, 100));
    }
    bool ram_flush_on = !ram_flush_dir.empty();
    if (const char* fe = std::getenv("MAYA_LING_RAM_FLUSH")) ram_flush_on = ram_flush_on && fe[0] == '1';
    std::fprintf(stderr, "ling ram: cap=%.1f GiB refs_budget=%zu flush=%s pct=%d dir=%s\n",
                 (double) ram_snaps_cap_b / (1024.0 * 1024.0 * 1024.0),
                 ram_paged_ref_budget, ram_flush_on ? "on" : "off", ram_flush_pct,
                 ram_flush_dir.empty() ? "-" : ram_flush_dir.c_str());
    auto new_ram_block_id = [&]() {
        char b[33];
        for (;;) {
            std::snprintf(b, sizeof b, "%016llx%016llx",
                          (unsigned long long) ram_rng(), (unsigned long long) ram_rng());
            std::string id(b, 32);
            if (ram_blocks.find(id) == ram_blocks.end()) return id;
        }
    };
    std::vector<uint64_t> slot_epoch((size_t) nseq, 0);
    uint64_t next_epoch = 0;      // globally unique across slots; never reused
    uint64_t ram_clock = 0;
    size_t ram_snaps_bytes = 0;
    size_t ram_paged_refs = 0;   // refs currently owned by kPagedRefs snapshots
    auto ram_snap_bytes = [](const RamSnap& r) {
        // A paged snapshot keeps its KDA in PagingPrefixSnap.kda; the outer
        // r.snap is empty, so count the actual owner exactly once.
        const ling::Model::KdaSnapshot& s =
            r.kind == ling::cache::RamSnapKind::kPagedRefs ? r.paged.kda : r.snap;
        size_t b = s.tokens.size() * sizeof(int);
        for (const auto& v : s.states) b += v.size() * sizeof(float);
        for (const auto& v : s.convs) b += v.size() * sizeof(float);
        return b;
    };
    auto drop_ram_snap = [&](size_t i, const char* reason) {
        RamSnap& r = ram_snaps[i];
        if (ling::cache::cache_dbg_enabled()) {
            const char* dbg_kind = ling::cache::ram_snap_kind_name(r.kind);
            const size_t dbg_n = r.kind == ling::cache::RamSnapKind::kPagedRefs
                                     ? (size_t) r.paged.n_tok
                                     : r.snap.tokens.size();
            size_t dbg_refs = 0;
            if (r.kind == ling::cache::RamSnapKind::kPagedRefs) {
                dbg_refs = r.paged.refs_held;
            } else if (r.kind == ling::cache::RamSnapKind::kContiguousMla) {
                for (const auto& br : r.blocks) {
                    auto it0 = ram_blocks.find(br.id);
                    if (it0 != ram_blocks.end()) dbg_refs += it0->second.refs;
                }
            }
            std::fprintf(stderr,
                         "ling dbg ram: drop slot=%d n=%zu kind=%s used=%llu refs=%zu reason=%s\n",
                         r.slot, dbg_n, dbg_kind, (unsigned long long) r.used, dbg_refs, reason);
        }
        if (r.kind == ling::cache::RamSnapKind::kPagedRefs) {
            const size_t held = r.paged.refs_held;
            model.paging_release_prefix(r.paged);
            ram_paged_refs = held <= ram_paged_refs ? ram_paged_refs - held : 0;
        }
        for (const auto& br : r.blocks) {
            auto it = ram_blocks.find(br.id);
            if (it != ram_blocks.end()) {
                const uint32_t old_refs = it->second.refs;
                const uint32_t new_refs = old_refs > 0 ? old_refs - 1 : old_refs;
                if (old_refs > 0 && new_refs == 0) {
                    ram_block_bytes -= ram_block_payload_bytes(it->second);
                    ram_blocks.erase(it);
                }
                if (ling::cache::cache_dbg_enabled()) {
                    std::fprintf(stderr,
                                 "ling dbg ram: block slot=%d hash=%s refs_old=%u refs_new=%u\n",
                                 r.slot, br.id.c_str(), old_refs, new_refs);
                }
            }
        }
        ram_snaps_bytes -= ram_snap_bytes(ram_snaps[i]);
        ram_snaps.erase(ram_snaps.begin() + (std::ptrdiff_t) i);
    };

    // Derive the volatile holder ledger from the actual RAM state.  Doing this
    // on demand (instead of incrementally persisting counts) means there is no
    // state to go stale: a fresh process starts with an empty RAM cache and an
    // empty ledger, so a killed engine can never leave stale holders behind.
    auto refresh_holder_ledger = [&]() {
        holder_ledger.clear();
        for (const auto& kv : ram_blocks)
            if (!kv.second.disk_id.empty()) holder_ledger.add_seg(kv.second.disk_id);
        const ling::sys::RestoreExpect ex = model.restore_expect();
        for (auto& s : ram_snaps) {
            if (!s.has_mla) continue;
            const ling::Model::KdaSnapshot& k =
                s.kind == ling::cache::RamSnapKind::kPagedRefs ? s.paged.kda : s.snap;
            if (k.states.empty()) continue;
            // Hashing ~78 MiB of KDA on every admit is wasteful; compute once
            // per snapshot and reuse the cached id afterwards.
            if (s.kda_id.empty())
                s.kda_id = ling::paging_restore::content_kda_id(k.states, k.convs, ex);
            holder_ledger.add_kda(s.kda_id);
        }
    };

    // A killed engine leaves disk files from unfinished spills.  With an empty
    // RAM cache the correct holder set is empty, so a single GC pass here can
    // safely remove those orphans before any new write happens.
    if (!ram_flush_dir.empty()) {
        refresh_holder_ledger();
        ling::kv_index::Db idx;
        std::string ierr;
        size_t expired = 0, files = 0, rows = 0;
        if (idx.open(ram_flush_dir, ierr)) {
            (void) idx.gc(ram_flush_dir, nullptr, &expired, &files, ierr, &holder_ledger, &rows);
            if (expired || files || rows)
                std::fprintf(stderr, "ling kv-store: startup gc expired=%zu files=%zu rows=%zu\n",
                             expired, files, rows);
        }
    }


    // RAM and disk must use the same logical segment boundary.  The only
    // accepted env is MAYA_LING_KV_SEG_TOK; legacy aliases have been removed.
    const size_t ram_seg_tok = ling::kv_store::segment_tokens_from_env();
    // Move a full MLA payload into per-(block, layer) RAM shards.  A block is
    // reused when another snapshot has the same cumulative prefix hash, not
    // merely the same slot/epoch: blocks are immutable, so equal prefix means
    // equal KV.  This is what enables cross-slot sharing.
    auto store_ram_mla = [&](RamSnap& r) -> bool {
        if (r.kind != ling::cache::RamSnapKind::kContiguousMla) return false;
        const auto& ex = model.restore_expect();
        const uint32_t n_mla = ex.n_mla_layers;
        const size_t n_tok = r.snap.tokens.size();
        if (n_mla == 0 || r.snap.mla_lat.size() != n_mla || r.snap.mla_kpe.size() != n_mla) return false;
        const size_t lrow = (size_t) ex.mla_lat_row_bytes;
        const size_t kpe_elems = (size_t) (ex.mla_kpe_row_bytes / sizeof(uint16_t));
        if (lrow == 0 || kpe_elems == 0) return false;
        for (uint32_t l = 0; l < n_mla; ++l) {
            if (r.snap.mla_lat[l].size() < n_tok * lrow ||
                r.snap.mla_kpe[l].size() < n_tok * kpe_elems) return false;
        }
        r.blocks.clear();
        std::vector<std::pair<int64_t, uint64_t>> pics = r.snap.pics;
        std::sort(pics.begin(), pics.end());
        size_t pic_i = 0;
        ling::hash::Xxh3 prefix;
        size_t reused = 0, created = 0;
        for (size_t off = 0, bi = 0; off < n_tok; off += ram_seg_tok, ++bi) {
            const uint32_t cnt = (uint32_t) std::min<size_t>(ram_seg_tok, n_tok - off);
            prefix.update(r.snap.tokens.data() + off, (size_t) cnt * sizeof(int));
            while (pic_i < pics.size() && pics[pic_i].first < (int64_t) (off + cnt)) {
                const int64_t pstart = pics[pic_i].first;
                const uint64_t phash = pics[pic_i].second;
                prefix.update(&pstart, sizeof pstart);
                prefix.update(&phash, sizeof phash);
                ++pic_i;
            }
            const uint64_t marker = (uint64_t) (off + cnt);
            prefix.update(&marker, sizeof marker);
            const uint64_t prefix_hash = prefix.digest();
            for (uint32_t l = 0; l < n_mla; ++l) {
                std::string id;
                for (const auto& prev : ram_snaps) {
                    if (!prev.has_mla) continue;
                    for (const auto& br : prev.blocks) {
                        if (br.block != bi || br.layer != l || br.n_tokens != cnt) continue;
                        const auto bit = ram_blocks.find(br.id);
                        if (bit != ram_blocks.end() && bit->second.prefix_hash == prefix_hash) {
                            id = br.id;
                            break;
                        }
                    }
                    if (!id.empty()) break;
                }
                auto it = id.empty() ? ram_blocks.end() : ram_blocks.find(id);
                if (it == ram_blocks.end()) {
                    id = new_ram_block_id();
                    RamBlock rb;
                    rb.n_tokens = cnt;
                    rb.refs = 1;
                    rb.prefix_hash = prefix_hash;
                    const uint8_t* lp = r.snap.mla_lat[l].data() + off * lrow;
                    const uint16_t* kp = r.snap.mla_kpe[l].data() + off * kpe_elems;
                    rb.lat.assign(lp, lp + (size_t) cnt * lrow);
                    rb.kpe.assign(kp, kp + (size_t) cnt * kpe_elems);
                    ram_block_bytes += ram_block_payload_bytes(rb);
                    it = ram_blocks.emplace(id, std::move(rb)).first;
                    ++created;
                } else {
                    const uint32_t old_refs = it->second.refs;
                    ++it->second.refs;
                    ++reused;
                    if (ling::cache::cache_dbg_enabled()) {
                        std::fprintf(stderr,
                                     "ling dbg ram: block slot=%d hash=%s refs_old=%u refs_new=%u\n",
                                     r.slot, id.c_str(), old_refs, it->second.refs);
                    }
                }
                r.blocks.push_back({id, (uint32_t) bi, l, cnt});
            }
        }
        r.snap.mla_lat.clear();
        r.snap.mla_kpe.clear();
        std::fprintf(stderr, "ling ram: shard slot=%d n=%zu blocks=%zu reused=%zu new=%zu pool=%.1f MiB\n",
                     r.slot, n_tok, r.blocks.size(), reused, created,
                     (double) ram_block_bytes / (1024.0 * 1024.0));
        return true;
    };
    auto load_ram_block = [&](const RamBlock& b,
                              std::vector<uint8_t>& lat, std::vector<uint16_t>& kpe) -> bool {
        if (!b.lat.empty() || b.kpe.size() > 0) {
            lat = b.lat;
            kpe = b.kpe;
            return true;
        }
        if (b.disk_id.empty() || ram_flush_dir.empty()) return false;
        ling::sys::RestoreExpect one = model.restore_expect();
        one.n_mla_layers = 1;
        std::vector<uint8_t> raw;
        std::string err;
        if (!ling::paging_restore::load_segment_file(ram_flush_dir, b.disk_id, raw, err)) {
            std::fprintf(stderr, "ling ram: block load failed id=%s: %s\n", b.disk_id.c_str(), err.c_str());
            return false;
        }
        std::vector<std::vector<uint8_t>> ll;
        std::vector<std::vector<uint16_t>> kk;
        if (!ling::paging_restore::unpack_segment_payload(one, raw, b.n_tokens, ll, kk, err) ||
            ll.size() != 1 || kk.size() != 1) {
            std::fprintf(stderr, "ling ram: block unpack failed id=%s: %s\n", b.disk_id.c_str(), err.c_str());
            return false;
        }
        lat = std::move(ll[0]);
        kpe = std::move(kk[0]);
        return true;
    };
    auto materialize_ram = [&](const RamSnap& r, ling::Model::KdaSnapshot& out) -> bool {
        out = r.snap;
        const uint32_t n_mla = model.restore_expect().n_mla_layers;
        out.mla_lat.assign(n_mla, {});
        out.mla_kpe.assign(n_mla, {});
        for (const auto& br : r.blocks) {
            auto it = ram_blocks.find(br.id);
            if (it == ram_blocks.end() || br.layer >= n_mla) return false;
            if (!it->second.lat.empty() || it->second.kpe.size() > 0) {
                out.mla_lat[br.layer].insert(out.mla_lat[br.layer].end(),
                                             it->second.lat.begin(), it->second.lat.end());
                out.mla_kpe[br.layer].insert(out.mla_kpe[br.layer].end(),
                                             it->second.kpe.begin(), it->second.kpe.end());
            } else {
                std::vector<uint8_t> lat;
                std::vector<uint16_t> kpe;
                if (!load_ram_block(it->second, lat, kpe)) return false;
                out.mla_lat[br.layer].insert(out.mla_lat[br.layer].end(), lat.begin(), lat.end());
                out.mla_kpe[br.layer].insert(out.mla_kpe[br.layer].end(), kpe.begin(), kpe.end());
            }
        }
        return true;
    };
    // Flush one RAM block's payload to the same .seg format the disk store
    // uses, then drop the host copy.  The block id remains in the pool so other
    // snapshots (and this snapshot before its checkpoint is written) can still
    // reference it; materialize_ram() reads it back on demand.
    auto spill_ram_block = [&](RamBlock& b, std::vector<std::string>* created,
                               std::vector<std::string>* new_rows) -> bool {
        if (!b.disk_id.empty()) {
            // A spilled block whose payload is already cleared can only be
            // referenced again if its .seg file still exists.  Never trust a
            // stale disk_id: the index may have evicted that file after the
            // checkpoint which first referenced it aged out.
            std::error_code ec;
            const auto p = ling::paging_restore::seg_file(ram_flush_dir, b.disk_id);
            if (!std::filesystem::exists(p, ec) || ec) {
                std::fprintf(stderr, "ling ram: spilled block file missing id=%s\n",
                             b.disk_id.c_str());
                return false;
            }
            return true;
        }
        if (b.lat.empty()) return false;
        ling::sys::RestoreExpect one = model.restore_expect();
        one.n_mla_layers = 1;
        std::vector<std::vector<uint8_t>> lat(1);
        std::vector<std::vector<uint16_t>> kpe(1);
        lat[0] = b.lat;
        kpe[0] = b.kpe;
        std::vector<uint8_t> payload;
        std::string err;
        if (!ling::paging_restore::pack_segment_payload(one, lat, kpe, b.n_tokens, payload, err)) {
            std::fprintf(stderr, "ling ram: block pack failed: %s\n", err.c_str());
            return false;
        }
        const std::string id = ling::kv_store::content_segment_id(payload, one, b.n_tokens);
        std::error_code existed_ec;
        const bool existed = std::filesystem::exists(
            ling::paging_restore::seg_file(ram_flush_dir, id), existed_ec) && !existed_ec;
        if (!ling::paging_restore::save_segment_file(ram_flush_dir, id, one, b.n_tokens, payload, err, 0)) {
            std::fprintf(stderr, "ling ram: block flush failed: %s\n", err.c_str());
            return false;
        }
        std::error_code size_ec;
        const uint64_t seg_bytes = (uint64_t) std::filesystem::file_size(
            ling::paging_restore::seg_file(ram_flush_dir, id), size_ec);
        if (size_ec) {
            std::fprintf(stderr, "ling ram: block size failed id=%s: %s\n",
                         id.c_str(), size_ec.message().c_str());
            return false;
        }
        std::string note_err;
        bool row_new = false;
        if (!ling::kv_store::note_spilled_segment(ram_flush_dir, id, seg_bytes, note_err, &row_new)) {
            std::fprintf(stderr, "ling ram: segment index note failed id=%s: %s\n",
                         id.c_str(), note_err.c_str());
            return false;
        }
        if (!existed && created) created->push_back(id);
        if (row_new && new_rows) new_rows->push_back(id);
        ram_block_bytes -= ram_block_payload_bytes(b);
        b.disk_id = id;
        std::vector<uint8_t>().swap(b.lat);
        std::vector<uint16_t>().swap(b.kpe);
        return true;
    };

    // Phase 2A: materialize a paged snapshot's COLD segments into one contiguous
    // KdaSnapshot, then persist it through the normal KV store.  This is the only
    // path allowed to duplicate MLA; live decode never calls it.
    auto flush_paging_snap = [&](size_t i) -> size_t {
        if (!ram_flush_on || i >= ram_snaps.size()) return 0;
        RamSnap& r = ram_snaps[i];
        if (r.kind != ling::cache::RamSnapKind::kPagedRefs || !r.has_mla || r.paged.refs_held == 0)
            return 0;
        if ((size_t) r.paged.n_tok % ram_seg_tok != 0) return 0;
        const size_t before = ram_snap_bytes(r);
        ling::Model::KdaSnapshot mat;
        std::string err;
        if (!model.paging_materialize_snapshot(r.paged, mat, err)) {
            std::fprintf(stderr, "ling ram: paged cold materialize failed slot=%d n=%zu: %s\n",
                         r.slot, (size_t) r.paged.n_tok, err.c_str());
            return 0;
        }
        refresh_holder_ledger();
        ling::kv_store::Options opt;
        opt.root = ram_flush_dir;
        opt.cap_bytes = (uint64_t) model.opts().restore_dir_max_mb * (1ULL << 20);
        opt.seg_tok = ling::kv_store::segment_tokens_from_env();
        opt.holders = &holder_ledger;
        std::string rid;
        if (!ling::kv_store::save(mat, model.restore_expect(), opt, err, &rid)) {
            std::fprintf(stderr, "ling ram: paged cold checkpoint failed slot=%d n=%zu: %s\n",
                         r.slot, (size_t) r.paged.n_tok, err.c_str());
            return 0;
        }
        ling::Model::KdaSnapshot cat;
        cat.rid = rid;
        cat.tokens = mat.tokens;
        cat.pics = mat.pics;
        cat.rope_delta = mat.rope_delta;
        cat.kv_q8 = mat.kv_q8;
        disk_snaps.push_front(std::move(cat));
        while (disk_snaps.size() > 16) disk_snaps.pop_back();
        const int slot = r.slot;
        const size_t n_tok = (size_t) r.paged.n_tok;
        drop_ram_snap(i, "flush");
        std::fprintf(stderr, "ling ram: paged cold flush slot=%d n=%zu released=%.1f MiB rid=%s\n",
                     slot, n_tok, (double) before / (1024.0 * 1024.0), rid.c_str());
        return before;
    };

    // Write one cold snapshot: flush every referenced block, persist only the
    // checkpoint metadata/KDA, add the catalog entry and drop the RAM snapshot.
    // Returns the number of bytes released (0 on failure).
    auto flush_ram_snap = [&](size_t i) -> size_t {
        if (!ram_flush_on || i >= ram_snaps.size()) return 0;
        RamSnap& r = ram_snaps[i];
        if (r.kind == ling::cache::RamSnapKind::kPagedRefs) return flush_paging_snap(i);
        if (r.kind != ling::cache::RamSnapKind::kContiguousMla) return 0;
        if (!r.has_mla || r.blocks.empty()) return 0;
        // v7: only 16K KDA block boundaries may become disk checkpoints.
        if (r.snap.tokens.size() % ram_seg_tok != 0) return 0;
        const size_t before = ram_snap_bytes(r) + ram_block_bytes;
        const uint32_t n_mla = model.restore_expect().n_mla_layers;
        const size_t n_blocks = (r.snap.tokens.size() + ram_seg_tok - 1) / ram_seg_tok;
        std::vector<std::vector<ling::paging_restore::SegRef>> refs(n_blocks);
        std::vector<std::string> new_segs;
        std::vector<std::string> new_rows;
        auto rollback_new_segs = [&]() {
            for (const auto& id : new_segs) {
                // A spill clears the host payload, so the .seg file is the only
                // copy.  Read it back before dropping the file; a RamBlock with
                // a disk_id pointing at a deleted file would poison every later
                // cold flush and materialize_ram() attempt.
                bool holders = false;
                for (auto& kv : ram_blocks) {
                    RamBlock& b = kv.second;
                    if (b.disk_id != id) continue;
                    holders = true;
                    if (b.lat.empty() && b.kpe.empty()) {
                        std::vector<uint8_t> lat;
                        std::vector<uint16_t> kpe;
                        if (!load_ram_block(b, lat, kpe)) continue;  // keep the file
                        b.lat = std::move(lat);
                        b.kpe = std::move(kpe);
                        ram_block_bytes += ram_block_payload_bytes(b);
                    }
                    b.disk_id.clear();
                }
                // Only drop the file when no RAM block still points at it.  If
                // a holder exists but its file could not be read back, keep
                // the file: deleting it would leave a stale disk_id with no
                // payload and no data to recover from.
                if (!holders) {
                    std::error_code ec;
                    std::filesystem::remove(ling::paging_restore::seg_file(ram_flush_dir, id), ec);
                    std::string ierr;
                    (void) ling::kv_store::forget_spilled_segment(ram_flush_dir, id, ierr);
                }
            }
            // Rows inserted by this spill must be removed regardless of
            // whether a RAM block still holds the payload; otherwise they
            // become unreferenced cap entries until the next GC.
            for (const auto& id : new_rows) {
                std::string ierr;
                (void) ling::kv_store::forget_spilled_segment(ram_flush_dir, id, ierr);
            }
            new_segs.clear();
            new_rows.clear();
        };
        for (const auto& br : r.blocks) {
            if (br.block >= n_blocks || br.layer >= n_mla) { rollback_new_segs(); return 0; }
            auto it = ram_blocks.find(br.id);
            if (it == ram_blocks.end()) { rollback_new_segs(); return 0; }
            if (!spill_ram_block(it->second, &new_segs, &new_rows)) { rollback_new_segs(); return 0; }
            refs[br.block].resize(n_mla);
            refs[br.block][br.layer] = {it->second.disk_id, (int) br.n_tokens};
        }
        for (const auto& block : refs)
            if (block.size() != n_mla) { rollback_new_segs(); return 0; }
        // RAM still holds every spilled block in ram_blocks; the SQLite index
        // cannot see that.  The volatile holder ledger is derived here so
        // eviction treats those files as referenced without pinning them in
        // index.db (which would survive a crash).
        refresh_holder_ledger();
        ling::kv_store::Options opt;
        opt.root = ram_flush_dir;
        opt.cap_bytes = (uint64_t) model.opts().restore_dir_max_mb * (1ULL << 20);
        opt.seg_tok = ram_seg_tok;
        opt.holders = &holder_ledger;
        std::string rid, err;
        if (!ling::kv_store::save_checkpoint_refs(r.snap, refs, model.restore_expect(), opt, err, &rid)) {
            std::fprintf(stderr, "ling ram: cold checkpoint failed slot=%d n=%zu: %s\n",
                         r.slot, r.snap.tokens.size(), err.c_str());
            rollback_new_segs();
            return 0;
        }
        ling::Model::KdaSnapshot cat;
        cat.rid = rid;
        cat.tokens = r.snap.tokens;
        cat.pics = r.snap.pics;
        cat.rope_delta = r.snap.rope_delta;
        cat.kv_q8 = r.snap.kv_q8;
        disk_snaps.push_front(std::move(cat));
        while (disk_snaps.size() > 16) disk_snaps.pop_back();
        // Spilling already cleared every block payload; the delta is the KDA
        // copy plus the block bytes this operation actually released.
        const size_t released = before - ram_block_bytes;
        std::fprintf(stderr, "ling ram: cold flush slot=%d n=%zu released=%.1f MiB rid=%s\n",
                     r.slot, r.snap.tokens.size(), (double) released / (1024.0 * 1024.0), rid.c_str());
        drop_ram_snap(i, "flush");
        return released;
    };

    // `n` is the number of tokens whose KV/KDA has actually been committed (q.pos), which is one
    // less than q.live.size() whenever a sampled token has been pushed but not yet stepped.  Using
    // q.live.size() here would snapshot an uninitialised MLA row and reuse it on the next turn.
    auto push_ram_snap = [&](const std::vector<int>& toks, int slot, bool include_mla, int n,
                             const std::vector<std::pair<int64_t, uint64_t>>& pics,
                             ling::Model::KdaSnapshot* prebuilt = nullptr) {
        if (model.paging_enabled()) {
            // Phase 1: paged snapshots own segment refs, never an MLA copy.
            // KDA-only checkpoints are Phase 3 and stay disabled here.
            if (!ram_snaps_on || !include_mla || slot < 0 || slot >= nseq) return;
            if (n < 8 || n > (int) toks.size() || n >= model.seq_ctx()) {
                if (n > 0)
                    std::fprintf(stderr, "ling ram: skip paged snap slot=%d n=%d live=%zu\n",
                                 slot, n, toks.size());
                return;
            }
            std::vector<int> head(toks.begin(), toks.begin() + n);
            // The legacy share queue may own the same prefix when paged mode is off.
            // Do not pin the same segments twice; the tail snapshot below is new.
            for (const auto& s : share_snaps)
                if (s.tokens == head && s.pics == pics) return;
            ling::Model::PagingPrefixSnap ps;
            std::string perr;
            if (!model.paging_export_prefix(slot, head, pics, ps, perr)) {
                std::fprintf(stderr, "ling ram: paged snap skipped slot=%d n=%d: %s\n",
                             slot, n, perr.empty() ? "no refs" : perr.c_str());
                return;
            }
            RamSnap r;
            r.kind = ling::cache::RamSnapKind::kPagedRefs;
            r.slot = slot;
            r.epoch = slot_epoch[(size_t) slot];
            r.used = ++ram_clock;
            r.has_mla = true;
            r.paged = std::move(ps);
            // Replace only after the export succeeded.
            for (size_t i = 0; i < ram_snaps.size();) {
                if (ram_snaps[i].slot == slot && ram_snaps[i].kind == r.kind &&
                    ram_snaps[i].paged.tokens == head && ram_snaps[i].paged.pics == pics)
                    drop_ram_snap(i, "replace");
                else ++i;
            }
            ram_snaps_bytes += ram_snap_bytes(r);
            ram_paged_refs += r.paged.refs_held;
            std::fprintf(stderr, "ling ram: paged snap slot=%d n=%d refs=%zu/%zu cap=%.1f MiB\n",
                         slot, n, ram_paged_refs, ram_paged_ref_budget,
                         (double) ram_snaps_bytes / (1024.0 * 1024.0));
            ram_snaps.push_back(std::move(r));
            // Under host-byte or refs pressure spill the oldest paged snapshot to disk
            // first; only drop it if the cold flush is unavailable or fails.
            while ((ram_snaps_bytes + ram_block_bytes > ram_snaps_cap_b ||
                    (ram_paged_ref_budget > 0 && ram_paged_refs > ram_paged_ref_budget)) &&
                   !ram_snaps.empty()) {
                size_t oldest = 0;
                for (size_t i = 1; i < ram_snaps.size(); ++i)
                    if (ram_snaps[i].used < ram_snaps[oldest].used) oldest = i;
                if (ram_flush_on && flush_ram_snap(oldest) > 0) continue;
                drop_ram_snap(oldest, "cap");
            }
            return;
        }
        if (!ram_snaps_on || slot < 0 || slot >= nseq) return;
        if (n < 8 || n > (int) toks.size() || n >= model.seq_ctx()) {
            if (ram_snaps_on && n > 0)
                std::fprintf(stderr, "ling ram: skip snap slot=%d n=%d live=%zu\n", slot, n, toks.size());
            return;
        }
        std::vector<int> head(toks.begin(), toks.begin() + n);
        RamSnap r;
        r.kind = include_mla ? ling::cache::RamSnapKind::kContiguousMla
                             : ling::cache::RamSnapKind::kKdaOnly;
        r.slot = slot;
        r.epoch = slot_epoch[(size_t) slot];
        r.used = ++ram_clock;
        r.has_mla = include_mla;
        if (prebuilt != nullptr) {
            // The caller already materialised this exact payload (and may have written it to disk);
            // move it in instead of copying the full MLA state a second time.
            if ((int) prebuilt->tokens.size() < n) {
                std::fprintf(stderr, "ling ram: prebuilt snapshot shorter than %d tokens; skipped\n", n);
                return;
            }
            r.snap = std::move(*prebuilt);
            r.snap.tokens.resize((size_t) n);
            r.snap.pics.erase(std::remove_if(r.snap.pics.begin(), r.snap.pics.end(),
                                             [n](const std::pair<int64_t, uint64_t>& p) {
                                                 return p.first < 0 || p.first >= (int64_t) n;
                                             }),
                              r.snap.pics.end());
        } else {
            model.seq_bind(slot);   // save_kda_snapshot reads this slot's Layer pointers
            try {
                model.save_kda_snapshot(r.snap, head, pics, include_mla);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "ling ram: snapshot skipped: %s\n", e.what());
                return;   // keep the previous snapshot for the same key
            }
        }
        if (include_mla && !store_ram_mla(r)) {
            std::fprintf(stderr, "ling ram: MLA shard split skipped slot=%d n=%d\n", slot, n);
            return;
        }
        // Replace only after a successful save, so a failure never drops a good snapshot.
        for (size_t i = 0; i < ram_snaps.size();) {
            if (ram_snaps[i].slot == slot && ram_snaps[i].snap.tokens == head &&
                ram_snaps[i].snap.pics == pics && ram_snaps[i].has_mla == include_mla)
                drop_ram_snap(i, "replace");
            else ++i;
        }
        ram_snaps_bytes += ram_snap_bytes(r);
        {
            std::fprintf(stderr, "ling ram: snap slot=%d n=%d mla=%d tail:", slot, n, include_mla ? 1 : 0);
            const size_t from = n > 8 ? (size_t) n - 8 : 0;
            for (size_t i = from; i < (size_t) n; ++i) std::fprintf(stderr, " %d", toks[i]);
            std::fprintf(stderr, "\n");
        }
        ram_snaps.push_back(std::move(r));
        if (!include_mla && ram_snap_keep > 0) {
            // Keep only the newest `ram_snap_keep` KDA-only checkpoints of this slot.
            size_t count = 0;
            for (const auto& x : ram_snaps) if (x.slot == slot && !x.has_mla) ++count;
            while (count > (size_t) ram_snap_keep) {
                size_t victim = ram_snaps.size();
                for (size_t i = 0; i < ram_snaps.size(); ++i)
                    if (ram_snaps[i].slot == slot && !ram_snaps[i].has_mla &&
                        (victim == ram_snaps.size() || ram_snaps[i].used < ram_snaps[victim].used))
                        victim = i;
                if (victim == ram_snaps.size()) break;
                drop_ram_snap(victim, "keep");
                --count;
            }
        }
        auto ram_over_cap = [&]() { return ram_snaps_bytes + ram_block_bytes > ram_snaps_cap_b; };
        while (ram_over_cap() && !ram_snaps.empty()) {
            // KDA-only entries are small and have no payload to spill; drop them first.
            size_t victim = ram_snaps.size();
            for (size_t i = 0; i < ram_snaps.size(); ++i) {
                if (ram_snaps[i].has_mla) continue;
                if (victim == ram_snaps.size() || ram_snaps[i].used < ram_snaps[victim].used) victim = i;
            }
            if (victim != ram_snaps.size()) {
                drop_ram_snap(victim, "cap");
                continue;
            }
            if (ram_flush_on) {
                // One trigger releases a slice of the cache (20% by default), so a
                // short burst of decode does not repeatedly stop to spill.
                // At least one cold snapshot (and therefore at least one block)
                // per trigger, even when 1% of the cap is smaller than a block.
                const size_t target = std::max<size_t>(
                    1, (size_t) ((uint64_t) ram_snaps_cap_b * (uint64_t) ram_flush_pct / 100u));
                size_t flushed = 0;
                while (ram_over_cap() && flushed < target && !ram_snaps.empty()) {
                    size_t cold = 0;
                    for (size_t i = 1; i < ram_snaps.size(); ++i)
                        if (ram_snaps[i].has_mla && ram_snaps[i].used < ram_snaps[cold].used) cold = i;
                    if (!ram_snaps[cold].has_mla) break;
                    const size_t freed = flush_ram_snap(cold);
                    if (freed == 0) break;
                    flushed += freed;
                }
                if (!ram_over_cap()) break;
            }
            // No disk root, flush disabled, or the spill failed: fall back to LRU drop.
            size_t oldest = 0;
            for (size_t i = 1; i < ram_snaps.size(); ++i)
                if (ram_snaps[i].used < ram_snaps[oldest].used) oldest = i;
            drop_ram_snap(oldest, "lru");
        }
    };



    auto sample = [&](Req& q) -> int {
        const float* lg = q.logits;
        if (q.r.temperature <= 0.0f && !has_penalties(q.r)) return model.argmax_logits(lg);
        cudaSetDevice(model.output_dev());
        if (q.hlog.size() != (size_t) c.vocab) q.hlog.resize((size_t) c.vocab);
        cudaMemcpyAsync(q.hlog.data(), lg, (size_t) c.vocab * sizeof(float), cudaMemcpyDeviceToHost,
                        model.output_stream());
        cudaStreamSynchronize(model.output_stream());
        const auto dist = build_target_dist(q.hlog.data(), c.vocab, q.r, q.live);
        return draw_from_dist(dist, q.rng);
    };

    auto capture_logits = [&](Req& q, const float* lg) {
        if (!q.dlog) cudaMalloc(&q.dlog, (size_t) c.vocab * sizeof(float));
        cudaMemcpyAsync(q.dlog, lg, (size_t) c.vocab * sizeof(float), cudaMemcpyDeviceToDevice,
                        model.output_stream());
        q.logits = q.dlog;   // no sync: the copy and the next sample's argmax drain on the same stream
    };

    ling::TierStats multi_stat0 = safe_stats();
    bool have_multi_stat0 = stats_ok_now;
    // finish_req() runs inside the per-slot loop, before the single step_finish() drains the GPU streams.
    // Expert-tier counters are only visible after that drain, so queue the DONE figures here and emit the
    // line after step_finish() with its final hits/lookups.  The snapshot/slot release still happen now.
    struct PendingDone {
        int rid, produced, round_produced;
        size_t prompt_tokens;
        double prompt_ms, decode_ms;
        std::string why;
        unsigned long long d_acc, d_off, reused, hit0, look0;
    };
    std::vector<PendingDone> pending_dones;
    auto flush_pending_dones = [&](size_t total_tokens) {
        if (pending_dones.empty()) return;
        const ling::TierStats st = safe_stats();
        // Per-request counters are still zero here; the round's global delta is authoritative.  Split it
        // by the tokens each finished request produced so hits/lookups stay proportional and are not
        // counted twice.  The aggregate STAT below uses the same baseline before advancing it.
        const bool have_delta = stats_ok_now && have_multi_stat0 && total_tokens > 0 &&
                                st.picks >= multi_stat0.picks && st.vram_hits >= multi_stat0.vram_hits;
        const unsigned long long dp = have_delta ? st.picks - multi_stat0.picks : 0;
        const unsigned long long dh = have_delta ? st.vram_hits - multi_stat0.vram_hits : 0;
        for (const auto& p : pending_dones) {
            const unsigned long long lookups = have_delta ? dp * (unsigned long long) p.round_produced / total_tokens : 0;
            const unsigned long long hits = have_delta ? dh * (unsigned long long) p.round_produced / total_tokens : 0;
            std::printf("DONE %d %d %zu %.1f %.1f %s %llu %llu %zu %llu %llu\n", p.rid, p.produced,
                        p.prompt_tokens, p.prompt_ms, p.decode_ms, p.why.c_str(), p.d_acc, p.d_off, p.reused,
                        hits, lookups);
        }
        std::fflush(stdout);
        pending_dones.clear();
    };

    auto finish_req = [&](Req& q, const char* why) {
        if (g_dbg_vis) std::fprintf(stderr, "[dbg] finish rid=%d why=%s produced=%d\n", q.rid, why, q.produced);
        pending_dones.push_back({q.rid, q.produced, q.round_produced, q.r.ids.size(), q.prompt_ms, now_ms() - q.t1,
                                 why, q.d_acc, q.d_off, q.reused, q.hit0, q.look0});
        // (Sharing snapshot is captured at prefill completion, where KDA sits exactly at the
        // prompt end.  Do NOT capture here: after decode the KDA has advanced past the prompt.)
        // Tail RAM snapshot (RAM only): q.live now includes the generated tokens and the KDA has
        // advanced with them, so this resumes decode from the end instead of re-reading the prompt.
        push_ram_snap(q.live, q.slot, /*include_mla=*/true, q.pos, q.pic_sig);
        model.paging_release_session(q.slot);   // reset() never drops segment refs
        // KV rotation: write back this session's HOT KV and free its HOT slot for another conversation.
        if (model.paging_rotate_enabled()) {
            model.paging_rotate_release(q.slot);
            kv_rotate_promotion_needed = true;   // promote a COLD session at the next safe boundary
        }

        busy[(size_t) q.slot] = 0;
        reqs[(size_t) q.slot].reset();
    };

    auto admit = [&](ServeReq r) {
        if ((int) r.ids.size() >= model.seq_ctx()) {
            std::printf("ERR %d prompt length %zu exceeds per-conversation context %d\n", r.rid, r.ids.size(),
                        model.seq_ctx());
            std::printf("DONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.rid, r.ids.size());
            std::fflush(stdout);
            return;
        }
        int slot = -1;
        for (int s = 0; s < nseq; ++s) if (!busy[(size_t) s]) { slot = s; break; }
        if (g_dbg_vis) std::fprintf(stderr, "[dbg] admit rid=%d ids=%zu file=%s slot=%d\n", r.rid, r.ids.size(), r.file.empty()?"-":r.file.c_str(), slot);
        if (slot < 0) { waiting.push_back(std::move(r)); return; }
        auto q = std::make_unique<Req>();
        q->rid = r.rid;
        q->slot = slot;
        q->r = std::move(r);
        q->rng.seed(q->r.seed ? q->r.seed : (0x9E3779B97F4A7C15ull * ++counter));
        const ling::TierStats admit_st = safe_stats();
        q->hit0 = admit_st.vram_hits;
        q->look0 = admit_st.picks;
        // Refresh the volatile holder ledger before any restore/materialize can
        // expire a disk block; the RAM state may have changed since the last flush.
        refresh_holder_ledger();

        q->max_new = std::min(q->r.max_new > 0 ? q->r.max_new : model.seq_ctx(),
                              std::max(0, model.seq_ctx() - (int) q->r.ids.size() - 1));
        // Read GENI pictures before the reuse decisions: their (start, hash) signature decides whether a
        // snapshot can be served.  Encoding itself still happens after the restore paths (they clear images_).
        if (!q->r.file.empty()) {
            std::string verr;
            if (!read_mmi1_file(q->r.file, q->pics, verr, /*restrict_temp=*/true)) {
                std::printf("ERR %d %s\n", q->rid, verr.c_str());
                std::printf("DONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", q->rid, q->r.ids.size());
                std::fflush(stdout);
                busy[(size_t) slot] = 0;
                return;
            }
            q->pic_sig.reserve(q->pics.size());
            for (const auto& pp : q->pics) q->pic_sig.push_back({pp.start, pp.hash});
            if (g_dbg_vis) {
                std::fprintf(stderr, "[dbg] admit prompt n=%zu head=", q->r.ids.size());
                for (size_t i = 0; i < q->r.ids.size() && i < 12; ++i) std::fprintf(stderr, " %d", q->r.ids[i]);
                std::fprintf(stderr, " tail=");
                for (size_t i = q->r.ids.size() > 8 ? q->r.ids.size() - 8 : 0; i < q->r.ids.size(); ++i)
                    std::fprintf(stderr, " %d", q->r.ids[i]);
                std::fprintf(stderr, " pics=");
                for (const auto& pp : q->pic_sig) std::fprintf(stderr, " (%lld,%llx)", (long long) pp.first,
                                                              (unsigned long long) pp.second);
                std::fprintf(stderr, "\n");
            }
            const ling::VisionGeo* vg = model.vision();
            if (vg == nullptr) {
                std::printf("ERR %d vision tower not loaded (pass --mmproj PATH)\n", q->rid);
                std::printf("DONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", q->rid, q->r.ids.size());
                std::fflush(stdout);
                busy[(size_t) slot] = 0;
                return;
            }
            for (const auto& pp : q->pics) {
                const int nt = vg->tokens(pp.width, pp.height);
                if (pp.start < 0 || nt <= 0 || pp.start + nt > (int64_t) q->r.ids.size()) {
                    std::printf("ERR %d picture start=%lld tokens=%d out of prompt (%zu)\n", q->rid,
                                (long long) pp.start, nt, q->r.ids.size());
                    std::printf("DONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", q->rid, q->r.ids.size());
                    std::fflush(stdout);
                    busy[(size_t) slot] = 0;
                    return;
                }
                q->pic_spans.push_back({pp.start, pp.start + nt});
            }
            std::sort(q->pic_spans.begin(), q->pic_spans.end());
        }
        if (g_dbg_vis) std::fprintf(stderr, "[dbg] admit pict ok n=%zu reused=%zu\n", q->pic_sig.size(), q->reused);
        // MTP multi: request opts in with spec>=0 (server sends spec=1 for drafting).  Penalties/repetition
        // need the full target distribution, which spec verify can't produce cheaply -- fall back to plain.
        // temperature > 0 is supported: verify samples each window row and accepts a draft when the
        // sample equals it, so every emitted token is still a target sample (unbiased).
        // spec: -2 = not sent (inherit), -1 = spec=1 (auto-enable), 0 = explicit off, >0 = fixed K.
        // The server does not send spec for ling by default, so -2 must still enable MTP when opted in.
        if (mtp_multi_on && q->r.spec != 0 &&
            q->r.pen_repeat == 1.0f && q->r.pen_freq == 0.0f && q->r.pen_present == 0.0f) {
            q->mtp_on = true;
            q->want_k = q->r.spec > 0 ? std::min(q->r.spec, ling::Model::kMaxWin - 1)
                                      : (default_spec_k > 0 ? std::min(default_spec_k, ling::Model::kMaxWin - 1) : 2);
        }
        model.touch_restore_usage(q->r.ids);
        q->t0 = now_ms();
        busy[(size_t) slot] = 1;
        model.seq_bind(slot);
        // Slot recycling: reset() does NOT drop segment refs, so do it explicitly or the
        // segment pool leaks a reference on every admitted request.  Re-arming can fail when the
        // pool is exhausted: reject the request instead of running with unmapped (-1) segments,
        // which would let writes land on other sessions' physical rows (silent KV corruption).
        if (!model.paging_release_session(slot)) {
            std::printf("ERR %d KV paging segment pool exhausted while arming slot %d; raise MAYA_LING_PAGING_SEGS\n",
                        q->rid, slot);
            std::printf("DONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", q->rid, q->r.ids.size());
            std::fflush(stdout);
            busy[(size_t) slot] = 0;
            return;
        }
        const ling::Model::PagingPrefixSnap* best = nullptr;
        int best_len = 0;
        size_t best_ram_idx = ram_snaps.size();
        bool best_from_ram = false;
        if (model.paging_enabled()) {
            // Phase 2B: paged RAM snapshots are the unified live prefix cache.
            // share_snaps is legacy/disk-promote only; the longer entry wins.
            for (size_t i = 0; i < ram_snaps.size(); ++i) {
                const RamSnap& r = ram_snaps[i];
                if (r.kind != ling::cache::RamSnapKind::kPagedRefs) continue;
                const size_t n = (size_t) r.paged.n_tok;
                if (n > (size_t) best_len && n < q->r.ids.size() &&
                    std::equal(r.paged.tokens.begin(), r.paged.tokens.end(), q->r.ids.begin()) &&
                    pics_match_prefix(r.paged.pics, q->pic_sig, n)) {
                    best_len = (int) n;
                    best = &r.paged;
                    best_ram_idx = i;
                    best_from_ram = true;
                }
            }
            // Longest cached snapshot whose token sequence is a strict prefix of this prompt.
            // Live decode slots are never KDA sources (their recurrent state has advanced).
            for (const auto& sp : share_snaps) {
                if (g_dbg_vis) {
                    const bool tok_eq = sp.n_tok < (int) q->r.ids.size() &&
                        std::equal(sp.tokens.begin(), sp.tokens.end(), q->r.ids.begin());
                    size_t mm = 0;
                    while (mm < (size_t) sp.n_tok && mm < q->r.ids.size() &&
                           sp.tokens[mm] == q->r.ids[mm]) ++mm;
                    std::fprintf(stderr, "[dbg] share cand n=%d tok_eq=%d pics=(%zu/%zu) pmatch=%d "
                                         "mismatch=%zu snap=%d req=%d\n",
                                 sp.n_tok, tok_eq ? 1 : 0, sp.pics.size(), q->pic_sig.size(),
                                 (int) pics_match_prefix(sp.pics, q->pic_sig, (size_t) sp.n_tok), mm,
                                 mm < (size_t) sp.n_tok ? sp.tokens[mm] : -1,
                                 mm < q->r.ids.size() ? q->r.ids[mm] : -1);
                }
                if (sp.n_tok > best_len && sp.n_tok < (int) q->r.ids.size() &&
                    std::equal(sp.tokens.begin(), sp.tokens.end(), q->r.ids.begin()) &&
                    pics_match_prefix(sp.pics, q->pic_sig, (size_t) sp.n_tok)) {
                    best_len = sp.n_tok; best = &sp;
                    best_from_ram = false;
                    best_ram_idx = ram_snaps.size();
                }
            }
        }
        bool arena_rewritten = false;      // a disk snapshot rewrote this slot's KDA/MLA arena
        // Paging: a lazy catalog entry is materialized and promoted only when
        // admit() actually selects it.  In Phase 2B it is adopted into ram_snaps.
        if (model.paging_enabled() && !disk_snaps.empty()) {
            size_t best_cat_len = best_len;
            int best_cat = -1;
            for (size_t i = 0; i < disk_snaps.size(); ++i) {
                const auto& ds = disk_snaps[i];
                const size_t n = ds.tokens.size();
                if (n > best_cat_len && n < q->r.ids.size() &&
                    std::equal(ds.tokens.begin(), ds.tokens.end(), q->r.ids.begin()) &&
                    pics_match_prefix(ds.pics, q->pic_sig, n)) {
                    best_cat_len = n;
                    best_cat = (int) i;
                }
            }
            if (best_cat >= 0) {
                ling::Model::KdaSnapshot mat;
                std::string merr;
                if (model.materialize_restore(disk_snaps[(size_t) best_cat], mat, merr,
                                              &holder_ledger)) {
                    ling::Model::PagingPrefixSnap ps;
                    std::string perr;
                    if (model.paging_promote_prefix(mat, ps, perr) && ps.refs_held > 0) {
                        if (ram_snaps_on) {
                            // Phase 2B: the unified paged queue also owns disk-promoted prefixes.
                            RamSnap r;
                            r.kind = ling::cache::RamSnapKind::kPagedRefs;
                            r.slot = slot;
                            r.epoch = slot_epoch[(size_t) slot];
                            r.used = ++ram_clock;
                            r.has_mla = true;
                            r.paged = std::move(ps);
                            ram_snaps_bytes += ram_snap_bytes(r);
                            ram_paged_refs += r.paged.refs_held;
                            ram_snaps.push_back(std::move(r));
                            best = &ram_snaps.back().paged;
                            best_len = (int) best_cat_len;
                            best_from_ram = true;
                            best_ram_idx = ram_snaps.size() - 1;
                        } else {
                            if ((int) share_snaps.size() >= max_share_snaps) {
                                model.paging_release_prefix(share_snaps.front());
                                share_snaps.pop_front();
                            }
                            share_snaps.push_back(std::move(ps));
                            best = &share_snaps.back();
                            best_len = (int) best_cat_len;
                            best_from_ram = false;
                            best_ram_idx = ram_snaps.size();
                        }
                    } else if (!perr.empty()) {
                        std::fprintf(stderr, "ling restore: lazy promote skipped: %s\n", perr.c_str());
                    }
                } else {
                    std::fprintf(stderr, "ling restore: catalog materialize skipped: %s\n", merr.c_str());
                    disk_snaps.erase(disk_snaps.begin() + best_cat);
                }
            }
        }
        // A lazy disk catalog entry has tokens/pictures/block refs only; read its
        // KDA + blocks now and verify every block checksum while reading.
        auto restore_disk_catalog = [&](const ling::Model::KdaSnapshot& cat, size_t len) -> bool {
            ling::Model::KdaSnapshot mat;
            std::string merr;
            if (!model.materialize_restore(cat, mat, merr, &holder_ledger)) {
                std::fprintf(stderr, "ling restore: materialize skipped: %s\n", merr.c_str());
                return false;
            }
            try {
                model.restore_kda_snapshot(mat);
                arena_rewritten = true;
                q->reused = len;
                std::fprintf(stderr, "ling restore: multi restored slot=%d reused=%zu\n", slot, len);
                return true;
            } catch (const std::exception& e) {
                model.reset();
                std::fprintf(stderr, "ling restore: multi restore skipped: %s\n", e.what());
                return false;
            }
        };
        model.reset();                    // clear KDA/pf_counts BEFORE restoring the shared KDA
        // Picture requests may reuse a snapshot as long as the (start, hash) signatures agree; the
        // image embeddings are re-applied to the suffix prefill (restore paths clear images_).
        if (best != nullptr) {
            int reused = 0;
            if (best_from_ram && best_ram_idx < ram_snaps.size()) {
                const RamSnap& hit = ram_snaps[best_ram_idx];
                const uint64_t old_used = hit.used;
                ram_snaps[best_ram_idx].used = ++ram_clock;
                if (ling::cache::cache_dbg_enabled()) {
                    const size_t hit_n = hit.kind == ling::cache::RamSnapKind::kPagedRefs
                                             ? (size_t) hit.paged.n_tok
                                             : hit.snap.tokens.size();
                    std::fprintf(stderr,
                                 "ling dbg ram: touch slot=%d n=%zu used_old=%llu used_new=%llu kind=%s\n",
                                 hit.slot, hit_n, (unsigned long long) old_used,
                                 (unsigned long long) ram_snaps[best_ram_idx].used,
                                 ling::cache::ram_snap_kind_name(hit.kind));
                }
            }
            bool imported = false;
            try {
                imported = model.paging_import_prefix(slot, *best, &reused);
            } catch (const std::exception& e) {
                // A paged snapshot with a mismatched KV format / layer size can throw while
                // restoring KDA.  Treat it like the non-paging RAM path: invalidate the lineage
                // and restart prefill from 0 instead of letting it reach main() and kill the engine.
                slot_epoch[(size_t) slot] = ++next_epoch;
                model.reset();
                std::fprintf(stderr, "ling ram: paged restore skipped: %s\n", e.what());
            }
            if (imported) {
                q->reused = (size_t) reused;
                // Import rewired this slot's page table/KDA; any same-slot weak
                // checkpoint from the previous lineage is no longer zero-copy safe.
                slot_epoch[(size_t) slot] = ++next_epoch;
                if (best_from_ram)
                    std::fprintf(stderr, "ling ram: paged restore slot=%d reused=%d\n", slot, reused);
            }
        } else if (!model.paging_enabled()) {
            // Non-paging: choose the longest strict prefix across RAM and disk.
            // Ties prefer RAM (zero-copy / no disk read).  A disk restore rewrites
            // this slot's arena, so only a strictly longer disk prefix wins.
            size_t best_ram_idx = ram_snaps.size();
            size_t best_ram_len = 0;
            if (ram_snaps_on) {
                for (size_t i = 0; i < ram_snaps.size(); ++i) {
                    const RamSnap& r = ram_snaps[i];
                    const size_t n = r.snap.tokens.size();
                    if (n > best_ram_len && n < q->r.ids.size() &&
                        std::equal(r.snap.tokens.begin(), r.snap.tokens.end(), q->r.ids.begin()) &&
                        pics_match_prefix(r.snap.pics, q->pic_sig, n) &&
                        ((r.slot == slot && r.epoch == slot_epoch[(size_t) slot]) || r.has_mla)) {
                        best_ram_len = n;
                        best_ram_idx = i;
                    }
                }
                std::fprintf(stderr, "ling ram: match slot=%d prompt=%zu best=%zu entries=%zu\n",
                             slot, q->r.ids.size(), best_ram_len, ram_snaps.size());
            }
            size_t best_ds_idx = disk_snaps.size();
            size_t best_ds_len = 0;
            for (size_t i = 0; i < disk_snaps.size(); ++i) {
                const auto& ds = disk_snaps[i];
                const size_t n = ds.tokens.size();
                if (n > best_ds_len && n < q->r.ids.size() &&
                    std::equal(ds.tokens.begin(), ds.tokens.end(), q->r.ids.begin()) &&
                    pics_match_prefix(ds.pics, q->pic_sig, n)) {
                    best_ds_len = n;
                    best_ds_idx = i;
                }
            }
            const bool use_ram = best_ram_len > 0 &&
                                 (best_ds_len == 0 || best_ram_len >= best_ds_len);
            if (use_ram) {
                const RamSnap& r = ram_snaps[best_ram_idx];
                const bool zero_copy = r.slot == slot && r.epoch == slot_epoch[(size_t) slot];
                const uint64_t old_used = r.used;
                ram_snaps[best_ram_idx].used = ++ram_clock;   // refresh on use (LRU-ish)
                if (ling::cache::cache_dbg_enabled()) {
                    std::fprintf(stderr,
                                 "ling dbg ram: touch slot=%d n=%zu used_old=%llu used_new=%llu kind=%s\n",
                                 r.slot, r.snap.tokens.size(), (unsigned long long) old_used,
                                 (unsigned long long) r.used,
                                 ling::cache::ram_snap_kind_name(r.kind));
                }
                try {
                    if (zero_copy) {
                        // The arena is append-only and untouched: restore the KDA only, zero-copy.
                        model.restore_kda_snapshot(r.snap, /*kda_only=*/true);
                        // The prefill will overwrite rows [n, ...): any same-lineage snapshot that
                        // extends past n would zero-copy stale MLA rows on a later turn.
                        for (size_t i = 0; i < ram_snaps.size();) {
                            if (ram_snaps[i].slot == slot &&
                                ram_snaps[i].epoch == slot_epoch[(size_t) slot] &&
                                ram_snaps[i].snap.tokens.size() > best_ram_len)
                                drop_ram_snap(i, "prune");
                            else ++i;
                        }
                    } else {
                        ling::Model::KdaSnapshot mat;
                        if (!materialize_ram(r, mat))
                            throw std::runtime_error("RAM shard materialize failed");
                        model.restore_kda_snapshot(mat, /*kda_only=*/false);
                        // A foreign snapshot rewrote this slot's arena: invalidate the old lineage.
                        slot_epoch[(size_t) slot] = ++next_epoch;
                    }
                    q->reused = best_ram_len;
                    std::fprintf(stderr, "ling ram: restored slot=%d reused=%zu (%s)\n",
                                 slot, best_ram_len, zero_copy ? "zero-copy" : "mla-copy");
                } catch (const std::exception& e) {
                    // The arena may be partially written: make sure no stale snapshot is zero-copied.
                    slot_epoch[(size_t) slot] = ++next_epoch;
                    model.reset();   // drop the partially restored KDA; prefill restarts from 0
                    std::fprintf(stderr, "ling ram: restore skipped: %s\n", e.what());
                }
            } else if (best_ds_idx < disk_snaps.size()) {
                // Plain (non-paging) multi-serve: restore the best matching disk snapshot into this
                // slot.  seq_bind(slot) already routed this conversation's KDA/MLA buffers into Layer,
                // so restore_kda_snapshot writes into the right session.
                if (!restore_disk_catalog(disk_snaps[best_ds_idx], best_ds_len))
                    disk_snaps.erase(disk_snaps.begin() + (std::ptrdiff_t) best_ds_idx);
            }
        }
        // From-scratch requests and any disk restore rewrite the arena; old same-slot checkpoints
        // must never be zero-copied against it afterwards.
        if (q->reused == 0 || arena_rewritten) slot_epoch[(size_t) slot] = ++next_epoch;
        // Multi-session GENI: encode the picture file AFTER every restore path (they clear
        // images_) and before prefill.  seq_bind() swapped images_ for this slot, so this becomes
        // the conversation's own image list.
        if (!q->r.file.empty()) {
            try {
                std::string verr;
                std::vector<ling::Model::Image> mimgs;
                for (const auto& q2 : q->pics) {
                    ling::Model::Image im;
                    im.start = q2.start; im.width = q2.width; im.height = q2.height;
                    if (!model.encode_image(q2.rgb.data(), q2.width, q2.height, im.rows, verr, q2.hash))
                        throw std::runtime_error(verr);
                    mimgs.push_back(std::move(im));
                }
                q->pics.clear();
                model.set_images(std::move(mimgs));
            } catch (const std::exception& e) {
                std::printf("ERR %d %s\nDONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n",
                            q->rid, e.what(), q->rid, q->r.ids.size());
                std::fflush(stdout);
                busy[(size_t) slot] = 0;
                return;
            }
        }
        // KV rotation placement happens AFTER prefill: rotate_in needs the segment map, which is
        // only populated once store_page has run during prefill.  See the phase==0 branch below.
        q->pos = (int) q->reused;
        if (g_dbg_vis) std::fprintf(stderr, "[dbg] admit done slot=%d reused=%zu phase=%d\n", slot, q->reused, q->phase);
        reqs[(size_t) slot] = std::move(q);
    };

    auto drain_waiting = [&]() {
        while (!waiting.empty()) {
            int slot = -1;
            for (int s = 0; s < nseq; ++s) if (!busy[(size_t) s]) { slot = s; break; }
            if (slot < 0) break;
            ServeReq r = std::move(waiting.front());
            waiting.pop_front();
            admit(std::move(r));
        }
    };

    auto handle_line = [&](const std::string& line) {
        if (line == "QUIT") { quit = true; return; }
        if (line.rfind("STOP ", 0) == 0 || line.rfind("PAUSE ", 0) == 0) {
            const bool pause_it = line.rfind("PAUSE ", 0) == 0;
            const int rid = std::atoi(line.c_str() + (pause_it ? 6 : 5));
            for (auto& q : reqs)
                if (q && q->rid == rid) { if (pause_it) q->pause = true; else q->cancel = true; }
            return;
        }
        if (line.rfind("GEN ", 0) == 0 || line.rfind("GENI ", 0) == 0) {
            ServeReq r;
            if (g_dbg_vis) std::fprintf(stderr, "[dbg] GEN line len=%zu head=%.60s\n", line.size(), line.c_str());
            if (!parse_serve_gen(line, r) || (line.rfind("GENI ", 0) == 0 && r.file.empty())) {
                std::printf("ERR bad GEN syntax\n");
                std::fflush(stdout);
                return;
            }
            admit(std::move(r));
        }
    };

    // Engine-wide STAT: the server consumes STAT centrally (no rid), so emit one aggregate line
    // per decode round instead of three interleaved per-conversation lines.
    unsigned long long multi_dacc = 0, multi_doff = 0, multi_drounds = 0;
    unsigned long long multi_dacc0 = 0, multi_doff0 = 0, multi_drounds0 = 0;

    while (!quit && !g_sig_quit.load()) {
        size_t round_tokens = 0;   // tokens produced by all conversations in this round
        for (auto& rq : reqs) if (rq) rq->round_produced = 0;
        const double round_t0 = now_ms();
        std::string line;
        bool got = false;
        while (in.try_next(line)) { got = true; handle_line(line); }
        if (quit) break;
        drain_waiting();
        // KV rotation: previous round's step_finish() has drained all in-flight kernels, so this is a
        // safe boundary to move a COLD conversation's KV into a freshly freed HOT slot.  admit() on an
        // already-HOT session is a no-op; on COLD sessions it promotes all-or-nothing (HOT-full -> stays COLD).
        if (kv_rotate_promotion_needed && model.paging_rotate_enabled()) {
            kv_rotate_promotion_needed = false;
            for (int s = 0; s < nseq; ++s) {
                if (!busy[(size_t) s] || !reqs[(size_t) s]) continue;
                model.paging_rotate_admit(s);
            }
        }
        bool any = false;
        for (char b : busy) if (b) { any = true; break; }
        if (!any && !got) {
            if (in.next(line)) handle_line(line);
            continue;
        }
        // Phase A: advance every live conversation by one token.  step_issue() only launches kernels;
        // with a layer split the first card can start conversation B while the last card is still on A.
        // All of this round's kernels stay queued across the two cards' streams until the single
        // step_finish() below drains them together.
        bool issued_any = false;
        for (int s = 0; s < nseq; ++s) {
            if (!busy[(size_t) s]) continue;
            Req& q = *reqs[(size_t) s];
            if (q.phase == 2) continue;
            model.seq_bind(s);
            try {
            if (q.phase == 1 && ram_snap_every > 0 &&
                (int) q.live.size() - q.last_ram_snap >= ram_snap_every) {
                push_ram_snap(q.live, q.slot, /*include_mla=*/false, q.pos, q.pic_sig);
                q.last_ram_snap = (int) q.live.size();
            }
            if (q.phase == 0) {
                const double t0 = now_ms();
                // Only the suffix after the shared prefix needs a prefill; pos0 = reused so
                // attention still reads the shared KV through the imported page table.
                const int p0 = (int) q.reused;
                const int pn = (int) q.r.ids.size() - p0;
                const float* lg = nullptr;
                bool saved_cut_ram = false;
                try {
                    // Restore points from the server (shared/tail/marks): prefill in segments and keep a
                    // snapshot at each cut.  The prompt end carries the assistant header, which the next
                    // turn replaces with the assistant reply, so a prompt-end snapshot is not reusable.
                    std::vector<size_t> cuts;
                    auto add_cut = [&](size_t cpos) {
                        for (const auto& sp : q.pic_spans)
                            if ((int64_t) cpos > sp.first && (int64_t) cpos < sp.second)
                                cpos = (size_t) sp.second;   // never cut inside a picture
                        if (cpos > (size_t) p0 && cpos < q.r.ids.size()) cuts.push_back(cpos);
                    };
                    // KDA v7: one KDA block per 16K MLA segment boundary.  These
                    // are the only snapshots eligible for disk cold flush.
                    for (size_t b = ((size_t) p0 + ram_seg_tok - 1) / ram_seg_tok * ram_seg_tok;
                         b < q.r.ids.size(); b += ram_seg_tok) add_cut(b);
                    add_cut(q.r.shared_mark);
                    add_cut(q.r.tail_mark);
                    for (size_t mk : q.r.marks) add_cut(mk);
                    std::sort(cuts.begin(), cuts.end());
                    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
                    if (!cuts.empty()) {
                        cuts.push_back(q.r.ids.size());
                        size_t cur = (size_t) p0;
                        for (size_t seg_end : cuts) {
                            if (seg_end <= cur) continue;
                            lg = model.prefill(q.r.ids.data() + cur, (int) (seg_end - cur), (int) cur,
                                               nullptr, nullptr, nullptr);
                            cur = seg_end;
                            if (seg_end < q.r.ids.size()) {
                                std::vector<int> pref(q.r.ids.begin(), q.r.ids.begin() + (std::ptrdiff_t) seg_end);
                                std::vector<std::pair<int64_t, uint64_t>> ppics;
                                for (const auto& pic : q.pic_sig)
                                    if ((size_t) pic.first < seg_end) ppics.push_back(pic);
                                const bool kda_boundary = (seg_end % ram_seg_tok == 0);
                                if (ram_snaps_on && model.paging_enabled()) {
                                    push_ram_snap(pref, q.slot, /*include_mla=*/true, (int) seg_end, ppics);
                                } else {
                                    push_share_snap(pref, q.slot, ppics);
                                    if (ram_snaps_on && !model.paging_enabled() &&
                                        (kda_boundary || !q.pic_sig.empty() || ram_snap_prompt_max > 0)) {
                                        push_ram_snap(pref, q.slot, /*include_mla=*/true, (int) seg_end, ppics);
                                        saved_cut_ram = true;
                                    }
                                }
                            }
                        }
                    } else {
                        lg = model.prefill(q.r.ids.data() + p0, pn, p0, nullptr, nullptr, nullptr);
                    }
                } catch (const ling::GpuFaultError& e) {
                    // A GPU fault leaves the device state unknown: end the engine like the
                    // single-session path does instead of serving more requests on it.
                    std::printf("ERR prefill failed: %s\nDONE %d 0 %zu %.1f 0.0 cancel 0 0 0 0 0\n",
                                e.what(), q.rid, q.r.ids.size(), now_ms() - t0);
                    std::fflush(stdout);
                    flush_pending_dones(round_tokens);
                    return 3;
                } catch (const std::exception& e) {
                    // Per-request failure (typically the KV segment pool running out on CoW): answer
                    // this request with an error and free its slot instead of taking the engine down.
                    std::printf("ERR prefill failed: %s\nDONE %d 0 %zu %.1f 0.0 cancel 0 0 0 0 0\n",
                                e.what(), q.rid, q.r.ids.size(), now_ms() - t0);
                    std::fflush(stdout);
                    model.paging_release_session(s);
                    model.reset();
                    busy[(size_t) s] = false;
                    reqs[(size_t) s].reset();
                    issued_any = true;   // let this round's step_finish() drain / clear any queued kernels
                    continue;
                }
                if (g_dbg_vis) std::fprintf(stderr, "[dbg] prefill returned rid=%d lg=%p\n", q.rid, (const void*)lg);
                q.prompt_ms = now_ms() - t0;
                q.t1 = now_ms();
                // 6th field = reused prefix length; tok/s counts only newly prefilled tokens.
                std::printf("PP %d %zu %zu %.1f %.1f %zu\n", q.rid, q.r.ids.size(), q.r.ids.size(), q.prompt_ms,
                            q.prompt_ms > 0.0 ? 1000.0 * (double) pn / q.prompt_ms : 0.0, q.reused);
                std::fflush(stdout);
                if (lg == nullptr) { finish_req(q, "cancel"); continue; }
                capture_logits(q, lg);
                q.pos = (int) q.r.ids.size();
                q.live = q.r.ids;
                q.last_ram_snap = (int) q.live.size();
                q.phase = 1;
                if (ram_snaps_on && model.paging_enabled())
                    push_ram_snap(q.live, q.slot, /*include_mla=*/true, q.pos, q.pic_sig);
                else
                    push_share_snap(q.live, q.slot, q.pic_sig);   // KDA sits exactly at the prompt end (COLD canonical)
                // Persist a disk restore point at the exact prompt boundary (KDA not advanced yet).
                ling::Model::KdaSnapshot dsp;
                bool have_dsp = false;
                const size_t prompt_seg_tok = ling::kv_store::segment_tokens_from_env();
                if (!rdir_multi.empty() && q.live.size() >= 8 &&
                    q.live.size() % prompt_seg_tok == 0) {
                    model.save_kda_snapshot(dsp, q.live, q.pic_sig, /*include_mla=*/true);
                    have_dsp = true;
                    // Snapshots taken during prefill may be new since admit's
                    // refresh; rebuild the ledger before this write can evict.
                    refresh_holder_ledger();
                    std::string dserr;
                    if (!model.save_restore_disk(dsp, rdir_multi, dserr, &holder_ledger) && !dserr.empty())
                        std::fprintf(stderr, "ling restore: multi save skipped: %s\n", dserr.c_str());
                }
                // Prompt-boundary RAM checkpoint for picture turns: the next turn shares the prompt
                // prefix even when its continuation differs from this turn's generated tokens.
                // Text turns keep the old (cheaper) behaviour; at 1M a full MLA copy is ~3 GiB.
                if (!saved_cut_ram && (!q.pic_sig.empty() || (ram_snap_prompt_max > 0 && q.pos <= ram_snap_prompt_max)))
                    push_ram_snap(q.live, q.slot, /*include_mla=*/true, q.pos, q.pic_sig,
                                  have_dsp ? &dsp : nullptr);
                // KV rotation: prefill just populated this session's segment map (possibly imported
                // from a shared prefix).  Now move its MLA KV into a free VRAM HOT slot so decode
                // reads VRAM instead of pinned host.  If HOT is full it stays COLD (no eviction).
                if (model.paging_rotate_enabled()) model.paging_rotate_admit(s);

            } else if (q.mtp_on) {
                // ---- per-slot MTP round (方案A: self-contained draft->verify->accept, advances 1+K tokens) ----
                // MTP state (hring/tokens/pf_h) is per-conversation in Model::seq_ and already bound to this
                // slot by seq_bind() above, so concurrently decoding conversations cannot contaminate each other.
                // Mirrors the single-conversation spec loop exactly: the first base token is sampled from the
                // prefill logits; every later round's base is the previous round's bonus token (never sampled
                // twice).  Self-contained sync -> not part of the cross-card step_issue/step_finish pipeline.
                const int pos0 = q.pos;
                auto emit = [&](int tok) -> bool {
                    std::printf("T %d %d\n", q.rid, tok);
                    std::fflush(stdout);
                    ++q.produced;
                    ++q.round_produced;
                    ++round_tokens;
                    if (is_eos(tok) || q.cancel || q.pause || q.produced >= q.max_new) return false;
                    return true;
                };
                if (q.mtp_cur < 0) {                 // first round: sample the first generated token
                    q.mtp_cur = sample(q);
                    if (!emit(q.mtp_cur) || pos0 >= model.max_ctx() - 1) {
                        finish_req(q, is_eos(q.mtp_cur) ? "stop" : ((q.cancel || q.pause) ? "cancel" : "length"));
                        continue;
                    }
                    q.live.push_back(q.mtp_cur);
                }
                const int cur_tok = q.mtp_cur;        // already emitted in a prior round / first round above
                const int rem = std::min(q.max_new - q.produced, model.max_ctx() - 1 - pos0);
                const int cap_k = std::min({ling::Model::kMaxWin - 1, rem, q.want_k});
                q.drafts.clear();
                if (cap_k > 0)
                    model.mtp_draft(cur_tok, pos0, cap_k, default_floor, q.drafts, q.confs, 0.0f, 0.0f, nullptr,
                                    q.r.temperature, q.r.top_k, q.r.top_p, &q.rng, &q.draft_dists);
                const int K = (int) q.drafts.size();
                int bonus_tok = 0;
                int n_accept = 1;
                bool alive = true;
                if (K == 0) {
                    // No draft: plain one-token step, sample the bonus from its logits.
                    capture_logits(q, model.step(cur_tok, pos0));
                    bonus_tok = sample(q);
                    n_accept = 1;
                } else {
                    int win_toks[ling::Model::kMaxWin];
                    win_toks[0] = cur_tok;
                    for (int i = 0; i < K; ++i) win_toks[1 + i] = q.drafts[(size_t) i];
                    const int W = 1 + K;
                    const float* wlogits = model.step_window(win_toks, W, pos0);
                    int pred[ling::Model::kMaxWin];
                    int kept = 0;
                    if (!q.draft_dists.empty() && (int) q.draft_dists.size() == K && q.r.temperature > 0.0f) {
                        // Exact Leviathan rejection sampling: draft x_i ~ q_i, target p_i.  Accept x_i with
                        // probability min(1, p_i(x_i)/q_i(x_i)); on rejection draw from (p_i - q_i)+.
                        // wlogits is a device pointer: copy the window to host before building the distributions.
                        if (q.hwin.size() != (size_t) W * (size_t) c.vocab)
                            q.hwin.resize((size_t) W * (size_t) c.vocab);
                        cudaSetDevice(model.output_dev());
                        cudaMemcpyAsync(q.hwin.data(), wlogits, (size_t) W * (size_t) c.vocab * sizeof(float),
                                        cudaMemcpyDeviceToHost, model.output_stream());
                        cudaStreamSynchronize(model.output_stream());
                        for (int i = 0; i < K && kept == i; ++i) {
                            const auto p =
                                build_target_dist(q.hwin.data() + (size_t) i * c.vocab, c.vocab, q.r, q.live);
                            const double px = dist_prob(p, q.drafts[(size_t) i]);
                            const double qx = dist_prob(q.draft_dists[(size_t) i], q.drafts[(size_t) i]);
                            const double acc = std::min(1.0, px / std::max(qx, 1e-12));
                            std::uniform_real_distribution<double> u(0.0, 1.0);
                            if (u(q.rng) < acc) { ++kept; continue; }
                            bonus_tok = draw_from_dist(residual_dist(p, q.draft_dists[(size_t) i]), q.rng);
                            break;
                        }
                        if (kept == K) {
                            const auto pK =
                                build_target_dist(q.hwin.data() + (size_t) K * c.vocab, c.vocab, q.r, q.live);
                            bonus_tok = draw_from_dist(pK, q.rng);
                        }
                    } else {
                        model.argmax_rows(wlogits, W, pred);
                        while (kept < K && pred[kept] == q.drafts[(size_t) kept]) ++kept;
                        bonus_tok = pred[kept];
                    }
                    n_accept = 1 + kept;
                    model.commit_window(n_accept, W, pos0, win_toks);
                    for (int i = 0; i < kept && alive; ++i) {
                        alive = emit(q.drafts[(size_t) i]);
                        q.live.push_back(q.drafts[(size_t) i]);
                    }
                    q.d_acc += (unsigned long long) kept;
                    q.d_off += (unsigned long long) K;
                    ++q.d_rounds;
                    multi_dacc += (unsigned long long) kept;
                    multi_doff += (unsigned long long) K;
                    ++multi_drounds;
                }
                if (alive) { alive = emit(bonus_tok); q.live.push_back(bonus_tok); }
                q.mtp_cur = bonus_tok;              // next round's base; never sampled again
                q.pos = pos0 + n_accept;
                if (!alive || q.produced >= q.max_new || q.pos >= model.max_ctx() - 1) {
                    const char* why = is_eos(q.live.back()) ? "stop" : ((q.cancel || q.pause) ? "cancel" : "length");
                    finish_req(q, why);
                }
            } else {
                const int tok = sample(q);
                q.live.push_back(tok);
                std::printf("T %d %d\n", q.rid, tok);
                std::fflush(stdout);
                ++q.produced;
                ++q.round_produced;
                ++round_tokens;
                const bool stop = is_eos(tok) || q.cancel || q.pause || q.produced >= q.max_new ||
                                  q.pos >= model.max_ctx() - 1;
                if (stop) {
                    const char* why = is_eos(tok) ? "stop" : ((q.cancel || q.pause) ? "cancel" : "length");
                    finish_req(q, why);
                } else {
                    capture_logits(q, model.step_issue(tok, q.pos++));
                    issued_any = true;
                }
            }
            } catch (const ling::GpuFaultError& e) {
                const ling::TierStats err_st = safe_stats();
                const unsigned long long err_hits = err_st.vram_hits > q.hit0 ? err_st.vram_hits - q.hit0 : 0;
                const unsigned long long err_lookups = err_st.picks > q.look0 ? err_st.picks - q.look0 : 0;
                std::printf("ERR decode failed: %s\nDONE %d %d %zu %.1f 0.0 cancel %llu %llu %zu %llu %llu\n",
                            e.what(), q.rid, q.produced, q.r.ids.size(), q.prompt_ms,
                            q.d_acc, q.d_off, q.reused, err_hits, err_lookups);
                std::fflush(stdout);
                flush_pending_dones(round_tokens);
                return 3;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[ling] catch slot=%d\n", s);
                // Per-request failure (e.g. the KV segment pool ran out on CoW): answer this request
                // with an error and free its slot.  No reset/release here -- those synchronise the GPU
                // and a pool-exhausted request may leave a stalled stream; admit() resets the slot.
                const ling::TierStats err_st = safe_stats();
                const unsigned long long err_hits = err_st.vram_hits > q.hit0 ? err_st.vram_hits - q.hit0 : 0;
                const unsigned long long err_lookups = err_st.picks > q.look0 ? err_st.picks - q.look0 : 0;
                std::printf("ERR decode failed: %s\nDONE %d %d %zu %.1f 0.0 cancel %llu %llu %zu %llu %llu\n",
                            e.what(), q.rid, q.produced, q.r.ids.size(), q.prompt_ms,
                            q.d_acc, q.d_off, q.reused, err_hits, err_lookups);
                std::fflush(stdout);
                busy[(size_t) s] = false;
                reqs[(size_t) s].reset();
                issued_any = true;
                continue;
            }
        }
        if (issued_any) {
            try {
                model.step_finish();               // one route/fault check for the whole round
            } catch (const ling::GpuFaultError& e) {
                std::fprintf(stderr, "[ling] GPU fault in step_finish: %s\n", e.what());
                flush_pending_dones(round_tokens);
                return 3;
            }
        }
        flush_pending_dones(round_tokens);
        if (round_tokens > 0) {
            const double t_stat = now_ms();
            const ling::TierStats s1 = safe_stats();
            // safe_stats() can return a zero snapshot on a sticky CUDA error.  Never let that poison the
            // monotonic baselines: skip this STAT and leave the last good baseline in place.
            const bool st_ok = stats_ok_now && have_multi_stat0 &&
                               s1.picks >= multi_stat0.picks && s1.vram_hits >= multi_stat0.vram_hits &&
                               s1.ram_fetch >= multi_stat0.ram_fetch && s1.ssd_fetch >= multi_stat0.ssd_fetch &&
                               s1.admitted >= multi_stat0.admitted;
            if (st_ok) {
                const unsigned long long dp = s1.picks - multi_stat0.picks;
                const unsigned long long dh = s1.vram_hits - multi_stat0.vram_hits;
                const unsigned long long dram = s1.ram_fetch - multi_stat0.ram_fetch;
                const unsigned long long dssd = s1.ssd_fetch - multi_stat0.ssd_fetch;
                const unsigned long long dpro = s1.admitted - multi_stat0.admitted;
                const double dms = t_stat - round_t0;
                const double per_tok = 1.0 / (double) round_tokens;
                std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f ram_fetch=%.2f disk=%.2f promo=%.2f "
                            "vram_used=%zu vram_slots=%zu ram_used=%zu ram_slots=%zu ssd_slots=%zu "
                            "vram_gb=%.2f ram_gb=%.2f ssd_gb=%.2f kv_gb=%.3f "
                            "draft_rounds=%llu draft_acc=%llu draft_off=%llu draft_ms=0.0 verify_ms=0.0 "
                            "vision_room=%s graphs=%llu launches=%llu\n",
                            dms > 0.0 ? 1000.0 * (double) round_tokens / dms : 0.0,
                            dms / (double) round_tokens,
                            dp > 0 ? (double) dh / (double) dp : 1.0,
                            (double) dram * per_tok, (double) dssd * per_tok, (double) dpro * per_tok,
                            model.experts_vram(), model.experts_vram(), model.experts_ram(), model.experts_ram(),
                            model.experts_ssd(), model.vram_gb(), model.ram_gb(), model.ssd_gb(), model.kv_gb(),
                            multi_drounds - multi_drounds0, multi_dacc - multi_dacc0, multi_doff - multi_doff0,
                            model.vision_room(), s1.graph_captures, s1.launches_per_tok);
                std::fflush(stdout);
                multi_stat0 = s1;
                multi_dacc0 = multi_dacc;
                multi_doff0 = multi_doff;
                multi_drounds0 = multi_drounds;
                have_multi_stat0 = true;
            } else if (stats_ok_now) {
                // A previous snapshot failed; rebase on the first good one instead of emitting bogus deltas.
                multi_stat0 = s1;
                have_multi_stat0 = true;
            }
        }
    }
    // Release segment refs owned by cached snapshots before the model is destroyed.
    for (auto& sp : share_snaps) model.paging_release_prefix(sp);
    share_snaps.clear();
    for (auto& r : ram_snaps)
        if (r.kind == ling::cache::RamSnapKind::kPagedRefs) model.paging_release_prefix(r.paged);
    ram_snaps.clear();

    std::fflush(stdout);
    return 0;
}

static int serve_loop(ling::Model& model, int default_spec_k, float default_floor, float default_cum,
                      int default_lookup, bool recalibrate_draft, bool draft_measure) {
    if (model.n_seq() > 1)
        return multi_serve_loop(model, default_spec_k, default_floor, default_cum, default_lookup, recalibrate_draft,
                                draft_measure);
    const ling::Config& c = model.cfg();
    const bool has_mtp = model.has_mtp();

#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::signal(SIGINT, ling_sig_handler);
    std::signal(SIGTERM, ling_sig_handler);

    // Watchdog thread: detects stalled prefill/decode stage and names it before exiting with code 3
    double wd_limit_s = 600.0;
    if (const char* ws = std::getenv("LING_WATCHDOG_S")) wd_limit_s = std::atof(ws);
    std::atomic<bool> wd_stop{false};
    std::thread wd_thread([&] {
        maya::ds4::StallRule rule{wd_limit_s};
        const auto t_boot = std::chrono::steady_clock::now();
        while (!wd_stop.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            if (wd_stop.load()) break;
            const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot).count();
            if (rule.stalled(g_wd_busy.load(), g_wd_beats.load(), now_s)) {
                const char* stg = g_wd_stage.load();
                std::fprintf(stderr, "maya-ling: WATCHDOG stalled > %.0fs in stage '%s' (issue #29); aborting\n",
                             wd_limit_s, stg ? stg : "unknown");
                std::fflush(stderr);
                ::_exit(3);
            }
        }
    });
    struct WdJoin {
        std::atomic<bool>& stop;
        std::thread& th;
        ~WdJoin() {
            stop.store(true);
            if (th.joinable()) th.join();
        }
    } wd_guard{wd_stop, wd_thread};

    // PC-measured auto-drafting decision when default_spec_k < 0
    DraftDecision cal_dec;
    if (has_mtp && default_spec_k < 0 && draft_measure) {
        cal_dec = calibrate_drafting(model, recalibrate_draft);
    } else if (has_mtp && default_spec_k < 0) {   // --drafting on: drafts by the auto rule's window, nothing measured
        cal_dec.use_mtp = true;
        cal_dec.use_lookup = false;
        std::fprintf(stderr, "ling draft-cal: not measured (--drafting on) mtp=1 base_k=%d max_k=%d\n", cal_dec.base_k,
                     cal_dec.max_k);
    } else {
        cal_dec.use_mtp = has_mtp && (default_spec_k > 0);
        cal_dec.use_lookup = (default_lookup != 0);
        cal_dec.base_k = std::max(1, default_spec_k);
        cal_dec.max_k = std::max(1, default_spec_k);
    }
    if (default_lookup == 0) cal_dec.use_lookup = false;
    else if (default_lookup == 1) cal_dec.use_lookup = true;

    const size_t cache_mib = (model.experts_vram() > 0 && model.vram_gb() > 0.0)
                                 ? (size_t) std::llround(model.vram_gb() * 1024.0)
                                 : 0u;
    const int vis_on = model.vision() != nullptr ? 1 : 0;
    const int vis_lend = (vis_on && std::strcmp(model.vision_room(), "tail") == 0) ? 1 : 0;
    const char* spec_str = cal_dec.use_mtp ? (cal_dec.use_lookup ? "mtp+lookup" : "mtp")
                                           : (cal_dec.use_lookup ? "lookup" : "off");

    std::printf("INFO engine=ling arch=bailingmoe3 engine_kind=ling model=Ling-3.2-air context=%d ctx=%d kv=%s "
                "vram_gb=%.2f ram_gb=%.2f ssd_gb=%.2f dspark=0 mtp=%d spec=%s vision=%d vision_lend=%d "
                "experts=%zu vram_slots=%zu ram_slots=%zu ssd_slots=%zu expert_slots=%zu expert_cache_mib=%zu "
                "cpu_threads=%d pcie_share=%.2f\n",
                model.max_ctx(), model.max_ctx(), ling::kv_fmt_name(model.kv_fmt(), model.kv_q8()),
                model.vram_gb(), model.ram_gb(), model.ssd_gb(),
                (has_mtp && (default_spec_k != 0)) ? 1 : 0, spec_str, vis_on, vis_lend,
                model.experts_all(), model.experts_vram(), model.experts_ram(), model.experts_ssd(),
                model.experts_vram(), cache_mib, model.cpu_threads(), model.pcie_share());
    if (const ling::VisionGeo* vg = model.vision()) {
        std::printf("INFO vision=ling image_token=%d image_start=%d image_end=%d vision_patch=%d vision_merge=%d "
                    "vision_max_pixels=%d vision_min_pixels=%d vision_room=%s vision_room_mib=%zu\n",
                    vg->image_token, vg->image_start, vg->image_end, vg->patch, vg->merge, vg->max_pixels,
                    vg->min_pixels, model.vision_room(), model.vision_room_bytes() >> 20);
    }
    if (model.n_seq() > 1) std::printf("READY %d stop pause multi=%d\n", model.max_ctx(), model.n_seq());
    else std::printf("READY %d stop pause\n", model.max_ctx());
    std::fflush(stdout);
    std::fprintf(stderr, "maya generate: maya-ling serve (GEN/GENI/VLEND/VRECLAIM/STOP/WRAP/QUIT)\n");

    ServeLines& in = *new ServeLines;
    in.start();

    auto now_ms = []() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto is_eos = [&](int tok) -> bool { return c.is_stop_id(tok); };

    // Restore points: in-memory rolling cache + optional disk persistence across restarts
    const size_t snap_bytes = model.kda_snapshot_bytes();
    const uint64_t avail_after = hy4::ram_available();
    const uint64_t total_ram = hy4::ram_total();
    const uint64_t snap_headroom = std::max<uint64_t>(4ULL << 30, total_ram / 10);
    size_t max_snaps = 0;
    if (snap_bytes > 0) {
        if (avail_after == 0) max_snaps = 2;
        else if (avail_after > snap_headroom) {
            const uint64_t budget = std::min<uint64_t>((avail_after - snap_headroom) / 20, 2ULL << 30);
            max_snaps = std::min<size_t>((size_t) (budget / snap_bytes), 24);
        }
    }
    std::deque<ling::Model::KdaSnapshot> snaps;
    // Native segment snapshots for paging mode: no MLA host bytes, just seg refs + KDA.
    std::deque<ling::Model::PagingPrefixSnap> paging_snaps;

    const std::string& rdir = model.opts().restore_dir;
    if (!rdir.empty()) {
        std::vector<ling::Model::KdaSnapshot> disk_catalog;
        std::vector<std::string> skipped;
        (void) model.load_restore_catalog(rdir, disk_catalog, &skipped);
        for (const auto& sline : skipped) std::fprintf(stderr, "%s\n", sline.c_str());
        for (auto& ds : disk_catalog) snaps.push_back(std::move(ds));
        std::fprintf(stderr, "ling restore: disk catalog at %s (cap %zu MiB, loaded %zu, lazy)\n",
                     rdir.c_str(), model.opts().restore_dir_max_mb, snaps.size());
    }
    std::vector<int> live_tokens;
    std::vector<std::pair<int64_t, uint64_t>> live_pics;

    auto push_snap = [&](const std::vector<int>& toks, const std::vector<std::pair<int64_t, uint64_t>>& pics,
                         bool persist_disk) {
        if (max_snaps == 0 || toks.size() < 8) return;
        for (const auto& s : snaps) {
            if (s.tokens.size() == toks.size() && s.tokens == toks && s.pics == pics) return;
        }
        ling::Model::KdaSnapshot sp;
        model.save_kda_snapshot(sp, toks, pics, persist_disk || !rdir.empty());
        // Single-session mode has no multi-serve RAM holder ledger; pass nullptr.
        // v7 disk checkpoints only exist at segment boundaries.
        if (persist_disk && !rdir.empty() &&
            toks.size() % ling::kv_store::segment_tokens_from_env() == 0) {
            std::string serr;
            if (!model.save_restore_disk(sp, rdir, serr, nullptr) && !serr.empty()) {
                std::fprintf(stderr, "ling restore: skipping save: %s\n", serr.c_str());
            }
        }
        if (snaps.size() >= max_snaps) snaps.pop_front();
        if (model.paging_enabled()) {
            // Keep a native segment snapshot too; works without a restore dir and avoids
            // copying the whole MLA payload into every rolling snapshot.
            ling::Model::PagingPrefixSnap ps;
            std::string perr;
            if (model.paging_export_prefix(0, toks, pics, ps, perr) && ps.refs_held > 0) {
                if (paging_snaps.size() >= max_snaps) {
                    model.paging_release_prefix(paging_snaps.front());
                    paging_snaps.pop_front();
                }
                paging_snaps.push_back(std::move(ps));
            }
        }

        snaps.push_back(std::move(sp));
    };

    std::vector<float> h_logits((size_t) c.vocab);
    std::vector<float> h_wlogits((size_t) ling::Model::kMaxWin * (size_t) c.vocab);
    uint64_t req_counter = 0;
    std::string line;

    while (!g_sig_quit.load() && in.next(line)) {
        if (line == "QUIT") break;
        if (line == "VLEND") {
            size_t mib = 0;
            std::string verr;
            if (model.vlend(mib, verr)) std::printf("VLENT %zu\n", mib);
            else std::printf("ERR %s\n", verr.c_str());
            std::fflush(stdout);
            continue;
        }
        if (line == "VRECLAIM") {
            std::string verr;
            if (model.vreclaim(verr)) std::printf("VRECLAIMED\n");
            else std::printf("ERR %s\n", verr.c_str());
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            std::printf("ERR unsupported command '%s'\n", line.substr(0, line.find(' ')).c_str());
            std::fflush(stdout);
            continue;
        }
        in.stop.store(false);
        in.wrap.store(false);
        in.pause.store(false);
        g_wd_busy.store(true);
        beat("parse");

        ServeReq r;
        if (!parse_serve_gen(line, r) || (line.rfind("GENI ", 0) == 0 && r.file.empty())) {
            std::printf("ERR bad GEN syntax\nDONE 0 0 0.0 0.0 cancel 0 0 0 0 0\n");
            std::fflush(stdout);
            g_wd_busy.store(false);
            continue;
        }
        if ((int) r.ids.size() >= model.max_ctx()) {
            std::printf("ERR prompt length %zu exceeds max context %d\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n",
                        r.ids.size(), model.max_ctx(), r.ids.size());
            std::fflush(stdout);
            g_wd_busy.store(false);
            continue;
        }
        {
            int bad_pos = -1, bad_id = 0;
            for (size_t idx = 0; idx < r.ids.size(); ++idx) {
                if (r.ids[idx] < 0 || r.ids[idx] >= c.vocab) {
                    bad_pos = (int) idx;
                    bad_id = r.ids[idx];
                    break;
                }
            }
            if (bad_pos >= 0) {
                std::printf("ERR token id %d at index %d out of range [0, %d)\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n",
                            bad_id, bad_pos, c.vocab, r.ids.size());
                std::fflush(stdout);
                g_wd_busy.store(false);
                continue;
            }
        }

        std::vector<CliPic> cli_pics;
        std::vector<std::pair<int64_t, uint64_t>> req_pic_sig;
        if (!r.file.empty()) {
            beat("vision_read");
            std::string err;
            if (!read_mmi1_file(r.file, cli_pics, err, /*restrict_temp=*/true)) {
                std::printf("ERR %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", err.c_str(), r.ids.size());
                std::fflush(stdout);
                g_wd_busy.store(false);
                continue;
            }
            const ling::VisionGeo* vg = model.vision();
            if (vg == nullptr) {
                std::printf("ERR vision tower not loaded (pass --mmproj PATH)\n");
                std::printf("DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.ids.size());
                std::fflush(stdout);
                g_wd_busy.store(false);
                continue;
            }
            for (const auto& pic : cli_pics) {
                const int nt = vg->tokens(pic.width, pic.height);
                if (pic.start < 0 || nt <= 0 || pic.start + nt > (int64_t) r.ids.size()) {
                    std::printf("ERR picture start=%lld tokens=%d out of prompt (%zu)\n",
                                (long long) pic.start, nt, r.ids.size());
                    std::printf("DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.ids.size());
                    std::fflush(stdout);
                    g_wd_busy.store(false);
                    continue;
                }
            }
            req_pic_sig.reserve(cli_pics.size());
            for (const auto& q : cli_pics) req_pic_sig.push_back({q.start, q.hash});
        }

        const ling::VisionGeo* snap_vg = model.vision();
        auto cut_inside_picture = [&](size_t n) {
            if (!snap_vg) return false;
            for (const auto& p : cli_pics) {
                const int ntok = snap_vg->tokens(p.width, p.height);
                if (ntok > 0 && (int64_t) n > p.start && (int64_t) n < p.start + ntok) return true;
            }
            return false;
        };
        model.touch_restore_usage(r.ids);
        const double t0 = now_ms();
        size_t reused = 0;
        const bool can_reuse_live =
            !live_tokens.empty() && live_tokens.size() < r.ids.size() &&
            std::equal(live_tokens.begin(), live_tokens.end(), r.ids.begin()) &&
            pics_match_prefix(live_pics, req_pic_sig, live_tokens.size());
        if (can_reuse_live) {
            reused = live_tokens.size();
        } else if (model.paging_enabled()) {
            // Native segment snapshots carry no MLA host bytes, so this works even without
            // a restore dir (the KdaSnapshot promote path needs include_mla snapshots).
            int best = -1;
            size_t best_len = 0;
            for (int si = 0; si < (int) paging_snaps.size(); ++si) {
                const auto& ps = paging_snaps[(size_t) si];
                if (ps.tokens.size() < r.ids.size() && ps.tokens.size() > best_len &&
                    std::equal(ps.tokens.begin(), ps.tokens.end(), r.ids.begin()) &&
                    pics_match_prefix(ps.pics, req_pic_sig, ps.tokens.size()) &&
                    !cut_inside_picture(ps.tokens.size())) {
                    best_len = ps.tokens.size();
                    best = si;
                }
            }
            if (best >= 0) {
                beat("restore");
                if (!model.paging_release_session(0)) {   // free stale refs before wiring shared ones
                    std::printf("ERR KV paging segment pool exhausted; raise MAYA_LING_PAGING_SEGS\n"
                                "DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.ids.size());
                    std::fflush(stdout);
                    live_tokens.clear();               // the slot's KV was reset/re-armed: no live reuse
                    live_pics.clear();
                    model.reset();
                    g_wd_busy.store(false);
                    continue;
                }
                model.reset();                        // clear KDA/pf_counts before restoring
                try {
                    if (model.paging_import_prefix(0, paging_snaps[(size_t) best], nullptr)) reused = best_len;
                } catch (const std::exception& e) {
                    model.reset();                    // drop any partially restored KDA
                    reused = 0;
                    std::fprintf(stderr, "ling restore: paged import skipped: %s\n", e.what());
                }
            } else {
                model.reset();
                reused = 0;
            }
        } else {
            int best_snap = -1;
            size_t best_len = 0;
            for (int si = 0; si < (int) snaps.size(); ++si) {
                const auto& sp = snaps[(size_t) si];
                if (sp.tokens.size() < r.ids.size() && sp.tokens.size() > best_len &&
                    std::equal(sp.tokens.begin(), sp.tokens.end(), r.ids.begin()) &&
                    pics_match_prefix(sp.pics, req_pic_sig, sp.tokens.size()) &&
                    !cut_inside_picture(sp.tokens.size())) {
                    best_len = sp.tokens.size();
                    best_snap = si;
                }
            }
            if (best_snap >= 0) {
                beat("restore");
                const auto& cand = snaps[(size_t) best_snap];
                if (!cand.rid.empty() && cand.states.empty()) {
                    ling::Model::KdaSnapshot mat;
                    std::string merr;
                    // Single-session mode has no multi-serve RAM holder ledger.
                    if (model.materialize_restore(cand, mat, merr, nullptr)) {
                        try {
                            model.restore_kda_snapshot(mat);
                            reused = best_len;
                        } catch (const std::exception& e) {
                            model.reset();
                            std::fprintf(stderr, "ling restore: single materialize restore skipped: %s\n", e.what());
                        }
                    } else {
                        std::fprintf(stderr, "ling restore: single materialize skipped: %s\n", merr.c_str());
                        snaps.erase(snaps.begin() + (std::ptrdiff_t) best_snap);
                        model.reset();
                        reused = 0;
                    }
                } else {
                    model.restore_kda_snapshot(cand);
                    reused = best_len;
                }
            } else {
                model.reset();
                reused = 0;
            }
        }


        std::vector<ling::Model::Image> mimgs;
        if (!cli_pics.empty()) {
            beat("vision_encode");
            std::string err;
            bool vis_ok = true;
            const ling::VisionGeo* enc_vg = model.vision();
            for (const auto& q : cli_pics) {
                const int ntok = enc_vg ? enc_vg->tokens(q.width, q.height) : 0;
                // Skip only pictures fully inside the reused prefix; one straddling the cut still
                // needs the rows of its remaining tokens.
                if (ntok > 0 ? ((int64_t) q.start + ntok <= (int64_t) reused)
                             : ((size_t) q.start < reused)) continue;
                {
                    ling::Model::Image im;
                    im.start = q.start;
                    im.width = q.width;
                    im.height = q.height;
                    if (!model.encode_image(q.rgb.data(), q.width, q.height, im.rows, err, q.hash)) {
                        vis_ok = false;
                        break;
                    }
                    mimgs.push_back(std::move(im));
                }
            }
            if (!vis_ok) {
                std::printf("ERR %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", err.c_str(), r.ids.size());
                std::fflush(stdout);
                live_tokens.clear();
                live_pics.clear();
                g_wd_busy.store(false);
                continue;
            }
        }
        model.set_images(std::move(mimgs));

        // Build restore-point cut positions within the unread part of the prompt:
        // shared start (system+tools), explicit marks, last user turn (tail), and every 16K tokens.
        std::vector<size_t> cuts;
        const ling::VisionGeo* cut_vg = model.vision();
        std::vector<std::pair<int64_t, int64_t>> cut_spans;   // [start, start+ntok), sorted
        if (cut_vg) {
            for (const auto& p : cli_pics) {
                const int ntok = cut_vg->tokens(p.width, p.height);
                if (ntok > 0) cut_spans.push_back({p.start, p.start + (int64_t) ntok});
            }
            std::sort(cut_spans.begin(), cut_spans.end());
        }
        auto add_cut = [&](size_t cpos) {
            // Never cut inside a picture: the suffix prefill would treat the remaining image tokens
            // as text (mrope anchors / embeddings no longer line up).  Push the cut to its end.
            for (const auto& s : cut_spans)
                if ((int64_t) cpos > s.first && (int64_t) cpos < s.second) cpos = (size_t) s.second;
            if (cpos > reused && cpos < r.ids.size()) cuts.push_back(cpos);
        };
        if (r.shared_mark > 0) add_cut(r.shared_mark);
        if (r.tail_mark > 0) add_cut(r.tail_mark);
        for (size_t mk : r.marks) add_cut(mk);
        for (size_t ck = 16384; ck < r.ids.size(); ck += 16384) add_cut(ck);
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        cuts.push_back(r.ids.size());

        bool cancelled = false;
        bool fatal_gpu = false;
        const float* logits = nullptr;
        size_t cur_pos = reused;
        try {
            for (size_t seg_end : cuts) {
                const int seg_n = (int) (seg_end - cur_pos);
                if (seg_n <= 0) continue;
                beat("prefill");
                logits = model.prefill(
                    r.ids.data() + cur_pos, seg_n, (int) cur_pos, nullptr, [&](int done_rel, int /*tot_rel*/) -> bool {
                        beat("prefill");
                        const double ms = now_ms() - t0;
                        const size_t done_abs = cur_pos + (size_t) done_rel;
                        const size_t tot_new = done_abs - reused;
                        std::printf("PP %zu %zu %.1f %.1f %zu\n", done_abs, r.ids.size(), ms,
                                    ms > 0.0 ? 1000.0 * (double) tot_new / ms : 0.0, reused);
                        std::fflush(stdout);
                        if (in.stop.load() || in.pause.load() || g_sig_quit.load()) {
                            cancelled = true;
                            return false;
                        }
                        return true;
                    },
                    &in.stop);
                if (in.stop.load() || g_sig_quit.load() || logits == nullptr) {
                    cancelled = true;
                    break;
                }
                cur_pos = seg_end;
                if (seg_end < r.ids.size()) {
                    // Save intermediate restore point (shared start / last user turn / every 16K), persisted to disk if configured
                    std::vector<int> pref(r.ids.begin(), r.ids.begin() + (ptrdiff_t) seg_end);
                    std::vector<std::pair<int64_t, uint64_t>> pref_pics;
                    for (const auto& pp : req_pic_sig) if ((size_t) pp.first < seg_end) pref_pics.push_back(pp);
                    const bool persist_it = (seg_end == r.shared_mark || seg_end == r.tail_mark || (seg_end % 16384 == 0) ||
                                             std::find(r.marks.begin(), r.marks.end(), seg_end) != r.marks.end());
                    push_snap(pref, pref_pics, persist_it);
                }
            }
        } catch (const ling::GpuFaultError& e) {
            std::printf("ERR %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", e.what(), r.ids.size());
            std::fflush(stdout);
            fatal_gpu = true;
        } catch (const ling::RouteError& e) {
            std::printf("ERR route error: %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", e.what(), r.ids.size());
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.reset();
            g_wd_busy.store(false);
            continue;
        } catch (const std::exception& e) {
            std::printf("ERR prefill failed: %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", e.what(), r.ids.size());
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.paging_release_session(0);   // free the single slot's segment refs (paging on)
            model.reset();
            g_wd_busy.store(false);
            continue;
        }
        if (fatal_gpu) {
            g_wd_busy.store(false);
            return 3;
        }
        const double t1 = now_ms();
        const double prompt_ms = t1 - t0;
        if (cancelled || logits == nullptr) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", r.ids.size(), prompt_ms, reused);
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.reset();
            g_wd_busy.store(false);
            continue;
        }

        // Emit guaranteed final PP line
        std::printf("PP %zu %zu %.1f %.1f %zu\n", r.ids.size(), r.ids.size(), prompt_ms,
                    prompt_ms > 0.0 ? 1000.0 * (double) (r.ids.size() - reused) / prompt_ms : 0.0, reused);
        std::fflush(stdout);

        live_tokens = r.ids;
        live_pics = req_pic_sig;
        push_snap(live_tokens, live_pics, !rdir.empty());

        const ling::TierStats st0 = model.stats();
        ++req_counter;
        std::mt19937_64 rng(r.seed != 0 ? r.seed : (0x9E3779B97F4A7C15ull * req_counter));

        const int max_new = std::min(r.max_new > 0 ? r.max_new : model.max_ctx(),
                                     std::max(0, model.max_ctx() - (int) r.ids.size() - 1));
        const int eff_spec = (r.spec == -2) ? default_spec_k : r.spec;
        const bool req_mtp = has_mtp && !has_penalties(r) &&
                             ((eff_spec > 0) || (eff_spec < 0 && cal_dec.use_mtp));
        const bool req_lookup = !has_penalties(r) && !model.opts().repeatable &&
                                ((r.suffix_draft >= 0) ? (r.suffix_draft != 0) : (cal_dec.use_lookup && eff_spec != 0));
        const bool use_spec = req_mtp || req_lookup;
        const bool auto_spec = (eff_spec < 0);
        const int base_k = auto_spec ? cal_dec.base_k : (eff_spec > 0 ? eff_spec : 2);
        const int max_k_lim = auto_spec ? cal_dec.max_k : (eff_spec > 0 ? eff_spec : 3);
        const float f0 = auto_spec ? 0.25f : 0.0f;
        const float cum_cut = r.spec_cum >= 0.0f ? r.spec_cum : default_cum;

        auto fetch_row = [&](const float* dev_lg) {
            cudaSetDevice(model.output_dev());
            cudaMemcpyAsync(h_logits.data(), dev_lg, (size_t) c.vocab * sizeof(float), cudaMemcpyDeviceToHost,
                            model.output_stream());
            cudaStreamSynchronize(model.output_stream());
        };
        auto sample_one = [&](const float* dev_lg, const std::vector<int>& hist) -> int {
            if (r.temperature <= 0.0f && !has_penalties(r)) return model.argmax_logits(dev_lg);
            fetch_row(dev_lg);
            const auto dist = build_target_dist(h_logits.data(), c.vocab, r, hist);
            return draw_from_dist(dist, rng);
        };

        int produced = 0;
        int pos = (int) r.ids.size();
        const char* finish = "length";
        unsigned long long d_off = 0, d_acc = 0, d_rounds = 0;
        double draft_ms_tot = 0.0, verify_ms_tot = 0.0;
        bool in_think = (r.think_budget > 0 && r.think_end >= 0);

        auto emit_stat = [&]() {
            const double dms = now_ms() - t1;
            const ling::TierStats st = model.stats();
            const unsigned long long dp = st.picks - st0.picks;
            const unsigned long long dh = st.vram_hits - st0.vram_hits;
            const unsigned long long dram = st.ram_fetch - st0.ram_fetch;
            const unsigned long long dssd = st.ssd_fetch - st0.ssd_fetch;
            const unsigned long long dpro = st.admitted - st0.admitted;
            const double per_tok = produced > 0 ? 1.0 / (double) produced : 0.0;
            std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f ram_fetch=%.2f disk=%.2f promo=%.2f "
                        "vram_used=%zu vram_slots=%zu ram_used=%zu ram_slots=%zu ssd_slots=%zu "
                        "vram_gb=%.2f ram_gb=%.2f ssd_gb=%.2f kv_gb=%.3f "
                        "draft_rounds=%llu draft_acc=%llu draft_off=%llu draft_ms=%.1f verify_ms=%.1f "
                        "vision_room=%s graphs=%llu launches=%llu\n",
                        dms > 0.0 ? 1000.0 * (double) produced / dms : 0.0,
                        produced > 0 ? dms / (double) produced : 0.0,
                        dp > 0 ? (double) dh / (double) dp : 1.0,
                        (double) dram * per_tok, (double) dssd * per_tok, (double) dpro * per_tok,
                        model.experts_vram(), model.experts_vram(), model.experts_ram(), model.experts_ram(),
                        model.experts_ssd(), model.vram_gb(), model.ram_gb(), model.ssd_gb(), model.kv_gb(),
                        d_rounds, d_acc, d_off, draft_ms_tot, verify_ms_tot,
                        model.vision_room(), st.graph_captures, st.launches_per_tok);
            std::fflush(stdout);
        };

        auto emit_token = [&](int tok) -> bool {
            std::printf("T %d\n", tok);
            std::fflush(stdout);
            ++produced;
            beat("decode");
            if (is_eos(tok)) {
                finish = "stop";
                return false;
            }
            if (in_think && tok == r.think_end) in_think = false;
            if ((produced & 7) == 0) emit_stat();
            if (in.stop.load() || in.pause.load() || g_sig_quit.load()) {
                finish = "cancel";
                return false;
            }
            return produced < max_new;
        };

        try {
            if (max_new > 0) {
                int cur_tok = sample_one(logits, live_tokens);
                bool alive = emit_token(cur_tok);

                if (!use_spec) {
                    while (alive && pos < model.max_ctx() - 1) {
                        if (in_think && (produced >= r.think_budget || in.wrap.load())) {
                            cur_tok = r.think_end;
                            in_think = false;
                            in.wrap.store(false);
                            alive = emit_token(cur_tok);
                            if (!alive) break;
                        }
                        logits = model.step(cur_tok, pos++);
                        live_tokens.push_back(cur_tok);
                        cur_tok = sample_one(logits, live_tokens);
                        alive = emit_token(cur_tok);
                    }
                } else {
                    int streak = 0, pause = 0, wait_p = 16;
                    double acc_ema = 0.65;
                    std::vector<int> drafts;
                    std::vector<float> confs;
                    while (alive && pos < model.max_ctx() - 1) {
                        if (in_think && (produced >= r.think_budget || in.wrap.load())) {
                            cur_tok = r.think_end;
                            in_think = false;
                            in.wrap.store(false);
                            alive = emit_token(cur_tok);
                            if (!alive) break;
                        }
                        const int rem = std::min(max_new - produced, model.max_ctx() - 1 - pos);
                        const int think_rem = in_think ? std::max(0, (int) (r.think_budget - produced)) : rem;
                        const int cap_k = std::min({ling::Model::kMaxWin - 1, rem - 1, std::max(0, think_rem - 1)});

                        drafts.clear();
                        const double td0 = now_ms();
                        if (cap_k > 0 && req_lookup) {
                            // Try prompt lookup first (zero-cost suffix match for copy/edit prompts)
                            std::vector<int> hist_plus = live_tokens;
                            hist_plus.push_back(cur_tok);
                            suffix_draft(hist_plus, cap_k, model.opts().lookup_min_gram, drafts);
                        }
                        if (drafts.empty() && cap_k > 0 && req_mtp) {
                            int want_k = base_k;
                            if (auto_spec) {
                                if (pause > 0) { --pause; want_k = 0; }
                                else want_k = std::min(max_k_lim, base_k + (streak >= 2 ? 1 : 0));
                            }
                            want_k = std::min(want_k, cap_k);
                            if (want_k > 0) {
                                model.mtp_draft(cur_tok, pos, want_k, default_floor, drafts, confs, f0, cum_cut);
                            }
                        }
                        draft_ms_tot += now_ms() - td0;

                        const int K = (int) drafts.size();
                        if (K == 0) {
                            logits = model.step(cur_tok, pos++);
                            live_tokens.push_back(cur_tok);
                            cur_tok = sample_one(logits, live_tokens);
                            alive = emit_token(cur_tok);
                            continue;
                        }
                        int win_toks[ling::Model::kMaxWin];
                        win_toks[0] = cur_tok;
                        for (int i = 0; i < K; ++i) win_toks[1 + i] = drafts[(size_t) i];
                        const int W = 1 + K;
                        const double tv0 = now_ms();
                        const float* wlogits = model.step_window(win_toks, W, pos);

                        int kept = 0;
                        int bonus_tok = 0;
                        if (r.temperature <= 0.0f) {
                            int pred[ling::Model::kMaxWin];
                            model.argmax_rows(wlogits, W, pred);
                            while (kept < K && pred[kept] == drafts[(size_t) kept]) ++kept;
                            bonus_tok = pred[kept];
                        } else {
                            // Exact lossless rejection sampling for deterministic drafter q(x)=delta(x, d):
                            // accept d with prob p(d); else draw from p(x | x != d).
                            cudaSetDevice(model.output_dev());
                            cudaMemcpyAsync(h_wlogits.data(), wlogits, (size_t) W * (size_t) c.vocab * sizeof(float),
                                            cudaMemcpyDeviceToHost, model.output_stream());
                            cudaStreamSynchronize(model.output_stream());
                            std::uniform_real_distribution<double> u01(0.0, 1.0);
                            bool rejected = false;
                            for (int i = 0; i < K; ++i) {
                                const auto dist =
                                    build_target_dist(h_wlogits.data() + (size_t) i * c.vocab, c.vocab, r, live_tokens);
                                double pd = 0.0;
                                for (const auto& kv : dist) {
                                    if (kv.first == drafts[(size_t) i]) { pd = kv.second; break; }
                                }
                                if (u01(rng) < pd) {
                                    ++kept;
                                } else {
                                    bonus_tok = draw_from_dist(dist, rng, drafts[(size_t) i]);
                                    rejected = true;
                                    break;
                                }
                            }
                            if (!rejected) {
                                const auto dist =
                                    build_target_dist(h_wlogits.data() + (size_t) K * c.vocab, c.vocab, r, live_tokens);
                                bonus_tok = draw_from_dist(dist, rng);
                            }
                        }
                        verify_ms_tot += now_ms() - tv0;

                        const int n_accept = 1 + kept;
                        model.commit_window(n_accept, W, pos, win_toks);
                        for (int t = 0; t < n_accept; ++t) live_tokens.push_back(win_toks[t]);
                        pos += n_accept;
                        d_off += (unsigned long long) K;
                        d_acc += (unsigned long long) kept;
                        ++d_rounds;

                        if (auto_spec && req_mtp) {
                            streak = (kept == K) ? (streak + 1) : 0;
                            const double step_rate = (double) kept / (double) K;
                            acc_ema = 0.85 * acc_ema + 0.15 * step_rate;
                            if (acc_ema < 0.25) {
                                pause = wait_p;
                                wait_p = std::min(wait_p * 2, 128);
                                acc_ema = 0.55;
                            } else if (kept > 0) {
                                wait_p = 16;
                            }
                        }

                        for (int i = 0; i < kept && alive; ++i) alive = emit_token(drafts[(size_t) i]);
                        if (!alive) break;
                        cur_tok = bonus_tok;
                        alive = emit_token(cur_tok);
                    }
                }
            }
        } catch (const ling::GpuFaultError& e) {
            std::printf("ERR %s\nDONE %d %zu %.1f %.1f cancel %llu %llu %zu 0 0\n",
                        e.what(), produced, r.ids.size(), prompt_ms, now_ms() - t1, d_acc, d_off, reused);
            std::fflush(stdout);
            g_wd_busy.store(false);
            return 3;
        } catch (const ling::RouteError& e) {
            std::printf("ERR route error: %s\nDONE %d %zu %.1f %.1f cancel %llu %llu %zu 0 0\n",
                        e.what(), produced, r.ids.size(), prompt_ms, now_ms() - t1, d_acc, d_off, reused);
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.reset();
            g_wd_busy.store(false);
            continue;
        } catch (const std::exception& e) {
            std::printf("ERR decode failed: %s\nDONE %d %zu %.1f %.1f cancel %llu %llu %zu 0 0\n",
                        e.what(), produced, r.ids.size(), prompt_ms, now_ms() - t1, d_acc, d_off, reused);
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.paging_release_session(0);   // free the single slot's segment refs (paging on)
            model.reset();
            g_wd_busy.store(false);
            continue;
        }

        if (produced > 0 && (produced & 7) != 0) emit_stat();
        push_snap(live_tokens, live_pics, false);

        const double decode_ms = now_ms() - t1;
        const ling::TierStats st1 = model.stats();
        const unsigned long long dh = st1.vram_hits - st0.vram_hits;
        const unsigned long long dp = st1.picks - st0.picks;
        std::fprintf(stderr, "ling stat: decode %.2f ms/tok (%.2f t/s) prompt %.1f ms\n",
                     produced > 0 ? decode_ms / (double) produced : 0.0,
                     decode_ms > 0.0 ? 1000.0 * (double) produced / decode_ms : 0.0, prompt_ms);
        std::printf("DONE %d %zu %.1f %.1f %s %llu %llu %zu %llu %llu\n", produced, r.ids.size(), prompt_ms, decode_ms,
                    finish, d_acc, d_off, reused, dh, dp);
        std::fflush(stdout);
        g_wd_busy.store(false);
    }
    // Drop segment refs held by native paging snapshots before the model is destroyed.
    for (auto& ps : paging_snaps) model.paging_release_prefix(ps);
    paging_snaps.clear();

    return 0;
}

}  // namespace

// The command line's short form (--help prints it to stdout; a wrong argument prints it to stderr after the reason)
static void print_usage(FILE* f) {
    std::fprintf(f,
                 "maya-ling --gguf MODEL.gguf [--prompt-ids ids.txt | --prompt text [--tokenize-bin PATH]] [--serve]\n"
                 "          [--n-predict N] [--ctx|--max-context N] [--prefill-chunk N] [--prefill-block N] [--no-ep] [--gpus 0[,1]] [--layer-split N0,N1[,...]] [--tp [auto|H0,H1]]\n"
                 "          [--offload auto|gpu|mix|cpu] [--mix-k-gpu N] [--kv fp16|q8|nvfp4|rk4v4]\n"
                 "          [--expert-vram-gib F] [--pin-ram-gib F] [--no-graph] [--no-cache-warm]\n"
                 "          [--temp F] [--top-k N] [--top-p F] [--seed N] [--print-text] [--no-stop]\n"
                 "          [--mtp] [--mtp-check] [--spec-k 0|1|2|3|auto] [--drafting auto|on|off] [--draft-floor F] [--lookup-min-gram 2..16]\n"
                 "          [--mtp-catchup full|kv] [--rope-scaling JSON]  (e.g. {\"type\":\"yarn\",\"factor\":4,\"original_max_position_embeddings\":262144})\n"
                 "          [--cpu-threads N] [--mmproj PATH] [--image PATH | --mmi1 PATH] [--vision-dump-emb PATH]\n"
                 "(docs/LING.md: setting it up and its options)\n");
}

int main(int argc, char** argv) {
    std::string gguf, ids_file, prompt, tok_bin = "llama-tokenize";
    ling::Options opt;
    int n_predict = 0;
    float temp = 0.0f, top_p = 0.95f;
    int top_k = 40;
    unsigned seed = 42;
    bool print_text = false, no_stop = false, mtp_check = false, serve_mode = false;
    int spec_k = 0;           // 0=off, 1..3=fixed max drafts, -1=auto
    bool draft_measure = true;   // spec_k -1: measured at the first start (--drafting auto), or used as is (on)
    int lookup_mode = -1;     // -1=auto (on where wins), 0=off, 1=on
    float draft_floor = 0.50f;
    float draft_cum = 0.25f;
    bool bench_lane = false;
    std::string dump_decode_logits;
    std::string mmi1_file, image_file, vision_dump_emb;
    std::string rope_scaling_json;
    if (const char* e = std::getenv("MAYA_LING_ROPE_SCALING")) rope_scaling_json = e;

    // (a wrong argument: the reason and the usage, exit code 2 - it used to be thrown outside main's try block, which
    // ended the program in abort(), 0xC0000409 on Windows)
    try {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            print_usage(stdout);
            return 0;
        }
        auto val = [&](const char* name) -> std::string {
            if (++i >= argc) throw std::runtime_error(std::string(name) + ": a value expected");
            return argv[i];
        };
        if (a == "--gguf" || a == "--model" || a == "-m") gguf = val(a.c_str());
        else if (a == "--prompt-ids") ids_file = val("--prompt-ids");
        else if (a == "--prompt") {
            prompt = val("--prompt");
            print_text = true;
        } else if (a == "--tokenize-bin") tok_bin = val("--tokenize-bin");
        else if (a == "--n-predict") n_predict = std::atoi(val("--n-predict").c_str());
        else if (a == "--ctx" || a == "--max-context") opt.ctx = std::atoi(val(a.c_str()).c_str());
        else if (a == "--prefill-chunk") opt.prefill_chunk = std::atoi(val("--prefill-chunk").c_str());
        else if (a == "--prefill-block") opt.prefill_block = std::atoi(val("--prefill-block").c_str());
        else if (a == "--no-ep") opt.ep_prefill = false;
        else if (a == "--ep") opt.ep_prefill = true;
        else if (a == "--expert-vram-gib") opt.expert_vram_gib = std::atof(val("--expert-vram-gib").c_str());
        else if (a == "--pin-ram-gib") opt.pin_ram_gib = std::atof(val("--pin-ram-gib").c_str());
        else if (a == "--gpus" || a == "--device") opt.gpus = parse_ints(val(a.c_str()));
        else if (a == "--layer-split") opt.layer_split = parse_ints(val("--layer-split"));
        else if (a == "--tp") {
            opt.tp = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                const std::string v = val("--tp");
                if (v != "auto") opt.tp_heads = parse_ints(v);
            }
        }
        else if (a == "--offload") {
            const std::string m = val("--offload");
            if (m == "auto") opt.offload = ling::OffloadMode::kAuto;
            else if (m == "gpu") opt.offload = ling::OffloadMode::kGpu;
            else if (m == "mix") opt.offload = ling::OffloadMode::kMix;
            else if (m == "cpu") opt.offload = ling::OffloadMode::kCpu;
            else throw std::runtime_error("unknown --offload " + m);
        } else if (a == "--mix-k-gpu") opt.mix_k_gpu = std::atoi(val("--mix-k-gpu").c_str());
        else if (a == "--cpu-threads") opt.cpu_threads = std::atoi(val("--cpu-threads").c_str());
        else if (a == "--kv") {
            const std::string m = val("--kv");
            if (m == "fp16" || m == "f16") { opt.kv_q8 = false; opt.kv_fmt = ling::KvFmt::Legacy; }
            else if (m == "q8" || m == "int8") { opt.kv_q8 = true; opt.kv_fmt = ling::KvFmt::Legacy; }
            else if (m == "nvfp4") { opt.kv_q8 = false; opt.kv_fmt = ling::KvFmt::NVFP4; }
            else if (m == "rk4v4") { opt.kv_q8 = false; opt.kv_fmt = ling::KvFmt::RK4V4; }
            else throw std::runtime_error("unknown --kv " + m);
        } else if (a == "--no-graph") opt.use_graph = false;
        else if (a == "--no-cache-warm") opt.cache_warm = false;
        else if (a == "--rope-scaling") rope_scaling_json = val("--rope-scaling");
        else if (a == "--mtp") opt.load_mtp = true;
        else if (a == "--mtp-catchup") {
            const std::string v = val("--mtp-catchup");
            if (v == "kv") opt.mtp_catchup_kv = true;
            else if (v == "full") opt.mtp_catchup_kv = false;
            else throw std::runtime_error("unknown --mtp-catchup " + v);
        }
        else if (a == "--mtp-check") {
            opt.load_mtp = true;
            mtp_check = true;
        } else if (a == "--spec-k") {
            const std::string v = val("--spec-k");
            if (v == "auto") {
                spec_k = -1;
                opt.load_mtp = true;
            } else {
                spec_k = std::max(0, std::min(ling::Model::kMaxWin - 1, std::atoi(v.c_str())));
                if (spec_k > 0) opt.load_mtp = true;
            }
        } else if (a == "--draft-floor") {
            draft_floor = (float) std::atof(val("--draft-floor").c_str());
        } else if (a == "--mmproj") {
            opt.mmproj_path = val("--mmproj");
        } else if (a == "--mmi1") {
            mmi1_file = val("--mmi1");
        } else if (a == "--image") {
            image_file = val("--image");
        } else if (a == "--vision-dump-emb") {
            vision_dump_emb = val("--vision-dump-emb");
        } else if (a == "--serve") {
            serve_mode = true;
        } else if (a == "--drafting") {
            const ling::drafting::Choice d = ling::drafting::parse(val("--drafting"));
            if (d.known) {
                spec_k = d.spec_k;
                if (d.load_mtp) opt.load_mtp = true;
                draft_measure = d.measure;
            }
        } else if (a == "--vision") {
            const std::string v = val("--vision");
            if (v == "off" || v == "0") opt.mmproj_path.clear();
        } else if (a == "--reserve-gb") opt.reserve_gb = std::atof(val("--reserve-gb").c_str());
        else if (a == "--ram-cap-gib") opt.ram_cap_gib = std::atof(val("--ram-cap-gib").c_str());
        else if (a == "--repeatable") opt.repeatable = true;
        else if (a == "--lane-parity") opt.lane_parity = true;
        else if (a == "--no-promo") opt.no_promo = true;
        else if (a == "--auto-sort-gpus") opt.auto_sort_gpus = true;
        else if (a == "--no-auto-sort-gpus") opt.auto_sort_gpus = false;
        else if (a == "--direct") opt.direct_io = true;
        else if (a == "--no-direct") opt.direct_io = false;
        else if (a == "--recalibrate") opt.recalibrate = true;
        else if (a == "--no-profile") opt.no_profile = true;
        else if (a == "--profile") opt.profile_path = val("--profile");
        else if (a == "--profile-out") opt.profile_out = val("--profile-out");
        else if (a == "--cal-file") opt.cal_file = val("--cal-file");
        else if (a == "--restore-dir") opt.restore_dir = val("--restore-dir");
        else if (a == "--restore-dir-max-mb") opt.restore_dir_max_mb = (size_t) std::max(0, std::atoi(val("--restore-dir-max-mb").c_str()));
        else if (a == "--lookahead") {
            const std::string v = val("--lookahead");
            opt.lookahead = (v == "on" || v == "1") ? 1 : (v == "off" || v == "0" ? 0 : -1);
        }
        else if (a == "--lookup-min-gram") {
            const std::string v = val("--lookup-min-gram");
            size_t used = 0; long n = std::stol(v, &used);
            if (used != v.size() || n < 2 || n > 16) throw std::runtime_error("invalid --lookup-min-gram " + v);
            opt.lookup_min_gram = (int) n;
        }
        else if (a == "--lookup") {
            const std::string v = val("--lookup");
            lookup_mode = (v == "on" || v == "1") ? 1 : (v == "off" || v == "0" ? 0 : -1);
        } else if (a == "--draft-cum") draft_cum = (float) std::atof(val("--draft-cum").c_str());
        else if (a == "--prefill") (void) val("--prefill");  // accepted for contract compatibility
        else if (a == "--bench-lane") bench_lane = true;
        else if (a == "--dump-decode-logits") dump_decode_logits = val("--dump-decode-logits");
        else if (a == "--temp") temp = (float) std::atof(val("--temp").c_str());
        else if (a == "--top-k") top_k = std::atoi(val("--top-k").c_str());
        else if (a == "--top-p") top_p = (float) std::atof(val("--top-p").c_str());
        else if (a == "--seed") seed = (unsigned) std::strtoul(val("--seed").c_str(), nullptr, 10);
        else if (a == "--print-text") print_text = true;
        else if (a == "--no-stop") no_stop = true;
        else throw std::runtime_error("unknown argument " + a);
    }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "maya-ling: %s\n", e.what());
        print_usage(stderr);
        return 2;
    }

    if (!rope_scaling_json.empty()) {
        if (!ling::parse_rope_scaling(rope_scaling_json, opt.rope)) {
            std::fprintf(stderr, "maya-ling: invalid rope scaling JSON: %s\n", rope_scaling_json.c_str());
            return 2;
        }
    }

    if (bench_lane) {
        const bool ok = ling::par::bench_lane_verify(300);
        return ok ? 0 : 1;
    }
    log_env_settings();
    if (gguf.empty() || (!serve_mode && ids_file.empty() && prompt.empty() && vision_dump_emb.empty())) {
        print_usage(stderr);
        return 1;
    }

    if (const char* sd = std::getenv("LING_SEAM_DIR")) opt.seam_dir = sd;

    // One engine per KV directory.  Resolve the same root kv_store uses:
    // MAYA_LING_PAGING_DIR wins, otherwise --restore-dir.  flock is released by
    // the kernel even on SIGKILL, so a crashed engine cannot leave a stale lock.
    std::string kv_root;
    if (const char* pd = std::getenv("MAYA_LING_PAGING_DIR"); pd && *pd) kv_root = pd;
    else kv_root = opt.restore_dir;
    ling::KvDirLock kv_lock;
    if (!kv_root.empty()) {
        std::string lock_err;
        if (!kv_lock.acquire(kv_root, lock_err)) {
            std::fprintf(stderr, "maya-ling: %s\n", lock_err.c_str());
            return 2;
        }
        std::fprintf(stderr, "ling kv-store: locked %s\n", kv_root.c_str());
    }

    try {
        const auto t_load0 = std::chrono::steady_clock::now();
        ling::Model model(gguf, opt);
        const double load_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::fprintf(stderr, "%s\nload: %.2f s\n", model.info().c_str(), load_s);
        print_mem(opt.gpus);
        if (serve_mode)
            return serve_loop(model, spec_k, draft_floor, draft_cum, lookup_mode, opt.recalibrate, draft_measure);

        if (!vision_dump_emb.empty()) {
            const ling::VisionGeo* vg = model.vision();
            if (!vg) throw std::runtime_error("--vision-dump-emb requires --mmproj PATH");
            CliPic pic;
            std::string verr;
            if (!mmi1_file.empty()) {
                std::vector<CliPic> vp;
                if (!read_mmi1_file(mmi1_file, vp, verr) || vp.empty()) throw std::runtime_error(verr);
                pic = std::move(vp[0]);
            } else if (!image_file.empty()) {
                if (!read_ppm_or_image(image_file, *vg, pic, verr)) throw std::runtime_error(verr);
            } else {
                throw std::runtime_error("--vision-dump-emb requires --image or --mmi1");
            }
            std::vector<float> rows;
            const auto tv0 = std::chrono::steady_clock::now();
            if (!model.encode_image(pic.rgb.data(), pic.width, pic.height, rows, verr, pic.hash)) throw std::runtime_error(verr);
            const double vms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count() * 1e3;
            std::ofstream of(vision_dump_emb, std::ios::binary);
            of.write((const char*) rows.data(), (std::streamsize) (rows.size() * sizeof(float)));
            std::fprintf(stderr, "vision: %dx%d -> %zu tokens (%zu floats) in %.1f ms (room=%s)\n",
                         pic.width, pic.height, rows.size() / (size_t) model.cfg().n_embd, rows.size(), vms,
                         model.vision_room());
            return 0;
        }

        std::vector<int> ids = !ids_file.empty() ? read_ids(ids_file) : tokenize(tok_bin, gguf, prompt);

        if (!mmi1_file.empty() || !image_file.empty()) {
            const ling::VisionGeo* vg = model.vision();
            if (!vg) throw std::runtime_error("--image / --mmi1 requires --mmproj PATH");
            std::vector<CliPic> pics;
            std::string verr;
            if (!mmi1_file.empty()) {
                if (!read_mmi1_file(mmi1_file, pics, verr)) throw std::runtime_error(verr);
            } else {
                CliPic pic;
                if (!read_ppm_or_image(image_file, *vg, pic, verr)) throw std::runtime_error(verr);
                // Expand single <|image_pad|> placeholder in ids if present; otherwise insert <|vision_start|>...<|vision_end|> before user text
                const int ntok = vg->tokens(pic.width, pic.height);
                std::vector<int> expanded;
                bool found = false;
                for (size_t k = 0; k < ids.size(); ++k) {
                    if (!found && ids[k] == vg->image_token) {
                        pic.start = (int64_t) expanded.size();
                        for (int j = 0; j < ntok; ++j) expanded.push_back(vg->image_token);
                        found = true;
                    } else {
                        expanded.push_back(ids[k]);
                    }
                }
                if (!found) {
                    // Wrap with standard Ling chat template if raw prompt was passed
                    expanded.clear();
                    expanded.push_back(vg->image_start);
                    pic.start = (int64_t) expanded.size();
                    for (int j = 0; j < ntok; ++j) expanded.push_back(vg->image_token);
                    expanded.push_back(vg->image_end);
                    expanded.insert(expanded.end(), ids.begin(), ids.end());
                }
                ids = std::move(expanded);
                pics.push_back(std::move(pic));
            }
            std::vector<ling::Model::Image> mimgs;
            for (const auto& q : pics) {
                ling::Model::Image im;
                im.start = q.start;
                im.width = q.width;
                im.height = q.height;
                const auto tv0 = std::chrono::steady_clock::now();
                if (!model.encode_image(q.rgb.data(), q.width, q.height, im.rows, verr, q.hash)) throw std::runtime_error(verr);
                const double vms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count() * 1e3;
                std::fprintf(stderr, "vision: %dx%d (%zu tok) encoded in %.1f ms (room=%s)\n",
                             q.width, q.height, im.rows.size() / (size_t) model.cfg().n_embd, vms, model.vision_room());
                mimgs.push_back(std::move(im));
            }
            model.set_images(std::move(mimgs));
        }
        if (ids.empty()) throw std::runtime_error("empty prompt");
        if ((int) ids.size() + n_predict > opt.ctx) throw std::runtime_error("sequence does not fit --ctx");

        const ling::Config& c = model.cfg();
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= c.vocab) {
                throw std::runtime_error("prompt token id " + std::to_string(ids[i]) + " at index " +
                                         std::to_string(i) + " out of range [0, " + std::to_string(c.vocab) + ")");
            }
        }
        const char* lo = std::getenv("LING_LOGITS_OUT");
        FILE* lf = lo != nullptr ? std::fopen(lo, "wb") : nullptr;
        if (lo != nullptr && lf == nullptr) throw std::runtime_error(std::string("cannot open ") + lo);

        if (mtp_check) {
            const char* mlo = std::getenv("LING_MTP_LOGITS_OUT");
            FILE* mlf = mlo != nullptr ? std::fopen(mlo, "wb") : nullptr;
            std::vector<float> h_log((size_t) c.vocab);
            float* d_hn_copy = nullptr;
            cudaSetDevice(model.output_dev());
            cudaMalloc(&d_hn_copy, (size_t) c.n_embd * 4);
            for (size_t t = 0; t < ids.size(); ++t) {
                const float* lg = model.step(ids[t], (int) t);
                if (lf != nullptr) {
                    cudaMemcpyAsync(h_log.data(), lg, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                                    model.output_stream());
                    cudaStreamSynchronize(model.output_stream());
                    std::fwrite(h_log.data(), 4, (size_t) c.vocab, lf);
                }
                if (t + 1 < ids.size()) {
                    cudaMemcpyAsync(d_hn_copy, model.last_h_nextn(), (size_t) c.n_embd * 4, cudaMemcpyDeviceToDevice,
                                    model.output_stream());
                    const float* mlg = model.mtp_step(d_hn_copy, ids[t + 1], (int) t + 1);
                    if (mlf != nullptr) {
                        cudaMemcpyAsync(h_log.data(), mlg, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                                        model.output_stream());
                        cudaStreamSynchronize(model.output_stream());
                        std::fwrite(h_log.data(), 4, (size_t) c.vocab, mlf);
                    }
                }
            }
            cudaFree(d_hn_copy);
            if (mlf != nullptr) std::fclose(mlf);
            if (lf != nullptr) std::fclose(lf);
            std::fprintf(stderr, "mtp-check: completed %zu trunk + %zu MTP positions\n", ids.size(),
                         ids.size() > 0 ? ids.size() - 1 : 0);
            return 0;
        }

        std::vector<float> all_logits;
        const auto t_pf0 = std::chrono::steady_clock::now();
        const float* logits = model.prefill(ids.data(), (int) ids.size(), 0, lf != nullptr ? &all_logits : nullptr);
        cudaSetDevice(model.output_dev());
        cudaStreamSynchronize(model.output_stream());
        FILE* dlf = !dump_decode_logits.empty() ? std::fopen(dump_decode_logits.c_str(), "wb") : nullptr;
        auto dump_one_logit = [&](const float* dev_lg) {
            if (dlf == nullptr) return;
            std::vector<float> hlg((size_t) c.vocab);
            cudaSetDevice(model.output_dev());
            cudaMemcpyAsync(hlg.data(), dev_lg, (size_t) c.vocab * sizeof(float), cudaMemcpyDeviceToHost,
                            model.output_stream());
            cudaStreamSynchronize(model.output_stream());
            std::fwrite(hlg.data(), sizeof(float), (size_t) c.vocab, dlf);
        };
        dump_one_logit(logits);
        const double pf_total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
        const double warm_s = model.last_warm_s();
        const double pf_compute_s = std::max(1e-6, pf_total_s - warm_s);
        std::fprintf(stderr, "prompt: %zu tokens in %.3f s (%.1f t/s; compute %.3f s = %.1f t/s, cache warm %.3f s)\n",
                     ids.size(), pf_total_s, (double) ids.size() / pf_total_s, pf_compute_s,
                     (double) ids.size() / pf_compute_s, warm_s);
        if (lf != nullptr && !all_logits.empty()) {
            std::fwrite(all_logits.data(), 4, all_logits.size(), lf);
        }

        std::vector<int> out;
        std::vector<float> h_logits;
        if (temp > 0.0f || lf != nullptr) h_logits.resize((size_t) c.vocab);
        std::mt19937 rng(seed);
        int pos = (int) ids.size();
        unsigned long long spec_drafted = 0, spec_accepted = 0, spec_steps = 0;
        const bool use_spec = (spec_k != 0) && model.has_mtp() && lf == nullptr;
        const auto t_dec0 = std::chrono::steady_clock::now();

        auto pick_token = [&](const float* lg_row) -> int {
            if (temp <= 0.0f) return model.argmax_logits(lg_row);
            cudaSetDevice(model.output_dev());
            cudaMemcpyAsync(h_logits.data(), lg_row, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                            model.output_stream());
            cudaStreamSynchronize(model.output_stream());
            return sample_host(h_logits, temp, top_k, top_p, rng);
        };
        auto emit_tok = [&](int tok) -> bool {
            if (!no_stop && c.is_stop_id(tok)) return false;
            out.push_back(tok);
            if (print_text) {
                const std::string piece = model.detokenize_one(tok);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            }
            return true;
        };

        if (!use_spec) {
            for (int g = 0; g < n_predict; ++g) {
                const int next_id = pick_token(logits);
                if (!emit_tok(next_id)) break;
                if (g + 1 < n_predict || lf != nullptr || dlf != nullptr) {
                    logits = model.step(next_id, pos++);
                    dump_one_logit(logits);
                    if (lf != nullptr) {
                        cudaSetDevice(model.output_dev());
                        cudaMemcpyAsync(h_logits.data(), logits, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                                        model.output_stream());
                        cudaStreamSynchronize(model.output_stream());
                        std::fwrite(h_logits.data(), 4, (size_t) c.vocab, lf);
                    }
                }
            }
        } else {
            // Adaptive speculative window controller (Playbook ch. 08: Extra streak + break-even backoff)
            const bool auto_spec = (spec_k < 0);
            const bool high_vram = model.vram_res_frac() >= 0.65;
            const int base_k = auto_spec ? (high_vram ? 1 : 2) : spec_k;
            const int max_k_lim = auto_spec ? 2 : spec_k;
            const float f0 = auto_spec ? 0.25f : 0.0f;
            int streak = 0, pause = 0, wait_p = 16;
            double acc_ema = 0.65;

            int cur_tok = pick_token(logits);
            bool alive = (n_predict > 0) && emit_tok(cur_tok);
            std::vector<int> drafts;
            std::vector<float> confs;
            while (alive && (int) out.size() < n_predict && pos < opt.ctx - 1) {
                const int rem = std::min(n_predict - (int) out.size(), opt.ctx - 1 - pos);
                int want_k = base_k;
                if (auto_spec) {
                    if (pause > 0) {
                        --pause;
                        want_k = 0;
                    } else {
                        want_k = std::min(max_k_lim, base_k + (streak >= 2 ? 1 : 0));
                    }
                }
                want_k = std::min(want_k, std::min(ling::Model::kMaxWin - 1, rem - 1));
                drafts.clear();
                if (want_k > 0) {
                    model.mtp_draft(cur_tok, pos, want_k, draft_floor, drafts, confs, f0);
                }
                const int K = (int) drafts.size();
                if (K == 0) {
                    logits = model.step(cur_tok, pos++);
                dump_one_logit(logits);
                    cur_tok = pick_token(logits);
                    alive = emit_tok(cur_tok);
                    ++spec_steps;
                    continue;
                }
                int win_toks[ling::Model::kMaxWin];
                win_toks[0] = cur_tok;
                for (int i = 0; i < K; ++i) win_toks[1 + i] = drafts[(size_t) i];
                const int W = 1 + K;
                const float* wlogits = model.step_window(win_toks, W, pos);

                int pred[ling::Model::kMaxWin];
                if (temp <= 0.0f) {
                    model.argmax_rows(wlogits, W, pred);
                } else {
                    for (int t = 0; t < W; ++t) pred[t] = pick_token(wlogits + (size_t) t * c.vocab);
                }

                int kept = 0;
                while (kept < K && pred[kept] == drafts[(size_t) kept]) ++kept;
                const int n_accept = 1 + kept;  // trunk positions [pos .. pos + kept] accepted
                model.commit_window(n_accept, W, pos, win_toks);
                pos += n_accept;

                spec_drafted += (unsigned long long) K;
                spec_accepted += (unsigned long long) kept;
                ++spec_steps;

                if (auto_spec) {
                    streak = (kept == K) ? (streak + 1) : 0;
                    const double step_rate = (double) kept / (double) K;
                    acc_ema = 0.85 * acc_ema + 0.15 * step_rate;
                    const double be = 0.25;
                    if (acc_ema < be) {
                        pause = wait_p;
                        wait_p = std::min(wait_p * 2, 128);
                        acc_ema = 0.55;
                    } else if (kept > 0) {
                        wait_p = 16;
                    }
                }

                // Emit accepted drafts + bonus token pred[kept]
                for (int i = 0; i < kept && (int) out.size() < n_predict; ++i) {
                    alive = emit_tok(drafts[(size_t) i]);
                    if (!alive) break;
                }
                if (!alive || (int) out.size() >= n_predict) break;
                cur_tok = pred[kept];
                alive = emit_tok(cur_tok);
            }
        }
        cudaSetDevice(model.output_dev());
        cudaStreamSynchronize(model.output_stream());
        const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        if (print_text && !out.empty()) {
            std::printf("\n");
            std::fflush(stdout);
        }

        if (!out.empty()) {
            std::fprintf(stderr, "decode: %zu tokens in %.3f s (%.2f t/s)\n", out.size(), dec_s,
                         dec_s > 0.0 ? (double) out.size() / dec_s : 0.0);
            if (!print_text) {
                std::printf("ids:");
                for (int id : out) std::printf(" %d", id);
                std::printf("\n");
            }
        }

        if (use_spec && spec_steps > 0) {
            std::fprintf(stderr, "speculative (MTP): %llu/%llu drafts accepted (%.1f%%), avg %.2f tok/step (%llu steps)\n",
                         spec_accepted, spec_drafted,
                         spec_drafted > 0 ? 100.0 * (double) spec_accepted / (double) spec_drafted : 0.0,
                         (double) out.size() / (double) spec_steps, spec_steps);
        }
        const ling::TierStats st = model.stats();
        if (st.picks > 0) {
            std::fprintf(stderr,
                         "expert tier (decode): %llu/%llu VRAM hits (%.1f%%), %llu copied, %llu admitted, %llu cpu-lane\n",
                         st.vram_hits, st.picks, 100.0 * (double) st.vram_hits / (double) st.picks, st.copied,
                         st.admitted, st.cpu_lane);
        }
        if (int ke = hy4::k::errors(); ke > 0)
            std::fprintf(stderr, "WARNING: %d kernel launch errors (%s)\n", ke, hy4::k::first_fault().c_str());
        if (lf != nullptr) std::fclose(lf);
        if (dlf != nullptr) std::fclose(dlf);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "maya-ling: %s\n", e.what());
        return 1;
    }
    return 0;
}
