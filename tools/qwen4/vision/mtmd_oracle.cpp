// Project Maya - qwen4moe
//
// mtmd_oracle.cpp: the libmtmd oracle of the qwen4moe vision tests.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
//
// The program links libmtmd and libllama of that commit (a CPU build) and runs the tiny Qwen3-VL tower of
// tests/maya-core/vision/mmproj-q4vis-tiny-f32.gguf with the tiny text model q4tiny-full (bench/qwen4moe, made by
// tools/qwen4/make_tiny_gguf.py) through the public mtmd API only, with pinned settings. Its inputs are the fixed
// pictures of tests/maya-core/vision/q4v_pictures.h. It writes, in the Q4O1 format of tests/maya-core/q4o.h:
//   --golden DIR   the compact goldens of tests/maya-core/vision: per case <case>.q4o (preprocessed size, token grid,
//                  output embeddings, eval-callback activations at a few probe rows; for the e2e picture also the
//                  GELU inputs whole) and the resized RGB bytes
//                  (<case>.rgb, or <case>.f<frame>.rgb for a clip), and e2e.q4o (a text + picture + text prompt on
//                  the text model: tokens, the positions mtmd assigned, logits after the picture)
//   --out DIR      full dumps for debugging: <case>.full.q4o with every named tensor of the tower graph, whole
//                  (cases up to 4096 patches), and the normalized input planes
// tests/maya-core/vision/README.md documents every record. With --refuse FILE it also checks that mtmd refuses FILE
// (the deepstack mmproj, plan 2.2c) next to the text model, and prints llama.cpp's message.
//
// The resized RGB bytes are not in the public API: the eval callback reads the graph input "inp_raw" (planar,
// normalized floats) when the first node that uses it runs, and every float is mapped back to the one byte value u
// with ((float) u / 255.0f - mean[c]) / std[c] equal to it bit for bit (mean and std from the mmproj); the program
// fails if a float has no such byte.
//
// Settings (fixed unless an option changes them): CPU only (use_gpu = false), 2 threads, flash attention off in the
// tower and in the text model, no warmup, the token limits from the mmproj (Qwen3-VL defaults: 8 to 4096 tokens),
// text context n_ctx 256 with n_batch = n_ubatch = 128, F32 K and V cache, no weight repacking, and
// LLAMA_ATTN_ROT_DISABLE=1. Every case is encoded twice, once without the eval callback asking for any tensor and once
// collecting, and the program fails unless both give the same bytes. Running it again, with any thread count, gives
// the same files (checked with 1, 2 and 3 threads); --fa changes the numbers (K and V go through F16).

#include "mtmd.h"
#include "mtmd-helper.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include "q4o.h"
#include "vision/q4v_pictures.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------------------------------------------------
// fixed inputs

// the end-to-end prompt, tokenized by mtmd_tokenize with add_special = false and parse_special = true; the marker
// becomes <|vision_start|> (picture) <|vision_end|>
const char * const k_e2e_text =
    "<|im_start|>user\nLook: <__media__> What is it?<|im_end|>\n<|im_start|>assistant\n";
const char * const k_e2e_case  = "nonsquare";
constexpr int      k_e2e_steps = 8;     // greedy tokens decoded after the prompt
// the case whose GELU inputs (ffn_up_b-<l> and the merger's ffn_up_b) are also stored whole, every row, as
// chunk0.gelu_in.<name>: the tests replay libmtmd's F16 rounding of those inputs (their forced mode), and this case's
// rows are the picture of e2e.q4o
const char * const k_gelu_case = k_e2e_case;
constexpr uint32_t k_n_ctx     = 256;
constexpr int      k_n_batch   = 128;   // n_batch = n_ubatch of the text context, and the image decode batch

// a source of k_clip_fps frames per second for mtmd_get_video_config
constexpr float k_clip_fps = 2.0f;

// cases with more output tokens keep every k_sparse_step-th row of the embeddings (and the last), not all of them
constexpr int64_t k_sparse_rows = 1024;
constexpr int64_t k_sparse_step = 64;

// eval-callback base names (without the "-<layer>" suffix) kept at the probe rows in the goldens. The merger's
// ffn_up_b and ffn_gelu have no suffix. Left out: norm_w (the LayerNorm product before its bias, named twice per
// layer), Qcur and Kcur (views of the QKV product before RoPE; Vcur is kept), ffn_up and ffn_down (products before
// their biases); the full dumps of --out have them all.
const std::set<std::string> k_probe_names = {
    "patch_bias", "inp_pos_emb",
    "ln1", "Vcur", "Qcur_rope", "Kcur_rope", "kqv_out", "attn_out", "ffn_inp", "ffn_inp_normed",
    "ffn_up_b", "ffn_gelu", "ffn_out", "layer_out",
    "norm_b",  // only the post-LayerNorm keeps this name (norm_b-<n_layer>); the layer norms are renamed ln1 and
               // ffn_inp_normed
};

// ---------------------------------------------------------------------------------------------------------------------
// errors and logging

[[noreturn]] void fail(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "mtmd_oracle: error: ");
    std::vfprintf(stderr, fmt, ap);
    std::fprintf(stderr, "\n");
    va_end(ap);
    std::exit(1);
}

bool           g_verbose  = false;
ggml_log_level g_last_lvl = GGML_LOG_LEVEL_NONE;
std::string    g_errors;  // every error-level line since the last clear

void log_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_CONT) {
        level = g_last_lvl;
    } else {
        g_last_lvl = level;
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        g_errors += text;
    }
    if (g_verbose || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// settings

struct settings {
    std::string              model;
    std::string              mmproj;
    std::string              refuse;
    std::string              golden;
    std::string              out;
    std::vector<std::string> cases;
    int                      threads = 2;
    bool                     fa      = false;
    bool                     e2e     = true;
};

void usage() {
    std::fprintf(stderr,
        "usage: mtmd_oracle --model TEXT.gguf --mmproj MMPROJ.gguf [--golden DIR] [--out DIR] [options]\n"
        "options:\n"
        "  --cases LIST     comma list of square,nonsquare,small,large,clip (default: all)\n"
        "  --no-e2e         skip the text + picture + text run (e2e.q4o)\n"
        "  --refuse FILE    check that mtmd_init_from_file refuses FILE with the text model\n"
        "  --threads N      default 2\n"
        "  --fa             flash attention on in the tower and the text model (default off)\n"
        "  --verbose        print the llama.cpp and mtmd log\n");
}

std::vector<std::string> split_list(const std::string & s) {
    std::vector<std::string> out;
    size_t b = 0;
    while (b <= s.size()) {
        const size_t e = s.find(',', b);
        const std::string item = s.substr(b, e == std::string::npos ? std::string::npos : e - b);
        if (!item.empty()) {
            out.push_back(item);
        }
        if (e == std::string::npos) {
            break;
        }
        b = e + 1;
    }
    return out;
}

int parse_int(const std::string & s, const char * what) {
    char * end = nullptr;
    errno = 0;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (s.empty() || *end != '\0' || errno != 0 || v < INT32_MIN || v > INT32_MAX) {
        fail("bad %s '%s'", what, s.c_str());
    }
    return (int) v;
}

settings parse_args(int argc, char ** argv) {
    settings s;
    for (const q4v::picture_case & c : q4v::cases()) {
        s.cases.push_back(c.name);
    }
    auto value = [&](int & i) -> std::string {
        if (i + 1 >= argc) {
            fail("%s needs a value", argv[i]);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model") {
            s.model = value(i);
        } else if (a == "--mmproj") {
            s.mmproj = value(i);
        } else if (a == "--refuse") {
            s.refuse = value(i);
        } else if (a == "--golden") {
            s.golden = value(i);
        } else if (a == "--out") {
            s.out = value(i);
        } else if (a == "--cases") {
            s.cases = split_list(value(i));
            for (const std::string & c : s.cases) {
                if (q4v::find_case(c) == nullptr) {
                    fail("unknown case '%s'", c.c_str());
                }
            }
        } else if (a == "--no-e2e") {
            s.e2e = false;
        } else if (a == "--threads") {
            s.threads = parse_int(value(i), "--threads");
            if (s.threads < 1) {
                fail("--threads must be at least 1");
            }
        } else if (a == "--fa") {
            s.fa = true;
        } else if (a == "--verbose") {
            g_verbose = true;
        } else if (a == "-h" || a == "--help") {
            usage();
            std::exit(0);
        } else {
            usage();
            fail("unknown option '%s'", a.c_str());
        }
    }
    if (s.model.empty() || s.mmproj.empty()) {
        usage();
        fail("--model and --mmproj are required");
    }
    if (s.e2e && q4v::find_case(k_e2e_case) != nullptr &&
        std::find(s.cases.begin(), s.cases.end(), std::string(k_e2e_case)) == s.cases.end()) {
        s.cases.push_back(k_e2e_case);  // e2e compares its embeddings with this case
    }
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------
// small helpers

std::string base_name(const std::string & n) {
    const size_t p = n.rfind('-');
    if (p == std::string::npos || p == 0 || p + 1 >= n.size()) {
        return n;
    }
    for (size_t i = p + 1; i < n.size(); ++i) {
        if (!std::isdigit((unsigned char) n[i])) {
            return n;
        }
    }
    return n.substr(0, p);
}

// true for a name set by the tower graph, false for the names ggml derives ("x (view)", "x (reshaped)", ...)
bool is_graph_name(const char * name) {
    if (name == nullptr || name[0] == '\0') {
        return false;
    }
    const std::string n = name;
    if (n.find(" (") != std::string::npos || n[0] == ' ' || n[0] == '(') {
        return false;
    }
    if (n.rfind("node_", 0) == 0 || n.rfind("leaf_", 0) == 0) {
        return false;
    }
    return true;
}

bool is_host(const ggml_tensor * t) {
    const ggml_tensor * owner = t->view_src ? t->view_src : t;
    return t->data != nullptr && owner->buffer != nullptr && ggml_backend_buffer_is_host(owner->buffer);
}

// every element of t in ggml order (ne0 fastest), through the strides, as float
std::vector<float> read_all(const ggml_tensor * t) {
    std::vector<float> v((size_t) ggml_nelements(t));
    const char * base = (const char *) t->data;
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const char * p = base + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
                    float f;
                    if (t->type == GGML_TYPE_F16) {
                        ggml_fp16_t h;
                        std::memcpy(&h, p, sizeof(h));
                        f = ggml_fp16_to_fp32(h);
                    } else if (t->type == GGML_TYPE_I32) {
                        int32_t x;
                        std::memcpy(&x, p, 4);
                        f = (float) x;
                    } else {
                        std::memcpy(&f, p, 4);
                    }
                    v[k++] = f;
                }
            }
        }
    }
    return v;
}

// ggml dims, outermost first, without the trailing ones
std::vector<uint64_t> dims_of(const ggml_tensor * t) {
    std::vector<uint64_t> d;
    const int nd = ggml_n_dims(t);
    for (int i = nd - 1; i >= 0; --i) {
        d.push_back((uint64_t) t->ne[i]);
    }
    return d;
}

bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return INFINITY;
    }
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs((double) a[i] - (double) b[i]));
    }
    return m;
}

bool all_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

int argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[best]) {
            best = i;
        }
    }
    return best;
}

void add_scalar(q4o::file & f, const std::string & name, int32_t v) {
    f.add_i32(name, {}, &v);
}

std::string join_path(const std::string & dir, const std::string & file) {
    return (std::filesystem::path(dir) / file).string();
}

void write_bytes(const std::string & path, const std::vector<uint8_t> & bytes) {
    std::ofstream o(path, std::ios::binary | std::ios::trunc);
    o.write((const char *) bytes.data(), (std::streamsize) bytes.size());
    if (!o) {
        fail("cannot write '%s'", path.c_str());
    }
}

void write_q4o(const std::string & dir, const std::string & name, const q4o::file & f) {
    if (dir.empty()) {
        return;
    }
    const std::string path = join_path(dir, name);
    try {
        q4o::write(path, f);
    } catch (const std::exception & e) {
        fail("%s", e.what());
    }
    std::printf("  wrote %s (%zu records)\n", path.c_str(), f.records.size());
}

// ---------------------------------------------------------------------------------------------------------------------
// mmproj normalization constants (clip.vision.image_mean / image_std)

struct norm_consts {
    float mean[3];
    float std[3];
};

norm_consts read_norm(const std::string & mmproj) {
    gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(mmproj.c_str(), gp);
    if (g == nullptr) {
        fail("cannot read '%s' as GGUF", mmproj.c_str());
    }
    norm_consts n{};
    const char * keys[2] = { "clip.vision.image_mean", "clip.vision.image_std" };
    float * dst[2] = { n.mean, n.std };
    for (int k = 0; k < 2; ++k) {
        const int64_t id = gguf_find_key(g, keys[k]);
        if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, id) != GGUF_TYPE_FLOAT32 ||
            gguf_get_arr_n(g, id) != 3) {
            fail("'%s' has no 3-float %s", mmproj.c_str(), keys[k]);
        }
        std::memcpy(dst[k], gguf_get_arr_data(g, id), 3 * sizeof(float));
    }
    gguf_free(g);
    return n;
}

// the byte value u of each normalized float, as mtmd computes it: buf = (float) u / 255.0f; (buf - mean) / std
struct byte_inverter {
    float table[3][256];

    explicit byte_inverter(const norm_consts & n) {
        for (int c = 0; c < 3; ++c) {
            for (int u = 0; u < 256; ++u) {
                volatile float f = (float) u / 255.0f;  // two separate float roundings, as in mtmd_image_f32
                table[c][u] = (f - n.mean[c]) / n.std[c];
            }
            for (int u = 1; u < 256; ++u) {
                if (!(table[c][u] > table[c][u - 1])) {
                    fail("normalization of channel %d is not strictly increasing", c);
                }
            }
        }
    }

    // -1 when no byte value gives exactly v
    int find(int c, float v) const {
        const float * t = table[c];
        const float * p = std::lower_bound(t, t + 256, v);
        if (p == t + 256 || std::memcmp(p, &v, sizeof(float)) != 0) {
            return -1;
        }
        return (int) (p - t);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// the eval-callback collector of the tower

struct collector {
    // off: the callback asks for nothing (the graph runs in one piece); probe: rows k_probe_names at the probe rows;
    // full: every named tensor, whole
    enum class mode { off, probe, full };
    mode m = mode::off;

    int64_t n_patches = 0;
    int64_t n_tokens  = 0;
    std::vector<int32_t> probe_patches;
    std::vector<int32_t> probe_tokens;

    std::vector<q4o::record> items;
    std::vector<std::string> unplaced;  // probe-mode tensors whose rows are neither patches nor tokens

    // probe mode with keep_gelu_inputs: the GELU inputs (ffn_up_b-<l>, ffn_up_b) also whole, in evaluation order
    bool                     keep_gelu_inputs = false;
    std::vector<q4o::record> gelu_inputs;

    // the normalized input planes, read when the first node that uses "inp_raw" is asked for
    std::vector<float>   inp_raw;
    std::vector<int64_t> inp_raw_ne;

    void reset(mode mm) {
        m = mm;
        items.clear();
        unplaced.clear();
        keep_gelu_inputs = false;
        gelu_inputs.clear();
        inp_raw.clear();
        inp_raw_ne.clear();
    }

    void snoop_input(const ggml_tensor * t) {
        if (!inp_raw.empty()) {
            return;
        }
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor * s = t->src[i];
            while (s != nullptr && std::strcmp(s->name, "inp_raw") != 0) {
                s = s->view_src;
            }
            if (s == nullptr) {
                continue;
            }
            if (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s)) {
                fail("inp_raw is not a contiguous F32 tensor");
            }
            inp_raw.resize((size_t) ggml_nelements(s));
            ggml_backend_tensor_get(s, inp_raw.data(), 0, ggml_nbytes(s));
            inp_raw_ne.assign(s->ne, s->ne + 4);
            return;
        }
    }

    bool wants(const ggml_tensor * t) const {
        if (m == mode::off || !is_graph_name(t->name)) {
            return false;
        }
        if (m == mode::probe && !k_probe_names.count(base_name(t->name))) {
            return false;
        }
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_I32) {
            return false;
        }
        return is_host(t);
    }

    void take(const ggml_tensor * t) {
        const std::vector<float> all = read_all(t);
        const std::vector<uint64_t> dims = dims_of(t);
        q4o::record r;
        r.name = t->name;
        r.type = q4o::dtype::f32;
        if (m == mode::full || (keep_gelu_inputs && base_name(t->name) == "ffn_up_b")) {
            q4o::record w = r;
            w.dims = dims;
            w.data.resize(all.size() * 4);
            std::memcpy(w.data.data(), all.data(), w.data.size());
            if (m == mode::full) {
                items.push_back(std::move(w));
                return;
            }
            gelu_inputs.push_back(std::move(w));
        }
        // probe rows along the outermost dimension
        const int64_t outer = (int64_t) dims[0];
        const std::vector<int32_t> * rows = outer == n_patches ? &probe_patches : outer == n_tokens ? &probe_tokens : nullptr;
        if (rows == nullptr) {
            unplaced.push_back(std::string(t->name) + " " + std::to_string(outer));
            return;
        }
        const size_t width = all.size() / (size_t) outer;
        r.dims = dims;
        r.dims[0] = rows->size();
        r.data.resize(rows->size() * width * 4);
        for (size_t k = 0; k < rows->size(); ++k) {
            std::memcpy(r.data.data() + k * width * 4, all.data() + (size_t) (*rows)[k] * width, width * 4);
        }
        items.push_back(std::move(r));
    }

    static bool callback(ggml_tensor * t, bool ask, void * user_data) {
        auto * c = static_cast<collector *>(user_data);
        if (ask) {
            c->snoop_input(t);
            return c->wants(t);
        }
        c->take(t);
        return true;
    }

    // a name evaluated n > 1 times in one graph becomes name#0 .. name#(n-1), in evaluation order
    void make_names_unique() {
        std::map<std::string, int> count;
        for (const auto & r : items) {
            count[r.name]++;
        }
        std::map<std::string, int> seen;
        for (auto & r : items) {
            if (count[r.name] > 1) {
                r.name += "#" + std::to_string(seen[r.name]++);
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// llama.cpp and mtmd set-up

llama_model * load_text_model(const settings & s) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers    = 0;
    mp.use_extra_bufts = false;
    mp.check_tensors   = true;
    mp.load_mtp        = false;
    llama_model * m = llama_model_load_from_file(s.model.c_str(), mp);
    if (m == nullptr) {
        fail("cannot load '%s'", s.model.c_str());
    }
    return m;
}

mtmd_context_params mtmd_params(const settings & s, collector * col) {
    mtmd_context_params p = mtmd_context_params_default();
    p.use_gpu           = false;
    p.print_timings     = false;
    p.n_threads         = s.threads;
    p.flash_attn_type   = s.fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    p.warmup            = false;
    p.image_min_tokens  = -1;  // from the mmproj
    p.image_max_tokens  = -1;
    p.cb_eval           = col != nullptr ? collector::callback : nullptr;
    p.cb_eval_user_data = col;
    return p;
}

llama_context * make_text_ctx(llama_model * m, const settings & s) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = k_n_ctx;
    cp.n_batch         = k_n_batch;
    cp.n_ubatch        = k_n_batch;
    cp.n_seq_max       = 1;
    cp.n_threads       = s.threads;
    cp.n_threads_batch = s.threads;
    cp.flash_attn_type = s.fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k          = GGML_TYPE_F32;
    cp.type_v          = GGML_TYPE_F32;
    cp.no_perf         = true;
    cp.embeddings      = false;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (ctx == nullptr) {
        fail("cannot create a text context");
    }
    return ctx;
}

struct chunks_holder {
    mtmd_input_chunks * c = mtmd_input_chunks_init();
    ~chunks_holder() { mtmd_input_chunks_free(c); }
};

struct bitmaps_holder {
    std::vector<mtmd_bitmap *> b;
    ~bitmaps_holder() {
        for (mtmd_bitmap * x : b) {
            mtmd_bitmap_free(x);
        }
    }
};

// the source frames of a case
std::vector<std::vector<uint8_t>> case_frames(const q4v::picture_case & pc) {
    std::vector<std::vector<uint8_t>> f;
    for (int k = 0; k < pc.n_frames; ++k) {
        f.push_back(q4v::make_picture(pc.key + (uint32_t) k, pc.width, pc.height));
    }
    return f;
}

// tokenize the case's frames, one marker each (frames of a clip are video frames, mergeable)
void tokenize_case(mtmd_context * mctx, const q4v::picture_case & pc, const std::string & text,
                   const std::vector<std::vector<uint8_t>> & frames, chunks_holder & out) {
    bitmaps_holder bm;
    for (const auto & f : frames) {
        mtmd_bitmap * b = mtmd_bitmap_init((uint32_t) pc.width, (uint32_t) pc.height, f.data());
        if (b == nullptr) {
            fail("mtmd_bitmap_init failed");
        }
        if (pc.n_frames > 1) {
            mtmd_bitmap_set_is_video(b, true);
            mtmd_bitmap_set_mergeable(b, true);
        }
        bm.b.push_back(b);
    }
    mtmd_input_text in = { text.c_str(), text.size(), /*add_special =*/ false, /*parse_special =*/ true };
    const int32_t rc = mtmd_tokenize(mctx, out.c, &in, bm.b.data(), bm.b.size());
    if (rc != 0) {
        fail("mtmd_tokenize returned %d for case %s", rc, pc.name);
    }
}

// token grid of an image chunk, from the decoder positions (pos_0 = 0), checking the M-RoPE layout
void chunk_grid(const mtmd_input_chunk * ch, int32_t & gx, int32_t & gy) {
    const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
    const size_t n = mtmd_image_tokens_get_n_tokens(it);
    gx = 0;
    gy = 0;
    for (size_t i = 0; i < n; ++i) {
        const mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(it, 0, i);
        gx = std::max<int32_t>(gx, (int32_t) p.x + 1);
        gy = std::max<int32_t>(gy, (int32_t) p.y + 1);
    }
    for (size_t i = 0; i < n; ++i) {
        const mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(it, 0, i);
        if (p.t != 0 || p.z != 0 || p.x != i % (size_t) gx || p.y != i / (size_t) gx) {
            fail("unexpected decoder position of image token %zu: t %u x %u y %u z %u", i, p.t, p.x, p.y, p.z);
        }
    }
    if ((size_t) gx * (size_t) gy != n) {
        fail("image chunk of %zu tokens has a %d x %d grid", n, gx, gy);
    }
}

std::vector<float> copy_embd(mtmd_context * mctx, size_t n_tokens, int n_embd) {
    const float * e = mtmd_get_output_embd(mctx);
    if (e == nullptr) {
        fail("mtmd_get_output_embd returned null");
    }
    return std::vector<float>(e, e + n_tokens * (size_t) n_embd);
}

// ---------------------------------------------------------------------------------------------------------------------
// the picture cases

struct case_result {
    std::vector<std::vector<float>> embd;  // per image chunk
};

case_result run_case(const settings & s, mtmd_context * mctx, collector & col, const byte_inverter & inv,
                     int n_embd, const q4v::picture_case & pc) {
    std::printf("case %s: %d x %d, %d frame(s) -- %s\n", pc.name, pc.width, pc.height, pc.n_frames, pc.why);
    const std::vector<std::vector<uint8_t>> frames = case_frames(pc);

    std::string text;
    for (int k = 0; k < pc.n_frames; ++k) {
        text += mtmd_default_marker();
    }
    chunks_holder chunks;
    tokenize_case(mctx, pc, text, frames, chunks);

    q4o::file g;  // golden
    q4o::file f;  // full dump
    const int32_t src_size[2] = { pc.width, pc.height };
    g.add_i32("src_size", {2}, src_size);
    add_scalar(g, "n_frames", pc.n_frames);
    std::vector<int64_t> src_fnv;
    for (const auto & fr : frames) {
        src_fnv.push_back((int64_t) q4v::fnv1a64(fr));
    }
    g.add_i64("src_fnv1a64", {(uint64_t) src_fnv.size()}, src_fnv);

    if (pc.n_frames > 1) {
        const mtmd_video_config vc = mtmd_get_video_config(mctx, pc.width, pc.height, pc.n_frames, k_clip_fps);
        const int32_t v[4] = { (int32_t) vc.tmpl, vc.n_frames, vc.frame_width, vc.frame_height };
        g.add_i32("video_config", {4}, v);
        g.add_f32("video_config_fps", {}, &vc.fps);
        std::printf("  mtmd_get_video_config(%d x %d, %d frames, %.1f fps): template %d, fps %.3f, n_frames %d, "
                    "frame %d x %d\n", pc.width, pc.height, pc.n_frames, (double) k_clip_fps, (int) vc.tmpl,
                    (double) vc.fps, vc.n_frames, vc.frame_width, vc.frame_height);
    }

    // the token ids of the text chunks, to show where the picture sits
    std::vector<int32_t> layout;  // per chunk: type (0 text, 1 image) and token count
    case_result res;
    int k_img = 0;
    int frame0 = 0;
    for (size_t ci = 0; ci < mtmd_input_chunks_size(chunks.c); ++ci) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks.c, ci);
        const auto type = mtmd_input_chunk_get_type(ch);
        layout.push_back(type == MTMD_INPUT_CHUNK_TYPE_IMAGE ? 1 : 0);
        layout.push_back((int32_t) mtmd_input_chunk_get_n_tokens(ch));
        if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * t = mtmd_input_chunk_get_tokens_text(ch, &n);
            std::vector<int32_t> ids(t, t + n);
            g.add_i32("text" + std::to_string(ci), {(uint64_t) n}, ids);
            continue;
        }
        if (type != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            fail("case %s: chunk %zu is neither text nor image", pc.name, ci);
        }
        const std::string pre = "chunk" + std::to_string(k_img) + ".";
        const size_t n_tok = mtmd_input_chunk_get_n_tokens(ch);
        int32_t gx = 0;
        int32_t gy = 0;
        chunk_grid(ch, gx, gy);
        const int32_t n_pos = (int32_t) mtmd_input_chunk_get_n_pos(ch);
        if (n_pos != std::max(gx, gy)) {
            fail("case %s: image chunk with a %d x %d grid takes %d positions", pc.name, gx, gy, n_pos);
        }

        // 1. plain encode, the callback asking for nothing
        col.reset(collector::mode::off);
        if (mtmd_encode_chunk(mctx, ch) != 0) {
            fail("mtmd_encode_chunk failed (case %s)", pc.name);
        }
        const std::vector<float> plain = copy_embd(mctx, n_tok, n_embd);
        if (!all_finite(plain)) {
            fail("case %s: non-finite embeddings", pc.name);
        }

        // 2. collecting encode
        const int64_t n_patches = (int64_t) n_tok * 4;
        const bool full = !s.out.empty() && n_patches <= 4096;
        const bool keep_gelu = std::strcmp(pc.name, k_gelu_case) == 0;
        col.reset(full ? collector::mode::full : collector::mode::probe);
        col.keep_gelu_inputs = keep_gelu;
        col.n_patches = n_patches;
        col.n_tokens  = (int64_t) n_tok;
        const int32_t tm = (int32_t) n_tok / 2;
        col.probe_tokens  = { 0, tm, (int32_t) n_tok - 1 };
        col.probe_patches = { 0, 4 * tm + 1, (int32_t) n_patches - 1 };
        if (mtmd_encode_chunk(mctx, ch) != 0) {
            fail("mtmd_encode_chunk failed (case %s, collecting)", pc.name);
        }
        const std::vector<float> embd = copy_embd(mctx, n_tok, n_embd);
        if (!same_bits(plain, embd)) {
            fail("case %s: collecting changed the embeddings (max |diff| %.3g)", pc.name, max_abs_diff(plain, embd));
        }
        if (!col.unplaced.empty()) {
            fail("case %s: rows of %s are neither patches nor tokens", pc.name, col.unplaced[0].c_str());
        }
        col.make_names_unique();

        // 3. the resized bytes
        if (col.inp_raw.empty()) {
            fail("case %s: the eval callback never saw inp_raw", pc.name);
        }
        const int32_t nx = (int32_t) col.inp_raw_ne[0];
        const int32_t ny = (int32_t) col.inp_raw_ne[1];
        const size_t plane = (size_t) nx * (size_t) ny;
        const size_t n_in_frames = col.inp_raw.size() / (plane * 3);
        if (n_in_frames * plane * 3 != col.inp_raw.size() || n_in_frames < 1 || n_in_frames > 2) {
            fail("case %s: inp_raw of %zu floats is not 1 or 2 frames of %d x %d", pc.name, col.inp_raw.size(), nx, ny);
        }
        if (nx != gx * 8 || ny != gy * 8) {
            // patch 4 and merge 2 in the tiny tower: 8 pixels per token
            std::printf("  note: %d x %d pixels for a %d x %d token grid\n", nx, ny, gx, gy);
        }
        std::vector<int64_t> rgb_fnv;
        std::vector<int32_t> chunk_frames;
        for (size_t b = 0; b < n_in_frames; ++b) {
            std::vector<uint8_t> rgb(plane * 3);
            for (int c = 0; c < 3; ++c) {
                const float * src = col.inp_raw.data() + (b * 3 + (size_t) c) * plane;
                for (size_t i = 0; i < plane; ++i) {
                    const int u = inv.find(c, src[i]);
                    if (u < 0) {
                        fail("case %s: input float %.9g (channel %d, pixel %zu) is no normalized byte", pc.name,
                             (double) src[i], c, i);
                    }
                    rgb[i * 3 + (size_t) c] = (uint8_t) u;
                }
            }
            rgb_fnv.push_back((int64_t) q4v::fnv1a64(rgb));
            const int frame = frame0 + (int) b;
            chunk_frames.push_back(frame);
            const std::string rgb_name = pc.n_frames > 1
                ? std::string(pc.name) + ".f" + std::to_string(frame) + ".rgb"
                : std::string(pc.name) + ".rgb";
            if (!s.golden.empty()) {
                write_bytes(join_path(s.golden, rgb_name), rgb);
            }
            if (!s.out.empty()) {
                write_bytes(join_path(s.out, rgb_name), rgb);
            }
        }
        frame0 += (int) n_in_frames;

        std::printf("  chunk %d: frames", k_img);
        for (int32_t fr : chunk_frames) {
            std::printf(" %d", fr);
        }
        std::printf(" -> %d x %d pixels, %d x %d tokens (%zu), %d positions, %zu tensors collected\n", nx, ny, gx, gy,
                    n_tok, n_pos, col.items.size());

        // 4. records
        const int32_t size[2] = { nx, ny };
        const int32_t grid[2] = { gx, gy };
        g.add_i32(pre + "frames", {(uint64_t) chunk_frames.size()}, chunk_frames);
        g.add_i32(pre + "size", {2}, size);
        g.add_i32(pre + "grid", {2}, grid);
        add_scalar(g, pre + "n_tokens", (int32_t) n_tok);
        add_scalar(g, pre + "n_pos", n_pos);
        g.add_i64(pre + "rgb_fnv1a64", {(uint64_t) rgb_fnv.size()}, rgb_fnv);

        std::vector<int32_t> rows;
        if ((int64_t) n_tok > k_sparse_rows) {
            for (int64_t r = 0; r < (int64_t) n_tok; r += k_sparse_step) {
                rows.push_back((int32_t) r);
            }
            if (rows.back() != (int32_t) n_tok - 1) {
                rows.push_back((int32_t) n_tok - 1);
            }
        } else {
            for (size_t r = 0; r < n_tok; ++r) {
                rows.push_back((int32_t) r);
            }
        }
        std::vector<float> sel;
        for (int32_t r : rows) {
            sel.insert(sel.end(), embd.begin() + (size_t) r * n_embd, embd.begin() + (size_t) (r + 1) * n_embd);
        }
        g.add_i32(pre + "embd_rows", {(uint64_t) rows.size()}, rows);
        g.add_f32(pre + "embd", {(uint64_t) rows.size(), (uint64_t) n_embd}, sel);
        double sum = 0.0;
        double sum_abs = 0.0;
        double max_abs = 0.0;
        for (float x : embd) {
            sum += x;
            sum_abs += std::fabs((double) x);
            max_abs = std::max(max_abs, std::fabs((double) x));
        }
        const float stats[3] = { (float) (sum / (double) embd.size()), (float) (sum_abs / (double) embd.size()),
                                 (float) max_abs };
        g.add_f32(pre + "embd_stats", {3}, stats);
        g.add_i32(pre + "probe_patches", {3}, col.probe_patches);
        g.add_i32(pre + "probe_tokens", {3}, col.probe_tokens);

        if (full) {
            f.add_f32(pre + "inp_raw", {(uint64_t) n_in_frames * 3, (uint64_t) ny, (uint64_t) nx}, col.inp_raw);
            f.add_f32(pre + "embd", {(uint64_t) n_tok, (uint64_t) n_embd}, embd);
            for (const q4o::record & r : col.items) {
                q4o::record c = r;
                c.name = pre + r.name;
                f.records.push_back(std::move(c));
            }
            // the probe records of the golden come from the same tensors: cut them from the full ones
            for (const q4o::record & r : col.items) {
                if (!k_probe_names.count(base_name(r.name))) {
                    continue;
                }
                const int64_t outer = (int64_t) r.dims[0];
                const auto & pr = outer == n_patches ? col.probe_patches : col.probe_tokens;
                if (outer != n_patches && outer != (int64_t) n_tok) {
                    fail("case %s: rows of %s are neither patches nor tokens", pc.name, r.name.c_str());
                }
                const size_t width = (size_t) r.numel() / (size_t) outer;
                std::vector<uint64_t> d = r.dims;
                d[0] = pr.size();
                std::vector<float> v;
                const std::vector<float> all = r.f32();
                for (int32_t row : pr) {
                    v.insert(v.end(), all.begin() + (size_t) row * width, all.begin() + (size_t) (row + 1) * width);
                }
                g.add_f32(pre + "act." + r.name, d, v);
            }
        } else {
            for (const q4o::record & r : col.items) {
                q4o::record c = r;
                c.name = pre + "act." + r.name;
                g.records.push_back(std::move(c));
            }
        }
        if (keep_gelu) {
            // 5. the GELU inputs whole (the same tensors in either mode, in evaluation order)
            int n_gelu = 0;
            for (const q4o::record & r : full ? col.items : col.gelu_inputs) {
                if (base_name(r.name) != "ffn_up_b") {
                    continue;
                }
                if (r.dims.empty() || (r.dims[0] != (uint64_t) n_patches && r.dims[0] != (uint64_t) n_tok)) {
                    fail("case %s: rows of %s are neither patches nor tokens", pc.name, r.name.c_str());
                }
                q4o::record c = r;
                c.name = pre + "gelu_in." + r.name;
                g.records.push_back(std::move(c));
                ++n_gelu;
            }
            if (n_gelu == 0) {
                fail("case %s: the eval callback saw no GELU input (ffn_up_b)", pc.name);
            }
            std::printf("  chunk %d: %d GELU inputs stored whole\n", k_img, n_gelu);
        }
        res.embd.push_back(embd);
        ++k_img;
    }
    if (k_img == 0) {
        fail("case %s: no image chunk", pc.name);
    }
    if (frame0 != pc.n_frames) {
        fail("case %s: %d frames reached the tower, %d were given", pc.name, frame0, pc.n_frames);
    }
    g.add_i32("chunks", {(uint64_t) layout.size() / 2, 2}, layout);
    add_scalar(g, "n_image_chunks", k_img);
    write_q4o(s.golden, std::string(pc.name) + ".q4o", g);
    if (!f.records.empty()) {
        write_q4o(s.out, std::string(pc.name) + ".full.q4o", f);
    }
    return res;
}

// ---------------------------------------------------------------------------------------------------------------------
// the end-to-end run: text, picture, text on the text model

struct pos_capture {
    std::vector<int32_t> pos;  // [4][n] section-major, as mtmd_helper_decode_image_chunk renders them
    int32_t n = 0;

    static int32_t callback(const mtmd_helper_embd_batch * b, void * user_data) {
        auto * pc = static_cast<pos_capture *>(user_data);
        if (b->n_pos != 4) {
            std::fprintf(stderr, "mtmd_oracle: expected 4 positions per embedding, got %d\n", b->n_pos);
            return 1;
        }
        // batches arrive in order; append section by section, then interleave at the end
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < b->n_tokens; ++i) {
                pc->pos.push_back(b->pos[(size_t) j * (size_t) b->n_tokens + (size_t) i]);
            }
        }
        pc->n += b->n_tokens;
        return 0;
    }
};

void decode_text(llama_context * ctx, llama_batch_ext * b, const std::vector<llama_token> & ids, llama_pos pos0,
                 bool all_logits, int n_vocab, std::vector<float> & logits, std::vector<int32_t> & positions) {
    llama_batch_ext_clear(b);
    std::vector<int32_t> idx;
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t k = llama_batch_ext_add_token(b, 0, ids[i]);
        if (k < 0) {
            fail("llama_batch_ext_add_token returned %d", k);
        }
        const llama_pos p[4] = { pos0 + (llama_pos) i, 0, 0, 0 };  // a text token reads p[0] only
        const bool out = all_logits || i + 1 == ids.size();
        if (!llama_batch_ext_set_pos(b, k, p) || !llama_batch_ext_set_output_logits(b, k, out)) {
            fail("cannot set up batch entry %d", k);
        }
        positions.push_back(p[0]);
        if (out) {
            idx.push_back(k);
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) {
        fail("llama_process failed on a text batch");
    }
    for (int32_t k : idx) {
        const float * l = llama_get_logits_ith(ctx, k);
        if (l == nullptr) {
            fail("no logits for batch entry %d", k);
        }
        logits.insert(logits.end(), l, l + n_vocab);
    }
}

void run_e2e(const settings & s, llama_model * model, mtmd_context * mctx, collector & col,
             const std::vector<float> & case_embd) {
    const q4v::picture_case * pc = q4v::find_case(k_e2e_case);
    std::printf("e2e: case %s, prompt \"%s\"\n", pc->name, k_e2e_text);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n_embd  = llama_model_n_embd_inp(model);

    chunks_holder chunks;
    tokenize_case(mctx, *pc, k_e2e_text, case_frames(*pc), chunks);
    if (mtmd_input_chunks_size(chunks.c) != 3) {
        fail("e2e: %zu chunks, expected text, image, text", mtmd_input_chunks_size(chunks.c));
    }
    const mtmd_input_chunk * c0 = mtmd_input_chunks_get(chunks.c, 0);
    const mtmd_input_chunk * c1 = mtmd_input_chunks_get(chunks.c, 1);
    const mtmd_input_chunk * c2 = mtmd_input_chunks_get(chunks.c, 2);
    if (mtmd_input_chunk_get_type(c0) != MTMD_INPUT_CHUNK_TYPE_TEXT ||
        mtmd_input_chunk_get_type(c1) != MTMD_INPUT_CHUNK_TYPE_IMAGE ||
        mtmd_input_chunk_get_type(c2) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
        fail("e2e: chunks are not text, image, text");
    }
    if (mtmd_decode_use_mrope(mctx) != true || mtmd_decode_use_non_causal(mctx, c1) != false) {
        fail("e2e: expected M-RoPE positions and causal attention over the picture");
    }
    auto text_ids = [](const mtmd_input_chunk * c) {
        size_t n = 0;
        const llama_token * t = mtmd_input_chunk_get_tokens_text(c, &n);
        return std::vector<llama_token>(t, t + n);
    };
    const std::vector<llama_token> ids0 = text_ids(c0);
    const std::vector<llama_token> ids2 = text_ids(c2);

    llama_context * ctx = make_text_ctx(model, s);
    llama_batch_ext * b = llama_batch_ext_init(ctx);

    // text before the picture
    std::vector<float>   logits0;
    std::vector<int32_t> pos0;
    decode_text(ctx, b, ids0, 0, false, n_vocab, logits0, pos0);
    llama_pos n_past = (llama_pos) ids0.size();

    // the picture
    col.reset(collector::mode::off);
    if (mtmd_encode_chunk(mctx, c1) != 0) {
        fail("e2e: mtmd_encode_chunk failed");
    }
    const size_t n_img = mtmd_input_chunk_get_n_tokens(c1);
    std::vector<float> embd = copy_embd(mctx, n_img, n_embd);
    if (!same_bits(embd, case_embd)) {
        fail("e2e: the picture's embeddings differ from case %s (max |diff| %.3g)", pc->name,
             max_abs_diff(embd, case_embd));
    }
    pos_capture cap;
    llama_pos n_past_after = 0;
    if (mtmd_helper_decode_image_chunk(mctx, ctx, c1, embd.data(), n_past, 0, k_n_batch, &n_past_after,
                                       pos_capture::callback, &cap) != 0) {
        fail("e2e: mtmd_helper_decode_image_chunk failed");
    }
    if (cap.n != (int32_t) n_img) {
        fail("e2e: positions of %d image tokens captured, %zu expected", cap.n, n_img);
    }
    // cap.pos holds, per decode batch, its 4 sections; regroup into [4][n_img]
    std::vector<int32_t> img_pos(4 * n_img);
    {
        size_t at = 0;
        size_t done = 0;
        while (done < n_img) {
            const size_t nb = std::min((size_t) k_n_batch, n_img - done);
            for (size_t j = 0; j < 4; ++j) {
                for (size_t i = 0; i < nb; ++i) {
                    img_pos[j * n_img + done + i] = cap.pos[at++];
                }
            }
            done += nb;
        }
    }
    const llama_pos img_n_pos = mtmd_input_chunk_get_n_pos(c1);
    if (n_past_after != n_past + img_n_pos) {
        fail("e2e: n_past %d after the picture, expected %d", n_past_after, n_past + img_n_pos);
    }
    const llama_pos img_pos0 = n_past;
    n_past = n_past_after;

    // text after the picture, logits at every token
    std::vector<float>   logits2;
    std::vector<int32_t> pos2;
    decode_text(ctx, b, ids2, n_past, true, n_vocab, logits2, pos2);
    n_past += (llama_pos) ids2.size();

    // greedy continuation
    std::vector<int32_t> gen;
    std::vector<float>   gen_logits;
    std::vector<int32_t> gen_pos;
    llama_token next = argmax(logits2.data() + (ids2.size() - 1) * (size_t) n_vocab, n_vocab);
    for (int k = 0; k < k_e2e_steps; ++k) {
        gen.push_back(next);
        decode_text(ctx, b, { next }, n_past, true, n_vocab, gen_logits, gen_pos);
        n_past += 1;
        next = argmax(gen_logits.data() + (size_t) k * n_vocab, n_vocab);
    }
    if (!all_finite(logits0) || !all_finite(logits2) || !all_finite(gen_logits)) {
        fail("e2e: non-finite logits");
    }

    std::printf("  chunks: %zu text tokens (positions 0..%zu), picture %zu tokens at position %d taking %d "
                "positions, %zu text tokens from position %d\n", ids0.size(), ids0.size() - 1, n_img, img_pos0,
                img_n_pos, ids2.size(), pos2.empty() ? -1 : pos2[0]);
    std::printf("  greedy:");
    for (int32_t t : gen) {
        std::printf(" %d", t);
    }
    std::printf("\n");

    q4o::file g;
    std::vector<int32_t> i0(ids0.begin(), ids0.end());
    std::vector<int32_t> i2(ids2.begin(), ids2.end());
    g.add_i32("tokens0", {(uint64_t) i0.size()}, i0);
    g.add_i32("pos0", {(uint64_t) pos0.size()}, pos0);
    g.add_f32("logits0_last", {(uint64_t) n_vocab}, logits0);
    add_scalar(g, "image_n_tokens", (int32_t) n_img);
    add_scalar(g, "image_n_pos", img_n_pos);
    add_scalar(g, "image_pos0", img_pos0);
    g.add_i32("image_pos", {4, (uint64_t) n_img}, img_pos);
    g.add_f32("image_embd", {(uint64_t) n_img, (uint64_t) n_embd}, embd);
    g.add_i32("tokens2", {(uint64_t) i2.size()}, i2);
    g.add_i32("pos2", {(uint64_t) pos2.size()}, pos2);
    g.add_f32("logits2", {(uint64_t) i2.size(), (uint64_t) n_vocab}, logits2);
    g.add_i32("gen_tokens", {(uint64_t) gen.size()}, gen);
    g.add_i32("gen_pos", {(uint64_t) gen_pos.size()}, gen_pos);
    g.add_f32("gen_logits", {(uint64_t) gen.size(), (uint64_t) n_vocab}, gen_logits);
    add_scalar(g, "n_ctx", (int32_t) k_n_ctx);
    add_scalar(g, "n_batch", k_n_batch);
    add_scalar(g, "flash_attn", s.fa ? 1 : 0);
    write_q4o(s.golden, "e2e.q4o", g);
    write_q4o(s.out, "e2e.q4o", g);

    llama_batch_ext_free(b);
    llama_free(ctx);
}

// ---------------------------------------------------------------------------------------------------------------------

void run_refuse(const settings & s, llama_model * model) {
    std::printf("refuse: %s\n", s.refuse.c_str());
    g_errors.clear();
    mtmd_context * bad = mtmd_init_from_file(s.refuse.c_str(), model, mtmd_params(s, nullptr));
    if (bad != nullptr) {
        mtmd_free(bad);
        fail("mtmd_init_from_file accepted '%s'", s.refuse.c_str());
    }
    std::printf("  refused, llama.cpp says:\n");
    size_t b = 0;
    while (b < g_errors.size()) {
        size_t e = g_errors.find('\n', b);
        if (e == std::string::npos) {
            e = g_errors.size();
        }
        if (e > b) {
            std::printf("    | %s\n", g_errors.substr(b, e - b).c_str());
        }
        b = e + 1;
    }
    if (g_errors.find("mismatch between text model") == std::string::npos) {
        fail("the refusal does not name the width mismatch");
    }
}

}  // namespace

int main(int argc, char ** argv) {
    settings s = parse_args(argc, argv);

#ifdef _WIN32
    _putenv_s("LLAMA_ATTN_ROT_DISABLE", "1");
#else
    setenv("LLAMA_ATTN_ROT_DISABLE", "1", 1);
#endif

    llama_log_set(log_cb, nullptr);
    mtmd_helper_log_set(log_cb, nullptr);
    llama_backend_init();
    std::printf("system: %s\n", llama_print_system_info());
    std::printf("settings: threads %d, flash attention %s, model %s, mmproj %s\n", s.threads, s.fa ? "on" : "off",
                s.model.c_str(), s.mmproj.c_str());

    for (const std::string & d : { s.golden, s.out }) {
        if (!d.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(d, ec);
            if (ec) {
                fail("cannot create '%s': %s", d.c_str(), ec.message().c_str());
            }
        }
    }

    llama_model * model = load_text_model(s);
    const int n_embd = llama_model_n_embd_inp(model);

    if (!s.refuse.empty()) {
        run_refuse(s, model);
    }

    collector col;
    mtmd_context * mctx = mtmd_init_from_file(s.mmproj.c_str(), model, mtmd_params(s, &col));
    if (mctx == nullptr) {
        fail("mtmd_init_from_file failed for '%s'", s.mmproj.c_str());
    }
    if (!mtmd_support_vision(mctx) || !mtmd_decode_use_mrope(mctx)) {
        fail("'%s' is not a vision projector with M-RoPE positions", s.mmproj.c_str());
    }
    const byte_inverter inv(read_norm(s.mmproj));

    std::map<std::string, case_result> results;
    for (const std::string & name : s.cases) {
        results[name] = run_case(s, mctx, col, inv, n_embd, *q4v::find_case(name));
    }
    if (s.e2e) {
        run_e2e(s, model, mctx, col, results.at(k_e2e_case).embd.at(0));
    }

    mtmd_free(mctx);
    llama_model_free(model);
    llama_backend_free();
    std::printf("done\n");
    return 0;
}
