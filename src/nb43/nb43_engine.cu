// src/nb43/nb43_engine.cu - Nanbeige4.3-3B Looped Transformer CUDA engine implementation.
#include "nb43_engine.hpp"
#include "nb43_blackwell.cuh"
#include "maya/kernels/glm_fast.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace gf = maya::kernels::glmf;

namespace maya::nb43 {
namespace {

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

bool ck_cu(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("nb43: ") + what + ": " + cudaGetErrorString(e);
    cudaGetLastError();
    return false;
}

size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

size_t q8_1_row_bytes(int n) { return (size_t) (n / 32) * 36u; }

const float* xf_for_type(int type, const float* x) {
    return (type == gf::kTypeF32 || type == gf::kTypeBF16) ? x : nullptr;
}

// Query NVML free VRAM (same approach as squid5080 PORT-5080.md so WDDM never silently pages to host RAM).
bool query_free_vram_bytes(int dev, size_t& free_out, size_t& total_out) {
    free_out = 0;
    total_out = 0;
    // Try NVML dynamically first (gives physical VRAM free, not WDDM virtual residency budget).
    struct NvmlMem {
        unsigned long long total;
        unsigned long long free;
        unsigned long long used;
    };
    using fn_init = int (*)();
    using fn_get_handle = int (*)(unsigned int, void**);
    using fn_get_mem = int (*)(void*, NvmlMem*);
#ifdef _WIN32
    HMODULE h = LoadLibraryA("nvml.dll");
    if (!h) h = LoadLibraryA("C:\\Windows\\System32\\nvml.dll");
    if (h) {
        auto p_init = (fn_init) GetProcAddress(h, "nvmlInit_v2");
        auto p_dev = (fn_get_handle) GetProcAddress(h, "nvmlDeviceGetHandleByIndex_v2");
        auto p_mem = (fn_get_mem) GetProcAddress(h, "nvmlDeviceGetMemoryInfo");
        if (p_init && p_dev && p_mem && p_init() == 0) {
            void* dh = nullptr;
            NvmlMem mem{};
            if (p_dev((unsigned int) dev, &dh) == 0 && p_mem(dh, &mem) == 0 && mem.total > 0) {
                free_out = (size_t) mem.free;
                total_out = (size_t) mem.total;
                return true;
            }
        }
    }
#else
    void* h = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (h) {
        auto p_init = (fn_init) dlsym(h, "nvmlInit_v2");
        auto p_dev = (fn_get_handle) dlsym(h, "nvmlDeviceGetHandleByIndex_v2");
        auto p_mem = (fn_get_mem) dlsym(h, "nvmlDeviceGetMemoryInfo");
        if (p_init && p_dev && p_mem && p_init() == 0) {
            void* dh = nullptr;
            NvmlMem mem{};
            if (p_dev((unsigned int) dev, &dh) == 0 && p_mem(dh, &mem) == 0 && mem.total > 0) {
                free_out = (size_t) mem.free;
                total_out = (size_t) mem.total;
                return true;
            }
        }
    }
#endif
    return cudaMemGetInfo(&free_out, &total_out) == cudaSuccess;
}

// Dynamic cuBLAS API (avoids needing a 560 MB cuBLAS SDK download when cublas64_12.dll is already present).
using nb43_blas_create_fn = int (*)(void**);
using nb43_blas_destroy_fn = int (*)(void*);
using nb43_blas_set_stream_fn = int (*)(void*, cudaStream_t);
using nb43_blas_gemm_ex_fn = int (*)(void*, int, int, int, int, int,
                                     const void*, const void*, int, int,
                                     const void*, int, int,
                                     const void*, void*, int, int,
                                     int, int);

struct DynCublas {
    nb43_blas_create_fn create = nullptr;
    nb43_blas_destroy_fn destroy = nullptr;
    nb43_blas_set_stream_fn set_stream = nullptr;
    nb43_blas_gemm_ex_fn gemm_ex = nullptr;
    void* lib = nullptr;

    bool load() {
#ifdef _WIN32
        HMODULE h = nullptr;
        if (const char* env_dll = std::getenv("MAYA_CUBLAS_DLL"); env_dll && *env_dll) {
            h = LoadLibraryA(env_dll);
        }
        if (!h) h = LoadLibraryA("cublas64_12.dll");
        if (!h) {
            if (const char* cuda_path = std::getenv("CUDA_PATH"); cuda_path && *cuda_path) {
                std::string p = std::string(cuda_path) + "\\bin\\cublas64_12.dll";
                h = LoadLibraryA(p.c_str());
            }
        }
        if (!h) return false;
        lib = (void*) h;
        create = (nb43_blas_create_fn) GetProcAddress(h, "cublasCreate_v2");
        destroy = (nb43_blas_destroy_fn) GetProcAddress(h, "cublasDestroy_v2");
        set_stream = (nb43_blas_set_stream_fn) GetProcAddress(h, "cublasSetStream_v2");
        gemm_ex = (nb43_blas_gemm_ex_fn) GetProcAddress(h, "cublasGemmEx");
#else
        void* h = dlopen("libcublas.so.12", RTLD_LAZY);
        if (!h) h = dlopen("libcublas.so", RTLD_LAZY);
        if (!h) return false;
        lib = h;
        create = (nb43_blas_create_fn) dlsym(h, "cublasCreate_v2");
        destroy = (nb43_blas_destroy_fn) dlsym(h, "cublasDestroy_v2");
        set_stream = (nb43_blas_set_stream_fn) dlsym(h, "cublasSetStream_v2");
        gemm_ex = (nb43_blas_gemm_ex_fn) dlsym(h, "cublasGemmEx");
#endif
        return create && destroy && set_stream && gemm_ex;
    }
};

static DynCublas g_cublas;

// Compute Y[T, N] = X[T, K] @ W[N, K]^T in FP16 with FP32 compute (column-major cuBLAS: C[N, T] = W^T[N, K] * X[K, T]).
bool cublas_gemm_f16(void* handle, const __half* W_nk, const __half* X_tk, __half* Y_tn, int T, int N, int K) {
    constexpr int CUBLAS_OP_N = 0;
    constexpr int CUBLAS_OP_T = 1;
    constexpr int CUDA_R_16F = 2;
    constexpr int CUBLAS_COMPUTE_32F = 68;
    constexpr int CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99;
    const float alpha = 1.0f, beta = 0.0f;
    // Column-major view:
    //   W_nk stored row-major [N, K] == col-major A[K, N] -> op(A) = A^T is [N, K], lda = K
    //   X_tk stored row-major [T, K] == col-major B[K, T] -> op(B) = B   is [K, T], ldb = K
    //   Y_tn stored row-major [T, N] == col-major C[N, T], ldc = N
    const int st = g_cublas.gemm_ex(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K,
                                    &alpha, W_nk, CUDA_R_16F, K,
                                    X_tk, CUDA_R_16F, K,
                                    &beta, Y_tn, CUDA_R_16F, N,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return st == 0;
}

}  // namespace

// ---------------------------------------------------------------- Tokenizer
// Reads the full tokenizer.ggml.tokens array directly from the GGUF file (maya::GgufFile keeps only 64 array items).
bool Nb43Tokenizer::load_from_gguf(const maya::GgufFile& g, const std::string& gguf_path, std::string& err) {
    pieces.clear();
    scores.clear();
    types.clear();
    if (const auto* b = g.get("tokenizer.ggml.bos_token_id"); b && b->is_num()) bos_id = (int) b->num();
    if (const auto* e = g.get("tokenizer.ggml.eos_token_id"); e && e->is_num()) eos_id = (int) e->num();
    if (const auto* ab = g.get("tokenizer.ggml.add_bos_token"); ab && ab->is_num()) add_bos = (ab->num() != 0.0);
    if (const auto* ct = g.get("tokenizer.chat_template"); ct && ct->type == maya::MetaType::STRING)
        chat_template = ct->s;

    FILE* fp = std::fopen(gguf_path.c_str(), "rb");
    if (!fp) {
        err = "nb43 tokenizer: cannot open " + gguf_path;
        return false;
    }
    auto rd_u32 = [&]() -> uint32_t { uint32_t v = 0; if (std::fread(&v, 4, 1, fp) != 1) return 0; return v; };
    auto rd_u64 = [&]() -> uint64_t { uint64_t v = 0; if (std::fread(&v, 8, 1, fp) != 1) return 0; return v; };
    auto rd_str = [&]() -> std::string {
        const uint64_t n = rd_u64();
        std::string s((size_t) n, '\0');
        if (n > 0 && std::fread(s.data(), 1, (size_t) n, fp) != (size_t) n) return {};
        return s;
    };
    auto scalar_sz = [](uint32_t t) -> size_t {
        switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
        }
    };
    std::function<void(uint32_t)> skip_val = [&](uint32_t t) {
        if (t == 8) {
            const uint64_t n = rd_u64();
#ifdef _WIN32
            _fseeki64(fp, (int64_t) n, SEEK_CUR);
#else
            fseeko(fp, (off_t) n, SEEK_CUR);
#endif
        } else if (t == 9) {
            const uint32_t et = rd_u32();
            const uint64_t cnt = rd_u64();
            const size_t sz = scalar_sz(et);
            if (sz > 0) {
#ifdef _WIN32
                _fseeki64(fp, (int64_t) (cnt * sz), SEEK_CUR);
#else
                fseeko(fp, (off_t) (cnt * sz), SEEK_CUR);
#endif
            } else {
                for (uint64_t i = 0; i < cnt; ++i) skip_val(et);
            }
        } else {
            const size_t sz = scalar_sz(t);
#ifdef _WIN32
            _fseeki64(fp, (int64_t) sz, SEEK_CUR);
#else
            fseeko(fp, (off_t) sz, SEEK_CUR);
#endif
        }
    };

    char magic[4] = {};
    if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fclose(fp);
        err = "nb43 tokenizer: bad GGUF magic";
        return false;
    }
    (void) rd_u32();  // version
    (void) rd_u64();  // n_tensors
    const uint64_t nkv = rd_u64();
    for (uint64_t i = 0; i < nkv; ++i) {
        const std::string key = rd_str();
        const uint32_t vt = rd_u32();
        if (key == "tokenizer.ggml.tokens" && vt == 9) {
            const uint32_t et = rd_u32();
            const uint64_t cnt = rd_u64();
            if (et == 8) {
                pieces.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) pieces[(size_t) j] = rd_str();
            } else {
                for (uint64_t j = 0; j < cnt; ++j) skip_val(et);
            }
        } else {
            skip_val(vt);
        }
    }
    std::fclose(fp);
    if (pieces.empty()) {
        err = "nb43 tokenizer: missing tokenizer.ggml.tokens";
        return false;
    }
    return true;
}

std::string Nb43Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || (size_t) id >= pieces.size()) return "";
    const std::string& p = pieces[(size_t) id];
    // Handle SentencePiece byte tokens <0xHH>
    if (p.size() == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
        char* endp = nullptr;
        unsigned long v = std::strtoul(p.c_str() + 3, &endp, 16);
        if (endp == p.c_str() + 5) return std::string(1, (char) (v & 0xff));
    }
    // Replace U+2581 (▁, UTF-8 E2 96 81) with space
    std::string out;
    out.reserve(p.size());
    for (size_t i = 0; i < p.size();) {
        if (i + 2 < p.size() && (uint8_t) p[i] == 0xE2 && (uint8_t) p[i + 1] == 0x96 && (uint8_t) p[i + 2] == 0x81) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(p[i++]);
        }
    }
    return out;
}

std::string Nb43Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string s;
    for (int32_t id : ids) s += decode_token(id);
    return s;
}

std::vector<int32_t> Nb43Tokenizer::encode(const std::string& text, bool add_bos_tok) const {
    std::unordered_map<std::string, int32_t> vocab;
    vocab.reserve(pieces.size() * 2);
    for (size_t i = 0; i < pieces.size(); ++i) vocab[pieces[i]] = (int32_t) i;

    std::vector<int32_t> ids;
    if (add_bos_tok && add_bos) ids.push_back(bos_id);
    if (text.empty()) return ids;

    // SentencePiece space replacement: prepend ▁ and map spaces to ▁
    std::string sp = "\xE2\x96\x81";
    for (char c : text) {
        if (c == ' ') sp += "\xE2\x96\x81";
        else sp.push_back(c);
    }

    // Dynamic programming / greedy longest match + SPM score tiebreak
    size_t pos = 0;
    while (pos < sp.size()) {
        size_t best_len = 0;
        int32_t best_id = -1;
        const size_t max_try = std::min<size_t>(32, sp.size() - pos);
        for (size_t len = max_try; len >= 1; --len) {
            auto it = vocab.find(sp.substr(pos, len));
            if (it != vocab.end()) {
                best_len = len;
                best_id = it->second;
                break;
            }
        }
        if (best_id >= 0) {
            ids.push_back(best_id);
            pos += best_len;
        } else {
            char hex[8];
            std::snprintf(hex, sizeof(hex), "<0x%02X>", (unsigned) (uint8_t) sp[pos]);
            auto it = vocab.find(hex);
            ids.push_back(it != vocab.end() ? it->second : 0);
            pos += 1;
        }
    }
    return ids;
}

// ---------------------------------------------------------------- Nb43Engine
Nb43Engine::Nb43Engine() {
    for (int i = 0; i < 64; ++i) tap_map_[i] = -1;
}

Nb43Engine::~Nb43Engine() {
    cudaSetDevice(opt_.dev);
    for (int b = 0; b <= kMaxBlock; ++b) {
        for (int t = 0; t < 2; ++t) {
            for (int d = 0; d < 2; ++d) {
                if (graphs_[b][t][d]) cudaGraphExecDestroy(graphs_[b][t][d]);
            }
        }
    }
    dflash_.reset();
    if (cublas_handle_ && g_cublas.destroy) g_cublas.destroy(cublas_handle_);
    if (w_f16_) cudaFree(w_f16_);
    if (x_f16_) cudaFree(x_f16_);
    if (y_f16_) cudaFree(y_f16_);
    if (arena_) cudaFree(arena_);
    if (q6k_fast_arena_) cudaFree(q6k_fast_arena_);
    if (kv_k_) cudaFree(kv_k_);
    if (kv_v_) cudaFree(kv_v_);
    if (scratch_) cudaFree(scratch_);
    if (dyn_h_) cudaFreeHost(dyn_h_);
    if (argmax_h_) cudaFreeHost(argmax_h_);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Nb43Engine::load(const std::string& gguf_path, const Nb43Options& opt, std::string& err) {
    opt_ = opt;
    if (!ck_cu(cudaSetDevice(opt_.dev), "cudaSetDevice", err)) return false;
    {
        cudaDeviceProp dev_prop{};
        if (cudaGetDeviceProperties(&dev_prop, opt_.dev) == cudaSuccess && dev_prop.major < 8) {
            opt_.use_bw_kernels = false;
        }
    }
    if (!ck_cu(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate", err)) return false;

    std::unique_ptr<maya::GgufFile> gf_file;
    try {
        gf_file.reset(new maya::GgufFile(gguf_path));
    } catch (const std::exception& e) {
        err = std::string("nb43: open GGUF: ") + e.what();
        return false;
    }
    const maya::GgufFile& G = *gf_file;
    const auto* arch = G.get("general.architecture");
    if (!arch || arch->s != "nanbeige") {
        err = "nb43: GGUF general.architecture is '" + (arch ? arch->s : std::string("missing")) + "', expected 'nanbeige'";
        return false;
    }

    auto num = [&](const char* k, double def) -> double {
        const auto* v = G.get(std::string("nanbeige.") + k);
        return (v && v->is_num()) ? v->num() : def;
    };
    cfg_.n_embd = (int) num("embedding_length", 3072);
    cfg_.n_ff = (int) num("feed_forward_length", 10752);
    cfg_.n_head = (int) num("attention.head_count", 48);
    cfg_.n_kv = (int) num("attention.head_count_kv", 8);
    cfg_.head_dim = (int) num("attention.key_length", cfg_.n_embd / cfg_.n_head);
    cfg_.n_layer_phys = (int) num("block_count", 22);
    cfg_.num_loops = (int) num("num_loops", 2);
    cfg_.n_layer = cfg_.n_layer_phys * cfg_.num_loops;
    cfg_.max_pos_trained = (int) num("context_length", 524288);
    cfg_.rms_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-5);
    cfg_.rope_theta = (float) num("rope.freq_base", 120000000.0);
    if (const auto* sl = G.get("nanbeige.skip_loop_final_norm"); sl && sl->is_num())
        cfg_.skip_loop_final_norm = (sl->num() != 0.0);

    if (cfg_.head_dim != kHeadDim || cfg_.n_embd % 256 != 0 || cfg_.n_ff % 256 != 0 || cfg_.n_head % cfg_.n_kv != 0) {
        err = "nb43: unsupported geometry (requires head_dim=128, E%256==0, F%256==0)";
        return false;
    }
    if (cfg_.n_layer > 64) {
        err = "nb43: logical layer count > 64 unsupported";
        return false;
    }

    if (!tok_.load_from_gguf(G, gguf_path, err)) return false;
    cfg_.n_vocab = (int) num("vocab_size", (double) tok_.pieces.size());
    cfg_.bos_id = tok_.bos_id;
    cfg_.eos_id = tok_.eos_id;

    // Compute exact weight arena size
    auto tbytes = [](const maya::TensorInfo& t) -> size_t {
        int el = 0, by = 0;
        if (!maya::block_geometry(t.type, el, by)) return 0;
        return (size_t) (t.elements() / (uint64_t) el) * (size_t) by;
    };
    size_t w_total = 0;
    for (const auto& t : G.tensors()) {
        const size_t b = tbytes(t);
        if (b == 0) {
            err = "nb43: unsupported tensor type " + std::string(t.type_name()) + " for " + t.name;
            return false;
        }
        w_total += align256(b);
    }

    // Compute KV cache size
    const int kvd = cfg_.n_kv * kHeadDim;
    const size_t kv_row_b = (opt_.kv_mode == KvMode::F16)
                                ? (size_t) kvd * sizeof(__half)
                                : (size_t) (kvd / 32) * 34u;
    kv_layer_stride_bytes_ = align256((size_t) opt_.max_ctx * kv_row_b);
    kv_bytes_ = 2u * (size_t) cfg_.n_layer * kv_layer_stride_bytes_;

    // Estimate total VRAM needed and guard against silent WDDM paging
    size_t free_vram = 0, total_vram = 0;
    if (query_free_vram_bytes(opt_.dev, free_vram, total_vram)) {
        const size_t est_need = w_total + kv_bytes_ + (size_t) 256 * 1024 * 1024;
        const size_t reserve = (size_t) opt_.vram_reserve_mib * 1024 * 1024;
        if (est_need + reserve > free_vram) {
            // Auto-shrink max_ctx to fit without paging
            const size_t avail_for_kv = free_vram > (w_total + reserve + 320ull * 1024 * 1024)
                                            ? free_vram - w_total - reserve - 320ull * 1024 * 1024
                                            : 0;
            const int fit_ctx = (int) ((avail_for_kv / (2u * (size_t) cfg_.n_layer * kv_row_b)) / 256) * 256;
            if (fit_ctx < 512) {
                err = "nb43: insufficient free VRAM (" + std::to_string(free_vram / (1024 * 1024)) + " MiB free, need ~" +
                      std::to_string(est_need / (1024 * 1024)) + " MiB)";
                return false;
            }
            if (fit_ctx < opt_.max_ctx) {
                std::fprintf(stderr, "nb43: [vram] auto-fitted max_ctx %d -> %d (free %.2f GiB)\n",
                             opt_.max_ctx, fit_ctx, (double) free_vram / (1024.0 * 1024.0 * 1024.0));
                opt_.max_ctx = fit_ctx;
                kv_layer_stride_bytes_ = align256((size_t) opt_.max_ctx * kv_row_b);
                kv_bytes_ = 2u * (size_t) cfg_.n_layer * kv_layer_stride_bytes_;
            }
        }
    }

    // Upload all weights into single contiguous GPU arena
    if (!ck_cu(cudaMalloc(&arena_, w_total), "cudaMalloc weights", err)) return false;
    arena_bytes_ = w_total;
    std::map<std::string, std::pair<const void*, const maya::TensorInfo*>> tbl;
    {
        uint8_t* p = (uint8_t*) arena_;
        for (const auto& t : G.tensors()) {
            const size_t b = tbytes(t);
            if (!ck_cu(cudaMemcpy(p, G.tensor_data(t), b, cudaMemcpyHostToDevice), "upload weight", err)) return false;
            tbl[t.name] = {p, &t};
            p += align256(b);
        }
    }

    auto bind_f32 = [&](const std::string& name, int expect, const float*& out) -> bool {
        auto it = tbl.find(name);
        if (it == tbl.end() || it->second.second->type != 0 || (int) it->second.second->elements() != expect) {
            err = "nb43: missing or invalid F32 tensor " + name;
            return false;
        }
        out = (const float*) it->second.first;
        return true;
    };
    auto bind_mat = [&](const std::string& name, int n_in, int n_out, Nb43Mat& out) -> bool {
        auto it = tbl.find(name);
        if (it == tbl.end()) {
            err = "nb43: missing matrix tensor " + name;
            return false;
        }
        const auto& ti = *it->second.second;
        if (ti.shape.size() != 2 || (int) ti.shape[0] != n_in || (int) ti.shape[1] != n_out) {
            err = "nb43: shape mismatch for " + name;
            return false;
        }
        out.w = it->second.first;
        out.type = (int) ti.type;
        out.n_in = n_in;
        out.n_out = n_out;
        return true;
    };

    if (!bind_f32("output_norm.weight", cfg_.n_embd, output_norm_)) return false;
    if (!bind_mat("token_embd.weight", cfg_.n_embd, cfg_.n_vocab, tok_embd_)) return false;
    if (tbl.count("output.weight")) {
        if (!bind_mat("output.weight", cfg_.n_embd, cfg_.n_vocab, lm_head_)) return false;
    } else {
        lm_head_ = tok_embd_;
    }

    const int qd = cfg_.n_head * kHeadDim;
    layers_.resize((size_t) cfg_.n_layer_phys);
    for (int i = 0; i < cfg_.n_layer_phys; ++i) {
        const std::string P = "blk." + std::to_string(i) + ".";
        auto& L = layers_[(size_t) i];
        if (!bind_f32(P + "attn_norm.weight", cfg_.n_embd, L.attn_norm) ||
            !bind_f32(P + "ffn_norm.weight", cfg_.n_embd, L.ffn_norm) ||
            !bind_mat(P + "attn_q.weight", cfg_.n_embd, qd, L.wq) ||
            !bind_mat(P + "attn_k.weight", cfg_.n_embd, kvd, L.wk) ||
            !bind_mat(P + "attn_v.weight", cfg_.n_embd, kvd, L.wv) ||
            !bind_mat(P + "attn_output.weight", qd, cfg_.n_embd, L.wo) ||
            !bind_mat(P + "ffn_gate.weight", cfg_.n_embd, cfg_.n_ff, L.wgate) ||
            !bind_mat(P + "ffn_up.weight", cfg_.n_embd, cfg_.n_ff, L.wup) ||
            !bind_mat(P + "ffn_down.weight", cfg_.n_ff, cfg_.n_embd, L.wdown)) {
            return false;
        }
    }

    // Optional sm_80+/sm_120a load-time 16-byte-aligned Q6_K repack (lossless: 210B -> 224B).
    // Repacks lm_head (highest priority) + blk.* Q6_K matrices within available VRAM budget.
    // (Q8_0 stays on raw weights via glmf::mvc_mma_q8_0, which already runs m16n8k32 TC MMA with 0 extra VRAM.)
    lm_head_raw_ = lm_head_;
    if (opt_.use_bw_kernels) {
        std::vector<Nb43Mat*> fast_mats;
        auto maybe_add = [&](Nb43Mat* m) {
            if (m->type == 14 && (m->n_in % 256) == 0) fast_mats.push_back(m);
        };
        auto fast_bytes = [](const Nb43Mat* m) -> size_t {
            const int64_t nb = ((int64_t) m->n_in * m->n_out) / 256;
            return align256((size_t) nb * sizeof(bw::BlkQ6K_Fast));
        };
        maybe_add(&lm_head_);
        for (auto& L : layers_) {
            maybe_add(&L.wq);
            maybe_add(&L.wk);
            maybe_add(&L.wv);
            maybe_add(&L.wo);
            maybe_add(&L.wgate);
            maybe_add(&L.wup);
            maybe_add(&L.wdown);
        }
        size_t need_fast = 0;
        for (Nb43Mat* m : fast_mats) need_fast += fast_bytes(m);
        size_t fv_now = 0, tv_now = 0;
        if (need_fast > 0 && query_free_vram_bytes(opt_.dev, fv_now, tv_now)) {
            const size_t reserve = (size_t) opt_.vram_reserve_mib * 1024 * 1024;
            const size_t kv_scr_need = kv_bytes_ + (size_t) 320 * 1024 * 1024 + reserve;
            while (!fast_mats.empty() && (need_fast + kv_scr_need > fv_now)) {
                need_fast -= fast_bytes(fast_mats.back());
                fast_mats.pop_back();
            }
        }
        if (need_fast > 0) {
            if (!ck_cu(cudaMalloc(&q6k_fast_arena_, need_fast), "cudaMalloc q6k_fast", err)) return false;
            q6k_fast_bytes_ = need_fast;
            uint8_t* fp = (uint8_t*) q6k_fast_arena_;
            for (Nb43Mat* m : fast_mats) {
                const int64_t nb = ((int64_t) m->n_in * m->n_out) / 256;
                bw::launch_repack_q6k(m->w, (bw::BlkQ6K_Fast*) fp, nb, stream_);
                m->w_fast = fp;
                fp += fast_bytes(m);
            }
            if (!ck_cu(cudaStreamSynchronize(stream_), "repack q6k sync", err)) return false;
        }
    }

    // Allocate KV caches
    const size_t half_kv = (size_t) cfg_.n_layer * kv_layer_stride_bytes_;
    if (!ck_cu(cudaMalloc(&kv_k_, half_kv), "cudaMalloc kv_k", err) ||
        !ck_cu(cudaMalloc(&kv_v_, half_kv), "cudaMalloc kv_v", err))
        return false;

    // Allocate activation scratch arena
    max_batch_ = std::max(kMaxBlock, opt_.prefill_chunk);
    const size_t f4 = sizeof(float);
    const size_t need_scr =
        align256((size_t) max_batch_ * cfg_.n_embd * f4) +   // h_
        align256((size_t) max_batch_ * cfg_.n_embd * f4) +   // x_
        align256((size_t) max_batch_ * qd * f4) +            // q_
        align256((size_t) max_batch_ * kvd * f4) +           // k_
        align256((size_t) max_batch_ * kvd * f4) +           // v_
        align256((size_t) max_batch_ * qd * f4) +            // a_
        align256((size_t) max_batch_ * cfg_.n_embd * f4) +   // o_
        align256((size_t) max_batch_ * cfg_.n_ff * f4) +     // gate_
        align256((size_t) max_batch_ * cfg_.n_ff * f4) +     // up_
        align256((size_t) max_batch_ * cfg_.n_ff * f4) +     // act_
        align256((size_t) kMaxBlock * cfg_.n_vocab * f4) +   // logits_
        align256((size_t) kMaxSplits * kMaxBlock * cfg_.n_head * kAttnPartStride * f4) + // attn_part_
        align256((size_t) max_batch_ * q8_1_row_bytes(cfg_.n_embd)) +  // xq_
        align256((size_t) max_batch_ * q8_1_row_bytes(qd)) +           // aq_
        align256((size_t) max_batch_ * q8_1_row_bytes(cfg_.n_ff)) +    // actq_
        align256((size_t) max_batch_ * sizeof(int)) +        // tok_ids_d_
        align256((size_t) kMaxBlock * sizeof(int)) +         // argmax_d_
        align256(sizeof(StepDyn));                           // dyn_d_

    if (!ck_cu(cudaMalloc(&scratch_, need_scr), "cudaMalloc scratch", err)) return false;
    scratch_bytes_ = need_scr;
    uint8_t* sp = (uint8_t*) scratch_;
    auto alloc_f = [&](size_t cnt) {
        float* r = (float*) sp;
        sp += align256(cnt * f4);
        return r;
    };
    auto alloc_b = [&](size_t bytes) {
        void* r = sp;
        sp += align256(bytes);
        return r;
    };
    h_ = alloc_f((size_t) max_batch_ * cfg_.n_embd);
    x_ = alloc_f((size_t) max_batch_ * cfg_.n_embd);
    q_ = alloc_f((size_t) max_batch_ * qd);
    k_ = alloc_f((size_t) max_batch_ * kvd);
    v_ = alloc_f((size_t) max_batch_ * kvd);
    a_ = alloc_f((size_t) max_batch_ * qd);
    o_ = alloc_f((size_t) max_batch_ * cfg_.n_embd);
    gate_ = alloc_f((size_t) max_batch_ * cfg_.n_ff);
    up_ = alloc_f((size_t) max_batch_ * cfg_.n_ff);
    act_ = alloc_f((size_t) max_batch_ * cfg_.n_ff);
    logits_ = alloc_f((size_t) kMaxBlock * cfg_.n_vocab);
    attn_part_ = alloc_f((size_t) kMaxSplits * kMaxBlock * cfg_.n_head * kAttnPartStride);
    xq_ = alloc_b((size_t) max_batch_ * q8_1_row_bytes(cfg_.n_embd));
    aq_ = alloc_b((size_t) max_batch_ * q8_1_row_bytes(qd));
    actq_ = alloc_b((size_t) max_batch_ * q8_1_row_bytes(cfg_.n_ff));
    tok_ids_d_ = (int*) alloc_b((size_t) max_batch_ * sizeof(int));
    argmax_d_ = (int*) alloc_b((size_t) kMaxBlock * sizeof(int));
    dyn_d_ = (StepDyn*) alloc_b(sizeof(StepDyn));

    if (!ck_cu(cudaHostAlloc((void**) &dyn_h_, sizeof(StepDyn), cudaHostAllocPortable), "host dyn", err) ||
        !ck_cu(cudaHostAlloc((void**) &argmax_h_, (size_t) kMaxBlock * sizeof(int), cudaHostAllocPortable), "host argmax", err))
        return false;

    // Tensor Core FP16 prefill scratch (uses native sm_120a MMA GEMM when use_bw_kernels, else dynamic cuBLAS)
    if (opt_.use_cublas_prefill) {
        bool have_gemm = opt_.use_bw_kernels;
        if (!have_gemm && g_cublas.load() && g_cublas.create(&cublas_handle_) == 0 &&
            g_cublas.set_stream(cublas_handle_, stream_) == 0) {
            have_gemm = true;
        }
        if (have_gemm) {
            const size_t max_w_elems = (size_t) cfg_.n_ff * (size_t) cfg_.n_embd;  // 10752 * 3072 = 33M halves = 66 MB
            const size_t max_act_elems = (size_t) max_batch_ * (size_t) std::max(qd, cfg_.n_ff);
            const bool ok_w = cudaMalloc((void**) &w_f16_, max_w_elems * sizeof(__half)) == cudaSuccess;
            const bool ok_x = ok_w && cudaMalloc((void**) &x_f16_, max_act_elems * sizeof(__half)) == cudaSuccess;
            const bool ok_y = ok_x && (opt_.use_bw_kernels ||
                                       cudaMalloc((void**) &y_f16_, max_act_elems * sizeof(__half)) == cudaSuccess);
            if (ok_y) {
                cublas_ok_ = true;
                cublas_buf_bytes_ = (max_w_elems + (opt_.use_bw_kernels ? 1 : 2) * max_act_elems) * sizeof(__half);
            } else {
                cudaGetLastError();
                if (w_f16_) { cudaFree(w_f16_); w_f16_ = nullptr; }
                if (x_f16_) { cudaFree(x_f16_); x_f16_ = nullptr; }
                if (y_f16_) { cudaFree(y_f16_); y_f16_ = nullptr; }
            }
        }
    }

    // Optional DFlash2 speculative drafter (binds to raw Q6_K lm_head_raw_ for GlmDflash's glmf::mv)
    if (!opt_.dflash_path.empty()) {
        maya::core::GlmDflash::set_default_gpu_stage(true);
        dflash_.reset(new maya::core::GlmDflash());
        if (!dflash_->load(opt_.dflash_path, opt_.dev, err)) {
            dflash_.reset();
            return false;
        }
        if (!dflash_->bind(cfg_.n_embd, cfg_.n_vocab, cfg_.n_layer, err)) {
            dflash_.reset();
            return false;
        }
        dflash_->set_dev_emb(tok_embd_.w, tok_embd_.type, cfg_.n_vocab);
        dflash_->set_head_mma(opt_.use_mma ? 1 : 0);
        if (opt_.use_bw_kernels && opt_.use_mma) {
            const void* custom_w = nullptr;
            int custom_type = 0;
            if (lm_head_.type == 14 && lm_head_.w_fast != nullptr) {
                custom_w = lm_head_.w_fast;
                custom_type = bw::kTypeQ6K_Fast;
            } else if (lm_head_.type == 30) {
                custom_w = lm_head_.w;
                custom_type = 30;
            }
            if (custom_w != nullptr) {
                auto bw_head_fn = [](const void* w, int w_type, const void* xq, int64_t xq_cstride,
                                     const float* xf, float* y, int n_in, int n_out, int ncol, bool approx, cudaStream_t s) -> bool {
                    if (!approx || ncol < 5 || ncol > 8) return false;
                    bw::BwJob j{w, y, w_type, n_in, n_out};
                    return bw::launch_mma_bn(&j, 1, xq, xq_cstride, xf, ncol, s);
                };
                dflash_->set_head_mv_fn(bw_head_fn, custom_w, custom_type);
            }
        }
        head_slot_.type = lm_head_raw_.type;
        head_slot_.q = lm_head_raw_.w;
        head_slot_.f32 = lm_head_raw_.type == 0 ? (const float*) lm_head_raw_.w : nullptr;
        head_slot_.n_in = lm_head_raw_.n_in;
        head_slot_.n_out = lm_head_raw_.n_out;

        const auto& tl = dflash_->target_layers();
        tap_K_ = (int) tl.size();
        tap_ring_ = dflash_->ring_size();
        tap_stage_ = dflash_->stage_row(0, 0);
        for (int i = 0; i < 64; ++i) tap_map_[i] = -1;
        for (int k = 0; k < tap_K_; ++k) {
            if (tl[(size_t) k] >= 0 && tl[(size_t) k] < 64) tap_map_[tl[(size_t) k]] = k;
        }
    }

    n_past_ = 0;
    return true;
}

void Nb43Engine::reset_kv() {
    n_past_ = 0;
    if (dflash_) dflash_->reset(0);
}

void Nb43Engine::compute_splits(int kv_len, int B, int& splits, int& per_split) const {
    // Target high SM occupancy across RTX 5080's 60 SMs (240+ warps).
    // B == 1: 8 KV heads * splits warps -> target ~16-32 splits for long ctx; B > 1: 8 KV heads * B warps * splits.
    const int base_warps = cfg_.n_kv * B;
    const int target_splits = std::max(1, std::min(kMaxSplits, (240 + base_warps - 1) / base_warps));
    const int min_per_split = 32;
    int s = std::min(target_splits, std::max(1, (kv_len + min_per_split - 1) / min_per_split));
    if (kv_len <= 64) s = 1;
    splits = s;
    per_split = (kv_len + splits - 1) / splits;
}

bool Nb43Engine::dispatch_mv(const Nb43Mat* mats, float* const* ys, int n_jobs,
                             const void* xq, const float* xf, int64_t xqs, int B, bool allow_mma,
                             cudaStream_t s) const {
    // Hybrid Blackwell dispatch:
    //   - B=1 (and exact B=2..4 / --no-mma): glmf::mv on raw ggml weights (~807-943 GB/s on RTX 5080 GDDR7).
    //   - B=5..8 (DFlash2 verify MMA): balanced-warp sm_80+/sm_120a MMA (Q4_K, aligned Q6_K_Fast, raw BF16);
    //     Q5_K and Q8_0 stay on glmf::mv (which already runs m16n8k32 TC MMA with 0 extra VRAM).
    if (opt_.use_bw_kernels && allow_mma && B >= 5 && B <= 8 && n_jobs > 0 && n_jobs <= 3) {
        const int t0 = mats[0].type;
        const bool is_q6f  = (t0 == 14 && mats[0].w_fast != nullptr);
        const bool is_bf16 = (t0 == 30 && xf != nullptr);
        bool all_bw = (t0 == 12 || is_q6f || is_bf16);
        for (int i = 1; i < n_jobs && all_bw; ++i) {
            if (mats[i].type != t0 || mats[i].n_in != mats[0].n_in) all_bw = false;
            if (is_q6f && mats[i].w_fast == nullptr) all_bw = false;
        }
        if (all_bw) {
            bw::BwJob bj[3];
            const int bw_t = is_q6f ? bw::kTypeQ6K_Fast : t0;
            for (int i = 0; i < n_jobs; ++i) {
                bj[i] = {is_q6f ? mats[i].w_fast : mats[i].w, ys[i], bw_t, mats[i].n_in, mats[i].n_out};
            }
            if (bw::launch_mma_bn(bj, n_jobs, xq, xqs, is_bf16 ? xf : nullptr, B, s)) return true;
        }
    }
    gf::MvJob jobs[3];
    for (int i = 0; i < n_jobs; ++i) {
        gf::MvJob j{mats[i].w, xq, xf_for_type(mats[i].type, xf), ys[i], nullptr, 1.0f,
                    mats[i].type, mats[i].n_in, mats[i].n_out};
        j.ncol = B;
        j.xq_cstride = xqs;
        j.xf_cstride = mats[i].n_in;
        j.y_cstride = mats[i].n_out;
        j.approx = allow_mma && (B >= 5);
        jobs[i] = j;
    }
    return gf::mv(jobs, n_jobs, s);
}

bool Nb43Engine::emit_decode_pass(int B, int pos0, int splits, int per_split, const StepDyn* dyn,
                                  bool stage_taps, bool allow_mma, bool direct_attn, cudaStream_t s, std::string& err) {
    const int E = cfg_.n_embd;
    const int F = cfg_.n_ff;
    const int qd = cfg_.n_head * kHeadDim;
    const float scale = 1.0f / std::sqrt((float) kHeadDim);
    const int64_t xq_cs = (int64_t) q8_1_row_bytes(E);
    const int64_t aq_cs = (int64_t) q8_1_row_bytes(qd);
    const int64_t actq_cs = (int64_t) q8_1_row_bytes(F);

    // 1. Token embedding lookup
    launch_embed_lookup(tok_embd_.w, tok_embd_.type, cfg_.n_vocab, tok_ids_d_, dyn, B, E, h_, s);

    // 2. 44 logical layers (22 physical layers x 2 loops)
    const float* pending_add = nullptr;
    for (int il = 0; il < cfg_.n_layer; ++il) {
        const int pl = il % cfg_.n_layer_phys;
        const auto& L = layers_[(size_t) pl];
        const bool need_qkv_xf = xf_for_type(L.wq.type, x_) != nullptr ||
                                 xf_for_type(L.wk.type, x_) != nullptr ||
                                 xf_for_type(L.wv.type, x_) != nullptr;

        float* tap_ptr = (stage_taps && tap_stage_ != nullptr && tap_map_[il] >= 0) ? tap_stage_ : nullptr;
        const int tap_k = tap_map_[il];

        const bool is_loop_boundary = (il > 0) && (il % cfg_.n_layer_phys == 0) && !cfg_.skip_loop_final_norm;
        if (is_loop_boundary) {
            launch_interloop_norm_q8_1(h_, pending_add, output_norm_, L.attn_norm, cfg_.rms_eps, B, E,
                                       need_qkv_xf ? x_ : nullptr, xq_,
                                       tap_ptr, tap_ring_, tap_K_, tap_k, pos0, dyn, s);
        } else {
            launch_resid_rms_q8_1(h_, pending_add, L.attn_norm, cfg_.rms_eps, B, E,
                                  need_qkv_xf ? x_ : nullptr, xq_,
                                  tap_ptr, tap_ring_, tap_K_, tap_k, pos0, dyn, s);
        }

        // Q, K, V projections
        const Nb43Mat qkv_m[3] = {L.wq, L.wk, L.wv};
        float* const qkv_y[3] = {q_, k_, v_};
        if (!dispatch_mv(qkv_m, qkv_y, 3, xq_, x_, xq_cs, B, allow_mma, s)) { err = "nb43: qkv mv failed"; return false; }

        // Fused LLAMA_ROPE_TYPE_NORM + KV cache store for logical layer il
        uint8_t* k_lay = (uint8_t*) kv_k_ + (size_t) il * kv_layer_stride_bytes_;
        uint8_t* v_lay = (uint8_t*) kv_v_ + (size_t) il * kv_layer_stride_bytes_;
        launch_rope_norm_kv_store(q_, k_, v_, k_lay, v_lay, opt_.kv_mode,
                                  B, cfg_.n_head, cfg_.n_kv, cfg_.rope_theta, pos0, dyn, s);

        // Causal GQA attention + fused q8_1 (16-warp single-kernel for kv_len <= 4096, else split-K FlashDecoding)
        const bool need_o_xf = xf_for_type(L.wo.type, a_) != nullptr;
        if (direct_attn) {
            launch_gqa_decode_direct_q8_1(q_, k_lay, v_lay, opt_.kv_mode,
                                          B, cfg_.n_head, cfg_.n_kv, scale, pos0, dyn,
                                          need_o_xf ? a_ : nullptr, aq_, s);
        } else {
            launch_gqa_decode_split(q_, k_lay, v_lay, opt_.kv_mode,
                                    B, cfg_.n_head, cfg_.n_kv, scale, pos0, splits, per_split, dyn, attn_part_, s);
            launch_gqa_decode_merge_q8_1(attn_part_, B, cfg_.n_head, splits, dyn,
                                         need_o_xf ? a_ : nullptr, aq_, s);
        }

        // Output projection Wo
        float* const wo_y[1] = {o_};
        if (!dispatch_mv(&L.wo, wo_y, 1, aq_, a_, aq_cs, B, allow_mma, s)) { err = "nb43: wo mv failed"; return false; }

        // Fused residual add (h += o_) + ffn_norm + q8_1
        const bool need_gu_xf = xf_for_type(L.wgate.type, x_) != nullptr || xf_for_type(L.wup.type, x_) != nullptr;
        launch_resid_rms_q8_1(h_, o_, L.ffn_norm, cfg_.rms_eps, B, E,
                              need_gu_xf ? x_ : nullptr, xq_,
                              nullptr, 0, 0, 0, 0, nullptr, s);

        // Fused Gate + Up
        const Nb43Mat gu_m[2] = {L.wgate, L.wup};
        float* const gu_y[2] = {gate_, up_};
        if (!dispatch_mv(gu_m, gu_y, 2, xq_, x_, xq_cs, B, allow_mma, s)) { err = "nb43: gate/up mv failed"; return false; }

        // Fused SwiGLU + q8_1
        const bool need_dn_xf = xf_for_type(L.wdown.type, act_) != nullptr;
        launch_swiglu_q8_1(gate_, up_, B, F, need_dn_xf ? act_ : nullptr, actq_, s);

        // Down projection Wdown
        float* const dn_y[1] = {o_};
        if (!dispatch_mv(&L.wdown, dn_y, 1, actq_, act_, actq_cs, B, allow_mma, s)) { err = "nb43: down mv failed"; return false; }
        pending_add = o_;
    }

    // 3. Final output_norm + lm_head + argmax
    const bool need_head_xf = xf_for_type(lm_head_.type, x_) != nullptr;
    launch_resid_rms_q8_1(h_, pending_add, output_norm_, cfg_.rms_eps, B, E,
                          need_head_xf ? x_ : nullptr, xq_,
                          nullptr, 0, 0, 0, 0, nullptr, s);
    float* const hd_y[1] = {logits_};
    if (!dispatch_mv(&lm_head_, hd_y, 1, xq_, x_, xq_cs, B, allow_mma, s)) { err = "nb43: lm_head mv failed"; return false; }

    launch_argmax_rows(logits_, B, cfg_.n_vocab, argmax_d_, s);
    return true;
}

bool Nb43Engine::decode_block(const int32_t* toks, int B, int32_t* next_toks, bool stage_for_dflash,
                              std::vector<float>* all_logits, std::string& err) {
    if (B < 1 || B > kMaxBlock) {
        err = "nb43: decode_block B out of range";
        return false;
    }
    if (n_past_ + B > opt_.max_ctx) {
        err = "nb43: context length exceeded (" + std::to_string(n_past_ + B) + " > " + std::to_string(opt_.max_ctx) + ")";
        return false;
    }
    const int pos0 = n_past_;
    const int kv_len = pos0 + B;
    int splits = 1, per_split = kv_len;
    compute_splits(kv_len, B, splits, per_split);

    const int tap_idx = (stage_for_dflash && dflash_ != nullptr) ? 1 : 0;
    const int direct_idx = (kv_len <= 4096) ? 1 : 0;

    if (opt_.use_graph) {
        dyn_h_->pos0 = pos0;
        dyn_h_->kv_len = kv_len;
        dyn_h_->splits = splits;
        dyn_h_->per_split = per_split;
        for (int i = 0; i < B; ++i) dyn_h_->tokens[i] = toks[i];
        if (!ck_cu(cudaMemcpyAsync(dyn_d_, dyn_h_, sizeof(StepDyn), cudaMemcpyHostToDevice, stream_), "dyn H2D", err))
            return false;

        cudaGraphExec_t& exec = graphs_[B][tap_idx][direct_idx];
        if (exec == nullptr) {
            if (!ck_cu(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "begin capture", err))
                return false;
            const bool ok = emit_decode_pass(B, pos0, splits, per_split, dyn_d_, tap_idx != 0, opt_.use_mma, direct_idx != 0, stream_, err);
            cudaGraph_t g = nullptr;
            const cudaError_t ee = cudaStreamEndCapture(stream_, &g);
            if (!ok || ee != cudaSuccess || g == nullptr) {
                if (g) cudaGraphDestroy(g);
                cudaGetLastError();
                if (ok) err = std::string("nb43: end capture: ") + cudaGetErrorString(ee);
                return false;
            }
            const cudaError_t ie = cudaGraphInstantiate(&exec, g, 0);
            cudaGraphDestroy(g);
            if (!ck_cu(ie, "graph instantiate", err)) return false;
        }
        if (!ck_cu(cudaGraphLaunch(exec, stream_), "graph launch", err)) return false;
    } else {
        if (!ck_cu(cudaMemcpyAsync(tok_ids_d_, toks, (size_t) B * sizeof(int), cudaMemcpyHostToDevice, stream_), "toks H2D", err))
            return false;
        if (!emit_decode_pass(B, pos0, splits, per_split, nullptr, tap_idx != 0, opt_.use_mma, direct_idx != 0, stream_, err))
            return false;
    }

    if (all_logits != nullptr) {
        all_logits->resize((size_t) B * cfg_.n_vocab);
        if (!ck_cu(cudaMemcpyAsync(all_logits->data(), logits_, (size_t) B * cfg_.n_vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_), "logits D2H", err))
            return false;
    }
    if (!ck_cu(cudaMemcpyAsync(argmax_h_, argmax_d_, (size_t) B * sizeof(int), cudaMemcpyDeviceToHost, stream_), "argmax D2H", err))
        return false;
    if (!ck_cu(cudaStreamSynchronize(stream_), "decode sync", err)) return false;

    for (int i = 0; i < B; ++i) next_toks[i] = argmax_h_[i];
    return true;
}

bool Nb43Engine::decode_one(int32_t tok, int32_t& next_tok, std::vector<float>* logits_out, std::string& err) {
    if (!decode_block(&tok, 1, &next_tok, dflash_ != nullptr, logits_out, err)) return false;
    if (dflash_) {
        for (int k = 0; k < tap_K_; ++k) dflash_->staged(n_past_, k);
    }
    n_past_ += 1;
    return true;
}

bool Nb43Engine::prefill_chunk_cublas(const int32_t* toks, int T, int pos0, bool stage_taps, std::string& err) {
    const int E = cfg_.n_embd, F = cfg_.n_ff, qd = cfg_.n_head * kHeadDim;
    const float scale = 1.0f / std::sqrt((float) kHeadDim);

    if (!ck_cu(cudaMemcpyAsync(tok_ids_d_, toks, (size_t) T * sizeof(int), cudaMemcpyHostToDevice, stream_), "pf toks H2D", err))
        return false;
    launch_embed_lookup(tok_embd_.w, tok_embd_.type, cfg_.n_vocab, tok_ids_d_, nullptr, T, E, h_, stream_);

    auto gemm_w = [&](const Nb43Mat& M, const __half* X_f16, float* Y_f32) -> bool {
        if (M.w_fast != nullptr && M.type == 14) {
            bw::launch_dequant_q6k_fast_f16((const bw::BlkQ6K_Fast*) M.w_fast, ((int64_t) M.n_in * M.n_out) / 256, w_f16_, stream_);
        } else if (!launch_dequant_to_f16(M.w, M.type, M.n_in, M.n_out, w_f16_, stream_)) {
            err = "nb43: dequant_to_f16 unsupported type";
            return false;
        }
        if (opt_.use_bw_kernels) {
            if (!bw::launch_gemm_f16_f32(w_f16_, X_f16, Y_f32, T, M.n_out, M.n_in, stream_)) {
                err = "nb43: bw_gemm_f16_f32 failed";
                return false;
            }
        } else {
            if (!cublas_gemm_f16(cublas_handle_, w_f16_, X_f16, y_f16_, T, M.n_out, M.n_in)) {
                err = "nb43: cublasGemmEx failed";
                return false;
            }
            launch_f16_to_f32(y_f16_, Y_f32, (int64_t) T * M.n_out, stream_);
        }
        return true;
    };

    auto gemm_bf16 = [&](const Nb43Mat& M, const uint16_t* X_bf16, float* Y_f32) -> bool {
        if (!bw::launch_gemm_bf16_f32(reinterpret_cast<const uint16_t*>(M.w), X_bf16, Y_f32, T, M.n_out, M.n_in, stream_)) {
            err = "nb43: bw_gemm_bf16_f32 failed";
            return false;
        }
        return true;
    };

    uint16_t* x_bf16 = reinterpret_cast<uint16_t*>(x_f16_);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        const int pl = il % cfg_.n_layer_phys;
        const auto& L = layers_[(size_t) pl];
        if (stage_taps && tap_stage_ != nullptr && tap_map_[il] >= 0) {
            launch_tap_copy_rows(h_, T, E, tap_stage_, tap_ring_, tap_K_, tap_map_[il], pos0, stream_);
        }
        if (opt_.use_bw_kernels && L.wq.type == 30 && L.wk.type == 30 && L.wv.type == 30) {
            launch_resid_rms_bf16(h_, nullptr, L.attn_norm, cfg_.rms_eps, T, E, x_bf16, stream_);
            if (!gemm_bf16(L.wq, x_bf16, q_) || !gemm_bf16(L.wk, x_bf16, k_) || !gemm_bf16(L.wv, x_bf16, v_)) return false;
        } else {
            launch_resid_rms_f16(h_, nullptr, L.attn_norm, cfg_.rms_eps, T, E, x_f16_, stream_);
            if (!gemm_w(L.wq, x_f16_, q_) || !gemm_w(L.wk, x_f16_, k_) || !gemm_w(L.wv, x_f16_, v_)) return false;
        }

        uint8_t* k_lay = (uint8_t*) kv_k_ + (size_t) il * kv_layer_stride_bytes_;
        uint8_t* v_lay = (uint8_t*) kv_v_ + (size_t) il * kv_layer_stride_bytes_;
        launch_rope_norm_kv_store(q_, k_, v_, k_lay, v_lay, opt_.kv_mode,
                                  T, cfg_.n_head, cfg_.n_kv, cfg_.rope_theta, pos0, nullptr, stream_);
        if (!opt_.use_bw_kernels ||
            !bw::launch_flash_attn_prefill(q_, k_lay, v_lay, (int) opt_.kv_mode,
                                           T, pos0, cfg_.n_head, cfg_.n_kv, scale, a_, stream_)) {
            launch_gqa_prefill_attn(q_, k_lay, v_lay, opt_.kv_mode, T, pos0, cfg_.n_head, cfg_.n_kv, scale, a_, stream_);
        }

        if (opt_.use_bw_kernels && L.wo.type == 30) {
            launch_f32_to_bf16(a_, x_bf16, (int64_t) T * qd, stream_);
            if (!gemm_bf16(L.wo, x_bf16, o_)) return false;
        } else {
            launch_f32_to_f16(a_, x_f16_, (int64_t) T * qd, stream_);
            if (!gemm_w(L.wo, x_f16_, o_)) return false;
        }
        if (opt_.use_bw_kernels && L.wgate.type == 30 && L.wup.type == 30) {
            launch_resid_rms_bf16(h_, o_, L.ffn_norm, cfg_.rms_eps, T, E, x_bf16, stream_);
            if (!gemm_bf16(L.wgate, x_bf16, gate_) || !gemm_bf16(L.wup, x_bf16, up_)) return false;
        } else {
            launch_resid_rms_f16(h_, o_, L.ffn_norm, cfg_.rms_eps, T, E, x_f16_, stream_);
            if (!gemm_w(L.wgate, x_f16_, gate_) || !gemm_w(L.wup, x_f16_, up_)) return false;
        }
        if (opt_.use_bw_kernels && L.wdown.type == 30) {
            launch_swiglu_bf16(gate_, up_, x_bf16, (int64_t) T * F, stream_);
            if (!gemm_bf16(L.wdown, x_bf16, o_)) return false;
        } else {
            launch_swiglu_f16(gate_, up_, x_f16_, (int64_t) T * F, stream_);
            if (!gemm_w(L.wdown, x_f16_, o_)) return false;
        }
        launch_resid_add(h_, o_, (int64_t) T * E, stream_);

        if ((il + 1) % cfg_.n_layer_phys == 0 && (il + 1) < cfg_.n_layer && !cfg_.skip_loop_final_norm) {
            launch_rms_norm_f32(h_, output_norm_, cfg_.rms_eps, T, E, x_, stream_);
            if (!ck_cu(cudaMemcpyAsync(h_, x_, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "loop norm copy", err))
                return false;
        }
    }
    return true;
}

bool Nb43Engine::prefill_chunk_mv(const int32_t* toks, int T, int pos0, bool stage_taps, std::string& err) {
    // Fallback chunked prefill in blocks of 8 using glmf::mv Tensor Core MMA.
    int done = 0;
    while (done < T) {
        const int B = std::min(kMaxBlock, T - done);
        const int p0 = pos0 + done;
        int splits = 1, per_split = p0 + B;
        compute_splits(p0 + B, B, splits, per_split);
        if (!ck_cu(cudaMemcpyAsync(tok_ids_d_, toks + done, (size_t) B * sizeof(int), cudaMemcpyHostToDevice, stream_), "pf mv toks", err))
            return false;
        const int E = cfg_.n_embd, F = cfg_.n_ff, qd = cfg_.n_head * kHeadDim;
        const float scale = 1.0f / std::sqrt((float) kHeadDim);
        const int64_t xq_cs = (int64_t) q8_1_row_bytes(E);
        const int64_t aq_cs = (int64_t) q8_1_row_bytes(qd);
        const int64_t actq_cs = (int64_t) q8_1_row_bytes(F);
        launch_embed_lookup(tok_embd_.w, tok_embd_.type, cfg_.n_vocab, tok_ids_d_, nullptr, B, E, h_, stream_);
        const float* pending_add = nullptr;
        for (int il = 0; il < cfg_.n_layer; ++il) {
            const int pl = il % cfg_.n_layer_phys;
            const auto& L = layers_[(size_t) pl];
            const bool need_qkv_xf = xf_for_type(L.wq.type, x_) || xf_for_type(L.wk.type, x_) || xf_for_type(L.wv.type, x_);
            float* tap_ptr = (stage_taps && tap_stage_ != nullptr && tap_map_[il] >= 0) ? tap_stage_ : nullptr;
            const bool is_lb = (il > 0) && (il % cfg_.n_layer_phys == 0) && !cfg_.skip_loop_final_norm;
            if (is_lb) {
                launch_interloop_norm_q8_1(h_, pending_add, output_norm_, L.attn_norm, cfg_.rms_eps, B, E,
                                           need_qkv_xf ? x_ : nullptr, xq_, tap_ptr, tap_ring_, tap_K_, tap_map_[il], p0, nullptr, stream_);
            } else {
                launch_resid_rms_q8_1(h_, pending_add, L.attn_norm, cfg_.rms_eps, B, E,
                                      need_qkv_xf ? x_ : nullptr, xq_, tap_ptr, tap_ring_, tap_K_, tap_map_[il], p0, nullptr, stream_);
            }
            const Nb43Mat qkv_m[3] = {L.wq, L.wk, L.wv};
            float* const qkv_y[3] = {q_, k_, v_};
            if (!dispatch_mv(qkv_m, qkv_y, 3, xq_, x_, xq_cs, B, opt_.use_mma, stream_)) { err = "nb43: pf qkv"; return false; }
            uint8_t* k_lay = (uint8_t*) kv_k_ + (size_t) il * kv_layer_stride_bytes_;
            uint8_t* v_lay = (uint8_t*) kv_v_ + (size_t) il * kv_layer_stride_bytes_;
            launch_rope_norm_kv_store(q_, k_, v_, k_lay, v_lay, opt_.kv_mode, B, cfg_.n_head, cfg_.n_kv, cfg_.rope_theta, p0, nullptr, stream_);
            launch_gqa_decode_split(q_, k_lay, v_lay, opt_.kv_mode, B, cfg_.n_head, cfg_.n_kv, scale, p0, splits, per_split, nullptr, attn_part_, stream_);
            launch_gqa_decode_merge_q8_1(attn_part_, B, cfg_.n_head, splits, nullptr, xf_for_type(L.wo.type, a_) ? a_ : nullptr, aq_, stream_);
            float* const wo_y[1] = {o_};
            if (!dispatch_mv(&L.wo, wo_y, 1, aq_, a_, aq_cs, B, opt_.use_mma, stream_)) { err = "nb43: pf wo"; return false; }
            const bool need_gu_xf = xf_for_type(L.wgate.type, x_) || xf_for_type(L.wup.type, x_);
            launch_resid_rms_q8_1(h_, o_, L.ffn_norm, cfg_.rms_eps, B, E, need_gu_xf ? x_ : nullptr, xq_, nullptr, 0, 0, 0, 0, nullptr, stream_);
            const Nb43Mat gu_m[2] = {L.wgate, L.wup};
            float* const gu_y[2] = {gate_, up_};
            if (!dispatch_mv(gu_m, gu_y, 2, xq_, x_, xq_cs, B, opt_.use_mma, stream_)) { err = "nb43: pf gu"; return false; }
            launch_swiglu_q8_1(gate_, up_, B, F, xf_for_type(L.wdown.type, act_) ? act_ : nullptr, actq_, stream_);
            float* const dn_y[1] = {o_};
            if (!dispatch_mv(&L.wdown, dn_y, 1, actq_, act_, actq_cs, B, opt_.use_mma, stream_)) { err = "nb43: pf down"; return false; }
            pending_add = o_;
        }
        launch_resid_add(h_, pending_add, (int64_t) B * E, stream_);
        done += B;
    }
    return true;
}

bool Nb43Engine::prefill(const std::vector<int32_t>& tokens, int32_t& next_tok, std::vector<float>* last_logits,
                         double* elapsed_ms, std::string& err) {
    if (tokens.empty()) {
        err = "nb43: empty prompt";
        return false;
    }
    if (n_past_ + (int) tokens.size() > opt_.max_ctx) {
        err = "nb43: prompt exceeds max_ctx";
        return false;
    }
    const double t0 = now_ms();
    const int n_tok = (int) tokens.size();
    const int p_start = n_past_;
    const bool stage = (dflash_ != nullptr);

    int done = 0;
    int last_chunk_len = 0;
    while (done < n_tok) {
        const int T = std::min(opt_.prefill_chunk, n_tok - done);
        const bool use_cb = cublas_ok_ && T >= 16;
        if (use_cb) {
            if (!prefill_chunk_cublas(tokens.data() + done, T, p_start + done, stage, err)) return false;
            last_chunk_len = T;
        } else {
            if (!prefill_chunk_mv(tokens.data() + done, T, p_start + done, stage, err)) return false;
            // In prefill_chunk_mv, the final sub-block's h_ holds the last <=8 tokens
            last_chunk_len = std::min(kMaxBlock, T - ((T - 1) / kMaxBlock) * kMaxBlock);
        }
        done += T;
    }

    // Compute final norm + lm_head ONLY on the last prompt token!
    const int E = cfg_.n_embd;
    float* h_last = h_ + (size_t) (last_chunk_len - 1) * E;
    const bool need_head_xf = xf_for_type(lm_head_.type, x_) != nullptr;
    launch_resid_rms_q8_1(h_last, nullptr, output_norm_, cfg_.rms_eps, 1, E,
                          need_head_xf ? x_ : nullptr, xq_,
                          nullptr, 0, 0, 0, 0, nullptr, stream_);
    float* const pf_hd_y[1] = {logits_};
    if (!dispatch_mv(&lm_head_, pf_hd_y, 1, xq_, x_, (int64_t) q8_1_row_bytes(E), 1, false, stream_)) {
        err = "nb43: prefill head mv failed";
        return false;
    }
    launch_argmax_rows(logits_, 1, cfg_.n_vocab, argmax_d_, stream_);

    if (last_logits != nullptr) {
        last_logits->resize((size_t) cfg_.n_vocab);
        if (!ck_cu(cudaMemcpyAsync(last_logits->data(), logits_, (size_t) cfg_.n_vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_), "pf logits D2H", err))
            return false;
    }
    if (!ck_cu(cudaMemcpyAsync(argmax_h_, argmax_d_, sizeof(int), cudaMemcpyDeviceToHost, stream_), "pf argmax D2H", err))
        return false;
    if (!ck_cu(cudaStreamSynchronize(stream_), "prefill sync", err)) return false;

    next_tok = argmax_h_[0];
    if (dflash_) {
        for (int p = p_start; p < p_start + n_tok; ++p)
            for (int k = 0; k < tap_K_; ++k) dflash_->staged(p, k);
    }
    n_past_ = p_start + n_tok;
    if (elapsed_ms) *elapsed_ms = now_ms() - t0;
    return true;
}

int32_t Nb43Engine::sample_from_logits(const float* logits_h, float temp, float top_p, int top_k, uint64_t& rng) const {
    const int V = cfg_.n_vocab;
    if (temp <= 0.0f) {
        int best = 0;
        float bv = logits_h[0];
        for (int i = 1; i < V; ++i) {
            if (logits_h[i] > bv) { bv = logits_h[i]; best = i; }
        }
        return best;
    }
    const int K = (top_k > 0 && top_k < V) ? top_k : 64;
    std::vector<std::pair<float, int>> top;
    top.reserve((size_t) K + 1);
    float thresh = -1e30f;
    for (int i = 0; i < V; ++i) {
        const float v = logits_h[i];
        if ((int) top.size() < K) {
            top.push_back({v, i});
            if ((int) top.size() == K) {
                std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
                thresh = top.back().first;
            }
        } else if (v > thresh) {
            top.back() = {v, i};
            for (int j = K - 1; j > 0 && top[(size_t) j].first > top[(size_t) j - 1].first; --j)
                std::swap(top[(size_t) j], top[(size_t) j - 1]);
            thresh = top.back().first;
        }
    }
    std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
    const float maxv = top[0].first;
    float sum = 0.0f;
    for (auto& p : top) {
        p.first = std::exp((p.first - maxv) / temp);
        sum += p.first;
    }
    float cum = 0.0f;
    size_t cut = top.size();
    for (size_t i = 0; i < top.size(); ++i) {
        top[i].first /= sum;
        cum += top[i].first;
        if (cum >= top_p) { cut = i + 1; break; }
    }
    // xorshift64*
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    const float r = (float) ((rng * 0x2545F4914F6CDD1DULL) >> 40) / (float) (1ULL << 24) * cum;
    float acc = 0.0f;
    for (size_t i = 0; i < cut; ++i) {
        acc += top[i].first;
        if (r <= acc) return top[i].second;
    }
    return top[cut - 1].second;
}

bool Nb43Engine::generate(const std::vector<int32_t>& prompt, int max_new_tokens, float temp, float top_p, int top_k,
                          bool use_spec, std::vector<int32_t>& out_tokens, Nb43GenStats& stats, std::string& err,
                          const std::function<void(int32_t)>& on_token) {
    out_tokens.clear();
    stats = Nb43GenStats{};
    stats.prompt_tokens = (int) prompt.size();
    reset_kv();

    const bool greedy = (temp <= 0.0f);
    std::vector<float> logits_buf;
    uint64_t rng = 0x9E3779B97F4A7C15ULL;

    int32_t tok = 0;
    if (!prefill(prompt, tok, greedy ? nullptr : &logits_buf, &stats.prefill_ms, err)) return false;
    if (!greedy) tok = sample_from_logits(logits_buf.data(), temp, top_p, top_k, rng);

    out_tokens.push_back(tok);
    if (on_token) on_token(tok);
    if (max_new_tokens <= 1 || tok == cfg_.eos_id) {
        stats.gen_tokens = (int) out_tokens.size();
        return true;
    }

    const bool do_dflash = use_spec && dflash_ != nullptr && greedy;
    const double t_dec0 = now_ms();

    if (!do_dflash) {
        while ((int) out_tokens.size() < max_new_tokens && n_past_ < opt_.max_ctx) {
            int32_t next_tok = 0;
            if (!decode_one(tok, next_tok, greedy ? nullptr : &logits_buf, err)) return false;
            if (!greedy) next_tok = sample_from_logits(logits_buf.data(), temp, top_p, top_k, rng);
            tok = next_tok;
            out_tokens.push_back(tok);
            if (on_token) on_token(tok);
            stats.verify_steps += 1;
            if (tok == cfg_.eos_id) break;
        }
    } else {
        // Inject prompt target hidden states into DFlash2 KV ring
        {
            const double ti0 = now_ms();
            if (!dflash_->inject(0, n_past_, stream_, err)) return false;
            stats.inject_ms += now_ms() - ti0;
        }
        std::vector<int32_t> drafts;
        int32_t blk_in[kMaxBlock];
        int32_t blk_out[kMaxBlock];
        int32_t anchor = tok;

        while ((int) out_tokens.size() < max_new_tokens && n_past_ < opt_.max_ctx) {
            const int rem = std::min(max_new_tokens - (int) out_tokens.size(), opt_.max_ctx - n_past_);
            const int n_max = std::min({opt_.dflash_nmax, dflash_->block() - 1, rem - 1});
            if (n_max < 1) {
                int32_t next_tok = 0;
                if (!decode_one(anchor, next_tok, nullptr, err)) return false;
                anchor = next_tok;
                out_tokens.push_back(anchor);
                if (on_token) on_token(anchor);
                stats.verify_steps += 1;
                if (anchor == cfg_.eos_id) break;
                continue;
            }

            // 1. Draft up to n_max tokens with CUDA-graphed DFlash2
            const double td0 = now_ms();
            if (!dflash_->draft_start(anchor, n_past_, n_max, opt_.dflash_pmin, head_slot_,
                                      nullptr, tok_embd_.type, stream_, err))
                return false;
            if (!dflash_->draft_finish(drafts, err)) return false;
            stats.draft_ms += now_ms() - td0;

            const int d = (int) drafts.size();
            const int B = 1 + d;
            blk_in[0] = anchor;
            for (int i = 0; i < d; ++i) blk_in[1 + i] = drafts[(size_t) i];
            stats.total_drafted += d;

            // 2. Single-pass target verify of all B tokens (1 CUDA Graph launch!)
            const double tv0 = now_ms();
            if (!decode_block(blk_in, B, blk_out, true, nullptr, err)) return false;
            stats.verify_ms += now_ms() - tv0;
            stats.verify_steps += 1;

            // 3. Exact lossless greedy verification
            int accepted = 0;
            while (accepted < d && blk_out[accepted] == drafts[(size_t) accepted]) ++accepted;
            stats.total_accepted += accepted;

            // Emit accepted drafts + bonus/correction token blk_out[accepted]
            bool hit_eos = false;
            for (int i = 0; i < accepted && (int) out_tokens.size() < max_new_tokens; ++i) {
                out_tokens.push_back(drafts[(size_t) i]);
                if (on_token) on_token(drafts[(size_t) i]);
                if (drafts[(size_t) i] == cfg_.eos_id) { hit_eos = true; break; }
            }
            const int32_t bonus = blk_out[accepted];
            if (!hit_eos && (int) out_tokens.size() < max_new_tokens) {
                out_tokens.push_back(bonus);
                if (on_token) on_token(bonus);
                if (bonus == cfg_.eos_id) hit_eos = true;
            }

            // Commit accepted positions [n_past_, n_past_ + accepted + 1) to KV and DFlash2 ring
            const int n_commit = accepted + 1;
            for (int p = n_past_; p < n_past_ + n_commit; ++p)
                for (int k = 0; k < tap_K_; ++k) dflash_->staged(p, k);
            const int prev_past = n_past_;
            n_past_ += n_commit;
            anchor = bonus;

            if (hit_eos || (int) out_tokens.size() >= max_new_tokens) break;

            // 4. Inject the newly committed positions into DFlash2 KV ring
            const double ti0 = now_ms();
            if (!dflash_->inject(prev_past, n_past_, stream_, err)) return false;
            stats.inject_ms += now_ms() - ti0;
        }
    }

    stats.decode_ms = now_ms() - t_dec0;
    stats.gen_tokens = (int) out_tokens.size();
    return true;
}

bool Nb43Engine::parity_probe(const std::vector<int32_t>& prompt, int n_gen, std::vector<int32_t>& gen_ids,
                              std::vector<std::pair<int32_t, float>>& top10_first, std::string& err) {
    reset_kv();
    gen_ids.clear();
    top10_first.clear();
    std::vector<float> logits;
    int32_t tok = 0;
    if (!prefill(prompt, tok, &logits, nullptr, err)) return false;

    // Extract top-10 logits for exact parity checking
    std::vector<int32_t> idx((size_t) cfg_.n_vocab);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[(size_t) a] > logits[(size_t) b]; });
    for (int i = 0; i < 10; ++i) top10_first.push_back({idx[(size_t) i], logits[(size_t) idx[(size_t) i]]});

    gen_ids.push_back(tok);
    for (int i = 1; i < n_gen; ++i) {
        int32_t next_tok = 0;
        if (!decode_one(tok, next_tok, nullptr, err)) return false;
        tok = next_tok;
        gen_ids.push_back(tok);
    }
    return true;
}

bool Nb43Engine::profile_breakdown(std::string& err) {
    // Zero-sync continuous-stream profiler: records GPU-side CUDA events with ZERO intermediate host syncs,
    // avoiding WDDM flush distortion and matching real CUDA Graph latency!
    const int n_ev = cfg_.n_layer * 12 + 16;
    std::vector<cudaEvent_t> evs((size_t) n_ev);
    for (auto& e : evs) cudaEventCreate(&e);

    const int E = cfg_.n_embd, F = cfg_.n_ff, qd = cfg_.n_head * kHeadDim;
    const float scale = 1.0f / std::sqrt((float) kHeadDim);
    const int64_t xq_cs = (int64_t) q8_1_row_bytes(E);
    const int64_t aq_cs = (int64_t) q8_1_row_bytes(qd);
    const int64_t actq_cs = (int64_t) q8_1_row_bytes(F);

    // 1. Seed 256 tokens of KV so attention timings reflect real context
    reset_kv();
    std::vector<int32_t> seed(256, 1000);
    seed[0] = cfg_.bos_id;
    int32_t nxt = 0;
    double pf256_ms = 0.0;
    if (!prefill(seed, nxt, nullptr, &pf256_ms, err)) return false;
    std::printf("PROFILE seed_pp256: %.2f ms (%.1f tok/s, cublas=%d)\n", pf256_ms, 256000.0 / pf256_ms, cublas_ok_ ? 1 : 0);

    // 2. Profile B=1 and B=8 decode pass per-stage (ZERO intermediate syncs)
    for (int B : {1, 8}) {
        int splits = 1, per_split = n_past_ + B;
        compute_splits(n_past_ + B, B, splits, per_split);
        const bool direct_attn = ((n_past_ + B) <= 4096);

        // Warmup 1 pass
        int32_t toks[8] = {1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007};
        int32_t outs[8] = {};
        if (!decode_block(toks, B, outs, false, nullptr, err)) return false;

        int ei = 0;
        auto mark = [&]() -> int {
            cudaEventRecord(evs[(size_t) ei], stream_);
            return ei++;
        };
        auto dt = [&](int a, int b) -> double {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, evs[(size_t) a], evs[(size_t) b]);
            return (double) ms;
        };

        struct LayerEv { int n1, qkv, rope, asp, amg, wo, n2, gu, swi, dn, end; int qkv_t, wo_t; };
        std::vector<LayerEv> lev((size_t) cfg_.n_layer);

        const int ev_start = mark();
        launch_embed_lookup(tok_embd_.w, tok_embd_.type, cfg_.n_vocab, tok_ids_d_, nullptr, B, E, h_, stream_);
        const float* pending_add = nullptr;
        for (int il = 0; il < cfg_.n_layer; ++il) {
            const auto& L = layers_[(size_t) (il % cfg_.n_layer_phys)];
            const bool need_qkv_xf = xf_for_type(L.wq.type, x_) || xf_for_type(L.wk.type, x_) || xf_for_type(L.wv.type, x_);
            auto& le = lev[(size_t) il];
            le.qkv_t = L.wq.type;
            le.wo_t = L.wo.type;
            le.n1 = mark();
            if (il == cfg_.n_layer_phys && !cfg_.skip_loop_final_norm)
                launch_interloop_norm_q8_1(h_, pending_add, output_norm_, L.attn_norm, cfg_.rms_eps, B, E, need_qkv_xf ? x_ : nullptr, xq_, nullptr, 0, 0, 0, 0, nullptr, stream_);
            else
                launch_resid_rms_q8_1(h_, pending_add, L.attn_norm, cfg_.rms_eps, B, E, need_qkv_xf ? x_ : nullptr, xq_, nullptr, 0, 0, 0, 0, nullptr, stream_);
            le.qkv = mark();
            {
                const Nb43Mat qkv_m[3] = {L.wq, L.wk, L.wv};
                float* const qkv_y[3] = {q_, k_, v_};
                dispatch_mv(qkv_m, qkv_y, 3, xq_, x_, xq_cs, B, opt_.use_mma, stream_);
            }
            le.rope = mark();
            uint8_t* k_lay = (uint8_t*) kv_k_ + (size_t) il * kv_layer_stride_bytes_;
            uint8_t* v_lay = (uint8_t*) kv_v_ + (size_t) il * kv_layer_stride_bytes_;
            launch_rope_norm_kv_store(q_, k_, v_, k_lay, v_lay, opt_.kv_mode, B, cfg_.n_head, cfg_.n_kv, cfg_.rope_theta, n_past_, nullptr, stream_);
            le.asp = mark();
            const bool need_o_xf = xf_for_type(L.wo.type, a_) != nullptr;
            if (direct_attn) {
                launch_gqa_decode_direct_q8_1(q_, k_lay, v_lay, opt_.kv_mode, B, cfg_.n_head, cfg_.n_kv, scale, n_past_, nullptr, need_o_xf ? a_ : nullptr, aq_, stream_);
                le.amg = mark();
            } else {
                launch_gqa_decode_split(q_, k_lay, v_lay, opt_.kv_mode, B, cfg_.n_head, cfg_.n_kv, scale, n_past_, splits, per_split, nullptr, attn_part_, stream_);
                le.amg = mark();
                launch_gqa_decode_merge_q8_1(attn_part_, B, cfg_.n_head, splits, nullptr, need_o_xf ? a_ : nullptr, aq_, stream_);
            }
            le.wo = mark();
            {
                float* const wo_y[1] = {o_};
                dispatch_mv(&L.wo, wo_y, 1, aq_, a_, aq_cs, B, opt_.use_mma, stream_);
            }
            le.n2 = mark();
            const bool need_gu_xf = xf_for_type(L.wgate.type, x_) || xf_for_type(L.wup.type, x_);
            launch_resid_rms_q8_1(h_, o_, L.ffn_norm, cfg_.rms_eps, B, E, need_gu_xf ? x_ : nullptr, xq_, nullptr, 0, 0, 0, 0, nullptr, stream_);
            le.gu = mark();
            {
                const Nb43Mat gu_m[2] = {L.wgate, L.wup};
                float* const gu_y[2] = {gate_, up_};
                dispatch_mv(gu_m, gu_y, 2, xq_, x_, xq_cs, B, opt_.use_mma, stream_);
            }
            le.swi = mark();
            launch_swiglu_q8_1(gate_, up_, B, F, xf_for_type(L.wdown.type, act_) ? act_ : nullptr, actq_, stream_);
            le.dn = mark();
            {
                float* const dn_y[1] = {o_};
                dispatch_mv(&L.wdown, dn_y, 1, actq_, act_, actq_cs, B, opt_.use_mma, stream_);
            }
            le.end = mark();
            pending_add = o_;
        }
        const int ev_head0 = mark();
        launch_resid_rms_q8_1(h_, pending_add, output_norm_, cfg_.rms_eps, B, E, xf_for_type(lm_head_.type, x_) ? x_ : nullptr, xq_, nullptr, 0, 0, 0, 0, nullptr, stream_);
        {
            float* const hd_y[1] = {logits_};
            dispatch_mv(&lm_head_, hd_y, 1, xq_, x_, xq_cs, B, opt_.use_mma, stream_);
        }
        const int ev_arg0 = mark();
        launch_argmax_rows(logits_, B, cfg_.n_vocab, argmax_d_, stream_);
        const int ev_end = mark();
        cudaStreamSynchronize(stream_);

        double t_emb = dt(ev_start, lev[0].n1);
        double t_norm1 = 0, t_qkv = 0, t_rope = 0, t_attn_sp = 0, t_attn_mg = 0;
        double t_wo = 0, t_norm2 = 0, t_gu = 0, t_swiglu = 0, t_down = 0;
        double t_qkv_q6 = 0, t_qkv_q4 = 0, t_wo_q5 = 0, t_wo_q6 = 0, t_wo_q4 = 0;
        for (int il = 0; il < cfg_.n_layer; ++il) {
            const auto& le = lev[(size_t) il];
            t_norm1 += dt(le.n1, le.qkv);
            const double d_qkv = dt(le.qkv, le.rope);
            t_qkv += d_qkv;
            if (le.qkv_t == 14) t_qkv_q6 += d_qkv; else if (le.qkv_t == 12) t_qkv_q4 += d_qkv;
            t_rope += dt(le.rope, le.asp);
            t_attn_sp += dt(le.asp, le.amg);
            t_attn_mg += dt(le.amg, le.wo);
            const double d_wo = dt(le.wo, le.n2);
            t_wo += d_wo;
            if (le.wo_t == 14) t_wo_q6 += d_wo; else if (le.wo_t == 13) t_wo_q5 += d_wo; else if (le.wo_t == 12) t_wo_q4 += d_wo;
            t_norm2 += dt(le.n2, le.gu);
            t_gu += dt(le.gu, le.swi);
            t_swiglu += dt(le.swi, le.dn);
            t_down += dt(le.dn, le.end);
        }
        const double t_head = dt(ev_head0, ev_arg0);
        const double t_argmax = dt(ev_arg0, ev_end);
        const double tot = dt(ev_start, ev_end);
        std::printf(
            "PROFILE B=%d (ctx=%d, splits=%d, direct=%d, mma=%d, bw=%d) total=%.2f ms (%.1f tok/s-eq, %.1f GB/s eff):\n"
            "  emb=%.3f norm1=%.3f qkv=%.3f (q6=%.3f q4=%.3f) rope=%.3f attn_sp=%.3f attn_mg=%.3f\n"
            "  wo=%.3f (q6=%.3f q5=%.3f q4=%.3f) norm2=%.3f gate_up=%.3f swiglu=%.3f down=%.3f\n"
            "  lm_head=%.3f argmax=%.3f\n",
            B, n_past_, splits, direct_attn ? 1 : 0, opt_.use_mma ? 1 : 0, opt_.use_bw_kernels ? 1 : 0,
            tot, 1000.0 / tot, 4201.0 / tot,
            t_emb, t_norm1, t_qkv, t_qkv_q6, t_qkv_q4, t_rope, t_attn_sp, t_attn_mg,
            t_wo, t_wo_q6, t_wo_q5, t_wo_q4, t_norm2, t_gu, t_swiglu, t_down, t_head, t_argmax);
    }

    // 3. Profile 1 layer of PP512 prefill (dequant vs native sm_120a TC GEMM vs FlashAttn2)
    if (cublas_ok_) {
        const int T = std::min(512, max_batch_);
        const auto& L = layers_[0];
        auto deq_one = [&](const Nb43Mat& M) {
            if (M.w_fast != nullptr && M.type == 14)
                bw::launch_dequant_q6k_fast_f16((const bw::BlkQ6K_Fast*) M.w_fast, ((int64_t) M.n_in * M.n_out) / 256, w_f16_, stream_);
            else
                launch_dequant_to_f16(M.w, M.type, M.n_in, M.n_out, w_f16_, stream_);
        };
        auto gemm_one = [&](const Nb43Mat& M, float* dst) {
            if (opt_.use_bw_kernels) bw::launch_gemm_f16_f32(w_f16_, x_f16_, dst, T, M.n_out, M.n_in, stream_);
            else cublas_gemm_f16(cublas_handle_, w_f16_, x_f16_, y_f16_, T, M.n_out, M.n_in);
        };
        auto time_fn = [&](auto&& fn) -> double {
            cudaEventRecord(evs[0], stream_);
            fn();
            cudaEventRecord(evs[1], stream_);
            cudaEventSynchronize(evs[1]);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, evs[0], evs[1]);
            return (double) ms;
        };
        double dt_deq_gu = time_fn([&] { deq_one(L.wgate); });
        double dt_gemm_gu = time_fn([&] { gemm_one(L.wgate, gate_); });
        double dt_deq_q6 = time_fn([&] { deq_one(L.wq); });
        double dt_gemm_q6 = time_fn([&] { gemm_one(L.wq, q_); });
        double dt_attn_pf = time_fn([&] {
            if (!opt_.use_bw_kernels ||
                !bw::launch_flash_attn_prefill(q_, kv_k_, kv_v_, (int) opt_.kv_mode,
                                               T, 0, cfg_.n_head, cfg_.n_kv, scale, a_, stream_)) {
                launch_gqa_prefill_attn(q_, kv_k_, kv_v_, opt_.kv_mode, T, 0, cfg_.n_head, cfg_.n_kv, scale, a_, stream_);
            }
        });
        const double tflops_gu = 2.0 * T * L.wgate.n_out * L.wgate.n_in / (dt_gemm_gu * 1e9);
        std::printf("PROFILE PP%d 1-layer (bw=%d): deq_q4k=%.3fms gemm_gu=%.3fms (%.1f TFLOP/s) deq_q6k=%.3fms gemm_q=%.3fms attn_pf=%.3fms (x44=%.1fms)\n",
                    T, opt_.use_bw_kernels ? 1 : 0, dt_deq_gu, dt_gemm_gu, tflops_gu, dt_deq_q6, dt_gemm_q6, dt_attn_pf, dt_attn_pf * 44.0);
    }

    for (auto& e : evs) cudaEventDestroy(e);
    return true;
}

}  // namespace maya::nb43
