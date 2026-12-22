// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4g_vision.cu - the vision tower's GPU runner (q4_vision_gpu.h): the patch embedding, the blocks and the merger
// of the Qwen3-VL tower on CUDA, HIP and the CPU emulation, with the same operations as the CPU tower (q4_vision.cpp,
// plan 3.1b) in the same order. The row kernels are gpu/q4k_vision.h's; every matmul is the engine's own GEMM.
//   - Matmuls: q4g_gemm_tc in its FP22 form where selected and supported (CUDA sm_70+, HIP with
//     WMMA): each activation splits into a high and a low F16 (the F32 weights and BF16 too), the products accumulate in
//     FP32, F(1e-5) against the FP32 GEMM. Elsewhere, and with MAYA_Q4_VISION_GEMM=canonical, the canonical q4g_gemm
//     (class B: the emulation's bits). F16 weights meet F32 activations either way, as in the CPU tower.
//   - Weights: the big matrices go to the device in chunks of rows as stored (F32, F16 or BF16), at most W_SLOT_BYTES
//     each; the GEMM reads them there. The small vectors (norms, biases) and the patch kernels come decoded from the CPU
//     tower.
//   - Attention: one head at a time. The keys and the transposed values of the head are packed (q4k_vpack); for a block
//     of queries the scores are a GEMM of the queries read in place from the qkv rows, the CPU tower's softmax runs on
//     them (q4k_vsoftmax), and a second GEMM writes the head's outputs straight into the attention rows.
//   - Memory: nothing stays on the device between pictures. One arena is taken for an encode and freed before it
//     returns: the activations (about N x (3 E + F) floats), a score tile sized to the free VRAM (128 MiB down to 4 MiB),
//     the FP22 GEMM's buffers and a weight chunk. With less free VRAM than that the CPU tower runs.
//
// Numerics: float noise against the CPU tower, not bits: the GEMMs sum in their own order, LayerNorm and softmax sum
// with q4_block_sum16 where the CPU tower sums in double. tests/qwen4moe/test_vision.cpp measures it.

#include "q4k_gemm_tc.h"
#include "q4k_vision.h"

#include "../q4_gguf.h"
#include "../q4_vision_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {

constexpr int VNT = 256;  // the row kernels' work-group

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_vln_entry(const q4a_vln a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_vln<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_vadd_entry(const q4a_vadd a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_vadd<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_vrope_entry(const q4a_vrope a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_vrope<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_vsoftmax_entry(const q4a_vsoftmax a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_vsoftmax<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_vpack_entry(const q4a_vpack a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_vpack<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_vround_entry(const q4a_vround a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_vround<NT>(q4_item(), lds, a);
}

constexpr size_t VRED_LDS = (size_t) Q4_RED_FLOATS(VNT) * sizeof(float);

// work-groups for `work` rows or groups of values: the bodies stride over the rest (at most 65535 per launch)
unsigned groups(int64_t work) {
    return (unsigned) std::max<int64_t>(1, std::min<int64_t>(work, 65535));
}

unsigned groups_for_values(int64_t total) {
    return groups((total + VNT - 1) / VNT);
}

// rule R4: every instance runs VNT threads on this device
void vision_kernels_check() {
    q4g_check_kernel(&q4k_vln_entry<VNT>, VNT, "q4k_vln<256>");
    q4g_check_kernel(&q4k_vadd_entry<VNT>, VNT, "q4k_vadd<256>");
    q4g_check_kernel(&q4k_vrope_entry<VNT>, VNT, "q4k_vrope<256>");
    q4g_check_kernel(&q4k_vsoftmax_entry<VNT>, VNT, "q4k_vsoftmax<256>");
    q4g_check_kernel(&q4k_vpack_entry<VNT>, VNT, "q4k_vpack<256>");
    q4g_check_kernel(&q4k_vround_entry<VNT>, VNT, "q4k_vround<256>");
}

// --- errors ------------------------------------------------------------------------------------------------------------

struct vg_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void ck(q4g_error_t e, const char * what) {
    if (e != Q4G(Success)) {
        (void) Q4G(GetLastError)();  // a failed allocation is not sticky: clear it so the text model's next call is clean
        throw vg_error(std::string(what) + ": " + Q4G(GetErrorString)(e));
    }
}

size_t elem_size(uint32_t type) {
    switch (type) {
        case q4::T_F32:
            return 4;
        case q4::T_F16:
        case q4::T_BF16:
            return 2;
        default:
            return 0;
    }
}

// MAYA_Q4_VISION_GEMM: auto (CUDA: FP22 if available; HIP: canonical), fp22, or canonical (q4g_gemm)
bool canonical_wanted() {
    static const bool c = [] {
        const char * e = std::getenv("MAYA_Q4_VISION_GEMM");
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        // FP22 passed the synthetic fixtures, but the shipped BF16 tower showed a larger
        // deviation from the CPU path on gfx1100. Keep it an explicit experiment on HIP.
        return e == nullptr || std::strcmp(e, "fp22") != 0;
#else
        return e != nullptr && std::strcmp(e, "canonical") == 0;
#endif
    }();
    return c;
}

// --- the per-device state: the stream, the kernel checks, the GEMM path (one tower at a time uses them) -----------------

struct vg_runtime {
    std::mutex   mu;
    bool         tried = false;
    std::string  why_not;  // non-empty: the runner cannot run on this device
    std::string  name;
    q4g_stream_t stream = nullptr;
    bool         fp22   = false;
};

// streams belong to the device on which they were made
vg_runtime & runtime(int device) {
    static std::mutex                mu;
    static std::map<int, vg_runtime> devices;
    std::lock_guard<std::mutex>      lock(mu);
    return devices[device];
}

bool runtime_ready(vg_runtime & rt, int device, std::string & err) {
    if (rt.tried) {
        err = rt.why_not;
        return rt.why_not.empty();
    }
    rt.tried = true;
    try {
        q4g_device_prop_t prop{};
        ck(Q4G(GetDeviceProperties)(&prop, device), "GetDeviceProperties");
        rt.name = prop.name;
        ck(Q4G(StreamCreateWithFlags)(&rt.stream, Q4G(StreamNonBlocking)), "StreamCreateWithFlags");
        vision_kernels_check();
        q4g_gemm_check();
        rt.fp22 = !canonical_wanted() && q4g_gemm_tc_supported();
        if (rt.fp22) {
            q4g_gemm_tc_check();
        }
    } catch (const std::exception & e) {
        rt.why_not = e.what();
    }
    err = rt.why_not;
    return rt.why_not.empty();
}

// --- the arena: one device allocation, carved into 256-byte aligned buffers, freed when the encode ends ----------------

struct vg_arena {
    uint8_t *    base = nullptr;
    size_t       size = 0;
    size_t       used = 0;
    q4g_stream_t st   = nullptr;

    vg_arena() = default;
    vg_arena(const vg_arena &) = delete;
    vg_arena & operator=(const vg_arena &) = delete;

    ~vg_arena() {
        if (base != nullptr) {
            if (st != nullptr) {
                (void) Q4G(StreamSynchronize)(st);  // nothing queued may still read or write it (an error path)
            }
            (void) Q4G(Free)(base);
        }
    }

    static size_t align(size_t n) { return (n + 255u) & ~(size_t) 255u; }

    template <typename T> T * take(size_t count) {
        const size_t b = align(count * sizeof(T));
        if (used + b > size) {
            throw vg_error("vision arena overrun (a sizing bug)");
        }
        T * p = reinterpret_cast<T *>(base + used);
        used += b;
        return p;
    }
};

constexpr size_t   W_SLOT_BYTES = (size_t) 24 << 20;  // a weight chunk as stored
constexpr size_t   HEADROOM     = (size_t) 64 << 20;  // the least left free, whatever job.keep_free says
constexpr int64_t  CANON_T      = 65535;              // q4g_gemm's most columns per launch
constexpr uint64_t TC_WR        = 32768;              // the FP22 GEMM's row scales (its strips of weight rows)
constexpr uint64_t TC_W16       = (uint64_t) 8 << 20;  // its widened weight strips, at least (F16 values, x2: hi, lo)

struct vg_plan {
    int64_t  N = 0, R = 0, E = 0, F = 0, H = 0, D = 0, K = 0, Hm = 0, O = 0, bq = 0;
    size_t   big   = 0;  // floats: qkv, the FFN's hidden rows, the im2col rows and the merger's hidden rows share it
    uint64_t w16   = 0;  // the FP22 GEMM's buffers, in elements (0: the canonical GEMM)
    uint64_t x16   = 0;
    size_t   total = 0;  // arena bytes
};

// the arena for N patches with a score tile of at most `scores` bytes (the FP22 activations get as many bytes)
vg_plan plan_for(const q4::vision_gpu_model & m, int64_t N, int64_t R, int64_t scores, bool fp22) {
    vg_plan p;
    p.N  = N;
    p.R  = R;
    p.E  = m.E;
    p.F  = m.F;
    p.H  = m.n_head;
    p.D  = m.d_head;
    p.K  = m.K;
    p.Hm = m.mm0.n_out;
    p.O  = m.mm2.n_out;
    p.bq = std::max<int64_t>(1, std::min<int64_t>(N, scores / std::max<int64_t>(1, N * 4)));
    if (p.bq > 128) {
        p.bq -= p.bq % 128;
    }
    p.big = std::max({ (size_t) (N * p.F), (size_t) (N * 3 * p.E), (size_t) (2 * N * p.K), (size_t) (R * p.Hm) });
    if (fp22) {
        const int64_t widest = std::max({ p.K, p.E, p.F, m.mm0.n_in, m.mm2.n_in, p.D, N });
        const auto    ldk    = (uint64_t) q4k_tc_ldk((int32_t) widest);
        p.w16                = std::max<uint64_t>(TC_W16, 128 * ldk);
        p.x16                = std::max<uint64_t>((uint64_t) scores / 4, 128 * ldk);
    }
    const size_t f   = sizeof(float);
    size_t       t   = 0;
    auto         add = [&](size_t bytes) { t += vg_arena::align(bytes); };
    add((size_t) (N * p.E) * f);                                // cur
    add((size_t) (N * p.E) * f);                                // ln (also att, and the position embeddings)
    add(std::max((size_t) (N * p.E), (size_t) (R * p.O)) * f);  // tmp (and the rows out)
    add(p.big * f);                                             // big
    add((size_t) (p.bq * N) * f);                               // scores of one head's query block
    add((size_t) (2 * N * p.D) * f);                            // the head's keys and transposed values
    add((size_t) (N * p.D) * f);                                // rotary tables
    add(W_SLOT_BYTES);                                          // a weight chunk as stored
    add((size_t) (10 * p.E + p.F) * f);                         // one block's vectors
    add((size_t) (5 * p.E + p.Hm + p.O) * f);                   // patch bias, pre/post LayerNorm, merger biases
    add(65536 * sizeof(uint16_t));                              // the GELU table
    if (fp22) {
        add((size_t) p.w16 * sizeof(uint16_t) * 2);  // w16, w16_lo
        add((size_t) p.x16 * sizeof(uint16_t) * 2);  // x16, x16_lo
        add((size_t) TC_WR * f);                     // inv_wr
        add((size_t) N * f);                         // inv_cs (a launch has at most N columns)
    }
    p.total = t;
    return p;
}

bool vision_run(const q4::vision_gpu_model & m, const q4::vision_gpu_job & job, int device, std::string & err,
         q4::vision_gpu_report & rep) {
    std::unique_lock<std::mutex> lock;
    q4g_stream_t                 active_stream = nullptr;
    int                          prev          = -1;
    rep = {};
    err.clear();
    try {
        {
            const q4g_error_t e = Q4G(GetDevice)(&prev);
            if (e != Q4G(Success)) {
                (void) Q4G(GetLastError)();
                prev = -1;
                throw vg_error(std::string("no usable GPU (") + Q4G(GetErrorString)(e) + ")");
            }
        }
        if (device < 0) {
            device = prev;
        }
        if (device != prev) {
            ck(Q4G(SetDevice)(device), "SetDevice");
        }
        vg_runtime & rt = runtime(device);
        lock            = std::unique_lock<std::mutex>(rt.mu);
        if (!runtime_ready(rt, device, err)) {
            throw vg_error(err);
        }
        active_stream = rt.stream;
        rep.device    = rt.name;
        rep.gemm      = rt.fp22 ? "fp22" : "canonical";
        const bool fp22 = rt.fp22;

        // --- what the encode needs ------------------------------------------------------------------------------------
        if (job.N <= 0 || job.R * 4 != job.N || job.N > INT32_MAX / 4 || !job.cols0 || !job.cols1 || !job.pe ||
            !job.rope || !job.out) {
            throw vg_error("a malformed job");
        }
        if (m.E <= 0 || m.n_head * m.d_head != m.E || m.d_head % 2 != 0 || m.layers.empty() ||
            m.mm0.n_in != 4 * m.E || m.mm2.n_in != m.mm0.n_out || !m.patch_w0 || !m.patch_w1 || !m.patch_b) {
            throw vg_error("an unsupported tower geometry");
        }
        auto mat_ok = [](const q4::vision_gpu_mat & w) {
            return w.data != nullptr && elem_size(w.type) != 0 && w.n_in > 0 && w.n_out > 0 &&
                   (size_t) w.n_in * elem_size(w.type) <= W_SLOT_BYTES;
        };
        for (const q4::vision_gpu_layer & L : m.layers) {
            if (!mat_ok(L.qkv) || !mat_ok(L.o) || !mat_ok(L.up) || !mat_ok(L.down)) {
                throw vg_error("a weight type the GPU tower does not read (it reads F32, F16 and BF16)");
            }
        }
        if (!mat_ok(m.mm0) || !mat_ok(m.mm2)) {
            throw vg_error("a weight type the GPU tower does not read (it reads F32, F16 and BF16)");
        }
        // the arena, with the largest score tile the free VRAM allows (128 MiB down to 4 MiB) while job.keep_free (the
        // engine's reserve: the room it leaves for the desktop and other programs) stays free
        size_t free_b = 0, total_b = 0;
        ck(Q4G(MemGetInfo)(&free_b, &total_b), "MemGetInfo");
        const size_t keep = std::max<size_t>((size_t) job.keep_free, HEADROOM);
        vg_plan      p;
        bool         fits = false;
        for (int64_t scores = (int64_t) 128 << 20; scores >= ((int64_t) 4 << 20); scores /= 2) {
            p = plan_for(m, job.N, job.R, scores, fp22);
            if (keep <= free_b && p.total <= free_b - keep) {
                fits = true;
                break;
            }
        }
        if (!fits) {
            throw vg_error("too little free VRAM: the tower needs " + std::to_string(p.total >> 20) + " MiB and " +
                           std::to_string(keep >> 20) + " MiB stay free for other programs (--reserve-gb), " +
                           std::to_string(free_b >> 20) + " MiB are free");
        }
        vg_arena ar;
        ck(Q4G(Malloc)((void **) &ar.base, p.total), "Malloc");
        ar.size  = p.total;
        ar.st    = rt.stream;
        rep.vram = p.total;

        const int64_t N = p.N, R = p.R, E = p.E, F = p.F, H = p.H, D = p.D, K = p.K, Hm = p.Hm, O = p.O;
        float *       cur  = ar.take<float>((size_t) (N * E));
        float *       ln   = ar.take<float>((size_t) (N * E));
        float *       tmp  = ar.take<float>(std::max((size_t) (N * E), (size_t) (R * O)));
        float *       big  = ar.take<float>(p.big);
        float *       sc   = ar.take<float>((size_t) (p.bq * N));
        float *       kh   = ar.take<float>((size_t) (2 * N * D));
        float *       vt   = kh + N * D;
        float *       rope = ar.take<float>((size_t) (N * D));
        uint8_t *     slot = ar.take<uint8_t>(W_SLOT_BYTES);
        float *       vec  = ar.take<float>((size_t) (10 * E + F));
        float *       gv   = ar.take<float>((size_t) (5 * E + Hm + O));
        uint16_t *    gtab = ar.take<uint16_t>(65536);
        q4g_tc_bufs   tb{};
        if (fp22) {
            tb.w16        = ar.take<uint16_t>((size_t) p.w16);
            tb.w16_lo     = ar.take<uint16_t>((size_t) p.w16);
            tb.cap_w16    = p.w16;
            tb.x16        = ar.take<uint16_t>((size_t) p.x16);
            tb.x16_lo     = ar.take<uint16_t>((size_t) p.x16);
            tb.cap_x16    = p.x16;
            tb.cap_x16_lo = p.x16;
            tb.inv_wr     = ar.take<float>((size_t) TC_WR);
            tb.cap_wr     = TC_WR;
            tb.inv_cs     = ar.take<float>((size_t) N);
            tb.cap_cs     = (uint64_t) N;
        }

        q4g_stream_t st       = rt.stream;
        auto         launched = [&](const char * what) { ck(Q4G(GetLastError)(), what); };
        auto         up       = [&](void * dst, const void * src, size_t bytes) {
            ck(Q4G(MemcpyAsync)(dst, src, bytes, Q4G(MemcpyHostToDevice), st), "MemcpyAsync");
        };
        // a host vector of n floats into the device at dst (nullptr stays nullptr)
        auto up_vec = [&](float * dst, const float * src, int64_t n) -> const float * {
            if (src == nullptr) {
                return nullptr;
            }
            up(dst, src, (size_t) n * sizeof(float));
            return dst;
        };
        auto vadd = [&](float * y, const float * a, const float * c, const float * b, const float * d, int64_t T,
                        int64_t n, int32_t gelu, const uint16_t * table, const char * what) {
            q4a_vadd v;
            v.y     = y;
            v.a     = a;
            v.c     = c;
            v.b     = b;
            v.d     = d;
            v.table = table;
            v.T     = T;
            v.n     = (int32_t) n;
            v.gelu  = gelu;
            {
                auto * k = &q4k_vadd_entry<VNT>;
                Q4_LAUNCH(k, dim3(groups_for_values(T * n)), dim3((unsigned) VNT), 0, st, v);
            }
            launched(what);
        };
        auto layer_norm = [&](const float * x, float * y, int64_t T, const float * w, const float * b,
                              const char * what) {
            q4a_vln v;
            v.x   = x;
            v.y   = y;
            v.w   = w;
            v.b   = b;
            v.T   = T;
            v.n   = (int32_t) E;
            v.eps = m.eps;
            {
                auto * k = &q4k_vln_entry<VNT>;
                Q4_LAUNCH(k, dim3(groups(T)), dim3((unsigned) VNT), VRED_LDS, st, v);
            }
            launched(what);
        };
        // y (T rows, row stride ldy) = x (T rows, row stride ldx) times the rows of w, a weight on the device
        auto gemm = [&](const q4_wdesc & w, const float * x, int64_t ldx, int64_t T, float * y, int64_t ldy) {
            int64_t tch = CANON_T;
            if (fp22) {
                // the launch's activations in F16 (hi and lo) fill x16: as many columns as it holds
                tch = (int64_t) (tb.cap_x16 / (uint64_t) q4k_tc_ldk(w.n_in));
                if (tch >= 128) {
                    tch -= tch % 128;
                }
            }
            tch = std::max<int64_t>(1, std::min(tch, T));
            for (int64_t t0 = 0; t0 < T; t0 += tch) {
                q4a_mm a{};
                a.w   = w;
                a.x   = x + t0 * ldx;
                a.ldx = (int32_t) ldx;
                a.y   = y + t0 * ldy;
                a.ldy = (int32_t) ldy;
                a.T   = (int32_t) std::min(tch, T - t0);
                if (fp22) {
                    q4g_gemm_tc(st, a, tb, false, true, nullptr, false);
                } else {
                    q4g_gemm(st, a);
                }
            }
        };
        // y (T rows of w.n_out) = x (T rows of w.n_in) times w's rows: the weight goes over in chunks of rows as stored.
        // x is rounded to BF16 first for a BF16 w when the CPU tower would (each such x is read by this matmul only).
        auto lin = [&](const q4::vision_gpu_mat & w, float * x, int64_t T, float * y) {
            if (m.round_bf16 && w.type == q4::T_BF16) {
                q4a_vround v;
                v.x     = x;
                v.total = T * w.n_in;
                {
                    auto * k = &q4k_vround_entry<VNT>;
                    Q4_LAUNCH(k, dim3(groups_for_values(v.total)), dim3((unsigned) VNT), 0, st, v);
                }
                launched("bf16 rounding");
            }
            const size_t  row_b = (size_t) w.n_in * elem_size(w.type);
            const int64_t rows  = std::max<int64_t>(1, (int64_t) (W_SLOT_BYTES / row_b));
            for (int64_t o0 = 0; o0 < w.n_out; o0 += rows) {
                const int64_t ro = std::min(rows, w.n_out - o0);
                up(slot, w.data + (size_t) o0 * row_b, (size_t) ro * row_b);
                q4_wdesc d{};
                d.data      = slot;
                d.row_bytes = row_b;
                d.type      = w.type;
                d.n_in      = (int32_t) w.n_in;
                d.n_out     = (int32_t) ro;
                gemm(d, x, w.n_in, T, y + o0, w.n_out);
            }
        };

        // --- the globals ----------------------------------------------------------------------------------------------
        const float *    d_patch_b = up_vec(gv, m.patch_b, E);
        const float *    d_pre_w   = up_vec(gv + E, m.pre_ln_w, E);
        const float *    d_pre_b   = up_vec(gv + 2 * E, m.pre_ln_b, E);
        const float *    d_post_w  = up_vec(gv + 3 * E, m.post_ln_w, E);
        const float *    d_post_b  = up_vec(gv + 4 * E, m.post_ln_b, E);
        const float *    d_mm0_b   = up_vec(gv + 5 * E, m.mm0_b, Hm);
        const float *    d_mm2_b   = up_vec(gv + 5 * E + Hm, m.mm2_b, O);
        const uint16_t * d_gelu    = nullptr;
        if (m.gelu_table != nullptr) {
            up(gtab, m.gelu_table, 65536 * sizeof(uint16_t));
            d_gelu = gtab;
        }
        const int32_t gelu_mode = d_gelu != nullptr ? q4_vgelu_table : q4_vgelu_formula;

        // --- patch embedding: cur = ((cols0 . w0 + cols1 . w1) + b) + pe -----------------------------------------------
        float * c0 = big;
        float * c1 = big + N * K;
        up(c0, job.cols0, (size_t) (N * K) * sizeof(float));
        if (job.cols1 != job.cols0) {
            up(c1, job.cols1, (size_t) (N * K) * sizeof(float));
        } else {
            c1 = c0;
        }
        up(ln, job.pe, (size_t) (N * E) * sizeof(float));
        up(rope, job.rope, (size_t) (N * D) * sizeof(float));
        q4::vision_gpu_mat pw0, pw1;
        pw0.data  = reinterpret_cast<const uint8_t *>(m.patch_w0);
        pw0.type  = q4::T_F32;
        pw0.n_in  = K;
        pw0.n_out = E;
        pw1       = pw0;
        pw1.data  = reinterpret_cast<const uint8_t *>(m.patch_w1);
        lin(pw0, c0, N, cur);
        lin(pw1, c1, N, tmp);
        vadd(cur, cur, tmp, d_patch_b, ln, N, E, q4_vgelu_none, nullptr, "patch embedding");
        if (d_pre_w != nullptr || d_pre_b != nullptr) {
            layer_norm(cur, cur, N, d_pre_w, d_pre_b, "pre-LayerNorm");
        }

        // Poll at completed layer boundaries, as the CPU tower does. A cancelled GPU
        // encode must not restart on the CPU; arena cleanup drains this private stream.
        const auto check_cancel = [&]() {
            if (job.cancel && *job.cancel) {
                ck(Q4G(StreamSynchronize)(st), "vision cancel boundary");
                if ((*job.cancel)()) {
                    rep.stopped = true;
                    throw vg_error("the picture read was stopped");
                }
            }
        };
        // --- the blocks -----------------------------------------------------------------------------------------------
        const float scale = 1.0f / std::sqrt((float) D);
        for (const q4::vision_gpu_layer & L : m.layers) {
            check_cancel();
            const float * ln1_w  = up_vec(vec, L.ln1_w, E);
            const float * ln1_b  = up_vec(vec + E, L.ln1_b, E);
            const float * o_b    = up_vec(vec + 2 * E, L.o_b, E);
            const float * ln2_w  = up_vec(vec + 3 * E, L.ln2_w, E);
            const float * ln2_b  = up_vec(vec + 4 * E, L.ln2_b, E);
            const float * down_b = up_vec(vec + 5 * E, L.down_b, E);
            const float * qkv_b  = up_vec(vec + 6 * E, L.qkv_b, 3 * E);
            const float * up_b   = up_vec(vec + 9 * E, L.up_b, F);

            layer_norm(cur, ln, N, ln1_w, ln1_b, "ln1");
            float * qkv = big;
            lin(L.qkv, ln, N, qkv);
            {
                q4a_vrope v;
                v.qkv    = qkv;
                v.bias   = qkv_b;
                v.rope   = rope;
                v.N      = N;
                v.n_head = (int32_t) H;
                v.d_head = (int32_t) D;
                {
                    auto * k = &q4k_vrope_entry<VNT>;
                    Q4_LAUNCH(k, dim3(groups_for_values(N * H * (D / 2))), dim3((unsigned) VNT), 0,
                          st, v);
                }
                launched("qkv rope");
            }

            // attention, one head at a time; the output goes to att (the ln buffer, read already)
            float * att = ln;
            for (int64_t h = 0; h < H; ++h) {
                q4a_vpack pk;
                pk.qkv    = qkv;
                pk.kh     = kh;
                pk.vt     = vt;
                pk.N      = N;
                pk.E      = (int32_t) E;
                pk.d_head = (int32_t) D;
                pk.h      = (int32_t) h;
                {
                    auto * k = &q4k_vpack_entry<VNT>;
                    Q4_LAUNCH(k, dim3(groups_for_values(N * D)), dim3((unsigned) VNT), 0, st, pk);
                }
                launched("pack head");
                q4_wdesc wk{};  // N rows of D: scores[i][key] = k[key] . q[i]
                wk.data      = reinterpret_cast<const uint8_t *>(kh);
                wk.row_bytes = (uint64_t) D * sizeof(float);
                wk.type      = q4::T_F32;
                wk.n_in      = (int32_t) D;
                wk.n_out     = (int32_t) N;
                q4_wdesc wv{};  // D rows of N: out[i][d] = sum over keys of p[i][key] v[key][d]
                wv.data      = reinterpret_cast<const uint8_t *>(vt);
                wv.row_bytes = (uint64_t) N * sizeof(float);
                wv.type      = q4::T_F32;
                wv.n_in      = (int32_t) N;
                wv.n_out     = (int32_t) D;
                for (int64_t q0 = 0; q0 < N; q0 += p.bq) {
                    const int64_t nq = std::min(p.bq, N - q0);
                    gemm(wk, qkv + q0 * 3 * E + h * D, 3 * E, nq, sc, N);
                    q4a_vsoftmax sm;
                    sm.s     = sc;
                    sm.rows  = nq;
                    sm.n     = (int32_t) N;
                    sm.ld    = (int32_t) N;
                    sm.scale = scale;
                    {
                        auto * k = &q4k_vsoftmax_entry<VNT>;
                        Q4_LAUNCH(k, dim3(groups(nq)), dim3((unsigned) VNT), VRED_LDS, st, sm);
                    }
                    launched("softmax");
                    gemm(wv, sc, N, nq, att + q0 * E + h * D, E);
                }
            }

            lin(L.o, att, N, tmp);
            vadd(cur, tmp, nullptr, o_b, cur, N, E, q4_vgelu_none, nullptr, "attention residual");

            layer_norm(cur, ln, N, ln2_w, ln2_b, "ln2");
            float * hid = big;
            lin(L.up, ln, N, hid);
            vadd(hid, hid, nullptr, up_b, nullptr, N, F, gelu_mode, d_gelu, "ffn gelu");
            lin(L.down, hid, N, tmp);
            vadd(cur, tmp, nullptr, down_b, cur, N, E, q4_vgelu_none, nullptr, "ffn residual");
        }

        check_cancel();
        // --- the merger: LayerNorm per patch, 2x2 windows as rows of 4E, mm.0, GELU, mm.2 -----------------------------
        if (d_post_w != nullptr || d_post_b != nullptr) {
            layer_norm(cur, cur, N, d_post_w, d_post_b, "post-LayerNorm");
        }
        float * mhid = big;
        lin(m.mm0, cur, R, mhid);
        vadd(mhid, mhid, nullptr, d_mm0_b, nullptr, R, Hm, gelu_mode, d_gelu, "merger gelu");
        lin(m.mm2, mhid, R, tmp);
        if (d_mm2_b != nullptr) {
            vadd(tmp, tmp, nullptr, d_mm2_b, nullptr, R, O, q4_vgelu_none, nullptr, "merger bias");
        }
        ck(Q4G(MemcpyAsync)(job.out, tmp, (size_t) (R * O) * sizeof(float), Q4G(MemcpyDeviceToHost), st), "rows out");
        ck(Q4G(StreamSynchronize)(st), "StreamSynchronize");
    } catch (const std::exception & e) {
        err = std::string("GPU vision tower: ") + e.what();
        if (active_stream != nullptr) {
            (void) Q4G(StreamSynchronize)(active_stream);
        }
        (void) Q4G(GetLastError)();
        if (prev >= 0 && device != prev) {
            (void) Q4G(SetDevice)(prev);
        }
        return false;
    }
    if (prev >= 0 && device != prev) {
        (void) Q4G(SetDevice)(prev);
    }
    return true;
}

}  // namespace

namespace q4 {

void register_vision_gpu() {
    set_vision_gpu(&vision_run);
}

}  // namespace q4
