// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_v1243_ds4_hy4.cu - CUDA / HIP / Q4_GPU_EMU entry points and launchers for
// Track 3A (v1.2.43 Hy4.1-Flash & DeepSeek-V4.1-Flash standalone kernels).

#include "q4g_v1243_ds4_hy4.h"
#include "q4k_v1243_ds4_hy4.h"

#include <mutex>
#include <stdexcept>
#include <string>

namespace {

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_hy4_row_top_part_entry(const q4a_row_top_part a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_row_top_part<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_hy4_row_top_merge_entry(const q4a_row_top_merge a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_row_top_merge<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_hy4_light_lpr16_entry(const q4a_light_lpr16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_light_lpr16<NT>(q4_item(), lds, a);
}

template <int NT, int NE_MAX>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_ds4_mx_down_rows2_entry(const q4a_mx_down_rows2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_mx_down_rows2<NT, NE_MAX>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_ds4_index_sdot4_entry(const q4a_index_sdot4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_index_sdot4<NT>(q4_item(), lds, a);
}

// Per-device graph-safe scratch table for 2-stage row_top (allocated once outside stream capture).
q4_row_top_part *get_row_top_scratch(int device_id, q4g_stream_t s, bool allow_alloc) {
    static std::mutex mu;
    static q4_row_top_part *bufs[64] = {};
    if (device_id < 0 || device_id >= 64) return nullptr;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (bufs[device_id] != nullptr) return bufs[device_id];
    }
    if (!allow_alloc) return nullptr;
    if (s != nullptr) {
        Q4G(StreamCaptureStatus) st = Q4G(StreamCaptureStatusNone);
        if (Q4G(StreamIsCapturing)(s, &st) != Q4G(Success) || st != Q4G(StreamCaptureStatusNone)) {
            (void) Q4G(GetLastError)();
            return nullptr;
        }
    }
    std::lock_guard<std::mutex> lk(mu);
    if (bufs[device_id] != nullptr) return bufs[device_id];
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4_row_top_part *p = nullptr;
    const size_t bytes = sizeof(q4_row_top_part) * (size_t) q4k_row_top_max_rows * (size_t) q4k_row_top_blocks;
    Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&p), bytes));
    bufs[device_id] = p;
    return p;
}

}  // namespace

namespace maya::v1243 {

void q4g_track3a_check() {
    q4g_check_kernel(&q4g_hy4_row_top_part_entry<q4k_row_top_part_nt>, q4k_row_top_part_nt,
                     "q4g_hy4_row_top_part<256>");
    q4g_check_kernel(&q4g_hy4_row_top_merge_entry<q4k_row_top_merge_nt>, q4k_row_top_merge_nt,
                     "q4g_hy4_row_top_merge<64>");
    q4g_check_kernel(&q4g_hy4_light_lpr16_entry<q4k_light_lpr16_nt>, q4k_light_lpr16_nt,
                     "q4g_hy4_light_lpr16<256>");
    q4g_check_kernel(&q4g_ds4_mx_down_rows2_entry<q4k_mx_down_nt, 1>, q4k_mx_down_nt, "q4g_ds4_mx_down_rows2<256,1>");
    q4g_check_kernel(&q4g_ds4_mx_down_rows2_entry<q4k_mx_down_nt, 2>, q4k_mx_down_nt, "q4g_ds4_mx_down_rows2<256,2>");
    q4g_check_kernel(&q4g_ds4_mx_down_rows2_entry<q4k_mx_down_nt, 4>, q4k_mx_down_nt, "q4g_ds4_mx_down_rows2<256,4>");
    q4g_check_kernel(&q4g_ds4_mx_down_rows2_entry<q4k_mx_down_nt, 8>, q4k_mx_down_nt, "q4g_ds4_mx_down_rows2<256,8>");
    q4g_check_kernel(&q4g_ds4_index_sdot4_entry<q4k_index_sdot4_nt>, q4k_index_sdot4_nt,
                     "q4g_ds4_index_sdot4<256>");
}

void hy4_row_top_reserve(int device_id) {
    (void) get_row_top_scratch(device_id, nullptr, true);
}

void hy4_row_top_2stage(int device_id, void *stream,
                        const float *x, int32_t rows, int32_t n, uint32_t ld, int32_t i0,
                        int32_t *out_i, float *out_v) {
    if (rows <= 0) return;
    if (rows > q4k_row_top_max_rows) {
        throw std::invalid_argument("hy4_row_top_2stage: rows exceeds q4k_row_top_max_rows");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);
    q4_row_top_part *parts = get_row_top_scratch(device_id, s, true);
    if (parts == nullptr) {
        throw std::runtime_error("hy4_row_top_2stage: call hy4_row_top_reserve() before graph capture");
    }

    q4a_row_top_part pa{};
    pa.x     = x;
    pa.parts = parts;
    pa.n     = n;
    pa.ld    = ld;
    void (*kp)(const q4a_row_top_part) = &q4g_hy4_row_top_part_entry<q4k_row_top_part_nt>;
    Q4_LAUNCH(kp, dim3((unsigned) q4k_row_top_blocks, (unsigned) rows, 1u),
              dim3((unsigned) q4k_row_top_part_nt), q4a_row_top_lds(q4k_row_top_part_nt), s, pa);
    Q4G_CHECK(Q4G(GetLastError)());

    q4a_row_top_merge ma{};
    ma.parts = parts;
    ma.out_i = out_i;
    ma.out_v = out_v;
    ma.i0    = i0;
    void (*km)(const q4a_row_top_merge) = &q4g_hy4_row_top_merge_entry<q4k_row_top_merge_nt>;
    Q4_LAUNCH(km, dim3((unsigned) rows, 1u, 1u),
              dim3((unsigned) q4k_row_top_merge_nt), q4a_row_top_lds(q4k_row_top_merge_nt), s, ma);
    Q4G_CHECK(Q4G(GetLastError)());
}

void hy4_light_lpr16_q8(int device_id, void *stream,
                        const uint8_t *const *d_expert_w,
                        const float *d_x_bucket,
                        float *d_y_bucket,
                        const float *d_scales,
                        int32_t n_active, int32_t n_out, int32_t n_in) {
    if (n_active <= 0 || n_out <= 0 || n_in <= 0) return;
    if ((n_in & 31) != 0) {
        throw std::invalid_argument("hy4_light_lpr16_q8: n_in must be a multiple of 32");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);
    q4a_light_lpr16 a{};
    a.expert_w = d_expert_w;
    a.x_bucket = d_x_bucket;
    a.y_bucket = d_y_bucket;
    a.scales   = d_scales;
    a.n_active = n_active;
    a.n_out    = n_out;
    a.n_in     = n_in;
    const unsigned gx = (unsigned) ((n_out + 15) / 16);
    void (*k)(const q4a_light_lpr16) = &q4g_hy4_light_lpr16_entry<q4k_light_lpr16_nt>;
    Q4_LAUNCH(k, dim3(gx, (unsigned) n_active, 1u), dim3((unsigned) q4k_light_lpr16_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void ds4_mx_down_rows2(int device_id, void *stream,
                       const uint8_t *const *d_expert_w,
                       const float *d_x,
                       const float *d_wts,
                       float *d_y,
                       int32_t n_groups, int32_t ne, int32_t n_embd, int32_t n_ff) {
    if (n_groups <= 0 || ne <= 0 || n_embd <= 0 || n_ff <= 0) return;
    if (ne > 8) {
        throw std::invalid_argument("ds4_mx_down_rows2: ne must be in [1, 8]");
    }
    if ((n_ff & 31) != 0) {
        throw std::invalid_argument("ds4_mx_down_rows2: n_ff must be a multiple of 32");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);
    q4a_mx_down_rows2 a{};
    a.expert_w = d_expert_w;
    a.x        = d_x;
    a.wts      = d_wts;
    a.y        = d_y;
    a.n_groups = n_groups;
    a.ne       = ne;
    a.n_embd   = n_embd;
    a.n_ff     = n_ff;
    // 16 groups of 16 lanes * 2 rows per group = 32 output rows per block
    const unsigned gx = (unsigned) ((n_embd + 31) / 32);
    void (*k)(const q4a_mx_down_rows2) = nullptr;
    if (ne <= 1)      k = &q4g_ds4_mx_down_rows2_entry<q4k_mx_down_nt, 1>;
    else if (ne <= 2) k = &q4g_ds4_mx_down_rows2_entry<q4k_mx_down_nt, 2>;
    else if (ne <= 4) k = &q4g_ds4_mx_down_rows2_entry<q4k_mx_down_nt, 4>;
    else              k = &q4g_ds4_mx_down_rows2_entry<q4k_mx_down_nt, 8>;
    Q4_LAUNCH(k, dim3(gx, (unsigned) n_groups, 1u), dim3((unsigned) q4k_mx_down_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void ds4_index_sdot4(int device_id, void *stream,
                     const int8_t *d_q_i8, const float *d_q_scale, const float *d_h_weight,
                     const int8_t *d_k_i8, const float *d_k_scale, float *d_scores,
                     int32_t n_heads, int32_t head_dim, int32_t n_keys) {
    if (n_heads <= 0 || head_dim <= 0 || n_keys <= 0) return;
    if ((head_dim & 3) != 0) {
        throw std::invalid_argument("ds4_index_sdot4: head_dim must be a multiple of 4");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);
    q4a_index_sdot4 a{};
    a.q_i8     = d_q_i8;
    a.q_scale  = d_q_scale;
    a.h_weight = d_h_weight;
    a.k_i8     = d_k_i8;
    a.k_scale  = d_k_scale;
    a.scores   = d_scores;
    a.n_heads  = n_heads;
    a.head_dim = head_dim;
    a.n_keys   = n_keys;
    const unsigned gx = (unsigned) ((n_keys + q4k_index_sdot4_nt - 1) / q4k_index_sdot4_nt);
    void (*k)(const q4a_index_sdot4) = &q4g_ds4_index_sdot4_entry<q4k_index_sdot4_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_index_sdot4_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void *v1243_dev_alloc(int device_id, size_t bytes) {
    void *p = nullptr;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Malloc)(&p, bytes ? bytes : 1u));
    return p;
}

void v1243_dev_free(int device_id, void *ptr) {
    if (ptr == nullptr) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Free)(ptr));
}

void v1243_h2d(int device_id, void *dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyHostToDevice)));
    // Synchronize the default stream so subsequent work on non-blocking streams sees the H2D write.
    Q4G_CHECK(Q4G(StreamSynchronize)(nullptr));
}

void v1243_d2h(int device_id, void *dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyDeviceToHost)));
}

void v1243_dev_sync(int device_id) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(DeviceSynchronize)());
}

void *v1243_stream_create(int device_id) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = nullptr;
    Q4G_CHECK(Q4G(StreamCreateWithFlags)(&s, Q4G(StreamNonBlocking)));
    return reinterpret_cast<void *>(s);
}

void v1243_stream_destroy(int device_id, void *stream) {
    if (stream == nullptr) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(StreamDestroy)(reinterpret_cast<q4g_stream_t>(stream)));
}

void v1243_stream_sync(int device_id, void *stream) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(StreamSynchronize)(reinterpret_cast<q4g_stream_t>(stream)));
}

void v1243_graph_begin(int device_id, void *stream) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(StreamBeginCapture)(reinterpret_cast<q4g_stream_t>(stream), Q4G(StreamCaptureModeThreadLocal)));
}

void *v1243_graph_end(int device_id, void *stream) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_graph_t g = nullptr;
    Q4G_CHECK(Q4G(StreamEndCapture)(reinterpret_cast<q4g_stream_t>(stream), &g));
    q4g_graph_exec_t exec = nullptr;
    try {
        Q4G_CHECK(q4g_graph_instantiate(&exec, g));
    } catch (...) {
        (void) Q4G(GraphDestroy)(g);
        throw;
    }
    (void) Q4G(GraphDestroy)(g);
    return reinterpret_cast<void *>(exec);
}

void v1243_graph_launch(int device_id, void *graph_exec, void *stream) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(GraphLaunch)(reinterpret_cast<q4g_graph_exec_t>(graph_exec),
                               reinterpret_cast<q4g_stream_t>(stream)));
}

void v1243_graph_destroy(int device_id, void *graph_exec) {
    if (graph_exec == nullptr) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(GraphExecDestroy)(reinterpret_cast<q4g_graph_exec_t>(graph_exec)));
}

}  // namespace maya::v1243
