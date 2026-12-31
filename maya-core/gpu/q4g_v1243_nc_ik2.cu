// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_v1243_nc_ik2.cu - CUDA / HIP / Q4_GPU_EMU launchers for Track 3B
// (v1.2.43 NemoChonk & Inkling 2 Mini standalone GPU kernels).

#include "q4g_v1243_nc_ik2.h"
#include "q4k_v1243_nc_ik2.h"

#include <stdexcept>

namespace {

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_nc_seal4_pack_entry(const q4a_seal4_codec a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_seal4_pack<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_nc_seal4_unpack_entry(const q4a_seal4_codec a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_seal4_unpack<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_nc_seal4_dot_entry(const q4a_seal4_dot a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_seal4_dot<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_nc_q8_float_gemv_entry(const q4a_q8_float_gemv a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_q8_float_gemv<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_nc_dhead_put_q8_entry(const q4a_dhead_put_q8 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_dhead_put_q8<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_ik2_cape_mask_entry(const q4a_ik2_cape_mask a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_cape_pool_mask<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_ik2_route_cape_entry(const q4a_ik2_route_cape a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_route_cape<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_ik2_case_skip_entry(const q4a_ik2_case_skip a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_route_case_skip<NT>(q4_item(), lds, a);
}

}  // namespace

namespace maya::v1243 {

void q4g_track3b_check() {
    q4g_check_kernel(&q4g_nc_seal4_pack_entry<q4k_seal4_nt>, q4k_seal4_nt, "q4g_nc_seal4_pack<256>");
    q4g_check_kernel(&q4g_nc_seal4_unpack_entry<q4k_seal4_nt>, q4k_seal4_nt, "q4g_nc_seal4_unpack<256>");
    q4g_check_kernel(&q4g_nc_seal4_dot_entry<q4k_seal4_nt>, q4k_seal4_nt, "q4g_nc_seal4_dot<256>");
    q4g_check_kernel(&q4g_nc_q8_float_gemv_entry<q4k_q8f_nt>, q4k_q8f_nt, "q4g_nc_q8_float_gemv<256>");
    q4g_check_kernel(&q4g_nc_dhead_put_q8_entry<q4k_dhead_q8_nt>, q4k_dhead_q8_nt, "q4g_nc_dhead_put_q8<256>");
    q4g_check_kernel(&q4g_ik2_cape_mask_entry<q4k_cape_nt>, q4k_cape_nt, "q4g_ik2_cape_mask<128>");
    q4g_check_kernel(&q4g_ik2_route_cape_entry<q4k_cape_nt>, q4k_cape_nt, "q4g_ik2_route_cape<128>");
    q4g_check_kernel(&q4g_ik2_case_skip_entry<q4k_case_nt>, q4k_case_nt, "q4g_ik2_case_skip<128>");
}

void nc_seal4_pack(int device_id, void *stream, const float *d_src_f32, uint8_t *d_dst_q4,
                   int32_t n_rows, int32_t dim) {
    if (n_rows <= 0 || dim <= 0) return;
    if ((dim & 31) != 0) throw std::invalid_argument("nc_seal4_pack: dim must be multiple of 32");
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_seal4_codec a{};
    a.src_f32 = d_src_f32;
    a.dst_q4  = d_dst_q4;
    a.n_rows  = n_rows;
    a.dim     = dim;
    const int total = n_rows * (dim / 32);
    const unsigned gx = (unsigned) ((total + q4k_seal4_nt - 1) / q4k_seal4_nt);
    void (*k)(const q4a_seal4_codec) = &q4g_nc_seal4_pack_entry<q4k_seal4_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_seal4_nt), 0, reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void nc_seal4_unpack(int device_id, void *stream, const uint8_t *d_src_q4, float *d_dst_f32,
                     int32_t n_rows, int32_t dim) {
    if (n_rows <= 0 || dim <= 0) return;
    if ((dim & 31) != 0) throw std::invalid_argument("nc_seal4_unpack: dim must be multiple of 32");
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_seal4_codec a{};
    a.src_q4  = d_src_q4;
    a.dst_f32 = d_dst_f32;
    a.n_rows  = n_rows;
    a.dim     = dim;
    const int total = n_rows * (dim / 32);
    const unsigned gx = (unsigned) ((total + q4k_seal4_nt - 1) / q4k_seal4_nt);
    void (*k)(const q4a_seal4_codec) = &q4g_nc_seal4_unpack_entry<q4k_seal4_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_seal4_nt), 0, reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void nc_seal4_dot(int device_id, void *stream, const float *d_q, const uint8_t *d_k_q4,
                  float *d_scores, float scale, int32_t n_keys, int32_t dim) {
    if (n_keys <= 0 || dim <= 0) return;
    if ((dim & 31) != 0) throw std::invalid_argument("nc_seal4_dot: dim must be multiple of 32");
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_seal4_dot a{};
    a.q      = d_q;
    a.k_q4   = d_k_q4;
    a.scores = d_scores;
    a.scale  = scale;
    a.n_keys = n_keys;
    a.dim    = dim;
    const unsigned gx = (unsigned) ((n_keys + q4k_seal4_nt - 1) / q4k_seal4_nt);
    void (*k)(const q4a_seal4_dot) = &q4g_nc_seal4_dot_entry<q4k_seal4_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_seal4_nt), 0, reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void nc_q8_float_gemv(int device_id, void *stream, const uint8_t *d_w, const float *d_x,
                      float *d_y, int32_t n_rows, int32_t n_out, int32_t n_in) {
    if (n_rows <= 0 || n_out <= 0 || n_in <= 0) return;
    if (n_rows > 8) throw std::invalid_argument("nc_q8_float_gemv: n_rows must be in [1, 8]");
    if ((n_in & 31) != 0) throw std::invalid_argument("nc_q8_float_gemv: n_in must be multiple of 32");
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_q8_float_gemv a{};
    a.w      = d_w;
    a.x      = d_x;
    a.y      = d_y;
    a.n_rows = n_rows;
    a.n_out  = n_out;
    a.n_in   = n_in;
    const unsigned gx = (unsigned) ((n_out + 15) / 16);
    void (*k)(const q4a_q8_float_gemv) = &q4g_nc_q8_float_gemv_entry<q4k_q8f_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_q8f_nt), 0, reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void nc_dhead_put_q8(int device_id, void *stream, const uint8_t *d_src_q8, const int32_t *d_pick_ids,
                     uint16_t *d_dst_bf16, int32_t k_vocab, int32_t dim) {
    if (k_vocab <= 0 || dim <= 0) return;
    if ((dim & 31) != 0) throw std::invalid_argument("nc_dhead_put_q8: dim must be multiple of 32");
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_dhead_put_q8 a{};
    a.src_q8   = d_src_q8;
    a.pick_ids = d_pick_ids;
    a.dst_bf16 = d_dst_bf16;
    a.k_vocab  = k_vocab;
    a.dim      = dim;
    const int nb = dim / 32;
    const unsigned gx = (unsigned) ((nb + q4k_dhead_q8_nt - 1) / q4k_dhead_q8_nt);
    void (*k)(const q4a_dhead_put_q8) = &q4g_nc_dhead_put_q8_entry<q4k_dhead_q8_nt>;
    Q4_LAUNCH(k, dim3(gx, (unsigned) k_vocab, 1u), dim3((unsigned) q4k_dhead_q8_nt), 0,
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void ik2_cape_pool_route(int device_id, void *stream,
                         const float *d_logits, const float *d_bias,
                         uint32_t *d_pool_mask, int32_t *d_top_ids, float *d_top_wts,
                         float scale, int32_t T, int32_t E, int32_t K, int32_t pool_size) {
    if (T <= 0 || E <= 0 || K <= 0) return;
    if (E > q4k_cape_nt || K > 16) throw std::invalid_argument("ik2_cape_pool_route: E <= 128, K <= 16 required");
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);

    q4a_ik2_cape_mask ma{};
    ma.logits    = d_logits;
    ma.bias      = d_bias;
    ma.pool_mask = d_pool_mask;
    ma.T         = T;
    ma.E         = E;
    ma.pool_size = pool_size;
    void (*km)(const q4a_ik2_cape_mask) = &q4g_ik2_cape_mask_entry<q4k_cape_nt>;
    Q4_LAUNCH(km, dim3(1u, 1u, 1u), dim3((unsigned) q4k_cape_nt), q4a_ik2_cape_lds(q4k_cape_nt), s, ma);
    Q4G_CHECK(Q4G(GetLastError)());

    q4a_ik2_route_cape ra{};
    ra.logits    = d_logits;
    ra.bias      = d_bias;
    ra.pool_mask = d_pool_mask;
    ra.top_ids   = d_top_ids;
    ra.top_wts   = d_top_wts;
    ra.scale     = scale;
    ra.T         = T;
    ra.E         = E;
    ra.K         = K;
    void (*kr)(const q4a_ik2_route_cape) = &q4g_ik2_route_cape_entry<q4k_cape_nt>;
    Q4_LAUNCH(kr, dim3((unsigned) T, 1u, 1u), dim3((unsigned) q4k_cape_nt), q4a_ik2_cape_lds(q4k_cape_nt), s, ra);
    Q4G_CHECK(Q4G(GetLastError)());
}

void ik2_case_skip_route(int device_id, void *stream,
                         const float *d_logits, const float *d_bias, const float *d_sd_t,
                         int32_t *d_top_ids, float *d_top_wts, uint32_t *d_skipped_mask,
                         float scale, int32_t E, int32_t K, int32_t case_skip) {
    if (E <= 0 || K <= 0) return;
    if (E > q4k_case_nt || K > 16) throw std::invalid_argument("ik2_case_skip_route: E <= 128, K <= 16 required");
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_ik2_case_skip a{};
    a.logits        = d_logits;
    a.bias          = d_bias;
    a.sd_t          = d_sd_t;
    a.top_ids       = d_top_ids;
    a.top_wts       = d_top_wts;
    a.skipped_mask  = d_skipped_mask;
    a.scale         = scale;
    a.E             = E;
    a.K             = K;
    a.case_skip     = case_skip;
    a.profimoe_drop = 0;
    void (*k)(const q4a_ik2_case_skip) = &q4g_ik2_case_skip_entry<q4k_case_nt>;
    Q4_LAUNCH(k, dim3(1u, 1u, 1u), dim3((unsigned) q4k_case_nt), q4a_ik2_cape_lds(q4k_case_nt),
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void ik2_profimoe_route(int device_id, void *stream,
                        const float *d_logits, const float *d_bias, const float *d_sd_t,
                        int32_t *d_top_ids, float *d_top_wts, uint32_t *d_skipped_mask,
                        float scale, int32_t E, int32_t K, int32_t profimoe_drop) {
    if (E <= 0 || K <= 0) return;
    if (E > q4k_case_nt || K > 16) throw std::invalid_argument("ik2_profimoe_route: E <= 128, K <= 16 required");
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_ik2_case_skip a{};
    a.logits        = d_logits;
    a.bias          = d_bias;
    a.sd_t          = d_sd_t;
    a.top_ids       = d_top_ids;
    a.top_wts       = d_top_wts;
    a.skipped_mask  = d_skipped_mask;
    a.scale         = scale;
    a.E             = E;
    a.K             = K;
    a.case_skip     = 0;
    a.profimoe_drop = profimoe_drop;
    void (*k)(const q4a_ik2_case_skip) = &q4g_ik2_case_skip_entry<q4k_case_nt>;
    Q4_LAUNCH(k, dim3(1u, 1u, 1u), dim3((unsigned) q4k_case_nt), q4a_ik2_cape_lds(q4k_case_nt),
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void *v1243b_dev_alloc(int device_id, size_t bytes) {
    void *p = nullptr;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Malloc)(&p, bytes ? bytes : 1u));
    return p;
}

void v1243b_dev_free(int device_id, void *ptr) {
    if (ptr == nullptr) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Free)(ptr));
}

void v1243b_h2d(int device_id, void *dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyHostToDevice)));
    Q4G_CHECK(Q4G(StreamSynchronize)(nullptr));
}

void v1243b_d2h(int device_id, void *dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyDeviceToHost)));
}

void v1243b_dev_sync(int device_id) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(DeviceSynchronize)());
}

}  // namespace maya::v1243
