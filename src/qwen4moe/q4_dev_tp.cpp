// Project Maya - qwen4moe
//
// q4_dev_tp.cpp - Tensor Parallel lossless weight slicing (EXL3 128-aligned tile slicing & GGUF block slicing) and
// multi-GPU upload for devices 0 .. tp_n - 1.

#include "q4_dev_tp.h"

#include "gpu/q4a_hc.h"
#include "q4_dev_forward.h"
#include "q4_exl3.h"
#include "q4_quant.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace {

using q4::error;
using q4::gguf_tensor;

constexpr uint64_t k_tp_align      = 256;
constexpr uint64_t k_tp_slab_bytes = 256ull << 20;

uint64_t al256(uint64_t n) {
    return (n + k_tp_align - 1u) & ~(k_tp_align - 1u);
}

// Per-rank bump allocator backed by 256 MiB device slabs (or dedicated slabs for larger tensors).
struct rank_pool {
    q4_dev_ops &                          ops;
    int                                   dev;
    std::vector<std::pair<int, void *>> & allocs;
    uint8_t *                             cur  = nullptr;
    uint64_t                              used = 0;
    uint64_t                              cap  = 0;
    uint64_t                              tot  = 0;

    uint8_t * take(uint64_t bytes) {
        const uint64_t need = al256(std::max<uint64_t>(bytes, 16u));
        if (cur == nullptr || used + need > cap) {
            const uint64_t sz = std::max<uint64_t>(k_tp_slab_bytes, need);
            void *         p  = ops.alloc(dev, (size_t) sz, q4_mem::device);
            allocs.emplace_back(dev, p);
            cur  = static_cast<uint8_t *>(p);
            used = 0;
            cap  = sz;
        }
        uint8_t * out = cur + used;
        used += need;
        tot += need;
        return out;
    }

    uint8_t * upload(const void * src, uint64_t bytes) {
        if (bytes == 0) {
            return nullptr;
        }
        uint8_t * dst = take(bytes);
        ops.copy(q4_launch{dev, q4_queue_copy}, dst, src, (size_t) bytes);
        return dst;
    }
};

std::vector<float> decode_vec(const gguf_tensor * t) {
    const int64_t      n0 = t->ne[0];
    const int64_t      nr = t->nrows();
    const uint64_t     rb = q4::row_bytes(t->type, n0);
    std::vector<float> out((size_t) (n0 * nr));
    for (int64_t r = 0; r < nr; ++r) {
        q4::dequantize_row(t->type, t->data + (uint64_t) r * rb, out.data() + r * n0, n0);
    }
    return out;
}

q4w_vec upload_vec_full(rank_pool & rp, const gguf_tensor * t) {
    q4w_vec v;
    if (t == nullptr) {
        return v;
    }
    const std::vector<float> f = decode_vec(t);
    v.data                     = reinterpret_cast<const float *>(rp.upload(f.data(), (uint64_t) f.size() * 4u));
    v.n                        = (int64_t) f.size();
    return v;
}

q4w_vec upload_vec_ranges(rank_pool & rp, const gguf_tensor * t,
                          const std::vector<std::pair<int64_t, int64_t>> & row_ranges, int64_t row_width) {
    q4w_vec v;
    if (t == nullptr) {
        return v;
    }
    const std::vector<float> full = decode_vec(t);
    std::vector<float>       out;
    int64_t                  total_rows = 0;
    for (const auto & rg : row_ranges) {
        total_rows += rg.second - rg.first;
    }
    out.reserve((size_t) (total_rows * row_width));
    for (const auto & rg : row_ranges) {
        const float * beg = full.data() + rg.first * row_width;
        const float * end = full.data() + rg.second * row_width;
        out.insert(out.end(), beg, end);
    }
    v.data = reinterpret_cast<const float *>(rp.upload(out.data(), (uint64_t) out.size() * 4u));
    v.n    = (int64_t) out.size();
    return v;
}

bool out_aligned(const gguf_tensor * t, int64_t count) {
    if (t == nullptr) {
        return true;
    }
    if (q4::is_exl3_type(t->type)) {
        return (count & 127) == 0;
    }
    return true;
}

bool in_aligned(const gguf_tensor * t, int64_t count) {
    if (t == nullptr) {
        return true;
    }
    if (q4::is_exl3_type(t->type)) {
        return (count & 127) == 0;
    }
    const q4::type_info * ti = q4::get_type_info(t->type);
    return ti != nullptr && ti->block > 0 && (count % ti->block) == 0;
}

q4_wdesc upload_mat_full(rank_pool & rp, const gguf_tensor * t) {
    q4_wdesc w;
    if (t == nullptr) {
        return w;
    }
    w.type      = t->type;
    w.n_in      = (int32_t) t->ne[0];
    w.n_out     = (int32_t) t->ne[1];
    w.row_bytes = q4::row_bytes(t->type, t->ne[0]);
    w.data      = rp.upload(t->data, t->nbytes);
    if (q4::is_exl3_type(t->type)) {
        w.cb  = t->x3->cb;
        w.suh = reinterpret_cast<const uint16_t *>(rp.upload(t->x3->suh, (uint64_t) t->ne[0] * 2u));
        w.svh = reinterpret_cast<const uint16_t *>(rp.upload(t->x3->svh, (uint64_t) t->ne[1] * 2u));
    }
    return w;
}

// Lossless output-dimension slicing across one or more [o0, o1) ranges (concatenated in order).
q4_wdesc upload_mat_out_ranges(rank_pool & rp, const gguf_tensor * t,
                               const std::vector<std::pair<int64_t, int64_t>> & ranges) {
    q4_wdesc w;
    if (t == nullptr) {
        return w;
    }
    const int64_t n_in  = t->ne[0];
    const int64_t n_out = t->ne[1];
    int64_t       out_r = 0;
    for (const auto & rg : ranges) {
        if (rg.first < 0 || rg.second > n_out || rg.second < rg.first) {
            throw error("q4_tp: output slice out of bounds for " + t->name);
        }
        out_r += rg.second - rg.first;
    }
    w.type      = t->type;
    w.n_in      = (int32_t) n_in;
    w.n_out     = (int32_t) out_r;
    w.row_bytes = q4::row_bytes(t->type, n_in);

    if (q4::is_exl3_type(t->type)) {
        const int      K      = t->x3->K;
        const uint64_t tb     = q4::exl3_tile_bytes(K);
        const int64_t  kt     = n_in / 16;
        const int64_t  nt_src = n_out / 16;
        const int64_t  nt_dst = out_r / 16;
        std::vector<uint8_t>  buf((size_t) ((uint64_t) kt * (uint64_t) nt_dst * tb));
        std::vector<uint16_t> svh((size_t) out_r);
        for (int64_t ti = 0; ti < kt; ++ti) {
            const uint8_t * srow = t->data + (uint64_t) ti * (uint64_t) nt_src * tb;
            uint8_t *       drow = buf.data() + (uint64_t) ti * (uint64_t) nt_dst * tb;
            int64_t         dt   = 0;
            for (const auto & rg : ranges) {
                const int64_t t0 = rg.first / 16;
                const int64_t tn = (rg.second - rg.first) / 16;
                std::memcpy(drow + (uint64_t) dt * tb, srow + (uint64_t) t0 * tb, (size_t) ((uint64_t) tn * tb));
                dt += tn;
            }
        }
        int64_t doff = 0;
        for (const auto & rg : ranges) {
            const int64_t len = rg.second - rg.first;
            std::memcpy(svh.data() + doff, t->x3->svh + rg.first, (size_t) len * sizeof(uint16_t));
            doff += len;
        }
        w.cb   = t->x3->cb;
        w.data = rp.upload(buf.data(), (uint64_t) buf.size());
        w.suh  = reinterpret_cast<const uint16_t *>(rp.upload(t->x3->suh, (uint64_t) n_in * 2u));
        w.svh  = reinterpret_cast<const uint16_t *>(rp.upload(svh.data(), (uint64_t) out_r * 2u));
    } else {
        const uint64_t       rb = w.row_bytes;
        std::vector<uint8_t> buf((size_t) ((uint64_t) out_r * rb));
        int64_t              doff = 0;
        for (const auto & rg : ranges) {
            const int64_t len = rg.second - rg.first;
            std::memcpy(buf.data() + (uint64_t) doff * rb, t->data + (uint64_t) rg.first * rb,
                        (size_t) ((uint64_t) len * rb));
            doff += len;
        }
        w.data = rp.upload(buf.data(), (uint64_t) buf.size());
    }
    return w;
}

// Lossless input-dimension slicing across one or more [i0, i1) ranges (concatenated in order).
q4_wdesc upload_mat_in_ranges(rank_pool & rp, const gguf_tensor * t,
                              const std::vector<std::pair<int64_t, int64_t>> & ranges) {
    q4_wdesc w;
    if (t == nullptr) {
        return w;
    }
    const int64_t n_in  = t->ne[0];
    const int64_t n_out = t->ne[1];
    int64_t       in_r  = 0;
    for (const auto & rg : ranges) {
        if (rg.first < 0 || rg.second > n_in || rg.second < rg.first) {
            throw error("q4_tp: input slice out of bounds for " + t->name);
        }
        in_r += rg.second - rg.first;
    }
    w.type      = t->type;
    w.n_in      = (int32_t) in_r;
    w.n_out     = (int32_t) n_out;
    w.row_bytes = q4::row_bytes(t->type, in_r);

    if (q4::is_exl3_type(t->type)) {
        const int      K  = t->x3->K;
        const uint64_t tb = q4::exl3_tile_bytes(K);
        const int64_t  nt = n_out / 16;
        std::vector<uint8_t>  buf((size_t) ((uint64_t) (in_r / 16) * (uint64_t) nt * tb));
        std::vector<uint16_t> suh((size_t) in_r);
        int64_t               dt_in = 0, d_in = 0;
        for (const auto & rg : ranges) {
            const int64_t  len = rg.second - rg.first;
            const uint64_t off = (uint64_t) (rg.first / 16) * (uint64_t) nt * tb;
            const uint64_t nb  = (uint64_t) (len / 16) * (uint64_t) nt * tb;
            std::memcpy(buf.data() + (uint64_t) dt_in * (uint64_t) nt * tb, t->data + off, (size_t) nb);
            std::memcpy(suh.data() + d_in, t->x3->suh + rg.first, (size_t) len * sizeof(uint16_t));
            dt_in += len / 16;
            d_in += len;
        }
        w.cb   = t->x3->cb;
        w.data = rp.upload(buf.data(), (uint64_t) buf.size());
        w.suh  = reinterpret_cast<const uint16_t *>(rp.upload(suh.data(), (uint64_t) in_r * 2u));
        w.svh  = reinterpret_cast<const uint16_t *>(rp.upload(t->x3->svh, (uint64_t) n_out * 2u));
    } else {
        const q4::type_info * ti = q4::get_type_info(t->type);
        if (ti == nullptr || ti->block <= 0) {
            throw error("q4_tp: unknown GGUF type for " + t->name);
        }
        for (const auto & rg : ranges) {
            if ((rg.first % ti->block) != 0 || ((rg.second - rg.first) % ti->block) != 0) {
                throw error("q4_tp: unaligned GGUF input slice for " + t->name);
            }
        }
        const uint64_t       src_rb = q4::row_bytes(t->type, n_in);
        const uint64_t       dst_rb = w.row_bytes;
        std::vector<uint8_t> buf((size_t) ((uint64_t) n_out * dst_rb));
        for (int64_t o = 0; o < n_out; ++o) {
            uint8_t * drow = buf.data() + (uint64_t) o * dst_rb;
            uint64_t  doff = 0;
            for (const auto & rg : ranges) {
                const uint64_t soff = (uint64_t) (rg.first / ti->block) * (uint64_t) ti->bytes;
                const uint64_t nb   = (uint64_t) ((rg.second - rg.first) / ti->block) * (uint64_t) ti->bytes;
                std::memcpy(drow + doff, t->data + (uint64_t) o * src_rb + soff, (size_t) nb);
                doff += nb;
            }
        }
        w.data = rp.upload(buf.data(), (uint64_t) buf.size());
    }
    return w;
}

// Uploads a 3-D routed expert tensor partitioned round-robin (e % tp_n == rank), building a device pointer table
// [n_expert] with nullptr for remote experts and returning a host mirror of the same pointers for moe_host.
q4_wdesc upload_experts_tp(rank_pool & rp, const gguf_tensor * t, int rank, int tp_n,
                           std::vector<const uint8_t *> & host_ptrs, uint64_t & exp_bytes_out, bool full_all = false) {
    q4_wdesc w;
    host_ptrs.clear();
    if (t == nullptr) {
        return w;
    }
    const int64_t  ne = t->ne[2];
    const uint64_t rb = q4::row_bytes(t->type, t->ne[0]);
    const uint64_t eb = rb * (uint64_t) t->ne[1];
    w.type            = t->type;
    w.n_in            = (int32_t) t->ne[0];
    w.n_out           = (int32_t) t->ne[1];
    w.row_bytes       = rb;

    if (full_all) {
        w.data          = rp.upload(t->data, t->nbytes);
        w.expert_stride = eb;
        exp_bytes_out += al256(t->nbytes);
    } else {
        host_ptrs.assign((size_t) ne, nullptr);
        uint64_t n_owned = 0;
        for (int64_t e = 0; e < ne; ++e) {
            if ((int) (e % tp_n) == rank) {
                ++n_owned;
            }
        }
        const uint64_t stride = al256(eb);
        uint8_t *      pool   = n_owned > 0 ? rp.take(n_owned * stride) : nullptr;
        uint64_t       idx    = 0;
        for (int64_t e = 0; e < ne; ++e) {
            if ((int) (e % tp_n) == rank) {
                uint8_t * dst = pool + idx * stride;
                rp.ops.copy(q4_launch{rp.dev, q4_queue_copy}, dst, t->data + (uint64_t) e * eb, (size_t) eb);
                host_ptrs[(size_t) e] = dst;
                ++idx;
            }
        }
        w.experts = reinterpret_cast<const uint8_t * const *>(
            rp.upload(host_ptrs.data(), (uint64_t) host_ptrs.size() * sizeof(const uint8_t *)));
        exp_bytes_out += n_owned * stride;
    }

    if (q4::is_exl3_type(t->type)) {
        w.cb  = t->x3->cb;
        w.suh = reinterpret_cast<const uint16_t *>(rp.upload(t->x3->suh, (uint64_t) ne * (uint64_t) t->ne[0] * 2u));
        w.svh = reinterpret_cast<const uint16_t *>(rp.upload(t->x3->svh, (uint64_t) ne * (uint64_t) t->ne[1] * 2u));
    }
    return w;
}

// Uploads a 3-D expert tensor [n_in, n_out, ne] sliced along output rows [o0, o1) for every expert (contiguous pool),
// used for Tensor-Parallel MoE (n_ff / tp_n per GPU) with zero load imbalance across ranks.
q4_wdesc upload_experts_out_shard(rank_pool & rp, const gguf_tensor * t, int64_t o0, int64_t o1,
                                  uint64_t & exp_bytes_out) {
    q4_wdesc w;
    if (t == nullptr) {
        return w;
    }
    const int64_t n_in  = t->ne[0];
    const int64_t n_out = t->ne[1];
    const int64_t ne    = t->ne[2];
    const int64_t out_r = o1 - o0;
    if (o0 < 0 || o1 > n_out || out_r <= 0) {
        throw error("q4_tp: expert output slice out of bounds for " + t->name);
    }
    w.type      = t->type;
    w.n_in      = (int32_t) n_in;
    w.n_out     = (int32_t) out_r;
    w.row_bytes = q4::row_bytes(t->type, n_in);

    if (q4::is_exl3_type(t->type)) {
        const int      K      = t->x3->K;
        const uint64_t tb     = q4::exl3_tile_bytes(K);
        const int64_t  kt     = n_in / 16;
        const int64_t  nt_src = n_out / 16;
        const int64_t  nt_dst = out_r / 16;
        const int64_t  t0     = o0 / 16;
        const uint64_t eb_src = (uint64_t) kt * (uint64_t) nt_src * tb;
        const uint64_t eb_dst = (uint64_t) kt * (uint64_t) nt_dst * tb;
        const uint64_t stride = al256(eb_dst);
        uint8_t *      pool   = rp.take((uint64_t) ne * stride);
        std::vector<uint8_t>  buf((size_t) eb_dst);
        std::vector<uint16_t> svh((size_t) ((uint64_t) ne * (uint64_t) out_r));
        for (int64_t e = 0; e < ne; ++e) {
            const uint8_t * src_e = t->data + (uint64_t) e * eb_src;
            for (int64_t ti = 0; ti < kt; ++ti) {
                std::memcpy(buf.data() + (uint64_t) ti * (uint64_t) nt_dst * tb,
                            src_e + ((uint64_t) ti * (uint64_t) nt_src + (uint64_t) t0) * tb,
                            (size_t) ((uint64_t) nt_dst * tb));
            }
            rp.ops.copy(q4_launch{rp.dev, q4_queue_copy}, pool + (uint64_t) e * stride, buf.data(), (size_t) eb_dst);
            std::memcpy(svh.data() + (uint64_t) e * (uint64_t) out_r,
                        t->x3->svh + (uint64_t) e * (uint64_t) n_out + (uint64_t) o0,
                        (size_t) out_r * sizeof(uint16_t));
        }
        w.cb            = t->x3->cb;
        w.data          = pool;
        w.expert_stride = stride;
        w.suh           = reinterpret_cast<const uint16_t *>(rp.upload(t->x3->suh, (uint64_t) ne * (uint64_t) n_in * 2u));
        w.svh           = reinterpret_cast<const uint16_t *>(rp.upload(svh.data(), (uint64_t) svh.size() * 2u));
        exp_bytes_out += (uint64_t) ne * stride;
    } else {
        const uint64_t rb     = w.row_bytes;
        const uint64_t eb_src = rb * (uint64_t) n_out;
        const uint64_t eb_dst = rb * (uint64_t) out_r;
        const uint64_t stride = al256(eb_dst);
        uint8_t *      pool   = rp.take((uint64_t) ne * stride);
        for (int64_t e = 0; e < ne; ++e) {
            const uint8_t * src_e = t->data + (uint64_t) e * eb_src + (uint64_t) o0 * rb;
            rp.ops.copy(q4_launch{rp.dev, q4_queue_copy}, pool + (uint64_t) e * stride, src_e, (size_t) eb_dst);
        }
        w.data          = pool;
        w.expert_stride = stride;
        exp_bytes_out += (uint64_t) ne * stride;
    }
    return w;
}

// Uploads a 3-D expert tensor [n_in, n_out, ne] sliced along input columns [i0, i1) for every expert (contiguous pool).
q4_wdesc upload_experts_in_shard(rank_pool & rp, const gguf_tensor * t, int64_t i0, int64_t i1,
                                 uint64_t & exp_bytes_out) {
    q4_wdesc w;
    if (t == nullptr) {
        return w;
    }
    const int64_t n_in  = t->ne[0];
    const int64_t n_out = t->ne[1];
    const int64_t ne    = t->ne[2];
    const int64_t in_r  = i1 - i0;
    if (i0 < 0 || i1 > n_in || in_r <= 0) {
        throw error("q4_tp: expert input slice out of bounds for " + t->name);
    }
    w.type      = t->type;
    w.n_in      = (int32_t) in_r;
    w.n_out     = (int32_t) n_out;
    w.row_bytes = q4::row_bytes(t->type, in_r);

    if (q4::is_exl3_type(t->type)) {
        const int      K      = t->x3->K;
        const uint64_t tb     = q4::exl3_tile_bytes(K);
        const int64_t  kt_src = n_in / 16;
        const int64_t  kt_dst = in_r / 16;
        const int64_t  nt     = n_out / 16;
        const uint64_t eb_src = (uint64_t) kt_src * (uint64_t) nt * tb;
        const uint64_t eb_dst = (uint64_t) kt_dst * (uint64_t) nt * tb;
        const uint64_t off    = (uint64_t) (i0 / 16) * (uint64_t) nt * tb;
        const uint64_t stride = al256(eb_dst);
        uint8_t *      pool   = rp.take((uint64_t) ne * stride);
        std::vector<uint16_t> suh((size_t) ((uint64_t) ne * (uint64_t) in_r));
        for (int64_t e = 0; e < ne; ++e) {
            const uint8_t * src_e = t->data + (uint64_t) e * eb_src + off;
            rp.ops.copy(q4_launch{rp.dev, q4_queue_copy}, pool + (uint64_t) e * stride, src_e, (size_t) eb_dst);
            std::memcpy(suh.data() + (uint64_t) e * (uint64_t) in_r,
                        t->x3->suh + (uint64_t) e * (uint64_t) n_in + (uint64_t) i0,
                        (size_t) in_r * sizeof(uint16_t));
        }
        w.cb            = t->x3->cb;
        w.data          = pool;
        w.expert_stride = stride;
        w.suh           = reinterpret_cast<const uint16_t *>(rp.upload(suh.data(), (uint64_t) suh.size() * 2u));
        w.svh           = reinterpret_cast<const uint16_t *>(rp.upload(t->x3->svh, (uint64_t) ne * (uint64_t) n_out * 2u));
        exp_bytes_out += (uint64_t) ne * stride;
    } else {
        const q4::type_info * ti = q4::get_type_info(t->type);
        if (ti == nullptr || ti->block <= 0 || (i0 % ti->block) != 0 || (in_r % ti->block) != 0) {
            throw error("q4_tp: unaligned GGUF expert input slice for " + t->name);
        }
        const uint64_t       src_rb = q4::row_bytes(t->type, n_in);
        const uint64_t       dst_rb = w.row_bytes;
        const uint64_t       soff   = (uint64_t) (i0 / ti->block) * (uint64_t) ti->bytes;
        const uint64_t       eb_src = src_rb * (uint64_t) n_out;
        const uint64_t       eb_dst = dst_rb * (uint64_t) n_out;
        const uint64_t       stride = al256(eb_dst);
        uint8_t *            pool   = rp.take((uint64_t) ne * stride);
        std::vector<uint8_t> buf((size_t) eb_dst);
        for (int64_t e = 0; e < ne; ++e) {
            const uint8_t * src_e = t->data + (uint64_t) e * eb_src;
            for (int64_t o = 0; o < n_out; ++o) {
                std::memcpy(buf.data() + (uint64_t) o * dst_rb, src_e + (uint64_t) o * src_rb + soff, (size_t) dst_rb);
            }
            rp.ops.copy(q4_launch{rp.dev, q4_queue_copy}, pool + (uint64_t) e * stride, buf.data(), (size_t) eb_dst);
        }
        w.data          = pool;
        w.expert_stride = stride;
        exp_bytes_out += (uint64_t) ne * stride;
    }
    return w;
}

void repack_hc_on_rank(q4_dev_ops & ops, int dev, const q4::hparams & hp, const q4w_views & v) {
    const int64_t                       hc = hp.hc_mult, E = hp.n_embd;
    std::vector<q4_wdesc>               jobs;
    std::unordered_set<const uint8_t *> seen;
    auto consider = [&](const q4_wdesc & down, const q4_wdesc & up, const q4_wdesc & inj, const q4_wdesc & di,
                        int32_t di_lo) {
        if (q4_hc_site_fusable(down, up, inj, di, di_lo, hc, E) && seen.insert(up.data).second) {
            jobs.push_back(up);
        }
    };
    for (const q4w_layer & L : v.layers) {
        consider(L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di, L.hc_attn_n_lo);
        consider(L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, L.hc_ffn_n_lo);
        if (L.mtp) {
            consider(L.head_down, L.head_up, q4_wdesc{}, q4_wdesc{}, 0);
        }
    }
    if (v.head_up.data != nullptr) {
        consider(v.head_down, v.head_up, q4_wdesc{}, q4_wdesc{}, 0);
    }
    uint64_t max_b = 0;
    for (const q4_wdesc & up : jobs) {
        max_b = std::max(max_b, (uint64_t) up.n_out * up.row_bytes);
    }
    if (max_b == 0) {
        return;
    }
    const q4_launch l{dev, q4_queue_compute};
    void *          tmp = ops.alloc(dev, (size_t) max_b, q4_mem::device);
    try {
        for (const q4_wdesc & up : jobs) {
            const size_t  bytes = (size_t) ((uint64_t) up.n_out * up.row_bytes);
            q4a_hc_repack r{};
            r.src    = reinterpret_cast<const uint16_t *>(up.data);
            r.dst    = static_cast<uint16_t *>(tmp);
            r.hc     = (int32_t) hc;
            r.n_embd = (int32_t) E;
            r.n_rank = up.n_in;
            ops.hc_repack_up(l, r);
            ops.copy(l, const_cast<uint8_t *>(up.data), tmp, bytes);
        }
        ops.sync(l);
    } catch (...) {
        ops.release(dev, tmp, q4_mem::device);
        throw;
    }
    ops.release(dev, tmp, q4_mem::device);
}

}  // namespace

void q4_tp_release(q4_dev_ops & ops, q4_tp_plan & p) {
    for (const auto & a : p.allocs) {
        try {
            ops.sync(q4_launch{a.first, q4_queue_compute});
            ops.sync(q4_launch{a.first, q4_queue_copy});
            ops.release(a.first, a.second, q4_mem::device);
        } catch (...) {
        }
    }
    p.allocs.clear();
    p.views.clear();
    p.exps.clear();
}

q4_tp_plan q4_tp_build(q4_dev_ops & ops, const q4::model & m, int tp_n, bool mtp, bool repack_hc) {
    if (tp_n < 2) {
        throw error("q4_tp_build: tp_n must be >= 2");
    }
    if (ops.n_devices() < tp_n) {
        throw error("GPU backend: --tp " + std::to_string(tp_n) + " needs " + std::to_string(tp_n) +
                    " GPUs, found " + std::to_string(ops.n_devices()));
    }
    if (mtp && !m.has_mtp()) {
        throw error("q4_tp_build: MTP was requested, but " + m.mtp_note());
    }
    const q4::hparams &       hp = m.hp();
    const q4::model_tensors & w  = m.w();
    if (hp.n_expert < (uint32_t) tp_n) {
        throw error("GPU backend: --tp " + std::to_string(tp_n) + " exceeds model expert count (" +
                    std::to_string(hp.n_expert) + ")");
    }

    q4_tp_plan p;
    p.tp_n    = tp_n;
    p.rank_hp = hp;
    const uint32_t n_planned = mtp ? hp.n_layer_all : hp.n_layer;
    p.tp_attn.assign(n_planned, 0);
    p.tp_moe_ff.assign(n_planned, 0);
    p.views.resize((size_t) tp_n);
    p.exps.resize((size_t) tp_n);
    p.dev_bytes.assign((size_t) tp_n, 0);
    p.exp_bytes.assign((size_t) tp_n, 0);
    p.mtp_bytes.assign((size_t) tp_n, 0);
    p.exp_slots.assign((size_t) tp_n, 0);

    // 1. Decide GDN head-sharding eligibility (uniform across all GDN layers).
    // Note: GDN maps value head h to key head kh = h % Hk (modulo), so rank r owns key heads [r*Hk_r, (r+1)*Hk_r)
    // and value head stripes [g*Hk + r*Hk_r, g*Hk + (r+1)*Hk_r) for each g in 0 .. Hv/Hk - 1 (each stripe is kd_r wide).
    bool has_gdn = false;
    bool gdn_ok  = hp.ssm_n_group >= (uint32_t) tp_n && (hp.ssm_n_group % (uint32_t) tp_n) == 0 &&
                   hp.ssm_dt_rank >= hp.ssm_n_group && (hp.ssm_dt_rank % hp.ssm_n_group) == 0;
    const int64_t Hk_r = gdn_ok ? (int64_t) (hp.ssm_n_group / (uint32_t) tp_n) : 0;
    const int64_t Hv_r = gdn_ok ? (int64_t) (hp.ssm_dt_rank / (uint32_t) tp_n) : 0;
    const int64_t rep  = gdn_ok ? (int64_t) (hp.ssm_dt_rank / hp.ssm_n_group) : 0;
    const int64_t S    = (int64_t) hp.ssm_d_state;
    const int64_t kd_r = Hk_r * S;
    const int64_t vd_r = Hv_r * S;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (!hp.is_recr[il]) {
            continue;
        }
        has_gdn = true;
        if (!gdn_ok) {
            break;
        }
        const q4::layer_tensors & lt = w.layers[il];
        if (!out_aligned(lt.wqkv_gate, kd_r) || !out_aligned(lt.wqkv_lin, kd_r) ||
            !out_aligned(lt.wgate_lin, kd_r) || !out_aligned(lt.ssm_beta_alpha, Hk_r) ||
            !out_aligned(lt.ssm_beta, Hk_r) || !out_aligned(lt.ssm_alpha, Hk_r) ||
            !in_aligned(lt.ssm_out, kd_r)) {
            gdn_ok = false;
            break;
        }
    }
    p.tp_gdn = has_gdn && gdn_ok;
    if (p.tp_gdn) {
        p.rank_hp.ssm_n_group = hp.ssm_n_group / (uint32_t) tp_n;
        p.rank_hp.ssm_dt_rank = hp.ssm_dt_rank / (uint32_t) tp_n;
    }

    // 2. Decide per-layer Attention head-sharding eligibility (trunk + optional MTP layer).
    const int64_t hd = (int64_t) hp.head_dim;
    auto check_attn_shard = [&](uint32_t il) -> bool {
        if (hp.is_recr[il]) {
            return false;
        }
        const uint32_t nh   = hp.n_head[il];
        const uint32_t nkvh = hp.n_head_kv[il];
        if (nh >= (uint32_t) tp_n && (nh % (uint32_t) tp_n) == 0 && nkvh >= (uint32_t) tp_n &&
            (nkvh % (uint32_t) tp_n) == 0) {
            const int64_t             nh_r   = (int64_t) (nh / (uint32_t) tp_n);
            const int64_t             nkvh_r = (int64_t) (nkvh / (uint32_t) tp_n);
            const q4::layer_tensors & lt     = w.layers[il];
            if (out_aligned(lt.wq, 2 * nh_r * hd) && out_aligned(lt.wk, nkvh_r * hd) &&
                out_aligned(lt.wv, nkvh_r * hd) && in_aligned(lt.wo, nh_r * hd)) {
                p.tp_attn[il]           = 1;
                p.rank_hp.n_head[il]    = (uint32_t) nh_r;
                p.rank_hp.n_head_kv[il] = (uint32_t) nkvh_r;
                return true;
            }
        }
        return false;
    };
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        (void) check_attn_shard(il);
    }

    // 2b. Vocab-sharded output head (lm_head) and sharded MTP block eligibility.
    p.tp_head = w.output != nullptr && (hp.n_vocab % (uint32_t) tp_n) == 0 &&
                out_aligned(w.output, (int64_t) (hp.n_vocab / (uint32_t) tp_n));
    p.tp_mtp = false;
    if (mtp && p.tp_head && n_planned == hp.n_layer + 1 && !hp.is_recr[hp.n_layer] && !hp.is_ple[hp.n_layer]) {
        // Shard MTP layer attention heads + expert-parallel MoE across all ranks.
        (void) check_attn_shard(hp.n_layer);
        p.tp_mtp = true;
    }
    if (mtp && !p.tp_mtp) {
        p.tp_head = false;
    }

    // 2c. Tensor-Parallel MoE (n_ff / tp_n per GPU for both routed and shared experts): eliminates all MoE rank
    // load imbalance with identical VRAM and zero extra AllReduces. MAYA_Q4_TP_EP=1 forces legacy Expert Parallel.
    const bool allow_moe_ff = std::getenv("MAYA_Q4_TP_EP") == nullptr;
    for (uint32_t il = 0; il < n_planned; ++il) {
        if (il >= hp.n_layer && !p.tp_mtp) {
            continue;
        }
        if (!allow_moe_ff) {
            continue;
        }
        const q4::layer_tensors & t   = w.layers[il];
        const int64_t             nff = (int64_t) hp.n_ff_exp[il];
        if (t.ffn_gate_up_exps != nullptr || t.ffn_gate_exps == nullptr || t.ffn_up_exps == nullptr ||
            t.ffn_down_exps == nullptr || nff < (int64_t) tp_n || (nff % (int64_t) tp_n) != 0) {
            continue;
        }
        const int64_t nff_r = nff / (int64_t) tp_n;
        if (!out_aligned(t.ffn_gate_exps, nff_r) || !out_aligned(t.ffn_up_exps, nff_r) ||
            !in_aligned(t.ffn_down_exps, nff_r)) {
            continue;
        }
        if (t.ffn_down_shexp != nullptr) {
            if (t.ffn_gate_shexp == nullptr || t.ffn_up_shexp == nullptr) {
                continue;
            }
            const int64_t nsh = t.ffn_up_shexp->ne[1];
            if (nsh < (int64_t) tp_n || (nsh % (int64_t) tp_n) != 0) {
                continue;
            }
            const int64_t nsh_r = nsh / (int64_t) tp_n;
            if (!out_aligned(t.ffn_gate_shexp, nsh_r) || !out_aligned(t.ffn_up_shexp, nsh_r) ||
                !in_aligned(t.ffn_down_shexp, nsh_r)) {
                continue;
            }
        }
        p.tp_moe_ff[il]         = 1;
        p.rank_hp.n_ff_exp[il]  = (uint32_t) nff_r;
    }

    // 3. Shard and upload each rank's weights to its GPU.
    const int64_t kd_full = (int64_t) hp.ssm_n_group * S;
    const int64_t vd_full = (int64_t) hp.ssm_dt_rank * S;
    const int64_t Hv_full = (int64_t) hp.ssm_dt_rank;

    try {
        for (int r = 0; r < tp_n; ++r) {
            rank_pool rp{ops, r, p.allocs};
            q4w_views & v = p.views[(size_t) r];
            q4_tp_rank_exps & ex = p.exps[(size_t) r];
            const uint32_t n_lay = (r == 0 || p.tp_mtp) ? n_planned : hp.n_layer;
            v.layers.resize(n_lay);
            ex.gate.resize(n_lay);
            ex.up.resize(n_lay);
            ex.gate_up.resize(n_lay);
            ex.down.resize(n_lay);

            for (uint32_t il = 0; il < n_lay; ++il) {
                const q4::layer_tensors & t     = w.layers[il];
                q4w_layer &               L     = v.layers[il];
                const bool                is_mt = il >= hp.n_layer;
                const uint64_t            b0    = rp.tot;

                L.dev  = r;
                L.recr = hp.is_recr[il] != 0;
                L.ple  = hp.is_ple[il] != 0;
                L.qsa  = !L.recr && hp.is_qsa(il) && t.idx_q_proj != nullptr;
                L.mtp  = is_mt;

                // Hyper-connections (replicated small F16/F32 tensors).
                L.hc_attn_norm = upload_vec_full(rp, t.hc_attn_norm);
                L.hc_attn_up   = upload_mat_full(rp, t.hc_attn_up);
                L.hc_attn_di   = upload_mat_full(rp, t.hc_attn_down_inject);
                L.hc_attn_down = upload_mat_full(rp, t.hc_attn_down);
                L.hc_attn_inj  = upload_mat_full(rp, t.hc_attn_inject);
                L.hc_ffn_norm  = upload_vec_full(rp, t.hc_ffn_norm);
                L.hc_ffn_up    = upload_mat_full(rp, t.hc_ffn_up);
                L.hc_ffn_di    = upload_mat_full(rp, t.hc_ffn_down_inject);
                L.hc_ffn_down  = upload_mat_full(rp, t.hc_ffn_down);
                L.hc_ffn_inj   = upload_mat_full(rp, t.hc_ffn_inject);
                L.hc_attn_n_lo = L.hc_attn_di.data ? L.hc_attn_di.n_out - (int32_t) hp.hc_mult : L.hc_attn_down.n_out;
                L.hc_ffn_n_lo  = L.hc_ffn_di.data ? L.hc_ffn_di.n_out - (int32_t) hp.hc_mult : L.hc_ffn_down.n_out;

                // Recurrent GDN or Full Attention.
                if (L.recr) {
                    if (p.tp_gdn) {
                        const int64_t Hk_full = (int64_t) hp.ssm_n_group;
                        std::vector<std::pair<int64_t, int64_t>> v_chan_rg, v_head_rg;
                        v_chan_rg.reserve((size_t) rep);
                        v_head_rg.reserve((size_t) rep);
                        for (int64_t g = 0; g < rep; ++g) {
                            const int64_t h0 = g * Hk_full + (int64_t) r * Hk_r;
                            v_head_rg.emplace_back(h0, h0 + Hk_r);
                            v_chan_rg.emplace_back(h0 * S, (h0 + Hk_r) * S);
                        }
                        std::vector<std::pair<int64_t, int64_t>> qkv_rg = {
                            {(int64_t) r * kd_r, (int64_t) (r + 1) * kd_r},
                            {kd_full + (int64_t) r * kd_r, kd_full + (int64_t) (r + 1) * kd_r},
                        };
                        for (const auto & rg : v_chan_rg) {
                            qkv_rg.emplace_back(2 * kd_full + rg.first, 2 * kd_full + rg.second);
                        }
                        if (t.wqkv_gate != nullptr) {
                            auto qkvz_rg = qkv_rg;
                            for (const auto & rg : v_chan_rg) {
                                qkvz_rg.emplace_back(2 * kd_full + vd_full + rg.first,
                                                     2 * kd_full + vd_full + rg.second);
                            }
                            L.qkvz = upload_mat_out_ranges(rp, t.wqkv_gate, qkvz_rg);
                        } else {
                            L.qkv = upload_mat_out_ranges(rp, t.wqkv_lin, qkv_rg);
                            L.z   = upload_mat_out_ranges(rp, t.wgate_lin, v_chan_rg);
                        }
                        if (t.ssm_beta_alpha != nullptr) {
                            auto ba_rg = v_head_rg;
                            for (const auto & rg : v_head_rg) {
                                ba_rg.emplace_back(Hv_full + rg.first, Hv_full + rg.second);
                            }
                            L.ba = upload_mat_out_ranges(rp, t.ssm_beta_alpha, ba_rg);
                        } else {
                            L.beta  = upload_mat_out_ranges(rp, t.ssm_beta, v_head_rg);
                            L.alpha = upload_mat_out_ranges(rp, t.ssm_alpha, v_head_rg);
                        }
                        L.ssm_out   = upload_mat_in_ranges(rp, t.ssm_out, v_chan_rg);
                        L.conv1d    = upload_vec_ranges(rp, t.ssm_conv1d, qkv_rg, (int64_t) hp.ssm_d_conv);
                        L.dt        = upload_vec_ranges(rp, t.ssm_dt, v_head_rg, 1);
                        L.a         = upload_vec_ranges(rp, t.ssm_a, v_head_rg, 1);
                        L.ssm_norm  = upload_vec_full(rp, t.ssm_norm);
                        L.qkvz_n_lo = (int32_t) (2 * kd_r + vd_r);
                        L.ba_n_lo   = (int32_t) Hv_r;
                    } else {
                        L.qkvz      = upload_mat_full(rp, t.wqkv_gate);
                        L.qkv       = upload_mat_full(rp, t.wqkv_lin);
                        L.z         = upload_mat_full(rp, t.wgate_lin);
                        L.ba        = upload_mat_full(rp, t.ssm_beta_alpha);
                        L.beta      = upload_mat_full(rp, t.ssm_beta);
                        L.alpha     = upload_mat_full(rp, t.ssm_alpha);
                        L.ssm_out   = upload_mat_full(rp, t.ssm_out);
                        L.conv1d    = upload_vec_full(rp, t.ssm_conv1d);
                        L.dt        = upload_vec_full(rp, t.ssm_dt);
                        L.a         = upload_vec_full(rp, t.ssm_a);
                        L.ssm_norm  = upload_vec_full(rp, t.ssm_norm);
                        L.qkvz_n_lo = (int32_t) hp.gdn_conv_dim();
                        L.ba_n_lo   = (int32_t) hp.ssm_dt_rank;
                    }
                } else {
                    if (il < p.tp_attn.size() && p.tp_attn[il]) {
                        const int64_t nh_r   = (int64_t) p.rank_hp.n_head[il];
                        const int64_t nkvh_r = (int64_t) p.rank_hp.n_head_kv[il];
                        L.wq = upload_mat_out_ranges(
                            rp, t.wq, {{(int64_t) r * 2 * nh_r * hd, (int64_t) (r + 1) * 2 * nh_r * hd}});
                        L.wk = upload_mat_out_ranges(
                            rp, t.wk, {{(int64_t) r * nkvh_r * hd, (int64_t) (r + 1) * nkvh_r * hd}});
                        L.wv = upload_mat_out_ranges(
                            rp, t.wv, {{(int64_t) r * nkvh_r * hd, (int64_t) (r + 1) * nkvh_r * hd}});
                        L.wo = upload_mat_in_ranges(
                            rp, t.wo, {{(int64_t) r * nh_r * hd, (int64_t) (r + 1) * nh_r * hd}});
                    } else {
                        L.wq = upload_mat_full(rp, t.wq);
                        L.wk = upload_mat_full(rp, t.wk);
                        L.wv = upload_mat_full(rp, t.wv);
                        L.wo = upload_mat_full(rp, t.wo);
                    }
                    L.q_norm = upload_vec_full(rp, t.attn_q_norm);
                    L.k_norm = upload_vec_full(rp, t.attn_k_norm);
                    if (L.qsa) {
                        L.idx_q      = upload_mat_full(rp, t.idx_q_proj);
                        L.idx_k      = upload_mat_full(rp, t.idx_k_proj);
                        L.idx_q_norm = upload_vec_full(rp, t.idx_q_norm);
                        L.idx_k_norm = upload_vec_full(rp, t.idx_k_norm);
                    }
                }

                // PLE (replicated on all ranks; at most 1 layer).
                if (L.ple) {
                    L.ple_key        = upload_mat_full(rp, t.ple_key);
                    L.ple_value      = upload_mat_full(rp, t.ple_value);
                    L.ple_norm_key   = upload_vec_full(rp, t.ple_norm_key);
                    L.ple_norm_query = upload_vec_full(rp, t.ple_norm_query);
                    L.ple_norm_conv  = upload_vec_full(rp, t.ple_norm_conv);
                    L.ple_conv1d     = upload_vec_full(rp, t.ple_conv1d);
                }

                // MoE FFN: Tensor-Parallel n_ff sharding (all routed + shared experts balanced 50/50 across ranks)
                // when aligned, else round-robin Expert Parallel (or full on rank 0 for unsharded MTP).
                L.gate_inp = upload_mat_full(rp, t.ffn_gate_inp);
                L.n_ff     = (int32_t) p.rank_hp.n_ff_exp[il];
                L.n_expert = (int32_t) hp.n_expert;
                L.expert_tier.assign((size_t) L.n_expert, q4w_tier::vram);
                if (is_mt && !p.tp_mtp) {
                    uint64_t                     dummy_eb = 0;
                    std::vector<const uint8_t *> dummy_hp;
                    if (t.ffn_gate_up_exps) {
                        L.gate_up_exps = upload_experts_tp(rp, t.ffn_gate_up_exps, 0, 1, dummy_hp, dummy_eb, true);
                    } else {
                        L.gate_exps = upload_experts_tp(rp, t.ffn_gate_exps, 0, 1, dummy_hp, dummy_eb, true);
                        L.up_exps   = upload_experts_tp(rp, t.ffn_up_exps, 0, 1, dummy_hp, dummy_eb, true);
                    }
                    L.down_exps      = upload_experts_tp(rp, t.ffn_down_exps, 0, 1, dummy_hp, dummy_eb, true);
                    L.shexp_gate_inp = upload_mat_full(rp, t.ffn_gate_inp_shexp);
                    L.gate_sh        = upload_mat_full(rp, t.ffn_gate_shexp);
                    L.up_sh          = upload_mat_full(rp, t.ffn_up_shexp);
                    L.down_sh        = upload_mat_full(rp, t.ffn_down_shexp);
                } else if (p.tp_moe_ff[il] != 0) {
                    uint64_t      dummy_mtp_eb = 0;
                    uint64_t &    eb_acc       = is_mt ? dummy_mtp_eb : p.exp_bytes[(size_t) r];
                    const int64_t nff_r        = (int64_t) p.rank_hp.n_ff_exp[il];
                    const int64_t f0           = (int64_t) r * nff_r;
                    const int64_t f1           = f0 + nff_r;
                    L.gate_exps                = upload_experts_out_shard(rp, t.ffn_gate_exps, f0, f1, eb_acc);
                    L.up_exps                  = upload_experts_out_shard(rp, t.ffn_up_exps, f0, f1, eb_acc);
                    L.down_exps                = upload_experts_in_shard(rp, t.ffn_down_exps, f0, f1, eb_acc);
                    if (!is_mt) {
                        for (int64_t e = 0; e < L.n_expert; ++e) {
                            if ((int) (e % tp_n) == r) {
                                ++p.exp_slots[(size_t) r];
                            }
                        }
                    }
                    if (t.ffn_down_shexp != nullptr) {
                        const int64_t nsh_r = t.ffn_up_shexp->ne[1] / (int64_t) tp_n;
                        const int64_t s0    = (int64_t) r * nsh_r;
                        const int64_t s1    = s0 + nsh_r;
                        L.shexp_gate_inp    = upload_mat_full(rp, t.ffn_gate_inp_shexp);
                        L.gate_sh           = upload_mat_out_ranges(rp, t.ffn_gate_shexp, {{s0, s1}});
                        L.up_sh             = upload_mat_out_ranges(rp, t.ffn_up_shexp, {{s0, s1}});
                        L.down_sh           = upload_mat_in_ranges(rp, t.ffn_down_shexp, {{s0, s1}});
                    }
                } else {
                    uint64_t dummy_mtp_eb = 0;
                    uint64_t & eb_acc     = is_mt ? dummy_mtp_eb : p.exp_bytes[(size_t) r];
                    if (t.ffn_gate_up_exps) {
                        L.gate_up_exps = upload_experts_tp(rp, t.ffn_gate_up_exps, r, tp_n, ex.gate_up[il], eb_acc);
                    } else {
                        L.gate_exps = upload_experts_tp(rp, t.ffn_gate_exps, r, tp_n, ex.gate[il], eb_acc);
                        L.up_exps   = upload_experts_tp(rp, t.ffn_up_exps, r, tp_n, ex.up[il], eb_acc);
                    }
                    L.down_exps = upload_experts_tp(rp, t.ffn_down_exps, r, tp_n, ex.down[il], eb_acc);
                    if (!is_mt) {
                        for (int64_t e = 0; e < L.n_expert; ++e) {
                            if ((int) (e % tp_n) == r) {
                                ++p.exp_slots[(size_t) r];
                            }
                        }
                    }
                    // Layer-alternating shared expert ownership balances VRAM & compute evenly across ranks.
                    if ((int) (il % (uint32_t) tp_n) == r && t.ffn_down_shexp != nullptr) {
                        L.shexp_gate_inp = upload_mat_full(rp, t.ffn_gate_inp_shexp);
                        L.gate_sh        = upload_mat_full(rp, t.ffn_gate_shexp);
                        L.up_sh          = upload_mat_full(rp, t.ffn_up_shexp);
                        L.down_sh        = upload_mat_full(rp, t.ffn_down_shexp);
                    }
                }

                if (is_mt) {
                    L.eh_proj   = upload_mat_full(rp, t.nextn_eh_proj);
                    L.eh_proj_e = upload_mat_full(rp, t.nextn_eh_proj_embd);
                    L.eh_proj_h = upload_mat_full(rp, t.nextn_eh_proj_hidden);
                    L.enorm     = upload_vec_full(rp, t.nextn_enorm);
                    L.hnorm     = upload_vec_full(rp, t.nextn_hnorm);
                    L.head_norm = upload_vec_full(rp, t.nextn_hc_head_norm);
                    L.head_down = upload_mat_full(rp, t.nextn_hc_head_down);
                    L.head_up   = upload_mat_full(rp, t.nextn_hc_head_up);
                    p.mtp_bytes[(size_t) r] += rp.tot - b0;
                }
            }

            // Head & output projection: vocab-sharded across all ranks when aligned, else rank 0 only.
            if (p.tp_head) {
                const int64_t v_r = (int64_t) (hp.n_vocab / (uint32_t) tp_n);
                v.output          = upload_mat_out_ranges(rp, w.output, {{(int64_t) r * v_r, (int64_t) (r + 1) * v_r}});
                v.head_norm       = upload_vec_full(rp, w.hc_head_norm);
                v.head_down       = upload_mat_full(rp, w.hc_head_down);
                v.head_up         = upload_mat_full(rp, w.hc_head_up);
            } else if (r == 0) {
                v.output    = upload_mat_full(rp, w.output);
                v.head_norm = upload_vec_full(rp, w.hc_head_norm);
                v.head_down = upload_mat_full(rp, w.hc_head_down);
                v.head_up   = upload_mat_full(rp, w.hc_head_up);
            }
            p.dev_bytes[(size_t) r] = rp.tot;
            ops.sync(q4_launch{r, q4_queue_copy});
            if (repack_hc) {
                repack_hc_on_rank(ops, r, p.rank_hp, v);
            }
        }
    } catch (...) {
        q4_tp_release(ops, p);
        throw;
    }

    return p;
}
