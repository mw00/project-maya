// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu_kv_store.cpp - GPU KV cache buffer manager, Direct-I/O L4 cold spill
// wiring, and symmetric int8 + FP16-scale QuantIndexStore implementation.
#include "gpu_kv_store.h"
#include "q4_exact.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace maya::kv {
namespace {

constexpr size_t kAlign = 256u;

size_t align_up(size_t n) {
    if (n > std::numeric_limits<size_t>::max() - (kAlign - 1u)) {
        throw std::overflow_error("gpu_kv_store: alignment overflow");
    }
    return ((n + kAlign - 1u) / kAlign) * kAlign;
}

size_t checked_mul_size(size_t a, size_t b, const char *ctx) {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error(std::string("gpu_kv_store: byte size overflow in ") + ctx);
    }
    return a * b;
}

uint32_t safe_next_pow2_cap(uint32_t cur_cap, uint32_t min_cap, uint32_t need_rows,
                            uint32_t resident_limit, bool want_spill) {
    constexpr uint32_t kMaxPow2Cap = 1u << 31;  // 2^31 rows; any larger need_rows overflows 32-bit power-of-two doubling
    if (need_rows > kMaxPow2Cap) {
        throw std::overflow_error("gpu_kv_store: requested capacity overflows 32-bit power-of-two doubling");
    }
    const uint32_t eff_min = std::max<uint32_t>(16u, min_cap);
    const uint32_t doubled = (cur_cap >= kMaxPow2Cap)
                                 ? kMaxPow2Cap
                                 : (cur_cap * 2u);
    uint32_t new_cap = std::max<uint32_t>(eff_min, doubled);
    while (new_cap < need_rows) {
        if (new_cap >= kMaxPow2Cap) {
            throw std::overflow_error("gpu_kv_store: capacity doubling overflow");
        }
        new_cap *= 2u;
    }
    if (resident_limit > 0u && !want_spill && new_cap > resident_limit) {
        new_cap = resident_limit;
    }
    return new_cap;
}

uint16_t host_f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return static_cast<uint16_t>(s | 0x7e00u);
    if (a >= 0x477ff000u) return static_cast<uint16_t>(s | 0x7c00u);
    if (a < 0x38800000u) {
        float af = 0.0f;
        std::memcpy(&af, &a, sizeof(af));
        const float r = af * 16777216.0f;
        // Round to nearest even for subnormal FP16 steps (matching q4_f32_to_f16).
        const float fl = std::floor(r);
        const float df = r - fl;
        uint32_t q = static_cast<uint32_t>(fl);
        if (df > 0.5f || (df == 0.5f && (q & 1u) != 0u)) ++q;
        return static_cast<uint16_t>(s | q);
    }
    const uint32_t r = a + 0xfffu + ((a >> 13) & 1u) - (112u << 23);
    return static_cast<uint16_t>(s | (r >> 13));
}

float host_f16_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    uint32_t       m = h & 0x3ffu;
    uint32_t out_u = 0;
    if (e == 0x1fu) {
        out_u = s | 0x7f800000u | (m << 13) | (m ? 0x400000u : 0u);
    } else if (e == 0u) {
        if (m == 0u) {
            out_u = s;
        } else {
            int ex = -1;
            do {
                m <<= 1;
                ++ex;
            } while ((m & 0x400u) == 0u);
            out_u = s | (static_cast<uint32_t>(112 - ex) << 23) | ((m & 0x3ffu) << 13);
        }
    } else {
        out_u = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &out_u, sizeof(out));
    return out;
}

}  // namespace

// -----------------------------------------------------------------------------
// Symmetric per-row int8 + FP16-scale indexer key reference codec & scorer
// -----------------------------------------------------------------------------

size_t idx_i8_row_bytes(uint32_t elems) {
    if (elems == 0u) return 0u;
    return ((static_cast<size_t>(elems) + 2u + 3u) & ~static_cast<size_t>(3u));
}

int idx_i8_encode_row_host(uint32_t elems, const float *src, uint8_t *dst) {
    if (elems == 0u || !src || !dst) return -1;
    const size_t stride = idx_i8_row_bytes(elems);
    float amax = 0.0f;
    for (uint32_t i = 0; i < elems; ++i) {
        const float v = src[i];
        if (std::isfinite(v)) {
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
    }
    const uint16_t sf16 = host_f32_to_f16(amax * (1.0f / 127.0f));
    const float    s    = host_f16_to_f32(sf16);
    const float    inv  = (s > 0.0f && std::isfinite(s)) ? (1.0f / s) : 0.0f;
    for (uint32_t i = 0; i < elems; ++i) {
        const float v = std::isfinite(src[i]) ? src[i] : 0.0f;
        float qf = (inv > 0.0f) ? q4x_roundf(v * inv) : 0.0f;
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        dst[i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(qf)));
    }
    dst[elems]      = static_cast<uint8_t>(sf16 & 0xffu);
    dst[elems + 1u] = static_cast<uint8_t>((sf16 >> 8) & 0xffu);
    for (size_t p = static_cast<size_t>(elems) + 2u; p < stride; ++p) {
        dst[p] = 0u;
    }
    return 0;
}

int idx_i8_decode_row_host(uint32_t elems, const uint8_t *src, float *dst) {
    if (elems == 0u || !src || !dst) return -1;
    const uint16_t sf16 = static_cast<uint16_t>(src[elems]) |
                          (static_cast<uint16_t>(src[elems + 1u]) << 8);
    const float s = host_f16_to_f32(sf16);
    for (uint32_t i = 0; i < elems; ++i) {
        dst[i] = static_cast<float>(static_cast<int8_t>(src[i])) * s;
    }
    return 0;
}

float idx_i8_dot_host(uint32_t elems, const float *q, const uint8_t *k_row) {
    if (elems == 0u || !q || !k_row) return 0.0f;
    const uint16_t sf16 = static_cast<uint16_t>(k_row[elems]) |
                          (static_cast<uint16_t>(k_row[elems + 1u]) << 8);
    const float s = host_f16_to_f32(sf16);
    float acc = 0.0f;
    for (uint32_t i = 0; i < elems; ++i) {
        acc = q4x_fma(q[i], static_cast<float>(static_cast<int8_t>(k_row[i])), acc);
    }
    return acc * s;
}

void idx_i8_score_relu_host(uint32_t n_keys, uint32_t n_heads, uint32_t dim,
                            const float *iq, const float *iw, float scale,
                            const uint8_t *ik_rows, float *scores_out) {
    if (n_keys == 0u || n_heads == 0u || dim == 0u || !iq || !iw || !ik_rows || !scores_out) return;
    const size_t stride = idx_i8_row_bytes(dim);
    for (uint32_t k = 0; k < n_keys; ++k) {
        const uint8_t *row = ik_rows + static_cast<size_t>(k) * stride;
        const uint16_t sf16 = static_cast<uint16_t>(row[dim]) |
                              (static_cast<uint16_t>(row[dim + 1u]) << 8);
        const float ks = host_f16_to_f32(sf16);
        float total = 0.0f;
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float *qh = iq + static_cast<size_t>(h) * dim;
            float acc = 0.0f;
            for (uint32_t d = 0; d < dim; ++d) {
                acc = q4x_fma(qh[d], static_cast<float>(static_cast<int8_t>(row[d])), acc);
            }
            const float dot = acc * ks;
            if (dot > 0.0f) {
                total = q4x_fma(dot, iw[h] * scale, total);
            }
        }
        scores_out[k] = total;
    }
}

// -----------------------------------------------------------------------------
// SharedGpuPrefixBuffer
// -----------------------------------------------------------------------------

SharedGpuPrefixBuffer::SharedGpuPrefixBuffer(q4_dev_ops &ops, int dev, const q4_launch &launch,
                                             const void *src, uint32_t rows, size_t row_bytes,
                                             q4_mem kind)
    : ops_(&ops), dev_(dev), rows_(rows), row_bytes_(row_bytes), kind_(kind) {
    if (rows == 0u || row_bytes == 0u || !src) {
        throw std::runtime_error("SharedGpuPrefixBuffer: invalid dimensions or null source");
    }
    const size_t nbytes = static_cast<size_t>(rows) * row_bytes;
    alloc_bytes_        = align_up(nbytes);
    ptr_                = ops_->alloc(dev_, alloc_bytes_, kind_);
    ops_->copy(launch, ptr_, src, nbytes);
    ops_->sync(launch);
}

SharedGpuPrefixBuffer::~SharedGpuPrefixBuffer() {
    if (ptr_ != nullptr && ops_ != nullptr) {
        try {
            ops_->release(dev_, ptr_, kind_);
        } catch (...) {
        }
        ptr_ = nullptr;
    }
}

// -----------------------------------------------------------------------------
// GpuStore
// -----------------------------------------------------------------------------

struct GpuStore::PinnedWarmCtx {
    q4_dev_ops *ops = nullptr;
    int         dev = 0;

    static void *alloc_cb(size_t bytes, void *ctx) {
        auto *c = static_cast<PinnedWarmCtx *>(ctx);
        return c->ops->alloc(c->dev, bytes, q4_mem::host_mapped);
    }
    static void free_cb(void *ptr, void *ctx) {
        auto *c = static_cast<PinnedWarmCtx *>(ctx);
        c->ops->release(c->dev, ptr, q4_mem::host_mapped);
    }
};

GpuStore::GpuStore() = default;

GpuStore::~GpuStore() {
    release_cold_spill();
}

GpuStore::GpuStore(GpuStore &&o) noexcept
    : format_(o.format_),
      row_elems_(o.row_elems_),
      row_bytes_(o.row_bytes_),
      min_cap_(o.min_cap_),
      resident_limit_(o.resident_limit_),
      cap_rows_(o.cap_rows_),
      ptr_(o.ptr_),
      alloc_bytes_(o.alloc_bytes_),
      mem_kind_(o.mem_kind_),
      warm_ctx_(std::move(o.warm_ctx_)),
      cold_(std::move(o.cold_)),
      shared_prefix_(std::move(o.shared_prefix_)) {
    o.ptr_         = nullptr;
    o.cap_rows_    = 0;
    o.alloc_bytes_ = 0;
    o.mem_kind_    = q4_mem::device;
}

GpuStore &GpuStore::operator=(GpuStore &&o) noexcept {
    if (this != &o) {
        release_cold_spill();
        format_         = o.format_;
        row_elems_      = o.row_elems_;
        row_bytes_      = o.row_bytes_;
        min_cap_        = o.min_cap_;
        resident_limit_ = o.resident_limit_;
        cap_rows_       = o.cap_rows_;
        ptr_            = o.ptr_;
        alloc_bytes_    = o.alloc_bytes_;
        mem_kind_       = o.mem_kind_;
        warm_ctx_       = std::move(o.warm_ctx_);
        cold_           = std::move(o.cold_);
        shared_prefix_  = std::move(o.shared_prefix_);
        o.ptr_          = nullptr;
        o.cap_rows_     = 0;
        o.alloc_bytes_  = 0;
        o.mem_kind_     = q4_mem::device;
    }
    return *this;
}

size_t GpuStore::elem_bytes_for(maya_kv_format format, uint32_t row_elems) {
    if (row_elems == 0) return 0;
    switch (format) {
    case MAYA_KV_F32:
        return static_cast<size_t>(row_elems) * 4u;
    case MAYA_KV_F16:
        return static_cast<size_t>(row_elems) * 2u;
    case MAYA_KV_Q8:
        return idx_i8_row_bytes(row_elems);
    case MAYA_KV_FP8:
        return maya_kv_row_bytes(MAYA_KV_FP8, row_elems);
    case MAYA_KV_MLA_FP4:
        return maya_kv_row_bytes(MAYA_KV_MLA_FP4, row_elems);
    default:
        throw std::runtime_error("GpuStore: unsupported KV format");
    }
}

const char *GpuStore::format_name(maya_kv_format format) {
    switch (format) {
    case MAYA_KV_F32:     return "f32";
    case MAYA_KV_F16:     return "f16";
    case MAYA_KV_Q8:      return "q8";
    case MAYA_KV_FP8:     return "fp8";
    case MAYA_KV_MLA_FP4: return "mla_fp4";
    default:              return "unknown";
    }
}

maya_kv_format GpuStore::parse_format(const std::string &name, bool repeatable) {
    if (name == "f32" || name == "fp32") return MAYA_KV_F32;
    if (name == "f16" || name == "fp16") return MAYA_KV_F16;
    if (name == "q8" || name == "q8_0" || name == "int8" || name == "i8") return MAYA_KV_Q8;
    if (name == "fp8" || name == "f8") return MAYA_KV_FP8;
    if (name == "mla_fp4" || name == "mlafp4" || name == "nvfp4" || name == "q4" || name == "q4_0" ||
        name == "rq4" || name == "seal4") {
        return MAYA_KV_MLA_FP4;
    }
    if (name.size() == 6 && name.compare(0, 5, "kvarn") == 0 && name[5] >= '2' && name[5] <= '8') {
        return (name[5] <= '4') ? MAYA_KV_MLA_FP4 : MAYA_KV_FP8;
    }
    // Empty or "auto": F16 on normal serving path, F32 on --repeatable exact path.
    return repeatable ? MAYA_KV_F32 : MAYA_KV_F16;
}

int32_t GpuStore::kernel_fmt_code() const {
    switch (format_) {
    case MAYA_KV_F16:     return 1;
    case MAYA_KV_FP8:     return 2;
    case MAYA_KV_Q8:      return 3;
    case MAYA_KV_MLA_FP4: return 4;
    default:              return 0;
    }
}

void GpuStore::configure(maya_kv_format format, uint32_t row_elems, uint32_t min_cap) {
    const size_t rb = elem_bytes_for(format, row_elems);
    if (rb == 0) {
        throw std::runtime_error("GpuStore: invalid row_elems for KV format");
    }
    format_    = format;
    row_elems_ = row_elems;
    row_bytes_ = rb;
    min_cap_   = std::max<uint32_t>(16u, min_cap);
}

void GpuStore::configure_custom_row_bytes(maya_kv_format format, uint32_t row_elems, size_t row_bytes,
                                          uint32_t min_cap) {
    if (row_elems == 0u || row_bytes == 0u) {
        throw std::runtime_error("GpuStore: invalid custom row dimensions");
    }
    format_    = format;
    row_elems_ = row_elems;
    row_bytes_ = row_bytes;
    min_cap_   = std::max<uint32_t>(16u, min_cap);
}

void GpuStore::set_resident_limit(uint32_t max_vram_rows) {
    resident_limit_ = max_vram_rows;
}

void GpuStore::configure_cold_spill(const ColdSpillConfig &cfg, q4_dev_ops *ops, int dev) {
    if (row_bytes_ == 0) {
        throw std::runtime_error("GpuStore: configure() must be called before configure_cold_spill()");
    }
    release_cold_spill();

    ColdKvConfig ccfg{};
    ccfg.path                    = cfg.path;
    ccfg.row_bytes               = row_bytes_;
    ccfg.block_rows              = cfg.block_rows;
    ccfg.warm_cache_bytes        = cfg.warm_cache_bytes;
    ccfg.direct_io               = cfg.direct_io;
    ccfg.require_direct_io       = cfg.require_direct_io;
    ccfg.max_coalesce_gap_blocks = cfg.max_coalesce_gap_blocks;
    ccfg.max_coalesce_span_bytes = cfg.max_coalesce_span_bytes;
    ccfg.remove_on_close         = cfg.remove_on_close;
    ccfg.write_back              = cfg.write_back;
    ccfg.async_writer            = cfg.async_writer;
    ccfg.async_queue_max_bytes   = cfg.async_queue_max_bytes;
    ccfg.storage_probe           = cfg.storage_probe;

    if (ops != nullptr && cfg.warm_cache_bytes > 0u) {
        warm_ctx_ = std::make_unique<PinnedWarmCtx>(PinnedWarmCtx{ops, dev});
        ccfg.alloc_warm = &PinnedWarmCtx::alloc_cb;
        ccfg.free_warm  = &PinnedWarmCtx::free_cb;
        ccfg.alloc_ctx  = warm_ctx_.get();
    }

    try {
        cold_ = std::make_unique<ColdKvStore>(ccfg);
    } catch (...) {
        warm_ctx_.reset();
        throw;
    }
}

ColdKvStats GpuStore::cold_stats() const {
    return cold_ ? cold_->stats() : ColdKvStats{};
}

SharedTpHostKvSlab::SharedTpHostKvSlab(uint32_t tp_degree, uint32_t cap_rows,
                                       size_t row_bytes, maya_kv_format format)
    : tp_degree_(std::max<uint32_t>(1u, tp_degree)),
      cap_rows_(cap_rows),
      row_bytes_(row_bytes),
      format_(format),
      storage_(align_up(static_cast<size_t>(cap_rows) * row_bytes), 0u) {}

void GpuStore::attach_shared_tp_host_kv(std::shared_ptr<SharedTpHostKvSlab> slab) {
    shared_tp_host_kv_ = std::move(slab);
}

void GpuStore::detach_shared_tp_host_kv() noexcept {
    shared_tp_host_kv_.reset();
}

void GpuStore::release_cold_spill() noexcept {
    cold_.reset();
    warm_ctx_.reset();
}

KvGrowPlan plan_kv_store_grow(bool has_ptr, uint32_t cur_cap, uint32_t min_cap, size_t row_bytes,
                              q4_mem cur_kind, uint32_t resident_limit, uint32_t need_rows,
                              bool force_spill) {
    KvGrowPlan plan{};
    if (row_bytes == 0u) throw std::runtime_error("GpuStore: not configured");
    const bool already_mapped = (has_ptr && cur_kind == q4_mem::host_mapped);
    const bool want_spill     = force_spill || already_mapped || (resident_limit > 0u && need_rows > resident_limit);
    const q4_mem want_kind    = want_spill ? q4_mem::host_mapped : q4_mem::device;
    if (has_ptr && cur_cap >= need_rows && (!want_spill || cur_kind == q4_mem::host_mapped)) {
        plan.will_realloc = false;
        plan.next_cap     = cur_cap;
        plan.alloc_bytes  = 0u;
        plan.dst_kind     = cur_kind;
        return plan;
    }
    // Preserve existing capacity on pure device->host_mapped moves without gratuitous doubling (P0-3).
    const uint32_t new_cap =
        (has_ptr && cur_cap >= need_rows)
            ? cur_cap
            : safe_next_pow2_cap(cur_cap, min_cap, need_rows, resident_limit, want_spill);
    const size_t need_bytes  = checked_mul_size(static_cast<size_t>(new_cap), row_bytes, "plan_kv_store_grow");
    const size_t alloc_bytes = align_up(std::max<size_t>(need_bytes, 1u));
    plan.will_realloc = true;
    plan.next_cap     = new_cap;
    plan.alloc_bytes  = alloc_bytes;
    plan.dst_kind     = want_kind;
    return plan;
}

StagedKvAlloc::StagedKvAlloc(StagedKvAlloc &&o) noexcept
    : ops(o.ops),
      dev(o.dev),
      ptr(o.ptr),
      new_cap(o.new_cap),
      alloc_bytes(o.alloc_bytes),
      kind(o.kind),
      copy_issued(o.copy_issued),
      release_uncertain(o.release_uncertain) {
    o.ops               = nullptr;
    o.ptr               = nullptr;
    o.new_cap           = 0;
    o.alloc_bytes       = 0;
    o.kind              = q4_mem::device;
    o.copy_issued       = false;
    o.release_uncertain = false;
}

StagedKvAlloc &StagedKvAlloc::operator=(StagedKvAlloc &&o) noexcept {
    if (this != &o) {
        abort();
        ops                 = o.ops;
        dev                 = o.dev;
        ptr                 = o.ptr;
        new_cap             = o.new_cap;
        alloc_bytes         = o.alloc_bytes;
        kind                = o.kind;
        copy_issued         = o.copy_issued;
        release_uncertain   = o.release_uncertain;
        o.ops               = nullptr;
        o.ptr               = nullptr;
        o.new_cap           = 0;
        o.alloc_bytes       = 0;
        o.kind              = q4_mem::device;
        o.copy_issued       = false;
        o.release_uncertain = false;
    }
    return *this;
}

void StagedKvAlloc::abort() noexcept {
    if (ptr != nullptr && ops != nullptr) {
        void *p       = ptr;
        q4_mem k      = kind;
        q4_dev_ops *o = ops;
        const int d   = dev;
        // Clear pointer BEFORE release so an uncertain failure never double-frees (P0-7/P1-2).
        ptr         = nullptr;
        ops         = nullptr;
        new_cap     = 0;
        alloc_bytes = 0;
        kind        = q4_mem::device;
        copy_issued = false;
        const q4_release_status st = o->release_checked_status(d, p, k, nullptr);
        if (st == q4_release_status::retained || st == q4_release_status::unknown) {
            release_uncertain = true;
        }
        return;
    }
    ops         = nullptr;
    ptr         = nullptr;
    new_cap     = 0;
    alloc_bytes = 0;
    kind        = q4_mem::device;
    copy_issued = false;
}

KvGrowPlan GpuStore::plan_capacity(uint32_t need_rows, bool force_spill) const {
    return plan_kv_store_grow(ptr_ != nullptr, cap_rows_, min_cap_, row_bytes_, mem_kind_,
                              resident_limit_, need_rows, force_spill);
}

StagedKvAlloc GpuStore::stage_capacity(q4_dev_ops &ops, int dev, const q4_launch &launch,
                                       uint32_t need_rows, uint32_t preserve_rows,
                                       bool force_spill, bool validate_kernel_alias) {
    const KvGrowPlan gp = plan_capacity(need_rows, force_spill);
    if (!gp.will_realloc) return StagedKvAlloc{};

    StagedKvAlloc staged{};
    staged.ops         = &ops;
    staged.dev         = dev;
    staged.new_cap     = gp.next_cap;
    staged.alloc_bytes = gp.alloc_bytes;
    staged.kind        = gp.dst_kind;
    staged.ptr         = ops.alloc(dev, gp.alloc_bytes, gp.dst_kind);
    if (staged.ptr == nullptr) {
        throw q4::error("GpuStore: alloc returned null");
    }
    if (validate_kernel_alias && gp.dst_kind == q4_mem::host_mapped) {
        void *dp = ops.device_ptr(staged.ptr);
        if (dp == nullptr) {
            throw q4::error("GpuStore: host_mapped KV buffer has no valid device_ptr alias");
        }
    }
    if (ptr_ != nullptr && preserve_rows > 0u) {
        const size_t keep_rows  = std::min<uint32_t>(preserve_rows, cap_rows_);
        const size_t copy_bytes = checked_mul_size(keep_rows, row_bytes_, "GpuStore::stage_capacity copy");
        if (copy_bytes > 0u) {
            ops.copy(launch, staged.ptr, ptr_, copy_bytes);
            staged.copy_issued = true;
        }
    }
    return staged;
}

OldKvHandle GpuStore::publish_staged_noexcept(StagedKvAlloc &staged) noexcept {
    OldKvHandle old{};
    if (!staged.active()) return old;
    old.ptr            = ptr_;
    old.alloc_bytes    = alloc_bytes_;
    old.kind           = mem_kind_;
    ptr_               = staged.ptr;
    cap_rows_          = staged.new_cap;
    alloc_bytes_       = staged.alloc_bytes;
    mem_kind_          = staged.kind;
    staged.ptr         = nullptr;
    staged.ops         = nullptr;
    staged.new_cap     = 0;
    staged.alloc_bytes = 0;
    staged.copy_issued = false;
    return old;
}

bool GpuStore::commit_staged(StagedKvAlloc &staged, q4_dev_ops &ops, int dev,
                             const AllocHook &on_alloc, const FreeHook &on_free) {
    if (!staged.active()) return false;
    // Publish new validated handle first (noexcept), then retire old handle via release_checked_status
    // (preserving both Finding 39 unambiguous ownership / survivor drain and N5 P0-7 no double-free).
    const OldKvHandle old = publish_staged_noexcept(staged);
    if (on_alloc) on_alloc(mem_kind_ == q4_mem::device ? alloc_bytes_ : 0u);
    if (old.active()) {
        std::exception_ptr rel_err;
        const q4_release_status rel_st = ops.release_checked_status(dev, old.ptr, old.kind, &rel_err);
        if ((rel_st == q4_release_status::freed || rel_st == q4_release_status::freed_with_error) && on_free) {
            on_free();
        }
        if (rel_st != q4_release_status::freed) {
            if (rel_err) std::rethrow_exception(rel_err);
            throw q4::error("GpuStore: release of replaced buffer failed");
        }
    }
    return true;
}

bool GpuStore::ensure_capacity(q4_dev_ops &ops, int dev, const q4_launch &launch,
                               uint32_t need_rows, uint32_t preserve_rows,
                               const AllocHook &on_alloc, const FreeHook &on_free) {
    StagedKvAlloc staged = stage_capacity(ops, dev, launch, need_rows, preserve_rows,
                                          /*force_spill=*/false, /*validate_kernel_alias=*/false);
    if (!staged.active()) return false;
    if (staged.copy_issued) ops.sync(launch);
    return commit_staged(staged, ops, dev, on_alloc, on_free);
}

void GpuStore::spill_blocks_to_cold(q4_dev_ops &ops, const q4_launch &launch,
                                    uint32_t src_row_begin, uint32_t cold_block_begin,
                                    uint32_t block_count) {
    if (block_count == 0u) return;
    if (!cold_) throw std::runtime_error("GpuStore: cold spill is not configured");
    const uint32_t total_rows = block_count * cold_->block_rows();
    if (!ptr_ || src_row_begin + total_rows > cap_rows_) {
        throw std::runtime_error("GpuStore: spill_blocks_to_cold source range out of bounds");
    }
    const size_t nbytes = static_cast<size_t>(block_count) * cold_->block_payload_bytes();
    std::vector<uint8_t> stage(nbytes);
    const uint8_t *src = static_cast<const uint8_t *>(ptr_) + static_cast<size_t>(src_row_begin) * row_bytes_;
    ops.copy(launch, stage.data(), src, nbytes);
    ops.sync(launch);
    cold_->write_blocks(cold_block_begin, block_count, stage.data());
}

void GpuStore::fetch_blocks_from_cold(q4_dev_ops &ops, const q4_launch &launch,
                                      const uint32_t *cold_block_ids, uint32_t block_count,
                                      uint32_t dst_row_begin) {
    if (block_count == 0u) return;
    if (!cold_) throw std::runtime_error("GpuStore: cold spill is not configured");
    const uint32_t total_rows = block_count * cold_->block_rows();
    if (!ptr_ || dst_row_begin + total_rows > cap_rows_) {
        throw std::runtime_error("GpuStore: fetch_blocks_from_cold destination range out of bounds");
    }
    const size_t nbytes = static_cast<size_t>(block_count) * cold_->block_payload_bytes();
    std::vector<uint8_t> stage(nbytes);
    cold_->read_blocks(cold_block_ids, block_count, stage.data());
    uint8_t *dst = static_cast<uint8_t *>(ptr_) + static_cast<size_t>(dst_row_begin) * row_bytes_;
    ops.copy(launch, dst, stage.data(), nbytes);
    ops.sync(launch);
}

void GpuStore::truncate_cold_blocks(uint32_t new_block_count) {
    if (cold_) cold_->truncate_blocks(new_block_count);
}

void GpuStore::clear_cold_warm_cache() {
    if (cold_) cold_->clear_warm_cache();
}

void GpuStore::flush_cold_blocks() {
    if (cold_) cold_->flush();
}

void GpuStore::spill_rows_to_file(q4_dev_ops &ops, const q4_launch &launch, const std::string &path,
                                  uint32_t row_begin, uint32_t row_count,
                                  const StorageProbeFn &probe) const {
    if (row_count == 0) return;
    if (!ptr_ || row_bytes_ == 0 || row_begin + row_count > cap_rows_) {
        throw std::runtime_error("GpuStore: spill_rows_to_file range out of bounds");
    }
    require_non_rotational_storage(path, probe);
    const size_t nbytes = static_cast<size_t>(row_count) * row_bytes_;
    std::vector<uint8_t> host_buf(nbytes);
    const uint8_t *src = static_cast<const uint8_t *>(ptr_) + static_cast<size_t>(row_begin) * row_bytes_;
    ops.copy(launch, host_buf.data(), src, nbytes);
    ops.sync(launch);
    direct_write_file_bytes(path, host_buf.data(), nbytes, /*direct_io=*/true, nullptr, probe);
}

void GpuStore::restore_rows_from_file(q4_dev_ops &ops, const q4_launch &launch, const std::string &path,
                                      uint32_t row_begin, uint32_t row_count,
                                      const StorageProbeFn &probe) {
    if (row_count == 0) return;
    if (!ptr_ || row_bytes_ == 0 || row_begin + row_count > cap_rows_) {
        throw std::runtime_error("GpuStore: restore_rows_from_file range out of bounds");
    }
    require_non_rotational_storage(path, probe);
    const size_t nbytes = static_cast<size_t>(row_count) * row_bytes_;
    std::vector<uint8_t> host_buf(nbytes);
    direct_read_file_bytes(path, host_buf.data(), nbytes, /*direct_io=*/true, nullptr, probe);
    uint8_t *dst = static_cast<uint8_t *>(ptr_) + static_cast<size_t>(row_begin) * row_bytes_;
    ops.copy(launch, dst, host_buf.data(), nbytes);
    ops.sync(launch);
}

void GpuStore::clear(q4_dev_ops &ops, const q4_launch &launch) {
    if (ptr_ != nullptr && alloc_bytes_ > 0) {
        ops.fill(launch, ptr_, 0, alloc_bytes_);
    }
    if (cold_) {
        cold_->truncate_blocks(0u);
    }
}

void GpuStore::release(q4_dev_ops &ops, int dev, const FreeHook &on_free) noexcept {
    release_cold_spill();
    shared_prefix_.reset();
    if (ptr_ != nullptr) {
        void *old_ptr      = ptr_;
        const q4_mem old_k = mem_kind_;
        // Detach handle BEFORE release so uncertain release error never double-frees or dispatches (P0-7).
        ptr_         = nullptr;
        cap_rows_    = 0;
        alloc_bytes_ = 0;
        mem_kind_    = q4_mem::device;
        const q4_release_status st = ops.release_checked_status(dev, old_ptr, old_k, nullptr);
        if ((st == q4_release_status::freed || st == q4_release_status::freed_with_error) && on_free) {
            on_free();
        }
    }
}

void GpuStore::attach_shared_prefix(std::shared_ptr<const SharedGpuPrefixBuffer> prefix) {
    if (!prefix) {
        shared_prefix_.reset();
        return;
    }
    if (row_bytes_ == 0u || prefix->row_bytes() != row_bytes_) {
        throw std::runtime_error("GpuStore::attach_shared_prefix: row_bytes mismatch");
    }
    shared_prefix_ = std::move(prefix);
}

void GpuStore::detach_shared_prefix() noexcept {
    shared_prefix_.reset();
}

bool GpuStore::ensure_suffix_capacity(q4_dev_ops &ops, int dev, const q4_launch &launch,
                                      uint32_t need_suffix_rows, uint32_t preserve_suffix_rows,
                                      const AllocHook &on_alloc, const FreeHook &on_free) {
    if (row_bytes_ == 0u) throw std::runtime_error("GpuStore: not configured");
    if (need_suffix_rows == 0u) return false;
    const KvGrowPlan gp = plan_kv_store_grow(ptr_ != nullptr, cap_rows_, 16u, row_bytes_, mem_kind_,
                                             resident_limit_, need_suffix_rows, /*force_spill=*/false);
    if (!gp.will_realloc) return false;
    StagedKvAlloc staged{};
    staged.ops         = &ops;
    staged.dev         = dev;
    staged.new_cap     = gp.next_cap;
    staged.alloc_bytes = gp.alloc_bytes;
    staged.kind        = gp.dst_kind;
    staged.ptr         = ops.alloc(dev, gp.alloc_bytes, gp.dst_kind);
    if (staged.ptr == nullptr) {
        throw q4::error("GpuStore: suffix alloc returned null");
    }
    if (ptr_ != nullptr && preserve_suffix_rows > 0u) {
        const size_t keep_rows  = std::min<uint32_t>(preserve_suffix_rows, cap_rows_);
        const size_t copy_bytes = checked_mul_size(keep_rows, row_bytes_, "GpuStore::ensure_suffix_capacity copy");
        if (copy_bytes > 0u) {
            ops.copy(launch, staged.ptr, ptr_, copy_bytes);
            ops.sync(launch);
        }
    }
    return commit_staged(staged, ops, dev, on_alloc, on_free);
}

void GpuStore::download_row_range(q4_dev_ops &ops, const q4_launch &launch,
                                  uint32_t row_begin, uint32_t row_count, uint8_t *dst) const {
    if (row_count == 0u) return;
    if (!ptr_ || !dst || row_bytes_ == 0u || row_begin + row_count > cap_rows_) {
        throw std::runtime_error("GpuStore::download_row_range: range out of bounds");
    }
    const uint8_t *src = static_cast<const uint8_t *>(ptr_) + static_cast<size_t>(row_begin) * row_bytes_;
    ops.copy(launch, dst, src, static_cast<size_t>(row_count) * row_bytes_);
    ops.sync(launch);
}

void GpuStore::upload_row_range(q4_dev_ops &ops, const q4_launch &launch,
                                uint32_t row_begin, uint32_t row_count, const uint8_t *src) {
    if (row_count == 0u) return;
    if (!ptr_ || !src || row_bytes_ == 0u || row_begin + row_count > cap_rows_) {
        throw std::runtime_error("GpuStore::upload_row_range: range out of bounds");
    }
    uint8_t *dst = static_cast<uint8_t *>(ptr_) + static_cast<size_t>(row_begin) * row_bytes_;
    ops.copy(launch, dst, src, static_cast<size_t>(row_count) * row_bytes_);
    ops.sync(launch);
}

void *GpuStore::row_slice_ptr(uint32_t row_begin, uint32_t row_count, size_t *bytes_out) const {
    if (bytes_out) *bytes_out = 0u;
    if (row_count == 0u) return nullptr;
    if (!ptr_ || row_bytes_ == 0u || row_begin > cap_rows_ || row_count > cap_rows_ - row_begin) {
        throw std::runtime_error("GpuStore::row_slice_ptr: range out of bounds");
    }
    if (bytes_out) *bytes_out = static_cast<size_t>(row_count) * row_bytes_;
    return static_cast<uint8_t *>(ptr_) + static_cast<size_t>(row_begin) * row_bytes_;
}

void GpuStore::stage_remote_slice_from(q4_dev_ops &ops, int dst_dev, const GpuStore &src_store, int src_dev,
                                       uint32_t row_begin, uint32_t row_count, int *sync_event_out) {
    if (sync_event_out) *sync_event_out = -1;
    if (row_count == 0u) return;
    if (format_ != src_store.format_ || row_bytes_ == 0u || row_bytes_ != src_store.row_bytes_) {
        throw std::runtime_error("GpuStore::stage_remote_slice_from: KV format or row_bytes mismatch");
    }
    size_t src_bytes = 0u, dst_bytes = 0u;
    const void *src_ptr = src_store.row_slice_ptr(row_begin, row_count, &src_bytes);
    void       *dst_ptr = row_slice_ptr(row_begin, row_count, &dst_bytes);
    if (!src_ptr || !dst_ptr || src_bytes != dst_bytes || src_bytes == 0u) {
        throw std::runtime_error("GpuStore::stage_remote_slice_from: invalid source/destination slice");
    }
    if (dst_dev == src_dev && dst_ptr == src_ptr) {
        if (sync_event_out) {
            *sync_event_out = ops.event_record(q4_launch{dst_dev, q4_queue_compute, {}});
        }
        return;
    }
    ops.copy_peer(dst_dev, dst_ptr, src_dev, src_ptr, src_bytes);
    if (sync_event_out) {
        *sync_event_out = ops.event_record(q4_launch{dst_dev, q4_queue_compute, {}});
    }
}

int GpuStore::encode_row_host(maya_kv_format format, uint32_t elems, const float *src, uint8_t *dst) {
    return maya_kv_encode_ref(format, elems, src, dst, 0u);
}

int GpuStore::decode_row_host(maya_kv_format format, uint32_t elems, const uint8_t *src, float *dst) {
    return maya_kv_decode_ref(format, elems, src, dst, 0u);
}

// -----------------------------------------------------------------------------
// QuantIndexStore
// -----------------------------------------------------------------------------

struct QuantIndexStore::PinnedWarmCtx {
    q4_dev_ops *ops = nullptr;
    int         dev = 0;

    static void *alloc_cb(size_t bytes, void *ctx) {
        auto *c = static_cast<PinnedWarmCtx *>(ctx);
        return c->ops->alloc(c->dev, bytes, q4_mem::host_mapped);
    }
    static void free_cb(void *ptr, void *ctx) {
        auto *c = static_cast<PinnedWarmCtx *>(ctx);
        c->ops->release(c->dev, ptr, q4_mem::host_mapped);
    }
};

QuantIndexStore::QuantIndexStore() = default;

QuantIndexStore::~QuantIndexStore() {
    release_cold_spill();
}

QuantIndexStore::QuantIndexStore(QuantIndexStore &&o) noexcept
    : dim_(o.dim_),
      quantized_(o.quantized_),
      row_bytes_(o.row_bytes_),
      min_cap_(o.min_cap_),
      resident_limit_(o.resident_limit_),
      cap_rows_(o.cap_rows_),
      ptr_(o.ptr_),
      alloc_bytes_(o.alloc_bytes_),
      mem_kind_(o.mem_kind_),
      warm_ctx_(std::move(o.warm_ctx_)),
      cold_(std::move(o.cold_)) {
    o.ptr_         = nullptr;
    o.cap_rows_    = 0;
    o.alloc_bytes_ = 0;
    o.mem_kind_    = q4_mem::device;
}

QuantIndexStore &QuantIndexStore::operator=(QuantIndexStore &&o) noexcept {
    if (this != &o) {
        release_cold_spill();
        dim_            = o.dim_;
        quantized_      = o.quantized_;
        row_bytes_      = o.row_bytes_;
        min_cap_        = o.min_cap_;
        resident_limit_ = o.resident_limit_;
        cap_rows_       = o.cap_rows_;
        ptr_            = o.ptr_;
        alloc_bytes_    = o.alloc_bytes_;
        mem_kind_       = o.mem_kind_;
        warm_ctx_       = std::move(o.warm_ctx_);
        cold_           = std::move(o.cold_);
        o.ptr_          = nullptr;
        o.cap_rows_     = 0;
        o.alloc_bytes_  = 0;
        o.mem_kind_     = q4_mem::device;
    }
    return *this;
}

void QuantIndexStore::configure(uint32_t dim, bool quantized, uint32_t min_cap) {
    if (dim == 0u) throw std::runtime_error("QuantIndexStore: dim must be > 0");
    dim_       = dim;
    quantized_ = quantized;
    row_bytes_ = quantized ? idx_i8_row_bytes(dim) : (static_cast<size_t>(dim) * sizeof(float));
    min_cap_   = std::max<uint32_t>(16u, min_cap);
}

void QuantIndexStore::configure_cold_spill(const GpuStore::ColdSpillConfig &cfg, q4_dev_ops *ops, int dev) {
    if (row_bytes_ == 0u) {
        throw std::runtime_error("QuantIndexStore: configure() must be called before configure_cold_spill()");
    }
    release_cold_spill();

    ColdKvConfig ccfg{};
    ccfg.path                    = cfg.path;
    ccfg.row_bytes               = row_bytes_;
    ccfg.block_rows              = cfg.block_rows;
    ccfg.warm_cache_bytes        = cfg.warm_cache_bytes;
    ccfg.direct_io               = cfg.direct_io;
    ccfg.require_direct_io       = cfg.require_direct_io;
    ccfg.max_coalesce_gap_blocks = cfg.max_coalesce_gap_blocks;
    ccfg.max_coalesce_span_bytes = cfg.max_coalesce_span_bytes;
    ccfg.remove_on_close         = cfg.remove_on_close;
    ccfg.write_back              = cfg.write_back;
    ccfg.async_writer            = cfg.async_writer;
    ccfg.async_queue_max_bytes   = cfg.async_queue_max_bytes;
    ccfg.storage_probe           = cfg.storage_probe;

    if (ops != nullptr && cfg.warm_cache_bytes > 0u) {
        warm_ctx_       = std::make_unique<PinnedWarmCtx>(PinnedWarmCtx{ops, dev});
        ccfg.alloc_warm = &PinnedWarmCtx::alloc_cb;
        ccfg.free_warm  = &PinnedWarmCtx::free_cb;
        ccfg.alloc_ctx  = warm_ctx_.get();
    }

    try {
        cold_ = std::make_unique<ColdKvStore>(ccfg);
    } catch (...) {
        warm_ctx_.reset();
        throw;
    }
}

ColdKvStats QuantIndexStore::cold_stats() const {
    return cold_ ? cold_->stats() : ColdKvStats{};
}

void QuantIndexStore::release_cold_spill() noexcept {
    cold_.reset();
    warm_ctx_.reset();
}

KvGrowPlan QuantIndexStore::plan_capacity(uint32_t need_rows, bool force_spill) const {
    return plan_kv_store_grow(ptr_ != nullptr, cap_rows_, min_cap_, row_bytes_, mem_kind_,
                              resident_limit_, need_rows, force_spill);
}

StagedKvAlloc QuantIndexStore::stage_capacity(q4_dev_ops &ops, int dev, const q4_launch &launch,
                                              uint32_t need_rows, uint32_t preserve_rows,
                                              bool force_spill, bool validate_kernel_alias) {
    const KvGrowPlan gp = plan_capacity(need_rows, force_spill);
    if (!gp.will_realloc) return StagedKvAlloc{};

    StagedKvAlloc staged{};
    staged.ops         = &ops;
    staged.dev         = dev;
    staged.new_cap     = gp.next_cap;
    staged.alloc_bytes = gp.alloc_bytes;
    staged.kind        = gp.dst_kind;
    staged.ptr         = ops.alloc(dev, gp.alloc_bytes, gp.dst_kind);
    if (staged.ptr == nullptr) {
        throw q4::error("QuantIndexStore: alloc returned null");
    }
    if (validate_kernel_alias && gp.dst_kind == q4_mem::host_mapped) {
        void *dp = ops.device_ptr(staged.ptr);
        if (dp == nullptr) {
            throw q4::error("QuantIndexStore: host_mapped index buffer has no valid device_ptr alias");
        }
    }
    if (ptr_ != nullptr && preserve_rows > 0u) {
        const size_t keep_rows  = std::min<uint32_t>(preserve_rows, cap_rows_);
        const size_t copy_bytes = checked_mul_size(keep_rows, row_bytes_, "QuantIndexStore::stage_capacity copy");
        if (copy_bytes > 0u) {
            ops.copy(launch, staged.ptr, ptr_, copy_bytes);
            staged.copy_issued = true;
        }
    }
    return staged;
}

OldKvHandle QuantIndexStore::publish_staged_noexcept(StagedKvAlloc &staged) noexcept {
    OldKvHandle old{};
    if (!staged.active()) return old;
    old.ptr            = ptr_;
    old.alloc_bytes    = alloc_bytes_;
    old.kind           = mem_kind_;
    ptr_               = staged.ptr;
    cap_rows_          = staged.new_cap;
    alloc_bytes_       = staged.alloc_bytes;
    mem_kind_          = staged.kind;
    staged.ptr         = nullptr;
    staged.ops         = nullptr;
    staged.new_cap     = 0;
    staged.alloc_bytes = 0;
    staged.copy_issued = false;
    return old;
}

bool QuantIndexStore::commit_staged(StagedKvAlloc &staged, q4_dev_ops &ops, int dev,
                                    const AllocHook &on_alloc, const FreeHook &on_free) {
    if (!staged.active()) return false;
    const OldKvHandle old = publish_staged_noexcept(staged);
    if (on_alloc) on_alloc(mem_kind_ == q4_mem::device ? alloc_bytes_ : 0u);
    if (old.active()) {
        std::exception_ptr rel_err;
        const q4_release_status rel_st = ops.release_checked_status(dev, old.ptr, old.kind, &rel_err);
        if ((rel_st == q4_release_status::freed || rel_st == q4_release_status::freed_with_error) && on_free) {
            on_free();
        }
        if (rel_st != q4_release_status::freed) {
            if (rel_err) std::rethrow_exception(rel_err);
            throw q4::error("QuantIndexStore: release of replaced buffer failed");
        }
    }
    return true;
}

bool QuantIndexStore::ensure_capacity(q4_dev_ops &ops, int dev, const q4_launch &launch,
                                      uint32_t need_rows, uint32_t preserve_rows,
                                      const AllocHook &on_alloc, const FreeHook &on_free) {
    StagedKvAlloc staged = stage_capacity(ops, dev, launch, need_rows, preserve_rows,
                                          /*force_spill=*/false, /*validate_kernel_alias=*/false);
    if (!staged.active()) return false;
    if (staged.copy_issued) ops.sync(launch);
    return commit_staged(staged, ops, dev, on_alloc, on_free);
}

void QuantIndexStore::spill_blocks_to_cold(q4_dev_ops &ops, const q4_launch &launch,
                                           uint32_t src_row_begin, uint32_t cold_block_begin,
                                           uint32_t block_count) {
    if (block_count == 0u) return;
    if (!cold_) throw std::runtime_error("QuantIndexStore: cold spill is not configured");
    const uint32_t total_rows = block_count * cold_->block_rows();
    if (!ptr_ || src_row_begin + total_rows > cap_rows_) {
        throw std::runtime_error("QuantIndexStore: spill_blocks_to_cold range out of bounds");
    }
    const size_t nbytes = static_cast<size_t>(block_count) * cold_->block_payload_bytes();
    std::vector<uint8_t> stage(nbytes);
    const uint8_t *src = static_cast<const uint8_t *>(ptr_) + static_cast<size_t>(src_row_begin) * row_bytes_;
    ops.copy(launch, stage.data(), src, nbytes);
    ops.sync(launch);
    cold_->write_blocks(cold_block_begin, block_count, stage.data());
}

void QuantIndexStore::fetch_blocks_from_cold(q4_dev_ops &ops, const q4_launch &launch,
                                             const uint32_t *cold_block_ids, uint32_t block_count,
                                             uint32_t dst_row_begin) {
    if (block_count == 0u) return;
    if (!cold_) throw std::runtime_error("QuantIndexStore: cold spill is not configured");
    const uint32_t total_rows = block_count * cold_->block_rows();
    if (!ptr_ || dst_row_begin + total_rows > cap_rows_) {
        throw std::runtime_error("QuantIndexStore: fetch_blocks_from_cold range out of bounds");
    }
    const size_t nbytes = static_cast<size_t>(block_count) * cold_->block_payload_bytes();
    std::vector<uint8_t> stage(nbytes);
    cold_->read_blocks(cold_block_ids, block_count, stage.data());
    uint8_t *dst = static_cast<uint8_t *>(ptr_) + static_cast<size_t>(dst_row_begin) * row_bytes_;
    ops.copy(launch, dst, stage.data(), nbytes);
    ops.sync(launch);
}

void QuantIndexStore::download_rows_as_f32(q4_dev_ops &ops, const q4_launch &launch,
                                           uint32_t row_count, std::vector<float> &out) const {
    out.clear();
    if (row_count == 0u || !ptr_ || dim_ == 0u) return;
    if (row_count > cap_rows_) {
        throw std::runtime_error("QuantIndexStore: download_rows_as_f32 exceeds capacity");
    }
    out.resize(static_cast<size_t>(row_count) * dim_);
    if (!quantized_) {
        ops.copy(launch, out.data(), ptr_, out.size() * sizeof(float));
        ops.sync(launch);
        return;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(row_count) * row_bytes_);
    ops.copy(launch, raw.data(), ptr_, raw.size());
    ops.sync(launch);
    for (uint32_t r = 0; r < row_count; ++r) {
        if (idx_i8_decode_row_host(dim_, raw.data() + static_cast<size_t>(r) * row_bytes_,
                                   out.data() + static_cast<size_t>(r) * dim_) != 0) {
            throw std::runtime_error("QuantIndexStore: int8 decode failed");
        }
    }
}

void QuantIndexStore::upload_rows_from_f32(q4_dev_ops &ops, const q4_launch &launch,
                                           const float *src, uint32_t row_count) {
    if (row_count == 0u || !ptr_ || dim_ == 0u) return;
    if (!src) throw std::runtime_error("QuantIndexStore: null upload source");
    if (row_count > cap_rows_) {
        throw std::runtime_error("QuantIndexStore: upload_rows_from_f32 exceeds capacity");
    }
    if (!quantized_) {
        ops.copy(launch, ptr_, src, static_cast<size_t>(row_count) * dim_ * sizeof(float));
        ops.sync(launch);
        return;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(row_count) * row_bytes_);
    for (uint32_t r = 0; r < row_count; ++r) {
        if (idx_i8_encode_row_host(dim_, src + static_cast<size_t>(r) * dim_,
                                   raw.data() + static_cast<size_t>(r) * row_bytes_) != 0) {
            throw std::runtime_error("QuantIndexStore: int8 encode failed");
        }
    }
    ops.copy(launch, ptr_, raw.data(), raw.size());
    ops.sync(launch);
}

void QuantIndexStore::download_row_range(q4_dev_ops &ops, const q4_launch &launch,
                                         uint32_t row_begin, uint32_t row_count, uint8_t *dst) const {
    if (row_count == 0u) return;
    if (!ptr_ || !dst || row_bytes_ == 0u || row_begin + row_count > cap_rows_) {
        throw std::runtime_error("QuantIndexStore::download_row_range: range out of bounds");
    }
    const uint8_t *src = static_cast<const uint8_t *>(ptr_) + static_cast<size_t>(row_begin) * row_bytes_;
    ops.copy(launch, dst, src, static_cast<size_t>(row_count) * row_bytes_);
    ops.sync(launch);
}

void QuantIndexStore::upload_row_range(q4_dev_ops &ops, const q4_launch &launch,
                                       uint32_t row_begin, uint32_t row_count, const uint8_t *src) {
    if (row_count == 0u) return;
    if (!ptr_ || !src || row_bytes_ == 0u || row_begin + row_count > cap_rows_) {
        throw std::runtime_error("QuantIndexStore::upload_row_range: range out of bounds");
    }
    uint8_t *dst = static_cast<uint8_t *>(ptr_) + static_cast<size_t>(row_begin) * row_bytes_;
    ops.copy(launch, dst, src, static_cast<size_t>(row_count) * row_bytes_);
    ops.sync(launch);
}

void QuantIndexStore::clear(q4_dev_ops &ops, const q4_launch &launch) {
    if (ptr_ != nullptr && alloc_bytes_ > 0u) {
        ops.fill(launch, ptr_, 0, alloc_bytes_);
    }
    if (cold_) {
        cold_->truncate_blocks(0u);
    }
}

void QuantIndexStore::release(q4_dev_ops &ops, int dev, const FreeHook &on_free) noexcept {
    release_cold_spill();
    if (ptr_ != nullptr) {
        void *old_ptr      = ptr_;
        const q4_mem old_k = mem_kind_;
        ptr_         = nullptr;
        cap_rows_    = 0;
        alloc_bytes_ = 0;
        mem_kind_    = q4_mem::device;
        const q4_release_status st = ops.release_checked_status(dev, old_ptr, old_k, nullptr);
        if ((st == q4_release_status::freed || st == q4_release_status::freed_with_error) && on_free) {
            on_free();
        }
    }
}

}  // namespace maya::kv
