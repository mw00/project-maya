// Project Maya - qwen4moe
//
// test_decode.cpp - the weight decoders and the weight plan of the GPU backend (docs/maya-core/GPU_DESIGN.md 3.3, 3.4,
// 4.1; row G2 of section 8):
//   - every decoder (q4d<TYPE>, gpu/q4k_decode.h) through the test kernel q4k_decode_rows, bit for bit (class B: every
//     NaN equal to every NaN) against q4::dequantize_row on tests/maya-core/quant_goldens.bin (and its ggml hashes),
//     on 4096 random blocks per type with planted special scales (zeros, subnormals, 65504, infinities, NaNs), and on
//     every tensor of the tiny models (the 15 quantised copies of q4tiny-wide and the F32 models), at every segment
//     length 1 .. 32 and the canonical one;
//   - the launcher: row and expert ranges, expert tables with absent experts, the q4a_mm form of decode_rows, refusals;
//   - the plan (q4_dev_weights.h) of every tiny model against the reference's views (q4_ref.cpp: view2d, load_vec and
//     its layer setup, derived here again from the model's tensors), the upload (the device holds the file's bytes
//     unchanged, through staging chunks; every device view inside a device allocation of its tensor's device, the
//     views of the MTP block decoded too), expert tiers under a small budget, a layer split over two devices, and the
//     refusal of a type no device decoder reads (3.4).
//
// One source for every backend: built as the CPU emulation at widths 16, 32 and 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W),
// and included by tests/maya-core/sycl/test_decode_sycl.cpp for SYCL. Run from the repository root (or set
// Q4_GOLDENS and Q4_TINY_DIR); a missing tiny model fails, unless Q4_TINY_OPTIONAL=1 (then it is skipped with a note).

#include "gpu/q4k_decode.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if defined(Q4_GPU_SYCL)
#    if !defined(Q4T_LINKED_LAUNCHERS)
#        include "../../../maya-core/sycl/q4s_decode.cpp"
#    endif
#elif defined(Q4_TEST_METAL)  // tests/maya-core/metal/test_decode_metal.cpp: the Metal launchers
#    include "metal/q4t_metal.h"
#else
#    include "../../../maya-core/gpu/q4g_decode.cu"
#endif

#include "q4_dev.h"
#include "q4_dev_weights.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {

// ----------------------------------------------------------------------------------------------------------------
// the backend: one launcher call, synchronous

void decode_launch(const q4a_decode & a) {
#if defined(Q4_GPU_SYCL)
    q4s_decode_rows(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_decode_rows((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

bool decode_supported(uint32_t type) {
#if defined(Q4_GPU_SYCL)
    return q4s_decode_supported(type);
#else
    return q4g_decode_supported(type);
#endif
}

// A q4_dev_ops over the test device (q4_test_util.h): memory and synchronous copies, every event done at once, and
// of the kernel families only decode_rows. Pinned memory is plain host memory. Counts what is live, so the tests see
// leaks.
class test_ops final : public q4_dev_ops {
  public:
    explicit test_ops(int n_dev = 1) : n_dev_(n_dev) {}

    ~test_ops() override {
        for (auto & a : live_) {
            if (a.second == q4_mem::device) {
                q4t::dev_free_bytes(a.first);
            } else {
                ::operator delete(a.first);
            }
        }
    }

    test_ops(const test_ops &)             = delete;
    test_ops & operator=(const test_ops &) = delete;

    int n_devices() const override { return n_dev_; }

    q4_dev_info info(int dev) const override {
        q4_dev_info i;
        i.index   = dev;
        i.backend = Q4_GPU_BACKEND;
        i.name    = q4t::device_name();
        i.warp    = q4t::device_warp();
        return i;
    }

    void * alloc(int dev, size_t bytes, q4_mem kind) override {
        if (dev < 0 || dev >= n_dev_) {
            throw q4::error("test_ops: no device " + std::to_string(dev));
        }
        void * p = kind == q4_mem::device ? q4t::dev_malloc_bytes(bytes) : ::operator new(bytes ? bytes : 1);
        live_.emplace(p, kind);
        if (kind == q4_mem::device) {
            dev_blocks_[(uintptr_t) p] = { (uint64_t) bytes, dev };
        }
        ++n_alloc;
        if (kind == q4_mem::host_pinned) {
            ++n_pinned;
        }
        return p;
    }

    void release(int, void * p, q4_mem kind) override {
        if (p == nullptr) {
            return;
        }
        auto it = live_.find(p);
        if (it == live_.end() || it->second != kind) {
            throw q4::error("test_ops: release of an unknown pointer or with the wrong kind");
        }
        live_.erase(it);
        if (kind == q4_mem::device) {
            dev_blocks_.erase((uintptr_t) p);
            q4t::dev_free_bytes(p);
        } else {
            ::operator delete(p);
        }
    }

    void copy(const q4_launch & l, void * dst, const void * src, size_t n) override {
        if (l.queue == q4_queue_copy) {
            ++n_copy_queue;
        }
        q4t::dev_copy(dst, src, n);
    }

    void copy_peer(int, void * dst, int, const void * src, size_t n) override { q4t::dev_copy(dst, src, n); }

    void fill(const q4_launch &, void * dst, int byte, size_t n) override { q4t::dev_fill(dst, byte, n); }

    int event_record(const q4_launch &) override {
        ++live_events;
        return next_event_++;
    }

    void event_wait(const q4_launch &, int) override {}

    bool event_done(int) override { return true; }

    void event_free(int) override { --live_events; }

    void sync(const q4_launch &) override {}

    void graph_begin(const q4_launch &) override { throw q4::error("test_ops: no graphs"); }

    int graph_end(const q4_launch &) override { throw q4::error("test_ops: no graphs"); }

    void graph_launch(const q4_launch &, int) override { throw q4::error("test_ops: no graphs"); }

    void graph_free(int) override {}

#define Q4T_FAMILY(name, arg) \
    void name(const q4_launch & l, const arg & a) override { family(#name, l, &a); }
    Q4_DEV_FAMILIES(Q4T_FAMILY)
#undef Q4T_FAMILY

    size_t n_live() const { return live_.size(); }

    // [p, p + n) lies inside one live device allocation of device dev
    bool in_device(const void * p, uint64_t n, int dev) const {
        const uintptr_t a  = (uintptr_t) p;
        auto            it = dev_blocks_.upper_bound(a);
        if (p == nullptr || it == dev_blocks_.begin()) {
            return false;
        }
        --it;
        const uint64_t off = a - it->first;
        return it->second.second == dev && off <= it->second.first && n <= it->second.first - off;
    }

    int n_alloc = 0, n_pinned = 0, n_copy_queue = 0, live_events = 0;

  private:
    void family(const char * name, const q4_launch &, const void * a) {
        if (std::strcmp(name, "decode_rows") == 0) {
            decode_launch(q4a_decode_all(*static_cast<const q4a_mm *>(a)));
            return;
        }
        throw q4::error(std::string("test_ops: ") + name + " is not part of this test");
    }

    int                       n_dev_;
    int                       next_event_ = 0;
    std::map<void *, q4_mem>  live_;
    std::map<uintptr_t, std::pair<uint64_t, int>> dev_blocks_;  // device allocations: address -> (bytes, device)
};

// ----------------------------------------------------------------------------------------------------------------
// comparison

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

bool nan_bits(uint32_t u) {
    return (u & 0x7fffffffu) > 0x7f800000u;
}

// counts over many comparisons, recorded once (class B: NaN = NaN; `payload`: NaNs whose bits differ, reported)
struct tally {
    uint64_t    n = 0, bad = 0, payload = 0;
    std::string first;

    void add(const float * got, const float * want, size_t count, const std::string & where) {
        for (size_t i = 0; i < count; ++i) {
            const uint32_t g = bits(got[i]), w = bits(want[i]);
            ++n;
            if (g == w) {
                continue;
            }
#if defined(Q4_TEST_METAL)
            // a subnormal value is the zero of its sign on Metal (q4t::same_bits; GPU_DESIGN.md 5.7)
            if ((w & 0x7f800000u) == 0u && g == (w & 0x80000000u)) {
                continue;
            }
#endif
            if (nan_bits(g) && nan_bits(w)) {
                ++payload;
                continue;
            }
            if (bad++ < 3) {
                char b[200];
                std::snprintf(b, sizeof b, "%s%s[%zu] got 0x%08x (%.9g) want 0x%08x (%.9g)", first.empty() ? "" : "; ",
                              where.c_str(), i, (unsigned) g, (double) got[i], (unsigned) w, (double) want[i]);
                first += b;
            }
        }
    }

    bool record(const std::string & what) const {
        char d[160];
        std::snprintf(d, sizeof d, "%" PRIu64 " values, %" PRIu64 " differ, %" PRIu64 " NaNs with other payload bits",
                      n, bad, payload);
        return q4t::record(what, "B", (double) bad, 0.0, bad == 0 && n > 0,
                           std::string(d) + (first.empty() ? "" : ": " + first));
    }
};

const int k_segs[] = {0, 1, 2, 4, 8, 16, 32};

// the host's decode of rows [row0, row0 + n_rows) of experts [e0, e0 + ne) of a host view, as q4k_decode_rows lays
// them out (ldy = n_in)
std::vector<float> host_rows(const q4_wdesc & w, int row0, int n_rows, int e0, int ne) {
    std::vector<float> y((size_t) ne * n_rows * w.n_in);
    for (int k = 0; k < ne; ++k) {
        for (int r = 0; r < n_rows; ++r) {
            const uint8_t * row = w.data + (uint64_t) (e0 + k) * w.expert_stride + (uint64_t) (row0 + r) * w.row_bytes;
            q4::dequantize_row(w.type, row, y.data() + ((size_t) k * n_rows + r) * w.n_in, w.n_in);
        }
    }
    return y;
}

// decodes on the device: the weight bytes are put at `misalign` bytes past a 256-byte boundary
std::vector<float> device_rows(const q4_wdesc & host, const std::vector<uint8_t> & bytes, int seg, int row0, int n_rows,
                               int e0, int ne, size_t misalign = 3) {
    q4t::dev_buf<uint8_t> wb(bytes.size() + misalign);
    q4t::dev_copy(wb.p + misalign, bytes.data(), bytes.size());
    q4t::dev_buf<float> yb((size_t) ne * n_rows * host.n_in + 1);
    yb.fill_bytes(0x5a);
    q4a_decode a;
    a.w         = host;
    a.w.data    = wb.p + misalign;
    a.y         = yb.p;
    a.ldy       = host.n_in;
    a.row0      = row0;
    a.n_rows    = n_rows;
    a.expert0   = e0;
    a.n_experts = ne;
    a.seg       = seg;
    decode_launch(a);
    std::vector<float> y = yb.download();
    if (bits(y.back()) != 0x5a5a5a5au) {
        q4t::fail_msg(__FILE__, __LINE__, "decode_rows wrote past its output (type %u)", (unsigned) host.type);
    }
    y.pop_back();
    return y;
}

const char * tname(uint32_t t) {
    return q4::type_name(t);
}

std::vector<uint32_t> all_types() {
    std::vector<uint32_t> v;
#define Q4_CASE(T) v.push_back(q4::T_##T);
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
    return v;
}

// ----------------------------------------------------------------------------------------------------------------
// the type table

Q4T_CASE(types) {
    const std::vector<uint32_t> ts = all_types();
    Q4T_CHECK(ts.size() == 26, "Q4_WTYPES lists %zu types, the design's 3.4 and the real files need 26", ts.size());
    for (uint32_t t : ts) {
        int qk = 0, bytes = 0;
        Q4T_CHECK(q4d_block_of(t, qk, bytes), "%s: no decoder", tname(t));
        const q4::type_info * ti = q4::get_type_info(t);
        Q4T_CHECK(ti != nullptr && ti->block == qk && ti->bytes == bytes, "%s: q4d has %d values in %d bytes per block",
                  tname(t), qk, bytes);
        Q4T_CHECK(decode_supported(t), "%s: the launcher does not take it", tname(t));
        Q4T_CHECK(q4::quant_can_dequantize(t), "%s: the CPU reference cannot decode it", tname(t));
    }
    for (uint32_t t : {(uint32_t) q4::T_Q1_0, (uint32_t) q4::T_TQ1_0, (uint32_t) q4::T_TQ2_0,
                       (uint32_t) q4::T_Q8_1, (uint32_t) q4::T_I8, 999u}) {
        Q4T_CHECK(!decode_supported(t), "type %u should have no decoder", (unsigned) t);
    }
    q4t::note("  %s, %d-wide sub-groups: %zu decoder types\n", q4t::device_name().c_str(), q4t::device_warp(),
              ts.size());
}

// ----------------------------------------------------------------------------------------------------------------
// quant_goldens.bin (tools/qwen4/make_quant_goldens.cpp): the dequantize records

uint32_t rd32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

uint64_t rd64(const uint8_t * p) {
    return (uint64_t) rd32(p) | ((uint64_t) rd32(p + 4) << 32);
}

// the goldens' hash: FNV-1a 64 over the little-endian bytes of each value, NaN as 0x7fc00000
uint64_t golden_hash(const float * v, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = bits(v[i]);
        if (nan_bits(u)) {
            u = 0x7fc00000u;
        }
        for (int b = 0; b < 4; ++b) {
            h ^= (u >> (8 * b)) & 0xffu;
            h *= 0x100000001b3ull;
        }
    }
    return h;
}

Q4T_CASE(goldens) {
    const char *      env  = std::getenv("Q4_GOLDENS");
    const std::string path = env && *env ? env : "tests/maya-core/quant_goldens.bin";
    std::ifstream     f(path, std::ios::binary);
    Q4T_CHECK(f.good(), "cannot open %s (run from the repository root, or set Q4_GOLDENS)", path.c_str());
    if (!f.good()) {
        return;
    }
    const std::vector<uint8_t> file((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Q4T_CHECK(file.size() >= 16 && std::memcmp(file.data(), "Q4QG", 4) == 0 && rd32(file.data() + 4) == 1,
              "%s is not a version 1 golden file", path.c_str());
    if (file.size() < 16) {
        return;
    }
    const uint32_t                 count = rd32(file.data() + 8);
    size_t                         pos   = 16;
    std::map<uint32_t, tally>      by_type;
    std::map<uint32_t, int>        hashes_ok, hashes_n, full_ok, full_n;
    int                            records = 0;
    for (uint32_t i = 0; i < count && pos + 32 <= file.size(); ++i) {
        const uint8_t * h      = file.data() + pos;
        const uint32_t  kind   = rd32(h), type = rd32(h + 4), flags = rd32(h + 8), n = rd32(h + 12);
        const uint32_t  n_full = rd32(h + 16), chunk = rd32(h + 20);
        const uint64_t  bytes  = rd64(h + 24);
        const uint8_t * pl     = h + 32;
        pos += 32 + (size_t) bytes;
        if (kind != 1 || !decode_supported(type)) {
            continue;  // not a dequantize record, or a type without a GPU decoder (Q1_0, Q2_0, TQ1_0, TQ2_0)
        }
        ++records;
        const bool   enumerated = (flags & 1) != 0;
        const size_t in_bytes   = enumerated ? 0 : (size_t) q4::row_bytes(type, n);
        const size_t n_hash     = (n + chunk - 1) / chunk;
        Q4T_CHECK(bytes == in_bytes + 8 * n_hash + 4 * (uint64_t) n_full, "%s: bad record size", tname(type));
        std::vector<uint8_t> in;
        if (enumerated) {  // codes 0 .. n-1 of a 1- or 2-byte element type
            const int64_t es = q4::get_type_info(type)->bytes;
            in.resize((size_t) n * (size_t) es);
            for (uint32_t c = 0; c < n; ++c) {
                for (int64_t k = 0; k < es; ++k) {
                    in[(size_t) c * (size_t) es + (size_t) k] = (uint8_t) (c >> (8 * k));
                }
            }
        } else {
            in.assign(pl, pl + in_bytes);
        }
        q4_wdesc w;
        w.type      = type;
        w.n_in      = (int32_t) n;
        w.n_out     = 1;
        w.row_bytes = q4::row_bytes(type, n);
        w.data      = in.data();
        const std::vector<float> want = host_rows(w, 0, 1, 0, 1);
        const uint8_t *          hs   = pl + in_bytes;
        const uint8_t *          full = hs + 8 * n_hash;
        for (int seg : k_segs) {
            const std::vector<float> got = device_rows(w, in, seg, 0, 1, 0, 1);
            by_type[type].add(got.data(), want.data(), n, std::string(tname(type)) + " seg " + std::to_string(seg));
            for (size_t k = 0; k < n_hash; ++k) {
                const size_t m = std::min<size_t>(chunk, (size_t) n - k * chunk);
#if defined(Q4_TEST_METAL)
                // a chunk with a subnormal value hashes ggml's subnormal, which Metal flushes to zero (the values
                // themselves are compared above, a subnormal as the zero of its sign): such a chunk is not hashed
                bool sub = false;
                for (size_t i = 0; i < m; ++i) {
                    sub = sub || std::fpclassify(want[k * chunk + i]) == FP_SUBNORMAL;
                }
                if (sub) {
                    continue;
                }
#endif
                hashes_ok[type] += golden_hash(got.data() + k * chunk, m) == rd64(hs + 8 * k) ? 1 : 0;
                hashes_n[type] += 1;
            }
            for (uint32_t j = 0; j < n_full; ++j) {
                const uint32_t g = bits(got[j]), e = rd32(full + 4 * j);
                full_ok[type] += (g == e || (nan_bits(g) && nan_bits(e))) ? 1 : 0;
                full_n[type] += 1;
            }
        }
    }
    Q4T_CHECK(records >= 25, "only %d golden records with a GPU decoder", records);
    for (auto & kv : by_type) {
        const uint32_t t = kv.first;
        kv.second.record(std::string("goldens ") + tname(t) + " = q4::dequantize_row, segments 0..32");
        q4t::record(std::string("goldens ") + tname(t) + " = ggml hashes", "B", (double) (hashes_n[t] - hashes_ok[t]),
                    0.0, hashes_ok[t] == hashes_n[t],
                    std::to_string(hashes_ok[t]) + "/" + std::to_string(hashes_n[t]) + " chunk hashes, " +
                        std::to_string(full_ok[t]) + "/" + std::to_string(full_n[t]) + " values bit for bit");
        Q4T_CHECK(full_ok[t] == full_n[t], "%s: %d of %d golden values differ", tname(t), full_n[t] - full_ok[t],
                  full_n[t]);
    }
    Q4T_CHECK(by_type.size() == 26, "goldens cover %zu of the 26 decoder types", by_type.size());
}

// ----------------------------------------------------------------------------------------------------------------
// random blocks with planted special scales

const uint16_t k_f16_special[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0xfbff,
                                  0x7c00, 0xfc00, 0x7e00, 0x7c01, 0xfd55, 0x7fff};

// the byte offsets of a block's FP16 scale fields
std::vector<int> f16_fields(uint32_t t) {
    switch (t) {
        case q4::T_Q4_1:
        case q4::T_Q5_1:
        case q4::T_Q4_K:
        case q4::T_Q5_K:
            return {0, 2};
        case q4::T_Q2_K:
            return {80, 82};
        case q4::T_Q3_K:
            return {108};
        case q4::T_Q6_K:
            return {208};
        case q4::T_Q4_0:
        case q4::T_Q5_0:
        case q4::T_Q8_0:
        case q4::T_IQ4_NL:
        case q4::T_IQ2_XXS:
        case q4::T_IQ2_XS:
        case q4::T_IQ2_S:
        case q4::T_IQ3_XXS:
        case q4::T_IQ3_S:
        case q4::T_IQ1_S:
        case q4::T_IQ4_XS:
            return {0};
        default:
            return {};
    }
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) v;
    p[1] = (uint8_t) (v >> 8);
}

// random bytes; then the first blocks get special scales: every FP16 field each special value, IQ1_M's spread scale,
// the E8M0 and UE4M3 scale codes at their edges; element types get special values in their first row
std::vector<uint8_t> random_weight(q4t::rng & r, uint32_t t, int64_t n_in, int n_rows) {
    const uint64_t       rb = q4::row_bytes(t, n_in);
    std::vector<uint8_t> b((size_t) (rb * (uint64_t) n_rows));
    for (auto & x : b) {
        x = (uint8_t) r.u32();
    }
    const q4::type_info * ti      = q4::get_type_info(t);
    const size_t          nblocks = b.size() / (size_t) ti->bytes;
    const size_t          ns      = sizeof(k_f16_special) / sizeof(k_f16_special[0]);
    size_t                k       = 0;
    for (int off : f16_fields(t)) {
        for (size_t s = 0; s < ns && k < nblocks; ++s, ++k) {
            put16(b.data() + k * (size_t) ti->bytes + off, k_f16_special[s]);
        }
    }
    if (t == q4::T_IQ1_M) {  // the FP16 scale is the top nibbles of the four 16-bit words at 48 .. 55
        for (size_t s = 0; s < ns && k < nblocks; ++s, ++k) {
            uint8_t * blk = b.data() + k * (size_t) ti->bytes;
            for (int q = 0; q < 4; ++q) {
                blk[48 + 2 * q + 1] = (uint8_t) ((blk[48 + 2 * q + 1] & 0x0f) | (((k_f16_special[s] >> (4 * q)) & 15) << 4));
            }
        }
    }
    if (t == q4::T_MXFP4) {
        for (uint8_t c : {0x00, 0x01, 0x02, 0x7f, 0x80, 0xfe, 0xff}) {
            if (k < nblocks) {
                b[k++ * (size_t) ti->bytes] = c;
            }
        }
    }
    if (t == q4::T_NVFP4) {
        for (uint8_t c : {0x00, 0x7f, 0xff, 0x80, 0x01, 0x7e, 0xfe, 0x08}) {
            if (k < nblocks) {
                std::memset(b.data() + k++ * (size_t) ti->bytes, c, 4);
            }
        }
    }
    if (t == q4::T_F16) {
        for (size_t s = 0; s < ns && 2 * s + 1 < b.size(); ++s) {
            put16(b.data() + 2 * s, k_f16_special[s]);
        }
    }
    if (t == q4::T_BF16) {
        const uint16_t sp[] = {0x0000, 0x8000, 0x0001, 0x007f, 0x0080, 0x7f7f, 0x7f80, 0xff80, 0x7fc0, 0x7f81, 0xffff};
        for (size_t s = 0; s < sizeof(sp) / sizeof(sp[0]) && 2 * s + 1 < b.size(); ++s) {
            put16(b.data() + 2 * s, sp[s]);
        }
    }
    if (t == q4::T_F32) {
        const uint32_t sp[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x007fffffu, 0x00800000u, 0x7f7fffffu,
                               0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f800001u, 0xffc12345u};
        for (size_t s = 0; s < sizeof(sp) / sizeof(sp[0]) && 4 * s + 3 < b.size(); ++s) {
            std::memcpy(b.data() + 4 * s, &sp[s], 4);
        }
    }
    if (t == q4::T_F8_E4M3) {
        for (size_t s = 0; s < 256 && s < b.size(); ++s) {
            b[s] = (uint8_t) s;
        }
    }
    return b;
}

Q4T_CASE(random_blocks) {
    q4t::rng r(0x5eed0001);
    for (uint32_t t : all_types()) {
        const int qk = (int) q4::get_type_info(t)->block;
        // block types: 7 blocks per row (odd row lengths: rows start at odd addresses for MXFP4), 586 rows = 4102
        // blocks; element types: rows of 999 values, and short rows for every tail of a segment
        std::vector<std::pair<int64_t, int>> shapes;
        if (qk == 1) {
            shapes = {{999, 9}, {1, 5}, {17, 3}, {33, 2}, {64, 2}, {256, 1}};
        } else {
            shapes = {{7 * (int64_t) qk, 586}, {(int64_t) qk, 3}};
        }
        tally tl;
        for (const auto & sh : shapes) {
            const std::vector<uint8_t> bytes = random_weight(r, t, sh.first, sh.second);
            q4_wdesc                   w;
            w.type      = t;
            w.n_in      = (int32_t) sh.first;
            w.n_out     = sh.second;
            w.row_bytes = q4::row_bytes(t, sh.first);
            w.data      = bytes.data();
            const std::vector<float> want = host_rows(w, 0, w.n_out, 0, 1);
            for (int seg : k_segs) {
                const std::vector<float> got = device_rows(w, bytes, seg, 0, w.n_out, 0, 1, (size_t) (seg % 4));
                tl.add(got.data(), want.data(), want.size(),
                       std::string(tname(t)) + " " + std::to_string(sh.first) + "x" + std::to_string(sh.second) +
                           " seg " + std::to_string(seg));
            }
        }
        tl.record(std::string("random ") + tname(t) + " = q4::dequantize_row, segments 0..32");
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the launcher: ranges, experts, tables, the q4a_mm form, refusals

Q4T_CASE(launcher) {
    q4t::rng r(0x5eed0002);
    for (uint32_t t : {(uint32_t) q4::T_Q4_K, (uint32_t) q4::T_IQ1_M, (uint32_t) q4::T_MXFP4, (uint32_t) q4::T_F16}) {
        const int64_t              n_in = t == q4::T_F16 ? 70 : 2 * (int64_t) q4::get_type_info(t)->block;
        const int                  n_out = 11, n_exp = 5;
        const std::vector<uint8_t> bytes = random_weight(r, t, n_in, n_out * n_exp);
        q4_wdesc                   w;
        w.type          = t;
        w.n_in          = (int32_t) n_in;
        w.n_out         = n_out;
        w.row_bytes     = q4::row_bytes(t, n_in);
        w.expert_stride = (uint64_t) n_out * w.row_bytes;
        w.data          = bytes.data();
        tally tl;
        // a range of rows of a range of experts
        {
            const std::vector<float> want = host_rows(w, 3, 7, 1, 3);
            const std::vector<float> got  = device_rows(w, bytes, 0, 3, 7, 1, 3);
            tl.add(got.data(), want.data(), want.size(), "rows 3..9 of experts 1..3");
        }
        // an expert table with absent experts: their rows stay as they were
        {
            q4t::dev_buf<uint8_t> wb(bytes.size());
            wb.upload(bytes);
            std::vector<const uint8_t *> table(n_exp);
            for (int e = 0; e < n_exp; ++e) {
                table[(size_t) e] = (e % 2 == 0) ? wb.p + (uint64_t) e * w.expert_stride : nullptr;
            }
            q4t::dev_buf<const uint8_t *> tb(table);
            q4t::dev_buf<float>           yb((size_t) n_exp * n_out * n_in);
            yb.fill_bytes(0x7f);
            q4a_decode a;
            a.w         = w;
            a.w.data    = nullptr;
            a.w.experts = tb.p;
            a.y         = yb.p;
            a.ldy       = n_in;
            a.n_rows    = n_out;
            a.n_experts = n_exp;
            decode_launch(a);
            const std::vector<float> got  = yb.download();
            const std::vector<float> want = host_rows(w, 0, n_out, 0, n_exp);
            size_t                   untouched = 0, absent = 0;
            for (int e = 0; e < n_exp; ++e) {
                const size_t o = (size_t) e * n_out * n_in, m = (size_t) n_out * n_in;
                if (table[(size_t) e] != nullptr) {
                    tl.add(got.data() + o, want.data() + o, m, "table expert " + std::to_string(e));
                } else {
                    absent += m;
                    for (size_t i = 0; i < m; ++i) {
                        untouched += bits(got[o + i]) == 0x7f7f7f7fu ? 1 : 0;
                    }
                }
            }
            Q4T_CHECK(untouched == absent, "%s: %zu of %zu values of absent experts were written", tname(t),
                      absent - untouched, absent);
        }
        // the q4a_mm form (q4_dev_ops::decode_rows): every row of T experts, through test_ops
        {
            q4t::dev_buf<uint8_t> wb(bytes.size());
            wb.upload(bytes);
            q4t::dev_buf<float> yb((size_t) n_exp * n_out * (n_in + 3));
            q4a_mm              mm{};
            mm.w      = w;
            mm.w.data = wb.p;
            mm.y      = yb.p;
            mm.ldy    = (int32_t) n_in + 3;
            mm.T      = n_exp;
            test_ops ops;
            ops.decode_rows(q4_launch{}, mm);
            const std::vector<float> got  = yb.download();
            const std::vector<float> want = host_rows(w, 0, n_out, 0, n_exp);
            for (size_t row = 0; row < (size_t) n_exp * n_out; ++row) {
                tl.add(got.data() + row * (size_t) (n_in + 3), want.data() + row * (size_t) n_in, (size_t) n_in,
                       "q4a_mm row " + std::to_string(row));
            }
        }
        tl.record(std::string("launcher ") + tname(t) + ": row and expert ranges, expert table, q4a_mm form");
    }
    // refusals, before anything is queued
    auto refused = [](q4a_decode a) {
        try {
            decode_launch(a);
        } catch (const q4::error &) {
            return true;
        }
        return false;
    };
    float    y[64] = {};
    uint8_t  blk[256] = {};
    q4a_decode a;
    a.w.type      = q4::T_Q8_0;
    a.w.n_in      = 32;
    a.w.n_out     = 2;
    a.w.row_bytes = 34;
    a.w.data      = blk;
    a.y           = y;
    a.ldy         = 32;
    a.n_rows      = 2;
    q4a_decode b = a;
    b.w.type     = q4::T_Q1_0;
    Q4T_CHECK(refused(b), "a type without a decoder must be refused");
    b       = a;
    b.seg   = 3;
    Q4T_CHECK(refused(b), "segment 3 must be refused");
    b        = a;
    b.n_rows = 3;
    Q4T_CHECK(refused(b), "rows past n_out must be refused");
    b             = a;
    b.w.row_bytes = 33;
    Q4T_CHECK(refused(b), "a wrong row_bytes must be refused");
    b           = a;
    b.n_experts = 2;
    Q4T_CHECK(refused(b), "experts of a 2-D weight must be refused");
    b     = a;
    b.ldy = 31;
    Q4T_CHECK(refused(b), "ldy < n_in must be refused");
    b        = a;
    b.w.n_in = 48;
    Q4T_CHECK(refused(b), "n_in that is not a whole number of blocks must be refused");
}

// ----------------------------------------------------------------------------------------------------------------
// the tiny models: the plan against the reference's views, the upload, every tensor decoded on the device

std::vector<std::string> tiny_models() {
    std::vector<std::string> v = {"full", "split", "sparse", "wide", "dense"};
    for (const char * q : {"Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K",
                           "IQ4_NL", "IQ4_XS", "MXFP4_MOE", "BF16", "F16"}) {
        v.push_back(std::string("wide-") + q);
    }
    return v;
}

// The tiny models are part of the test (G2's acceptance): a missing one fails the case unless Q4_TINY_OPTIONAL=1
// (then the case is skipped with a note). Generate them with tools/qwen4/make_tiny_gguf.py --out bench/qwen4moe
// --variant all.
bool tiny_optional() {
    const char * e = std::getenv("Q4_TINY_OPTIONAL");
    return e && std::strcmp(e, "1") == 0;
}

std::unique_ptr<q4::model> load_model(const std::string & variant, std::string & note) {
    const std::string path = q4t::tiny_dir() + "/q4tiny-" + variant + ".gguf";
    if (!std::ifstream(path).good()) {
        note = "no " + path;
        return nullptr;
    }
    try {
        return q4::model::load(path);
    } catch (const q4::error & e) {
        note = e.what();
        return nullptr;
    }
}

// A model a case needs; nullptr when it is missing or refused (a failure unless the models are optional)
std::unique_ptr<q4::model> require_model(const std::string & variant) {
    std::string                note;
    std::unique_ptr<q4::model> m = load_model(variant, note);
    if (!m) {
        if (tiny_optional()) {
            q4t::note("  skipped (Q4_TINY_OPTIONAL=1): %s\n", note.c_str());
        } else {
            Q4T_CHECK(false, "q4tiny-%s: %s (generate the tiny models, or set Q4_TINY_OPTIONAL=1)", variant.c_str(),
                      note.c_str());
        }
    }
    return m;
}

// the reference's view2d (q4_ref.cpp:105) of a whole tensor, as a q4_wdesc
q4_wdesc ref_view(const q4::gguf_tensor * t, bool experts) {
    q4_wdesc w;
    if (t == nullptr) {
        return w;
    }
    w.type      = t->type;
    w.n_in      = (int32_t) t->ne[0];
    w.n_out     = (int32_t) t->ne[1];
    w.row_bytes = q4::row_bytes(t->type, t->ne[0]);
    w.data      = t->data;
    if (experts) {
        w.expert_stride = (uint64_t) w.n_out * w.row_bytes;
    }
    return w;
}

bool same_view(const q4_wdesc & a, const q4_wdesc & b) {
    return a.data == b.data && a.experts == b.experts && a.row_bytes == b.row_bytes &&
           a.expert_stride == b.expert_stride && (a.data == nullptr || (a.type == b.type && a.n_in == b.n_in &&
                                                                         a.n_out == b.n_out));
}

// the reference's load_vec (q4_ref.cpp:122)
std::vector<float> ref_vec(const q4::gguf_tensor * t) {
    std::vector<float> v;
    if (t == nullptr) {
        return v;
    }
    const int64_t  n0 = t->ne[0], nr = t->nrows();
    const uint64_t rb = q4::row_bytes(t->type, n0);
    v.resize((size_t) (n0 * nr));
    for (int64_t r = 0; r < nr; ++r) {
        q4::dequantize_row(t->type, t->data + (uint64_t) r * rb, v.data() + r * n0, n0);
    }
    return v;
}

struct plan_checker {
    int         n_views = 0, n_vecs = 0, bad = 0;
    std::string first;

    void fail(const std::string & m) {
        if (bad++ < 4) {
            first += (first.empty() ? "" : "; ") + m;
        }
    }

    void mat(const std::string & name, const q4_wdesc & got, const q4::gguf_tensor * t, bool experts) {
        ++n_views;
        if (!same_view(got, ref_view(t, experts))) {
            fail(name + " differs from the reference's view");
        }
    }

    void vec(const std::string & name, const q4w_vec & got, const q4::gguf_tensor * t) {
        ++n_vecs;
        const std::vector<float> want = ref_vec(t);
        if ((got.data == nullptr) != want.empty() || (size_t) got.n != want.size()) {
            fail(name + ": not the reference's vector");
            return;
        }
        for (size_t i = 0; i < want.size(); ++i) {
            if (bits(got.data[i]) != bits(want[i])) {
                fail(name + ": value " + std::to_string(i) + " differs from load_vec");
                return;
            }
        }
    }
};

// every view of the plan against the reference's layer setup (q4_ref.cpp, ref_engine::impl's constructor)
void check_plan(const std::string & model, const q4::model & m, const q4w_plan & p, bool mtp) {
    const q4::hparams &       hp = m.hp();
    const q4::model_tensors & w  = m.w();
    plan_checker              c;
    const uint32_t            L_all = mtp ? hp.n_layer_all : hp.n_layer;
    if (p.n_planned != L_all || p.host.layers.size() != L_all) {
        c.fail("planned layers " + std::to_string(p.n_planned) + ", the reference has " + std::to_string(L_all));
    }
    for (uint32_t il = 0; il < L_all && il < p.host.layers.size(); ++il) {
        const q4::layer_tensors & t  = w.layers[il];
        const q4w_layer &         L  = p.host.layers[il];
        const std::string         at = "layer " + std::to_string(il) + " ";
        const bool                recr = hp.is_recr[il] != 0, ple = hp.is_ple[il] != 0;
        const bool                qsa  = !recr && hp.is_qsa(il) && t.idx_q_proj != nullptr;
        const bool                last = il >= hp.n_layer;
        if (L.recr != recr || L.ple != ple || L.qsa != qsa || L.mtp != last) {
            c.fail(at + "kind flags differ");
        }
        c.vec(at + "hc_attn_norm", L.hc_attn_norm, t.hc_attn_norm);
        c.vec(at + "hc_ffn_norm", L.hc_ffn_norm, t.hc_ffn_norm);
        c.mat(at + "hc_attn_up", L.hc_attn_up, t.hc_attn_up, false);
        c.mat(at + "hc_attn_di", L.hc_attn_di, t.hc_attn_down_inject, false);
        c.mat(at + "hc_attn_down", L.hc_attn_down, t.hc_attn_down, false);
        c.mat(at + "hc_attn_inj", L.hc_attn_inj, t.hc_attn_inject, false);
        c.mat(at + "hc_ffn_up", L.hc_ffn_up, t.hc_ffn_up, false);
        c.mat(at + "hc_ffn_di", L.hc_ffn_di, t.hc_ffn_down_inject, false);
        c.mat(at + "hc_ffn_down", L.hc_ffn_down, t.hc_ffn_down, false);
        c.mat(at + "hc_ffn_inj", L.hc_ffn_inj, t.hc_ffn_inject, false);
        // q4_ref.cpp:771: the merged product's rows past n_rows - hc are the inject rows
        const int32_t lo_a = t.hc_attn_down_inject ? (int32_t) t.hc_attn_down_inject->ne[1] - (int32_t) hp.hc_mult
                                                   : (int32_t) t.hc_attn_down->ne[1];
        const int32_t lo_f = t.hc_ffn_down_inject ? (int32_t) t.hc_ffn_down_inject->ne[1] - (int32_t) hp.hc_mult
                                                  : (int32_t) t.hc_ffn_down->ne[1];
        if (L.hc_attn_n_lo != lo_a || L.hc_ffn_n_lo != lo_f) {
            c.fail(at + "hc split rows differ");
        }
        const bool A = !recr;
        c.mat(at + "wq", L.wq, A ? t.wq : nullptr, false);
        c.mat(at + "wk", L.wk, A ? t.wk : nullptr, false);
        c.mat(at + "wv", L.wv, A ? t.wv : nullptr, false);
        c.mat(at + "wo", L.wo, A ? t.wo : nullptr, false);
        c.vec(at + "q_norm", L.q_norm, A ? t.attn_q_norm : nullptr);
        c.vec(at + "k_norm", L.k_norm, A ? t.attn_k_norm : nullptr);
        c.mat(at + "idx_q", L.idx_q, qsa ? t.idx_q_proj : nullptr, false);
        c.mat(at + "idx_k", L.idx_k, qsa ? t.idx_k_proj : nullptr, false);
        c.vec(at + "idx_q_norm", L.idx_q_norm, qsa ? t.idx_q_norm : nullptr);
        c.vec(at + "idx_k_norm", L.idx_k_norm, qsa ? t.idx_k_norm : nullptr);
        c.mat(at + "qkvz", L.qkvz, recr ? t.wqkv_gate : nullptr, false);
        c.mat(at + "qkv", L.qkv, recr ? t.wqkv_lin : nullptr, false);
        c.mat(at + "z", L.z, recr ? t.wgate_lin : nullptr, false);
        c.mat(at + "ba", L.ba, recr ? t.ssm_beta_alpha : nullptr, false);
        c.mat(at + "beta", L.beta, recr ? t.ssm_beta : nullptr, false);
        c.mat(at + "alpha", L.alpha, recr ? t.ssm_alpha : nullptr, false);
        c.mat(at + "ssm_out", L.ssm_out, recr ? t.ssm_out : nullptr, false);
        c.vec(at + "conv1d", L.conv1d, recr ? t.ssm_conv1d : nullptr);
        c.vec(at + "dt", L.dt, recr ? t.ssm_dt : nullptr);
        c.vec(at + "a", L.a, recr ? t.ssm_a : nullptr);
        c.vec(at + "ssm_norm", L.ssm_norm, recr ? t.ssm_norm : nullptr);
        if (recr) {  // q4_ref.cpp:991 [qkv: cd | z: vd], :1007 [beta: Hv | alpha: Hv]
            if (L.qkvz_n_lo != (int32_t) hp.gdn_conv_dim() || L.ba_n_lo != (int32_t) hp.ssm_dt_rank) {
                c.fail(at + "GDN split rows differ");
            }
            if ((t.wqkv_gate && t.wqkv_gate->ne[1] != (int64_t) (hp.gdn_conv_dim() + hp.gdn_value_dim())) ||
                (t.ssm_beta_alpha && t.ssm_beta_alpha->ne[1] != 2 * (int64_t) hp.ssm_dt_rank)) {
                c.fail(at + "merged GDN tensors do not split as the reference splits them");
            }
        }
        c.mat(at + "ple_key", L.ple_key, ple ? t.ple_key : nullptr, false);
        c.mat(at + "ple_value", L.ple_value, ple ? t.ple_value : nullptr, false);
        c.vec(at + "ple_norm_key", L.ple_norm_key, ple ? t.ple_norm_key : nullptr);
        c.vec(at + "ple_norm_query", L.ple_norm_query, ple ? t.ple_norm_query : nullptr);
        c.vec(at + "ple_norm_conv", L.ple_norm_conv, ple ? t.ple_norm_conv : nullptr);
        c.vec(at + "ple_conv1d", L.ple_conv1d, ple ? t.ple_conv1d : nullptr);
        c.mat(at + "gate_inp", L.gate_inp, t.ffn_gate_inp, false);
        c.mat(at + "gate_up_exps", L.gate_up_exps, t.ffn_gate_up_exps, true);
        c.mat(at + "gate_exps", L.gate_exps, t.ffn_gate_up_exps ? nullptr : t.ffn_gate_exps, true);
        c.mat(at + "up_exps", L.up_exps, t.ffn_gate_up_exps ? nullptr : t.ffn_up_exps, true);
        c.mat(at + "down_exps", L.down_exps, t.ffn_down_exps, true);
        if (L.n_ff != (int32_t) hp.n_ff_exp[il] || L.n_expert != (int32_t) hp.n_expert ||
            L.expert_tier.size() != hp.n_expert) {
            c.fail(at + "expert sizes differ");
        }
        if (t.ffn_gate_up_exps && t.ffn_gate_up_exps->ne[1] != 2 * (int64_t) hp.n_ff_exp[il]) {  // q4_ref.cpp:1589
            c.fail(at + "merged gate_up does not split as the reference splits it");
        }
        // view2d(t, e): expert e starts e * n_out * row_bytes in
        if (t.ffn_down_exps) {
            const q4_wdesc d = L.down_exps;
            for (uint32_t e = 0; e < hp.n_expert; ++e) {
                const uint8_t * want = t.ffn_down_exps->data + (uint64_t) e * (uint64_t) t.ffn_down_exps->ne[1] *
                                                                   q4::row_bytes(t.ffn_down_exps->type,
                                                                                 t.ffn_down_exps->ne[0]);
                if (d.data + (uint64_t) e * d.expert_stride != want) {
                    c.fail(at + "expert " + std::to_string(e) + " of ffn_down_exps is not the reference's slice");
                }
            }
        }
        c.mat(at + "shexp_gate_inp", L.shexp_gate_inp, t.ffn_gate_inp_shexp, false);
        c.mat(at + "gate_sh", L.gate_sh, t.ffn_gate_shexp, false);
        c.mat(at + "up_sh", L.up_sh, t.ffn_up_shexp, false);
        c.mat(at + "down_sh", L.down_sh, t.ffn_down_shexp, false);
        c.mat(at + "eh_proj", L.eh_proj, last ? t.nextn_eh_proj : nullptr, false);
        c.vec(at + "enorm", L.enorm, last ? t.nextn_enorm : nullptr);
        c.vec(at + "hnorm", L.hnorm, last ? t.nextn_hnorm : nullptr);
        c.vec(at + "head_norm", L.head_norm, last ? t.nextn_hc_head_norm : nullptr);
        c.mat(at + "head_down", L.head_down, last ? t.nextn_hc_head_down : nullptr, false);
        c.mat(at + "head_up", L.head_up, last ? t.nextn_hc_head_up : nullptr, false);
    }
    c.mat("token_embd", p.host.tok_embd, w.tok_embd, false);
    c.mat("output", p.host.output, w.output, false);
    c.vec("hc_head_norm", p.host.head_norm, w.hc_head_norm);
    c.mat("hc_head_down", p.host.head_down, w.hc_head_down, false);
    c.mat("hc_head_up", p.host.head_up, w.hc_head_up, false);
    c.mat("ple_tab", p.ple_tab, hp.has_ple() ? w.ple_tok_embd : nullptr, false);
    if (p.has_ple_scale != (hp.has_ple() && w.ple_tok_embd_scale != nullptr) ||
        (p.has_ple_scale && bits(p.ple_scale) != bits(w.ple_scale))) {
        c.fail("PLE scale differs");
    }
    // the device holds the file's blocks: per tensor, the device bytes are the mapped bytes (of the resident
    // experts, for a routed expert tensor); the PLE table is not on a device
    uint64_t dev_raw = 0, want_raw = 0;
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind == q4w_kind::raw) {
            uint64_t want = e.t->nbytes;
            if (e.experts) {
                uint64_t resident = 0;
                for (q4w_tier t : p.host.layers[(size_t) e.layer].expert_tier) {
                    resident += t == q4w_tier::vram ? 1 : 0;
                }
                want = resident * e.expert_bytes;
                if (e.expert_bytes * hp.n_expert != e.t->nbytes) {
                    c.fail(e.t->name + ": expert bytes do not add up to the tensor");
                }
            }
            dev_raw += e.bytes;
            want_raw += want;
            if (e.bytes != want) {
                c.fail(e.t->name + ": device bytes " + std::to_string(e.bytes) + " != mapped bytes " +
                       std::to_string(want));
            }
        }
        if (hp.has_ple() && e.t == w.ple_tok_embd && (e.kind != q4w_kind::host || e.dev != -1)) {
            c.fail("the PLE table is planned on a device");
        }
    }
    q4t::record(model + (mtp ? " (+MTP)" : "") + ": plan = the reference's views", "B", (double) c.bad, 0.0,
                c.bad == 0,
                std::to_string(c.n_views) + " matrix views, " + std::to_string(c.n_vecs) + " vectors, " +
                    std::to_string(dev_raw) + " device bytes of " + std::to_string(want_raw) + " mapped" +
                    (c.first.empty() ? "" : ": " + c.first));
}

// the matrices and the vectors of a layer's views, with their names (every q4_wdesc and q4w_vec member of q4w_layer)
std::vector<std::pair<const char *, const q4_wdesc *>> layer_mats(const q4w_layer & L) {
    return {{"hc_attn_up", &L.hc_attn_up}, {"hc_attn_di", &L.hc_attn_di}, {"hc_attn_down", &L.hc_attn_down},
            {"hc_attn_inj", &L.hc_attn_inj}, {"hc_ffn_up", &L.hc_ffn_up}, {"hc_ffn_di", &L.hc_ffn_di},
            {"hc_ffn_down", &L.hc_ffn_down}, {"hc_ffn_inj", &L.hc_ffn_inj}, {"wq", &L.wq}, {"wk", &L.wk},
            {"wv", &L.wv}, {"wo", &L.wo}, {"idx_q", &L.idx_q}, {"idx_k", &L.idx_k}, {"qkvz", &L.qkvz},
            {"qkv", &L.qkv}, {"z", &L.z}, {"ba", &L.ba}, {"beta", &L.beta}, {"alpha", &L.alpha},
            {"ssm_out", &L.ssm_out}, {"ple_key", &L.ple_key}, {"ple_value", &L.ple_value},
            {"gate_inp", &L.gate_inp}, {"gate_up_exps", &L.gate_up_exps}, {"gate_exps", &L.gate_exps},
            {"up_exps", &L.up_exps}, {"down_exps", &L.down_exps}, {"shexp_gate_inp", &L.shexp_gate_inp},
            {"gate_sh", &L.gate_sh}, {"up_sh", &L.up_sh}, {"down_sh", &L.down_sh}, {"eh_proj", &L.eh_proj},
            {"head_down", &L.head_down}, {"head_up", &L.head_up}};
}

std::vector<std::pair<const char *, const q4w_vec *>> layer_vecs(const q4w_layer & L) {
    return {{"hc_attn_norm", &L.hc_attn_norm}, {"hc_ffn_norm", &L.hc_ffn_norm}, {"q_norm", &L.q_norm},
            {"k_norm", &L.k_norm}, {"idx_q_norm", &L.idx_q_norm}, {"idx_k_norm", &L.idx_k_norm},
            {"conv1d", &L.conv1d}, {"dt", &L.dt}, {"a", &L.a}, {"ssm_norm", &L.ssm_norm},
            {"ple_norm_key", &L.ple_norm_key}, {"ple_norm_query", &L.ple_norm_query},
            {"ple_norm_conv", &L.ple_norm_conv}, {"ple_conv1d", &L.ple_conv1d}, {"enorm", &L.enorm},
            {"hnorm", &L.hnorm}, {"head_norm", &L.head_norm}};
}

// all descriptors of a set of views, with a name: the layers from from_layer on, and the global ones when from_layer
// is 0
void each_view(const q4w_views & v, const std::function<void(const std::string &, const q4_wdesc &)> & f,
               size_t from_layer = 0) {
    for (size_t il = from_layer; il < v.layers.size(); ++il) {
        const std::string at = "layer " + std::to_string(il) + " ";
        for (const auto & m : layer_mats(v.layers[il])) {
            f(at + m.first, *m.second);
        }
    }
    if (from_layer == 0) {
        f("token_embd", v.tok_embd);
        f("output", v.output);
        f("hc_head_down", v.head_down);
        f("hc_head_up", v.head_up);
    }
}

// The device views point at device memory. Under the emulation host and device memory share one address space, so a
// view q4w_upload left on the host (the mapped file, a host vector) would still decode right; on a GPU it faults.
// Every matrix and vector of the host views must have a device view when its tensor is on a device (raw with dev >= 0,
// or a vector), and none otherwise; each device view (its rows, its expert table and every expert the table names, a
// vector's floats) must lie inside one live device allocation of ops on the tensor's device; and every tensor the plan
// puts on a device must be in some view.
bool check_device_residency(const q4w_plan & p, const test_ops & ops, std::string & why) {
    std::map<const void *, const q4w_tensor *> by_host;  // a host view's data: the file's bytes, or the host vector
    for (const q4w_tensor & e : p.tensors) {
        by_host[e.kind == q4w_kind::vec ? (const void *) e.host_vec : (const void *) e.t->data] = &e;
    }
    const uint64_t                 n_expert = p.m->hp().n_expert;
    std::set<const q4w_tensor *>   seen;
    bool                           ok   = true;
    const auto                     fail = [&](const std::string & s) {
        if (ok) {
            why = s;
        }
        ok = false;
    };
    const auto tensor_of = [&](const std::string & n, const void * h) -> const q4w_tensor * {
        const auto it = by_host.find(h);
        if (it == by_host.end()) {
            fail(n + ": the host view names no tensor of the plan");
            return nullptr;
        }
        seen.insert(it->second);
        return it->second;
    };
    const auto mat = [&](const std::string & n, const q4_wdesc & h, const q4_wdesc & d) {
        const q4w_tensor * e = h.data != nullptr ? tensor_of(n, h.data) : nullptr;
        if (e == nullptr) {
            return;
        }
        const bool has = d.data != nullptr || d.experts != nullptr;
        if (e->kind != q4w_kind::raw || e->dev < 0) {
            if (has) {
                fail(n + ": a device view of a tensor the plan keeps on the host");
            }
            return;
        }
        const std::string on = " device " + std::to_string(e->dev);
        if (!has) {
            fail(n + ": no device view of a tensor on" + on);
            return;
        }
        const uint64_t rows = (uint64_t) d.n_out * d.row_bytes;
        if (d.data != nullptr &&
            !ops.in_device(d.data, d.expert_stride ? (n_expert - 1) * d.expert_stride + rows : rows, e->dev)) {
            fail(n + ": the rows are not inside one allocation of" + on);
        }
        if (d.experts != nullptr) {
            if (!ops.in_device(d.experts, 8 * n_expert, e->dev)) {
                fail(n + ": the expert table is not inside one allocation of" + on);
                return;
            }
            std::vector<uint64_t> table((size_t) n_expert);
            q4t::dev_copy(table.data(), d.experts, table.size() * 8);
            for (size_t x = 0; x < table.size(); ++x) {
                if (table[x] != 0 && !ops.in_device((const void *) (uintptr_t) table[x], rows, e->dev)) {
                    fail(n + ": expert " + std::to_string(x) + " is not inside one allocation of" + on);
                }
            }
        }
    };
    const auto vec = [&](const std::string & n, const q4w_vec & h, const q4w_vec & d) {
        const q4w_tensor * e = h ? tensor_of(n, h.data) : nullptr;
        if (e == nullptr) {
            return;
        }
        if (!d || d.n != h.n) {
            fail(n + ": no device vector of " + std::to_string(h.n) + " floats");
        } else if (!ops.in_device(d.data, 4 * (uint64_t) d.n, e->dev)) {
            fail(n + ": the vector is not inside one allocation of device " + std::to_string(e->dev));
        }
    };
    if (p.dev.layers.size() != p.host.layers.size()) {
        why = "the device views have " + std::to_string(p.dev.layers.size()) + " layers, the host views " +
              std::to_string(p.host.layers.size());
        return false;
    }
    for (size_t il = 0; il < p.host.layers.size(); ++il) {
        const std::string at = "layer " + std::to_string(il) + " ";
        const auto        hm = layer_mats(p.host.layers[il]), dm = layer_mats(p.dev.layers[il]);
        for (size_t k = 0; k < hm.size(); ++k) {
            mat(at + hm[k].first, *hm[k].second, *dm[k].second);
        }
        const auto hv = layer_vecs(p.host.layers[il]), dv = layer_vecs(p.dev.layers[il]);
        for (size_t k = 0; k < hv.size(); ++k) {
            vec(at + hv[k].first, *hv[k].second, *dv[k].second);
        }
    }
    mat("token_embd", p.host.tok_embd, p.dev.tok_embd);
    mat("output", p.host.output, p.dev.output);
    mat("hc_head_down", p.host.head_down, p.dev.head_down);
    mat("hc_head_up", p.host.head_up, p.dev.head_up);
    vec("hc_head_norm", p.host.head_norm, p.dev.head_norm);
    for (const q4w_tensor & e : p.tensors) {
        if (((e.kind == q4w_kind::raw && e.dev >= 0) || e.kind == q4w_kind::vec) && seen.count(&e) == 0) {
            fail(e.t->name + ": on device " + std::to_string(e.dev) + " but in no view");
        }
    }
    return ok;
}

// every matrix of the device views decoded on the device, against the host views decoded by q4::dequantize_row;
// returns the values compared
void check_device_views(const q4w_plan & p, tally & tl, std::map<uint32_t, uint64_t> & per_type, int & n_mats,
                        int seg_cycle, size_t from_layer = 0) {
    std::map<std::string, q4_wdesc> host;
    each_view(p.host, [&](const std::string & n, const q4_wdesc & w) { host[n] = w; });
    int k = 0;
    each_view(p.dev, [&](const std::string & n, const q4_wdesc & d) {
        const q4_wdesc & h = host.at(n);
        if (h.data == nullptr || (d.data == nullptr && d.experts == nullptr)) {
            return;  // absent, or kept on the host
        }
        const int ne = h.expert_stride != 0 ? (int) p.m->hp().n_expert : 1;
        for (int pass = 0; pass < 2; ++pass) {
            const int           seg = pass == 0 ? 0 : k_segs[1 + (k + seg_cycle) % 6];
            q4t::dev_buf<float> yb((size_t) ne * h.n_out * h.n_in);
            q4a_decode          a;
            a.w         = d;
            a.y         = yb.p;
            a.ldy       = h.n_in;
            a.n_rows    = h.n_out;
            a.n_experts = ne;
            a.seg       = seg;
            decode_launch(a);
            const std::vector<float> got  = yb.download();
            const std::vector<float> want = host_rows(h, 0, h.n_out, 0, ne);
            tl.add(got.data(), want.data(), want.size(), n + " seg " + std::to_string(seg));
            per_type[h.type] += want.size();
        }
        ++n_mats;
        ++k;
    }, from_layer);
}

// the device copy of every resident tensor and vector, against the file and the host vectors
bool check_device_bytes(const q4w_plan & p, std::string & why) {
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind == q4w_kind::raw && e.dev >= 0) {
            if (e.dptr != nullptr) {
                std::vector<uint8_t> got((size_t) e.bytes);
                q4t::dev_copy(got.data(), e.dptr, got.size());
                if (std::memcmp(got.data(), e.t->data, got.size()) != 0) {
                    why = e.t->name + ": the device bytes differ from the file";
                    return false;
                }
            } else {
                for (size_t x = 0; x < e.expert_ptrs.size(); ++x) {
                    if (e.expert_ptrs[x] == nullptr) {
                        continue;
                    }
                    std::vector<uint8_t> got((size_t) e.expert_bytes);
                    q4t::dev_copy(got.data(), e.expert_ptrs[x], got.size());
                    if (std::memcmp(got.data(), e.t->data + x * e.expert_bytes, got.size()) != 0) {
                        why = e.t->name + ": expert " + std::to_string(x) + " differs from the file";
                        return false;
                    }
                }
            }
        } else if (e.kind == q4w_kind::vec) {
            std::vector<float> got((size_t) (e.bytes / 4));
            q4t::dev_copy(got.data(), e.dptr, e.bytes);
            if (std::memcmp(got.data(), e.host_vec, (size_t) e.bytes) != 0) {
                why = e.t->name + ": the device vector differs from the host's";
                return false;
            }
        }
    }
    return true;
}

Q4T_CASE(tiny_models) {
    int n_models = 0, n_quant = 0;
    for (const std::string & v : tiny_models()) {
        std::string                      note;
        const std::unique_ptr<q4::model> m = load_model(v, note);
        if (!m) {
            q4t::note("  q4tiny-%s: skipped (%s)\n", v.c_str(), note.c_str());
            if (v == "dense") {
                Q4T_CHECK(note.find("expert") != std::string::npos || note.find("no ") == 0 ||
                              note.find("dense") != std::string::npos,
                          "q4tiny-dense: refused for another reason: %s", note.c_str());
            }
            continue;
        }
        ++n_models;
        n_quant += v.rfind("wide-", 0) == 0 ? 1 : 0;
        const std::string name = "q4tiny-" + v;
        for (int mtp = 0; mtp < (m->has_mtp() ? 2 : 1); ++mtp) {
            q4w_options opt;
            opt.mtp    = mtp != 0;
            q4w_plan p = q4w_make_plan(*m, opt);
            check_plan(name, *m, p, opt.mtp);
            // the upload through staging chunks of an odd size (many chunks, both buffers), then every view
            test_ops ops;
            q4w_upload(ops, p, 4099);
            std::string why;
            Q4T_CHECK(check_device_bytes(p, why), "%s: %s", name.c_str(), why.c_str());
            Q4T_CHECK(ops.live_events == 0, "%s: %d events not freed", name.c_str(), ops.live_events);
            Q4T_CHECK(ops.n_copy_queue > 0, "%s: the upload did not use the copy queue", name.c_str());
            Q4T_CHECK(check_device_residency(p, ops, why), "%s%s: %s", name.c_str(), mtp ? " (+MTP)" : "",
                      why.c_str());
            if (v == "full" && mtp == 0) {
                // planted faults: a matrix view and a vector view of layer 0 left on the host must be caught
                const auto hm = layer_mats(p.host.layers[0]), dm = layer_mats(p.dev.layers[0]);
                const auto hv = layer_vecs(p.host.layers[0]), dv = layer_vecs(p.dev.layers[0]);
                size_t     km = 0, kv = 0;
                while (km < hm.size() && hm[km].second->data == nullptr) {
                    ++km;
                }
                while (kv < hv.size() && !*hv[kv].second) {
                    ++kv;
                }
                Q4T_CHECK(km < hm.size() && kv < hv.size(), "%s: layer 0 has no matrix or no vector", name.c_str());
                if (km < hm.size() && kv < hv.size()) {
                    q4_wdesc &    dw = const_cast<q4_wdesc &>(*dm[km].second);
                    q4w_vec &     dx = const_cast<q4w_vec &>(*dv[kv].second);
                    const q4_wdesc keep_w = dw;
                    const q4w_vec  keep_x = dx;
                    dw.data               = hm[km].second->data;
                    dw.experts            = nullptr;
                    std::string why_w;
                    Q4T_CHECK(!check_device_residency(p, ops, why_w), "%s: a view of the mapped file was not caught",
                              name.c_str());
                    dw      = keep_w;
                    dx.data = hv[kv].second->data;
                    std::string why_x;
                    Q4T_CHECK(!check_device_residency(p, ops, why_x),
                              "%s: a vector view of host memory was not caught", name.c_str());
                    dx = keep_x;
                    q4t::note("  planted: %s; %s\n", why_w.c_str(), why_x.c_str());
                }
            }
            {
                // the MTP plan: its own block (the last planned layer); the trunk is the plan without MTP's
                const size_t                 from = mtp ? p.dev.layers.size() - 1 : 0;
                tally                        tl;
                std::map<uint32_t, uint64_t> per_type;
                int                          n_mats = 0;
                check_device_views(p, tl, per_type, n_mats, n_models, from);
                std::string types;
                for (const auto & kv : per_type) {
                    types += std::string(types.empty() ? "" : ", ") + tname(kv.first) + " " + std::to_string(kv.second);
                }
                Q4T_CHECK(n_mats > 0, "%s%s: no device matrix decoded", name.c_str(), mtp ? " (MTP block)" : "");
                tl.record(name + (mtp ? " MTP block: " : ": ") + std::to_string(n_mats) +
                          " device matrices decoded = q4::dequantize_row (" + types + ")");
            }
            q4w_release(ops, p);
            Q4T_CHECK(ops.n_live() == 0, "%s: %zu allocations left after q4w_release", name.c_str(), ops.n_live());
            Q4T_CHECK(!p.uploaded && p.dev.layers.empty(), "%s: q4w_release left device views", name.c_str());
        }
        if (!m->has_mtp()) {
            q4w_options opt;
            opt.mtp     = true;
            bool thrown = false;
            try {
                (void) q4w_make_plan(*m, opt);
            } catch (const q4::error &) {
                thrown = true;
            }
            Q4T_CHECK(thrown, "%s: an MTP plan of a model without an MTP block must be refused", name.c_str());
        }
    }
    q4t::note("  %d tiny models (%d quantised copies) under %s\n", n_models, n_quant, q4t::tiny_dir().c_str());
    // every model but q4tiny-dense (refused at load: no experts) is part of the test, the 15 quantised copies too
    Q4T_CHECK(tiny_optional() || (n_quant == 15 && n_models >= 19),
              "%d tiny models and %d of the 15 quantised copies tested under %s (generate the tiny models, or set "
              "Q4_TINY_OPTIONAL=1)",
              n_models, n_quant, q4t::tiny_dir().c_str());
}

// expert tiers under a small budget, and a layer split over two devices
Q4T_CASE(tiers_and_split) {
    const std::unique_ptr<q4::model> m = require_model("sparse");
    if (!m) {
        return;
    }
    const q4::hparams & hp = m->hp();
    q4w_plan            all = q4w_make_plan(*m, {});
    uint64_t            routed = 0, fixed = 0;
    for (const q4w_tensor & e : all.tensors) {
        (e.experts ? routed : fixed) += e.bytes;
    }
    // room for the non-expert weights and about a third of the routed experts; RAM for a few, the rest in the file
    q4w_options opt;
    opt.budget      = {all.dev_bytes[0] - routed + routed / 3};
    opt.ram_experts = routed / 4;
    opt.embd        = 1;
    q4w_plan p      = q4w_make_plan(*m, opt);
    check_plan("q4tiny-sparse budget", *m, p, false);
    uint32_t n_vram = 0, n_ram = 0, n_file = 0;
    for (const q4w_layer & L : p.host.layers) {
        for (q4w_tier t : L.expert_tier) {
            n_vram += t == q4w_tier::vram;
            n_ram += t == q4w_tier::ram;
            n_file += t == q4w_tier::file;
        }
    }
    Q4T_CHECK(n_vram > 0 && n_ram > 0 && n_file > 0, "tiers: %u vram, %u ram, %u file", n_vram, n_ram, n_file);
    Q4T_CHECK(p.dev_bytes[0] <= opt.budget[0], "device bytes %" PRIu64 " over the budget %" PRIu64, p.dev_bytes[0],
              opt.budget[0]);
    // by index first: expert e is resident in a layer only if expert e-1 is resident in every layer
    for (const q4w_layer & L : p.host.layers) {
        for (size_t e = 1; e < L.expert_tier.size(); ++e) {
            Q4T_CHECK(!(L.expert_tier[e] == q4w_tier::vram && L.expert_tier[e - 1] != q4w_tier::vram),
                      "expert %zu resident before expert %zu", e, e - 1);
        }
    }
    {
        test_ops ops;
        q4w_upload(ops, p);
        std::string why;
        Q4T_CHECK(check_device_bytes(p, why), "budget upload: %s", why.c_str());
        Q4T_CHECK(check_device_residency(p, ops, why), "budget upload: %s", why.c_str());
        // the device views of the expert tensors are tables now; decode every expert, the absent ones stay unwritten
        tally tl;
        for (size_t il = 0; il < p.host.layers.size(); ++il) {
            const q4w_layer & H = p.host.layers[il];
            const q4w_layer & D = p.dev.layers[il];
            Q4T_CHECK(D.down_exps.experts != nullptr && D.down_exps.data == nullptr,
                      "layer %zu: partly resident experts need a table", il);
            const int           ne = (int) hp.n_expert;
            q4t::dev_buf<float> yb((size_t) ne * H.down_exps.n_out * H.down_exps.n_in);
            yb.fill_bytes(0x7f);
            q4a_decode a;
            a.w         = D.down_exps;
            a.y         = yb.p;
            a.ldy       = H.down_exps.n_in;
            a.n_rows    = H.down_exps.n_out;
            a.n_experts = ne;
            decode_launch(a);
            const std::vector<float> got  = yb.download();
            const std::vector<float> want = host_rows(H.down_exps, 0, H.down_exps.n_out, 0, ne);
            const size_t             m1   = (size_t) H.down_exps.n_out * H.down_exps.n_in;
            for (int e = 0; e < ne; ++e) {
                if (H.expert_tier[(size_t) e] == q4w_tier::vram) {
                    tl.add(got.data() + e * m1, want.data() + e * m1, m1, "expert " + std::to_string(e));
                } else {
                    bool untouched = true;
                    for (size_t i = 0; i < m1; ++i) {
                        untouched = untouched && bits(got[e * m1 + i]) == 0x7f7f7f7fu;
                    }
                    Q4T_CHECK(untouched, "layer %zu: the rows of absent expert %d were written", il, e);
                }
            }
        }
        tl.record("q4tiny-sparse: " + std::to_string(n_vram) + " VRAM / " + std::to_string(n_ram) + " RAM / " +
                  std::to_string(n_file) + " file experts, resident ones decoded through the tables");
        q4w_release(ops, p);
        Q4T_CHECK(ops.n_live() == 0, "budget: %zu allocations left", ops.n_live());
    }
    // a budget below the non-expert weights is refused with a message
    {
        q4w_options small;
        small.budget = {fixed / 2};
        bool thrown  = false;
        try {
            (void) q4w_make_plan(*m, small);
        } catch (const q4::error & e) {
            thrown = std::string(e.what()).find("device 0") != std::string::npos;
        }
        Q4T_CHECK(thrown, "a budget below the non-expert weights must be refused, naming the device");
    }
    // two devices: contiguous layer ranges, the head and the MTP block on the last
    {
        q4w_options two;
        two.budget = {UINT64_MAX / 4, UINT64_MAX / 4};
        two.split  = {1.0f, 1.0f};
        two.mtp    = m->has_mtp();
        q4w_plan p2 = q4w_make_plan(*m, two);
        bool     contiguous = true;
        for (size_t il = 1; il < hp.n_layer; ++il) {
            contiguous = contiguous && p2.layer_dev[il] >= p2.layer_dev[il - 1];
        }
        Q4T_CHECK(contiguous && p2.layer_dev[0] == 0 && p2.layer_dev[hp.n_layer - 1] == 1,
                  "two devices: the layer ranges are not contiguous from 0 to 1");
        Q4T_CHECK(p2.head_dev == 1 && p2.embd_dev == 0, "two devices: head on %d, embedding on %d", p2.head_dev,
                  p2.embd_dev);
        if (two.mtp) {
            Q4T_CHECK(p2.layer_dev[hp.n_layer] == 1, "two devices: the MTP block is not with the head");
        }
        check_plan("q4tiny-sparse two devices", *m, p2, two.mtp);
        test_ops ops(2);
        q4w_upload(ops, p2);
        std::string why;
        Q4T_CHECK(check_device_bytes(p2, why), "two devices: %s", why.c_str());
        Q4T_CHECK(check_device_residency(p2, ops, why), "two devices: %s", why.c_str());
        tally                        tl;
        std::map<uint32_t, uint64_t> per_type;
        int                          n_mats = 0;
        check_device_views(p2, tl, per_type, n_mats, 3);
        tl.record("q4tiny-sparse on two devices: " + std::to_string(n_mats) + " device matrices decoded");
        for (const std::string & line : p2.describe()) {
            q4t::note("  %s\n", line.c_str());
        }
        q4w_release(ops, p2);
    }
}

// A type the CPU reference decodes and no device decoder reads stops the plan with the design's message (3.4:
// "tensor <name>: type <type> is not supported by the <backend> backend"), except in a token embedding that can stay
// on the host. The type of one of the model's own tensor records is changed for the plan and restored after.
Q4T_CASE(type_refusal) {
    const std::unique_ptr<q4::model> m = require_model("sparse");
    if (!m) {
        return;
    }
    struct retype {
        q4::gguf_tensor * t;
        uint32_t          keep;
        retype(const q4::gguf_tensor * c, uint32_t type) : t(const_cast<q4::gguf_tensor *>(c)), keep(c->type) {
            t->type = type;
        }
        ~retype() { t->type = keep; }
        retype(const retype &)             = delete;
        retype & operator=(const retype &) = delete;
    };
    // a CPU-only type whose block divides the row (Q2_0: 64 values, Q1_0: 128, TQ2_0: 256)
    auto cpu_only = [](const q4::gguf_tensor * t) -> uint32_t {
        for (uint32_t c : {(uint32_t) q4::T_Q2_0, (uint32_t) q4::T_Q1_0, (uint32_t) q4::T_TQ2_0}) {
            const q4::type_info * ti = q4::get_type_info(c);
            if (q4::quant_can_dequantize(c) && !decode_supported(c) && ti != nullptr && t->ne[0] % ti->block == 0) {
                return c;
            }
        }
        return 0;
    };
    q4w_options opt;
    opt.backend = "test";
    // a layer matrix (the router of layer 0)
    {
        const q4::gguf_tensor * gi = m->w().layers[0].ffn_gate_inp;
        const uint32_t          c  = gi != nullptr ? cpu_only(gi) : 0;
        Q4T_CHECK(c != 0, "no CPU-only type fits the router of layer 0");
        if (c != 0) {
            const retype      r(gi, c);
            const std::string want =
                "tensor " + gi->name + ": type " + q4::type_name(c) + " is not supported by the test backend";
            std::string got = "(no error)";
            try {
                (void) q4w_make_plan(*m, opt);
            } catch (const q4::error & e) {
                got = e.what();
            }
            Q4T_CHECK(got.find(want) != std::string::npos, "refusal: \"%s\", expected \"%s\"", got.c_str(),
                      want.c_str());
            q4t::note("  %s\n", got.c_str());
        }
    }
    // the token embedding: kept on the host by default; refused when it is asked for on the device
    const q4::gguf_tensor * te = m->w().tok_embd;
    const uint32_t          c  = te != nullptr ? cpu_only(te) : 0;
    if (te != nullptr && !m->w().output_tied && c != 0) {
        const retype r(te, c);
        q4w_plan     p = q4w_make_plan(*m, opt);
        bool         on_host = p.embd_dev == -1 && p.host.tok_embd.data == te->data;
        for (const q4w_tensor & e : p.tensors) {
            on_host = on_host && (e.t != te || (e.kind == q4w_kind::host && e.dev == -1));
        }
        Q4T_CHECK(on_host, "a token embedding of type %s must stay on the host", q4::type_name(c));
        opt.embd        = 1;
        std::string got = "(no error)";
        try {
            (void) q4w_make_plan(*m, opt);
        } catch (const q4::error & e) {
            got = e.what();
        }
        const std::string want =
            "tensor " + te->name + ": type " + q4::type_name(c) + " is not supported by the test backend";
        Q4T_CHECK(got.find(want) != std::string::npos, "embedding on the device: \"%s\", expected \"%s\"", got.c_str(),
                  want.c_str());
        q4t::note("  %s\n", got.c_str());
    } else {
        q4t::note("  token embedding: not checked (tied to the output, or no CPU-only type fits its rows)\n");
    }
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_decode");
}
