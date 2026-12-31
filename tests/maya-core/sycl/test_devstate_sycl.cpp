// Project Maya - qwen4moe
//
// test_devstate_sycl.cpp - the GPU backend's state as bytes (maya-core/q4_dev_backend.cpp state_io,
// docs/maya-core/STATE.md) on a real SYCL device: the OpenCL CPU device without an Intel GPU
// (ONEAPI_DEVICE_SELECTOR=opencl:cpu), at the sub-group width of the build (-DQ4_SYCL_SG=16 or 32).
//
// The state record is device-neutral code, but it runs over the SYCL context's asynchronous memory, so a copy that
// returns before it is done, a queue that is not waited on or a host buffer reused too early shows up here as stale
// or cut bytes. The kernel families are stubs: this test never runs a step, it moves a sequence's state through the
// device and reads it back. Against make_cpu_backend (the reference's own state_io):
//   short    a sequence of fewer inputs than one QSA pool holds (no block is pooled): the record the reference
//            writes is read on the device and written back byte for byte
//   long     a sequence with a pooled block and an unfinished one: the device's record is the reference's byte for
//            byte (the raw indexer keys of the pooled block too, which the device keeps per cell), it is stable
//            (read and written again, the same bytes), and the reference reads it and continues it with the bits it
//            continues its own state with
//   point    the reference's restore point reads here and writes back the same bytes
//   refused  cut records, records with bytes past their end and another model's are refused, and the sequence stays
//            as it was (a record carries no checksum: a changed value byte is a value, as on the reference)
// Build: icpx -fsycl -fno-fast-math -ffp-contract=off -DQ4_SYCL_SG=16 (and 32), linked with q4_core only (this file
// includes the context's source). Usage: q4_sycl_test_devstate_sg16 (and _sg32), run from the repository root.

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_devstate_sycl.cpp: compile with icpx -fsycl"
#endif

#if defined(Q4T_LINKED_LAUNCHERS)
#    include "sycl/q4s_ctx.h"
#else
#    include "sycl/q4s_ctx.cpp"  // the device context itself, compiled in this translation unit
#endif

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_model.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(c, ...)                                                \
    do {                                                             \
        if (!(c)) {                                                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                       \
            std::fputc('\n', stderr);                                \
            ++g_fail;                                                \
        }                                                            \
    } while (0)

// The memory of the SYCL context and nothing else: the kernel families are stubs (no step is run), and so are the
// fallback kernels the backend would look for.
class state_ops final : public q4s_ops_base {
  public:
    explicit state_ops(const std::vector<int> & devices) : q4s_ops_base(devices) {}
#define Q4_STUB(name, arg) \
    void name(const q4_launch &, const arg &) override { throw q4::error("family " #name " is a stub in this test"); }
    Q4_DEV_FAMILIES(Q4_STUB)
#undef Q4_STUB
    void fb(const q4_launch &, const q4a_fb &) override {}
    void reserve_fast(int, uint64_t) override {}
};

std::vector<int32_t> tokens(int n, uint32_t vocab, uint32_t seed) {
    std::vector<int32_t> t((size_t) n);
    uint64_t             s = (uint64_t) seed * 2654435761ull + 12345;
    for (int i = 0; i < n; ++i) {
        s             = s * 6364136223846793005ull + 1442695040888963407ull;
        t[(size_t) i] = (int32_t) ((s >> 33) % vocab);
    }
    return t;
}

std::vector<float> append(q4::backend & b, int32_t seq, const std::vector<int32_t> & tok, q4::logits_mode mode) {
    q4::seq_input in;
    in.n      = (int64_t) tok.size();
    in.tokens = tok.data();
    q4::append_options o;
    o.logits                  = mode;
    std::vector<float> rows;
    o.logits_out = &rows;
    b.append(seq, in, o);
    return rows;
}

template <class F> bool refused(F && f, std::string & why) {
    why.clear();
    try {
        f();
    } catch (const std::exception & ex) {
        why = ex.what();
        return true;
    }
    return false;
}

}  // namespace

int main() {
    const std::string path = "bench/qwen4moe/q4tiny-full.gguf";
    std::unique_ptr<q4::model> m;
    try {
        m = q4::model::load(path);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "FAIL: %s: %s\n", path.c_str(), ex.what());
        return 1;
    }
    const uint32_t vocab = m->hp().n_vocab;
    const int      kpool = (int) m->hp().kpool;
    if (kpool < 2) {
        std::fprintf(stderr, "FAIL: %s has no QSA pools (kpool %d)\n", path.c_str(), kpool);
        return 1;
    }
    std::unique_ptr<q4::backend> cpu;
    std::unique_ptr<q4::backend> gpu;
    try {
        q4::cpu_backend_options co;
        co.n_ctx     = 512;
        co.n_seq_max = 4;
        co.n_threads = 4;
        co.mtp       = m->has_mtp();
        cpu          = q4::make_cpu_backend(*m, co);
        q4::gpu_backend_options go;
        go.n_ctx      = 512;
        go.n_seq_max  = 4;
        go.n_ubatch   = 64;
        go.kv_type    = "f32";  // the reference keeps FP32 K/V: only the same K/V type is the same record
        go.repeatable = true;
        go.mtp        = co.mtp;
        gpu           = q4::make_dev_backend(*m, go, std::unique_ptr<q4_dev_ops>(new state_ops(std::vector<int>{})));
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "FAIL: a backend: %s\n", ex.what());
        return 1;
    }
    if (!gpu->state_io() || !cpu->state_io()) {
        std::fprintf(stderr, "FAIL: state_io is off\n");
        return 1;
    }

    // ---- short: no block is pooled, so every raw indexer key is in the record
    {
        const std::vector<int32_t> p = tokens(kpool - 1, vocab, 3);
        const int32_t              sc = cpu->seq_new();
        append(*cpu, sc, p, q4::logits_mode::none);
        std::vector<uint8_t> cb;
        cpu->seq_write(sc, cb);
        const int32_t sg = gpu->seq_new();
        try {
            gpu->seq_read(sg, cb.data(), cb.size());
        } catch (const std::exception & ex) {
            CHECK(false, "short: the reference's record is not read: %s", ex.what());
        }
        CHECK(gpu->seq_len(sg) == (int64_t) p.size(), "short: the device holds %lld inputs, %zu were saved",
              (long long) gpu->seq_len(sg), p.size());
        std::vector<uint8_t> gb;
        gpu->seq_write(sg, gb);
        CHECK(gb.size() == cb.size(), "short: %zu bytes against the reference's %zu", gb.size(), cb.size());
        CHECK(gb == cb, "short: the record does not come back as the reference wrote it (%zu bytes)", cb.size());
        std::printf("short: %zu inputs, %zu bytes read and written back byte for byte\n", p.size(), cb.size());
        // the reference's restore point at that length
        const q4::restore_point rp = cpu->rp_take(sc);
        std::vector<uint8_t>    rb, rb2;
        cpu->rp_write(rp.id, rb);
        const q4::restore_point rp_g = gpu->rp_read(rb.data(), rb.size());
        gpu->rp_write(rp_g.id, rb2);
        CHECK(rb == rb2 && rp_g.pos == rp.pos, "short: the repair point does not come back as it was written");
        std::printf("short: the reference's restore point (%zu bytes, pos %lld) reads here and writes back the "
                    "same\n",
                    rb.size(), (long long) rp.pos);
        cpu->rp_free(rp.id);
        gpu->rp_free(rp_g.id);
        cpu->seq_free(sc);
        gpu->seq_free(sg);
    }

    // ---- long: a pooled block and an unfinished one
    {
        const std::vector<int32_t> p    = tokens(kpool + 3, vocab, 5);
        const std::vector<int32_t> tail = tokens(3, vocab, 9);
        const int32_t              sa   = cpu->seq_new();
        const int32_t              sb   = cpu->seq_new();
        append(*cpu, sa, p, q4::logits_mode::none);
        append(*cpu, sb, p, q4::logits_mode::none);
        std::vector<uint8_t> cb;
        cpu->seq_write(sa, cb);
        const int32_t sg = gpu->seq_new();
        std::vector<uint8_t> b1, b2;
        try {
            gpu->seq_read(sg, cb.data(), cb.size());
            gpu->seq_write(sg, b1);
            const int32_t sg2 = gpu->seq_new();
            gpu->seq_read(sg2, b1.data(), b1.size());
            gpu->seq_write(sg2, b2);
            gpu->seq_free(sg2);
        } catch (const std::exception & ex) {
            CHECK(false, "long: the record does not go through the device: %s", ex.what());
        }
        CHECK(b1.size() == cb.size(), "long: %zu bytes against the reference's %zu", b1.size(), cb.size());
        CHECK(b1 == cb, "long: the device's record is not the reference's (%zu bytes)", cb.size());
        CHECK(b1 == b2, "long: the device's record is not stable (%zu and %zu bytes)", b1.size(), b2.size());
        std::printf("long: %zu inputs, %zu bytes; the device's record is the reference's and stable\n", p.size(),
                    b1.size());
        // the reference reads the device's record and continues it as it continues its own state
        std::string        why;
        const int32_t      sk = cpu->seq_new();
        const bool         read_ok = !refused([&] { cpu->seq_read(sk, b1.data(), b1.size()); }, why);
        CHECK(read_ok, "long: the reference does not read the device's record: %s", why.c_str());
        const std::vector<float> own   = append(*cpu, sb, tail, q4::logits_mode::all);
        const std::vector<float> other = append(*cpu, sk, tail, q4::logits_mode::all);
        CHECK(own.size() == other.size() && own == other,
              "long: the reference continues the device's record with other rows than its own state");
        std::printf("long: the reference continues the device's record with the bits of its own state (%zu rows "
                    "of %u logits)\n",
                    own.size() / vocab, vocab);
        cpu->seq_free(sk);
        cpu->seq_free(sa);
        cpu->seq_free(sb);
        gpu->seq_free(sg);
    }

    // ---- refused: cut, damaged and another model's records, and nothing changes
    {
        const std::vector<int32_t> p = tokens(kpool + 3, vocab, 5);
        const int32_t              sc = cpu->seq_new();
        append(*cpu, sc, p, q4::logits_mode::none);
        std::vector<uint8_t> cb;
        cpu->seq_write(sc, cb);
        const int32_t sx = gpu->seq_new();
        std::string   why;
        // a sequence that holds state of its own (this test runs no step: the state comes in as a record)
        gpu->seq_read(sx, cb.data(), cb.size());
        std::vector<uint8_t> before;
        gpu->seq_write(sx, before);
        std::vector<uint8_t> cut(cb.begin(), cb.end() - 1);
        CHECK(refused([&] { gpu->seq_read(sx, cut.data(), cut.size()); }, why), "refused: a cut record was read");
        std::vector<uint8_t> longer = cb;  // (a record carries no checksum: a changed value byte is a value)
        longer.resize(cb.size() + 8, 0);
        CHECK(refused([&] { gpu->seq_read(sx, longer.data(), longer.size()); }, why),
              "refused: a record with bytes past its end was read");
        std::vector<uint8_t> other = cb;
        other[8] ^= 0x01;  // the first geometry number
        CHECK(refused([&] { gpu->seq_read(sx, other.data(), other.size()); }, why),
              "refused: a record of another model was read");
        std::vector<uint8_t> after;
        gpu->seq_write(sx, after);
        CHECK(gpu->seq_len(sx) == (int64_t) p.size() && before == after,
              "refused: a refused record changed the sequence (%lld inputs, %zu bytes)", (long long) gpu->seq_len(sx),
              after.size());
        std::printf("refused: a cut record, one with bytes past its end and another model's are refused and the "
                    "sequence is unchanged\n");
        // a context that does not hold the record
        q4::gpu_backend_options oc;
        oc.n_ctx      = (int64_t) p.size() - 1;
        oc.n_seq_max  = 1;
        oc.n_ubatch   = 64;
        oc.kv_type    = "f32";
        oc.repeatable = true;
        oc.mtp        = m->has_mtp();
        auto   gc = q4::make_dev_backend(*m, oc, std::unique_ptr<q4_dev_ops>(new state_ops(std::vector<int>{})));
        const int32_t scx = gc->seq_new();
        CHECK(refused([&] { gc->seq_read(scx, cb.data(), cb.size()); }, why),
              "refused: a record of %zu inputs was read under a context of %lld", p.size(), (long long) oc.n_ctx);
        std::printf("refused: a context of %lld inputs refuses a record of %zu (%s)\n", (long long) oc.n_ctx, p.size(),
                    why.c_str());
        cpu->seq_free(sc);
        gpu->seq_free(sx);
    }

    if (g_fail) {
        std::fprintf(stderr, "test_devstate_sycl (sub-group %d): %d check(s) failed\n", Q4_SYCL_SG, g_fail);
        return 1;
    }
    std::printf("test_devstate_sycl (sub-group %d): all checks passed\n", Q4_SYCL_SG);
    return 0;
}
