// sycl/tests/moe_parity.cpp - sycl/native/moe_experts.cpp against the twin's moe_gate_up and moe_down, bit for bit, and
// its rate.
//
// The reference is the twin's own launchers with the door closed (MAYA_SYCL_MOE=0, set here before the first call).  An
// expert is a blob as the engine's pack lays one out (gate rows, up rows, down rows), of random blocks with finite
// scales, the activation and the shared expert's h random Q8_1 blocks, the shared expert's down rows random Q6_K blocks;
// the plan holds 8 slots, k of them resident, in a random order.  A block's d is large in half the cases (a gate or up
// row's sum about 180: every h value clamps, and the h block holds the sum's sign) and small in the others (about 1:
// the block holds the sum).  Checked, gate and up (IQ2_S) then down (IQ3_XXS and IQ3_S), with the shared expert fused
// into the gate/up launch and without it, with a CPU part and without:
//   - every h block and every shared-expert and output float bit for bit the twin's, over the sizes below and k 1 to 8;
//   - that the buffers moved: they hold a sentinel before a kernel and must not after;
//   - the doors' word: a call of a type, a size or a plan length they do not take answers false and writes nothing (the
//     twin's launcher then runs its own kernel, as the engine's door leaves it to); the engine's doors answer false while
//     the setting is 0; with a non-zero skip flag they launch nothing that writes and answer true.
// Then the time of both on the device at the engine's shapes (4096 inputs, 2048 h values, three and eight resident
// experts of eight, the shared expert fused), timed as the bench times a kernel, each after a second of its own launches
// and the two in turn five times (the medians): a card's first launches after an idle stretch run at a lower clock.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

#define GGML_COMMON_DECL_SYCL
#include "ggml-common.h"
#include "maya/kernels/glm_fast.hpp"
#include "maya/sycl_moe.hpp"

namespace {

namespace gf = maya::kernels::glmf;
namespace gp = maya::gpuport;
constexpr uint32_t kSentinel = 0x7fa5a5a5u;
int failures = 0;

struct Rng {
    using result_type = uint32_t;   // what std::shuffle asks of a generator
    uint32_t s;
    static constexpr uint32_t min() { return 0u; }
    static constexpr uint32_t max() { return 0xffffffffu; }
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    uint32_t operator()() { return next(); }
};
template <typename T>
T get(Rng& r) {
    return T(r.next());
}
ggml_half half_of(uint32_t bits) {
    return sycl::bit_cast<ggml_half>(uint16_t(bits));
}

void q8_1(block_q8_1* x, Rng& r) {
    x->ds[0] = half_of(0x1400 + (r.next() & 0x7f));   // 2^-10 to 2^-9
    x->ds[1] = half_of(0x3800 + (r.next() & 0xff));
    for (int k = 0; k < 32; ++k) x->qs[k] = int8_t(r.next());
}

// The expert's rows, as the engine's pack lays them out: [gate | up | down].
struct Expert {
    std::vector<uint8_t> blob;
    size_t down_off = 0;
};

// A block's d is 0.25 to 1, or with `small` 2^-9 to 2^-8.
Expert expert(int n_embd, int n_ff, int d_type, bool small, Rng& r) {
    Expert e;
    const size_t gu_rows = size_t(n_ff), dn_rows = size_t(n_embd), nbg = size_t(n_embd) / 256, nbd = size_t(n_ff) / 256;
    const size_t rb_gu = nbg * sizeof(block_iq2_s), rb_dn = nbd * (d_type == 18 ? sizeof(block_iq3_xxs) : sizeof(block_iq3_s));
    e.blob.assign(2 * gu_rows * rb_gu + dn_rows * rb_dn, 0);
    e.down_off = 2 * gu_rows * rb_gu;
    for (size_t i = 0; i < 2 * gu_rows * nbg; ++i) {
        block_iq2_s* b = (block_iq2_s*)(e.blob.data() + i * sizeof(block_iq2_s));
        b->d = half_of((small ? 0x1800 : 0x3400) + (r.next() & (small ? 0x3ff : 0x7ff)));
        for (int k = 0; k < 64; ++k) b->qs[k] = uint8_t(r.next());
        for (int k = 0; k < 8; ++k) b->qh[k] = uint8_t(r.next());
        for (int k = 0; k < 8; ++k) b->scales[k] = uint8_t(r.next());
    }
    for (size_t i = 0; i < dn_rows * nbd; ++i) {
        uint8_t* p = e.blob.data() + e.down_off + i * (d_type == 18 ? sizeof(block_iq3_xxs) : sizeof(block_iq3_s));
        if (d_type == 18) {
            block_iq3_xxs* b = (block_iq3_xxs*)p;
            b->d = half_of((small ? 0x1800 : 0x3400) + (r.next() & (small ? 0x3ff : 0x7ff)));
            for (int k = 0; k < 96; ++k) b->qs[k] = uint8_t(r.next());
        } else {
            block_iq3_s* b = (block_iq3_s*)p;
            b->d = half_of((small ? 0x1800 : 0x3400) + (r.next() & (small ? 0x3ff : 0x7ff)));
            for (int k = 0; k < 64; ++k) b->qs[k] = uint8_t(r.next());
            for (int k = 0; k < 8; ++k) b->qh[k] = uint8_t(r.next());
            for (int k = 0; k < 32; ++k) b->signs[k] = uint8_t(r.next());
            for (int k = 0; k < 4; ++k) b->scales[k] = uint8_t(r.next());
        }
    }
    return e;
}

struct Case {
    int n_embd, n_ff, n_ff_sh;   // inputs, h values, the shared expert's inputs (0: no shared expert)
    int d_type;
    int k;
    bool cpu_part, small;
    float limit;
};

// One case on the device, run by the twin and by the port; answers false when something failed.
bool check(sycl::queue& q, const Case& c, uint32_t seed) {
    Rng r{seed};
    const int kMaxK = 8;
    std::vector<Expert> ex;
    for (int e = 0; e < c.k; ++e) ex.push_back(expert(c.n_embd, c.n_ff, c.d_type, c.small, r));
    std::vector<int> slot(kMaxK);
    for (int i = 0; i < kMaxK; ++i) slot[i] = i;
    std::shuffle(slot.begin(), slot.end(), r);
    std::vector<char> holds(kMaxK, 0);   // the slots that hold an expert: theirs are the h blocks a kernel writes
    for (int e = 0; e < c.k; ++e) holds[slot[e]] = 1;
    std::vector<block_q8_1> hx(size_t(c.n_embd) / 32), hsh(c.n_ff_sh > 0 ? size_t(c.n_ff_sh) / 32 : 0);
    for (auto& b : hx) q8_1(&b, r);
    for (auto& b : hsh) q8_1(&b, r);
    std::vector<uint8_t> shw;
    if (c.n_ff_sh > 0) {
        const size_t nbs = size_t(c.n_ff_sh) / 256;
        shw.assign(size_t(c.n_embd) * nbs * sizeof(block_q6_K), 0);
        for (size_t i = 0; i < size_t(c.n_embd) * nbs; ++i) {
            block_q6_K* blk = (block_q6_K*)(shw.data() + i * sizeof(block_q6_K));
            for (int k = 0; k < 128; ++k) blk->ql[k] = uint8_t(r.next());
            for (int k = 0; k < 64; ++k) blk->qh[k] = uint8_t(r.next());
            for (int k = 0; k < 16; ++k) blk->scales[k] = int8_t(1 + (r.next() % 63));
            blk->d = half_of(0x3400 + (r.next() & 0x7ff));
        }
    }
    std::vector<float> w(kMaxK, 0.0f);
    for (int e = 0; e < c.k; ++e) w[slot[e]] = 0.5f + float(r.next() & 0xffff) / 65536.0f;
    std::vector<float> cpu(c.n_embd);
    for (float& f : cpu) f = float(int(r.next() & 0xffff) - 32768) / 4096.0f;
    const int flag = c.cpu_part ? 1 : 0;

    const size_t n_h = size_t(kMaxK) * (size_t(c.n_ff) / 32), n_out = size_t(c.n_embd);
    const size_t h_bytes = n_h * sizeof(block_q8_1);
    struct Dev {
        std::vector<uint8_t*> blob;
        block_q8_1 *xq = nullptr, *sh_hq = nullptr;
        uint8_t* shw = nullptr;
        unsigned long long* plan = nullptr;
        float *w = nullptr, *cpu = nullptr;
        int* flag = nullptr;
        block_q8_1 *h[2] = {nullptr, nullptr};
        float *sh[2] = {nullptr, nullptr}, *out[2] = {nullptr, nullptr};
    } d;
    auto bad = [&] {
        std::printf("moe_parity: FAILED: no room on the device for %d x %d, k %d\n", c.n_embd, c.n_ff, c.k);
        ++failures;
        return false;
    };
    for (int e = 0; e < c.k; ++e) d.blob.push_back((uint8_t*)sycl::malloc_device(ex[e].blob.size(), q));
    d.xq = (block_q8_1*)sycl::malloc_device(hx.size() * sizeof(block_q8_1), q);
    if (c.n_ff_sh > 0) {
        d.sh_hq = (block_q8_1*)sycl::malloc_device(hsh.size() * sizeof(block_q8_1), q);
        d.shw = (uint8_t*)sycl::malloc_device(shw.size(), q);
    }
    d.plan = (unsigned long long*)sycl::malloc_device(kMaxK * 8, q);
    d.w = (float*)sycl::malloc_device(kMaxK * 4, q);
    d.cpu = (float*)sycl::malloc_device(n_out * 4, q);
    d.flag = (int*)sycl::malloc_device(4, q);
    for (int i = 0; i < 2; ++i) {
        d.h[i] = (block_q8_1*)sycl::malloc_device(h_bytes, q);
        if (c.n_ff_sh > 0) d.sh[i] = (float*)sycl::malloc_device(n_out * 4, q);
        d.out[i] = (float*)sycl::malloc_device(n_out * 4, q);
    }
    const bool room = d.xq && d.plan && d.w && d.cpu && d.flag && d.h[0] && d.h[1] && d.out[0] && d.out[1] &&
                      (c.n_ff_sh == 0 || (d.sh_hq && d.shw && d.sh[0] && d.sh[1])) &&
                      std::all_of(d.blob.begin(), d.blob.end(), [](uint8_t* p) { return p != nullptr; });
    if (!room) {
        for (int i = 0; i < 2; ++i) {
            sycl::free(d.h[i], q);
            sycl::free(d.sh[i], q);
            sycl::free(d.out[i], q);
        }
        for (uint8_t* p : d.blob) sycl::free(p, q);
        sycl::free(d.xq, q);
        sycl::free(d.sh_hq, q);
        sycl::free(d.shw, q);
        sycl::free(d.plan, q);
        sycl::free(d.w, q);
        sycl::free(d.cpu, q);
        sycl::free(d.flag, q);
        return bad();
    }
    std::vector<unsigned long long> plan(kMaxK, 0);
    for (int e = 0; e < c.k; ++e) {
        q.memcpy(d.blob[e], ex[e].blob.data(), ex[e].blob.size());
        plan[slot[e]] = (unsigned long long)(uintptr_t)d.blob[e];
    }
    q.memcpy(d.xq, hx.data(), hx.size() * sizeof(block_q8_1));
    if (c.n_ff_sh > 0) {
        q.memcpy(d.sh_hq, hsh.data(), hsh.size() * sizeof(block_q8_1));
        q.memcpy(d.shw, shw.data(), shw.size());
    }
    q.memcpy(d.plan, plan.data(), kMaxK * 8);
    q.memcpy(d.w, w.data(), kMaxK * 4);
    q.memcpy(d.cpu, cpu.data(), n_out * 4);
    q.memcpy(d.flag, &flag, 4);
    for (int i = 0; i < 2; ++i) {
        q.fill(d.h[i], kSentinel, h_bytes / 4);
        q.fill(d.out[i], kSentinel, n_out);
        if (c.n_ff_sh > 0) q.fill(d.sh[i], kSentinel, n_out);
    }
    q.wait_and_throw();

    gf::MoeDev md{};
    md.plan_ptr = d.plan;
    md.plan_w = d.w;
    md.cpu_flag = d.flag;
    md.cpu_part = d.cpu;
    const bool shared = c.n_ff_sh > 0;
    // the twin: its launchers, the door closed
    gf::moe_gate_up(22, md, kMaxK, c.n_embd, c.n_ff, c.limit, d.xq, d.h[0], shared ? d.shw : nullptr, shared ? 14 : 0,
                    shared ? d.sh_hq : nullptr, c.n_ff_sh, shared ? d.sh[0] : nullptr, &q);
    gf::moe_down(c.d_type, md, kMaxK, c.n_embd, c.n_ff, ex[0].down_off, d.h[0], d.sh[0], d.out[0], &q);
    q.wait_and_throw();
    // the port
    bool took = gp::moe_gate_up_forced(22, md, kMaxK, c.n_embd, c.n_ff, c.limit, d.xq, d.h[1], shared ? d.shw : nullptr,
                                       shared ? 14 : 0, shared ? d.sh_hq : nullptr, c.n_ff_sh, shared ? d.sh[1] : nullptr, &q);
    const bool took_down = gp::moe_down_forced(c.d_type, md, kMaxK, c.n_embd, c.n_ff, ex[0].down_off, d.h[1], d.sh[1],
                                               d.out[1], &q);
    q.wait_and_throw();

    bool ok = true;
    if (!took || !took_down) {
        std::printf("moe_parity: the port's kernels were not launched for a call they are written for (gate/up %d, down %d)\n",
                    int(took), int(took_down));
        ++failures;
        ok = false;
    }
    auto compare = [&](const void* a, const void* b, size_t bytes, const char* what, const std::function<bool(size_t)>& written) {
        std::vector<uint8_t> va(bytes), vb(bytes);
        q.memcpy(va.data(), a, bytes);
        q.memcpy(vb.data(), b, bytes);
        q.wait_and_throw();
        size_t differ = 0, sentinel = 0, nonzero = 0;
        for (size_t i = 0; i < bytes / 4; ++i) {
            const uint32_t x = ((const uint32_t*)va.data())[i], y = ((const uint32_t*)vb.data())[i];
            differ += x != y;
            if (!written(i)) continue;   // an empty slot's h blocks are no kernel's to write: their sentinel stays
            sentinel += y == kSentinel;
            nonzero += x != 0u;
        }
        if (sentinel && nonzero) {
            std::printf("moe_parity: %d x %d, k %d: the %s buffer did not move\n", c.n_embd, c.n_ff, c.k, what);
            ++failures;
            ok = false;
        }
        if (differ) {
            const size_t first = size_t(std::mismatch((const uint32_t*)va.data(), (const uint32_t*)va.data() + bytes / 4,
                                                      (const uint32_t*)vb.data())
                                            .first - (const uint32_t*)va.data());
            std::printf("moe_parity: %d x %d, k %d, %s, cpu part %d: %s differs from the twin's: %zu of %zu words, the first at %zu "
                        "(the twin's 0x%08x, the port's 0x%08x)\n",
                        c.n_embd, c.n_ff, c.k, c.d_type == 18 ? "IQ3_XXS down" : "IQ3_S down", int(c.cpu_part), what, differ,
                        bytes / 4, first, ((const uint32_t*)va.data())[first], ((const uint32_t*)vb.data())[first]);
            ++failures;
            ok = false;
        }
    };
    const size_t blocks_a_slot = size_t(c.n_ff) / 32, words_a_block = sizeof(block_q8_1) / 4;
    compare(d.h[0], d.h[1], h_bytes, "h",
            [&](size_t w) { return holds[w / (blocks_a_slot * words_a_block)] != 0; });
    compare(d.out[0], d.out[1], n_out * 4, "output", [](size_t) { return true; });
    if (shared) compare(d.sh[0], d.sh[1], n_out * 4, "shared expert's rows", [](size_t) { return true; });
    for (int i = 0; i < 2; ++i) {
        sycl::free(d.h[i], q);
        sycl::free(d.sh[i], q);
        sycl::free(d.out[i], q);
    }
    for (uint8_t* p : d.blob) sycl::free(p, q);
    sycl::free(d.xq, q);
    sycl::free(d.sh_hq, q);
    sycl::free(d.shw, q);
    sycl::free(d.plan, q);
    sycl::free(d.w, q);
    sycl::free(d.cpu, q);
    sycl::free(d.flag, q);
    return ok;
}

// The doors' word on calls they are not written for, and the setting and the skip flag.
bool doors(sycl::queue& q) {
    bool ok = true;
    auto say = [&](const char* what) {
        std::printf("moe_parity: %s\n", what);
        ++failures;
        ok = false;
    };
    const int E = 256, F = 256;
    Rng r{991};
    Expert ex = expert(E, F, 18, true, r);
    std::vector<block_q8_1> hx(E / 32);
    for (auto& b : hx) q8_1(&b, r);
    uint8_t* blob = (uint8_t*)sycl::malloc_device(ex.blob.size(), q);
    block_q8_1* xq = (block_q8_1*)sycl::malloc_device(hx.size() * sizeof(block_q8_1), q);
    unsigned long long* plan = (unsigned long long*)sycl::malloc_device(16 * 8, q);
    float* w = (float*)sycl::malloc_device(16 * 4, q);
    int* flag = (int*)sycl::malloc_device(4, q);
    int* skip = (int*)sycl::malloc_device(4, q);
    block_q8_1* h = (block_q8_1*)sycl::malloc_device(16 * (F / 32) * sizeof(block_q8_1), q);
    float* out = (float*)sycl::malloc_device(E * 4, q);
    if (!blob || !xq || !plan || !w || !flag || !skip || !h || !out) {
        std::printf("moe_parity: FAILED: no room on the device for the doors' call\n");
        ++failures;
        return false;
    }
    std::vector<unsigned long long> hp(16, 0);
    hp[0] = (unsigned long long)(uintptr_t)blob;
    hp[9] = hp[0];
    std::vector<float> hw(16, 1.0f);
    const int zero = 0, one = 1;
    q.memcpy(blob, ex.blob.data(), ex.blob.size());
    q.memcpy(xq, hx.data(), hx.size() * sizeof(block_q8_1));
    q.memcpy(plan, hp.data(), 128);
    q.memcpy(w, hw.data(), 64);
    q.memcpy(flag, &zero, 4);
    q.memcpy(skip, &one, 4);
    q.wait_and_throw();
    gf::MoeDev md{};
    md.plan_ptr = plan + 8;   // a plan of 8 slots, one resident
    md.plan_w = w + 8;
    md.cpu_flag = flag;
    md.cpu_part = nullptr;
    const size_t h_words = 8 * (F / 32) * sizeof(block_q8_1) / 4;
    auto sentinel = [&] {
        q.fill(h, kSentinel, h_words);
        q.fill(out, kSentinel, E);
        q.wait_and_throw();
    };
    auto untouched = [&](const char* what, bool cond) {
        if (!cond) say((std::string("moe_parity: a call the door refused moved the ") + what).c_str());
    };
    std::vector<uint32_t> got(std::max(h_words, size_t(E)));
    auto kept = [&](void* p, size_t words) {
        q.memcpy(got.data(), p, words * 4);
        q.wait_and_throw();
        return std::all_of(got.begin(), got.begin() + words, [](uint32_t v) { return v == kSentinel; });
    };
    bool t = false;
    sentinel();
    t = gp::moe_gate_up_forced(16, md, 8, E, F, 7.0f, xq, h, nullptr, 0, nullptr, 0, nullptr, &q);    if (t || !kept(h, h_words)) say("moe_parity: gate/up took an IQ2_XXS call");
    t = gp::moe_gate_up_forced(22, md, 8, E + 128, F, 7.0f, xq, h, nullptr, 0, nullptr, 0, nullptr, &q);
    if (t) say("moe_parity: gate/up took a call of 384 inputs");
    t = gp::moe_gate_up_forced(22, md, 9, E, F, 7.0f, xq, h, nullptr, 0, nullptr, 0, nullptr, &q);
    if (t) say("moe_parity: gate/up took a plan of 9");
    t = gp::moe_gate_up_forced(22, md, 0, E, F, 7.0f, xq, h, nullptr, 0, nullptr, 0, nullptr, &q);
    if (t) say("moe_parity: gate/up took a plan of 0");
    t = gp::moe_gate_up_forced(22, md, 8, E, F, 7.0f, xq, h, blob, 8, xq, F, out, &q);    if (t || !kept(h, h_words) || !kept(out, E)) say("moe_parity: gate/up took a call with a Q8_0 shared expert");
    t = gp::moe_down_forced(22, md, 8, E, F, ex.down_off, h, nullptr, out, &q);
    if (t || !kept(out, E)) say("moe_parity: down took an IQ2_S call");
    t = gp::moe_down_forced(18, md, 8, E, F + 128, ex.down_off, h, nullptr, out, &q);
    if (t) say("moe_parity: down took a call of 384 inputs");
    t = gp::moe_down_forced(18, md, 9, E, F, ex.down_off, h, nullptr, out, &q);
    if (t) say("moe_parity: down took a plan of 9");
    t = gp::moe_gate_up(22, md, 8, E, F, 7.0f, xq, h, nullptr, 0, nullptr, 0, nullptr, &q);    if (t || !kept(h, h_words)) say("moe_parity: with MAYA_SYCL_MOE=0 the gate/up door answered true or wrote");
    t = gp::moe_down(18, md, 8, E, F, ex.down_off, h, nullptr, out, &q);
    if (t || !kept(out, E)) say("moe_parity: with MAYA_SYCL_MOE=0 the down door answered true or wrote");
    gf::MoeDev ms = md;
    ms.skip = skip;
    t = gp::moe_gate_up_forced(22, ms, 8, E, F, 7.0f, xq, h, nullptr, 0, nullptr, 0, nullptr, &q);
    q.wait_and_throw();
    if (!t || !kept(h, h_words)) say("moe_parity: with a skip flag of 1 the gate/up door did not answer true and keep the buffer");
    sentinel();
    t = gp::moe_down_forced(18, ms, 8, E, F, ex.down_off, h, nullptr, out, &q);
    q.wait_and_throw();
    if (!t || !kept(out, E)) say("moe_parity: with a skip flag of 1 the down door did not answer true and keep the buffer");
    sentinel();
    t = gp::moe_gate_up_forced(22, md, 8, E, F, 7.0f, xq, h, blob, 14, xq, F, out, &q);    q.wait_and_throw();
    if (!t || kept(h, h_words) || kept(out, E)) say("moe_parity: gate/up did not take a call with a Q6_K shared expert, or wrote nothing");

    sycl::free(blob, q);
    sycl::free(xq, q);
    sycl::free(plan, q);
    sycl::free(w, q);
    sycl::free(flag, q);
    sycl::free(skip, q);
    sycl::free(h, q);
    sycl::free(out, q);
    return ok;
}

// The time between the end of the empty command before a call and the start of the one after it, as the bench times a
// kernel (mvbench): its time on the device with the launch.  The median of ten.  (A queue's last event is no timer
// here: its start and end come out 0.2 us apart for every kernel.)
double gpu_us(sycl::queue& q, const std::function<void()>& f) {
    const int reps = 11;
    f();
    f();
    q.wait_and_throw();
    std::vector<sycl::event> ev(reps);
    for (int i = 0; i < reps; ++i) {
        f();
        ev[i] = q.single_task([=] {});
    }
    q.wait_and_throw();
    std::vector<double> d(reps - 1);
    for (int i = 1; i < reps; ++i)
        d[i - 1] = double(ev[i].get_profiling_info<sycl::info::event_profiling::command_start>() -
                          ev[i - 1].get_profiling_info<sycl::info::event_profiling::command_end>()) / 1e3;
    std::sort(d.begin(), d.end());
    return d[d.size() / 2];
}

// A second of the kernel, queued without a pause: a card measures its first launches after an idle stretch at a lower
// clock, and the block of launches that follows runs where the engine's do.
void warm(sycl::queue& q, const std::function<void()>& f, double seconds) {
    const auto t0 = std::chrono::steady_clock::now();
    do {
        for (int i = 0; i < 8; ++i) f();
        q.wait_and_throw();
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds);
}

// Both timed in turn, five times over, after a second of each: the medians of the five medians, so the two are read in
// one clock state whatever the card does meanwhile.
std::pair<double, double> rate_of(sycl::queue& q, const std::function<void()>& twin, const std::function<void()>& port) {
    warm(q, twin, 1.0);
    warm(q, port, 1.0);
    std::vector<double> a, b;
    for (int round = 0; round < 5; ++round) {
        a.push_back(gpu_us(q, twin));
        b.push_back(gpu_us(q, port));
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return {a[a.size() / 2], b[b.size() / 2]};
}

void rate(sycl::queue& q, int k, int d_type) {
    const int E = 4096, F = 2048, FS = 2048;
    Rng r{4242};
    std::vector<Expert> ex;
    for (int e = 0; e < k; ++e) ex.push_back(expert(E, F, d_type, true, r));
    std::vector<block_q8_1> hx(E / 32), hsh(FS / 32);
    for (auto& b : hx) q8_1(&b, r);
    for (auto& b : hsh) q8_1(&b, r);
    std::vector<uint8_t> shw(size_t(E) * (FS / 256) * sizeof(block_q6_K));
    for (size_t i = 0; i < size_t(E) * (FS / 256); ++i) {
        block_q6_K* blk = (block_q6_K*)(shw.data() + i * sizeof(block_q6_K));
        for (int j = 0; j < 128; ++j) blk->ql[j] = uint8_t(r.next());
        for (int j = 0; j < 64; ++j) blk->qh[j] = uint8_t(r.next());
        for (int j = 0; j < 16; ++j) blk->scales[j] = int8_t(1 + (r.next() % 63));
        blk->d = half_of(0x3400 + (r.next() & 0x7ff));
    }
    std::vector<float> w(8, 1.0f), cpu(E, 0.0f);
    std::vector<unsigned long long> hp(8, 0);
    std::vector<uint8_t*> blob;
    for (int e = 0; e < k; ++e) {
        blob.push_back((uint8_t*)sycl::malloc_device(ex[e].blob.size(), q));
        hp[e] = (unsigned long long)(uintptr_t)blob.back();
    }
    block_q8_1* xq = (block_q8_1*)sycl::malloc_device(hx.size() * sizeof(block_q8_1), q);
    block_q8_1* sh_hq = (block_q8_1*)sycl::malloc_device(hsh.size() * sizeof(block_q8_1), q);
    uint8_t* shw_d = (uint8_t*)sycl::malloc_device(shw.size(), q);
    block_q8_1* h = (block_q8_1*)sycl::malloc_device(8 * (F / 32) * sizeof(block_q8_1), q);
    float* sh = (float*)sycl::malloc_device(E * 4, q);
    float* out = (float*)sycl::malloc_device(E * 4, q);
    unsigned long long* plan = (unsigned long long*)sycl::malloc_device(64, q);
    float* w_d = (float*)sycl::malloc_device(32, q);
    float* cpu_d = (float*)sycl::malloc_device(E * 4, q);
    int* flag = (int*)sycl::malloc_device(4, q);
    const bool room = blob[0] && xq && sh_hq && shw_d && h && sh && out && plan && w_d && cpu_d && flag &&
                      std::all_of(blob.begin(), blob.end(), [](uint8_t* p) { return p != nullptr; });
    if (!room) {
        std::printf("moe_parity: no room on the device for the rate at k %d: no rate\n", k);
        for (uint8_t* p : blob) sycl::free(p, q);
        sycl::free(xq, q);
        sycl::free(sh_hq, q);
        sycl::free(shw_d, q);
        sycl::free(h, q);
        sycl::free(sh, q);
        sycl::free(out, q);
        sycl::free(plan, q);
        sycl::free(w_d, q);
        sycl::free(cpu_d, q);
        sycl::free(flag, q);
        return;
    }
    for (int e = 0; e < k; ++e) q.memcpy(blob[e], ex[e].blob.data(), ex[e].blob.size());
    q.memcpy(xq, hx.data(), hx.size() * sizeof(block_q8_1));
    q.memcpy(sh_hq, hsh.data(), hsh.size() * sizeof(block_q8_1));
    q.memcpy(shw_d, shw.data(), shw.size());
    q.memcpy(plan, hp.data(), 64);
    q.memcpy(w_d, w.data(), 32);
    q.memcpy(cpu_d, cpu.data(), E * 4);
    q.fill(flag, 0, 1);
    q.wait_and_throw();
    gf::MoeDev md{};
    md.plan_ptr = plan;
    md.plan_w = w_d;
    md.cpu_flag = flag;
    md.cpu_part = cpu_d;
    const size_t down_off = ex[0].down_off;
    const auto gu = rate_of(
        q, [&] { gf::moe_gate_up(22, md, 8, E, F, 7.0f, xq, h, shw_d, 14, sh_hq, FS, sh, &q); },
        [&] { gp::moe_gate_up_forced(22, md, 8, E, F, 7.0f, xq, h, shw_d, 14, sh_hq, FS, sh, &q); });
    const auto dn = rate_of(
        q, [&] { gf::moe_down(d_type, md, 8, E, F, down_off, h, sh, out, &q); },
        [&] { gp::moe_down_forced(d_type, md, 8, E, F, down_off, h, sh, out, &q); });
    const double gu_mb = double(k) * 2 * F * (double(E) / 256 * 82) / 1e6, sh_mb = double(E) * (double(FS) / 256 * 210) / 1e6,
                 dn_mb = double(k) * E * (double(F) / 256 * (d_type == 18 ? 98 : 110)) / 1e6;
    std::printf("   k %d of 8, %s down: gate+up (with the shared expert) the twin %7.1f us, the port %7.1f us, %.2fx;   down the twin "
                "%7.1f us, the port %7.1f us, %.2fx   [own bytes %.1f + %.1f MB, shared %.1f MB]\n",
                k, d_type == 18 ? "IQ3_XXS" : "IQ3_S", gu.first, gu.second, gu.first / gu.second, dn.first, dn.second,
                dn.first / dn.second, gu_mb, dn_mb, sh_mb);
    for (uint8_t* p : blob) sycl::free(p, q);
    sycl::free(xq, q);
    sycl::free(sh_hq, q);
    sycl::free(shw_d, q);
    sycl::free(h, q);
    sycl::free(sh, q);
    sycl::free(out, q);
    sycl::free(plan, q);
    sycl::free(w_d, q);
    sycl::free(cpu_d, q);
    sycl::free(flag, q);
}

static void check_win(sycl::queue& q, int T, int k_hit, int d_type, bool par_group, bool with_sh, bool with_cpu,
                      uint32_t& seed) {
    constexpr int E = 4096, F = 2048;
    Rng r{seed++};
    const int n_pool = 6;
    std::vector<Expert> ex;
    ex.reserve(n_pool);
    for (int e = 0; e < n_pool; ++e) ex.push_back(expert(E, F, d_type, false, r));
    std::vector<block_q8_1> hx(size_t(T) * (E / 32));
    for (auto& b : hx) q8_1(&b, r);
    std::vector<float> hsh(size_t(T) * E), hcpu(size_t(T) * E);
    for (float& v : hsh) v = float(int(r.next() % 201) - 100) * 0.01f;
    for (float& v : hcpu) v = float(int(r.next() % 201) - 100) * 0.01f;
    std::vector<int> hflag(T, with_cpu ? 1 : 0);
    std::vector<float> hw(size_t(T) * 8, 0.0f);
    std::vector<unsigned long long> hp(size_t(T) * 8, 0ull);
    std::vector<uint8_t*> d_ex(n_pool, nullptr);
    for (int e = 0; e < n_pool; ++e) d_ex[e] = (uint8_t*)sycl::malloc_device(ex[e].blob.size(), q);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < k_hit; ++i) {
            const int pick = int(r.next() % n_pool);
            hp[t * 8 + i] = (unsigned long long)(uintptr_t)d_ex[pick];
            hw[t * 8 + i] = 0.05f + 0.1f * float(i + 1);
        }
    }
    const size_t xq_stride = size_t(E / 32) * sizeof(block_q8_1);
    auto* d_xq = (block_q8_1*)sycl::malloc_device(size_t(T) * xq_stride, q);
    auto* d_hq_ref = (block_q8_1*)sycl::malloc_device(size_t(T) * 8 * (F / 32) * sizeof(block_q8_1), q);
    auto* d_hq_new = (block_q8_1*)sycl::malloc_device(size_t(T) * 8 * (F / 32) * sizeof(block_q8_1), q);
    auto* d_part_ref = (float*)sycl::malloc_device(size_t(T) * 8 * E * sizeof(float), q);
    auto* d_part_new = (float*)sycl::malloc_device(size_t(T) * 8 * E * sizeof(float), q);
    auto* d_out_ref = (float*)sycl::malloc_device(size_t(T) * E * sizeof(float), q);
    auto* d_out_new = (float*)sycl::malloc_device(size_t(T) * E * sizeof(float), q);
    auto* d_sh = (float*)sycl::malloc_device(size_t(T) * E * sizeof(float), q);
    auto* d_cpu = (float*)sycl::malloc_device(size_t(T) * E * sizeof(float), q);
    auto* d_flag = (int*)sycl::malloc_device(size_t(T) * sizeof(int), q);
    auto* d_ptr = (unsigned long long*)sycl::malloc_device(size_t(T) * 8 * sizeof(unsigned long long), q);
    auto* d_w = (float*)sycl::malloc_device(size_t(T) * 8 * sizeof(float), q);
    auto* d_gp = (unsigned long long*)sycl::malloc_device(size_t(T) * 8 * sizeof(unsigned long long), q);
    auto* d_gs = (int*)sycl::malloc_device((size_t(T) * 8 + 1) * sizeof(int), q);
    auto* d_ge = (int*)sycl::malloc_device(size_t(T) * 8 * sizeof(int), q);
    auto* d_ng = (int*)sycl::malloc_device(sizeof(int), q);
    for (int e = 0; e < n_pool; ++e) q.memcpy(d_ex[e], ex[e].blob.data(), ex[e].blob.size());
    q.memcpy(d_xq, hx.data(), size_t(T) * xq_stride);
    q.memcpy(d_sh, hsh.data(), hsh.size() * sizeof(float));
    q.memcpy(d_cpu, hcpu.data(), hcpu.size() * sizeof(float));
    q.memcpy(d_flag, hflag.data(), hflag.size() * sizeof(int));
    q.memcpy(d_ptr, hp.data(), hp.size() * sizeof(unsigned long long));
    q.memcpy(d_w, hw.data(), hw.size() * sizeof(float));
    q.memset(d_out_ref, 0x5a, size_t(T) * E * sizeof(float));
    q.memset(d_out_new, 0xa5, size_t(T) * E * sizeof(float));
    q.wait_and_throw();

    gf::MoeWin wr{};
    wr.plan_ptr = d_ptr;
    wr.plan_w = d_w;
    wr.cpu_part = d_cpu;
    wr.cpu_flag = d_flag;
    wr.xq = d_xq;
    wr.xq_stride = xq_stride;
    wr.hq = d_hq_ref;
    wr.part = d_part_ref;
    wr.sh_out = with_sh ? d_sh : nullptr;
    wr.out = d_out_ref;
    wr.out_stride = E;
    wr.grp_ptr = d_gp;
    wr.grp_start = d_gs;
    wr.grp_ent = d_ge;
    wr.n_groups = d_ng;
    wr.T = T;
    wr.k = 8;
    wr.n_embd = E;
    wr.n_ff = F;
    wr.limit = 7.0f;
    wr.down_off = ex[0].down_off;

    gf::MoeWin wn = wr;
    wn.hq = d_hq_new;
    wn.part = d_part_new;
    wn.out = d_out_new;

    const bool r_ref = gf::moe_win_experts(22, d_type, wr, &q, par_group);
    const bool r_new = gp::moe_win_experts_forced(22, d_type, wn, &q, par_group);
    std::vector<uint32_t> o_ref(size_t(T) * E), o_new(size_t(T) * E);
    q.memcpy(o_ref.data(), d_out_ref, o_ref.size() * 4);
    q.memcpy(o_new.data(), d_out_new, o_new.size() * 4);
    q.wait_and_throw();
    if (!r_ref || !r_new) {
        ++failures;
        std::printf("moe_parity: win T=%d k=%d d=%d par=%d did not launch (ref %d new %d)\n", T, k_hit, d_type, par_group, r_ref, r_new);
    } else {
        size_t diff = 0, first = 0;
        for (size_t i = 0; i < o_ref.size(); ++i)
            if (o_ref[i] != o_new[i]) {
                if (!diff) first = i;
                ++diff;
            }
        if (diff) {
            ++failures;
            std::printf("moe_parity: win T=%d k=%d d=%d par=%d differs: %zu of %zu words, first at %zu (0x%08x vs 0x%08x)\n",
                        T, k_hit, d_type, par_group, diff, o_ref.size(), first, o_ref[first], o_new[first]);
        }
    }
    if (!failures && !par_group && with_sh && with_cpu) {
        const auto rt = rate_of(
            q, [&] { gf::moe_win_experts(22, d_type, wr, &q, false); },
            [&] { gp::moe_win_experts_forced(22, d_type, wn, &q, false); });
        std::printf("   win T=%d k=%d/8 %s: the twin %7.1f us, the port %7.1f us, %.2fx\n", T, k_hit,
                    d_type == 18 ? "IQ3_XXS" : "IQ3_S", rt.first, rt.second, rt.first / rt.second);
    }
    for (uint8_t* p : d_ex) sycl::free(p, q);
    sycl::free(d_xq, q);
    sycl::free(d_hq_ref, q);
    sycl::free(d_hq_new, q);
    sycl::free(d_part_ref, q);
    sycl::free(d_part_new, q);
    sycl::free(d_out_ref, q);
    sycl::free(d_out_new, q);
    sycl::free(d_sh, q);
    sycl::free(d_cpu, q);
    sycl::free(d_flag, q);
    sycl::free(d_ptr, q);
    sycl::free(d_w, q);
    sycl::free(d_gp, q);
    sycl::free(d_gs, q);
    sycl::free(d_ge, q);
    sycl::free(d_ng, q);
}

}  // namespace

int main() {
    setenv("MAYA_SYCL_MOE", "0", 1);   // read once, at the first call: the twin's kernels are the reference here
    sycl::device d;
    try {
        d = sycl::device(sycl::default_selector_v);
    } catch (const std::exception& x) {
        std::printf("no GPU for the test (%s)\n", x.what());
        return 77;
    }
    int rc = 1;
    try {
        // the queue is in order (a copy back must wait for the kernel) and timed on the device
        sycl::queue q{d, sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}};
        std::printf("device: %s\n", d.get_info<sycl::info::device::name>().c_str());
        std::fflush(stdout);
        uint32_t seed = 20261207;
        // the shapes both doors take: inputs a multiple of 256 (an IQ2_S block) and h values a multiple of 256 (an IQ3
        // block, the down kernel's input); a shape a door refuses is the doors' checks below
        for (int n_embd : {256, 512, 1024, 2048, 4096, 8192})
            for (int n_ff : {256, 512, 2048, 4096})
                for (int k = 1; k <= 8; ++k) {
                    const int d_type = (n_embd + n_ff + k) % 2 ? 18 : 21;
                    const int variant = (n_embd / 256 + n_ff / 256 + k) % 4;
                    const int n_ff_sh = (variant & 1) ? n_ff : 0;   // the shared expert's h values: its Q6_K rows take multiples of 256
                    check(q, Case{n_embd, n_ff, n_ff_sh, d_type, k, (variant & 2) != 0, (variant & 1) != 0, variant == 3 ? 15.0f : 7.0f}, seed);
                }
        std::fflush(stdout);
        for (int n_embd : {256, 1024, 4096})
            for (int n_ff : {256, 2048, 8192})
                for (int k : {1, 3, 8})
                    for (int d_type : {18, 21}) {
                        check(q, Case{n_embd, n_ff, k == 3 ? 256 : 0, d_type, k, k == 3, n_ff != 256, 7.0f}, seed);
                    }
        std::fflush(stdout);
        doors(q);
        std::fflush(stdout);
        if (!failures) {
            rate(q, 3, 18);
            rate(q, 8, 18);
            rate(q, 3, 21);
        }
        for (int T : {2, 4, 6, 8})
            for (int d_type : {18, 21}) {
                check_win(q, T, 2, d_type, false, true, true, seed);
                check_win(q, T, 3, d_type, true, false, false, seed);
            }
        rc = failures ? 1 : 0;
        std::printf("%s (%d failures)\n", rc ? "moe_parity: FAILED" : "moe_parity: passed", failures);
    } catch (const sycl::exception& x) {
        std::printf("moe_parity: FAILED: %s\n", x.what());
    }
    return rc;
}
