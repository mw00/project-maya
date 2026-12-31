// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/core_blocks.h"
#include "include/maya/kv_cache.h"
#include "include/maya/ops.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace maya::kv;

void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(std::string("kv cache test failed: ") + what);
}

template<class F>
void refuses(F action) {
    try {
        action();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected kv cache refusal");
}

void codec_checks() {
    require(maya_kv_row_bytes(MAYA_KV_F32, 8) == 32, "f32 bytes");
    require(maya_kv_row_bytes(MAYA_KV_F16, 8) == 16, "f16 bytes");
    require(maya_kv_row_bytes(MAYA_KV_Q8, 64) == 68, "q8 bytes");
    require(maya_kv_row_bytes(MAYA_KV_FP8, 64) == 66, "fp8 bytes");
    require(maya_kv_row_bytes(MAYA_KV_MLA_FP8, 64) == 66, "mla fp8 bytes");
    require(maya_kv_row_bytes(MAYA_KV_FP4, 32) == 18, "fp4 bytes");
    require(maya_kv_row_bytes(MAYA_KV_MLA_FP4, 32) == 18, "mla fp4 bytes");
    require(maya_kv_row_bytes(MAYA_KV_FP4_HADAMARD, 16) == 9, "hadamard fp4 bytes");
    require(maya_kv_row_bytes(MAYA_KV_FP4_HADAMARD, 8) == 0, "hadamard too small refused");
    require(maya_kv_row_bytes(MAYA_KV_FP4_HADAMARD, 6) == 0, "hadamard non-power-of-two refused");
    require(maya_kv_row_bytes(MAYA_KV_Q8, 33) == 0, "q8 geometry refused");
    require(maya_kv_row_bytes(static_cast<maya_kv_format>(77), 32) == 0, "unknown format refused");

    std::vector<float> src(64), dst(64);
    for (size_t i = 0; i < src.size(); ++i) src[i] = std::sin(static_cast<float>(i) * 0.37f) * 2.5f;
    for (maya_kv_format f : {MAYA_KV_F32, MAYA_KV_F16, MAYA_KV_Q8, MAYA_KV_FP8, MAYA_KV_FP4, MAYA_KV_MLA_FP8,
                             MAYA_KV_MLA_FP4, MAYA_KV_FP4_HADAMARD}) {
        const size_t n = maya_kv_row_bytes(f, 64);
        std::vector<uint8_t> enc(n);
        require(maya_kv_encode_ref(f, 64, src.data(), enc.data(), 17) == 0, "encode");
        require(maya_kv_decode_ref(f, 64, enc.data(), dst.data(), 17) == 0, "decode");
        double err = 0.0, mag = 0.0;
        for (size_t i = 0; i < src.size(); ++i) {
            require(std::isfinite(dst[i]), "finite decode");
            err += std::fabs(dst[i] - src[i]);
            mag += std::fabs(src[i]);
        }
        const double rel = mag > 0 ? err / mag : 0.0;
        if (f == MAYA_KV_F32) require(rel < 1e-6, "f32 exact");
        else if (f == MAYA_KV_F16) require(rel < 1e-2, "f16 accuracy");
        else if (f == MAYA_KV_Q8) require(rel < 0.02, "q8 accuracy");
        else if (f == MAYA_KV_FP8 || f == MAYA_KV_MLA_FP8) require(rel < 0.08, "fp8 accuracy");
        else require(rel < 0.35, "fp4 accuracy");
    }

    // Hadamard transform is orthogonal and its inverse undoes the rotation.
    std::vector<float> x = {1.0f, -2.0f, 0.5f, 3.0f, -1.0f, 0.25f, 4.0f, -0.5f};
    std::vector<float> fwd(8), back(8);
    require(maya_kv_hadamard_ref(8, x.data(), 99, 0, fwd.data()) == 0, "hadamard forward");
    require(maya_kv_hadamard_ref(8, fwd.data(), 99, 1, back.data()) == 0, "hadamard inverse");
    for (size_t i = 0; i < x.size(); ++i) require(std::fabs(back[i] - x[i]) < 1e-5f, "hadamard roundtrip");
    double nx = 0, nf = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        nx += x[i] * x[i];
        nf += fwd[i] * fwd[i];
    }
    require(std::fabs(nx - nf) < 1e-4, "hadamard norm preserved");
    // Seed changes the signs, hence the transformed vector.
    std::vector<float> other(8);
    require(maya_kv_hadamard_ref(8, x.data(), 100, 0, other.data()) == 0, "hadamard other seed");
    require(std::memcmp(fwd.data(), other.data(), 8 * sizeof(float)) != 0, "seed changes signs");
    require(maya_kv_hadamard_ref(6, x.data(), 1, 0, fwd.data()) == -1, "hadamard bad length refused");
    require(maya_kv_encode_ref(MAYA_KV_F32, 1, src.data(), nullptr, 0) == -1, "encode null refused");
    require(maya_kv_decode_ref(MAYA_KV_F32, 1, nullptr, dst.data(), 0) == -1, "decode null refused");
}

std::vector<float> row(uint64_t pos, uint32_t values, float offset) {
    std::vector<float> v(values);
    for (uint32_t i = 0; i < values; ++i) {
        v[i] = static_cast<float>(std::sin(static_cast<double>(pos * 13 + i * 7) * 0.21 + offset)) * 1.75f;
    }
    return v;
}

void ring_and_spill_checks() {
    config cfg{};
    cfg.n_kv_head = 2;
    cfg.head_dim = 4;
    cfg.format = MAYA_KV_F16;
    cfg.ring_cells = 3;
    cfg.spill_enabled = false;
    Store store(cfg);
    require(store.values() == 8 && store.vector_bytes() == 16 && store.token_bytes() == 32, "store geometry");
    require(store.capacity() == 3 && store.tokens() == 0 && store.resident_count() == 0, "store initial");
    require(store.check().empty(), "store initial check");

    std::vector<std::vector<float>> ks, vs;
    for (uint64_t pos = 0; pos < 7; ++pos) {
        auto k = row(pos, 8, 0.0f);
        auto v = row(pos, 8, 1.3f);
        store.append(k.data(), v.data());
        ks.push_back(k);
        vs.push_back(v);
    }
    require(store.tokens() == 7 && store.resident_count() == 3, "ring fill");
    require(store.is_resident(4) && store.is_resident(5) && store.is_resident(6), "ring keeps newest");
    require(!store.is_resident(3) && !store.is_resident(0), "ring evicts oldest");
    require(store.evictions() == 4, "ring eviction count");
    require(store.check().empty(), "ring check");
    std::vector<float> kout(8), vout(8);
    for (uint64_t pos = 4; pos < 7; ++pos) {
        store.fetch(pos, kout.data(), vout.data());
        // The F16 path round-trips within half precision.
        for (size_t i = 0; i < 8; ++i) {
            require(std::fabs(kout[i] - ks[pos][i]) < 2e-3f, "resident k decode");
            require(std::fabs(vout[i] - vs[pos][i]) < 2e-3f, "resident v decode");
        }
    }
    refuses([&] { store.fetch(3, kout.data(), vout.data()); });
    refuses([&] { store.fetch(7, kout.data(), vout.data()); });
    refuses([&] { store.spill_all(); });

    // Spill tier keeps evicted rows and reload pulls them back into the ring.
    config sc = cfg;
    sc.ring_cells = 2;
    sc.spill_enabled = true;
    Store spill(sc);
    for (uint64_t pos = 0; pos < 5; ++pos) {
        auto k = row(pos + 100, 8, 0.2f);
        auto v = row(pos + 100, 8, -0.7f);
        spill.append(k.data(), v.data());
        ks.push_back(k);
        vs.push_back(v);
    }
    require(spill.resident_count() == 2 && spill.is_resident(3) && spill.is_resident(4), "spill ring");
    require(spill.spill_entries() == 3 && spill.spill_bytes() == 3 * spill.token_bytes(), "spill count");
    require(spill.is_spilled(0) && spill.is_spilled(1) && spill.is_spilled(2), "spilled rows tracked");
    require(spill.check().empty(), "spill check");
    spill.fetch(0, kout.data(), vout.data());
    for (size_t i = 0; i < 8; ++i) require(std::fabs(kout[i] - ks[7][i]) < 2e-3f, "spilled k decode");
    require(spill.spill_reloads() == 1 && !spill.is_resident(0), "fetch without reload");
    spill.fetch(0, kout.data(), vout.data(), true);
    require(spill.is_resident(0) && !spill.is_spilled(0), "reload into ring");
    require(spill.is_resident(3), "other ring row kept");
    require(!spill.is_resident(4) && spill.is_spilled(4), "evicted row spilled on reload");
    require(spill.check().empty(), "reload check");
    spill.spill_all();
    require(spill.resident_count() == 0, "spill all empties ring");
    require(spill.check().empty(), "spill all check");
    spill.fetch(2, kout.data(), vout.data());
    for (size_t i = 0; i < 8; ++i) require(std::fabs(kout[i] - ks[9][i]) < 2e-3f, "spill all decode");

    // Bounded spill drops the oldest entries and refuses dropped rows.
    config lc = cfg;
    lc.ring_cells = 1;
    lc.spill_enabled = true;
    lc.spill_limit_bytes = lc.n_kv_head * lc.head_dim * 4 * 2;  // one token in F16
    Store limited(lc);
    for (uint64_t pos = 0; pos < 4; ++pos) {
        auto k = row(pos + 200, 8, 0.0f);
        auto v = row(pos + 200, 8, 0.0f);
        limited.append(k.data(), v.data());
    }
    require(limited.spill_bytes() <= limited.spill_limit(), "spill limit respected");
    require(limited.spill_dropped() > 0, "old spilled rows dropped");
    require(limited.check().empty(), "limited check");
    refuses([&] { limited.fetch(0, kout.data(), vout.data()); });
    require(limited.is_resident(3), "newest resident");
}

void format_store_checks() {
    for (maya_kv_format f : {MAYA_KV_FP8, MAYA_KV_FP4, MAYA_KV_MLA_FP8, MAYA_KV_MLA_FP4, MAYA_KV_FP4_HADAMARD}) {
        config cfg{};
        cfg.n_kv_head = 1;
        cfg.head_dim = 64;
        cfg.format = f;
        cfg.ring_cells = 2;
        cfg.seed = 7;
        cfg.spill_enabled = true;
        Store store(cfg);
        std::vector<float> k(64), v(64), kout(64), vout(64);
        for (size_t i = 0; i < 64; ++i) {
            k[i] = std::sin(static_cast<float>(i) * 0.31f) * 1.5f;
            v[i] = std::cos(static_cast<float>(i) * 0.19f) * 1.25f;
        }
        store.append(k.data(), v.data());
        store.append(k.data(), v.data());
        store.fetch(1, kout.data(), vout.data());
        double err = 0, mag = 0;
        for (size_t i = 0; i < 64; ++i) {
            err += std::fabs(kout[i] - k[i]);
            mag += std::fabs(k[i]);
        }
        require(err / mag < 0.35, "format store accuracy");
        store.fetch(0, kout.data(), vout.data(), true);
        require(store.check().empty(), "format store check");
    }
    // Tight spill budget reload: reloading a spilled row whose target ring slot is occupied
    // must not invalidate the spill entry or underflow spill byte accounting.
    {
        config tight{};
        tight.n_kv_head = 2;
        tight.head_dim = 32;
        tight.format = MAYA_KV_F16;
        tight.ring_cells = 1;
        tight.spill_enabled = true;
        tight.spill_limit_bytes = 2 * maya_kv_row_bytes(MAYA_KV_F16, 64);
        Store s(tight);
        auto k0 = row(0, 64, 0.1f), v0 = row(0, 64, 0.2f);
        auto k1 = row(1, 64, 0.3f), v1 = row(1, 64, 0.4f);
        s.append(k0.data(), v0.data());
        s.append(k1.data(), v1.data());
        require(s.is_spilled(0) && s.is_resident(1) && s.spill_bytes() == tight.spill_limit_bytes, "tight spill setup");
        std::vector<float> rk(64), rv(64);
        s.fetch(0, rk.data(), rv.data(), true);
        require(s.is_resident(0) && s.is_spilled(1) && s.spill_bytes() == tight.spill_limit_bytes, "tight spill swap");
        require(s.check().empty(), "tight spill check");
    }
}

void ops_kv_checks() {
    const maya_ops_v1 * table = maya_core_cpu_ops();
    require(table && table->kv_step, "kv ops callback");
    std::vector<float> src = row(11, 32, 0.4f);
    std::vector<uint8_t> bytes(maya_kv_row_bytes(MAYA_KV_FP8, 32));
    maya_kv_step_desc d{};
    d.struct_size = sizeof d;
    d.layer = 1;
    d.op = 0;
    d.format = MAYA_KV_FP8;
    d.values = 32;
    d.src = src.data();
    d.bytes = bytes.data();
    d.bytes_cap = bytes.size();
    maya_step step{};
    step.struct_size = sizeof step;
    step.first = 0;
    step.end = 2;
    maya_block_desc block{};
    block.layer = 1;
    block.kind = MAYA_KV_STEP;
    require(table->kv_step(&step, &block, &d) == 0, "kv ops encode");
    std::vector<float> got(32);
    d.op = 1;
    d.encoded = bytes.data();
    d.encoded_len = bytes.size();
    d.dst = got.data();
    require(table->kv_step(&step, &block, &d) == 0, "kv ops decode");
    std::vector<float> want(32);
    require(maya_kv_decode_ref(MAYA_KV_FP8, 32, bytes.data(), want.data(), 0) == 0, "ref decode");
    require(std::memcmp(got.data(), want.data(), 32 * sizeof(float)) == 0, "ops equals ref");
    d.op = 2;
    d.src = src.data();
    std::vector<float> rot(32);
    d.dst = rot.data();
    require(table->kv_step(&step, &block, &d) == 0, "kv ops rotate");
    std::vector<float> rot_ref(32);
    require(maya_kv_hadamard_ref(32, src.data(), 0, 0, rot_ref.data()) == 0, "rotate ref");
    require(std::memcmp(rot.data(), rot_ref.data(), 32 * sizeof(float)) == 0, "ops rotate equals ref");
    d.op = 9;
    require(table->kv_step(&step, &block, &d) == -1, "unknown kv op refused");
    d.bytes_cap = 1;
    d.op = 0;
    require(table->kv_step(&step, &block, &d) == -1, "short kv buffer refused");
}
}  // namespace

int main() {
    try {
        codec_checks();
        ring_and_spill_checks();
        format_store_checks();
        ops_kv_checks();
        std::cout << "KV cache checks passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
