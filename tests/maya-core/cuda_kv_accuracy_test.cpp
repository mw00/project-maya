// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Standalone KV cache numerical accuracy, wrap/rewind/grow, MLA latent
// amplification, and live CUDA GpuStore verification across F32/F16/Q8/FP8/FP4
// and Hadamard-rotated FP4 formats.

#include "include/maya/kv_cache.h"
#include "q4_dev.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_kv_store.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_kv_accuracy FAIL: " + msg);
}

struct Rng {
    uint64_t s = 0x517cc1b727220a95ull;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
};

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size() && !a.empty(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_store_formats_and_rewind() {
    struct FormatCase {
        maya_kv_format fmt;
        const char *name;
        double min_cos;
    };
    const FormatCase cases[] = {
        {MAYA_KV_F32,          "F32",          0.9999999},
        {MAYA_KV_F16,          "F16",          0.99999},
        {MAYA_KV_Q8,           "Q8",           0.9998},
        {MAYA_KV_FP8,          "FP8",          0.995},
        {MAYA_KV_MLA_FP8,      "MLA_FP8",      0.995},
        {MAYA_KV_FP4,          "FP4",          0.95},
        {MAYA_KV_MLA_FP4,      "MLA_FP4",      0.95},
        {MAYA_KV_FP4_HADAMARD, "FP4_HADAMARD", 0.96},
    };

    const uint32_t n_kv_head = 4;
    const uint32_t head_dim  = 128;
    const uint32_t vals      = n_kv_head * head_dim;  // 512 (power of 2 for Hadamard)

    for (const auto &c : cases) {
        maya::kv::config cfg{};
        cfg.n_kv_head     = n_kv_head;
        cfg.head_dim      = head_dim;
        cfg.format        = c.fmt;
        cfg.ring_cells    = 8;
        cfg.seed          = 0x12345678u;
        cfg.spill_enabled = true;

        maya::kv::Store store(cfg);
        Rng rng(100 + static_cast<uint64_t>(c.fmt));

        std::vector<std::vector<float>> orig_k(20, std::vector<float>(vals));
        std::vector<std::vector<float>> orig_v(20, std::vector<float>(vals));
        for (size_t pos = 0; pos < 20; ++pos) {
            for (uint32_t i = 0; i < vals; ++i) {
                orig_k[pos][i] = rng.normal() * 0.5f;
                orig_v[pos][i] = rng.normal() * 0.5f;
            }
            store.append(orig_k[pos].data(), orig_v[pos].data());
        }
        require(store.tokens() == 20, std::string(c.name) + ": tokens() == 20");
        require(store.resident_count() == 8, std::string(c.name) + ": resident_count() == 8");
        require(store.evictions() == 12, std::string(c.name) + ": evictions() == 12");
        require(store.spill_entries() == 12, std::string(c.name) + ": spill_entries() == 12");
        require(store.check().empty(), std::string(c.name) + ": invariant check failed after wrap");

        // Verify numerical accuracy across both spilled (0..11) and resident (12..19) positions.
        std::vector<float> got_k(vals), got_v(vals);
        for (size_t pos = 0; pos < 20; ++pos) {
            store.fetch(pos, got_k.data(), got_v.data(), /*reload=*/false);
            const double ck = cosine_sim(orig_k[pos], got_k);
            const double cv = cosine_sim(orig_v[pos], got_v);
            require(ck >= c.min_cos && cv >= c.min_cos,
                    std::string(c.name) + ": low cosine at pos=" + std::to_string(pos));
            if (c.fmt == MAYA_KV_F32) {
                require(got_k == orig_k[pos] && got_v == orig_v[pos], "F32 must be bit-exact");
            }
        }

        // Reload a spilled row and verify identical bits vs direct spill decode.
        std::vector<float> pre_k(vals), pre_v(vals), rel_k(vals), rel_v(vals);
        store.fetch(2, pre_k.data(), pre_v.data(), /*reload=*/false);
        store.fetch(2, rel_k.data(), rel_v.data(), /*reload=*/true);
        require(pre_k == rel_k && pre_v == rel_v, std::string(c.name) + ": reload parity mismatch");
        require(store.is_resident(2), std::string(c.name) + ": pos 2 must be resident after reload");
        require(store.check().empty(), std::string(c.name) + ": invariant check after reload");

        // Rewind to pos 10 (discards 10..19 across both resident and spilled tiers).
        store.rewind(10);
        require(store.tokens() == 10, std::string(c.name) + ": tokens() == 10 after rewind");
        require(store.check().empty(), std::string(c.name) + ": invariant check after rewind(10)");

        // Out-of-range rewind must fail closed.
        bool threw = false;
        try {
            store.rewind(11);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw, std::string(c.name) + ": rewind past tokens() must throw");

        // Append after rewind and verify fetch at new pos 10.
        store.append(orig_k[10].data(), orig_v[10].data());
        require(store.tokens() == 11, std::string(c.name) + ": tokens() == 11 after re-append");
        store.fetch(10, got_k.data(), got_v.data(), false);
        require(cosine_sim(orig_k[10], got_k) >= c.min_cos, std::string(c.name) + ": re-append accuracy");
        require(store.check().empty(), std::string(c.name) + ": invariant check after re-append");

        // Rewind to 0 empties everything cleanly.
        store.rewind(0);
        require(store.tokens() == 0 && store.resident_count() == 0 && store.spill_entries() == 0 &&
                    store.spill_bytes() == 0,
                std::string(c.name) + ": rewind(0) must clear resident and spill");
        require(store.check().empty(), std::string(c.name) + ": invariant check after rewind(0)");
    }

    // Outlier resilience: when one massive outlier per 16-elem block crushes the
    // remaining 15 channels in plain NVFP4, Hadamard rotation spreads energy evenly
    // across all 512 elements and dramatically improves bulk-channel fidelity.
    {
        const uint32_t dim = 512;
        Rng rng(777);
        std::vector<float> spiky(dim);
        for (uint32_t i = 0; i < dim; ++i) spiky[i] = rng.normal() * 0.5f;
        for (uint32_t b = 0; b < dim; b += 16) spiky[b] = (b & 16) ? 18.0f : -18.0f;

        std::vector<uint8_t> enc_plain(maya_kv_row_bytes(MAYA_KV_FP4, dim));
        std::vector<uint8_t> enc_had(maya_kv_row_bytes(MAYA_KV_FP4_HADAMARD, dim));
        std::vector<float> dec_plain(dim), dec_had(dim);
        require(maya_kv_encode_ref(MAYA_KV_FP4, dim, spiky.data(), enc_plain.data(), 42u) == 0, "fp4 enc");
        require(maya_kv_decode_ref(MAYA_KV_FP4, dim, enc_plain.data(), dec_plain.data(), 42u) == 0, "fp4 dec");
        require(maya_kv_encode_ref(MAYA_KV_FP4_HADAMARD, dim, spiky.data(), enc_had.data(), 42u) == 0, "had enc");
        require(maya_kv_decode_ref(MAYA_KV_FP4_HADAMARD, dim, enc_had.data(), dec_had.data(), 42u) == 0, "had dec");
        std::vector<float> bulk_ref, bulk_plain, bulk_had;
        for (uint32_t i = 0; i < dim; ++i) {
            if (i % 16 != 0) {
                bulk_ref.push_back(spiky[i]);
                bulk_plain.push_back(dec_plain[i]);
                bulk_had.push_back(dec_had[i]);
            }
        }
        const double cos_plain_bulk = cosine_sim(bulk_ref, bulk_plain);
        const double cos_had_bulk   = cosine_sim(bulk_ref, bulk_had);
        require(cosine_sim(spiky, dec_had) >= 0.96, "FP4_HADAMARD full-vector cosine >= 0.96");
        require(cos_had_bulk > cos_plain_bulk,
                "FP4_HADAMARD must preserve non-outlier bulk channels better than plain FP4");
    }

    std::cout << "  PASS Store formats (F32/F16/Q8/FP8/FP4/MLA/Hadamard), wrap/spill/reload & rewind\n";
}

void test_mla_latent_amplification() {
    // Models hy4 MLA latent KV amplification: a low-rank latent vector c_kv (dim=512)
    // with high dynamic-range channels is quantized into the KV cache, then expanded by
    // an ill-conditioned kv_b projection (as observed on hy4 where f16 latent KV showed
    // cosine drift vs f32, motivating default f32 latent KV with --kv f16 opt-in).
    const uint32_t latent_dim = 512;
    const uint32_t out_dim    = 256;
    Rng rng(20261224ull);

    std::vector<float> latent(latent_dim);
    for (uint32_t i = 0; i < latent_dim; ++i) {
        // Large dynamic range spanning ~1e-3 .. 1e2 across channels (typical post-RMSNorm MLA latent)
        const float scale = (i < 16) ? 64.0f : ((i < 64) ? 1.0f : 0.002f);
        latent[i] = rng.normal() * scale;
    }

    // Up-projection kv_b heavily weights the fine-scale subspace so quantization error amplifies.
    std::vector<float> kv_b(static_cast<size_t>(out_dim) * latent_dim);
    for (uint32_t r = 0; r < out_dim; ++r) {
        for (uint32_t c = 0; c < latent_dim; ++c) {
            const float gain = (c < 16) ? 0.01f : ((c < 64) ? 0.5f : 250.0f);
            kv_b[static_cast<size_t>(r) * latent_dim + c] = rng.normal() * gain;
        }
    }

    auto project = [&](const std::vector<float> &lat) {
        std::vector<float> y(out_dim, 0.0f);
        for (uint32_t r = 0; r < out_dim; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0; c < latent_dim; ++c) {
                acc += static_cast<double>(kv_b[static_cast<size_t>(r) * latent_dim + c]) * lat[c];
            }
            y[r] = static_cast<float>(acc);
        }
        return y;
    };

    const auto ref_out = project(latent);

    auto roundtrip_cos = [&](maya_kv_format fmt) {
        std::vector<uint8_t> enc(maya_kv_row_bytes(fmt, latent_dim));
        std::vector<float> dec(latent_dim);
        require(maya_kv_encode_ref(fmt, latent_dim, latent.data(), enc.data(), 0u) == 0, "mla enc");
        require(maya_kv_decode_ref(fmt, latent_dim, enc.data(), dec.data(), 0u) == 0, "mla dec");
        return cosine_sim(ref_out, project(dec));
    };

    const double cos_f32 = roundtrip_cos(MAYA_KV_F32);
    const double cos_f16 = roundtrip_cos(MAYA_KV_F16);
    const double cos_fp8 = roundtrip_cos(MAYA_KV_MLA_FP8);

    require(cos_f32 >= 0.9999999, "MLA F32 latent must be exact");
    require(cos_f16 >= 0.999 && cos_f16 < cos_f32 + 1e-12, "MLA F16 latent sanity");
    require(cos_fp8 < cos_f16, "MLA FP8 should show stronger latent amplification error than F16");
    std::cout << "  PASS MLA latent amplification guard (cos_f32=" << cos_f32
              << ", cos_f16=" << cos_f16 << ", cos_mla_fp8=" << cos_fp8 << ")\n";
}

void test_gpu_store_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices    = {dev_idx};
    opt.repeatable = false;
    auto ops       = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);

    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    // parse_format policy checks.
    require(maya::kv::GpuStore::parse_format("", false) == MAYA_KV_F16, "auto non-repeatable -> F16");
    require(maya::kv::GpuStore::parse_format("", true) == MAYA_KV_F32, "auto repeatable -> F32");
    require(maya::kv::GpuStore::parse_format("f32", false) == MAYA_KV_F32, "explicit f32");
    require(maya::kv::GpuStore::parse_format("f16", true) == MAYA_KV_F16, "explicit f16");
    require(maya::kv::GpuStore::parse_format("fp8", false) == MAYA_KV_FP8, "explicit fp8");

    const maya_kv_format fmts[] = {MAYA_KV_F32, MAYA_KV_F16, MAYA_KV_FP8};
    const int32_t expected_codes[] = {0, 1, 2};
    const uint32_t row_elems = 512;

    std::atomic<int64_t> live_allocs{0};
    auto on_alloc = [&](uint64_t) { live_allocs.fetch_add(1); };
    auto on_free  = [&]() { live_allocs.fetch_sub(1); };

    for (size_t fi = 0; fi < 3; ++fi) {
        maya::kv::GpuStore gs;
        gs.configure(fmts[fi], row_elems, /*min_cap=*/64);
        require(gs.kernel_fmt_code() == expected_codes[fi], "kernel_fmt_code mismatch");
        require(gs.row_bytes() == maya::kv::GpuStore::elem_bytes_for(fmts[fi], row_elems), "row_bytes mismatch");

        // Initial allocation: 64 rows.
        require(gs.ensure_capacity(*ops, 0, launch, 40, 0, on_alloc, on_free), "initial alloc must return true");
        require(gs.capacity() == 64, "initial cap == 64");
        require(!gs.ensure_capacity(*ops, 0, launch, 64, 40, on_alloc, on_free), "within cap must not grow");

        // Populate 40 rows with deterministic encoded bytes.
        Rng rng(9000 + fi);
        const size_t rb = gs.row_bytes();
        std::vector<uint8_t> host_rows(40 * rb);
        std::vector<float> tmp(row_elems);
        for (size_t r = 0; r < 40; ++r) {
            for (uint32_t c = 0; c < row_elems; ++c) tmp[c] = rng.normal();
            require(maya::kv::GpuStore::encode_row_host(fmts[fi], row_elems, tmp.data(),
                                                        host_rows.data() + r * rb) == 0,
                    "encode_row_host");
        }
        ops->copy(launch, gs.raw_ptr(), host_rows.data(), host_rows.size());
        ops->sync(launch);

        // Grow 64 -> 128 -> 512 preserving first 40 rows across reallocations.
        require(gs.ensure_capacity(*ops, 0, launch, 100, 40, on_alloc, on_free), "grow to 128");
        require(gs.capacity() == 128, "cap == 128");
        require(gs.ensure_capacity(*ops, 0, launch, 300, 40, on_alloc, on_free), "grow to 512");
        require(gs.capacity() == 512, "cap == 512");

        std::vector<uint8_t> readback(40 * rb, 0xA5);
        ops->copy(launch, readback.data(), gs.raw_ptr(), readback.size());
        ops->sync(launch);
        require(readback == host_rows,
                std::string("GpuStore grow corrupted preserved rows for ") +
                    maya::kv::GpuStore::format_name(fmts[fi]));

        // clear() must zero the entire allocated buffer.
        gs.clear(*ops, launch);
        ops->copy(launch, readback.data(), gs.raw_ptr(), readback.size());
        ops->sync(launch);
        for (uint8_t b : readback) {
            require(b == 0, "GpuStore::clear() must zero all bytes");
        }

        gs.release(*ops, 0, on_free);
        require(gs.raw_ptr() == nullptr && gs.capacity() == 0 && gs.allocated_bytes() == 0, "release state");
    }

    require(live_allocs.load() == 0, "GpuStore leaked allocations");
    std::cout << "  PASS GpuStore CUDA F32/F16/FP8 grow/preserve/clear/release (leaks=0) on "
              << info.name << " (" << info.arch << ")\n";
}

}  // namespace

int main() {
    try {
        std::cout << "q4_test_kv_accuracy:\n";
        test_store_formats_and_rewind();
        test_mla_latent_amplification();

        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "  SKIP CUDA GpuStore checks (no CUDA backend)\n";
            return 0;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "  SKIP CUDA GpuStore checks (no CUDA device)\n";
            return 0;
        }
        std::vector<int> seen_cc;
        for (size_t d = 0; d < devs.size(); ++d) {
            const int cc = devs[d].cc;
            bool dup = false;
            for (int c : seen_cc) {
                if (c == cc) dup = true;
            }
            if (dup) continue;
            seen_cc.push_back(cc);
            test_gpu_store_on_device(gpu_ops, static_cast<int>(d));
        }
        std::cout << "q4_test_kv_accuracy: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
