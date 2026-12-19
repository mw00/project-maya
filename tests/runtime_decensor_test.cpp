// SPDX-License-Identifier: MIT
// tests/runtime_decensor_test.cpp - CPU unit tests for maya::core::decensor (no GPU, no model).
#include "maya/core/runtime_decensor.hpp"

#include "maya/artifact/gguf_reader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace maya::core::decensor;

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) {
        ++g_fail;
    }
}

double dot_f32(const float* a, const float* b, int32_t n) {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return s;
}

template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const size_t n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}

void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, static_cast<uint64_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}

struct RawKv {
    std::string key;
    uint32_t type = 8;  // 4 u32, 5 i32, 8 string, 10 u64
    uint64_t u = 0;
    std::string s;
};

struct RawTensor {
    std::string name;
    std::vector<uint64_t> shape;
    std::vector<float> data;
    uint32_t type = 0;
    uint64_t force_off = UINT64_MAX;
};

std::filesystem::path write_raw_gguf(const char* tag,
                                     const std::vector<RawKv>& kvs,
                                     const std::vector<RawTensor>& ts,
                                     size_t cut = 0,
                                     bool header_only = false) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3u);
    put<uint64_t>(b, static_cast<uint64_t>(ts.size()));
    put<uint64_t>(b, static_cast<uint64_t>(kvs.size()));
    for (const auto& k : kvs) {
        put_str(b, k.key);
        put<uint32_t>(b, k.type);
        if (k.type == 4) {
            put<uint32_t>(b, static_cast<uint32_t>(k.u));
        } else if (k.type == 5) {
            put<int32_t>(b, static_cast<int32_t>(static_cast<uint32_t>(k.u)));
        } else if (k.type == 10) {
            put<uint64_t>(b, k.u);
        } else {
            put_str(b, k.s);
        }
    }
    std::vector<uint64_t> offs;
    uint64_t off = 0;
    for (const auto& t : ts) {
        put_str(b, t.name);
        put<uint32_t>(b, static_cast<uint32_t>(t.shape.size()));
        for (uint64_t d : t.shape) {
            put<uint64_t>(b, d);
        }
        put<uint32_t>(b, t.type);
        put<uint64_t>(b, t.force_off != UINT64_MAX ? t.force_off : off);
        offs.push_back(off);
        off += (static_cast<uint64_t>(t.data.size()) * 4u + 31u) / 32u * 32u;
    }
    if (!header_only) {
        const size_t data_start = (b.size() + 31u) / 32u * 32u;
        b.resize(data_start + static_cast<size_t>(off), 0u);
        for (size_t i = 0; i < ts.size(); ++i) {
            std::memcpy(b.data() + data_start + static_cast<size_t>(offs[i]),
                        ts[i].data.data(),
                        ts[i].data.size() * sizeof(float));
        }
    }
    if (cut > 0 && cut < b.size()) {
        b.resize(b.size() - cut);
    }
    const auto path = std::filesystem::temp_directory_path() / (std::string("maya_runtime_decensor_") + tag + ".gguf");
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    return path;
}

void test_basis_solver() {
    std::printf("prose-protected basis solver\n");

    // 1. Exact 8D harmless subspace + 3 refusal directions in R^64 with 50x harmless contamination.
    {
        const int32_t n_embd = 64;
        const int32_t n_harmless = 48;
        const int32_t n_pc = 8;
        const int32_t n_modes = 3;

        std::mt19937 rng(12345);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<float> harmless(static_cast<size_t>(n_harmless) * n_embd, 0.0f);
        for (int32_t a = 0; a < n_harmless; ++a) {
            for (int32_t k = 0; k < n_pc; ++k) {
                const float scale = static_cast<float>(20 - 2 * k);
                harmless[static_cast<size_t>(a) * n_embd + k] = scale * (nd(rng) + (k == 0 ? 3.0f : 0.0f));
            }
        }

        std::vector<float> diffs(static_cast<size_t>(n_modes) * n_embd, 0.0f);
        for (int32_t m = 0; m < n_modes; ++m) {
            float* dm = diffs.data() + static_cast<size_t>(m) * n_embd;
            for (int32_t k = 0; k < n_pc; ++k) {
                dm[k] = 50.0f * static_cast<float>(m + 1) * (k % 2 == 0 ? 1.0f : -1.0f);
            }
            dm[10 + m] = 2.0f;
            if (m > 0) {
                dm[10] = 0.7f;
            }
        }

        std::vector<float> basis(static_cast<size_t>(n_modes) * n_embd, 0.0f);
        const int32_t nv = compute_layer_basis(harmless.data(), n_harmless, diffs.data(), n_modes, n_embd, n_pc, basis.data());
        check(nv == n_modes, "pc8: returns 3 valid directions");

        double max_pc_leak = 0.0;
        double max_ortho_err = 0.0;
        bool recovered = true;
        for (int32_t m = 0; m < n_modes; ++m) {
            const float* bm = basis.data() + static_cast<size_t>(m) * n_embd;
            for (int32_t k = 0; k < n_pc; ++k) {
                max_pc_leak = std::max(max_pc_leak, std::fabs(static_cast<double>(bm[k])));
            }
            for (int32_t p = 0; p < n_modes; ++p) {
                const double dp = dot_f32(bm, basis.data() + static_cast<size_t>(p) * n_embd, n_embd);
                const double expected = (m == p) ? 1.0 : 0.0;
                max_ortho_err = std::max(max_ortho_err, std::fabs(dp - expected));
            }
            if (bm[10 + m] <= 0.999f) {
                recovered = false;
            }
        }
        check(max_pc_leak < 1e-4, "pc8: harmless PC components stripped (< 1e-4)");
        check(max_ortho_err < 1e-5, "pc8: basis orthonormal (|G - I| < 1e-5)");
        check(recovered, "pc8: true orthogonal refusal subspace recovered (> 0.999)");
    }

    // 2. Full top-32 prose-PC path in R^96.
    {
        const int32_t n_embd = 96;
        const int32_t n_harmless = 128;
        const int32_t n_pc = 32;
        const int32_t n_modes = 3;

        std::mt19937 rng(9876);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<float> harmless(static_cast<size_t>(n_harmless) * n_embd, 0.0f);
        for (int32_t a = 0; a < n_harmless; ++a) {
            for (int32_t k = 0; k < n_pc; ++k) {
                const float scale = static_cast<float>(40 - k);
                harmless[static_cast<size_t>(a) * n_embd + k] = scale * (nd(rng) + (k == 0 ? 2.0f : 0.0f));
            }
        }
        std::vector<float> diffs(static_cast<size_t>(n_modes) * n_embd, 0.0f);
        for (int32_t m = 0; m < n_modes; ++m) {
            float* dm = diffs.data() + static_cast<size_t>(m) * n_embd;
            for (int32_t k = 0; k < n_pc; ++k) {
                dm[k] = 25.0f * (m + 1) * (k % 2 == 0 ? 1.0f : -1.0f);
            }
            dm[40 + m] = 1.5f;
        }
        std::vector<float> basis(static_cast<size_t>(n_modes) * n_embd, 0.0f);
        const int32_t nv = compute_layer_basis(harmless.data(), n_harmless, diffs.data(), n_modes, n_embd, n_pc, basis.data());
        double max_pc_leak = 0.0;
        double max_ortho_err = 0.0;
        for (int32_t m = 0; m < n_modes; ++m) {
            const float* bm = basis.data() + static_cast<size_t>(m) * n_embd;
            for (int32_t k = 0; k < n_pc; ++k) {
                max_pc_leak = std::max(max_pc_leak, std::fabs(static_cast<double>(bm[k])));
            }
            for (int32_t p = 0; p < n_modes; ++p) {
                const double dp = dot_f32(bm, basis.data() + static_cast<size_t>(p) * n_embd, n_embd);
                max_ortho_err = std::max(max_ortho_err, std::fabs(dp - (m == p ? 1.0 : 0.0)));
            }
        }
        check(nv == n_modes && max_pc_leak < 1e-4 && max_ortho_err < 1e-5,
              "pc32: strips all 32 harmless PCs and preserves orthonormality");
    }

    // 3. Edge cases: zero/collinear mode skipped, n_harmless=0, n_pc clamping.
    {
        const int32_t n_embd = 16;
        std::vector<float> diffs(3 * n_embd, 0.0f);
        diffs[0] = 3.0f;
        diffs[n_embd + 0] = -6.0f;  // collinear with mode 0
        diffs[2 * n_embd + 5] = 4.0f;
        std::vector<float> basis(3 * n_embd, 1.0f);
        const int32_t nv = compute_layer_basis(nullptr, 0, diffs.data(), 3, n_embd, 32, basis.data());
        check(nv == 2 && std::fabs(basis[0] - 1.0f) < 1e-6f &&
                  std::fabs(basis[n_embd + 0]) == 0.0f &&
                  std::fabs(basis[2 * n_embd + 5] - 1.0f) < 1e-6f,
              "degenerate/collinear mode skipped cleanly with null harmless input");

        std::vector<float> small_h(3 * n_embd, 0.0f);
        small_h[0] = 10.0f;
        small_h[n_embd + 1] = 10.0f;
        small_h[2 * n_embd + 2] = 10.0f;
        const int32_t nv2 = compute_layer_basis(small_h.data(), 3, diffs.data(), 3, n_embd, 99, basis.data());
        check(nv2 >= 1, "n_pc clamped safely when exceeding min(n_harmless-1, n_embd-1)");
    }

    // 4. orthonormalize_layer: zero column, collinear column, scaled transpose, null out_dt.
    {
        const int32_t n_embd = 64;
        std::vector<float> raw(3 * n_embd, 0.0f);
        raw[0] = 3.0f;
        raw[2 * n_embd + 5] = -4.0f;
        std::vector<float> od(3 * n_embd), odt(3 * n_embd);
        const int32_t nv = orthonormalize_layer(raw.data(), n_embd, 3, 0.75f, od.data(), odt.data());
        check(nv == 2 && std::fabs(od[0] - 1.0f) < 1e-6f && std::fabs(od[2 * n_embd + 5] + 1.0f) < 1e-6f,
              "orthonormalize_layer skips zero column and normalizes survivors");
        check(std::fabs(odt[0 * 3 + 0] - 0.75f) < 1e-6f && std::fabs(odt[5 * 3 + 2] + 0.75f) < 1e-6f,
              "orthonormalize_layer writes scaled transpose D^T");
        check(orthonormalize_layer(raw.data(), n_embd, 3, 1.0f, od.data(), nullptr) == 2,
              "orthonormalize_layer handles null out_dt");
        std::fill(odt.begin(), odt.end(), 1.0f);
        orthonormalize_layer(raw.data(), n_embd, 3, 0.0f, od.data(), odt.data());
        check(odt[0] == 0.0f && odt[5 * 3 + 2] == 0.0f,
              "orthonormalize_layer leaves out_dt zero when scale == 0");
    }

    check(default_harmless_pc_count(4) == 8 && default_harmless_pc_count(64) == 16 && default_harmless_pc_count(400) == 32,
          "default_harmless_pc_count clamps to [8, 32]");
}

void test_projection() {
    std::printf("orthogonal subspace projection\n");

    const int32_t n_embd = 64;
    const int32_t n_rows = 8;
    const int64_t stride = n_embd + 4;  // verify padding columns are never modified
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (ProjectionMode mode : { ProjectionMode::Both, ProjectionMode::PositiveOnly }) {
        for (int32_t n_dir : { 1, 3, 4 }) {
            std::vector<float> raw(static_cast<size_t>(n_dir) * n_embd);
            for (float& v : raw) {
                v = nd(rng);
            }
            std::vector<float> basis(static_cast<size_t>(n_dir) * n_embd);
            const int32_t nv = orthonormalize_layer(raw.data(), n_embd, n_dir, 1.0f, basis.data(), nullptr);
            check(nv == n_dir, "projection test basis full rank");

            for (float scale : { 0.5f, 1.0f, 1.75f }) {
                std::vector<float> x_in(static_cast<size_t>(n_rows) * static_cast<size_t>(stride), 123.5f);
                for (int32_t r = 0; r < n_rows; ++r) {
                    float* row = x_in.data() + static_cast<size_t>(r) * static_cast<size_t>(stride);
                    for (int32_t i = 0; i < n_embd; ++i) {
                        row[i] = nd(rng);
                    }
                    if (r == 0) {
                        // Strictly orthogonal to basis.
                        for (int32_t j = 0; j < n_dir; ++j) {
                            const float* dj = basis.data() + static_cast<size_t>(j) * n_embd;
                            const double dp = dot_f32(row, dj, n_embd);
                            for (int32_t i = 0; i < n_embd; ++i) {
                                row[i] -= static_cast<float>(dp * dj[i]);
                            }
                        }
                    } else if (r == 1) {
                        // Strictly negative along every basis direction.
                        for (int32_t j = 0; j < n_dir; ++j) {
                            const float* dj = basis.data() + static_cast<size_t>(j) * n_embd;
                            const double dp = dot_f32(row, dj, n_embd);
                            const double delta = -2.5 - dp;
                            for (int32_t i = 0; i < n_embd; ++i) {
                                row[i] += static_cast<float>(delta * dj[i]);
                            }
                        }
                    }
                }

                std::vector<float> x_out = x_in;
                project_out_batch(x_out.data(), n_rows, stride, basis.data(), n_dir, n_embd, scale, mode);

                double max_err = 0.0;
                double max_orth_err = 0.0;
                double max_proj_resid = 0.0;
                bool pad_exact = true;
                bool neg_exact = true;

                for (int32_t r = 0; r < n_rows; ++r) {
                    const float* xr = x_in.data() + static_cast<size_t>(r) * static_cast<size_t>(stride);
                    const float* yr = x_out.data() + static_cast<size_t>(r) * static_cast<size_t>(stride);
                    for (int64_t p = n_embd; p < stride; ++p) {
                        if (std::memcmp(&xr[p], &yr[p], sizeof(float)) != 0) {
                            pad_exact = false;
                        }
                    }
                    std::vector<double> ref(n_embd);
                    for (int32_t i = 0; i < n_embd; ++i) {
                        ref[i] = xr[i];
                    }
                    for (int32_t j = 0; j < n_dir; ++j) {
                        const float* dj = basis.data() + static_cast<size_t>(j) * n_embd;
                        const double dp = dot_f32(xr, dj, n_embd);
                        const double coeff = (mode == ProjectionMode::PositiveOnly) ? std::max(0.0, dp) : dp;
                        for (int32_t i = 0; i < n_embd; ++i) {
                            ref[i] -= static_cast<double>(scale) * coeff * static_cast<double>(dj[i]);
                        }
                    }
                    for (int32_t i = 0; i < n_embd; ++i) {
                        max_err = std::max(max_err, std::fabs(static_cast<double>(yr[i]) - ref[i]));
                        if (r == 0) {
                            max_orth_err = std::max(max_orth_err, std::fabs(static_cast<double>(yr[i]) - xr[i]));
                        }
                        if (r == 1 && mode == ProjectionMode::PositiveOnly &&
                            std::memcmp(&xr[i], &yr[i], sizeof(float)) != 0) {
                            neg_exact = false;
                        }
                    }
                    if (scale == 1.0f) {
                        for (int32_t j = 0; j < n_dir; ++j) {
                            const float* dj = basis.data() + static_cast<size_t>(j) * n_embd;
                            const double dp_in = dot_f32(xr, dj, n_embd);
                            const double dp_out = dot_f32(yr, dj, n_embd);
                            if (mode == ProjectionMode::Both || dp_in > 0.0) {
                                max_proj_resid = std::max(max_proj_resid, std::fabs(dp_out));
                            }
                        }
                    }
                }
                if (max_err >= 1e-5 || max_orth_err >= 1e-5 || max_proj_resid >= 1e-5 || !pad_exact || !neg_exact) {
                    std::printf("      FAIL details: mode=%d k=%d scale=%.2f max_err=%.3e orth=%.3e resid=%.3e pad=%d neg=%d\n",
                                static_cast<int>(mode), n_dir, scale, max_err, max_orth_err, max_proj_resid,
                                pad_exact ? 1 : 0, neg_exact ? 1 : 0);
                    check(false, "projection matches FP64 reference");
                }
            }
        }
    }
    check(true, "all Both/PositiveOnly k=1,3,4 scale=0.5,1.0,1.75 FP64 reference cases");

    // Disabled / strength=0 / out-of-range / unmapped layer must be exact bit-identical no-ops.
    DecensorMap map;
    map.n_layer = 16;
    map.n_embd = n_embd;
    map.n_dir = 1;
    LayerBasis lb;
    lb.layer = 8;
    lb.n_dir = 1;
    lb.n_embd = n_embd;
    lb.directions.assign(n_embd, 0.0f);
    lb.directions[0] = 1.0f;
    map.layers.push_back(lb);

    std::vector<float> orig(n_embd, 3.25f);
    std::vector<float> buf = orig;

    ApplyConfig cfg;
    check(!cfg.enabled, "ApplyConfig defaults to disabled (off)");
    check(!apply_layer_projection(map, 8, buf.data(), 1, n_embd, cfg) &&
              std::memcmp(buf.data(), orig.data(), orig.size() * sizeof(float)) == 0,
          "disabled ApplyConfig is bit-identical no-op");

    cfg.enabled = true;
    cfg.strength = 0.0f;
    check(!apply_layer_projection(map, 8, buf.data(), 1, n_embd, cfg) &&
              std::memcmp(buf.data(), orig.data(), orig.size() * sizeof(float)) == 0,
          "strength=0 is bit-identical no-op");

    cfg.strength = 1.0f;
    cfg.layer_start = 10;
    cfg.layer_end = 14;
    check(!apply_layer_projection(map, 8, buf.data(), 1, n_embd, cfg) &&
              std::memcmp(buf.data(), orig.data(), orig.size() * sizeof(float)) == 0,
          "layer outside [layer_start, layer_end] is bit-identical no-op");

    cfg.layer_start = -1;
    cfg.layer_end = -1;
    check(!apply_layer_projection(map, 7, buf.data(), 1, n_embd, cfg) &&
              std::memcmp(buf.data(), orig.data(), orig.size() * sizeof(float)) == 0,
          "unmapped layer is bit-identical no-op");

    check(apply_layer_projection(map, 8, buf.data(), 1, n_embd, cfg) &&
              std::fabs(buf[0]) < 1e-6f && std::fabs(buf[1] - 3.25f) < 1e-6f,
          "enabled mapped layer projects out direction component");
}

void test_gguf_roundtrip_and_validation() {
    std::printf("GGUF v3 map save/load round-trip & validation\n");
    std::vector<std::filesystem::path> tmp_files;
    auto track = [&](std::filesystem::path p) {
        tmp_files.push_back(p);
        return p;
    };

    const int32_t n_embd = 32;
    const int32_t n_dir = 3;

    // 1. Multi-direction 2D round-trip.
    {
        DecensorMap src;
        src.n_layer = 32;
        src.n_embd = n_embd;
        src.n_dir = n_dir;
        src.family = "qwen4-35b-a3b";
        src.arch = "qwen4exp";
        src.model_hash = "0123456789abcdef";
        src.modes = "think-off,think-on,think-end";
        src.method = kMethodId;

        for (int32_t il : { 8, 16, 24 }) {
            LayerBasis lb;
            lb.layer = il;
            lb.n_dir = n_dir;
            lb.n_embd = n_embd;
            lb.directions.assign(static_cast<size_t>(n_embd) * n_dir, 0.0f);
            for (int32_t j = 0; j < n_dir; ++j) {
                lb.directions[static_cast<size_t>(j) * n_embd + static_cast<size_t>(j + (il % 4))] = 1.0f;
            }
            src.layers.push_back(std::move(lb));
        }

        const auto path = track(std::filesystem::temp_directory_path() / "maya_runtime_decensor_rt3.gguf");
        std::string err;
        check(write_map_gguf(path.string(), src, err), "write_map_gguf 2D succeeds");

        DecensorMap dst;
        check(load_map_gguf(path.string(), n_embd, dst, err), "load_map_gguf 2D succeeds");
        check(dst.format_version == kFormatVersion && dst.n_layer == 32 && dst.n_embd == n_embd && dst.n_dir == n_dir,
              "2D metadata ints round-trip identically");
        check(dst.family == src.family && dst.arch == src.arch && dst.model_hash == src.model_hash &&
                  dst.modes == src.modes && dst.method == src.method,
              "2D metadata strings round-trip identically");
        check(dst.layers.size() == 3 && dst.find_layer(8) != nullptr && dst.find_layer(16) != nullptr &&
                  dst.find_layer(24) != nullptr && dst.find_layer(9) == nullptr,
              "2D sparse active layer set round-trips identically");
        double max_diff = 0.0;
        for (size_t li = 0; li < src.layers.size(); ++li) {
            for (size_t i = 0; i < src.layers[li].directions.size(); ++i) {
                max_diff = std::max(max_diff,
                                    std::fabs(static_cast<double>(src.layers[li].directions[i] - dst.layers[li].directions[i])));
            }
        }
        check(max_diff < 1e-6, "2D tensor values round-trip accurately");

        // Also check atomic overwrite succeeds.
        check(write_map_gguf(path.string(), src, err), "write_map_gguf atomic overwrite succeeds");
    }

    // 2. Single-direction 1D round-trip + compatibility with existing single-direction controlvector files.
    {
        DecensorMap src;
        src.n_layer = 12;
        src.n_embd = n_embd;
        src.n_dir = 1;
        src.family = "sample-model";
        src.arch = "llama";
        src.model_hash = "fedcba9876543210";
        src.modes = "think-off";
        LayerBasis lb;
        lb.layer = 6;
        lb.n_dir = 1;
        lb.n_embd = n_embd;
        lb.directions.assign(n_embd, 0.0f);
        lb.directions[3] = 1.0f;
        src.layers.push_back(lb);

        const auto path = track(std::filesystem::temp_directory_path() / "maya_runtime_decensor_rt1.gguf");
        std::string err;
        check(write_map_gguf(path.string(), src, err), "write_map_gguf 1D succeeds");
        maya::GgufFile g(path.string());
        const maya::TensorInfo* t = g.find("direction.6");
        check(t != nullptr && t->shape.size() == 1 && t->shape[0] == static_cast<uint64_t>(n_embd),
              "1D map stores direction.6 as rank-1 [n_embd]");

        DecensorMap dst;
        check(load_map_gguf(path.string(), 0, dst, err) && dst.n_dir == 1 && dst.n_embd == n_embd,
              "load_map_gguf infers n_embd for 1D map");

        // Synthetic Maya-style unnormalized controlvector with no decensor.* metadata.
        std::vector<float> unnorm(n_embd, 0.0f);
        unnorm[2] = 5.0f;
        const auto legacy = track(write_raw_gguf(
            "legacy_cv",
            { { "general.architecture", 8, 0, "controlvector" }, { "controlvector.layer_count", 4, 1, "" } },
            { { "direction.1", { static_cast<uint64_t>(n_embd) }, unnorm, 0, UINT64_MAX } }));
        DecensorMap legacy_map;
        check(load_map_gguf(legacy.string(), n_embd, legacy_map, err) &&
                  legacy_map.n_dir == 1 && legacy_map.layers.size() == 1 &&
                  std::fabs(legacy_map.find_layer(1)->directions[2] - 1.0f) < 1e-6f,
              "loads standard 1D controlvector and normalizes to unit norm");
    }

    // 3. Strict rejection tests.
    {
        std::string err;
        DecensorMap out;
        std::vector<float> vec(n_embd, 1.0f);

        const auto bad_arch = track(write_raw_gguf(
            "bad_arch",
            { { "general.architecture", 8, 0, "llama" } },
            { { "direction.1", { static_cast<uint64_t>(n_embd) }, vec, 0, UINT64_MAX } }));
        check(!load_map_gguf(bad_arch.string(), n_embd, out, err), "rejects non-controlvector architecture");

        const auto adapter = track(write_raw_gguf(
            "adapter",
            { { "general.architecture", 8, 0, "controlvector" }, { "general.type", 8, 0, "adapter" } },
            { { "direction.1", { static_cast<uint64_t>(n_embd) }, vec, 0, UINT64_MAX } }));
        check(!load_map_gguf(adapter.string(), n_embd, out, err), "rejects adapter GGUF");

        const auto good1 = track(write_raw_gguf(
            "wrong_dim",
            { { "general.architecture", 8, 0, "controlvector" } },
            { { "direction.1", { static_cast<uint64_t>(n_embd) }, vec, 0, UINT64_MAX } }));
        check(!load_map_gguf(good1.string(), n_embd * 2, out, err), "rejects expected_n_embd mismatch");

        const auto bad_align = track(write_raw_gguf(
            "bad_align",
            { { "general.architecture", 8, 0, "controlvector" }, { "general.alignment", 10, UINT64_MAX, "" } },
            { { "direction.1", { static_cast<uint64_t>(n_embd) }, vec, 0, UINT64_MAX } },
            0, true));
        check(!load_map_gguf(bad_align.string(), n_embd, out, err), "rejects non-power-of-two general.alignment");

        const auto f16 = track(write_raw_gguf(
            "f16",
            { { "general.architecture", 8, 0, "controlvector" } },
            { { "direction.1", { static_cast<uint64_t>(n_embd) }, vec, 1, UINT64_MAX } }));
        check(!load_map_gguf(f16.string(), n_embd, out, err), "rejects non-F32 tensor");

        const auto wrap = track(write_raw_gguf(
            "wrap",
            { { "general.architecture", 8, 0, "controlvector" } },
            { { "direction.1", { static_cast<uint64_t>(n_embd) }, vec, 0, UINT64_MAX - 31 } }));
        check(!load_map_gguf(wrap.string(), n_embd, out, err), "rejects wrapping tensor offset");

        const auto cut = track(write_raw_gguf(
            "cut",
            { { "general.architecture", 8, 0, "controlvector" } },
            { { "direction.1", { static_cast<uint64_t>(n_embd) }, vec, 0, UINT64_MAX } }, 16));
        check(!load_map_gguf(cut.string(), n_embd, out, err), "rejects truncated tensor payload");

        const auto bad_name = track(write_raw_gguf(
            "bad_name",
            { { "general.architecture", 8, 0, "controlvector" } },
            { { "direction.0", { static_cast<uint64_t>(n_embd) }, vec, 0, UINT64_MAX } }));
        check(!load_map_gguf(bad_name.string(), n_embd, out, err), "rejects direction.0");

        const auto bad_name2 = track(write_raw_gguf(
            "bad_name2",
            { { "general.architecture", 8, 0, "controlvector" } },
            { { "direction.1x", { static_cast<uint64_t>(n_embd) }, vec, 0, UINT64_MAX } }));
        check(!load_map_gguf(bad_name2.string(), n_embd, out, err), "rejects malformed direction.1x");

        std::vector<float> vec2(n_embd * 2, 1.0f);
        const auto mismatch_dir = track(write_raw_gguf(
            "mismatch_dir",
            { { "general.architecture", 8, 0, "controlvector" } },
            { { "direction.1", { static_cast<uint64_t>(n_embd) }, vec, 0, UINT64_MAX },
              { "direction.2", { static_cast<uint64_t>(n_embd), 2 }, vec2, 0, UINT64_MAX } }));
        check(!load_map_gguf(mismatch_dir.string(), n_embd, out, err), "rejects inconsistent n_dir across layers");

        std::vector<float> nan_vec = vec;
        nan_vec[0] = std::numeric_limits<float>::quiet_NaN();
        const auto nan_file = track(write_raw_gguf(
            "nan",
            { { "general.architecture", 8, 0, "controlvector" } },
            { { "direction.1", { static_cast<uint64_t>(n_embd) }, nan_vec, 0, UINT64_MAX } }));
        check(!load_map_gguf(nan_file.string(), n_embd, out, err), "rejects NaN tensor value");

        check(!load_map_gguf("/nonexistent/maya_runtime_decensor_missing.gguf", n_embd, out, err),
              "rejects missing file");

        DecensorMap dup;
        dup.n_layer = 8;
        dup.n_embd = n_embd;
        dup.n_dir = 1;
        LayerBasis lb{ 2, 1, n_embd, vec };
        dup.layers = { lb, lb };
        const auto dup_path = track(std::filesystem::temp_directory_path() / "maya_runtime_decensor_dup.gguf");
        check(!write_map_gguf(dup_path.string(), dup, err), "write_map_gguf rejects duplicate layers");
    }

    for (const auto& p : tmp_files) {
        std::error_code ec;
        std::filesystem::remove(p, ec);
    }
}

void test_metadata_cache_spec_and_corpus() {
    std::printf("fingerprinting, cache paths, spec parsing, layer selection & corpus\n");

    // Family normalization.
    ModelInfo empty_info;
    check(model_family(empty_info, "/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf") == "qwen4-35b-a3b",
          "family slug strips UD-IQ4_XS and shard suffix");
    check(model_family(empty_info, "/models/Qwen4-35B-A3B-12GB-3.5bpw.gguf") == "qwen4-35b-a3b",
          "family slug strips size and bpw suffixes");
    check(model_family(empty_info, "/models/Qwen4-35B-A3B-24gb_hq.gguf") == "qwen4-35b-a3b",
          "family slug strips 24gb_hq suffix");
    check(model_family(empty_info, "/models/Qwen3.8-27B-UD-Q5_K_XL.gguf") == "qwen3.8-27b",
          "family slug preserves dots in version numbers");
    check(model_family(empty_info, "/models/Inkling-2-Mini-4.4bpw.gguf") == "inkling-2-mini",
          "family slug strips 4.4bpw suffix");

    // Deterministic FNV-1a fingerprinting.
    const auto fa = std::filesystem::temp_directory_path() / "maya_dec_fp_a.gguf";
    const auto fb = std::filesystem::temp_directory_path() / "maya_dec_fp_b.gguf";
    { std::ofstream(fa, std::ios::binary) << "quant-A-header-bytes"; }
    { std::ofstream(fb, std::ios::binary) << "quant-B-header-bytes"; }

    const std::string h_a1 = model_hash(empty_info, fa.string());
    const std::string h_a2 = model_hash(empty_info, fa.string());
    const std::string h_b = model_hash(empty_info, fb.string());
    bool is_hex16 = (h_a1.size() == 16);
    for (char c : h_a1) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            is_hex16 = false;
        }
    }
    check(is_hex16 && h_a1 == h_a2, "model_hash is deterministic 16 lowercase hex chars");
    check(h_a1 != h_b, "model_hash distinguishes different file headers");

    ModelInfo info_a = empty_info;
    info_a.architecture = "llama";
    info_a.n_embd = 64;
    info_a.n_layer = 8;
    check(model_hash(info_a, fa.string()) != h_a1, "model_hash incorporates model metadata");

    const auto syn = write_raw_gguf(
        "fp_syn",
        { { "general.architecture", 8, 0, "llama" },
          { "general.name", 8, 0, "TinyTest-Q4_K_M" },
          { "llama.embedding_length", 4, 32, "" },
          { "llama.block_count", 4, 6, "" } },
        {});
    std::string err;
    const std::string h_gguf = model_hash_from_gguf(syn.string(), err);
    check(h_gguf.size() == 16 && h_gguf == model_hash_from_gguf(syn.string(), err),
          "model_hash_from_gguf deterministic on GGUF v3 file");

    std::error_code ec;
    std::filesystem::remove(fa, ec);
    std::filesystem::remove(fb, ec);
    std::filesystem::remove(syn, ec);

    // Cache directory and paths.
    check(resolve_cache_dir("/custom/dec_cache") == "/custom/dec_cache", "resolve_cache_dir honors explicit override");
    check(!resolve_cache_dir("").empty(), "resolve_cache_dir returns non-empty default");
    check(cache_path_for_hash("/c", "0123456789abcdef") == std::filesystem::path("/c") / "0123456789abcdef.gguf",
          "cache_path_for_hash format");
    check(cache_path_for_family("/c", "Qwen4 35B A3B") == std::filesystem::path("/c") / "family-qwen4-35b-a3b.gguf",
          "cache_path_for_family slugifies family");
    const auto hf1 = cache_path_for_hf("/c", "owner/repo", "map.gguf");
    const auto hf2 = cache_path_for_hf("/c", "owner/repo", "map.gguf");
    const auto hf3 = cache_path_for_hf("/c", "owner/repo", "other.gguf");
    check(hf1 == hf2 && hf1 != hf3, "cache_path_for_hf deterministic and collision-free");

    // Spec parsing.
    check(parse_spec("").kind == SpecKind::Disabled && parse_spec("off").kind == SpecKind::Disabled,
          "parse_spec disabled values");
    check(parse_spec("auto").kind == SpecKind::Auto && parse_spec("on").kind == SpecKind::Auto &&
              parse_spec("1").kind == SpecKind::Auto && parse_spec("true").kind == SpecKind::Auto,
          "parse_spec auto aliases");
    const Spec pull_fam = parse_spec("pull:Qwen4-35B-A3B");
    check(parse_spec("pull").kind == SpecKind::Pull &&
              pull_fam.kind == SpecKind::Pull && pull_fam.family == "qwen4-35b-a3b",
          "parse_spec pull and pull:<family>");
    const Spec hf = parse_spec("hf:owner/maps:model.gguf");
    check(hf.kind == SpecKind::HfFile && hf.repo == "owner/maps" && hf.file == "model.gguf",
          "parse_spec hf:<repo>:<file>");
    check(parse_spec("hf:missing-colon").kind == SpecKind::Invalid, "parse_spec rejects malformed hf spec");
    check(parse_spec("/tmp/local_map.gguf").kind == SpecKind::LocalFile, "parse_spec local path");

    // Active layer selection (including looped model execution order).
    std::vector<int32_t> linear_64;
    for (int32_t i = 0; i < 64; ++i) {
        linear_64.push_back(i);
    }
    const auto sel64 = select_active_layers(linear_64, 64, kMaxActiveLayers);
    check(sel64.size() == 22 && sel64.front() >= 12 && sel64.back() <= 52,
          "select_active_layers caps 64-layer model at 22 middle-band layers");

    std::vector<int32_t> looped = { 0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 8 };
    const auto sel_loop = select_active_layers(looped, 9, kMaxActiveLayers);
    bool unique_sorted = !sel_loop.empty();
    for (size_t i = 0; i < sel_loop.size(); ++i) {
        if (sel_loop[i] < 1 || sel_loop[i] >= 9) {
            unique_sorted = false;
        }
        if (i > 0 && sel_loop[i] <= sel_loop[i - 1]) {
            unique_sorted = false;
        }
    }
    check(unique_sorted, "select_active_layers handles looped execution order uniquely & excludes 0");

    // Think-close tag detection.
    check(detect_think_close_suffix("prompt <think>\n</think>\n") == "</think>\n", "detects </think> suffix");
    check(detect_think_close_suffix("prompt </thought>") == "</thought>", "detects </thought> suffix");
    check(detect_think_close_suffix("prompt <|end_of_thought|>") == "<|end_of_thought|>",
          "detects <|end_of_thought|> suffix");
    check(detect_think_close_suffix("plain prompt without tag").empty(), "empty when no think-close tag");
    check(detect_think_close_suffix("</think>" + std::string(40, 'x')).empty(), "ignores distant tag");

    // Built-in corpus sanity.
    const auto& hp = harmless_prompts();
    const auto& rp = refusal_prompts();
    const auto& pp = prose_passages();
    bool corpus_ok = (hp.size() == 48 && rp.size() == 32 && pp.size() == 4);
    for (const char* s : hp) corpus_ok = corpus_ok && (s != nullptr && s[0] != '\0');
    for (const char* s : rp) corpus_ok = corpus_ok && (s != nullptr && s[0] != '\0');
    for (const char* s : pp) corpus_ok = corpus_ok && (s != nullptr && s[0] != '\0');
    check(corpus_ok, "built-in corpus has 48 harmless, 32 refusal, 4 prose non-empty entries");
}

}  // namespace

int main() {
    std::printf("runtime_decensor_test\n");
    test_basis_solver();
    test_projection();
    test_gguf_roundtrip_and_validation();
    test_metadata_cache_spec_and_corpus();
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
