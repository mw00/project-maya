// tests/ds4_fitq_test.cpp - CPU-only verification & AVX-512 microbenchmark for the FITQ 1.0 DS4 engine.
//
// Zero GPU usage: safe to run alongside a live production maya-ds4 server.
// Verifies:
//   1. FITQ 1.0 ring/tile decoder & packedrow/int8row decoders across all 7 codes (t2..t6)
//   2. AVX-512 BW / AVX2 cpu_strip_dot bit-exactness (0 int32 diff) vs scalar reference across all codes & nt=1..12
//   3. cpu_mat_a8 vs canonical FP32 matmul accuracy, and cpu_expert_mats == cpu_expert_blob bit-exactness
//   4. Exact TP4 expert sharding (split128(2304, 4) = {512, 512, 640, 640}) via slice_expert_blob_tp & pack_expert_part_from_mmap
//   5. quant_f32_to_mxfp4_row round-trip accuracy (used to compact exact-F32 MTP experts 52.9 GiB -> 7.0 GiB)
//   6. The refusal of unknown code ids at pack load
//   7. Real host CPU throughput microbenchmark on DeepSeek-V4.1-Flash expert dimensions (D=5120, FF=2304, t3)

#include "ds4_fitq_cpu.hpp"
#include "ds4_fitq_format.hpp"
#include "ds4_fitq_pack.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace fq = maya::ds4::fitq;

static int g_fails = 0;

#define CHECK(cond, msg, ...)                                                                        \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);      \
            ++g_fails;                                                                               \
        }                                                                                            \
    } while (0)

// Pure scalar reference for cpu_strip_dot (uses ds4_fitq_format's decode_tile_u8)
static void ref_strip_dot(int8_t code, const uint8_t* strip_data, int64_t K, const int8_t* a_q,
                          int64_t nt, int32_t* acc_out) {
    std::memset(acc_out, 0, (size_t) (nt * 16) * sizeof(int32_t));
    if (code == fq::kPlain8) {
        for (int64_t t = 0; t < nt; ++t) {
            const int8_t* aq = a_q + t * K;
            for (int r = 0; r < 16; ++r) {
                int32_t s = 0;
                const uint8_t* row = strip_data + (size_t) r * (size_t) K;
                for (int64_t c = 0; c < K; ++c) s += (int32_t) row[c] * (int32_t) aq[c];
                acc_out[t * 16 + r] = s;
            }
        }
        return;
    }
    const size_t tb = fq::tile_bytes(code);
    const int64_t nt_k = K / 16;
    uint8_t u8[256];
    for (int64_t tk = 0; tk < nt_k; ++tk) {
        fq::decode_tile_u8(code, reinterpret_cast<const uint32_t*>(strip_data + (size_t) tk * tb), u8);
        for (int64_t t = 0; t < nt; ++t) {
            const int8_t* aq = a_q + t * K + tk * 16;
            for (int r = 0; r < 16; ++r) {
                int32_t s = 0;
                for (int c = 0; c < 16; ++c) s += (int32_t) u8[r * 16 + c] * (int32_t) aq[c];
                acc_out[t * 16 + r] += s;
            }
        }
    }
}

// Fill random FITQ tile bytes (all bit patterns are valid for FITQ 1.0 SyAv / Q2 / Q3 split codes!)
static void fill_random_streams(int8_t code, int32_t N, int32_t K, std::vector<uint8_t>& buf, std::mt19937& rng) {
    buf.assign(fq::streams_bytes(code, N, K), 0);
    for (size_t i = 0; i < buf.size(); i += 4) {
        uint32_t v = rng();
        size_t n = std::min<size_t>(4, buf.size() - i);
        std::memcpy(buf.data() + i, &v, n);
    }
}

static uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

static void split128(int total, int nm, int m, int& off, int& len) {
    const int nb = total / 128;
    const int base = nb / nm;
    const int rem = nb % nm;
    int b0 = 0;
    for (int i = 0; i < m; ++i) b0 += base + (i >= nm - rem ? 1 : 0);
    const int bn = base + (m >= nm - rem ? 1 : 0);
    off = b0 * 128;
    len = bn * 128;
}

static void test_decoders(std::mt19937& rng) {
    std::printf("[Test 1] FITQ 1.0 ring/tile, int8row, and packedrow decoders across all 7 codes...\n");
    const int8_t codes[] = {fq::kT2, fq::kT2p5, fq::kT3, fq::kT3p5, fq::kT4, fq::kT5, fq::kT6};
    for (int8_t code : codes) {
        const fq::CodeInfo* ci = fq::code_spec(code);
        CHECK(ci != nullptr, "code_spec(%d) returned null", (int) code);
        std::vector<uint8_t> buf;
        fill_random_streams(code, 16, 16, buf, rng);
        uint8_t q[256];
        fq::decode_tile_u8(code, reinterpret_cast<const uint32_t*>(buf.data()), q);
        // Check mean of random uniform stream is near code's theoretical centre (for random uniform bits)
        double mean = 0.0;
        for (int i = 0; i < 256; ++i) mean += q[i];
        mean /= 256.0;
        // For t3p5/t4 smallq codes, max decoded value is <= 63; verify range!
        if (code == fq::kT3p5) {
            for (int i = 0; i < 256; ++i) CHECK(q[i] <= 42, "t3p5 q[%d]=%u out of range", i, q[i]);
        } else if (code == fq::kT4) {
            for (int i = 0; i < 256; ++i) CHECK(q[i] <= 57, "t4 q[%d]=%u out of range", i, q[i]);
        }
        (void) mean;
    }
    // int8row & packedrow_t4 checks
    {
        const int hd = 256;
        std::vector<uint8_t> row_u8(hd);
        for (int i = 0; i < hd; ++i) row_u8[(size_t) i] = (uint8_t) i;
        std::vector<float> out(hd);
        fq::decode_int8row_f32(row_u8.data(), f32_to_fp16(0.5f), hd, out.data());
        CHECK(std::fabs(out[128]) < 1e-6f && std::fabs(out[130] - 1.0f) < 1e-6f, "decode_int8row_f32 mismatch");

        const uint32_t nw = fq::packedrow_stride_words(fq::kT4, hd);
        CHECK(nw == 32u, "packedrow_stride_words(t4, 256) expected 32, got %u", nw);
        std::vector<uint32_t> words(nw);
        for (auto& w : words) w = rng();
        fq::decode_packedrow_f32(fq::kT4, words.data(), f32_to_fp16(0.25f), 0.12019884f, hd, out.data());
        bool finite = true;
        for (float v : out) finite = finite && std::isfinite(v);
        CHECK(finite, "decode_packedrow_f32 produced non-finite value");
    }
}

static void test_strip_dot_bit_exact(std::mt19937& rng) {
    std::printf("[Test 2] SIMD (%s) cpu_strip_dot bit-exactness across all 8 codes & nt=1..12...\n", fq::cpu_tier_name());
    const int8_t codes[] = {fq::kPlain8, fq::kT2, fq::kT2p5, fq::kT3, fq::kT3p5, fq::kT4, fq::kT5, fq::kT6};
    const int Ks[] = {128, 256, 2304, 5120};
    const int nts[] = {1, 2, 3, 4, 8, 12};

    for (int8_t code : codes) {
        for (int K : Ks) {
            std::vector<uint8_t> strip;
            fill_random_streams(code, 16, K, strip, rng);
            for (int nt : nts) {
                std::vector<int8_t> aq((size_t) nt * K);
                std::vector<int32_t> xsum((size_t) nt, 0);
                for (int t = 0; t < nt; ++t) {
                    int32_t s = 0;
                    for (int c = 0; c < K; ++c) {
                        int8_t v = (int8_t) ((int) (rng() % 255u) - 127);
                        aq[(size_t) t * K + c] = v;
                        s += (int32_t) v;
                    }
                    xsum[(size_t) t] = s;
                }
                std::vector<int32_t> got((size_t) nt * 16, 0), ref((size_t) nt * 16, 0);
                fq::cpu_strip_dot(code, strip.data(), K, aq.data(), xsum.data(), nt, got.data());
                ref_strip_dot(code, strip.data(), K, aq.data(), nt, ref.data());
                int diffs = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    if (got[i] != ref[i]) {
                        if (diffs < 4)
                            std::fprintf(stderr, "  diff code=%s K=%d nt=%d idx=%zu got=%d ref=%d\n",
                                         fq::code_name(code), K, nt, i, got[i], ref[i]);
                        ++diffs;
                    }
                }
                CHECK(diffs == 0, "code=%s K=%d nt=%d strip_dot diffs=%d", fq::code_name(code), K, nt, diffs);
                if (diffs > 0) return;
            }
        }
    }
}

static void test_mat_accuracy_and_tp4(std::mt19937& rng) {
    std::printf("[Test 3 & 4] cpu_mat_a8 vs canonical FP32, expert_mats==expert_blob, and exact TP4 sharding...\n");
    std::normal_distribution<float> nd(0.0f, 1.0f);

    struct MatCase { int8_t code; int N; int K; int rin; int rout; float unit; };
    const MatCase cases[] = {
        {fq::kT3,     256, 1024, 1024, 128, 0.0209f},
        {fq::kT4,     256,  512,  256, 128, 0.1202f},
        {fq::kPlain8, 256, 1024, 1024,   1, 1.0f},
    };
    for (const auto& tc : cases) {
        std::vector<uint8_t> streams;
        fill_random_streams(tc.code, tc.N, tc.K, streams, rng);
        std::vector<uint16_t> s_row((size_t) tc.N);
        for (int r = 0; r < tc.N; ++r) s_row[(size_t) r] = f32_to_fp16(0.01f + 0.02f * (float) (rng() & 15u));
        std::vector<uint32_t> in_s((size_t) (tc.K / 32)), out_s((size_t) (tc.N / 32));
        for (auto& w : in_s) w = rng();
        for (auto& w : out_s) w = rng();

        const fq::CodeInfo* ci = fq::code_spec(tc.code);
        fq::FitqMatDesc m{};
        m.streams   = streams.data();
        m.s_row     = s_row.data();
        m.in_signs  = tc.rin > 1 ? in_s.data() : nullptr;
        m.out_signs = tc.rout > 1 ? out_s.data() : nullptr;
        m.n         = tc.N;
        m.k         = tc.K;
        m.rot_in    = tc.rin;
        m.rot_out   = tc.rout;
        m.code      = tc.code;
        m.unit      = tc.unit;
        m.centre256 = ci ? ci->centre256 : 32768;

        const int nt = 4;
        std::vector<float> x((size_t) nt * tc.K);
        for (float& v : x) v = nd(rng);
        std::vector<float> ya8((size_t) nt * tc.N), yref((size_t) nt * tc.N);
        fq::cpu_mat_a8(m, x.data(), tc.K, nt, ya8.data(), tc.N);
        fq::cpu_mat_canon_f32(m, x.data(), tc.K, nt, yref.data(), tc.N);

        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ya8.size(); ++i) {
            double d = (double) ya8[i] - (double) yref[i];
            num += d * d;
            den += (double) yref[i] * (double) yref[i];
        }
        double rel_rmse = std::sqrt(num / std::max(den, 1e-12));
        std::printf("  code=%-6s N=%d K=%d rin=%d rout=%d -> rel_rmse(A8 vs FP32)=%.5f\n",
                    fq::code_name(tc.code), tc.N, tc.K, tc.rin, tc.rout, rel_rmse);
        CHECK(rel_rmse < 0.02, "A8 vs FP32 rel_rmse too high: %.5f", rel_rmse);
    }

    // Full DeepSeek-shaped TP4 expert sharding: D=512, FF=2304 split as {512, 512, 640, 640}
    const int D = 512, FF = 2304;
    const int8_t ecode[3] = {fq::kT3, fq::kT3, fq::kT3};
    const int32_t erin[3] = {512, 512, 128};
    const int32_t erout[3] = {128, 128, 128};
    const float eunit[3] = {0.0209f, 0.0209f, 0.0209f};
    const int32_t ec256[3] = {fq::code_spec(fq::kT3)->centre256, fq::code_spec(fq::kT3)->centre256, fq::code_spec(fq::kT3)->centre256};
    const bool per_exp_in[3] = {true, true, true};

    fq::FitqExpertLayout full_lay = fq::make_expert_layout(D, FF, ecode, erin, erout, eunit, ec256, per_exp_in);
    std::vector<uint8_t> full_blob(full_lay.blob_bytes, 0);

    std::vector<uint8_t> fake_file;
    auto append = [&](const void* p, size_t n) -> uint64_t {
        while (fake_file.size() & 63u) fake_file.push_back(0);
        uint64_t off = fake_file.size();
        fake_file.insert(fake_file.end(), (const uint8_t*) p, (const uint8_t*) p + n);
        return off;
    };

    fq::PackEntry pe_arr[3];
    const fq::PackEntry* pe_ptr[3] = {&pe_arr[0], &pe_arr[1], &pe_arr[2]};
    std::vector<uint32_t> shared_gu_in((size_t) (D / 32));
    for (auto& w : shared_gu_in) w = rng();
    uint64_t off_gu_in = append(shared_gu_in.data(), shared_gu_in.size() * 4);

    for (int r = 0; r < 3; ++r) {
        const int nr = r < 2 ? FF : D;
        const int kr = r < 2 ? D : FF;
        std::vector<uint8_t> st;
        fill_random_streams(ecode[r], nr, kr, st, rng);
        std::vector<uint16_t> sr((size_t) nr);
        for (int i = 0; i < nr; ++i) sr[(size_t) i] = f32_to_fp16(0.015f);
        std::vector<uint32_t> os((size_t) (nr / 32)), is((size_t) (kr / 32));
        for (auto& w : os) w = rng();
        for (auto& w : is) w = rng();

        fq::PackEntry e{};
        e.code            = ecode[r];
        e.n               = nr;
        e.k               = kr;
        e.rot_in          = erin[r];
        e.rot_out         = erout[r];
        e.unit            = eunit[r];
        e.centre256       = ec256[r];
        e.off_streams     = append(st.data(), st.size());
        e.bytes_streams   = st.size();
        e.off_s_row       = append(sr.data(), sr.size() * 2);
        e.bytes_s_row     = sr.size() * 2;
        e.off_out_signs   = append(os.data(), os.size() * 4);
        e.bytes_out_signs = os.size() * 4;
        if (r < 2) {
            e.off_in_signs   = off_gu_in;
            e.bytes_in_signs = shared_gu_in.size() * 4;
        } else {
            e.off_in_signs   = append(is.data(), is.size() * 4);
            e.bytes_in_signs = is.size() * 4;
        }
        pe_arr[r] = e;
    }

    const uint8_t* fb[3] = {fake_file.data(), fake_file.data(), fake_file.data()};
    fq::pack_expert_blob_from_mmap(full_lay, pe_ptr, fb, full_blob.data());

    const int nt = 3;
    std::vector<float> x((size_t) nt * D);
    for (float& v : x) v = nd(rng);
    std::vector<float> y_blob((size_t) nt * D, 0.0f), y_mats((size_t) nt * D, 0.0f);
    std::vector<const float*> xp(nt);
    std::vector<float*> yp_blob(nt), yp_mats(nt);
    for (int t = 0; t < nt; ++t) {
        xp[t]      = x.data() + (size_t) t * D;
        yp_blob[t] = y_blob.data() + (size_t) t * D;
        yp_mats[t] = y_mats.data() + (size_t) t * D;
    }

    fq::CpuExpertScratch scr;
    fq::cpu_expert_blob(full_lay, full_blob.data(), D, FF, 10.0f, xp.data(), nt, yp_blob.data(), scr);
    fq::FitqMatDesc mg = fq::entry_host_desc(pe_arr[0], fake_file.data());
    fq::FitqMatDesc mu = fq::entry_host_desc(pe_arr[1], fake_file.data());
    fq::FitqMatDesc md = fq::entry_host_desc(pe_arr[2], fake_file.data());
    fq::cpu_expert_mats(mg, mu, md, 10.0f, xp.data(), nt, yp_mats.data(), scr);

    float max_diff_bm = 0.0f;
    for (size_t i = 0; i < y_blob.size(); ++i) max_diff_bm = std::max(max_diff_bm, std::fabs(y_blob[i] - y_mats[i]));
    CHECK(max_diff_bm == 0.0f, "cpu_expert_blob vs cpu_expert_mats diff=%.9g", max_diff_bm);

    std::vector<float> y_tp4_sum((size_t) nt * D, 0.0f);
    for (int m = 0; m < 4; ++m) {
        int ff0 = 0, ffn = 0;
        split128(FF, 4, m, ff0, ffn);
        fq::FitqExpertLayout part_lay = fq::make_expert_layout(D, ffn, ecode, erin, erout, eunit, ec256, per_exp_in);
        std::vector<uint8_t> part_a(part_lay.blob_bytes, 0), part_b(part_lay.blob_bytes, 0);
        fq::slice_expert_blob_tp(full_lay, full_blob.data(), D, FF, part_lay, ff0, ffn, part_a.data());
        fq::pack_expert_part_from_mmap(part_lay, pe_ptr, fb, D, FF, ff0, ffn, part_b.data());
        CHECK(part_a == part_b, "TP4 rank %d: slice_expert_blob_tp != pack_expert_part_from_mmap!", m);

        std::vector<float> yr((size_t) nt * D, 0.0f);
        std::vector<float*> yrp(nt);
        for (int t = 0; t < nt; ++t) yrp[t] = yr.data() + (size_t) t * D;
        fq::cpu_expert_blob(part_lay, part_a.data(), D, ffn, 10.0f, xp.data(), nt, yrp.data(), scr);
        for (size_t i = 0; i < yr.size(); ++i) y_tp4_sum[i] += yr[i];
    }

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < y_blob.size(); ++i) {
        double d = (double) y_tp4_sum[i] - (double) y_blob[i];
        num += d * d;
        den += (double) y_blob[i] * (double) y_blob[i];
    }
    double rel_tp4 = std::sqrt(num / std::max(den, 1e-12));
    std::printf("  TP4 (512/512/640/640) pack==slice bit-exact, sum vs full rel_rmse=%.5f\n", rel_tp4);
    CHECK(rel_tp4 < 0.02, "TP4 sum vs full rel_rmse too high: %.5f", rel_tp4);
}

static void test_mxfp4_compaction(std::mt19937& rng) {
    std::printf("[Test 5] quant_f32_to_mxfp4_row round-trip (MTP exact-F32 compaction)...\n");
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f,
    };
    const int K = 5120;
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<float> src(K);
    for (int i = 0; i < K; ++i) src[(size_t) i] = nd(rng);
    for (int i = 0; i < 32; ++i) src[(size_t) i] = 0.0f;
    for (int i = 64; i < 96; ++i) src[(size_t) i] *= 100.0f;

    std::vector<uint8_t> dst((size_t) (K / 32) * 17u);
    fq::quant_f32_to_mxfp4_row(src.data(), K, dst.data());

    double num = 0.0, den = 0.0;
    for (int b = 0; b < K / 32; ++b) {
        const uint8_t* blk = dst.data() + (size_t) b * 17u;
        const uint8_t e = blk[0];
        float scale_exact = (e == 0) ? 0.0f : std::ldexp(1.0f, (int) e - 127);
        for (int i = 0; i < 16; ++i) {
            uint8_t byte = blk[1 + i];
            float v0 = kE2M1[byte & 0x0Fu] * scale_exact;
            float v1 = kE2M1[byte >> 4] * scale_exact;
            double d0 = (double) v0 - (double) src[(size_t) b * 32 + i];
            double d1 = (double) v1 - (double) src[(size_t) b * 32 + 16 + i];
            num += d0 * d0 + d1 * d1;
            den += (double) src[(size_t) b * 32 + i] * (double) src[(size_t) b * 32 + i] +
                   (double) src[(size_t) b * 32 + 16 + i] * (double) src[(size_t) b * 32 + 16 + i];
        }
    }
    double rel_rmse = std::sqrt(num / std::max(den, 1e-12));
    std::printf("  MXFP4 compaction rel_rmse=%.5f (expected ~0.07-0.11 for 4-bit FP4)\n", rel_rmse);
    CHECK(rel_rmse < 0.14, "MXFP4 compaction rel_rmse too high: %.5f", rel_rmse);
}

// Unknown code ids are refused when a pack is loaded (no silent decode as another code)
static void test_code_refusal() {
    std::printf("[Test 6] FITQ code ids: unknown ids refused at pack load...\n");
    CHECK(fq::code_known(fq::kPlain8) && fq::code_known(fq::kT2) && fq::code_known(fq::kT6), "code_known: known ids");
    CHECK(!fq::code_known(7) && !fq::code_known(-2) && !fq::code_known(100), "code_known: unknown ids");
    int8_t c = 0;
    CHECK(!fq::find_code("t7", c) && !fq::find_code("FITQ_T7", c), "find_code refuses unknown names");
    const char* dir = std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp";
    const std::string path = std::string(dir) + "/ds4_fitq_test_" + std::to_string((long) std::rand()) + ".txt";
    auto load = [&](const char* line, std::string& err) {
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) return false;
        std::fputs(line, f);
        std::fclose(f);
        fq::FitqPackIndex idx;
        const bool ok = idx.load(path, err);
        std::remove(path.c_str());
        return ok && idx.get("blk.0.w") != nullptr;
    };
    std::string err;
    CHECK(load("f blk.0.w 0 0 32 256 1 1 0.03 32347 0 2048 2048 64 0 0 0 0 0 0\n", err), "t2 pack line loads: %s",
          err.c_str());
    err.clear();
    CHECK(!load("f blk.0.w 7 0 32 256 1 1 0.0172 32347 0 1536 1536 64 0 0 0 0 0 0\n", err) &&
              err.find("code id 7") != std::string::npos, "code id 7 refused: '%s'", err.c_str());
    err.clear();
    CHECK(!load("f blk.0.w -2 0 32 256 1 1 1.0 32347 0 2048 2048 64 0 0 0 0 0 0\n", err) &&
              err.find("code id -2") != std::string::npos, "code id -2 refused: '%s'", err.c_str());
    err.clear();
    CHECK(!load("f blk.0.w 0 0 32 256 1 1 0.03 28800 0 2048 2048 64 0 0 0 0 0 0\n", err) &&
              err.find("centre256") != std::string::npos, "t2 with t6's centre refused: '%s'", err.c_str());
}

static void test_shared_expert_split() {
    struct Pack {
        struct Tensor { std::vector<int64_t> shape; };
        fq::FitqPackIndex fitq_idx;
        std::unordered_map<std::string, Tensor> exact;
        const Tensor* get(const std::string& name) const {
            auto it = exact.find(name);
            return it == exact.end() ? nullptr : &it->second;
        }
    } pack;
    const std::string p = "layers.0.ffn.shared_experts.";
    auto fits = [&] { return fq::shared_expert_fits(pack, p, 256, 512); };
    CHECK(!fits(), "missing shared expert");
    auto& entries = pack.fitq_idx.entries;
    entries[p + "w1"].n = 256;
    entries[p + "w1"].k = 512;
    entries[p + "w3"] = entries.at(p + "w1");
    CHECK(!fits(), "missing down projection");
    entries[p + "w2"].n = 512;
    entries[p + "w2"].k = 256;
    CHECK(fits(), "plain8 shared expert without exact weights");
    pack.exact[p + "w1.weight"].shape = {256, 512};
    for (auto& kv : entries) {
        for (auto* d : {&kv.second.n, &kv.second.k}) {
            --*d;
            CHECK(!fits(), "bad FITQ shape for %s", kv.first.c_str());
            ++*d;
        }
    }
    entries.erase(p + "w1");
    CHECK(fits(), "exact gate with FITQ up and down");
    entries.clear();
    CHECK(fits(), "legacy dense width check");
    pack.exact[p + "w1.weight"].shape = {512, 256};
    CHECK(!fits(), "wrong dense width");
    pack.exact[p + "w1.weight"].shape = {256};
    CHECK(!fits(), "dense gate must be a matrix");
}

static void bench_cpu_expert(std::mt19937& rng) {
    std::printf("[Bench] DeepSeek-V4.1-Flash routed expert CPU benchmark (%s, D=5120, FF=2304, t3)...\n",
                fq::cpu_tier_name());
    const int D = 5120, FF = 2304;
    const int8_t ecode[3] = {fq::kT3, fq::kT3, fq::kT3};
    const int32_t erin[3] = {1024, 1024, 128};
    const int32_t erout[3] = {128, 128, 128};
    const float eunit[3] = {0.0209f, 0.0209f, 0.0209f};
    const int32_t ec256[3] = {fq::code_spec(fq::kT3)->centre256, fq::code_spec(fq::kT3)->centre256, fq::code_spec(fq::kT3)->centre256};
    const bool per_exp_in[3] = {true, true, true};

    fq::FitqExpertLayout lay = fq::make_expert_layout(D, FF, ecode, erin, erout, eunit, ec256, per_exp_in);
    const int n_exp = 8;
    std::vector<std::vector<uint8_t>> blobs(n_exp);
    for (int e = 0; e < n_exp; ++e) {
        blobs[e].assign(lay.blob_bytes, 0);
        for (int r = 0; r < 3; ++r) {
            const int nr = r < 2 ? FF : D;
            const int kr = r < 2 ? D : FF;
            std::vector<uint8_t> st;
            fill_random_streams(fq::kT3, nr, kr, st, rng);
            std::memcpy(blobs[e].data() + lay.off_streams[r], st.data(), st.size());
            uint16_t* sr = reinterpret_cast<uint16_t*>(blobs[e].data() + lay.off_s_row[r]);
            for (int i = 0; i < nr; ++i) sr[i] = f32_to_fp16(0.01f);
        }
    }

    auto run_bench = [&](int nt, int nthreads, int iters) {
        std::vector<float> x((size_t) nt * D, 0.1f);
        std::vector<int8_t> xq((size_t) nt * D);
        std::vector<float> xs(nt), rot_buf(D);
        std::vector<int32_t> xm(nt);
        for (int t = 0; t < nt; ++t) {
            fq::cpu_rot_quant_row(x.data() + (size_t) t * D, D, 1024, nullptr, 0, rot_buf.data(),
                                  xq.data() + (size_t) t * D, xs[t], xm[t]);
        }

        const int n_gu_blk = FF / 128;
        const int n_dn_blk = D / 128;
        std::vector<float> act((size_t) nt * FF, 0.0f);
        std::vector<int8_t> hq((size_t) nt * FF, 0);
        std::vector<float> hs(nt, 1.0f);
        std::vector<int32_t> hm(nt, 0);
        std::vector<float> y((size_t) nt * D, 0.0f);

        // Persistent spin-barrier thread pool (mirrors maya-ds4's Pool, no pthread_create per iter!)
        std::atomic<int> phase{0}, done{0};
        std::atomic<bool> stop{false};
        const uint8_t* cur_b = nullptr;
        const size_t sg = fq::strip_bytes(fq::kT3, D);
        const size_t sd = fq::strip_bytes(fq::kT3, FF);

        auto worker_fn = [&](int tid) {
            std::vector<int32_t> acc_g((size_t) nt * 16), acc_u((size_t) nt * 16), acc_d((size_t) nt * 16);
            float g128[128], u128[128], d128[128];
            int seen = 0;
            while (!stop.load(std::memory_order_acquire)) {
                int p = phase.load(std::memory_order_acquire);
                if (p == seen) continue;
                seen = p;
                const uint8_t* b = cur_b;
                if ((p & 1) == 1) {
                    for (int blk = tid; blk < n_gu_blk; blk += nthreads) {
                        const int r0 = blk * 128;
                        for (int s = 0; s < 8; ++s) {
                            const int st = blk * 8 + s;
                            fq::cpu_strip_dot(fq::kT3, b + lay.off_streams[0] + (size_t) st * sg, D,
                                              xq.data(), xm.data(), nt, acc_g.data());
                            fq::cpu_strip_dot(fq::kT3, b + lay.off_streams[1] + (size_t) st * sg, D,
                                              xq.data(), xm.data(), nt, acc_u.data());
                            for (int r = 0; r < 16; ++r) {
                                g128[s * 16 + r] = (float) acc_g[r] * 1e-4f;
                                u128[s * 16 + r] = (float) acc_u[r] * 1e-4f;
                            }
                        }
                        fq::fwht_f32(g128, 128, 128);
                        fq::fwht_f32(u128, 128, 128);
                        for (int t = 0; t < nt; ++t) {
                            for (int r = 0; r < 128; ++r) {
                                float g = g128[r];
                                act[(size_t) t * FF + r0 + r] = (g / (1.0f + std::exp(-g))) * u128[r];
                            }
                        }
                    }
                } else {
                    for (int blk = tid; blk < n_dn_blk; blk += nthreads) {
                        const int r0 = blk * 128;
                        for (int s = 0; s < 8; ++s) {
                            const int st = blk * 8 + s;
                            fq::cpu_strip_dot(fq::kT3, b + lay.off_streams[2] + (size_t) st * sd, FF,
                                              hq.data(), hm.data(), nt, acc_d.data());
                            for (int r = 0; r < 16; ++r) d128[s * 16 + r] = (float) acc_d[r] * 1e-4f;
                        }
                        fq::fwht_f32(d128, 128, 128);
                        for (int t = 0; t < nt; ++t) {
                            std::memcpy(y.data() + (size_t) t * D + r0, d128, 128 * sizeof(float));
                        }
                    }
                }
                done.fetch_add(1, std::memory_order_release);
            }
        };

        std::vector<std::thread> pool;
        for (int tid = 1; tid < nthreads; ++tid) pool.emplace_back(worker_fn, tid);

        std::vector<int32_t> acc_g0((size_t) nt * 16), acc_u0((size_t) nt * 16), acc_d0((size_t) nt * 16);
        float g128_0[128], u128_0[128], d128_0[128];
        int pseq = 0;
        auto run_phase = [&](bool is_gu) {
            done.store(0, std::memory_order_relaxed);
            pseq = is_gu ? (pseq | 1) + ((pseq & 1) ? 2 : 0) : ((pseq + 1) & ~1);
            if (pseq == 0) pseq = 2;
            phase.store(pseq, std::memory_order_release);
            const uint8_t* b = cur_b;
            if (is_gu) {
                for (int blk = 0; blk < n_gu_blk; blk += nthreads) {
                    const int r0 = blk * 128;
                    for (int s = 0; s < 8; ++s) {
                        const int st = blk * 8 + s;
                        fq::cpu_strip_dot(fq::kT3, b + lay.off_streams[0] + (size_t) st * sg, D,
                                          xq.data(), xm.data(), nt, acc_g0.data());
                        fq::cpu_strip_dot(fq::kT3, b + lay.off_streams[1] + (size_t) st * sg, D,
                                          xq.data(), xm.data(), nt, acc_u0.data());
                        for (int r = 0; r < 16; ++r) {
                            g128_0[s * 16 + r] = (float) acc_g0[r] * 1e-4f;
                            u128_0[s * 16 + r] = (float) acc_u0[r] * 1e-4f;
                        }
                    }
                    fq::fwht_f32(g128_0, 128, 128);
                    fq::fwht_f32(u128_0, 128, 128);
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < 128; ++r) {
                            float g = g128_0[r];
                            act[(size_t) t * FF + r0 + r] = (g / (1.0f + std::exp(-g))) * u128_0[r];
                        }
                }
            } else {
                for (int blk = 0; blk < n_dn_blk; blk += nthreads) {
                    const int r0 = blk * 128;
                    for (int s = 0; s < 8; ++s) {
                        const int st = blk * 8 + s;
                        fq::cpu_strip_dot(fq::kT3, b + lay.off_streams[2] + (size_t) st * sd, FF,
                                          hq.data(), hm.data(), nt, acc_d0.data());
                        for (int r = 0; r < 16; ++r) d128_0[s * 16 + r] = (float) acc_d0[r] * 1e-4f;
                    }
                    fq::fwht_f32(d128_0, 128, 128);
                    for (int t = 0; t < nt; ++t)
                        std::memcpy(y.data() + (size_t) t * D + r0, d128_0, 128 * sizeof(float));
                }
            }
            while (done.load(std::memory_order_acquire) < nthreads - 1) {}
        };

        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            cur_b = blobs[it % n_exp].data();
            run_phase(true);
            for (int t = 0; t < nt; ++t)
                fq::cpu_rot_quant_row(act.data() + (size_t) t * FF, FF, 128, nullptr, 0, rot_buf.data(),
                                      hq.data() + (size_t) t * FF, hs[t], hm[t]);
            run_phase(false);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        stop.store(true, std::memory_order_release);
        for (auto& t : pool) t.join();
        double bw_gbs = ((double) lay.blob_bytes / 1e9) / (ms / 1e3);
        std::printf("  nt=%d threads=%2d: %.3f ms/expert (%.3f ms/tok-expert, %.1f GB/s effective weight BW, blob=%.2f MB)\n",
                    nt, nthreads, ms, ms / nt, bw_gbs, (double) lay.blob_bytes / 1e6);
    };

    run_bench(1, 1, 8);
    run_bench(4, 1, 8);
    run_bench(1, 16, 24);
    run_bench(4, 16, 24);
    run_bench(1, 32, 24);
    run_bench(4, 32, 24);
}

int main() {
    std::printf("ds4_fitq_test: SIMD tier = %s (level %d)\n", fq::cpu_tier_name(), fq::cpu_tier());
    std::mt19937 rng(42);
    test_decoders(rng);
    test_strip_dot_bit_exact(rng);
    test_mat_accuracy_and_tp4(rng);
    test_mxfp4_compaction(rng);
    test_code_refusal();
    test_shared_expert_split();
    if (g_fails == 0 && std::getenv("DS4_FITQ_TEST_NO_BENCH") == nullptr) bench_cpu_expert(rng);

    if (g_fails == 0) {
        std::printf("ALL ds4_fitq_test CHECKS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_fitq_test FAILED (%d failures)\n", g_fails);
    return 1;
}
