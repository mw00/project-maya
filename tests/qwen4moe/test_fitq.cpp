// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// Synthetic conformance tests for the FITQ 1.0 core: trellis codes (t2..t6 + plain8), Hadamard rotation,
// container validation & negative refusal cases, PLE table cache, CPU scalar / AVX2 / AVX-512 kernel parity,
// and end-to-end synthetic Qwen4-MoE FITQ model loading and forward execution.

#include "q4_backend.h"
#include "q4_dev_ple.h"
#include "q4_fitq.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_ref.h"
#include "q4_threads.h"
#include "cpu/q4_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_checks = 0;
int g_fails  = 0;

void check_impl(bool ok, const char * expr, int line) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::cerr << "FAIL line " << line << ": " << expr << "\n";
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

template <typename Fn>
void expect_throw(Fn && fn, const char * label, int line) {
    ++g_checks;
    try {
        fn();
        ++g_fails;
        std::cerr << "FAIL line " << line << ": expected q4::error for " << label << "\n";
    } catch (const q4::error &) {
        // expected
    } catch (const std::exception & e) {
        ++g_fails;
        std::cerr << "FAIL line " << line << ": wrong exception for " << label << ": " << e.what() << "\n";
    }
}

#define EXPECT_THROW(fn, label) expect_throw([&]() { fn; }, (label), __LINE__)

// Simple deterministic PRNG for synthetic test data
struct rng32 {
    uint32_t s;
    explicit rng32(uint32_t seed) : s(seed ? seed : 0xA5A5A5A5u) {}
    uint32_t next() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        return lo + (hi - lo) * ((float) (next() & 0x00FFFFFFu) / (float) 0x01000000u);
    }
};

// Independent bit-by-bit reference decoder directly from the FITQ 1.0 math definitions (§6.1-§6.3)
uint32_t ref_bit(const uint32_t * w, int64_t B, int64_t x) {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}

uint32_t ref_win(const uint32_t * w, int64_t B, int64_t e, int L) {
    uint32_t s = 0;
    for (int i = 0; i < L; ++i) {
        s = (s << 1) | ref_bit(w, B, e - L + i);
    }
    return s;
}

void ref_decode_ring(int8_t code, const uint32_t * w, int32_t n_vals, uint8_t * out) {
    static const uint32_t K[4]  = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    static const uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static const uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

    const q4::fitq_code_info * ci = q4::fitq_code_spec(code);
    const int32_t              ns = n_vals / 4;
    for (int32_t t = 0; t < ns; ++t) {
        uint32_t r = 0;
        if (ci->fine_bits == 0) {
            const uint32_t x  = ref_win(w, (int64_t) ns * ci->kS, (int64_t) (t + 1) * ci->kS, ci->L);
            const uint32_t r1 = x * K[t & 3];
            r                 = (r1 & 0x87878787u) * 0x11u + r1;
        } else {
            const int64_t    bc = (int64_t) ns * ci->kS_c;
            const int64_t    wc = (bc + 31) / 32;
            const uint32_t * wf = w + wc;
            const uint32_t   x  = ref_win(w, bc, (int64_t) (t + 1) * ci->kS_c, ci->L);
            const uint32_t   a  = x * K0[t & 3];
            uint32_t         cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
            if (!ci->is_q2) {
                const uint32_t b = x * K1[t & 3];
                cv += (b & 0x0F0F0F0Fu);
            }
            uint32_t fv = 0;
            if (ci->fine_bits == 2) {
                fv = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
            } else if (ci->fine_bits == 4) {
                fv = (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
            } else {
                const int32_t  g  = t >> 3;
                const int32_t  s  = t & 7;
                const uint32_t u0 = wf[3 * g + 0], u1 = wf[3 * g + 1], u2 = wf[3 * g + 2];
                if (s == 0) fv = u0 & 0x07070707u;
                else if (s == 1) fv = (u0 >> 3) & 0x07070707u;
                else if (s == 2) fv = u1 & 0x07070707u;
                else if (s == 3) fv = (u1 >> 3) & 0x07070707u;
                else if (s == 4) fv = u2 & 0x07070707u;
                else if (s == 5) fv = (u2 >> 3) & 0x07070707u;
                else if (s == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                else fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            r = ci->sc * cv + ci->delta * fv;
        }
        for (int v = 0; v < 4; ++v) {
            out[4 * t + v] = (uint8_t) ((r >> (8 * v)) & 0xFFu);
        }
    }
}

void zero_ring_pad_bits(int8_t code, uint32_t * w, int32_t n_vals) {
    const q4::fitq_code_info * ci = q4::fitq_code_spec(code);
    const int32_t              ns = n_vals / 4;
    if (ci->fine_bits > 0) {
        const int64_t bc   = (int64_t) ns * ci->kS_c;
        const int64_t wc   = (bc + 31) / 32;
        const int32_t cpad = (int32_t) (32 * wc - bc);
        if (cpad > 0) {
            w[wc - 1] &= ~((1u << cpad) - 1u);
        }
    } else {
        const int64_t b   = (int64_t) ns * ci->kS;
        const int64_t nw  = (b + 31) / 32;
        const int32_t pad = (int32_t) (32 * nw - b);
        if (pad > 0) {
            w[nw - 1] &= ~((1u << pad) - 1u);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Minimal canonical FITQ 1.0 synthetic container builder (for conformance & mini-model tests)

struct syn_record {
    std::string                             extra_json;  // comma-separated JSON fields inside record object (sorted)
    std::map<std::string, std::vector<uint8_t>> parts;
};

struct syn_fitq_builder {
    std::map<std::string, syn_record> records;
    std::string                       meta_extra;   // optional sorted JSON members before "names"
    std::string                       names_json =
        "\"embedding\":\"model.language_model.embed_tokens.weight\","
        "\"experts\":\"mlp.experts\","
        "\"head\":\"lm_head.weight\","
        "\"layers\":\"model.language_model.layers.\"";
    std::string                       partial_json = "null";
    std::string                       source_files_json;  // optional raw JSON object for meta.source_files
    std::string                       drafter_json;       // optional raw JSON object for meta.drafter
    std::string                       model_meta_json;    // optional raw JSON object for meta.model

    static std::string jstr(const std::string & s) {
        std::string o = "\"";
        for (unsigned char c : s) {
            if (c == '"') o += "\\\"";
            else if (c == '\\') o += "\\\\";
            else if (c == '\n') o += "\\n";
            else if (c == '\r') o += "\\r";
            else if (c == '\t') o += "\\t";
            else o.push_back((char) c);
        }
        o.push_back('"');
        return o;
    }

    static std::string f32_exact_json(float v) {
        std::ostringstream os;
        os << std::setprecision(17) << (double) v;
        std::string s = os.str();
        if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
            s += ".0";
        }
        return s;
    }

    void add_exact(const std::string & name, const std::string & dtype, const std::vector<int64_t> & shape,
                   const void * data, size_t nbytes, const std::string & role = "exact_misc", int layer = -1) {
        syn_record r;
        std::ostringstream os;
        os << "\"dtype\":" << jstr(dtype) << ",\"kind\":\"exact\",\"layer\":" << layer;
        r.extra_json = os.str() + "|ROLE|" + role + "|SHAPE|";
        std::ostringstream sh;
        sh << "[";
        for (size_t i = 0; i < shape.size(); ++i) {
            sh << (i ? "," : "") << shape[i];
        }
        sh << "]";
        r.extra_json = "\"dtype\":" + jstr(dtype) + ",\"kind\":\"exact\",\"layer\":" + std::to_string(layer) +
                       ",\"role\":" + jstr(role) + ",\"shape\":" + sh.str();
        std::vector<uint8_t> buf(nbytes);
        if (nbytes > 0) std::memcpy(buf.data(), data, nbytes);
        r.parts["data"] = std::move(buf);
        records[name]   = std::move(r);
    }

    void add_signs(const std::string & name, int64_t n, int32_t block, const std::vector<uint32_t> & bits,
                   int layer = -1) {
        syn_record r;
        r.extra_json = "\"block\":" + std::to_string(block) + ",\"kind\":\"signs\",\"layer\":" +
                       std::to_string(layer) + ",\"n\":" + std::to_string(n) + ",\"role\":\"signs\",\"shape\":[" +
                       std::to_string(n) + "]";
        std::vector<uint8_t> buf(bits.size() * 4);
        std::memcpy(buf.data(), bits.data(), buf.size());
        r.parts["bits"] = std::move(buf);
        records[name]   = std::move(r);
    }

    void add_packed(const std::string & name, int8_t code, int64_t N, int64_t K, float unit, int32_t rot_in,
                    int32_t rot_out, const std::string & sign_in, const std::vector<uint32_t> & streams,
                    const std::vector<uint16_t> & s_row, const std::vector<uint32_t> & out_signs,
                    const std::string & role = "attn", int layer = 0) {
        const q4::fitq_code_info * ci = q4::fitq_code_spec(code);
        syn_record                 r;
        std::ostringstream         os;
        os << "\"L\":" << ci->L << ",\"V\":" << ci->V << ",\"centre\":" << f32_exact_json(ci->centre)
           << ",\"code\":" << jstr(ci->name) << ",\"effort\":\"1x\",\"kS\":" << ci->kS
           << ",\"kind\":\"packed\",\"layer\":" << layer << ",\"role\":" << jstr(role)
           << ",\"rot_in\":" << rot_in << ",\"rot_out\":" << rot_out << ",\"shape\":[" << N << "," << K << "]"
           << ",\"sign_in\":" << (rot_in > 1 ? jstr(sign_in) : std::string("null"))
           << ",\"unit\":" << f32_exact_json(unit);
        r.extra_json = os.str();
        if (rot_out > 1) {
            std::vector<uint8_t> osb(out_signs.size() * 4);
            std::memcpy(osb.data(), out_signs.data(), osb.size());
            r.parts["out_signs"] = std::move(osb);
        }
        {
            std::vector<uint8_t> srb(s_row.size() * 2);
            std::memcpy(srb.data(), s_row.data(), srb.size());
            r.parts["s_row"] = std::move(srb);
        }
        {
            std::vector<uint8_t> sb(streams.size() * 4);
            std::memcpy(sb.data(), streams.data(), sb.size());
            r.parts["streams"] = std::move(sb);
        }
        records[name] = std::move(r);
    }

    void add_plain8(const std::string & name, int64_t N, int64_t K, int32_t rot_in, int32_t rot_out,
                    const std::string & sign_in, const std::vector<uint8_t> & u8,
                    const std::vector<uint16_t> & s_row, const std::vector<uint32_t> & out_signs,
                    const std::string & role = "head", int layer = -1) {
        syn_record         r;
        std::ostringstream os;
        os << "\"kind\":\"plain8\",\"layer\":" << layer << ",\"role\":" << jstr(role)
           << ",\"rot_in\":" << rot_in << ",\"rot_out\":" << rot_out << ",\"shape\":[" << N << "," << K << "]"
           << ",\"sign_in\":" << (rot_in > 1 ? jstr(sign_in) : std::string("null"));
        r.extra_json = os.str();
        if (rot_out > 1) {
            std::vector<uint8_t> osb(out_signs.size() * 4);
            std::memcpy(osb.data(), out_signs.data(), osb.size());
            r.parts["out_signs"] = std::move(osb);
        }
        {
            std::vector<uint8_t> srb(s_row.size() * 2);
            std::memcpy(srb.data(), s_row.data(), srb.size());
            r.parts["s_row"] = std::move(srb);
        }
        r.parts["u8"] = u8;
        records[name] = std::move(r);
    }

    void add_int8row(const std::string & name, int64_t R, int64_t d, const std::vector<uint8_t> & u8,
                     const std::vector<uint16_t> & scale, const std::string & role = "embedding", int layer = -1) {
        syn_record         r;
        std::ostringstream os;
        os << "\"kind\":\"int8row\",\"layer\":" << layer << ",\"role\":" << jstr(role) << ",\"shape\":[" << R << ","
           << d << "]";
        r.extra_json = os.str();
        {
            std::vector<uint8_t> sb(scale.size() * 2);
            std::memcpy(sb.data(), scale.data(), sb.size());
            r.parts["scale"] = std::move(sb);
        }
        r.parts["u8"] = u8;
        records[name] = std::move(r);
    }

    void add_packedrow(const std::string & name, int8_t code, int64_t R, int64_t d, float unit,
                       const std::vector<uint32_t> & streams, const std::vector<uint16_t> & scale,
                       const std::string & role = "table", int layer = 0) {
        const q4::fitq_code_info * ci = q4::fitq_code_spec(code);
        syn_record                 r;
        std::ostringstream         os;
        os << "\"L\":" << ci->L << ",\"V\":" << ci->V << ",\"centre\":" << f32_exact_json(ci->centre)
           << ",\"code\":" << jstr(ci->name) << ",\"effort\":\"1x\",\"kS\":" << ci->kS
           << ",\"kind\":\"packedrow\",\"layer\":" << layer << ",\"role\":" << jstr(role) << ",\"shape\":[" << R
           << "," << d << "],\"unit\":" << f32_exact_json(unit);
        r.extra_json = os.str();
        {
            std::vector<uint8_t> sb(scale.size() * 2);
            std::memcpy(sb.data(), scale.data(), sb.size());
            r.parts["scale"] = std::move(sb);
        }
        {
            std::vector<uint8_t> stb(streams.size() * 4);
            std::memcpy(stb.data(), streams.data(), stb.size());
            r.parts["streams"] = std::move(stb);
        }
        records[name] = std::move(r);
    }

    std::vector<uint8_t> build_bytes() const {
        // 1. Lay out payload parts in code-point order of tensor names, then part names.
        std::vector<uint8_t>                    payload;
        std::map<std::string, std::string>      tsha;
        std::ostringstream                      tens_json;
        tens_json << "{";
        bool first_t = true;
        for (const auto & kv : records) {
            if (!first_t) tens_json << ",";
            first_t = false;
            q4::sha256_state   sh;
            std::ostringstream pj;
            pj << "{";
            bool first_p = true;
            for (const auto & pk : kv.second.parts) {
                if (!first_p) pj << ",";
                first_p = false;
                if (!payload.empty()) {
                    const size_t aligned = (payload.size() + 63u) & ~63u;
                    payload.resize(aligned, 0u);
                }
                const uint64_t off = payload.size();
                const uint64_t nb  = pk.second.size();
                payload.insert(payload.end(), pk.second.begin(), pk.second.end());
                sh.update(pk.second.data(), pk.second.size());
                pj << jstr(pk.first) << ":[" << off << "," << nb << "]";
            }
            pj << "}";
            tsha[kv.first] = sh.finish_hex();

            // Merge extra_json and "parts":... in alphabetical order (parts sits between layer/n and role)
            // Note: FITQ 1.0 readers parse JSON keys regardless of order; we emit valid unique keys cleanly.
            tens_json << jstr(kv.first) << ":{" << kv.second.extra_json << ",\"parts\":" << pj.str() << "}";
        }
        tens_json << "}";
        const std::string R = tens_json.str();

        std::ostringstream tsha_json;
        tsha_json << "{";
        bool first_s = true;
        for (const auto & kv : tsha) {
            if (!first_s) tsha_json << ",";
            first_s = false;
            tsha_json << jstr(kv.first) << ":" << jstr(kv.second);
        }
        tsha_json << "}";
        const std::string T = tsha_json.str();

        const std::string w_in = std::string("{\"tensor_sha256\":") + T + ",\"tensors\":" + R + "}";
        const std::string wsha = q4::fitq_sha256_hex(w_in.data(), w_in.size());

        std::ostringstream meta;
        meta << "{";
        bool need_comma = false;
        auto add_raw    = [&](const std::string & k, const std::string & raw_v) {
            if (need_comma) meta << ",";
            need_comma = true;
            meta << jstr(k) << ":" << raw_v;
        };
        if (!drafter_json.empty()) add_raw("drafter", drafter_json);
        if (!meta_extra.empty()) {
            if (need_comma) meta << ",";
            meta << meta_extra;
            need_comma = true;
        }
        if (!model_meta_json.empty()) add_raw("model", model_meta_json);
        add_raw("names", "{" + names_json + "}");
        add_raw("partial", partial_json);
        const std::string z64(64, '0');
        add_raw("signature", jstr(z64));
        add_raw("snapshot", "\"1.0\"");
        if (!source_files_json.empty()) add_raw("source_files", source_files_json);
        add_raw("tensor_sha256", T);
        add_raw("weights_sha256", jstr(wsha));
        meta << "}";

        std::string hdr = std::string("{\"format\":\"FITQ\",\"meta\":") + meta.str() + ",\"tensors\":" + R +
                          ",\"version\":1}";

        // Sign header
        const std::string sig    = q4::fitq_sha256_hex(hdr.data(), hdr.size());
        const size_t      spos   = hdr.find("\"signature\":\"") + 13;
        hdr.replace(spos, 64, sig);

        const uint64_t total_hdr = ((16ull + hdr.size() + 63ull) & ~63ull) - 16ull;
        const uint64_t pad       = total_hdr - hdr.size();

        std::vector<uint8_t> out;
        out.reserve((size_t) (16ull + total_hdr + payload.size()));
        const char mg[4] = {'F', 'I', 'T', 'Q'};
        out.insert(out.end(), mg, mg + 4);
        const uint32_t ver = 1u;
        out.insert(out.end(), reinterpret_cast<const uint8_t *>(&ver), reinterpret_cast<const uint8_t *>(&ver) + 4);
        out.insert(out.end(), reinterpret_cast<const uint8_t *>(&total_hdr),
                   reinterpret_cast<const uint8_t *>(&total_hdr) + 8);
        out.insert(out.end(), hdr.begin(), hdr.end());
        out.insert(out.end(), (size_t) pad, (uint8_t) ' ');
        out.insert(out.end(), payload.begin(), payload.end());
        return out;
    }
};

void write_file_bytes(const fs::path & p, const std::vector<uint8_t> & b) {
    std::ofstream os(p, std::ios::binary);
    os.write(reinterpret_cast<const char *>(b.data()), (std::streamsize) b.size());
    os.close();
}

void write_file_str(const fs::path & p, const std::string & s) {
    std::ofstream os(p, std::ios::binary);
    os.write(s.data(), (std::streamsize) s.size());
    os.close();
}

// ===============================================================================================================
// T1: All 7 trellis codes + plain8 + packedrow + int8row exactness

void test_trellis_codes() {
    rng32 rng(0x13579BDFu);
    const int32_t ring_sizes[] = {32, 64, 96, 128, 160, 192, 224, 256};

    for (int8_t code = 0; code < q4::FITQ_N_CODES; ++code) {
        const q4::fitq_code_info * ci = q4::fitq_code_spec(code);
        CHECK(ci != nullptr);
        int8_t found = -99;
        CHECK(q4::fitq_find_code(ci->name, found) && found == code);

        for (int32_t nv : ring_sizes) {
            const uint32_t nw = q4::fitq_ring_words(code, nv);

            // All-zero invariant
            std::vector<uint32_t> zw(nw, 0u);
            std::vector<uint8_t>  zq((size_t) nv, 0xFFu);
            CHECK(q4::fitq_check_pad_bits(code, zw.data(), nv));
            q4::fitq_decode_ring_u8(code, zw.data(), nv, zq.data());
            bool all_zero = true;
            for (uint8_t v : zq) {
                if (v != 0u) all_zero = false;
            }
            CHECK(all_zero);

            // Random valid ring vs independent bit-by-bit reference
            std::vector<uint32_t> w(nw);
            for (uint32_t i = 0; i < nw; ++i) w[i] = rng.next();
            zero_ring_pad_bits(code, w.data(), nv);
            CHECK(q4::fitq_check_pad_bits(code, w.data(), nv));

            std::vector<uint8_t> got((size_t) nv), ref((size_t) nv);
            q4::fitq_decode_ring_u8(code, w.data(), nv, got.data());
            ref_decode_ring(code, w.data(), nv, ref.data());
            CHECK(got == ref);

            // Non-zero pad bit detection on rings with pad bits
            const int32_t ns = nv / 4;
            if (ci->fine_bits > 0) {
                const int64_t bc   = (int64_t) ns * ci->kS_c;
                const int64_t wc   = (bc + 31) / 32;
                const int32_t cpad = (int32_t) (32 * wc - bc);
                for (int32_t bit = 0; bit < cpad; ++bit) {
                    std::vector<uint32_t> bad = w;
                    bad[(size_t) (wc - 1)] |= (1u << bit);
                    CHECK(!q4::fitq_check_pad_bits(code, bad.data(), nv));
                }
            } else {
                const int64_t b   = (int64_t) ns * ci->kS;
                const int64_t nw0 = (b + 31) / 32;
                const int32_t pad = (int32_t) (32 * nw0 - b);
                for (int32_t bit = 0; bit < pad; ++bit) {
                    std::vector<uint32_t> bad = w;
                    bad[(size_t) (nw0 - 1)] |= (1u << bit);
                    CHECK(!q4::fitq_check_pad_bits(code, bad.data(), nv));
                }
            }
        }

        // packedrow multi-piece decode (d = 416 = 256 + 160)
        const int32_t         d   = 416;
        const uint32_t        sw  = q4::fitq_packedrow_stride_words(code, d);
        std::vector<uint32_t> rw(sw);
        for (uint32_t i = 0; i < sw; ++i) rw[i] = rng.next();
        zero_ring_pad_bits(code, rw.data() + ci->W, 160);
        const uint16_t sc_h = q4::fp32_to_fp16(0.375f);
        const float    unit = 0.125f;
        std::vector<float> pr_got((size_t) d);
        q4::fitq_decode_packedrow_f32(code, rw.data(), sc_h, unit, d, pr_got.data());

        std::vector<uint8_t> q0(256), q1(160);
        ref_decode_ring(code, rw.data(), 256, q0.data());
        ref_decode_ring(code, rw.data() + ci->W, 160, q1.data());
        const float srf = q4::fp16_to_fp32(sc_h);
        bool        pr_exact = true;
        for (int i = 0; i < 256; ++i) {
            const float expect = (((float) q0[(size_t) i] - ci->centre) * unit) * srf;
            if (std::memcmp(&pr_got[(size_t) i], &expect, 4) != 0) pr_exact = false;
        }
        for (int i = 0; i < 160; ++i) {
            const float expect = (((float) q1[(size_t) i] - ci->centre) * unit) * srf;
            if (std::memcmp(&pr_got[(size_t) (256 + i)], &expect, 4) != 0) pr_exact = false;
        }
        CHECK(pr_exact);
    }

    // int8row decode exactness
    std::vector<uint8_t> u8(256);
    for (int i = 0; i < 256; ++i) u8[(size_t) i] = (uint8_t) i;
    const uint16_t     sc_h = q4::fp32_to_fp16(0.25f);
    std::vector<float> got(256);
    q4::fitq_decode_int8row_f32(u8.data(), sc_h, 256, got.data());
    bool i8_ok = true;
    for (int i = 0; i < 256; ++i) {
        const float expect = q4::fp16_to_fp32(sc_h) * (float) (i - 128);
        if (std::memcmp(&got[(size_t) i], &expect, 4) != 0) i8_ok = false;
    }
    CHECK(i8_ok);
}

// ===============================================================================================================
// T2: Hadamard rotation & original-basis reconstruction (§7)

void test_hadamard_and_orig_basis() {
    rng32 rng(0x2468ACE1u);

    // Verify Sylvester Hadamard vs explicit (-1)^popcount(i & j) / sqrt(b) and involution H(H(x)) == x
    for (int32_t b = 1; b <= 4096; b <<= 1) {
        std::vector<double> x((size_t) b), y((size_t) b);
        for (int32_t i = 0; i < b; ++i) x[(size_t) i] = (double) rng.next_f32(-2.0f, 2.0f);
        y = x;
        q4::fitq_fwht_f64(y.data(), b, b);
        if (b <= 64) {
            const double inv = 1.0 / std::sqrt((double) b);
            double       max_err = 0.0;
            for (int32_t i = 0; i < b; ++i) {
                double s = 0.0;
                for (int32_t j = 0; j < b; ++j) {
                    uint32_t m = (uint32_t) (i & j);
                    int      pc = 0;
                    while (m) { pc += (int) (m & 1u); m >>= 1; }
                    s += ((pc & 1) ? -x[(size_t) j] : x[(size_t) j]);
                }
                max_err = std::max(max_err, std::fabs(y[(size_t) i] - s * inv));
            }
            CHECK(max_err < 1e-12);
        }
        q4::fitq_fwht_f64(y.data(), b, b);
        double inv_err = 0.0;
        for (int32_t i = 0; i < b; ++i) inv_err = std::max(inv_err, std::fabs(y[(size_t) i] - x[(size_t) i]));
        CHECK(inv_err < 1e-12);
    }

    // Verify fitq_matmul_f32 vs FP64 original-basis W * x across all codes + plain8, with rows_map & in_perm
    const int64_t N = 64, K = 64;
    std::vector<uint32_t> s_in(K / 32), s_out(N / 32);
    for (auto & v : s_in) v = rng.next();
    for (auto & v : s_out) v = rng.next();
    std::vector<uint16_t> s_row((size_t) N);
    for (int64_t r = 0; r < N; ++r) s_row[(size_t) r] = q4::fp32_to_fp16(rng.next_f32(0.05f, 0.5f));
    std::vector<int32_t> rmap = {2, 0, 3, 1};  // row_block = 16
    std::vector<int32_t> iperm((size_t) K);
    for (int64_t i = 0; i < K; ++i) iperm[(size_t) i] = (int32_t) ((i * 7 + 3) % K);

    std::vector<float> x((size_t) (3 * K));
    for (float & v : x) v = rng.next_f32(-1.5f, 1.5f);

    for (int8_t code = q4::FITQ_PLAIN8; code < q4::FITQ_N_CODES; ++code) {
        q4::fitq_matrix_desc md;
        md.code      = code;
        md.rot_in    = 64;
        md.rot_out   = 16;
        md.n_in      = K;
        md.n_out     = N;
        md.raw_n_out = N;
        md.unit      = (code == q4::FITQ_PLAIN8) ? 1.0f : 0.0625f;
        md.centre256 = (code == q4::FITQ_PLAIN8) ? 32768 : q4::fitq_code_spec(code)->centre256;
        md.s_row     = s_row.data();
        md.in_signs  = s_in.data();
        md.out_signs = s_out.data();
        md.rows_map  = rmap.data();
        md.row_block = 16;
        md.in_perm   = iperm.data();

        std::vector<uint8_t> raw_bytes;
        if (code == q4::FITQ_PLAIN8) {
            raw_bytes.resize((size_t) (N * K));
            for (auto & b : raw_bytes) b = (uint8_t) (rng.next() & 0xFFu);
        } else {
            const size_t nw = (size_t) ((N / 16) * (K / 16) * q4::fitq_code_spec(code)->W);
            raw_bytes.resize(nw * 4);
            for (size_t i = 0; i < nw; ++i) {
                const uint32_t w = rng.next();
                std::memcpy(raw_bytes.data() + 4 * i, &w, 4);
            }
        }
        md.streams       = raw_bytes.data();
        md.streams_bytes = raw_bytes.size();

        std::vector<float> Worig((size_t) (N * K));
        q4::fitq_dequant_orig_f32(md, Worig.data());

        std::vector<float> y_rot((size_t) (3 * N));
        q4::fitq_matmul_f32(nullptr, md, x.data(), K, 3, y_rot.data(), N);

        double max_rel = 0.0;
        for (int64_t t = 0; t < 3; ++t) {
            double max_y = 0.0, max_diff = 0.0;
            for (int64_t r = 0; r < N; ++r) {
                double ref_y = 0.0;
                for (int64_t c = 0; c < K; ++c) {
                    ref_y += (double) Worig[(size_t) (r * K + c)] * (double) x[(size_t) (t * K + c)];
                }
                max_y    = std::max(max_y, std::fabs(ref_y));
                max_diff = std::max(max_diff, std::fabs((double) y_rot[(size_t) (t * N + r)] - ref_y));
            }
            max_rel = std::max(max_rel, max_diff / std::max(max_y, 1e-6));
        }
        CHECK(max_rel < 1e-4);
    }
}

// ===============================================================================================================
// T3: FITQ 1.0 container validation & negative refusal tests (§11.1)

void test_container_conformance(const fs::path & tmp) {
    rng32 rng(0x55AA1234u);

    auto make_base_builder = [&]() {
        syn_fitq_builder b;
        b.add_signs("S.in", 32, 32, {0x12345678u}, 0);
        std::vector<uint32_t> st((32 / 16) * (32 / 16) * 32, 0x11223344u);
        std::vector<uint16_t> sr(32, q4::fp32_to_fp16(0.5f));
        b.add_packed("a.packed", q4::FITQ_T4, 32, 32, 0.125f, 32, 16, "S.in", st, sr, {0x87654321u}, "attn", 0);
        std::vector<uint8_t> u8(32 * 32, 140u);
        b.add_plain8("b.plain8", 32, 32, 32, 1, "S.in", u8, sr, {}, "head", -1);
        b.add_int8row("c.int8row", 4, 32, std::vector<uint8_t>(4 * 32, 129u),
                      std::vector<uint16_t>(4, q4::fp32_to_fp16(0.25f)));
        const uint32_t        sw = q4::fitq_packedrow_stride_words(q4::FITQ_T3P5, 160);
        std::vector<uint32_t> prs(2 * sw, 0u);
        for (uint32_t i = 0; i < 2 * sw; ++i) prs[i] = rng.next();
        zero_ring_pad_bits(q4::FITQ_T3P5, prs.data(), 160);
        zero_ring_pad_bits(q4::FITQ_T3P5, prs.data() + sw, 160);
        b.add_packedrow("d.packedrow", q4::FITQ_T3P5, 2, 160, 0.125f, prs,
                        std::vector<uint16_t>(2, q4::fp32_to_fp16(0.5f)));
        std::vector<uint8_t> bv = {0, 1, 1, 0};
        b.add_exact("e.bool", "BOOL", {4}, bv.data(), bv.size());
        return b;
    };

    // Valid container + folder open + full payload sha verification + source_files check
    const fs::path ok_dir = tmp / "ok_folder";
    fs::create_directories(ok_dir);
    const std::string cfg_txt = "{\"model_type\":\"qwen4_moe\"}";
    write_file_str(ok_dir / "config.json", cfg_txt);
    {
        syn_fitq_builder b = make_base_builder();
        b.source_files_json = "{\"config.json\":{\"bytes\":" + std::to_string(cfg_txt.size()) + ",\"sha256\":\"" +
                              q4::fitq_sha256_hex(cfg_txt.data(), cfg_txt.size()) + "\"}}";
        b.model_meta_json   = "{\"config_sha256\":\"" + q4::fitq_sha256_hex(cfg_txt.data(), cfg_txt.size()) +
                              "\",\"model_type\":\"qwen4_moe\"}";
        write_file_bytes(ok_dir / "model.fitq", b.build_bytes());
    }
    q4::fitq_open_options full_opt;
    full_opt.verify_payload_sha = true;
    auto ff = q4::fitq_file::open(ok_dir.string(), full_opt);
    CHECK(ff->records().size() == 6);
    CHECK(ff->verify_sibling_file("config.json", (ok_dir / "config.json").string()));

    // Corrupt sibling source_file -> must fail verification
    write_file_str(ok_dir / "config.json", cfg_txt + " ");
    EXPECT_THROW(ff->verify_sibling_file("config.json", (ok_dir / "config.json").string()), "source_files size mismatch");
    write_file_str(ok_dir / "config.json", "{\"model_type\":\"qwen4_mox\"}");
    EXPECT_THROW(ff->verify_sibling_file("config.json", (ok_dir / "config.json").string()), "source_files sha mismatch");
    write_file_str(ok_dir / "config.json", cfg_txt);

    // Folder ambiguity: 0 files and 2 files
    const fs::path empty_dir = tmp / "empty_folder";
    fs::create_directories(empty_dir);
    EXPECT_THROW(q4::fitq_file::open(empty_dir.string()), "empty folder");
    const fs::path two_dir = tmp / "two_folder";
    fs::create_directories(two_dir);
    write_file_bytes(two_dir / "a.fitq", make_base_builder().build_bytes());
    write_file_bytes(two_dir / "b.fitq", make_base_builder().build_bytes());
    EXPECT_THROW(q4::fitq_file::open(two_dir.string()), "two fitq files in folder");

    // Drafter pairing (unpinned OK, pinned OK, mismatched model_type / config_sha256 / weights_sha256 refused)
    {
        const std::string csha = q4::fitq_sha256_hex(cfg_txt.data(), cfg_txt.size());
        syn_fitq_builder  db   = make_base_builder();
        db.drafter_json = "{\"target\":{\"config_sha256\":\"" + csha + "\",\"model_type\":\"qwen4_moe\"}}";
        write_file_bytes(tmp / "draft_ok.fitq", db.build_bytes());
        auto df = q4::fitq_file::open((tmp / "draft_ok.fitq").string());
        df->check_drafter_for(*ff);

        db.drafter_json = "{\"target\":{\"config_sha256\":\"" + csha +
                          "\",\"model_type\":\"qwen4_moe\",\"weights_sha256\":\"" + ff->weights_sha256() + "\"}}";
        write_file_bytes(tmp / "draft_pin_ok.fitq", db.build_bytes());
        q4::fitq_file::open((tmp / "draft_pin_ok.fitq").string())->check_drafter_for(*ff);

        db.drafter_json = "{\"target\":{\"config_sha256\":\"" + csha +
                          "\",\"model_type\":\"qwen4_moe\",\"weights_sha256\":\"" + std::string(64, 'a') + "\"}}";
        write_file_bytes(tmp / "draft_pin_bad.fitq", db.build_bytes());
        EXPECT_THROW(q4::fitq_file::open((tmp / "draft_pin_bad.fitq").string())->check_drafter_for(*ff),
                     "pinned drafter weights_sha256 mismatch");

        db.drafter_json = "{\"target\":{\"config_sha256\":\"" + csha + "\",\"model_type\":\"other\"}}";
        write_file_bytes(tmp / "draft_mt_bad.fitq", db.build_bytes());
        EXPECT_THROW(q4::fitq_file::open((tmp / "draft_mt_bad.fitq").string())->check_drafter_for(*ff),
                     "drafter model_type mismatch");
    }

    // Binary container corruption tests
    const std::vector<uint8_t> good = make_base_builder().build_bytes();
    auto test_corrupt = [&](const std::string & tag, std::vector<uint8_t> mut, bool verify_payload = false) {
        const fs::path p = tmp / ("bad_" + tag + ".fitq");
        write_file_bytes(p, mut);
        q4::fitq_open_options o;
        o.verify_payload_sha = verify_payload;
        EXPECT_THROW(q4::fitq_file::open(p.string(), o), tag.c_str());
    };

    { auto m = good; m[0] = 'X'; test_corrupt("magic", m); }
    { auto m = good; m[4] = 2; test_corrupt("version", m); }
    { auto m = good; m[8] += 1; test_corrupt("hdr_align", m); }
    { auto m = good; m.pop_back(); test_corrupt("truncated", m); }
    { auto m = good; m.push_back(0); test_corrupt("trailing", m); }
    { auto m = good; m[m.size() - 1] ^= 1u; test_corrupt("payload_sha", m, true); }
    {
        // Flip one hex char of meta.signature in the header
        auto        m   = good;
        std::string s(m.begin() + 16, m.begin() + 16 + 2048);
        size_t      pos = s.find("\"signature\":\"");
        CHECK(pos != std::string::npos);
        m[16 + pos + 13] = (m[16 + pos + 13] == '0') ? '1' : '0';
        test_corrupt("signature", m);
    }

    // Partial refusal vs allow_partial
    {
        syn_fitq_builder pb = make_base_builder();
        pb.partial_json     = "{\"layers\":[0]}";
        const fs::path pp   = tmp / "partial.fitq";
        write_file_bytes(pp, pb.build_bytes());
        EXPECT_THROW(q4::fitq_file::open(pp.string()), "partial refused by default");
        q4::fitq_open_options ao;
        ao.allow_partial = true;
        auto pf          = q4::fitq_file::open(pp.string(), ao);
        CHECK(pf != nullptr);
    }

    // meta.sizes forbidden in 1.0 header
    {
        syn_fitq_builder sb = make_base_builder();
        sb.meta_extra       = "\"sizes\":{}";
        const fs::path sp   = tmp / "meta_sizes.fitq";
        write_file_bytes(sp, sb.build_bytes());
        EXPECT_THROW(q4::fitq_file::open(sp.string()), "meta.sizes forbidden");
    }

    // Malformed meta.names
    {
        syn_fitq_builder nb = make_base_builder();
        nb.names_json       = "\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\"";
        const fs::path np   = tmp / "bad_names.fitq";
        write_file_bytes(np, nb.build_bytes());
        EXPECT_THROW(q4::fitq_file::open(np.string()), "incomplete meta.names");
    }

    // Invalid BOOL byte, invalid s_row=0, non-zero packedrow pad bit, non-zero unused sign bit
    {
        syn_fitq_builder bb = make_base_builder();
        bb.records["e.bool"].parts["data"][0] = 2u;
        const fs::path bp = tmp / "bad_bool.fitq";
        write_file_bytes(bp, bb.build_bytes());
        EXPECT_THROW(q4::fitq_file::open(bp.string(), full_opt), "bad BOOL byte");
    }
    {
        syn_fitq_builder zb = make_base_builder();
        zb.records["a.packed"].parts["s_row"][0] = 0;
        zb.records["a.packed"].parts["s_row"][1] = 0;
        const fs::path zp = tmp / "bad_srow.fitq";
        write_file_bytes(zp, zb.build_bytes());
        EXPECT_THROW(q4::fitq_file::open(zp.string(), full_opt), "zero s_row");
    }
    {
        syn_fitq_builder pb = make_base_builder();
        // t3p5 ring 160 has 16 coarse pad bits in word 7 (bytes 28..29)
        pb.records["d.packedrow"].parts["streams"][28] |= 0x01u;
        const fs::path pp = tmp / "bad_padbit.fitq";
        write_file_bytes(pp, pb.build_bytes());
        EXPECT_THROW(q4::fitq_file::open(pp.string(), full_opt), "non-zero packedrow pad bit");
    }
    {
        syn_fitq_builder sb = make_base_builder();
        sb.add_signs("S.bad", 16, 16, {0x00010000u}, 0);  // bit 16 set in 16-bit sign vector
        const fs::path sp = tmp / "bad_signbits.fitq";
        write_file_bytes(sp, sb.build_bytes());
        EXPECT_THROW(q4::fitq_file::open(sp.string(), full_opt), "non-zero unused sign bit");
    }

    // Unknown record: skipped on open, refused by name when validated
    {
        syn_fitq_builder ub = make_base_builder();
        syn_record       ur;
        ur.extra_json     = "\"kind\":\"future_kind\",\"layer\":-1,\"role\":\"misc\",\"shape\":[4]";
        ur.parts["data"]  = {1, 2, 3, 4};
        ub.records["z.unknown"] = std::move(ur);
        const fs::path up = tmp / "unknown_rec.fitq";
        write_file_bytes(up, ub.build_bytes());
        auto uf = q4::fitq_file::open(up.string(), full_opt);
        CHECK(uf->skipped_unknown().size() == 1);
        const q4::fitq_record * urec = uf->record("z.unknown");
        CHECK(urec != nullptr && urec->kind == q4::fitq_kind::unknown);
        EXPECT_THROW(uf->validate_record(*urec), "unknown record refused when needed");
    }

    // Duplicate key rejected by strict JSON parser
    EXPECT_THROW(q4::fitq_parse_json("{\"a\":1,\"a\":2}", 13, "dup"), "duplicate JSON key");
}

// ===============================================================================================================
// T4: CPU generic == avx2 == avx512 bit-identity & A8 accuracy

void test_cpu_kernels() {
    const auto lanes = q4::cpu::available_lanes();
    CHECK(!lanes.empty());
    const q4::cpu::lane * gen = q4::cpu::lane_for(q4::cpu::isa::generic);
    CHECK(gen != nullptr);

    rng32 rng(0x9E3779B9u);

    // 1. Direct strip bit-identity across all available ISA lanes (including saturation stress +-127)
    const int64_t ks[]  = {16, 64, 512, 2048};
    const int64_t nts[] = {1, 2, 3, 4, 5, 7, 13};
    for (int8_t code = q4::FITQ_PLAIN8; code < q4::FITQ_N_CODES; ++code) {
        for (int64_t K : ks) {
            std::vector<uint8_t> strip;
            if (code == q4::FITQ_PLAIN8) {
                strip.resize((size_t) (16 * K));
                for (size_t i = 0; i < strip.size(); ++i) {
                    strip[i] = (i < 64) ? (uint8_t) ((i & 1) ? 255u : 0u) : (uint8_t) (rng.next() & 0xFFu);
                }
            } else {
                const size_t nw = (size_t) ((K / 16) * q4::fitq_code_spec(code)->W);
                strip.resize(nw * 4);
                for (size_t i = 0; i < nw; ++i) {
                    const uint32_t w = rng.next();
                    std::memcpy(strip.data() + 4 * i, &w, 4);
                }
            }
            for (int64_t nt : nts) {
                if (K > 512 && nt > 5) continue;
                std::vector<int8_t>  aq((size_t) (nt * K));
                std::vector<int32_t> xs((size_t) nt, 0);
                for (int64_t t = 0; t < nt; ++t) {
                    for (int64_t c = 0; c < K; ++c) {
                        int8_t v = 0;
                        if (t == 0 && c < 32) {
                            v = (c & 1) ? 127 : -127;  // saturation stress
                        } else if (t == 0 && c < 64) {
                            v = 127;
                        } else {
                            v = (int8_t) ((int32_t) (rng.next() % 255u) - 127);
                        }
                        aq[(size_t) (t * K + c)] = v;
                        xs[(size_t) t] += (int32_t) v;
                    }
                }
                std::vector<int32_t> ref_acc((size_t) (nt * 16));
                q4::cpu::fitq_strip(*gen, code, strip.data(), K, aq.data(), xs.data(), nt, ref_acc.data());

                for (const q4::cpu::lane * ln : lanes) {
                    if (ln == gen) continue;
                    std::vector<int32_t> got_acc((size_t) (nt * 16));
                    q4::cpu::fitq_strip(*ln, code, strip.data(), K, aq.data(), xs.data(), nt, got_acc.data());
                    CHECK(got_acc == ref_acc);
                }
            }
        }
    }

    // 2. Full fitq_matmul bit-identity across ISA lanes, T=1 vs batched, and accuracy vs exact FP32
    q4::thread_pool pool(4);
    const int64_t   N = 128, K = 512, T = 5;
    std::vector<uint32_t> sin((size_t) (K / 32)), sout((size_t) (N / 32));
    for (auto & v : sin) v = rng.next();
    for (auto & v : sout) v = rng.next();
    std::vector<uint16_t> srow((size_t) N);
    for (int64_t r = 0; r < N; ++r) srow[(size_t) r] = q4::fp32_to_fp16(rng.next_f32(0.05f, 0.4f));
    std::vector<float> x((size_t) (T * K));
    for (float & v : x) v = rng.next_f32(-1.0f, 1.0f);

    for (int8_t code = q4::FITQ_PLAIN8; code < q4::FITQ_N_CODES; ++code) {
        q4::fitq_matrix_desc md;
        md.code      = code;
        md.rot_in    = 512;
        md.rot_out   = 128;
        md.n_in      = K;
        md.n_out     = N;
        md.raw_n_out = N;
        md.unit      = (code == q4::FITQ_PLAIN8) ? 1.0f : 0.0625f;
        md.centre256 = (code == q4::FITQ_PLAIN8) ? 32768 : q4::fitq_code_spec(code)->centre256;
        md.s_row     = srow.data();
        md.in_signs  = sin.data();
        md.out_signs = sout.data();

        std::vector<uint8_t> raw;
        if (code == q4::FITQ_PLAIN8) {
            raw.resize((size_t) (N * K));
            for (auto & b : raw) b = (uint8_t) (rng.next() & 0xFFu);
        } else {
            const size_t nw = (size_t) ((N / 16) * (K / 16) * q4::fitq_code_spec(code)->W);
            raw.resize(nw * 4);
            for (size_t i = 0; i < nw; ++i) {
                const uint32_t w = rng.next();
                std::memcpy(raw.data() + 4 * i, &w, 4);
            }
        }
        md.streams       = raw.data();
        md.streams_bytes = raw.size();

        std::vector<float> y_f32((size_t) (T * N)), y_gen((size_t) (T * N));
        q4::fitq_matmul_f32(&pool, md, x.data(), K, T, y_f32.data(), N);
        q4::cpu::fitq_matmul(*gen, &pool, md, x.data(), K, T, y_gen.data(), N);

        // Compare A8 vs exact FP32 (should be within ~1% L2)
        double err2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < y_f32.size(); ++i) {
            const double d = (double) y_gen[i] - (double) y_f32[i];
            err2 += d * d;
            ref2 += (double) y_f32[i] * (double) y_f32[i];
        }
        const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-12));
        CHECK(rel_l2 < 0.02);

        // Bit-identical across all ISA lanes AND T=1 vs batched T=5
        for (const q4::cpu::lane * ln : lanes) {
            std::vector<float> y_ln((size_t) (T * N));
            q4::cpu::fitq_matmul(*ln, &pool, md, x.data(), K, T, y_ln.data(), N);
            CHECK(std::memcmp(y_ln.data(), y_gen.data(), y_gen.size() * sizeof(float)) == 0);

            std::vector<float> y_one((size_t) N);
            q4::cpu::fitq_matmul(*ln, &pool, md, x.data() + 2 * K, K, 1, y_one.data(), N);
            CHECK(std::memcmp(y_one.data(), y_gen.data() + 2 * N, (size_t) N * sizeof(float)) == 0);
        }
    }
}

// Exhaustive cross-ISA bit-identity check: every vector path vs generic scalar reference across every code
// (t2..t6 and plain8), random + boundary tiles, odd shapes, verify-window batch sizes (1..17), and all rotation
// and layout adapter settings (rot_in, rot_out, rows_map, in_perm).
void test_cpu_fitq_exhaustive_parity() {
    const auto lanes = q4::cpu::available_lanes();
    const q4::cpu::lane * gen = q4::cpu::lane_for(q4::cpu::isa::generic);
    CHECK(gen != nullptr);

    rng32 rng(0x517CC1B7u);

    // 1. Strip-level parity across odd K multiples of 16, batch sizes 1..17, and boundary + random tile patterns.
    const int64_t ks[]  = {16, 32, 48, 80, 112, 240, 528};
    const int64_t nts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 16, 17};
    for (int8_t code = q4::FITQ_PLAIN8; code < q4::FITQ_N_CODES; ++code) {
        for (int64_t K : ks) {
            const size_t nbytes = (code == q4::FITQ_PLAIN8)
                                      ? (size_t) (16 * K)
                                      : (size_t) ((K / 16) * q4::fitq_code_spec(code)->W * 4);
            std::vector<uint8_t> strip(nbytes);
            for (int pat = 0; pat < 3; ++pat) {
                if (pat == 0) {
                    std::fill(strip.begin(), strip.end(), (uint8_t) 0x00u);
                } else if (pat == 1) {
                    std::fill(strip.begin(), strip.end(), (uint8_t) 0xFFu);
                } else {
                    for (size_t i = 0; i < nbytes; ++i) {
                        strip[i] = (uint8_t) (rng.next() & 0xFFu);
                    }
                }
                for (int64_t nt : nts) {
                    if (pat < 2 && (K > 80 || (nt != 1 && nt != 8 && nt != 9))) continue;
                    if (K > 240 && nt > 9) continue;
                    std::vector<int8_t>  aq((size_t) (nt * K));
                    std::vector<int32_t> xs((size_t) nt, 0);
                    for (int64_t t = 0; t < nt; ++t) {
                        int32_t s = 0;
                        for (int64_t c = 0; c < K; ++c) {
                            int8_t v = 0;
                            if (pat == 1 && (t & 1) == 0) {
                                v = (c & 1) ? 127 : -127;
                            } else if (pat == 1) {
                                v = 127;
                            } else {
                                v = (int8_t) ((int32_t) (rng.next() % 255u) - 127);
                            }
                            aq[(size_t) (t * K + c)] = v;
                            s += (int32_t) v;
                        }
                        xs[(size_t) t] = s;
                    }
                    std::vector<int32_t> ref_acc((size_t) (nt * 16));
                    q4::cpu::fitq_strip(*gen, code, strip.data(), K, aq.data(), xs.data(), nt, ref_acc.data());
                    for (const q4::cpu::lane * ln : lanes) {
                        if (ln == gen) continue;
                        std::vector<int32_t> got_acc((size_t) (nt * 16));
                        q4::cpu::fitq_strip(*ln, code, strip.data(), K, aq.data(), xs.data(), nt, got_acc.data());
                        CHECK(got_acc == ref_acc);
                    }
                }
            }
        }
    }

    // 2. Matrix-level parity across all rotation settings (rot_in, rot_out), odd shapes, rows_map, and in_perm.
    struct rot_case {
        int64_t N;
        int64_t K;
        int32_t rot_in;
        int32_t rot_out;
        int64_t T;
        bool    use_rows_map;
        bool    use_in_perm;
    };
    const rot_case cases[] = {
        { 48,   80,    1,   1, 5, false, false},
        { 48,   80,   16,   1, 8, false, false},
        { 48,   80,   16,  16, 9, true,  true },
        { 96,  112,   16,  32, 7, true,  false},
        { 64,  128,   32,  16, 8, false, true },
        {128,  256,   64,  64, 5, true,  true },
        {128,  256,  128,   1, 8, false, false},
        {256,  512,  256, 128, 9, true,  false},
        {128, 2048, 2048, 128, 8, false, true },
    };

    q4::thread_pool pool(4);
    for (const rot_case & rc : cases) {
        std::vector<uint32_t> sin((size_t) std::max<int64_t>(1, (rc.K + 31) / 32));
        std::vector<uint32_t> sout((size_t) std::max<int64_t>(1, (rc.N + 31) / 32));
        for (auto & v : sin) v = rng.next();
        for (auto & v : sout) v = rng.next();
        std::vector<uint16_t> srow((size_t) rc.N);
        for (int64_t r = 0; r < rc.N; ++r) {
            srow[(size_t) r] = q4::fp32_to_fp16(rng.next_f32(0.05f, 0.5f));
        }
        std::vector<float> x((size_t) (rc.T * rc.K));
        for (float & v : x) v = rng.next_f32(-1.5f, 1.5f);

        const int32_t rb = std::max<int32_t>(rc.rot_out, 16);
        std::vector<int32_t> rmap((size_t) (rc.N / rb));
        for (size_t i = 0; i < rmap.size(); ++i) rmap[i] = (int32_t) (rmap.size() - 1 - i);
        std::vector<int32_t> iperm((size_t) rc.K);
        for (int64_t i = 0; i < rc.K; ++i) iperm[(size_t) i] = (int32_t) ((i * 7 + 3) % rc.K);

        for (int8_t code = q4::FITQ_PLAIN8; code < q4::FITQ_N_CODES; ++code) {
            q4::fitq_matrix_desc md;
            md.code      = code;
            md.rot_in    = rc.rot_in;
            md.rot_out   = rc.rot_out;
            md.n_in      = rc.K;
            md.n_out     = rc.N;
            md.raw_n_out = rc.N;
            md.unit      = (code == q4::FITQ_PLAIN8) ? 1.0f : 0.0625f;
            md.centre256 = (code == q4::FITQ_PLAIN8) ? 32768 : q4::fitq_code_spec(code)->centre256;
            md.s_row     = srow.data();
            md.in_signs  = rc.rot_in > 1 ? sin.data() : nullptr;
            md.out_signs = rc.rot_out > 1 ? sout.data() : nullptr;
            md.rows_map  = rc.use_rows_map ? rmap.data() : nullptr;
            md.row_block = rc.use_rows_map ? rb : 0;
            md.in_perm   = rc.use_in_perm ? iperm.data() : nullptr;

            std::vector<uint8_t> raw;
            if (code == q4::FITQ_PLAIN8) {
                raw.resize((size_t) (rc.N * rc.K));
                for (auto & b : raw) b = (uint8_t) (rng.next() & 0xFFu);
            } else {
                const size_t nw = (size_t) ((rc.N / 16) * (rc.K / 16) * q4::fitq_code_spec(code)->W);
                raw.resize(nw * 4);
                for (size_t i = 0; i < nw; ++i) {
                    const uint32_t w = rng.next();
                    std::memcpy(raw.data() + 4 * i, &w, 4);
                }
            }
            md.streams       = raw.data();
            md.streams_bytes = raw.size();

            std::vector<float> y_gen((size_t) (rc.T * rc.N));
            q4::cpu::fitq_matmul(*gen, &pool, md, x.data(), rc.K, rc.T, y_gen.data(), rc.N);

            for (const q4::cpu::lane * ln : lanes) {
                if (ln == gen) continue;
                std::vector<float> y_ln((size_t) (rc.T * rc.N));
                q4::cpu::fitq_matmul(*ln, &pool, md, x.data(), rc.K, rc.T, y_ln.data(), rc.N);
                CHECK(std::memcmp(y_ln.data(), y_gen.data(), y_gen.size() * sizeof(float)) == 0);

                // Single-token decode must match the corresponding row of the batched call bit for bit.
                const int64_t pick = rc.T - 1;
                std::vector<float> y_one((size_t) rc.N);
                q4::cpu::fitq_matmul(*ln, &pool, md, x.data() + pick * rc.K, rc.K, 1, y_one.data(), rc.N);
                CHECK(std::memcmp(y_one.data(), y_gen.data() + pick * rc.N, (size_t) rc.N * sizeof(float)) == 0);
            }
        }
    }
}

// ===============================================================================================================
// T5: Sharded FITQ PLE table & q4_ple_cache

void test_ple_table_and_cache() {
    rng32 rng(0xCAFEBABEu);
    const int32_t d = 160;  // exercises tail rings with pad bits!

    q4::fitq_table_desc tab;
    tab.head_dim = d;

    struct shard_mem {
        std::vector<uint8_t>  data;
        std::vector<uint16_t> scale;
    };
    std::vector<shard_mem> mems(4);
    const int8_t           codes[4] = {q4::FITQ_T2P5, q4::FITQ_T3P5, q4::FITQ_T4, q4::FITQ_PLAIN8};
    uint64_t               cur_row  = 0;

    for (int s = 0; s < 4; ++s) {
        const uint64_t nr = (s == 3) ? 12 : 16;
        mems[(size_t) s].scale.resize((size_t) nr);
        for (uint64_t r = 0; r < nr; ++r) {
            mems[(size_t) s].scale[(size_t) r] = q4::fp32_to_fp16(rng.next_f32(0.05f, 0.5f));
        }
        q4::fitq_table_shard sh;
        sh.code      = codes[s];
        sh.row_start = cur_row;
        sh.n_rows    = nr;
        sh.head_dim  = d;
        sh.unit      = (codes[s] == q4::FITQ_PLAIN8) ? 1.0f : 0.125f;
        sh.centre256 = (codes[s] == q4::FITQ_PLAIN8) ? 32768 : q4::fitq_code_spec(codes[s])->centre256;
        if (codes[s] == q4::FITQ_PLAIN8) {
            sh.row_bytes = (uint64_t) d;
            mems[(size_t) s].data.resize((size_t) (nr * sh.row_bytes));
            for (auto & b : mems[(size_t) s].data) b = (uint8_t) (rng.next() & 0xFFu);
        } else {
            sh.row_words = q4::fitq_packedrow_stride_words(codes[s], d);
            sh.row_bytes = (uint64_t) sh.row_words * 4ull;
            mems[(size_t) s].data.resize((size_t) (nr * sh.row_bytes));
            for (uint64_t r = 0; r < nr; ++r) {
                std::vector<uint32_t> rw(sh.row_words);
                for (uint32_t i = 0; i < sh.row_words; ++i) rw[i] = rng.next();
                zero_ring_pad_bits(codes[s], rw.data(), d);
                std::memcpy(mems[(size_t) s].data.data() + r * sh.row_bytes, rw.data(), (size_t) sh.row_bytes);
            }
        }
        sh.data           = mems[(size_t) s].data.data();
        sh.scale          = mems[(size_t) s].scale.data();
        tab.max_row_bytes = std::max(tab.max_row_bytes, sh.row_bytes);
        cur_row += nr;
        tab.shards.push_back(sh);
    }
    tab.total_rows     = cur_row;  // 60 rows
    tab.uniform_stride = 16;

    q4_ple_table pt;
    pt.fitq      = &tab;
    pt.n_rows    = tab.total_rows;
    pt.type      = q4::T_FITQ_TABLE;
    pt.head_dim  = d;
    pt.row_bytes = 8ull + tab.max_row_bytes;

    std::vector<uint32_t> query = {0, 15, 16, 31, 32, 47, 48, 59, 15, 48, 7, 23, 39, 55};
    std::vector<float>    ref(query.size() * (size_t) d);
    for (size_t i = 0; i < query.size(); ++i) {
        tab.decode_row(query[i], ref.data() + i * (size_t) d);
    }

    q4::thread_pool pool(4);
    for (uint64_t cap : {uint64_t(0), uint64_t(8), uint64_t(100)}) {
        q4_ple_cache       cache(pt, cap, /*background=*/false);
        std::vector<float> got(query.size() * (size_t) d);
        cache.gather(query.data(), query.size(), got.data(), true, &pool);
        CHECK(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0);
        CHECK(cache.check().empty());
    }
}

// ===============================================================================================================
// T6: End-to-end synthetic Qwen4-MoE FITQ checkpoint -> model::load + ref_engine + cpu_backend

void test_synthetic_qwen4_fitq_model(const fs::path & tmp) {
    rng32 rng(0xFEEDFACEu);
    const fs::path mdir = tmp / "mini_qwen4_fitq";
    fs::create_directories(mdir);

    // Mini Qwen4-MoE geometry (all dims multiples of 16, Hv=4 > Hk=2 to exercise GDN value-head reorder!)
    const int64_t V = 64, E = 64, hc = 4, hc_dim = E * hc, hc_lr = 16;
    const int64_t n_head = 2, n_head_kv = 1, hd = 32, nq = n_head * hd, nkv = n_head_kv * hd;
    const int64_t idx_heads = 2, idx_dim = 16, idx_budget = 8, idx_ratio = 2;
    const int64_t S = 16, Hk = 2, Hv = 4, kd = S * Hk, vd = S * Hv, cd = 2 * kd + vd, d_conv = 4;
    const int64_t n_expert = 4, n_used = 2, n_ff = 32, n_ff_sh = 32;
    const int64_t ple_ngram = 3, ple_hpg = 1, ple_heads = 2, ple_hd = 32, ple_conv_k = 4;  // 2*32 == 64 == E
    const int64_t n_layers = 2;  // layer 0: linear_attention + PLE; layer 1: full_attention (QSA); + MTP layer

    auto make_bf16 = [&](int64_t n, float scale) {
        std::vector<uint16_t> out((size_t) n);
        for (int64_t i = 0; i < n; ++i) out[(size_t) i] = q4::fp32_to_bf16(rng.next_f32(-scale, scale));
        return out;
    };

    syn_fitq_builder b;

    auto add_bf16 = [&](const std::string & name, const std::vector<int64_t> & shape, float scale,
                        const std::string & role, int layer) {
        int64_t nel = 1;
        for (int64_t d : shape) nel *= d;
        auto buf = make_bf16(nel, scale);
        b.add_exact(name, "BF16", shape, buf.data(), buf.size() * 2, role, layer);
    };

    auto add_rand_signs = [&](const std::string & name, int64_t n, int32_t blk, int layer) {
        const size_t nw = (size_t) ((n + 31) / 32);
        std::vector<uint32_t> bits(nw);
        for (size_t i = 0; i < nw; ++i) bits[i] = rng.next();
        if (n & 31) bits.back() &= ((1u << (n & 31)) - 1u);
        b.add_signs(name, n, blk, bits, layer);
    };

    auto add_rand_packed = [&](const std::string & name, int8_t code, int64_t N, int64_t K, int32_t ri, int32_t ro,
                               const std::string & sin_name, const std::string & role, int layer) {
        const q4::fitq_code_info * ci = q4::fitq_code_spec(code);
        const size_t               nw = (size_t) ((N / 16) * (K / 16) * ci->W);
        std::vector<uint32_t>      st(nw);
        for (size_t i = 0; i < nw; ++i) st[i] = rng.next();
        std::vector<uint16_t> sr((size_t) N);
        for (int64_t r = 0; r < N; ++r) sr[(size_t) r] = q4::fp32_to_fp16(rng.next_f32(0.02f, 0.08f));
        std::vector<uint32_t> os;
        if (ro > 1) {
            os.resize((size_t) ((N + 31) / 32));
            for (auto & v : os) v = rng.next();
            if (N & 31) os.back() &= ((1u << (N & 31)) - 1u);
        }
        b.add_packed(name, code, N, K, 0.0625f, ri, ro, sin_name, st, sr, os, role, layer);
    };

    auto add_rand_plain8 = [&](const std::string & name, int64_t N, int64_t K, int32_t ri, int32_t ro,
                               const std::string & sin_name, const std::string & role, int layer) {
        std::vector<uint8_t> u8((size_t) (N * K));
        for (auto & v : u8) v = (uint8_t) (rng.next() & 0xFFu);
        std::vector<uint16_t> sr((size_t) N);
        for (int64_t r = 0; r < N; ++r) sr[(size_t) r] = q4::fp32_to_fp16(rng.next_f32(0.002f, 0.01f));
        std::vector<uint32_t> os;
        if (ro > 1) {
            os.resize((size_t) ((N + 31) / 32));
            for (auto & v : os) v = rng.next();
            if (N & 31) os.back() &= ((1u << (N & 31)) - 1u);
        }
        b.add_plain8(name, N, K, ri, ro, sin_name, u8, sr, os, role, layer);
    };

    // Global embedding (int8row) & head (plain8) & final HC mixer
    {
        std::vector<uint8_t>  eu8((size_t) (V * E));
        std::vector<uint16_t> esc((size_t) V);
        for (auto & v : eu8) v = (uint8_t) (rng.next() & 0xFFu);
        for (int64_t r = 0; r < V; ++r) esc[(size_t) r] = q4::fp32_to_fp16(0.01f);
        b.add_int8row("model.language_model.embed_tokens.weight", V, E, eu8, esc, "embedding", -1);
    }
    add_rand_signs("HEAD.in.lm_head", E, (int32_t) E, -1);
    add_rand_plain8("lm_head.weight", V, E, (int32_t) E, 1, "HEAD.in.lm_head", "head", -1);
    add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", {hc_dim}, 0.1f, "mixer_final", -1);
    add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {hc_lr, hc_dim}, 0.05f,
             "mixer_final", -1);
    add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", {hc_dim, hc_lr}, 0.05f,
             "mixer_final", -1);

    auto add_layer_tensors = [&](const std::string & hpre, const std::string & spre, int layer_num, bool is_recr,
                                 bool is_ple) {
        add_bf16(hpre + "attn_hyper_connection.hc_norm.weight", {hc_dim}, 0.1f, "norms", layer_num);
        add_bf16(hpre + "attn_hyper_connection.input_mix_weight_down.weight", {hc_lr, hc_dim}, 0.05f, "mixer", layer_num);
        add_bf16(hpre + "attn_hyper_connection.input_mix_weight_up.weight", {hc_dim, hc_lr}, 0.05f, "mixer", layer_num);
        add_bf16(hpre + "attn_hyper_connection.block_inject_weight.weight", {hc, hc_dim}, 0.05f, "mixer_inject",
                 layer_num);
        add_bf16(hpre + "mlp_hyper_connection.hc_norm.weight", {hc_dim}, 0.1f, "norms", layer_num);
        add_bf16(hpre + "mlp_hyper_connection.input_mix_weight_down.weight", {hc_lr, hc_dim}, 0.05f, "mixer", layer_num);
        add_bf16(hpre + "mlp_hyper_connection.input_mix_weight_up.weight", {hc_dim, hc_lr}, 0.05f, "mixer", layer_num);
        add_bf16(hpre + "mlp_hyper_connection.block_inject_weight.weight", {hc, hc_dim}, 0.05f, "mixer_inject",
                 layer_num);

        if (is_recr) {
            add_rand_signs(spre + "in.qkv", E, (int32_t) E, layer_num);
            add_rand_signs(spre + "in.out", vd, (int32_t) vd, layer_num);
            add_rand_packed(hpre + "linear_attn.in_proj_qkv.weight", q4::FITQ_T6, cd, E, (int32_t) E, (int32_t) S,
                            spre + "in.qkv", "linear_attn", layer_num);
            add_rand_packed(hpre + "linear_attn.in_proj_z.weight", q4::FITQ_T5, vd, E, (int32_t) E, (int32_t) S,
                            spre + "in.qkv", "linear_attn", layer_num);
            add_bf16(hpre + "linear_attn.in_proj_a.weight", {Hv, E}, 0.05f, "linear_gate", layer_num);
            add_bf16(hpre + "linear_attn.in_proj_b.weight", {Hv, E}, 0.05f, "linear_gate", layer_num);
            add_rand_plain8(hpre + "linear_attn.out_proj.weight", E, vd, (int32_t) vd, (int32_t) S, spre + "in.out",
                            "linear_attn", layer_num);
            add_bf16(hpre + "linear_attn.conv1d.weight", {cd, 1, d_conv}, 0.05f, "exact_misc", layer_num);
            add_bf16(hpre + "linear_attn.dt_bias", {Hv}, 0.1f, "exact_misc", layer_num);
            add_bf16(hpre + "linear_attn.A_log", {Hv}, 0.5f, "exact_misc", layer_num);
            std::vector<uint16_t> sn((size_t) S, q4::fp32_to_bf16(0.95f));
            b.add_exact(hpre + "linear_attn.norm.weight", "BF16", {S}, sn.data(), sn.size() * 2, "norms", layer_num);
        } else {
            add_rand_signs(spre + "in.attn", E, (int32_t) E, layer_num);
            add_rand_signs(spre + "in.o", nq, (int32_t) nq, layer_num);
            add_rand_packed(hpre + "self_attn.q_proj.weight", q4::FITQ_T6, 2 * nq, E, (int32_t) E, 16,
                            spre + "in.attn", "attn", layer_num);
            add_rand_packed(hpre + "self_attn.k_proj.weight", q4::FITQ_T4, nkv, E, (int32_t) E, 16, spre + "in.attn",
                            "attn", layer_num);
            add_rand_packed(hpre + "self_attn.v_proj.weight", q4::FITQ_T4, nkv, E, (int32_t) E, 16, spre + "in.attn",
                            "attn", layer_num);
            add_rand_plain8(hpre + "self_attn.o_proj.weight", E, nq, (int32_t) nq, 16, spre + "in.o", "attn", layer_num);
            add_bf16(hpre + "self_attn.q_norm.weight", {hd}, 0.1f, "norms", layer_num);
            add_bf16(hpre + "self_attn.k_norm.weight", {hd}, 0.1f, "norms", layer_num);
            // Packed index_qk_proj (exercises zero-copy rows_map Q/K split!)
            add_rand_packed(hpre + "self_attn.indexer.index_qk_proj.weight", q4::FITQ_T4,
                            idx_heads * idx_dim + idx_dim, E, (int32_t) E, (int32_t) idx_dim, spre + "in.attn",
                            "indexer", layer_num);
            add_bf16(hpre + "self_attn.indexer.q_layernorm.weight", {idx_dim}, 0.1f, "norms", layer_num);
            add_bf16(hpre + "self_attn.indexer.k_layernorm.weight", {idx_dim}, 0.1f, "norms", layer_num);
        }

        if (is_ple) {
            add_bf16(hpre + "ple.key_proj.weight", {hc_dim, E}, 0.05f, "ple_proj", layer_num);
            add_bf16(hpre + "ple.value_proj.weight", {E, E}, 0.05f, "ple_proj", layer_num);
            add_bf16(hpre + "ple.norm_key.weight", {hc_dim}, 0.1f, "norms", layer_num);
            add_bf16(hpre + "ple.norm_query.weight", {hc_dim}, 0.1f, "norms", layer_num);
            add_bf16(hpre + "ple.norm_conv.weight", {hc_dim}, 0.1f, "norms", layer_num);
            add_bf16(hpre + "ple.conv1d.weight", {hc_dim, 1, ple_conv_k}, 0.05f, "exact_misc", layer_num);

            const int64_t mults[3] = {101, 211, 307};
            const int64_t offs[2]  = {0, 32};
            const int64_t vsz[2]   = {32, 32};
            b.add_exact(hpre + "ple.ple_embedding.layer_multipliers", "I64", {3}, mults, sizeof(mults), "table_const",
                        layer_num);
            b.add_exact(hpre + "ple.ple_embedding.ngram_heads_offsets", "I64", {2}, offs, sizeof(offs), "table_const",
                        layer_num);
            b.add_exact(hpre + "ple.ple_embedding.ngram_heads_vocab_sizes", "I64", {2}, vsz, sizeof(vsz), "table_const",
                        layer_num);
            // 4 packedrow shards of 16 rows x 32 values = 64 total rows
            const uint32_t sw = q4::fitq_packedrow_stride_words(q4::FITQ_T4, (int32_t) ple_hd);
            for (int sh = 0; sh < 4; ++sh) {
                std::vector<uint32_t> prs(16 * sw);
                for (auto & v : prs) v = rng.next();
                std::vector<uint16_t> psc(16, q4::fp32_to_fp16(0.05f));
                b.add_packedrow(hpre + "ple.ple_embedding.ngram_embedding.shard_" + std::to_string(sh) + ".weight",
                                q4::FITQ_T4, 16, ple_hd, 0.0625f, prs, psc, "table", layer_num);
            }
        }

        // MoE router, shared expert (BF16), and mixed-code routed experts (t2, t3, t3p5, t4)
        add_bf16(hpre + "mlp.gate.weight", {n_expert, E}, 0.05f, "router", layer_num);
        add_bf16(hpre + "mlp.shared_expert_gate.weight", {1, E}, 0.05f, "router", layer_num);
        add_bf16(hpre + "mlp.shared_expert.gate_proj.weight", {n_ff_sh, E}, 0.05f, "shared", layer_num);
        add_bf16(hpre + "mlp.shared_expert.up_proj.weight", {n_ff_sh, E}, 0.05f, "shared", layer_num);
        add_bf16(hpre + "mlp.shared_expert.down_proj.weight", {E, n_ff_sh}, 0.05f, "shared", layer_num);

        add_rand_signs(spre + "in.exp_gu", E, (int32_t) E, layer_num);
        const int8_t ecodes[4] = {q4::FITQ_T2, q4::FITQ_T3, q4::FITQ_T3P5, q4::FITQ_T4};
        for (int64_t e = 0; e < n_expert; ++e) {
            const std::string ep = hpre + "mlp.experts." + std::to_string(e) + ".";
            const std::string ds = spre + "in.exp_dn." + std::to_string(e);
            add_rand_signs(ds, n_ff, (int32_t) n_ff, layer_num);
            add_rand_packed(ep + "gate_up", ecodes[e & 3], 2 * n_ff, E, (int32_t) E, 16, spre + "in.exp_gu", "experts",
                            layer_num);
            add_rand_packed(ep + "down", ecodes[(e + 1) & 3], E, n_ff, (int32_t) n_ff, 16, ds, "experts", layer_num);
        }
    };

    add_layer_tensors("model.language_model.layers.0.", "L0.", 0, /*is_recr=*/true, /*is_ple=*/true);
    add_layer_tensors("model.language_model.layers.1.", "L1.", 1, /*is_recr=*/false, /*is_ple=*/false);

    // MTP block with split fc_embedding / fc_hidden
    add_layer_tensors("mtp.layers.0.", "MTP.", -1, /*is_recr=*/false, /*is_ple=*/false);
    add_rand_signs("MTP.in.fc_e", E, (int32_t) E, -1);
    add_rand_signs("MTP.in.fc_h", E, (int32_t) E, -1);
    add_rand_packed("mtp.fc_embedding.weight", q4::FITQ_T4, E, E, (int32_t) E, 16, "MTP.in.fc_e", "mtp", -1);
    add_rand_packed("mtp.fc_hidden.weight", q4::FITQ_T4, E, E, (int32_t) E, 16, "MTP.in.fc_h", "mtp", -1);
    add_bf16("mtp.pre_fc_norm_embedding.weight", {E}, 0.1f, "mtp", -1);
    add_bf16("mtp.pre_fc_norm_hidden.weight", {hc_dim}, 0.1f, "mtp", -1);
    add_bf16("mtp.hyper_connection_mixer.hc_norm.weight", {hc_dim}, 0.1f, "mtp", -1);
    add_bf16("mtp.hyper_connection_mixer.input_mix_weight_down.weight", {hc_lr, hc_dim}, 0.05f, "mtp", -1);
    add_bf16("mtp.hyper_connection_mixer.input_mix_weight_up.weight", {hc_dim, hc_lr}, 0.05f, "mtp", -1);

    // Config JSON (nested text_config like real Qwen4-35B-A3B FITQ checkpoints)
    std::ostringstream cfg;
    cfg << "{\"model_type\":\"qwen4_moe\",\"text_config\":{"
        << "\"vocab_size\":" << V << ",\"max_position_embeddings\":1024,\"hidden_size\":" << E
        << ",\"num_hidden_layers\":" << n_layers << ",\"rms_norm_eps\":1e-06"
        << ",\"num_experts\":" << n_expert << ",\"num_experts_per_tok\":" << n_used
        << ",\"moe_intermediate_size\":" << n_ff << ",\"shared_expert_intermediate_size\":" << n_ff_sh
        << ",\"num_attention_heads\":" << n_head << ",\"num_key_value_heads\":" << n_head_kv
        << ",\"head_dim\":" << hd << ",\"hc_count\":" << hc << ",\"hc_lowrank\":" << hc_lr
        << ",\"linear_conv_kernel_dim\":" << d_conv << ",\"linear_key_head_dim\":" << S
        << ",\"linear_value_head_dim\":" << S << ",\"linear_num_key_heads\":" << Hk
        << ",\"linear_num_value_heads\":" << Hv << ",\"indexer_n_heads\":" << idx_heads
        << ",\"indexer_head_dim\":" << idx_dim << ",\"indexer_budget\":" << idx_budget
        << ",\"indexer_compress_ratio\":" << idx_ratio
        << ",\"partial_rotary_factor\":0.5,\"rope_parameters\":{\"mrope_section\":[4,2,2],\"rope_theta\":10000}"
        << ",\"layer_types\":[\"linear_attention\",\"full_attention\"]"
        << ",\"ngram_size\":" << ple_ngram << ",\"heads_per_ngram\":" << ple_hpg
        << ",\"ple_conv_kernel_size\":" << ple_conv_k << ",\"ple_embed_dim\":" << (ple_heads * ple_hd)
        << ",\"ple_layer_ids\":[1],\"eos_token_id\":63,\"bos_token_id\":63}}";
    const std::string cfg_s = cfg.str();
    write_file_str(mdir / "config.json", cfg_s);

    // Tokenizer JSON + chat_template.jinja
    std::ostringstream tok;
    tok << "{\"model\":{\"vocab\":{";
    for (int i = 0; i < V; ++i) {
        tok << (i ? "," : "") << "\"t" << i << "\":" << i;
    }
    tok << "}},\"added_tokens\":[{\"id\":63,\"content\":\"<|im_end|>\",\"special\":true}]}";
    const std::string tok_s  = tok.str();
    const std::string tmpl_s = "{{ messages[0].content }}";
    write_file_str(mdir / "tokenizer.json", tok_s);
    write_file_str(mdir / "chat_template.jinja", tmpl_s);

    b.model_meta_json = "{\"config\":" + cfg_s + ",\"config_sha256\":\"" +
                        q4::fitq_sha256_hex(cfg_s.data(), cfg_s.size()) + "\",\"model_type\":\"qwen4_moe\"}";
    b.source_files_json = "{\"chat_template.jinja\":{\"bytes\":" + std::to_string(tmpl_s.size()) + ",\"sha256\":\"" +
                          q4::fitq_sha256_hex(tmpl_s.data(), tmpl_s.size()) + "\"}," +
                          "\"config.json\":{\"bytes\":" + std::to_string(cfg_s.size()) + ",\"sha256\":\"" +
                          q4::fitq_sha256_hex(cfg_s.data(), cfg_s.size()) + "\"}," +
                          "\"tokenizer.json\":{\"bytes\":" + std::to_string(tok_s.size()) + ",\"sha256\":\"" +
                          q4::fitq_sha256_hex(tok_s.data(), tok_s.size()) + "\"}}";
    write_file_bytes(mdir / "model.fitq", b.build_bytes());

    // Load via q4::model::load(folder)
    auto model = q4::model::load(mdir.string());
    CHECK(model != nullptr);
    CHECK(model->has_mtp());
    CHECK(model->hp().has_ple());
    CHECK(model->hp().n_layer == 2);
    CHECK(model->hp().n_vocab == V);
    CHECK(model->hp().ple_layers.size() == 1 && model->hp().ple_layers[0] == 0);
    CHECK(model->w().ple_tok_embd != nullptr && model->w().ple_tok_embd->type == q4::T_FITQ_TABLE);

    // Check q4_ple_table_of + q4_ple_cache directly on the loaded model
    {
        q4_ple_table pt = q4_ple_table_of(*model);
        CHECK(pt.type == q4::T_FITQ_TABLE && pt.n_rows == 64 && pt.head_dim == ple_hd);
        q4_ple_cache       cache(pt, 16, false);
        const uint32_t     rows[4] = {0, 17, 33, 63};
        std::vector<float> g1(4 * (size_t) ple_hd), g2(4 * (size_t) ple_hd);
        cache.gather(rows, 4, g1.data(), true, nullptr);
        for (int i = 0; i < 4; ++i) {
            pt.fitq->decode_row(rows[i], g2.data() + (size_t) i * (size_t) ple_hd);
        }
        CHECK(std::memcmp(g1.data(), g2.data(), g1.size() * sizeof(float)) == 0);
        CHECK(cache.check().empty());
    }

    // Run exact FP32 reference (cpu_lane = false)
    const std::vector<int32_t> prompt = {1, 5, 12, 7, 22, 3};
    q4::ref_options            ro_f32;
    ro_f32.n_threads = 2;
    ro_f32.mtp       = true;
    ro_f32.cpu_lane  = false;
    q4::ref_engine eng_f32(*model, ro_f32);
    const int32_t  s_f32    = eng_f32.seq_new();
    auto           log_f32  = eng_f32.forward_tokens(s_f32, prompt, q4::ref_logits::last);
    CHECK(log_f32.size() == (size_t) V);
    bool all_fin = true;
    for (float v : log_f32) {
        if (!std::isfinite(v)) all_fin = false;
    }
    CHECK(all_fin);

    // MTP step on FP32 reference
    auto               h_f32 = eng_f32.last_hidden(s_f32);
    std::vector<float> mtp_f32((size_t) V);
    eng_f32.mtp_step(s_f32, 9, (int32_t) prompt.size(), h_f32.data(), mtp_f32.data(), nullptr);
    for (float v : mtp_f32) CHECK(std::isfinite(v));

    // Run CPU backend (A8 fast path) and verify one-shot == chunked bit-exactness + closeness to FP32
    q4::cpu_backend_options bo;
    bo.n_ctx     = 64;
    bo.n_threads = 2;
    bo.mtp       = true;
    auto be = q4::make_cpu_backend(*model, bo);
    const int32_t s1 = be->seq_new();
    const int32_t s2 = be->seq_new();

    std::vector<float> log_one, log_chk;
    {
        q4::seq_input      in;
        in.tokens = prompt.data();
        in.n      = (int64_t) prompt.size();
        q4::append_options ao;
        ao.logits     = q4::logits_mode::last;
        ao.logits_out = &log_one;
        be->append(s1, in, ao);
    }
    {
        for (size_t i = 0; i < prompt.size(); i += 2) {
            q4::seq_input      in;
            in.tokens = prompt.data() + i;
            in.n      = (int64_t) std::min<size_t>(2, prompt.size() - i);
            q4::append_options ao;
            ao.logits     = (i + 2 >= prompt.size()) ? q4::logits_mode::last : q4::logits_mode::none;
            ao.logits_out = &log_chk;
            be->append(s2, in, ao);
        }
    }
    CHECK(log_one.size() == (size_t) V);
    CHECK(std::memcmp(log_one.data(), log_chk.data(), (size_t) V * sizeof(float)) == 0);

    // Compare A8 CPU lane logits against exact FP32 canonical logits
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < (size_t) V; ++i) {
        const double d = (double) log_one[i] - (double) log_f32[i];
        err2 += d * d;
        ref2 += (double) log_f32[i] * (double) log_f32[i];
    }
    const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-12));
    CHECK(rel_l2 < 0.05);
}

// The CPU kernels were compared with the scalar path only on the vector paths THIS CPU runs. A lane has one form a
// CPU: AVX2 with or without AVX-VNNI, AVX-512 with or without VNNI. So a green run on one PC says nothing of the
// other forms: this line names what was compared here and what still needs a machine of its own.
void cpu_paths_line() {
    const char * const all[] = {"generic", "avx2", "avx2+vnni", "avx512", "avx512+vnni"};
    std::vector<std::string> ran;
    for (const q4::cpu::lane * ln : q4::cpu::available_lanes()) {
        ran.push_back(q4::cpu::lane_name(*ln));
    }
    std::string tested, missing;
    for (const std::string & r : ran) {
        tested += (tested.empty() ? "" : ", ") + r;
    }
    for (const char * a : all) {
        if (std::find(ran.begin(), ran.end(), std::string(a)) == ran.end()) {
            missing += std::string(missing.empty() ? "" : ", ") + a;
        }
    }
    const q4::cpu::cpu_features & f = q4::cpu::features();
    std::cout << "test_fitq: CPU kernel paths compared with the scalar path on this CPU: " << tested << "\n";
    std::cout << "test_fitq: CPU kernel paths NOT tested here (this CPU or this build does not run them; each needs a "
                 "PC that does): "
              << (missing.empty() ? "none" : missing) << "\n";
    std::cout << "test_fitq: this CPU reports avx2 " << (q4::cpu::runs_avx2(f) ? "yes" : "no") << ", avx-vnni "
              << (f.avxvnni ? "yes" : "no") << ", avx512 " << (q4::cpu::runs_avx512(f) ? "yes" : "no")
              << ", avx512-vnni " << (f.avx512vnni ? "yes" : "no") << "\n";
}

}  // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / "q4_test_fitq_tmp";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    try {
        test_trellis_codes();
        test_hadamard_and_orig_basis();
        test_container_conformance(tmp);
        test_cpu_kernels();
        test_cpu_fitq_exhaustive_parity();
        test_ple_table_and_cache();
        test_synthetic_qwen4_fitq_model(tmp);
    } catch (const std::exception & e) {
        ++g_fails;
        std::cerr << "UNCAUGHT EXCEPTION: " << e.what() << "\n";
    }

    fs::remove_all(tmp, ec);

    cpu_paths_line();
    std::cout << "test_fitq: " << g_checks << " checks, " << g_fails << " failures\n";
    return g_fails == 0 ? 0 : 1;
}
