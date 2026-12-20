// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - nemochonk
//
// tf_mtp_pack: a NemoChonk MTP drafter file (mtp-*.gguf) whose routed experts are the calibrated EXL3 ones of a
// TensorFold pack's head-mtp.safetensors (jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold: asymmetric MTP3,
// w1 K = 2, w2 K = 1.5, exllamav3's mul1 codebook), everything else from the ggml-org drafter GGUF.
//
//   tf_mtp_pack --tf head-mtp.safetensors --base mtp-NemoChonk-Flash-...-MXFP4.gguf --out mtp-...-TF-EXL3.gguf
//               [--keep-embd-head] [--prefix mtp_layers.0] [--check N] [--threads N]
//   tf_mtp_pack --tf head-mtp.safetensors --base mtp-...-MXFP4.gguf --check N      (compare only, no output)
//   tf_mtp_pack --selftest DIR
//
// The output is the base file with blk.N.ffn_up_exps / ffn_down_exps replaced by EXL3 expert sets (src/nemochonk/
// nc_exl3.h: one blob an expert, the trellis as exllamav3 stores it, then svh, then suh) made of <prefix>.experts.E.w1
// (up: n_in = the latent L, n_out = the expert width F) and .w2 (down: F -> L) - a re-ordering of the source bytes,
// no re-quantisation. Each matrix keeps its own bitrate (the type id carries k2 = 2 K; 3 = K 1.5). The rest of the
// base file is copied byte for byte, metadata included (plus one key naming the source); token_embd / output are left
// out unless --keep-embd-head (the engine drafts with the trunk's, as MAYA_NC_MTP_SHARE=1 / MAYA_NC_HELPER_DRAFT=1 do).
//
// Why not TensorFold's dense tensors too: its attention / shared-expert / latent / eh_proj matrices are EXL3 K = 6
// re-quantisations of the BF16 originals, the base file's are Q8_0 of the same originals (closer to them), and in the
// ggml layout the engine already reads (q / k row order). Its router (gate.weight, router_biases) is the original's:
// the tool compares both with the base file's and reports (the drafter's router_biases carry no REAP masks; masked
// trunk experts would only be router_biases = -1e30, which a drafter may keep).
//
// --check N decodes N experts (spread over the set) with the engine's reference (nc_exl3.cpp) and compares them with
// the base file's experts (MXFP4, dequantised): the relative squared error and the cosine of each matrix. The two are
// quantisations of one weight, so the cosine is far from 0 (K 2 / 1.5: about 0.9); a layout mistake (orientation,
// bit order, the half-integer step rule) gives about 0 - the tool then fails.
//
// Streaming: one expert at a time (both matrices), with pread / pwrite; memory stays a few MiB. <out>.partial is
// renamed to <out> at the end.
//
// Build: the CMake build makes it as nc_tf_mtp_pack (it includes mtp_exl3.cpp for the GGUF and MXFP4 helpers).

#define MTP_EXL3_NO_MAIN
#include "mtp_exl3.cpp"

#include "nc_gguf.h"
#include "nc_quant.h"

#include <map>

namespace tfmtp {

using namespace mtpq;

// ------------------------------------------------------------------ safetensors
struct jv {   // a JSON value (the safetensors header: objects, arrays, strings, integers)
    enum kind_t { NUL, NUM, STR, ARR, OBJ, BOOL } kind = NUL;
    int64_t                                 i = 0;
    double                                  d = 0;
    std::string                             s;
    std::vector<jv>                         a;
    std::vector<std::pair<std::string, jv>> o;
    const jv * get(const std::string & k) const {
        for (const auto & kv : o) {
            if (kv.first == k) { return &kv.second; }
        }
        return nullptr;
    }
};

struct jparse {
    const std::string & t;
    size_t              p = 0;
    explicit jparse(const std::string & s) : t(s) {}
    void ws() {
        while (p < t.size() && (t[p] == ' ' || t[p] == '\n' || t[p] == '\r' || t[p] == '\t')) { ++p; }
    }
    char peek() {
        ws();
        if (p >= t.size()) { fail("safetensors header: unexpected end"); }
        return t[p];
    }
    void expect(char c) {
        if (peek() != c) { fail("safetensors header: '%c' expected at %zu", c, p); }
        ++p;
    }
    std::string str() {
        expect('"');
        std::string out;
        while (p < t.size() && t[p] != '"') {
            if (t[p] == '\\') {
                ++p;
                if (p >= t.size()) { break; }
                const char c = t[p];
                if (c == 'u') {   // (names are ASCII; keep a \u escape as '?')
                    p += 4;
                    out.push_back('?');
                } else {
                    out.push_back(c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c);
                }
                ++p;
            } else {
                out.push_back(t[p++]);
            }
        }
        expect('"');
        return out;
    }
    jv val() {
        jv         v;
        const char c = peek();
        if (c == '{') {
            v.kind = jv::OBJ;
            ++p;
            if (peek() == '}') { ++p; return v; }
            for (;;) {
                std::string k = str();
                expect(':');
                v.o.emplace_back(std::move(k), val());
                if (peek() == ',') { ++p; continue; }
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            v.kind = jv::ARR;
            ++p;
            if (peek() == ']') { ++p; return v; }
            for (;;) {
                v.a.push_back(val());
                if (peek() == ',') { ++p; continue; }
                expect(']');
                return v;
            }
        }
        if (c == '"') {
            v.kind = jv::STR;
            v.s = str();
            return v;
        }
        if (t.compare(p, 4, "true") == 0) { v.kind = jv::BOOL; v.i = 1; p += 4; return v; }
        if (t.compare(p, 5, "false") == 0) { v.kind = jv::BOOL; p += 5; return v; }
        if (t.compare(p, 4, "null") == 0) { p += 4; return v; }
        const size_t s0 = p;
        while (p < t.size() && (std::strchr("+-0123456789.eE", t[p]) != nullptr)) { ++p; }
        if (p == s0) { fail("safetensors header: bad value at %zu", s0); }
        const std::string num = t.substr(s0, p - s0);
        v.kind = jv::NUM;
        v.d = std::strtod(num.c_str(), nullptr);
        v.i = std::strtoll(num.c_str(), nullptr, 10);
        return v;
    }
};

struct st_tensor {
    std::string          dtype;
    std::vector<int64_t> shape;
    uint64_t             begin = 0, end = 0;   // in the data section
};

struct st_file {
    int                              fd = -1;
    uint64_t                         file_size = 0, data_start = 0;
    std::map<std::string, st_tensor> t;
    ~st_file() {
        if (fd >= 0) { ::close(fd); }
    }
    void pread_all(void * dst, uint64_t n, uint64_t off) const {
        uint8_t * p = (uint8_t *) dst;
        while (n > 0) {
            const ssize_t r = ::pread(fd, p, (size_t) std::min<uint64_t>(n, 1ull << 30), (off_t) off);
            if (r <= 0) { fail("read failed at offset %" PRIu64, off); }
            p += r;
            n -= (uint64_t) r;
            off += (uint64_t) r;
        }
    }
    const st_tensor & need(const std::string & name, const char * dtype, const std::vector<int64_t> & shape) const {
        auto it = t.find(name);
        if (it == t.end()) { fail("%s: not in the safetensors file", name.c_str()); }
        const st_tensor & x = it->second;
        if (x.dtype != dtype) { fail("%s: dtype %s, expected %s", name.c_str(), x.dtype.c_str(), dtype); }
        if (x.shape != shape) {
            std::string a, b;
            for (int64_t v : x.shape) { a += (a.empty() ? "" : ",") + std::to_string(v); }
            for (int64_t v : shape) { b += (b.empty() ? "" : ",") + std::to_string(v); }
            fail("%s: shape [%s], expected [%s]", name.c_str(), a.c_str(), b.c_str());
        }
        return x;
    }
    void read(const st_tensor & x, void * dst) const { pread_all(dst, x.end - x.begin, data_start + x.begin); }
};

void open_st(const std::string & path, st_file & f) {
    f.fd = ::open(path.c_str(), O_RDONLY);
    if (f.fd < 0) { fail("cannot open %s", path.c_str()); }
    struct stat sb;
    if (fstat(f.fd, &sb) != 0) { fail("cannot stat %s", path.c_str()); }
    f.file_size = (uint64_t) sb.st_size;
    uint64_t hlen = 0;
    if (f.file_size < 8) { fail("%s: not a safetensors file", path.c_str()); }
    f.pread_all(&hlen, 8, 0);
    if (hlen > (256ull << 20) || 8 + hlen > f.file_size) { fail("%s: bad safetensors header length", path.c_str()); }
    std::string h((size_t) hlen, '\0');
    f.pread_all(&h[0], hlen, 8);
    f.data_start = 8 + hlen;
    jparse    jp(h);
    const jv  root = jp.val();
    if (root.kind != jv::OBJ) { fail("%s: the header is not a JSON object", path.c_str()); }
    for (const auto & kv : root.o) {
        if (kv.first == "__metadata__") { continue; }
        const jv * dt = kv.second.get("dtype");
        const jv * sh = kv.second.get("shape");
        const jv * of = kv.second.get("data_offsets");
        if (!dt || !sh || !of || dt->kind != jv::STR || sh->kind != jv::ARR || of->kind != jv::ARR || of->a.size() != 2) {
            fail("%s: tensor %s has a malformed entry", path.c_str(), kv.first.c_str());
        }
        st_tensor x;
        x.dtype = dt->s;
        for (const auto & d : sh->a) { x.shape.push_back(d.i); }
        x.begin = (uint64_t) of->a[0].i;
        x.end = (uint64_t) of->a[1].i;
        if (x.end < x.begin || f.data_start + x.end > f.file_size) {
            fail("%s: tensor %s lies outside the file", path.c_str(), kv.first.c_str());
        }
        f.t[kv.first] = x;
    }
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// ------------------------------------------------------------------ the pack
struct options {
    std::string tf, base, out, prefix = "mtp_layers.0";
    bool        keep_embd_head = false;
    int         check = 0;
    int         threads = 0;
    bool        quiet = false;
};

// One routed-expert matrix of the base file and its TensorFold source.
struct exps {
    size_t      src = 0;   // index in the base file
    std::string tf_w;      // "w1" (up) / "w2" (down)
    int64_t     n_in = 0, n_out = 0, n_exp = 0;
    int         k2 = 0;
    uint32_t    type = 0;
    uint64_t    stride = 0;
};

struct report {
    uint64_t out_bytes = 0, exp_bytes = 0;
    int64_t  n_expert = 0;
    int      k2_up = 0, k2_down = 0;
    int      masked = 0;              // TensorFold router_biases <= -1e20
    double   bias_maxdiff = -1, gate_maxdiff = -1;   // against the base file's (< 0: not compared)
    double   worst_cos = 2, worst_rel = 0;            // --check
    int      checked = 0;
};

// The expert matrices of the base file, with the TensorFold tensors they come from (checked: names, dtypes, shapes,
// one bitrate a matrix, the mul1 codebook).
std::vector<exps> plan_experts(const gguf_src & g, const st_file & tf, const std::string & pre) {
    std::vector<exps> out;
    for (size_t i = 0; i < g.t.size(); ++i) {
        const gguf_tinfo & t = g.t[i];
        if (!is_expert_tensor(t)) { continue; }
        exps x;
        x.src = i;
        x.tf_w = t.name.find("ffn_up_exps") != std::string::npos ? "w1" : "w2";
        x.n_in = t.ne[0];
        x.n_out = t.ne[1];
        x.n_exp = t.ne[2];
        for (int64_t e = 0; e < x.n_exp; ++e) {
            const std::string b = pre + ".experts." + std::to_string(e) + "." + x.tf_w;
            auto              it = tf.t.find(b + ".trellis");
            if (it == tf.t.end()) { fail("%s: %s.trellis is not in the TensorFold file", t.name.c_str(), b.c_str()); }
            const st_tensor & tr = it->second;
            if (tr.dtype != "I16" || tr.shape.size() != 3 || tr.shape[0] * 16 != x.n_in || tr.shape[1] * 16 != x.n_out) {
                fail("%s.trellis is not an EXL3 trellis of %s's %" PRId64 " -> %" PRId64 " experts", b.c_str(),
                     t.name.c_str(), x.n_in, x.n_out);
            }
            const int64_t words = tr.shape[2];
            const int     k2 = (words % 8) == 0 ? (int) (words / 8) : 0;
            if (!nc_exl3_k2_ok(k2)) { fail("%s.trellis: %" PRId64 " words a tile, not a bitrate this engine reads", b.c_str(), words); }
            if (x.k2 == 0) { x.k2 = k2; }
            if (k2 != x.k2) { fail("%s: the experts differ in bitrate (k2 %d and %d); the engine needs one", t.name.c_str(), x.k2, k2); }
            tf.need(b + ".suh", "F16", {x.n_in});
            tf.need(b + ".svh", "F16", {x.n_out});
            const st_tensor & m = tf.need(b + ".mul1", "I32", {});
            uint32_t          mul1 = 0;
            tf.read(m, &mul1);
            if (mul1 != NC_EXL3_MUL1) { fail("%s.mul1 = 0x%08x: only the mul1 codebook 0x%08x is read", b.c_str(), mul1, NC_EXL3_MUL1); }
        }
        x.type = nc_exl3_type(x.k2, x.n_in, x.n_out);
        if (!nc_exl3_dims_ok(x.type, x.n_in, x.n_out) || nc_exl3_hdr_for(x.n_in, x.n_out) > 63) {
            fail("%s (%" PRId64 " -> %" PRId64 "): not an EXL3 shape this engine reads", t.name.c_str(), x.n_in, x.n_out);
        }
        x.stride = nc_exl3_row_bytes(x.type, x.n_in) * (uint64_t) x.n_out;
        out.push_back(x);
    }
    if (out.size() != 2 || out[0].tf_w == out[1].tf_w || out[0].n_exp != out[1].n_exp) {
        fail("the base file must hold one MTP block's ffn_up_exps and ffn_down_exps");
    }
    return out;
}

// Expert e's blob (x.stride bytes): the trellis as stored, svh, suh, zero padding.
void compose(const st_file & tf, const std::string & pre, const exps & x, int64_t e, std::vector<uint8_t> & blob) {
    const std::string b = pre + ".experts." + std::to_string(e) + "." + x.tf_w;
    const st_tensor & tr = tf.t.at(b + ".trellis");
    const uint64_t    tb = nc_exl3_trellis_bytes(x.type, x.n_in, x.n_out);
    if (tr.end - tr.begin != tb) { fail("%s.trellis: %" PRIu64 " bytes, expected %" PRIu64, b.c_str(), tr.end - tr.begin, tb); }
    blob.assign((size_t) x.stride, 0);
    tf.read(tr, blob.data());
    tf.read(tf.t.at(b + ".svh"), blob.data() + nc_exl3_svh_off(x.type, x.n_in, x.n_out));
    tf.read(tf.t.at(b + ".suh"), blob.data() + nc_exl3_suh_off(x.type, x.n_in, x.n_out));
}

// The router: TensorFold's against the base file's (max |diff|; the gate after BF16 rounding of the base's F32).
void compare_router(const gguf_src & g, const st_file & tf, const std::string & pre, report & rp) {
    const gguf_tinfo * bias = nullptr, * gate = nullptr;
    for (const auto & t : g.t) {
        const auto ends = [&](const char * s) {
            const size_t n = std::strlen(s);
            return t.name.size() >= n && t.name.compare(t.name.size() - n, n, s) == 0;
        };
        if (ends("exp_probs_b.bias")) { bias = &t; }
        if (ends("ffn_gate_inp.weight")) { gate = &t; }
    }
    auto itb = tf.t.find(pre + ".router_biases");
    if (itb != tf.t.end() && itb->second.dtype == "F32") {
        std::vector<float> b((size_t) ((itb->second.end - itb->second.begin) / 4));
        tf.read(itb->second, b.data());
        for (float v : b) { rp.masked += v <= -1e20f ? 1 : 0; }
        if (bias && bias->type == 0 && bias->ne[0] == (int64_t) b.size()) {
            std::vector<float> a(b.size());
            g.pread_all(a.data(), a.size() * 4, g.data_start + bias->offset);
            rp.bias_maxdiff = 0;
            for (size_t i = 0; i < a.size(); ++i) { rp.bias_maxdiff = std::max(rp.bias_maxdiff, (double) std::fabs(a[i] - b[i])); }
        }
    }
    auto itg = tf.t.find(pre + ".gate.weight");
    if (itg != tf.t.end() && itg->second.dtype == "BF16" && gate && gate->type == 0 && itg->second.shape.size() == 2 &&
        itg->second.shape[0] == gate->ne[1] && itg->second.shape[1] == gate->ne[0]) {
        const size_t          n = (size_t) (gate->ne[0] * gate->ne[1]);
        std::vector<uint16_t> b(n);
        std::vector<float>    a(n);
        tf.read(itg->second, b.data());
        g.pread_all(a.data(), n * 4, g.data_start + gate->offset);
        rp.gate_maxdiff = 0;
        for (size_t i = 0; i < n; ++i) {
            rp.gate_maxdiff = std::max(rp.gate_maxdiff, (double) std::fabs(bf16_to_f32(f32_to_bf16(a[i])) - bf16_to_f32(b[i])));
        }
    }
}

// --check: expert e of matrix x decoded (nc_exl3.cpp) against the base file's, any type dequantize_row reads.
void check_expert(const gguf_src & g, const exps & x, const std::vector<uint8_t> & blob, int64_t e, int threads,
                  double & rel, double & cosv) {
    const gguf_tinfo & t = g.t[x.src];
    if (!nc::quant_can_dequantize(t.type)) { fail("--check: %s has type %u, which this tool cannot read", t.name.c_str(), t.type); }
    const uint64_t       rb = nc::row_bytes(t.type, x.n_in);
    const uint64_t       st = rb * (uint64_t) x.n_out;
    std::vector<uint8_t> raw((size_t) st);
    g.pread_all(raw.data(), st, g.data_start + t.offset + (uint64_t) e * st);
    std::vector<float> suh((size_t) x.n_in), svh((size_t) x.n_out);
    nc::exl3_scales(blob.data(), x.type, x.n_in, x.n_out, suh.data(), svh.data());
    const int          nb = (int) (x.n_out / 128);
    std::vector<double> e2((size_t) nb), r2((size_t) nb), d2((size_t) nb), dot((size_t) nb);
    parallel_for(nb, threads, [&](int ob, int) {
        std::vector<float> scratch((size_t) (128 * x.n_in)), rows((size_t) (128 * x.n_in)), w((size_t) x.n_in);
        nc::exl3_block_rows(blob.data(), x.type, x.n_in, x.n_out, (int64_t) ob * 128, suh.data(), svh.data(),
                            scratch.data(), rows.data());
        double a = 0, b = 0, c = 0, d = 0;
        for (int r = 0; r < 128; ++r) {
            nc::dequantize_row(t.type, raw.data() + (uint64_t) (ob * 128 + r) * rb, w.data(), x.n_in);
            const float * q = rows.data() + (size_t) r * (size_t) x.n_in;
            for (int64_t i = 0; i < x.n_in; ++i) {
                const double u = w[(size_t) i], v = q[i];
                a += (v - u) * (v - u);
                b += u * u;
                c += v * v;
                d += u * v;
            }
        }
        e2[(size_t) ob] = a;
        r2[(size_t) ob] = b;
        d2[(size_t) ob] = c;
        dot[(size_t) ob] = d;
    });
    double a = 0, b = 0, c = 0, d = 0;
    for (int i = 0; i < nb; ++i) {
        a += e2[(size_t) i];
        b += r2[(size_t) i];
        c += d2[(size_t) i];
        d += dot[(size_t) i];
    }
    rel = b > 0 ? a / b : 0;
    cosv = (b > 0 && c > 0) ? d / std::sqrt(b * c) : 0;
}

report run(const options & op) {
    gguf_src g;
    open_src(op.base, g);
    st_file tf;
    open_st(op.tf, tf);
    const std::vector<exps> ex = plan_experts(g, tf, op.prefix);
    report                  rp;
    rp.n_expert = ex[0].n_exp;
    for (const auto & x : ex) { (x.tf_w == "w1" ? rp.k2_up : rp.k2_down) = x.k2; }
    compare_router(g, tf, op.prefix, rp);
    const int nthreads = op.threads > 0 ? op.threads : (int) std::max(1u, std::thread::hardware_concurrency());

    if (!op.out.empty()) {
        struct plan_t {
            size_t       src;
            uint32_t     type;
            uint64_t     size, offset;
            const exps * x;
        };
        std::vector<plan_t> plan;
        for (size_t i = 0; i < g.t.size(); ++i) {
            const gguf_tinfo & t = g.t[i];
            if (!op.keep_embd_head && (t.name == "token_embd.weight" || t.name == "output.weight")) { continue; }
            plan_t p{i, t.type, t.size, 0, nullptr};
            for (const auto & x : ex) {
                if (x.src == i) {
                    p.x = &x;
                    p.type = x.type;
                    p.size = x.stride * (uint64_t) x.n_exp;
                }
            }
            plan.push_back(p);
        }
        std::vector<uint8_t> hdr;
        put(hdr, "GGUF", 4);
        put_u32(hdr, g.version);
        put_u64(hdr, plan.size());
        put_u64(hdr, g.n_kv + 1);
        put(hdr, g.kv_bytes.data(), g.kv_bytes.size());
        {
            const char * tb = std::strrchr(op.tf.c_str(), '/');
            const char * bb = std::strrchr(op.base.c_str(), '/');
            char         note[768];
            std::snprintf(note, sizeof(note),
                          "routed experts EXL3 (up K=%g, down K=%g, mul1) from %s (%s.experts, TensorFold; "
                          "tools/nemochonk/tf_mtp_pack.cpp), the rest from %s%s",
                          rp.k2_up / 2.0, rp.k2_down / 2.0, tb ? tb + 1 : op.tf.c_str(), op.prefix.c_str(),
                          bb ? bb + 1 : op.base.c_str(),
                          op.keep_embd_head ? "" : "; token_embd/output left out (the trunk's are used)");
            put_str(hdr, "nemochonk.mtp.experts_source");
            put_u32(hdr, 8);
            put_str(hdr, note);
        }
        uint64_t off = 0;
        for (auto & p : plan) {
            p.offset = off;
            off += (p.size + g.alignment - 1) / g.alignment * g.alignment;
        }
        for (const auto & p : plan) {
            const gguf_tinfo & t = g.t[p.src];
            put_str(hdr, t.name);
            // (the real dims: ggml-org writes trailing ones, and the engine reads an EXL3 expert set only as 3 dims)
            uint32_t nd = t.n_dims;
            while (nd > 1 && t.ne[nd - 1] == 1) { --nd; }
            put_u32(hdr, nd);
            for (uint32_t d = 0; d < nd; ++d) { put_u64(hdr, (uint64_t) t.ne[d]); }
            put_u32(hdr, p.type);
            put_u64(hdr, p.offset);
        }
        while (hdr.size() % g.alignment) { hdr.push_back(0); }
        const uint64_t data0 = hdr.size(), total = data0 + off;
        const std::string partial = op.out + ".partial";
        out_file          of;
        of.fd = ::open(partial.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (of.fd < 0) { fail("cannot open %s", partial.c_str()); }
        if (::ftruncate(of.fd, (off_t) total) != 0) { fail("cannot size %s", partial.c_str()); }
        of.pwrite_all(hdr.data(), hdr.size(), 0);
        std::vector<uint8_t> buf;
        for (const auto & p : plan) {
            if (p.x) { continue; }
            const gguf_tinfo & t = g.t[p.src];
            for (uint64_t o = 0; o < p.size;) {
                const uint64_t n = std::min<uint64_t>(p.size - o, 64ull << 20);
                buf.resize((size_t) n);
                g.pread_all(buf.data(), n, g.data_start + t.offset + o);
                of.pwrite_all(buf.data(), n, data0 + p.offset + o);
                drop_cache(g.fd, g.data_start + t.offset + o, n);
                o += n;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int64_t e = 0; e < rp.n_expert; ++e) {
            for (const auto & p : plan) {
                if (!p.x) { continue; }
                compose(tf, op.prefix, *p.x, e, buf);
                of.pwrite_all(buf.data(), buf.size(), data0 + p.offset + (uint64_t) e * p.x->stride);
            }
            if ((e + 1) % 64 == 0 || e + 1 == rp.n_expert) {
                drop_cache(tf.fd, 0, tf.file_size);
                drop_cache(of.fd, 0, total);
                if (!op.quiet) {
                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    logf("expert %" PRId64 "/%" PRId64 " (%.0f s)", e + 1, rp.n_expert, el);
                }
            }
        }
        if (::fsync(of.fd) != 0) { fail("fsync failed"); }
        // read back: the layout the engine will see, every expert against its source
        {
            gguf_src o;
            open_src(partial, o);
            if (o.t.size() != plan.size() || o.data_start != data0) { fail("%s: read back a different layout", partial.c_str()); }
            std::vector<uint8_t> got;
            for (size_t i = 0; i < plan.size(); ++i) {
                const plan_t & p = plan[i];
                if (o.t[i].name != g.t[p.src].name || o.t[i].type != p.type || o.t[i].offset != p.offset) {
                    fail("%s: tensor %zu reads back as %s", partial.c_str(), i, o.t[i].name.c_str());
                }
                if (!p.x) { continue; }
                for (int64_t e = 0; e < rp.n_expert; ++e) {
                    compose(tf, op.prefix, *p.x, e, buf);
                    got.resize(buf.size());
                    o.pread_all(got.data(), got.size(), o.data_start + p.offset + (uint64_t) e * p.x->stride);
                    if (got != buf) { fail("%s: %s expert %" PRId64 " differs from its source after writing", partial.c_str(), o.t[i].name.c_str(), e); }
                }
            }
            drop_cache(o.fd, 0, total);
        }
        if (std::rename(partial.c_str(), op.out.c_str()) != 0) { fail("cannot rename to %s", op.out.c_str()); }
        rp.out_bytes = total;
        for (const auto & x : ex) { rp.exp_bytes += x.stride * (uint64_t) x.n_exp; }
    }

    if (op.check > 0) {
        const int            n = (int) std::min<int64_t>(op.check, rp.n_expert);
        std::vector<uint8_t> blob;
        for (int i = 0; i < n; ++i) {
            const int64_t e = n == 1 ? 0 : (int64_t) i * (rp.n_expert - 1) / (n - 1);
            double        r[2] = {0, 0}, c[2] = {0, 0};
            for (size_t k = 0; k < ex.size(); ++k) {
                compose(tf, op.prefix, ex[k], e, blob);
                check_expert(g, ex[k], blob, e, nthreads, r[k], c[k]);
                rp.worst_cos = std::min(rp.worst_cos, c[k]);
                rp.worst_rel = std::max(rp.worst_rel, r[k]);
            }
            ++rp.checked;
            if (!op.quiet) {
                logf("check expert %" PRId64 ": %s K=%g rel sq err %.4f cos %.4f | %s K=%g rel sq err %.4f cos %.4f", e,
                     ex[0].tf_w == "w1" ? "up" : "down", ex[0].k2 / 2.0, r[0], c[0],
                     ex[1].tf_w == "w1" ? "up" : "down", ex[1].k2 / 2.0, r[1], c[1]);
            }
        }
    }
    return rp;
}

// ------------------------------------------------------------------ self-test
// A drafter-like base GGUF (MXFP4 experts made from decoded EXL3 experts, so the two agree), its TensorFold-layout
// source (w1 K 2, w2 K 1.5), the pack: layout, copied bytes, blobs, --check; then a mismatched base (--check fails)
// and a source of the wrong shape (refused).
void quant_mxfp4_row(const float * x, int64_t n, uint8_t * dst) {   // (the nearest code of the block scale)
    static const float kv[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (int64_t b = 0; b < n / 32; ++b) {
        float m = 0;
        for (int j = 0; j < 32; ++j) { m = std::max(m, std::fabs(x[b * 32 + j])); }
        int e = 128;
        if (m > 0) { e = std::max(1, std::min(254, 128 + (int) std::ceil(std::log2(m / 12.0f)))); }
        const float d = std::ldexp(1.0f, e - 128);
        uint8_t *   q = dst + b * 17;
        q[0] = (uint8_t) e;
        uint8_t code[32];
        for (int j = 0; j < 32; ++j) {
            const float v = x[b * 32 + j] / d;
            int         best = 0;
            for (int c = 1; c < 8; ++c) {
                if (std::fabs(std::fabs(v) - kv[c]) < std::fabs(std::fabs(v) - kv[best])) { best = c; }
            }
            code[j] = (uint8_t) (best | (v < 0 && best ? 8 : 0));
        }
        for (int j = 0; j < 16; ++j) { q[1 + j] = (uint8_t) (code[j] | (code[j + 16] << 4)); }
    }
}

int selftest(const std::string & dir) {
    int  fails = 0;
    auto chk = [&](bool ok, const std::string & what) {
        std::printf("  %-74s %s\n", what.c_str(), ok ? "ok" : "FAIL");
        if (!ok) { ++fails; }
    };
    const int64_t L = 128, F = 256, NE = 4, E = 128, V = 8;
    uint64_t      rs = 2026;
    auto          rnd = [&]() { rs = splitmix64(rs); return rs; };
    auto          unif = [&]() { return (float) ((rnd() >> 11) * (1.0 / 9007199254740992.0)); };
    // the source experts: random trellis, scales +-0.05 (w1 K 2: k2 4; w2 K 1.5: k2 3)
    struct tfm {
        std::vector<uint8_t> blob;
    };
    std::vector<tfm> up((size_t) NE), dn((size_t) NE);
    const uint32_t   ty_up = nc_exl3_type(4, L, F), ty_dn = nc_exl3_type(3, F, L);
    auto make = [&](uint32_t ty, int64_t n_in, int64_t n_out, std::vector<uint8_t> & b) {
        b.assign((size_t) (nc_exl3_row_bytes(ty, n_in) * (uint64_t) n_out), 0);
        for (uint64_t i = 0; i < nc_exl3_trellis_bytes(ty, n_in, n_out); ++i) { b[(size_t) i] = (uint8_t) rnd(); }
        for (int64_t o = 0; o < n_out; ++o) {
            const uint16_t h = f32_to_f16((rnd() & 1) ? 0.05f * (0.5f + unif()) : -0.05f * (0.5f + unif()));
            std::memcpy(b.data() + nc_exl3_svh_off(ty, n_in, n_out) + 2 * o, &h, 2);
        }
        for (int64_t i = 0; i < n_in; ++i) {
            const uint16_t h = f32_to_f16((rnd() & 1) ? 1.0f : -1.0f);
            std::memcpy(b.data() + nc_exl3_suh_off(ty, n_in, n_out) + 2 * i, &h, 2);
        }
    };
    for (int64_t e = 0; e < NE; ++e) {
        make(ty_up, L, F, up[(size_t) e].blob);
        make(ty_dn, F, L, dn[(size_t) e].blob);
    }
    // decoded -> MXFP4 (the base file's experts)
    auto mx_of = [&](uint32_t ty, int64_t n_in, int64_t n_out, const std::vector<uint8_t> & b, std::vector<uint8_t> & out) {
        std::vector<float> suh((size_t) n_in), svh((size_t) n_out), scratch((size_t) (128 * n_in)), rows((size_t) (128 * n_in));
        nc::exl3_scales(b.data(), ty, n_in, n_out, suh.data(), svh.data());
        const size_t o0 = out.size();
        out.resize(o0 + (size_t) (n_in / 32 * 17 * n_out));
        for (int64_t ob = 0; ob < n_out; ob += 128) {
            nc::exl3_block_rows(b.data(), ty, n_in, n_out, ob, suh.data(), svh.data(), scratch.data(), rows.data());
            for (int r = 0; r < 128; ++r) {
                quant_mxfp4_row(rows.data() + (size_t) r * n_in, n_in, out.data() + o0 + (size_t) ((ob + r) * (n_in / 32 * 17)));
            }
        }
    };
    struct tdef {
        std::string          name;
        std::vector<int64_t> ne;
        uint32_t             type;
        std::vector<uint8_t> data;
    };
    auto f32s = [&](const std::string & n, std::vector<int64_t> ne, float sc) {
        tdef    t{n, ne, 0, {}};
        int64_t c = 1;
        for (int64_t v : ne) { c *= v; }
        for (int64_t i = 0; i < c; ++i) {
            const float x = sc * (2 * unif() - 1);
            put(t.data, &x, 4);
        }
        return t;
    };
    std::vector<tdef> ts;
    ts.push_back(f32s("output.weight", {E, V}, 1));
    ts.push_back(f32s("token_embd.weight", {E, V}, 1));
    ts.push_back(f32s("blk.4.exp_probs_b.bias", {NE}, 1));
    ts.push_back(f32s("blk.4.ffn_gate_inp.weight", {E, NE}, 0.1f));
    {
        tdef d{"blk.4.ffn_down_exps.weight", {F, L, NE}, 39, {}};
        for (int64_t e = 0; e < NE; ++e) { mx_of(ty_dn, F, L, dn[(size_t) e].blob, d.data); }
        ts.push_back(d);
    }
    ts.push_back(f32s("blk.4.ffn_norm.weight", {E}, 1));
    {
        tdef u{"blk.4.ffn_up_exps.weight", {L, F, NE}, 39, {}};
        for (int64_t e = 0; e < NE; ++e) { mx_of(ty_up, L, F, up[(size_t) e].blob, u.data); }
        ts.push_back(u);
    }
    auto write_gguf = [&](const std::string & path, const std::vector<tdef> & tl) {
        std::vector<uint8_t> f, kv;
        put_str(kv, "general.architecture");
        put_u32(kv, 8);
        put_str(kv, "nemochonk");
        put(f, "GGUF", 4);
        put_u32(f, 3);
        put_u64(f, tl.size());
        put_u64(f, 1);
        put(f, kv.data(), kv.size());
        uint64_t              off = 0;
        std::vector<uint64_t> offs;
        for (const auto & t : tl) {
            put_str(f, t.name);
            put_u32(f, (uint32_t) t.ne.size());
            for (int64_t x : t.ne) { put_u64(f, (uint64_t) x); }
            put_u32(f, t.type);
            put_u64(f, off);
            offs.push_back(off);
            off += (t.data.size() + 31) / 32 * 32;
        }
        while (f.size() % 32) { f.push_back(0); }
        const uint64_t d0 = f.size();
        f.resize((size_t) (d0 + off), 0);
        for (size_t i = 0; i < tl.size(); ++i) { std::memcpy(f.data() + d0 + offs[i], tl[i].data.data(), tl[i].data.size()); }
        std::FILE * fp = std::fopen(path.c_str(), "wb");
        if (!fp) { fail("cannot write %s", path.c_str()); }
        std::fwrite(f.data(), 1, f.size(), fp);
        std::fclose(fp);
    };
    // the TensorFold file: names, dtypes, shapes as head-mtp.safetensors has them
    auto write_tf = [&](const std::string & path, bool bad_shape) {
        struct ent {
            std::string          name, dtype;
            std::vector<int64_t> shape;
            std::vector<uint8_t> data;
        };
        std::vector<ent> es;
        {
            ent b{"mtp_layers.0.router_biases", "F32", {NE}, ts[2].data};
            es.push_back(b);
            ent gt{"mtp_layers.0.gate.weight", "BF16", {NE, E}, {}};
            for (size_t i = 0; i < ts[3].data.size() / 4; ++i) {
                float x;
                std::memcpy(&x, ts[3].data.data() + 4 * i, 4);
                const uint16_t h = f32_to_bf16(x);
                put(gt.data, &h, 2);
            }
            es.push_back(gt);
        }
        for (int64_t e = 0; e < NE; ++e) {
            for (int w = 0; w < 2; ++w) {
                const uint32_t ty = w == 0 ? ty_up : ty_dn;
                const int64_t  n_in = w == 0 ? L : F, n_out = w == 0 ? F : L;
                const auto &   b = (w == 0 ? up : dn)[(size_t) e].blob;
                const std::string p = "mtp_layers.0.experts." + std::to_string(e) + (w == 0 ? ".w1" : ".w2");
                const uint64_t tb = nc_exl3_trellis_bytes(ty, n_in, n_out);
                std::vector<int64_t> sh = {n_in / 16, n_out / 16, 8 * nc_exl3_k2(ty)};
                if (bad_shape && w == 1) { sh = {n_out / 16, n_in / 16, 8 * nc_exl3_k2(ty)}; }   // (transposed)
                es.push_back({p + ".trellis", "I16", sh, std::vector<uint8_t>(b.begin(), b.begin() + (long) tb)});
                const uint64_t sv = nc_exl3_svh_off(ty, n_in, n_out), su = nc_exl3_suh_off(ty, n_in, n_out);
                es.push_back({p + ".svh", "F16", {n_out}, std::vector<uint8_t>(b.begin() + (long) sv, b.begin() + (long) (sv + 2 * n_out))});
                es.push_back({p + ".suh", "F16", {n_in}, std::vector<uint8_t>(b.begin() + (long) su, b.begin() + (long) (su + 2 * n_in))});
                std::vector<uint8_t> m(4);
                const uint32_t       mv = NC_EXL3_MUL1;
                std::memcpy(m.data(), &mv, 4);
                es.push_back({p + ".mul1", "I32", {}, m});
            }
        }
        std::string h = "{\"__metadata__\":{\"format\":\"pt\"}";
        uint64_t    off = 0;
        for (const auto & x : es) {
            std::string sh;
            for (int64_t v : x.shape) { sh += (sh.empty() ? "" : ",") + std::to_string(v); }
            h += ",\"" + x.name + "\":{\"dtype\":\"" + x.dtype + "\",\"shape\":[" + sh + "],\"data_offsets\":[" +
                 std::to_string(off) + "," + std::to_string(off + x.data.size()) + "]}";
            off += x.data.size();
        }
        h += "}";
        while ((8 + h.size()) % 8) { h += ' '; }
        std::FILE * fp = std::fopen(path.c_str(), "wb");
        if (!fp) { fail("cannot write %s", path.c_str()); }
        const uint64_t n = h.size();
        std::fwrite(&n, 8, 1, fp);
        std::fwrite(h.data(), 1, h.size(), fp);
        for (const auto & x : es) { std::fwrite(x.data.data(), 1, x.data.size(), fp); }
        std::fclose(fp);
    };
    const std::string base = dir + "/tfmtp-selftest-MXFP4.gguf", tfp = dir + "/tfmtp-selftest-head-mtp.safetensors",
                      out = dir + "/tfmtp-selftest-TF.gguf";
    write_gguf(base, ts);
    write_tf(tfp, false);
    options op;
    op.tf = tfp;
    op.base = base;
    op.out = out;
    op.check = (int) NE;
    op.threads = 2;
    op.quiet = true;
    const report rp = run(op);
    {
        gguf_src o;
        open_src(out, o);
        bool ok = o.t.size() == ts.size() - 2 && o.n_kv == 2;
        for (size_t i = 0; ok && i < o.t.size(); ++i) { ok = o.t[i].name == ts[i + 2].name; }
        chk(ok, "tensors: the base's in order, token_embd/output left out, one more key");
        bool same = true;
        for (size_t i : {(size_t) 0, (size_t) 1, (size_t) 3}) {
            std::vector<uint8_t> b(ts[i + 2].data.size());
            o.pread_all(b.data(), b.size(), o.data_start + o.t[i].offset);
            same = same && o.t[i].type == ts[i + 2].type && b == ts[i + 2].data;
        }
        chk(same, "the other tensors copied byte for byte");
        bool blobs = o.t[2].type == ty_dn && o.t[4].type == ty_up && rp.k2_up == 4 && rp.k2_down == 3;
        for (int64_t e = 0; blobs && e < NE; ++e) {
            for (int w = 0; w < 2; ++w) {
                const auto &         src = (w == 0 ? up : dn)[(size_t) e].blob;
                std::vector<uint8_t> b(src.size());
                o.pread_all(b.data(), b.size(), o.data_start + o.t[w == 0 ? 4 : 2].offset + (uint64_t) e * src.size());
                blobs = blobs && b == src;
            }
        }
        chk(blobs, "experts: types k2 4 (up) / 3 (down), each blob = trellis, svh, suh, padding");
        chk(rp.bias_maxdiff == 0 && rp.gate_maxdiff == 0 && rp.masked == 0, "router: biases and gate = the base's, none masked");
        char w[160];
        std::snprintf(w, sizeof(w), "--check: %d experts, decoded vs MXFP4 cos >= 0.99 (worst %.4f, rel %.4f)",
                      rp.checked, rp.worst_cos, rp.worst_rel);
        chk(rp.checked == (int) NE && rp.worst_cos >= 0.99, w);
    }
    // a base whose experts are other weights: --check sees it
    {
        std::vector<tdef> t2 = ts;
        for (size_t i : {(size_t) 4, (size_t) 6}) {
            for (size_t j = 0; j < t2[i].data.size(); ++j) {
                if (j % 17 != 0) { t2[i].data[j] = (uint8_t) rnd(); }
            }
        }
        const std::string b2 = dir + "/tfmtp-selftest-other.gguf";
        write_gguf(b2, t2);
        options o2 = op;
        o2.base = b2;
        o2.out.clear();
        const report r2 = run(o2);
        char w[160];
        std::snprintf(w, sizeof(w), "--check on unrelated experts: cos near 0 (worst %.4f)", r2.worst_cos);
        chk(r2.worst_cos < 0.3, w);
        std::remove(b2.c_str());
    }
    // a transposed source: refused
    {
        write_tf(tfp, true);
        bool refused = false;
        try {
            options o3 = op;
            o3.out = out + ".bad";
            run(o3);
        } catch (const std::exception &) {
            refused = true;
        }
        chk(refused, "a w2 trellis of the wrong shape is refused");
        std::remove((out + ".bad.partial").c_str());
    }
    std::remove(base.c_str());
    std::remove(tfp.c_str());
    std::remove(out.c_str());
    std::printf("tf_mtp_pack selftest: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}

}  // namespace tfmtp

int main(int argc, char ** argv) {
    using mtpq::fail;
    tfmtp::options op;
    std::string selftest_dir;
    auto        need = [&](int & i) -> const char * {
        if (i + 1 >= argc) { fail("%s needs a value", argv[i]); }
        return argv[++i];
    };
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--tf") { op.tf = need(i); }
            else if (a == "--base") { op.base = need(i); }
            else if (a == "--out") { op.out = need(i); }
            else if (a == "--prefix") { op.prefix = need(i); }
            else if (a == "--keep-embd-head") { op.keep_embd_head = true; }
            else if (a == "--check") { op.check = std::atoi(need(i)); }
            else if (a == "--threads") { op.threads = std::atoi(need(i)); }
            else if (a == "--selftest") { selftest_dir = need(i); }
            else { fail("unknown argument %s (see the head of tools/nemochonk/tf_mtp_pack.cpp)", a.c_str()); }
        }
        if (!selftest_dir.empty()) { return tfmtp::selftest(selftest_dir); }
        if (op.tf.empty() || op.base.empty() || (op.out.empty() && op.check <= 0)) {
            std::fprintf(stderr, "usage: tf_mtp_pack --tf head-mtp.safetensors --base MTP.gguf [--out OUT.gguf] "
                                 "[--keep-embd-head] [--prefix mtp_layers.0] [--check N] [--threads N] | --selftest DIR\n");
            return 2;
        }
        const auto   t0 = std::chrono::steady_clock::now();
        const tfmtp::report rp = tfmtp::run(op);
        const double        el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double MiB = 1024.0 * 1024.0;
        std::printf("tf_mtp_pack: %s + %s%s%s\n", op.tf.c_str(), op.base.c_str(), op.out.empty() ? "" : " -> ",
                    op.out.c_str());
        std::printf("  routed experts  %" PRId64 " a matrix, up EXL3 K=%g, down EXL3 K=%g\n", rp.n_expert,
                    rp.k2_up / 2.0, rp.k2_down / 2.0);
        if (!op.out.empty()) {
            std::printf("  file            %.1f MiB (experts %.1f MiB)\n", rp.out_bytes / MiB, rp.exp_bytes / MiB);
        }
        std::printf("  router          biases max |diff| %s, gate max |diff| %s (vs the base file), %d masked\n",
                    rp.bias_maxdiff < 0 ? "n/a" : std::to_string(rp.bias_maxdiff).c_str(),
                    rp.gate_maxdiff < 0 ? "n/a" : std::to_string(rp.gate_maxdiff).c_str(), rp.masked);
        if (rp.checked > 0) {
            std::printf("  check           %d experts: worst cos %.4f, worst rel sq err %.4f (decoded EXL3 vs the base's)\n",
                        rp.checked, rp.worst_cos, rp.worst_rel);
        }
        std::printf("  time            %.0f s\n", el);
        if (rp.checked > 0 && rp.worst_cos < 0.5) {
            std::fprintf(stderr, "tf_mtp_pack: the decoded experts do not match the base file's (cos %.3f): a layout "
                                 "mismatch, do not use the output\n", rp.worst_cos);
            return 3;
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "tf_mtp_pack: %s\n", e.what());
        return 1;
    }
}
