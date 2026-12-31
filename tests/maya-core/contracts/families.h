// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/contract-gates.md
#pragma once
#include "probe.h"
#include "gpu/q4a_gdn.h"
#include "gpu/q4a_hc.h"
#include "gpu/q4a_norm.h"
#include "gpu/q4a_moe.h"
#include <numeric>

namespace contract {
// The dyadic inputs below keep each intermediate exactly representable.
// This makes the double-precision formulas independent of reduction order.
inline void linear(ledger &l, int t) {
    constexpr int n = 19, k = 33;
    auto x = rows(t,k), w = rows(n,k);
    {
        probe p(l,t);
        q4a_mm a{};
        a.w = p.weight(w,k,n);
        a.T = t;
        a.x = p.put(x);
        a.ldx = k;
        a.y = p.output(t*n);
        a.ldy = n;
        floats ref(t*n);
        for (int r = 0; r < t; ++r)
            for (int j = 0; j < n; ++j) {
                double dot = 0;
                for (int h = 0; h < k; ++h) dot += double(w[j*k+h])*x[r*k+h];
                ref[r*n+j] = float(dot);
            }
        VERIFY(mm, a, a.y, ref);
    }
    {
        probe p(l,t);
        q4a_mm a{};
        a.w = p.weight(x,k,t);
        a.T = 1;
        a.ldy = k;
        a.y = p.output(x.size());
        VERIFY(decode_rows, a, a.y, x);
    }
    {
        probe p(l,t);
        q4a_mm a{};
        a.w.n_in = a.ldx = 32;
        a.T = t;
        a.ldy = 10;
        floats data(t*32), ref(t*10);
        for (int r = 0; r < t; ++r) {
            int sum = 0;
            for (int j = 0; j < 32; ++j) {
                const int code = j ? (t-r+j)%31-15 : 127;
                data[r*32+j] = float(code)*0.5f;
                reinterpret_cast<unsigned char *>(ref.data()+10*r)[j] = (unsigned char)code;
                sum += code;
            }
            ref[r*10+8] = 0.5f;
            ref[r*10+9] = float(sum);
        }
        a.x = p.put(data);
        a.y = p.output(ref.size());
        VERIFY(quant_q8, a, a.y, ref);
    }
}

inline void pointwise(ledger &l, int t) {
    constexpr int n = 257;
    const auto x = rows(t,n);
    {
        probe p(l,t);
        q4a_elem a{};
        a.rows = t;
        a.op = q4_elem_scale;
        a.alpha = -1.25f;
        a.lda = a.ldy = a.n = n;
        a.a = p.put(x);
        a.y = p.output(x.size());
        auto ref = x;
        for (auto &v : ref) v = float(double(v)*a.alpha);
        VERIFY(elem, a, a.y, ref);
    }
    {
        probe p(l,t);
        q4a_steer a{};
        a.rows = t;
        a.ldy = a.n = n;
        a.y = p.put(x);
        floats dir(n);
        dir.back() = 1;
        a.dir = p.put(dir);
        a.scale = 0.25f;
        auto ref = x;
        for (int j = n-1; j < t*n; j += n) ref[j] = float(double(x[j])*0.75);
        VERIFY(steer, a, a.y, ref);
    }
    {
        probe p(l,t);
        floats input(t*n);
        for (int j = 0; j < t*n; ++j) input[j] = x[j]<0 ? -2.f : 2.f;
        q4a_norm a{};
        a.x = p.put(input);
        a.y = p.output(input.size());
        a.rows = t;
        a.ldx = a.ldy = a.n = n;
        a.post = 1.5f;
        for (auto &v : input) v = float(double(v)*a.post/std::sqrt(4.0));
        VERIFY(norm, a, a.y, input);
    }
    {
        probe p(l,t);
        // Rounded product is 1. Fusing the subtraction leaves a nonzero residue.
        const float high = 1.f+0x1p-13f, low = 1.f-0x1p-13f;
        auto input = x;
        floats angles;
        for (int r = 0; r < t; ++r) {
            input[r*n] = high;
            input[r*n+1] = 1;
            angles.insert(angles.end(), {low,1});
        }
        q4a_rope a{p.put(input), n, p.output(input.size()), n, t, n, p.put(angles), 2, 1, 2};
        for (int r = 0; r < t; ++r) {
            input[r*n] = float(double(high)*low)-1;
            input[r*n+1] = float(double(high)+low);
        }
        VERIFY(rope, a, a.y, input, true, failure::precision);
    }
    {
        probe p(l,t);
        q4a_fb a{};
        a.op = q4fb_tap;
        a.seq = p.sequence();
        a.n = n;
        a.hc = 3;
        a.alpha = 1;
        floats data(3*t*n), ref(t*n);
        for (int r = 0; r < t; ++r) {
            for (int j = 0; j < n; ++j) {
                const int pos = r*3*n+j;
                data[pos] = 8192;
                data[pos+n] = float(1+(t-1-r+j)%3);
                data[pos+2*n] = -8192;
                ref[r*n+j] = float(double(data[pos])+data[pos+n]+data[pos+2*n]);
            }
        }
        a.a = p.put(data);
        a.y = p.output(ref.size());
        VERIFY(fb, a, a.y, ref, true, failure::precision);
    }
}

inline void streams(ledger &l, int t) {
    constexpr int n = 17, h = 2;
    const auto x = rows(t,n*h);
    probe p(l,t);
    q4a_hc a{};
    a.mix = {p.weight(floats(h*n*16),16,h*n), p.put(x),h*n,p.f(t*16,1),16,p.output(t*n),n,t,h,n};
    floats ref(t*n);
    for (int r = 0; r < t; ++r)
        for (int j = 0; j < n; ++j) ref[r*n+j] = float((double(x[2*r*n+j])+x[2*r*n+n+j])/4);
    VERIFY(hc_up_mix, a, a.mix.mixed, ref);
    a.combine = {p.put(x),h*n,p.put(ref),n,p.f(t*h),t,h,n};
    auto answer = x;
    for (int j = 0; j < t*n*h; ++j) answer[j] += ref[j/(n*h)*n+j%n];
    VERIFY(hc_combine, a, a.combine.res, answer);
}

inline void experts(ledger &l, int t) {
    {
        probe p(l,t);
        q4a_router a{};
        a.T = t;
        a.ne = a.ld = 5;
        a.k0 = a.n_groups = a.n_group_used = 1;
        ints ref(t);
        floats scores(t*5);
        for (int r = 0; r < t; ++r) {
            ref[r] = (t-r)%5;
            scores[5*r+ref[r]] = 2;
        }
        a.logits = p.put(scores);
        a.sg_logit = p.f(t);
        a.sg = p.output(t);
        a.wts = p.output(t);
        a.sel = p.i(t,-1);
        VERIFY(router, a, a.sel, ref);
    }
    probe p(l,t);
    q4a_moe a{};
    a.T = t;
    a.n_expert = t;
    a.k0 = a.k_il = a.n_embd = a.n_ff = 1;
    a.ldx = a.lsel = a.lwt = a.lda = a.ldlane = a.ldh = a.ldo = 1;
    a.gate_up = p.weight(floats(2*t,1),1,2);
    a.gate_up.expert_stride = 8;
    a.down = p.weight(floats(t,2),1,1);
    a.down.expert_stride = 4;
    ints index(t);
    std::iota(index.begin(),index.end(),0);
    a.sel = p.put(index);
    a.cur = p.f(t,32);
    a.wts = p.f(t,0.5f);
    a.sh = p.f(t,1);
    a.act = p.output(t);
    a.out = p.output(t);
    a.lane = p.output(t);
    a.n_tiles = q4a_moe_tile_cap(t,1,t);
    a.tiles = p.i(3*a.n_tiles,-1);
    a.bucket = p.i(t,-1);
    a.counts = p.i(t);
    VERIFY(moe_count, a, a.counts, ints(t,1), false);
    a.counts = p.i(t,1);
    VERIFY(moe_scan, a, a.counts, index, false);
    // A distinct expert per row makes even the atomic fill order unique.
    a.counts = p.put(index);
    VERIFY(moe_fill, a, a.bucket, index, false);
    a.bucket = nullptr;
    a.tiles = nullptr;
    a.n_tiles = 0;
    // At 32 the rounded sigmoid is exactly one.
    VERIFY(moe_up, a, a.act, floats(t,float(1024.0/(1.0+std::exp(-32.0)))));
    auto ref = rows(t,1);
    a.act = p.put(ref);
    for (auto &v : ref) v = float(double(v)*2*0.5+1);
    VERIFY(moe_down, a, a.out, ref);
}

inline void recurrent(ledger &l, int t) {
    constexpr int s = 16, cd = 3*s;
    probe p(l,t);
    q4a_gdn a{};
    a.seq = p.sequence();
    a.Hk = a.Hv = a.dc = 1;
    a.S = s;
    a.qkv = p.f(t*cd,2);
    a.ld_qkv = cd;
    a.conv_w = p.f(cd,3);
    a.x_raw = p.output(t*cd);
    a.x = p.output(t*cd);
    VERIFY(gdn_conv, a, a.x_raw, floats(t*cd,6), false);

    a.x = p.f(t*cd,1);
    a.b = a.al = p.f(t);
    a.ld_b = a.ld_al = 1;
    a.dt = a.a = p.f(1);
    a.beta = p.output(t);
    a.g = p.output(t);
    VERIFY(gdn_prep, a, a.beta, floats(t,0.5f));

    // Unit query and key select the first state column. A unit update
    // replaces that column with the current value, even across WY chunks.
    floats qkv(t*cd), ref = rows(t,s);
    for (int r = 0; r < t; ++r) {
        qkv[r*cd] = qkv[r*cd+s] = 1;
        for (int j = 0; j < s; ++j) qkv[r*cd+2*s+j] = ref[r*s+j]*4;
    }
    a.x = p.put(qkv);
    a.beta = p.f(t,1);
    a.g = p.f(t);
    a.st = {reinterpret_cast<uint8_t *>(p.f(s*s)),s*s*4};
    a.o = p.output(t*s);
    a.wy_floats = q4a_gdn_wy_floats(1,s,t);
    a.wy = p.output(a.wy_floats);
    VERIFY(gdn_scan, a, a.o, ref, false);
    VERIFY(gdn_wy, a, a.o, ref, false);

    a.o = p.f(t*s,2);
    a.z = p.f(t*s);
    a.ld_z = a.ld_y = s;
    a.norm_w = p.f(s,3);
    a.y = p.output(t*s);
    VERIFY(gdn_out, a, a.y, floats(t*s,1.5f));
}

inline void ple(ledger &l, int t) {
    constexpr int n = 23;
    probe p(l,t);
    q4a_ple a{};
    a.seq = p.sequence();
    a.n_embd = n;
    a.keyn = p.f(t*n);
    a.query = p.f(t*n,2);
    auto ref = rows(t,n);
    a.value = p.put(ref);
    a.norm_w = p.f(n,1);
    a.gate = p.output(t);
    a.gated = p.output(t*n);
    a.normalized = p.output(t*n);
    for (float &v : ref) v *= 0.5f;
    VERIFY(ple_gate, a, a.gated, ref);
    a.ngram = a.hist = 1;
    a.kern = 2;
    a.st = {reinterpret_cast<uint8_t *>(p.f(n)),n*4};
    a.normalized = p.f(t*n,1);
    a.conv_w = p.f(2*n);
    a.gated = p.put(ref);
    a.conv = p.output(t*n);
    a.res = p.f(t*n,2);
    for (float &v : ref) v += 2;
    VERIFY(ple_conv, a, a.res, ref, false);
}

template<class F> void fused(ledger &l, const char *name, F unused) {
    try {
        unused();
    } catch (const std::exception &e) {
        const std::string why = e.what();
        if (why.find(name) == std::string::npos || why.find("not built") == std::string::npos) throw;
        ++l.visits[name];
        return;
    }
    throw std::runtime_error(std::string(name)+" became callable and needs its own case");
}

inline void attention(ledger &l, int t) {
    constexpr int n = 16;
    probe p(l,t);
    auto seq = p.sequence(t);
    q4a_kv kv{};
    kv.nkv = kv.max_pages = 1;
    kv.hd = n;
    kv.page_tab = p.i(1);
    kv.page_cells = kv.n_ctx = t;
    kv.cell_pos = p.i(t*3);
    kv.v_off = size_t(t)*n*4;
    kv.page_bytes = 2*kv.v_off;
    kv.pages = reinterpret_cast<uint8_t *>(p.output(t*n*2));
    q4a_attn_prep prep{};
    prep.seq = seq;
    prep.kv = kv;
    prep.qg = p.f(2*t*n,2);
    prep.k = prep.v = p.f(t*n,1);
    prep.ldqg = n*2;
    prep.ldk = prep.ldv = n;
    prep.q_norm = prep.k_norm = p.f(n,3);
    prep.nh = 1;
    prep.q = p.output(t*n);
    prep.gate = p.output(t*n);
    VERIFY(attn_prep, prep, prep.q, floats(t*n,3));

    q4a_attn a{};
    a.seq = seq;
    a.kv = kv;
    a.kv.pages = reinterpret_cast<uint8_t *>(p.f(2*t*n,2));
    a.nh = 1;
    a.scale = 0.25f;
    a.q = a.gate = p.f(t*n);
    a.ns_max = q4a_attn_ns(t);
    a.part = p.output(size_t(std::min(t,q4a_attn_ta))*q4a_attn_slots*(n+2));
    a.out = p.output(t*n);
    // Uniform scores, value two and gate zero give one after the merge.
    VERIFY(attn, a, a.out, floats(t*n,1), false);
    fused(l,"attn_merge",[&] { p.dev.attn_merge({},a); });

    q4a_qsa q{};
    auto &pool = q.pool;
    pool.seq = seq;
    pool.kv = kv;
    pool.kp = 1;
    pool.idim = pool.ldk = n;
    auto *keys = p.output(t*n);
    pool.kv.pages = reinterpret_cast<uint8_t *>(keys);
    pool.kraw = p.f(t*n,2);
    pool.k_norm = p.f(n,3);
    pool.st = {reinterpret_cast<uint8_t *>(p.f(n)),n*4};
    q.pools_cap = q.max_pools = t;
    VERIFY(qsa_pool, q, keys, floats(t*n,3), false);

    auto &sel = q.sel;
    sel.kv = kv;
    sel.seq = seq;
    sel.ih = sel.kp = sel.top_k = sel.ld_pools = 1;
    sel.idim = n;
    sel.iq = p.f(t*n,1);
    sel.wgt = 0.25f;
    sel.ld_score = q4a_kpool_pad(t);
    sel.score = p.output(std::min(t,q4a_attn_ta)*sel.ld_score);
    sel.n_sel = p.i(t,-1);
    sel.pools = p.i(t,-1);
    // Increasing keys make the most recent visible pool the unique winner.
    floats ranked(t*n);
    ints chosen(t);
    for (int r = 0; r < t; ++r) {
        ranked[r*n] = float(r+1);
        chosen[r] = r;
    }
    sel.kv.pages = reinterpret_cast<uint8_t *>(p.put(ranked));
    VERIFY(qsa_score, q, sel.pools, chosen, false);
    fused(l,"qsa_topk",[&] { p.dev.qsa_topk({},q); });
}

inline void head(ledger &l, int t) {
    constexpr int n = 17;
    probe p(l,t);
    q4a_head a{};
    a.seq = p.sequence();
    a.n_embd = n;
    a.hc = 1;
    a.embd = p.weight(floats(n,3),n,1);
    a.rows = p.output(t*n);
    VERIFY(embed, a, a.rows, floats(t*n,3));
    a.h = p.f(t*n,-2);
    a.e = p.f(t*n,4);
    a.hnorm = a.enorm = p.f(n,1);
    a.cat = p.output(t*2*n);
    floats ref(t*2*n,1);
    for (int r = 0; r < t; ++r)
        std::fill_n(ref.begin()+(2*r+1)*n,n,-1.f);
    VERIFY(mtp_in, a, a.cat, ref);
    if (t == 1) {
        floats scores(513);
        scores.back() = 2;
        a.logits = p.put(scores);
        a.n_vocab = 513;
        a.n_max = 1;
        a.stop = p.i(1);
        a.tokens = p.i(1,-1);
        a.p_top = p.output(1);
        VERIFY(draft_pick, a, a.tokens, ints{512}, false);
    }
}

inline void selftest(ledger &l, int t) {
    probe p(l,t);
    q4a_selftest a{};
    a.nt = 64;
    a.n_groups = t;
    a.x = p.f(64*t,2);
    a.tf = p.output(t*64*4);
    a.ti = p.i(t*64*2);
    a.gf = p.output(t*2);
    a.gi = p.i(t*2);
    a.info = p.i(1);
    floats ref(t*2,2);
    for (int r = 0; r < t; ++r) ref[2*r] = 128;
    VERIFY(selftest, a, a.gf, ref);
}
#undef VERIFY
} // namespace contract
