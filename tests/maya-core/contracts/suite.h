// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/contract-gates.md
#pragma once
#include "families.h"
#include "q4_quant.h"
#include "q4_gguf.h"

namespace contract {
// Select individual coordinates with one-hot activation rows. This tests
// dispatch and indexing for every weight type without rounding ambiguity.
inline void formats(ledger &l) {
#define FORMAT(name) {q4::T_##name, #name},
    const struct { uint32_t type; const char *name; } types[] = {Q4_WTYPES(FORMAT)};
#undef FORMAT
    constexpr int k = 256, n = 3;
    for (auto format : types) {
        const size_t stride = q4::row_bytes(format.type,k);
        bytes source(n*stride);
        for (size_t i = 0; i < source.size(); ++i) source[i] = 0x30 + (i*7+i/11)%16;
        floats unpacked(n*k);
        for (int r = 0; r < n; ++r)
            q4::dequantize_row(format.type,source.data()+stride*r,unpacked.data()+k*r,k);
        for (int t : {1,2,4,7,8,9,16,64,513}) {
            probe p(l,t);
            floats x(t*k), expected(t*n);
            for (int j = 0; j < t; ++j) {
                int col = k-1-((t-1-j)*31)%k;
                x[j*k+col] = 1;
                for (int r = 0; r < n; ++r)
                    expected[j*n+r] = float(0.0+double(unpacked[r*k+col]));
            }
            q4a_mm a{};
            a.w.data = p.put(source);
            a.w.row_bytes = stride;
            a.w.type = format.type;
            a.w.n_in = a.ldx = k;
            a.w.n_out = a.ldy = n;
            a.T = t;
            a.x = p.put(x);
            a.y = p.output(expected.size());
            p.check(format.name,[&] { p.dev.mm({},a); },a.y,expected);
            if (t == 1) {
                a.ldy = k;
                a.y = p.output(unpacked.size());
                const auto label = std::string(format.name)+" decoder";
                p.check(label.c_str(),[&] { p.dev.decode_rows({},a); },a.y,unpacked,false);
            }
        }
        std::printf("GREEN G1/G2 %s GEMV, GEMM and decoder\n",format.name);
    }
}

inline void exceptions(ledger &l) {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float tiny = std::numeric_limits<float>::denorm_min();
    const floats special{nan,inf,-inf,tiny,-tiny,-0.f,0.f,1.f};
    for (float scale : special) {
        probe p(l,1);
        q4a_elem a{};
        a.op = q4_elem_scale;
        a.alpha = scale;
        a.a = p.put(special);
        a.n = a.lda = a.ldy = int(special.size());
        a.rows = 1;
        a.y = p.output(special.size());
        auto out = p.launch([&] { p.dev.elem({},a); },a.y,special.size()*4);
        for (size_t j = 0; j < special.size(); ++j) {
            float got;
            std::memcpy(&got,out.data()+j*4,4);
            ieee(got,float(double(special[j])*scale));
        }
    }

    const int count = int(special.size()), vocab = 513;
    probe p(l,count);
    floats logits(count*vocab,-1);
    ints winners(count,257);
    for (int r = 0; r < count; ++r) {
        logits[r*vocab+257] = 2;
        logits[r*vocab+512] = special[r];
        if (!std::isfinite(special[r])) winners[r] = -1;
    }
    auto *src = p.put(logits);
    auto *scratch = p.f(256*count);
    auto *out = p.i(count,-2);
    p.check("argmax_rows", [&] {
        if (!p.dev.argmax_rows({},src,count,vocab,scratch,out))
            throw std::runtime_error("missing argmax_rows");
    }, out, winners, false, failure::nonfinite);

    auto *tmp = p.put(std::vector<q4a_top>(Q4A_ROW_NB*count*(Q4A_ROW_K+1)));
    std::vector<q4a_top> top(count*(Q4A_ROW_K+1),{-2,-2});
    auto *best = p.put(top);
    auto raw = p.launch([&] {
        if (!p.dev.top_rows({},src,count,vocab,1,tmp,best)) throw std::runtime_error("missing top_rows");
    },best,top.size()*sizeof(q4a_top));
    std::memcpy(top.data(),raw.data(),raw.size());
    for (int r = 0; r < count; ++r) {
        const int pos = r*(Q4A_ROW_K+1);
        ieee(top[pos+Q4A_ROW_K].v,winners[r]<0 ? 1.f : 0.f);
        if (winners[r]>=0 && top[pos].id != winners[r]) throw std::runtime_error("top_rows winner");
    }
}

inline void exercise(ledger &l, int t) {
    std::printf("G1/G2 T=%d warp=%d processors=%d\n",t,l.device.info(0).warp,l.device.info(0).n_cu);
    linear(l,t);
    pointwise(l,t);
    streams(l,t);
    experts(l,t);
    recurrent(l,t);
    ple(l,t);
    head(l,t);
    attention(l,t);
    selftest(l,t);
}

inline void coverage(ledger &l) {
#define FAMILY(name,type) #name,
    constexpr const char *required[] = {Q4_DEV_FAMILIES(FAMILY) "fb"};
#undef FAMILY
    for (const char *op : required) {
        const int target = std::strcmp(op,"draft_pick") ? 9 : 1;
        if (l.visits[op] != target) throw std::runtime_error(std::string("missing shapes: ")+op);
        std::printf("GREEN G1/G2 %s (%d shapes)\n",op,target);
    }
    std::puts("GREEN G3 activations, scales and winners\nGREEN G4 accumulation and separate rounding");
}

inline void run(q4_dev_ops &device) {
    ledger test{device,{},{}};
    for (int t : {1,2,4,7,8,9,16,64,513}) exercise(test,t);
    formats(test);
    exceptions(test);
    coverage(test);
}
} // namespace contract
