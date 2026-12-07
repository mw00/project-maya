// Project Maya - qwen4moe
//
// test_route.cpp - the exact router of a decode or verify step (gpu/q4k_route.h, q4_dev_ops::route):
//   expf      q4k_glibc_expf against the host's std::exp(float) on floats <= 0: every 97th bit pattern by default,
//             all 2^31 with Q4_ROUTE_FULL=1 (the router's bits rest on it: the host routes with std::exp)
//   router    q4g_route against the GPU backend's host routing (q4_route_host) on random logits, T = 1, 2, 3 and 8,
//             with ties (logits on a coarse grid, all equal): the experts, the weights and the slot lists bit for
//             bit, and the table entries (pointers, counts, columns) of one table and of two (loc)
//   merge     q4g_route_merge copies the rows of the slots whose expert is in the given helper's table
//
// One source for every backend: built as the CPU emulation at widths 16, 32 and 64 and for a GPU (nvcc -x cu).

#include "gpu/q4k_route.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#include "../../../src/qwen4moe/gpu/q4g_route.cu"

#include "q4_route.h"
#include "q4_model.h"
#include "q4_test_util.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

float h_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t h_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

void sync_dev() {
    Q4G_CHECK(Q4G(DeviceSynchronize)());
}

__global__ void route_expf_entry(uint32_t u0, uint32_t n, uint32_t step, float * y) {
    const uint32_t i = (uint32_t) blockIdx.x * (uint32_t) blockDim.x + (uint32_t) threadIdx.x;
    if (i < n) {
        y[i] = q4k_glibc_expf(q4_as_f32(u0 + i * step));
    }
}

Q4T_CASE(expf) {
    const char *   e    = std::getenv("Q4_ROUTE_FULL");
    const bool     full = e && std::strcmp(e, "1") == 0;
    const uint32_t step = full ? 1u : 97u;
    const uint32_t lo = 0x80000000u, hi = 0xff800000u;  // -0 .. -inf
    const uint32_t chunk = 1u << 24;
    q4t::dev_buf<float> dy((size_t) chunk);
    uint64_t            n = 0, bad = 0;
    std::string         ex;
    for (uint64_t u0 = lo; u0 <= hi; u0 += (uint64_t) chunk * step) {
        const uint64_t left = (hi - u0) / step + 1;
        const uint32_t m    = (uint32_t) std::min<uint64_t>(chunk, left);
        auto *         k    = &route_expf_entry;
        Q4_LAUNCH(k, dim3((m + 255) / 256), dim3(256), 0, (q4g_stream_t) 0, (uint32_t) u0, m, step, dy.p);
        Q4G_CHECK(Q4G(GetLastError)());
        sync_dev();
        const std::vector<float> got = dy.download();
        for (uint32_t i = 0; i < m; ++i) {
            const float    x = h_f32((uint32_t) (u0 + (uint64_t) i * step));
            volatile float xv = x;
            const float    want = std::exp((float) xv);
            ++n;
            if (h_u32(got[i]) != h_u32(want)) {
                if (bad++ == 0) {
                    char b[128];
                    std::snprintf(b, sizeof b, "x %a: %a want %a", (double) x, (double) got[i], (double) want);
                    ex = b;
                }
            }
        }
    }
    Q4T_CHECK(bad == 0, "expf: %llu of %llu differ from std::exp (first: %s)", (unsigned long long) bad,
              (unsigned long long) n, ex.c_str());
    std::printf("expf: %llu floats <= 0 (every %u-th), the host's std::exp bit for bit\n", (unsigned long long) n,
                step);
}

// one table's expected entries from the host's slots: the experts of table tb in increasing order
struct want_tab {
    std::vector<int32_t> experts, first, count;
};

Q4T_CASE(router) {
    q4t::rng      r(0x70a7e001);
    const int     ne = 256, k0 = 8;
    q4::hparams   hp;
    hp.n_expert_groups = 1;
    // fake weight placement: gate / up / down data at distinct bases, stride per expert; sign-scale bases
    const uint64_t   stride = 4096;
    uint8_t * const  gbase = reinterpret_cast<uint8_t *>(uintptr_t(0x100000000ull));
    uint8_t * const  ubase = reinterpret_cast<uint8_t *>(uintptr_t(0x200000000ull));
    uint8_t * const  dbase = reinterpret_cast<uint8_t *>(uintptr_t(0x300000000ull));
    uint16_t * const sbase = reinterpret_cast<uint16_t *>(uintptr_t(0x400000000ull));
    struct cfg {
        int  T;
        int  kind;  // 0 normal, 1 a coarse grid (ties), 2 all equal
        bool two;   // two tables
    };
    const cfg cfgs[] = {{1, 0, false}, {2, 0, false}, {3, 0, true}, {8, 0, true},
                        {1, 1, false}, {8, 1, true},  {1, 2, false}, {4, 2, true}};
    int       ok_cases = 0;
    for (const cfg & c : cfgs) {
        const int          S = c.T * k0, Z = std::min(ne, S);
        std::vector<float> lg((size_t) (c.T * ne));
        for (float & v : lg) {
            const float g = (float) q4t::normal_vec(r, 1)[0] * 3.0f;
            v             = c.kind == 0 ? g : c.kind == 1 ? std::round(g * 2.0f) / 2.0f : 0.5f;
        }
        std::vector<int8_t> loc((size_t) ne, 0);
        for (int8_t & l : loc) {
            l = c.two ? (int8_t) (r.next() & 1u) : 0;
        }
        // the host: q4_route_host, then the counting order of the forward
        std::vector<float>   probs = lg;
        std::vector<int32_t> sel;
        std::vector<float>   wts;
        q4_route_host(probs, c.T, ne, k0, hp, sel, wts);
        std::vector<int32_t> first((size_t) ne + 1, 0), cols((size_t) S);
        for (int s = 0; s < S; ++s) {
            ++first[(size_t) sel[(size_t) s] + 1];
        }
        for (int e = 0; e < ne; ++e) {
            first[(size_t) e + 1] += first[(size_t) e];
        }
        {
            std::vector<int32_t> at(first.begin(), first.end() - 1);
            for (int s = 0; s < S; ++s) {
                cols[(size_t) at[(size_t) sel[(size_t) s]]++] = s;
            }
        }
        const int n_tabs = c.two ? 2 : 1;
        want_tab  wt[2];
        for (int e = 0; e < ne; ++e) {
            const int n = first[(size_t) e + 1] - first[(size_t) e];
            if (n > 0) {
                const int tb = loc[(size_t) e];
                wt[tb].experts.push_back(e);
                wt[tb].first.push_back(first[(size_t) e]);
                wt[tb].count.push_back(n);
            }
        }
        // the device
        q4t::dev_buf<float>    dlg(lg), dw((size_t) S);
        q4t::dev_buf<int32_t>  dsel((size_t) S), dcols((size_t) S), dgn((size_t) (2 * n_tabs));
        q4t::dev_buf<uint32_t> dcnt(std::vector<uint32_t>((size_t) ne, 0u));
        q4t::dev_buf<uint8_t>  dgm((size_t) (n_tabs * 3 * Z) * sizeof(q4a_mm_gm));
        q4t::dev_buf<int8_t>   dloc(loc);
        q4a_route a{};
        a.logits = dlg.p;
        a.ld     = ne;
        a.T      = c.T;
        a.ne     = ne;
        a.k0     = k0;
        a.sel    = dsel.p;
        a.wts    = dw.p;
        a.cols   = dcols.p;
        a.counts = dcnt.p;
        a.loc    = c.two ? dloc.p : nullptr;
        a.Z      = Z;
        a.n_tabs = n_tabs;
        float * const ygu = reinterpret_cast<float *>(uintptr_t(0x500000000ull));
        float * const ydn = reinterpret_cast<float *>(uintptr_t(0x600000000ull));
        for (int tb = 0; tb < n_tabs; ++tb) {
            q4a_route_t & t = a.tabs[tb];
            t.dev           = tb;
            const auto x    = [&](uint8_t * base, int n_in, int n_out) {
                q4a_route_x v;
                v.data   = base + (uint64_t) tb * 0x10000000ull;
                v.stride = stride;
                v.suh    = sbase + (uint64_t) tb * 0x1000000ull;
                v.svh    = sbase + 0x8000000ull + (uint64_t) tb * 0x1000000ull;
                v.n_in   = n_in;
                v.n_out  = n_out;
                return v;
            };
            t.gate = x(gbase, 2048, 512);
            t.up   = x(ubase, 2048, 512);
            t.down = x(dbase, 512, 2048);
            t.cols = dcols.p + tb * 1000;  // (only the address is checked)
            t.y_gu = ygu + tb * 0x100000;
            t.y_dn = ydn + tb * 0x100000;
            t.nff  = 512;
            t.gm   = reinterpret_cast<q4a_mm_gm *>(dgm.p) + tb * 3 * Z;
            t.gn   = dgn.p + 2 * tb;
        }
        q4g_route((q4g_stream_t) 0, a);
        sync_dev();
        const std::vector<int32_t>  gsel = dsel.download(), gcols = dcols.download(), ggn = dgn.download();
        const std::vector<float>    gw   = dw.download();
        const std::vector<uint32_t> gcnt = dcnt.download();
        const std::vector<uint8_t>  graw = dgm.download();
        std::vector<q4a_mm_gm>      gm(graw.size() / sizeof(q4a_mm_gm));
        std::memcpy(gm.data(), graw.data(), graw.size());
        char tag[64];
        std::snprintf(tag, sizeof tag, "T %d kind %d tables %d", c.T, c.kind, n_tabs);
        bool good = true;
        good      = good && gsel == sel;
        Q4T_CHECK(gsel == sel, "%s: the experts differ", tag);
        good = good && q4t::check_bits(std::string(tag) + ": weights", gw, wts);
        Q4T_CHECK(gcols == cols, "%s: the slot lists differ", tag);
        good = good && gcols == cols;
        uint64_t cnt = 0;
        for (uint32_t v : gcnt) {
            cnt += v;
        }
        Q4T_CHECK(cnt == (uint64_t) S, "%s: %llu routing counts for %d slots", tag, (unsigned long long) cnt, S);
        for (int tb = 0; tb < n_tabs; ++tb) {
            const want_tab & w  = wt[tb];
            const int        nd = (int) w.experts.size();
            Q4T_CHECK(ggn[(size_t) (2 * tb)] == 2 * nd && ggn[(size_t) (2 * tb + 1)] == nd,
                      "%s: table %d counts %d / %d, want %d / %d", tag, tb, ggn[(size_t) (2 * tb)],
                      ggn[(size_t) (2 * tb + 1)], 2 * nd, nd);
            const q4a_route_t & t = a.tabs[tb];
            for (int i = 0; i < nd; ++i) {
                const int        e  = w.experts[(size_t) i];
                const q4a_mm_gm & g = gm[(size_t) (tb * 3 * Z + 2 * i)];
                const q4a_mm_gm & u = gm[(size_t) (tb * 3 * Z + 2 * i + 1)];
                const q4a_mm_gm & d = gm[(size_t) (tb * 3 * Z + 2 * Z + i)];
                const bool        right =
                    g.data == t.gate.data + (uint64_t) e * stride && u.data == t.up.data + (uint64_t) e * stride &&
                    d.data == t.down.data + (uint64_t) e * stride && g.suh == t.gate.suh + (uint64_t) e * 2048 &&
                    g.svh == t.gate.svh + (uint64_t) e * 512 && d.suh == t.down.suh + (uint64_t) e * 512 &&
                    d.svh == t.down.svh + (uint64_t) e * 2048 && g.cols == t.cols + w.first[(size_t) i] &&
                    d.cols == g.cols && u.cols == g.cols && g.T == w.count[(size_t) i] && u.T == g.T &&
                    d.T == g.T && g.y == t.y_gu && u.y == t.y_gu + 512 && d.y == t.y_dn;
                Q4T_CHECK(right, "%s: table %d entry %d (expert %d) wrong", tag, tb, i, e);
                good = good && right;
            }
        }
        ok_cases += good ? 1 : 0;
    }
    std::printf("router: %d of %d configurations = q4_route_host (experts, weights, slot lists, tables)\n", ok_cases,
                (int) (sizeof cfgs / sizeof cfgs[0]));
}

Q4T_CASE(merge) {
    q4t::rng                   r(0x70a7e002);
    const int                  S = 16, n = 300;
    std::vector<int32_t>       sel((size_t) S);
    std::vector<int8_t>        loc(8);
    for (int s = 0; s < S; ++s) {
        sel[(size_t) s] = (int32_t) (r.next() % 8u);
    }
    for (int8_t & l : loc) {
        l = (int8_t) (r.next() % 3u);
    }
    const std::vector<float> src = q4t::normal_vec(r, (size_t) (S * n)), dst0 = q4t::normal_vec(r, (size_t) (S * n));
    q4t::dev_buf<int32_t>    dsel(sel);
    q4t::dev_buf<int8_t>     dloc(loc);
    q4t::dev_buf<float>      dsrc(src), ddst(dst0);
    q4a_route_merge          m;
    m.sel = dsel.p;
    m.loc = dloc.p;
    m.src = dsrc.p;
    m.dst = ddst.p;
    m.n     = n;
    m.S     = S;
    m.which = 2;
    q4g_route_merge((q4g_stream_t) 0, m);
    sync_dev();
    std::vector<float> want = dst0;
    for (int s = 0; s < S; ++s) {
        if (loc[(size_t) sel[(size_t) s]] == 2) {
            std::memcpy(want.data() + (size_t) s * n, src.data() + (size_t) s * n, (size_t) n * sizeof(float));
        }
    }
    q4t::check_bits("merge: the rows of the slots in table 2", ddst.download(), want);
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_route");
}
