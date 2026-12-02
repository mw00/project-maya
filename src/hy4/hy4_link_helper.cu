// src/hy4/hy4_link_helper.cu - maya-hy4's link helper (hy4_link.hpp): `maya-hy4 --link-helper FD:BYTES --pack P`,
// started by a lead engine, holds the routed experts this GPU's memory takes and computes the ones the lead leaves
// to it; `maya-hy4 --link-bench L --pack P` times one layer's experts on this GPU without a lead.
#include "hy4_link_gpu.cuh"

#include "hy4_kernels.cuh"
#include "hy4_lane.hpp"
#include "hy4_pack.hpp"
#include "../ds4/ds4_iq.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>

#if defined(__linux__)
#include <signal.h>
#include <sys/prctl.h>
#endif

namespace hy4::link {
namespace {

namespace iq = maya::ds4::gguf::iq;
constexpr int W = k::kMaxWin;

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// (ggml's type numbers of the block types a routed expert comes in: hy4_model.cu's type_id)
int type_id(const std::string& t) {
    static const std::pair<const char*, int> names[] = {
        {"Q8_0", 8},    {"Q2_K", 10},    {"Q3_K", 11},  {"Q4_K", 12},   {"Q5_K", 13},  {"Q6_K", 14},  {"IQ2_XXS", 16},
        {"IQ2_XS", 17}, {"IQ3_XXS", 18}, {"IQ1_S", 19}, {"IQ4_NL", 20}, {"IQ3_S", 21}, {"IQ2_S", 22}, {"IQ4_XS", 23},
        {"IQ1_M", 29}};
    for (const auto& [n, i] : names)
        if (t == n) return i;
    return -1;
}
bool cu(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    (void) cudaGetLastError();
    return false;
}

// A MoE layer's routed experts in the pack, and the blob the lead's GPUs make of one (hy4_model.cu's layer load: gate,
// up and down side by side, each a whole number of 256 bytes)
struct PackLayer {
    LayerInfo li;
    const uint8_t *sg = nullptr, *su = nullptr, *sd = nullptr;
    size_t gb = 0, db = 0;   // an expert's bytes in the gate (= up) tensor, in the down tensor
};
bool pack_layer(const Pack& pk, int il, PackLayer& o, std::string& err) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const Tensor *tg = pk.get(p + "ffn_gate_exps.weight"), *tu = pk.get(p + "ffn_up_exps.weight"),
                 *td = pk.get(p + "ffn_down_exps.weight");
    if (!tg || !tu || !td) {
        err = "layer " + std::to_string(il) + " has no routed experts";
        return false;
    }
    const int lat = pk.g.n_lat, ff = pk.g.n_ff_exp;
    const int g = type_id(tg->type), d = type_id(td->type);
    if (g < 0 || d < 0 || !iq::expert_supported(g) || !iq::expert_supported(d) || tu->type != tg->type ||
        tg->n(0) != lat || tg->n(1) != ff || tg->n(2) != pk.g.n_expert || td->n(0) != ff || td->n(1) != lat ||
        td->n(2) != pk.g.n_expert) {
        err = p + ": routed experts " + tg->type + " / " + tu->type + " / " + td->type + " (not the link's)";
        return false;
    }
    auto al = [](size_t b) { return (b + 255) / 256 * 256; };
    o.gb = iq::row_bytes(g, lat) * (size_t) ff;
    o.db = iq::row_bytes(d, ff) * (size_t) lat;
    o.li.il = il;
    o.li.tg = g;
    o.li.td = d;
    o.li.ffe = ff;
    o.li.limit = pk.g.limit[(size_t) il];
    o.li.tr[0] = 0;
    o.li.tr[1] = al(o.gb);
    o.li.tr[2] = 2 * al(o.gb);
    o.li.blob = al(2 * al(o.gb) + o.db);
    o.sg = pk.data(*tg);
    o.su = pk.data(*tu);
    o.sd = pk.data(*td);
    return true;
}
// Experts e[0 .. n) of a layer as blobs in host memory, read from the pack on a few threads (the file's pages come at
// the drive's pace: several readers keep it busy)
void fill_blobs(const PackLayer& pl, const int* e, int n, uint8_t* host, int threads) {
    auto one = [&](int i) {
        uint8_t* b = host + (size_t) i * pl.li.blob;
        const size_t x = (size_t) e[i];
        std::memcpy(b + pl.li.tr[0], pl.sg + x * pl.gb, pl.gb);
        std::memcpy(b + pl.li.tr[1], pl.su + x * pl.gb, pl.gb);
        std::memcpy(b + pl.li.tr[2], pl.sd + x * pl.db, pl.db);
    };
    threads = std::max(1, std::min(threads, n));
    std::vector<std::thread> th;
    for (int t = 1; t < threads; ++t)
        th.emplace_back([&, t] {
            for (int i = t; i < n; i += threads) one(i);
        });
    for (int i = 0; i < n; i += threads) one(i);
    for (auto& x : th) x.join();
}

bool parent_gone(pid_t lead) {
#if defined(__linux__)
    return getppid() != lead;
#else
    (void) lead;
    return false;
#endif
}

}  // namespace

// ------------------------------------------------------------------------------------------------ the GPU side
Gpu::~Gpu() {
    if (dev_ >= 0) (void) cudaSetDevice(dev_);
    if (s_ != nullptr) {
        (void) cudaStreamSynchronize(s_);
        (void) cudaStreamDestroy(s_);
    }
    for (void* p : allocs_) (void) cudaFree(p);
}

template <class T>
bool Gpu::alloc(T*& p, size_t n, std::string& err) {
    void* v = nullptr;
    const size_t bytes = (std::max<size_t>(n * sizeof(T), 256) + 255) & ~(size_t) 255;
    if (!cu(cudaMalloc(&v, bytes), "the helper's memory", err)) {
        err += " (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    allocs_.push_back(v);
    p = (T*) v;
    return true;
}

size_t Gpu::token_bytes(int n_used, int n_lat, int ffe_max) {
    const size_t lat = (size_t) n_lat, ffe = (size_t) ffe_max;
    (void) n_used;
    return 3 * W * lat + 3 * W * lat / 32 * 4 + 16 * W * ffe * 5 + 16 * W * ffe / 32 * 4 + 16 * W * lat * 4 +
           (size_t) (16 * W + 1 + 16) * 8 + (size_t) (32 * W + 3) * 4 + 16 * 256;
}
size_t Gpu::prompt_bytes(int n_expert, int n_lat, int ffe_max, int t_cap) {
    const size_t T = (size_t) t_cap;
    return 16 * T * (size_t) ffe_max * 2 + 16 * T * (size_t) n_lat * 4 + (size_t) (n_expert + 1) * 4 + 32 * T * 4 + 5 * 256;
}

bool Gpu::open(int dev, int n_expert, int n_used, int n_lat, int ffe_max, std::string& err) {
    if (n_used < 1 || n_used > 16 || n_lat % 32 || ffe_max % 32) {
        err = "the link's kernels take up to 16 picks a token and rows of a multiple of 32 values";
        return false;
    }
    if (!cu(cudaSetDevice(dev), "the helper's GPU", err)) return false;
    dev_ = dev;
    cudaDeviceProp pr{};
    if (cudaGetDeviceProperties(&pr, dev) == cudaSuccess) name_ = pr.name;
    else (void) cudaGetLastError();
    int in = 0;
    if (cudaDeviceGetAttribute(&in, cudaDevAttrIntegrated, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        in = 0;
    }
    integrated_ = in != 0;
    if (!cu(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking), "the helper's stream", err)) return false;
    ne_ = n_expert;
    nu_ = n_used;
    lat_ = n_lat;
    ffe_ = ffe_max;
    const size_t lat = (size_t) n_lat, ffe = (size_t) ffe_max;
    return alloc(xq_, W * lat, err) && alloc(xd_, W * lat / 32, err) && alloc(x2q_, 2 * W * lat, err) &&
           alloc(x2d_, 2 * W * lat / 32, err) && alloc(eh_, 16 * W * ffe, err) && alloc(ehq_, 16 * W * ffe, err) &&
           alloc(ehd_, 16 * W * ffe / 32, err) && alloc(part_, 16 * W * lat, err) &&
           alloc(grp_ptr_, 16 * W + 1, err) && alloc(plan_, 16, err) && alloc(grp_start_, 16 * W + 2, err) &&
           alloc(grp_ent_, 16 * W, err) && alloc(n_groups_, 1, err);
}

bool Gpu::prompt_scratch(int t_cap, std::string& err) {
    if (t_cap <= W) return true;
    const size_t T = (size_t) t_cap;
    if (!(alloc(sh16_, 16 * T * (size_t) ffe_, err) && alloc(sy_, 16 * T * (size_t) lat_, err) &&
          alloc(bounds_, (size_t) ne_ + 1, err) && alloc(stok_, 16 * T, err) && alloc(srow_, 16 * T, err)))
        return false;
    t_cap_ = t_cap;
    return true;
}

int Gpu::add_layer(const LayerInfo& li, int n_own, std::string& err) {
    if (li.ffe > ffe_ || li.ffe % 32) {
        err = "layer " + std::to_string(li.il) + ": experts wider than the helper's scratch";
        return -1;
    }
    Layer l;
    l.li = li;
    l.n_own = n_own;
    if (!alloc(l.blobs, (size_t) li.blob * (size_t) std::max(1, n_own), err) || !alloc(l.take, (size_t) ne_, err)) return -1;
    const std::vector<int> none((size_t) ne_, -1);
    if (!cu(cudaMemcpy(l.take, none.data(), sizeof(int) * (size_t) ne_, cudaMemcpyHostToDevice), "the take table", err))
        return -1;
    L_.push_back(l);
    return (int) L_.size() - 1;
}

bool Gpu::put_blobs(int layer, int first, int n, const uint8_t* host, std::string& err) {
    Layer& l = L_[(size_t) layer];
    if (first < 0 || n < 0 || first + n > l.n_own) {
        err = "layer " + std::to_string(l.li.il) + ": blobs outside its slots";
        return false;
    }
    return n == 0 || cu(cudaMemcpy(l.blobs + (size_t) first * l.li.blob, host, (size_t) n * l.li.blob,
                                   cudaMemcpyHostToDevice), "an expert's upload", err);
}

bool Gpu::set_take(int layer, const int* take, std::string& err) {
    Layer& l = L_[(size_t) layer];
    for (int e = 0; e < ne_; ++e)
        if (take[e] >= l.n_own) {
            err = "layer " + std::to_string(l.li.il) + ": a take table past its slots";
            return false;
        }
    // (between calls: the stream is idle, and the copy returns done)
    return cu(cudaMemcpy(l.take, take, sizeof(int) * (size_t) ne_, cudaMemcpyHostToDevice), "the take table", err);
}

bool Gpu::run(int layer, int T, const int* ids, float* w, const float* lat_rows, float* out, unsigned* flag,
              unsigned seq, std::string& err) {
    if (layer < 0 || layer >= (int) L_.size() || T < 1) {
        err = "a call for no layer of the helper's";
        return false;
    }
    Layer& l = L_[(size_t) layer];
    const int lat = lat_, nu = nu_, ffe = l.li.ffe;
    cudaStream_t s = s_;
    bool ok = true;
    if (T <= W) {
        // hy4_model.cu's routed_token: the rows as int8 with their scales, the plan (one token) or the groups (a
        // window's entries by expert), gate / up, the activations as int8, down, each token's weighted sum
        iq::Args a;
        a.tr[0] = (size_t) l.li.tr[0];
        a.tr[1] = (size_t) l.li.tr[1];
        a.tr[2] = (size_t) l.li.tr[2];
        a.n_embd = lat;
        a.n_ff = ffe;
        a.limit = l.li.limit;
        a.h = eh_;
        a.part = part_;
        a.tg = l.li.tg;
        a.td = l.li.td;
        a.act = iq::kActSwiglu;
        int groups, ne_max;
        if (T == 1) {
            k::q8_rows(lat_rows, (size_t) lat, 1, lat, xq_, xd_, s);
            k::plan_experts(ids, nu, l.blobs, (size_t) l.li.blob, plan_, s, l.take, w);
            a.plan_ptr = plan_;
            a.xq = xq_;
            a.xd = xd_;
            groups = nu;
            ne_max = 1;
        } else {
            k::q8_rows(lat_rows, (size_t) lat, T, lat, xq_, xd_, s);
            k::dup_rows_q8(xq_, xd_, T, lat, x2q_, x2d_, s);
            k::group_experts(ids, T, nu, ne_, l.blobs, (size_t) l.li.blob, grp_ptr_, grp_start_, grp_ent_, n_groups_, s,
                             l.take, w);
            a.grp_ptr = grp_ptr_;
            a.grp_start = grp_start_;
            a.grp_ent = grp_ent_;
            a.n_groups = n_groups_;
            a.xq = x2q_;
            a.xd = x2d_;
            groups = std::min(nu * T, ne_);
            ne_max = T;
        }
        ok = iq::gate_up(a, groups, ne_max, s);
        const int rows = T == 1 ? nu : 16 * T;
        k::q8_rows(eh_, (size_t) ffe, rows, ffe, ehq_, ehd_, s);
        a.hq = ehq_;
        a.hd = ehd_;
        ok = ok && iq::down(a, groups, ne_max, s);
        k::moe_sum(part_, T, nu, lat, w, out, s);
        if (!ok) err = "layer " + std::to_string(l.li.il) + ": the helper's token kernels did not take its experts";
    } else {
        // hy4_model.cu's experts_sets: the entries sorted by expert (the take table's slots), the sets' gate / up and
        // down over each expert's rows, each token's weighted sum
        if (T > t_cap_) {
            err = "a prompt call of " + std::to_string(T) + " tokens: the helper has no scratch for it";
            return false;
        }
        k::moe_sort(ids, T, nu, ne_, bounds_, stok_, srow_, s, l.take, nullptr, l.n_own);
        int max_rows = 0;
        if (l.n_own > 0) {
            std::vector<int> b((size_t) l.n_own + 1);
            if (!cu(cudaMemcpyAsync(b.data(), bounds_, sizeof(int) * b.size(), cudaMemcpyDeviceToHost, s),
                    "the sets' bounds", err) ||
                !cu(cudaStreamSynchronize(s), "the sets' bounds", err))
                return false;
            for (int e = 0; e < l.n_own; ++e) max_rows = std::max(max_rows, b[(size_t) e + 1] - b[(size_t) e]);
        }
        if (max_rows > 0) {
            iq::SetArgs a;
            a.wbase = l.blobs;
            a.stride = (size_t) l.li.blob;
            a.tr[0] = (size_t) l.li.tr[0];
            a.tr[1] = (size_t) l.li.tr[1];
            a.tr[2] = (size_t) l.li.tr[2];
            a.bounds = bounds_;
            a.row0 = 0;
            a.max_rows = max_rows;
            a.n_exp = l.n_own;
            a.n_embd = lat;
            a.n_ff = ffe;
            a.limit = l.li.limit;
            a.xf = lat_rows;
            a.idx = stok_;
            a.ldx = lat;
            a.h = sh16_;
            a.ldo = ffe;
            a.tg = l.li.tg;
            a.td = l.li.td;
            a.act = iq::kActSwiglu;
            ok = iq::set_gate_up(a, s);
            iq::SetArgs d = a;
            d.xf = nullptr;
            d.idx = nullptr;
            d.xh = sh16_;
            d.ldx = ffe;
            d.h = nullptr;
            d.y = sy_;
            d.ldo = lat;
            ok = ok && iq::set_down(d, s);
        }
        k::moe_combine(sy_, srow_, w, T, nu, lat, out, s);   // (rows without a sorted row: skipped - zeros where none)
        if (!ok) err = "layer " + std::to_string(l.li.il) + ": the helper's sets did not take its experts";
    }
    if (!ok) return false;
    if (flag != nullptr) k::set_flag(flag, seq, s);
    k::submit(s);
    return true;
}

// ------------------------------------------------------------------------------------------------ the helper
namespace {

struct Served {
    Hdr* h = nullptr;
    uint8_t* base = nullptr;       // the block as this process maps it
    uint8_t* dbase = nullptr;      // ... as its GPU addresses it (null: not mapped for the GPU)
    Gpu gpu;
    std::vector<PackLayer> pl;
    std::vector<std::vector<int>> slot;   // [layer][expert]: its blob's slot (-1: not held)
    std::vector<std::vector<int>> take;   // ... the take table as the GPU has it
    bool in_place = false;         // the call's rows read and written where the lead put them (a unified-memory GPU)
    int *ids_d = nullptr;
    float *w_d = nullptr, *lat_d = nullptr, *out_d = nullptr;
    unsigned* flag_d = nullptr;    // (the GPU's own word where the block is not mapped for it)
    std::vector<void*> own;
    ~Served() {
        for (void* p : own) (void) cudaFree(p);
    }
};

int stop(Hdr* h, const std::string& why) {
    std::fprintf(stderr, "maya-hy4 link helper: %s\n", why.c_str());
    if (h != nullptr) {
        std::snprintf(h->err, sizeof h->err, "%s", why.c_str());
        h->ready.store(2, std::memory_order_release);
    }
    return 1;
}

// The take tables from the masks: an expert this GPU holds and the lead's VRAM does not is computed here
bool sync_take(Served& S, std::string& err) {
    const Hdr& h = *S.h;
    for (int i = 0; i < h.n_layers; ++i) {
        const uint8_t* vram = S.base + h.off_vram + (size_t) i * (size_t) h.n_expert;
        std::vector<int> t((size_t) h.n_expert);
        for (int e = 0; e < h.n_expert; ++e) t[(size_t) e] = vram[e] ? -1 : S.slot[(size_t) i][(size_t) e];
        if (t == S.take[(size_t) i]) continue;
        if (!S.gpu.set_take(i, t.data(), err)) return false;
        S.take[(size_t) i] = std::move(t);
    }
    return true;
}

}  // namespace

int helper_main(const std::string& pack_dir, int fd, size_t bytes) {
#if !defined(__linux__)
    (void) pack_dir, (void) fd, (void) bytes;
    std::fprintf(stderr, "maya-hy4 --link-helper: Linux only\n");
    return 2;
#else
    const pid_t lead = getppid();
    (void) prctl(PR_SET_PDEATHSIG, SIGTERM);   // (the lead ended without a word: this program too)
    if (bytes < sizeof(Hdr)) return stop(nullptr, "the lead's block is too small");
    Hdr* h = (Hdr*) attach(fd, bytes);
    if (h == nullptr) return stop(nullptr, "the lead's block did not map");
    if (h->magic != kMagic || h->version != kVersion)
        return stop(h, "the lead is another version of maya-hy4 (the two builds must be of one source)");
    Served S;
    S.h = h;
    S.base = (uint8_t*) h;
    if (h->n_layers < 1 || h->n_layers > kMaxLayers || h->bytes != bytes ||
        !same_layout(*h, layout(h->n_layers, h->n_expert, h->n_lat, h->t_cap)))
        return stop(h, "the lead's block is not laid out for this helper");
    std::string err;
    Pack pk;
    if (!pk.load(pack_dir, err)) return stop(h, err);
    if (pk.g.n_expert != h->n_expert || pk.g.n_used != h->n_used || pk.g.n_lat != h->n_lat || h->win != W)
        return stop(h, "the pack is not the lead's model");
    int ffe_max = 0;
    double per = 0;   // (an expert of every layer together)
    for (int i = 0; i < h->n_layers; ++i) {
        PackLayer p;
        if (!pack_layer(pk, h->layer[i].il, p, err)) return stop(h, err);
        const LayerInfo& a = p.li;
        const LayerInfo& b = h->layer[i];
        if (a.tg != b.tg || a.td != b.td || a.ffe != b.ffe || a.blob != b.blob || a.tr[1] != b.tr[1] || a.tr[2] != b.tr[2] ||
            a.limit != b.limit)
            return stop(h, "layer " + std::to_string(a.il) + ": the lead lays its experts out another way");
        ffe_max = std::max(ffe_max, a.ffe);
        per += (double) a.blob;
        S.pl.push_back(p);
    }
    if (!S.gpu.open(0, h->n_expert, h->n_used, h->n_lat, ffe_max, err)) return stop(h, err);
    std::snprintf(h->gpu, sizeof h->gpu, "%s", S.gpu.name().c_str());
    h->integrated = S.gpu.integrated() ? 1u : 0u;
    // the block for this GPU: registered (its copies then run from pinned memory) and mapped (its kernels read the
    // call's rows and write the answer and its flag in place)
    if (cudaHostRegister(S.base, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess) {
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, S.base, 0) == cudaSuccess && d != nullptr) S.dbase = (uint8_t*) d;
        else (void) cudaGetLastError();
    } else {
        (void) cudaGetLastError();
    }
    const char* ip = std::getenv("HY4_LINK_INPLACE");   // (tests: 0 the copies on a unified-memory GPU too, 1 in place)
    S.in_place = S.dbase != nullptr && (ip != nullptr ? std::atoi(ip) != 0 : S.gpu.integrated());
    if (!S.in_place) {
        auto own = [&](auto*& p, size_t n) {
            void* v = nullptr;
            if (!cu(cudaMalloc(&v, std::max<size_t>(n * sizeof(*p), 256)), "the helper's rows", err)) return false;
            S.own.push_back(v);
            p = (std::remove_reference_t<decltype(p)>) v;
            return true;
        };
        const size_t T = (size_t) h->t_cap;
        if (!own(S.ids_d, T * 16) || !own(S.w_d, T * 16) || !own(S.lat_d, T * (size_t) h->n_lat) ||
            !own(S.out_d, T * (size_t) h->n_lat) || !own(S.flag_d, 16))
            return stop(h, err);
    }
    // the prompt path's scratch before the experts: what is left after it is theirs
    h->prompt_ok = 0;
    {
        const char* pv = std::getenv("HY4_LINK_PROMPT");
        std::string perr;
        if ((pv == nullptr || std::atoi(pv) != 0) && h->t_cap > W) {
            if (S.gpu.prompt_scratch(h->t_cap, perr)) h->prompt_ok = 1;
            else std::fprintf(stderr, "maya-hy4 link helper: no prompt calls (%s)\n", perr.c_str());
        }
    }
    // the lead's own memory first (a unified-memory GPU shares the RAM with it): then this GPU's share is known
    for (double t0 = now_s(); h->lead_ready.load(std::memory_order_acquire) == 0;) {
        if (h->quit.load(std::memory_order_acquire) != 0 || parent_gone(lead)) return 0;
        if (now_s() - t0 > 3600.0) return stop(h, "the lead did not finish its load");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    size_t fr = 0, tot = 0;
    if (!cu(cudaMemGetInfo(&fr, &tot), "the helper's free memory", err)) return stop(h, err);
    double room = (double) fr;
    char how[256];
    if (S.gpu.integrated()) {
        // (hy4_model.cu's rule for an APU: what the RAM has available less max(8 GiB, a tenth of it) for the system and
        //  the other programs - HY4_RAM_HEADROOM_GB: another headroom; the model's file cache counts as available)
        const double avail = (double) ram_available(), ram = (double) ram_total();
        double head = std::max(8.0 * 1073741824.0, 0.1 * ram);
        if (const char* v = std::getenv("HY4_RAM_HEADROOM_GB")) head = std::max(0.0, std::atof(v)) * 1073741824.0;
        if (avail > 0) room = std::min(room, std::max(0.0, avail - head));
        std::snprintf(how, sizeof how, "the system's memory: %.1f GB available, %.1f GB kept free", avail / 1e9, head / 1e9);
    } else {
        double keep = 1024.0 * 1048576.0;
        if (const char* v = std::getenv("HY4_LINK_RESERVE_MB")) keep = std::max(0.0, std::atof(v)) * 1048576.0;
        room = std::max(0.0, room - keep);
        std::snprintf(how, sizeof how, "its VRAM: %.1f GB free, %.1f GB kept free", (double) fr / 1e9, keep / 1e9);
    }
    if (const char* v = std::getenv("HY4_LINK_GB")) room = std::min(room, std::max(0.0, std::atof(v)) * 1e9);
    const int n = owned_a_layer(room, per, h->n_expert);
    if (n < 1) return stop(h, std::string("no memory for a routed expert a layer (") + how + ")");
    // which experts, their slots (in expert order, as the lead numbers its own), their blobs
    const double t_load = now_s();
    uint8_t* owned = S.base + h->off_owned;
    const int threads = (int) std::max(1u, std::min(8u, std::thread::hardware_concurrency() / 2));
    size_t blob_max = 0;
    for (const PackLayer& p : S.pl) blob_max = std::max(blob_max, (size_t) p.li.blob);
    std::vector<uint8_t> host(blob_max * 64);
    long long total = 0;
    uint64_t total_b = 0;
    for (int i = 0; i < h->n_layers; ++i) {
        const size_t at = (size_t) i * (size_t) h->n_expert;
        std::vector<uint8_t> own((size_t) h->n_expert);
        const int got = pick_owned((const uint16_t*) (S.base + h->off_rank) + at, S.base + h->off_vram + at,
                                   h->n_expert, n, own.data());
        std::vector<int> slot((size_t) h->n_expert, -1), list;
        for (int e = 0; e < h->n_expert; ++e)
            if (own[(size_t) e]) slot[(size_t) e] = (int) list.size(), list.push_back(e);
        if (S.gpu.add_layer(S.pl[(size_t) i].li, got, err) != i) return stop(h, err);
        for (int s0 = 0; s0 < got; s0 += 64) {
            if (h->quit.load(std::memory_order_acquire) != 0 || parent_gone(lead)) return 0;
            const int m = std::min(64, got - s0);
            fill_blobs(S.pl[(size_t) i], list.data() + s0, m, host.data(), threads);
            if (!S.gpu.put_blobs(i, s0, m, host.data(), err)) return stop(h, err);
        }
        std::memcpy(owned + at, own.data(), own.size());
        S.slot.push_back(std::move(slot));
        S.take.emplace_back((size_t) h->n_expert, -1);
        total += got;
        total_b += (uint64_t) got * S.pl[(size_t) i].li.blob;
        if ((i + 1) % 8 == 0 || i + 1 == h->n_layers)
            std::fprintf(stderr, "maya-hy4 link helper: %d of %d layers' experts loaded (%.1f GB, %.0f s)\n", i + 1,
                         h->n_layers, (double) total_b / 1e9, now_s() - t_load);
    }
    host.clear();
    host.shrink_to_fit();
    uint32_t gen = h->vram_gen.load(std::memory_order_acquire);
    if (!sync_take(S, err)) return stop(h, err);
    h->owned = total;
    h->owned_bytes = total_b;
    h->load_s = now_s() - t_load;
    std::fprintf(stderr, "maya-hy4 link helper: %lld of %lld routed experts on %s (%.1f GB; %s), the calls' rows %s%s\n",
                 total, (long long) h->n_layers * h->n_expert, S.gpu.name().c_str(), (double) total_b / 1e9, how,
                 S.in_place ? "read in place" : "copied", h->prompt_ok ? "; prompt chunks too" : "");
    h->ready.store(1, std::memory_order_release);
    // the calls: a spin while they come (a decode's layers are well under a millisecond apart), a sleep between answers
    double spin_s = 0.02;
    if (const char* v = std::getenv("HY4_LINK_SPIN_MS")) spin_s = std::max(0.0, std::atof(v)) * 1e-3;
    unsigned* rep = S.dbase != nullptr ? (unsigned*) (S.dbase + offsetof(Hdr, rep)) : nullptr;
    const size_t o_ids = h->off_ids, o_w = h->off_w, o_lat = h->off_lat, o_out = h->off_out;
    uint32_t last = h->req.load(std::memory_order_acquire);
    double idle0 = now_s();
    for (;;) {
        uint32_t seq = 0;
        for (uint64_t spin = 0;; ++spin) {
            seq = h->req.load(std::memory_order_acquire);
            if (seq != last) break;
            if ((spin & 4095) == 4095) {
                if (h->quit.load(std::memory_order_acquire) != 0 || parent_gone(lead)) return 0;
                const double idle = now_s() - idle0;
                if (idle > spin_s) std::this_thread::sleep_for(std::chrono::microseconds(idle > 2.0 ? 1000 : 100));
            }
            relax();
        }
        last = seq;
        const uint32_t g2 = h->vram_gen.load(std::memory_order_acquire);
        bool ok = true;
        if (g2 != gen) {   // (the lead moved experts in or out of its VRAM since the last call)
            ok = sync_take(S, err);
            gen = g2;
        }
        const int T = h->job_T, slot = h->job_slot;
        if (ok && !(T >= 1 && T <= h->t_cap && slot >= 0 && slot < h->n_layers && (T <= W || h->prompt_ok != 0))) {
            err = "a call of " + std::to_string(T) + " tokens for layer place " + std::to_string(slot) +
                  ": not one this helper takes";
            ok = false;
        }
        if (ok && S.in_place) {
            ok = S.gpu.run(slot, T, (const int*) (S.dbase + o_ids), (float*) (S.dbase + o_w),
                           (const float*) (S.dbase + o_lat), (float*) (S.dbase + o_out), rep, seq, err);
        } else if (ok) {
            const size_t nu = (size_t) h->n_used, lat = (size_t) h->n_lat;
            cudaStream_t s = S.gpu.stream();
            ok = cu(cudaMemcpyAsync(S.ids_d, S.base + o_ids, sizeof(int) * (size_t) T * nu, cudaMemcpyHostToDevice, s), "a call's picks", err) &&
                 cu(cudaMemcpyAsync(S.w_d, S.base + o_w, sizeof(float) * (size_t) T * nu, cudaMemcpyHostToDevice, s), "a call's weights", err) &&
                 cu(cudaMemcpyAsync(S.lat_d, S.base + o_lat, sizeof(float) * (size_t) T * lat, cudaMemcpyHostToDevice, s), "a call's rows", err) &&
                 S.gpu.run(slot, T, S.ids_d, S.w_d, S.lat_d, S.out_d, nullptr, seq, err) &&
                 cu(cudaMemcpyAsync(S.base + o_out, S.out_d, sizeof(float) * (size_t) T * lat, cudaMemcpyDeviceToHost, s), "a call's sums", err);
            if (ok && rep != nullptr) {
                k::set_flag(rep, seq, s);
            } else if (ok) {   // (the block not mapped for the GPU: the host says so once the copy is back)
                ok = cu(cudaStreamSynchronize(s), "a call", err);
                if (ok) poke(&h->rep, seq);
            }
        }
        if (!ok) {
            std::fprintf(stderr, "maya-hy4 link helper: a call failed (%s)\n", err.c_str());
            std::snprintf(h->err, sizeof h->err, "%s", err.c_str());
            h->bad.store(seq, std::memory_order_release);
        }
        idle0 = now_s();
    }
#endif
}

// ------------------------------------------------------------------------------------------------ --link-bench
int bench_main(const std::string& pack_dir, int il, int n_call, int n_tok) {
    Pack pk;
    std::string err;
    if (!pk.load(pack_dir, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    PackLayer pl;
    if (!pack_layer(pk, il, pl, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const int NE = pk.g.n_expert, lat = pk.g.n_lat;
    n_call = std::max(1, std::min(n_call, 16));
    const int t_max = std::max(n_tok, 4096);
    Gpu gpu;
    if (!gpu.open(0, NE, n_call, lat, pl.li.ffe, err) || !gpu.prompt_scratch(t_max, err) ||
        gpu.add_layer(pl.li, NE, err) != 0) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const double t_load = now_s();
    {
        std::vector<uint8_t> host((size_t) pl.li.blob * 64);
        std::vector<int> list((size_t) NE);
        for (int e = 0; e < NE; ++e) list[(size_t) e] = e;
        for (int s0 = 0; s0 < NE; s0 += 64) {
            const int m = std::min(64, NE - s0);
            fill_blobs(pl, list.data() + s0, m, host.data(), 8);
            if (!gpu.put_blobs(0, s0, m, host.data(), err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
        }
        if (!gpu.set_take(0, list.data(), err)) {   // (every expert its own slot)
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
    }
    const double mb = (double) pl.li.blob / 1e6;
    std::printf("layer %d on %s%s: %s / %s experts, %.2f MB a blob, %d of them loaded in %.1f s; %d a token\n", il,
                gpu.name().c_str(), gpu.integrated() ? " (its memory is the system's)" : "", iq::name(pl.li.tg),
                iq::name(pl.li.td), mb, NE, now_s() - t_load, n_call);
    // a call's rows in host memory mapped for the GPU, as the link's block is: read and answered in place
    int* ids = nullptr;
    float *w = nullptr, *x = nullptr, *out = nullptr;
    unsigned* flag = nullptr;
    const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
    if (cudaHostAlloc(&ids, sizeof(int) * (size_t) t_max * 16, fl) != cudaSuccess ||
        cudaHostAlloc(&w, sizeof(float) * (size_t) t_max * 16, fl) != cudaSuccess ||
        cudaHostAlloc(&x, sizeof(float) * (size_t) t_max * lat, fl) != cudaSuccess ||
        cudaHostAlloc(&out, sizeof(float) * (size_t) t_max * lat, fl) != cudaSuccess ||
        cudaHostAlloc(&flag, 256, fl) != cudaSuccess) {
        std::fprintf(stderr, "no pinned memory for the bench's rows\n");
        return 1;
    }
    *flag = 0;
    std::mt19937 rng(1);
    for (size_t i = 0; i < (size_t) t_max * lat; ++i) x[i] = std::normal_distribution<float>(0.0f, 1.0f)(rng);
    unsigned seq = 0;
    auto call = [&](int T) -> double {   // (seconds, from the queueing to the flag: what the lead waits)
        const double t0 = now_s();
        if (!gpu.run(0, T, ids, w, x, out, flag, ++seq, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            std::exit(1);
        }
        while (peek(flag) != seq) {
            if (now_s() - t0 > 120.0) {
                std::fprintf(stderr, "the GPU did not answer a call\n");
                std::exit(1);
            }
            relax();
        }
        return now_s() - t0;
    };
    auto picks = [&](int T, std::mt19937& r) {
        std::vector<int> pick((size_t) NE);
        for (int e = 0; e < NE; ++e) pick[(size_t) e] = e;
        for (int t = 0; t < T; ++t) {
            std::shuffle(pick.begin(), pick.end(), r);
            for (int j = 0; j < n_call; ++j) ids[t * n_call + j] = pick[(size_t) j], w[t * n_call + j] = 0.25f;
        }
    };
    std::vector<int> shapes;
    for (int T : {n_tok, 4, 16}) {
        if (T >= 1 && T <= W && std::find(shapes.begin(), shapes.end(), T) == shapes.end()) shapes.push_back(T);
    }
    for (int T : shapes) {
        // the experts picked at random (their weights from memory), then one set every call (in the GPU's caches):
        // --bench-lane's two rates.  The sum: the first call's output bits
        double ms2[2] = {0, 0}, best = 1e30;
        uint64_t bits = 1469598103934665603ull;
        const int reps = 60;
        for (int same = 0; same < 2; ++same) {
            std::mt19937 r2(7);
            double tsum = 0;
            for (int r = 0; r < reps + 3; ++r) {
                if (r == 0 || !same) picks(T, r2);
                else
                    for (int i = 0; i < T * n_call; ++i) w[i] = 0.25f;
                const double dt = call(T);
                if (r >= 3) {
                    tsum += dt;
                    if (!same) best = std::min(best, dt);
                }
                if (r == 0 && !same)
                    for (size_t i = 0; i < (size_t) T * lat; ++i) {
                        uint32_t u;
                        std::memcpy(&u, &out[i], 4);
                        bits = (bits ^ u) * 1099511628211ull;
                    }
            }
            ms2[same] = 1e3 * tsum / reps;
        }
        std::printf("  %2d token%s a call: %.3f ms a call (fastest %.3f), %.3f ms an expert-token, %.1f tokens/s, "
                    "%.1f GB/s of experts; the same experts every call %.3f ms; sum %016llx\n", T, T == 1 ? " " : "s",
                    ms2[0], 1e3 * best, ms2[0] / ((double) n_call * T), 1000.0 * T / ms2[0],
                    (double) std::min(T * n_call, NE) * mb / ms2[0], ms2[1], (unsigned long long) bits);
    }
    for (int T : {1024, 4096}) {   // (a prompt chunk's: every expert of the layer, its rows together)
        std::mt19937 r2(11);
        double best = 1e30, sum = 0;
        for (int r = 0; r < 4; ++r) {
            picks(T, r2);
            const double dt = call(T);
            if (r >= 1) best = std::min(best, dt), sum += dt;
        }
        std::printf("  a prompt chunk of %d tokens: %.1f ms (fastest %.1f), %.2f us an expert-token\n", T,
                    1e3 * sum / 3, 1e3 * best, 1e6 * sum / 3 / ((double) T * n_call));
    }
    if (k::errors() != 0) std::fprintf(stderr, "%d kernel launch error(s)\n", k::errors());
    (void) cudaFreeHost(ids);
    (void) cudaFreeHost(w);
    (void) cudaFreeHost(x);
    (void) cudaFreeHost(out);
    (void) cudaFreeHost(flag);
    return k::errors() != 0 ? 1 : 0;
}

}  // namespace hy4::link
