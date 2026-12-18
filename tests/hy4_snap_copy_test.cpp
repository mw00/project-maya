// tests/hy4_snap_copy_test.cpp - the rows of maya-hy4's restore points, copied by the engine's own code
// (src/hy4/hy4_snap_copy.inc, as it is) between "GPUs" that are plain memory.  Two conversations with rings of two lengths,
// as --parallel N has them: the first one's points have to hold its own rows whatever conversation the first GPU works for
// meanwhile (stage 0's thread exchanges `ring`, stage 1's thread copies), and go back to the rows they came from.
// The planted fault (kFaultSnap: the rule before) has to be found.  No GPU, no model
#include "../src/hy4/hy4_snap.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {

using hy4::snap_hash;
using cudaStream_t = int;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
int bad_copy = 0;
std::vector<std::pair<const uint8_t*, size_t>> device;   // (the rings there are: a copy has to lie in one)
bool cudaSetDevice(int) { return true; }
bool cudaGetDevice(int* d) { return *d = 0, true; }
bool cudaStreamSynchronize(cudaStream_t) { return true; }
bool cudaMemcpyAsync(void* to, const void* from, size_t n, cudaMemcpyKind kind, cudaStream_t) {
    const uint8_t* d = (const uint8_t*) (kind == cudaMemcpyDeviceToHost ? from : to);
    bool in = false;
    for (const auto& r : device) in = in || (d >= r.first && d + n <= r.first + r.second);
    if (!in) return ++bad_copy, true;
    std::memcpy(to, from, n);
    return true;
}
#define CK(x) do { if (!(x)) { err = #x; return false; } } while (0)
enum { kFaultSnap = 14 };

constexpr int kSwa = 512, kEmbd = 4, kRow = 8;   // (the window, a state's values, a row's bytes)
struct Engine {
    struct Geo { int n_swa = kSwa, n_embd = kEmbd; } g;
    struct Opt { int snap_every = 2048; } o;
    struct Pipe { size_t split = 3; } pp;
    struct Layer { uint16_t* kv = nullptr; int ring = 0, gpu = 0; bool swa = false; };
    struct Gpu { int dev = 0; cudaStream_t s = 0; };
    std::vector<Layer> L;
    std::vector<Gpu> G{{1, 0}, {0, 0}};
    int head_gpu = 1, ring = 0, hring_n = 0, chat_break = 0;
    bool chat_hash = false;
    float* hring = nullptr;
    std::vector<uint8_t*> snap_host;
    size_t snap_bytes = 0;
    size_t kv_rb() const { return kRow; }
#include "hy4_snap_copy.inc"
};

// a conversation's rings with the positions [.., end) stored as the engine stores them: row p at p % rows
struct Conv {
    int rows;
    std::vector<std::vector<int64_t>> kv;   // (layer -> rows: layer * 2^32 + position)
    std::vector<float> state;
    Conv(int rows_, int layers, int64_t end, int64_t salt) : rows(rows_), kv((size_t) layers), state((size_t) rows_ * kEmbd, -1.0f) {
        for (int l = 0; l < layers; ++l) {
            kv[(size_t) l].assign((size_t) rows, -1);
            for (int64_t p = std::max<int64_t>(0, end - rows); p < end; ++p)
                kv[(size_t) l][(size_t) (p % rows)] = salt + ((int64_t) l << 32) + p;
        }
        for (int64_t p = std::max<int64_t>(0, end - rows); p < end; ++p)
            for (int e = 0; e < kEmbd; ++e) state[(size_t) (p % rows) * kEmbd + (size_t) e] = (float) (salt % 97 + p * kEmbd + e);
    }
};

// the stages' halves of chat_bind.  Layers 1 and 3 keep a row a position (ring 0), no point holds them
constexpr int kLayers = 6;
void bind1(Engine& m, Conv& c) {   // (both GPUs' layers: what stage 0 exchanges besides them is `ring`)
    for (int l = 0; l < kLayers; ++l) {
        const bool swa = l != 1 && l != 3;
        m.L[(size_t) l] = {(uint16_t*) c.kv[(size_t) l].data(), swa ? c.rows : 0, l < 3 ? 0 : 1, swa};
    }
    m.hring = c.state.data();
    m.hring_n = c.rows;
}

// the first conversation read to `end`, its points taken with `other` rows as the first GPU's `ring`: how many of the
// points' rows are another position's
int take(int own, int other, int fault, int64_t end, const std::vector<int64_t>& at, long long& met, int& wrong) {
    Conv a(own, kLayers, end, 0);
    Engine m;
    m.L.resize(kLayers);
    device.clear();
    for (auto& v : a.kv) device.emplace_back((const uint8_t*) v.data(), v.size() * kRow);
    device.emplace_back((const uint8_t*) a.state.data(), a.state.size() * sizeof(float));
    bind1(m, a);
    m.ring = other;
    m.chat_break = fault;
    m.chat_hash = true;
    m.snap_bytes = (size_t) 4 * kSwa * kRow + kEmbd * sizeof(float);
    bad_copy = wrong = 0;
    std::string err;
    for (const int64_t s : at) {
        std::vector<uint64_t> mem(m.snap_bytes / 8 + 1);
        uint8_t* host = (uint8_t*) mem.data();
        CHECK(m.snap_layers(s, host, 0, m.pp.split, err) && m.snap_layers(s, host, m.pp.split, kLayers, err) && m.snap_state(s, host, err));
        size_t off = 0;
        for (int l : {0, 2, 4, 5})
            for (int64_t p = s - kSwa; p < s; ++p, off += kRow) {
                int64_t v;
                std::memcpy(&v, host + off, kRow);
                wrong += v != ((int64_t) l << 32) + p;
            }
        float st[kEmbd];
        std::memcpy(st, host + off, sizeof st);
        for (int e = 0; e < kEmbd; ++e) wrong += st[e] != (float) ((s - 1) * kEmbd + e);
        if (wrong || bad_copy) continue;
        // ... and back: rings that another text wrote over hold the point's rows again, each in its place
        Conv b(own, kLayers, end, 1000003);
        for (auto& v : b.kv) device.emplace_back((const uint8_t*) v.data(), v.size() * kRow);
        device.emplace_back((const uint8_t*) b.state.data(), b.state.size() * sizeof(float));
        bind1(m, b);
        CHECK(m.snap_back(s, host, err) && bad_copy == 0);
        for (int l : {0, 2, 4, 5})
            for (int64_t p = s - kSwa; p < s; ++p) CHECK(b.kv[(size_t) l][(size_t) (p % own)] == ((int64_t) l << 32) + p);
        CHECK(b.state[(size_t) ((s - 1) % own) * kEmbd] == (float) ((s - 1) * kEmbd));
        for (int l : {1, 3}) CHECK(b.kv[(size_t) l][(size_t) ((s - 1) % own)] != ((int64_t) l << 32) + s - 1);   // (not touched)
        bind1(m, a);
    }
    met = m.snap_other.load();
    return 0;
}

}  // namespace

int main() {
    constexpr int kFirst = 512 + 16384, kLater = 512 + 2048;   // (the first conversation's rings, the others')
    long long met = 0;
    int wrong = 0, points = 0;
    for (const int64_t end : {(int64_t) 5000, (int64_t) 8192, (int64_t) 16896, (int64_t) 23000, (int64_t) 50000}) {
        std::vector<int64_t> at;
        for (int64_t s = 2048; s <= end; s += 2048)
            if (s - kSwa >= std::max<int64_t>(0, end - kFirst)) at.push_back(s);
        points += (int) at.size();
        // alone (its own ring bound), and with another conversation on the first GPU: the same right rows
        CHECK(take(kFirst, kFirst, 0, end, at, met, wrong) == 0 && wrong == 0 && bad_copy == 0 && met == 0);
        CHECK(take(kFirst, kLater, 0, end, at, met, wrong) == 0 && wrong == 0 && bad_copy == 0 && met == 5 * (long long) at.size());
    }
    // the rule before, point by point: 2,048 is right by its place in both rings, 4,096 and 6,144 hold no right row
    constexpr int kAll = 4 * kSwa + kEmbd;
    CHECK(take(kFirst, kLater, kFaultSnap, 7000, {2048}, met, wrong) == 0 && wrong == 0);
    for (const int64_t s : {(int64_t) 4096, (int64_t) 6144})
        CHECK(take(kFirst, kLater, kFaultSnap, 7000, {s}, met, wrong) == 0 && wrong == kAll && bad_copy == 0);
    // ... and where the other rings are the longer ones it leaves the ring
    CHECK(take(kLater, kFirst, kFaultSnap, 4500, {4096}, met, wrong) == 0 && bad_copy > 0);
    CHECK(take(kLater, kFirst, 0, 4500, {4096}, met, wrong) == 0 && wrong == 0 && bad_copy == 0);
    std::printf("hy4_snap_copy_test: ok (%d points, rings of %d and %d rows)\n", points, kFirst, kLater);
    return 0;
}
