// tests/hy4_link_test.cpp - maya-hy4's link without a GPU (src/hy4/hy4_link.hpp): the block's layout, which experts a
// helper of a given room holds, a call's picks split between the lead's VRAM, the helper and the CPU lane, the shared
// block between two mappings, and the lead's wait - an answer, a call the helper could not run, a helper that ended,
// a helper that never answers.
#include "../src/hy4/hy4_link.hpp"

#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

namespace lk = hy4::link;

namespace {
int fails = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);     \
            ++fails;                                                              \
        }                                                                         \
    } while (0)

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void layout() {
    // Hy4-flash's shape: 41 MoE layers of 512 experts, latent rows of 1536, prompt chunks of 4096
    const lk::Layout l = lk::layout(41, 512, 1536, 4096);
    CHECK(l.owned >= sizeof(lk::Hdr) && l.owned % lk::kPage == 0);
    CHECK(l.vram >= l.owned + 41 * 512 && l.rank >= l.vram + 41 * 512);
    CHECK(l.ids >= l.rank + 41 * 512 * 2);
    CHECK(l.w >= l.ids + 4096 * 16 * 4 && l.lat >= l.w + 4096 * 16 * 4);
    CHECK(l.out >= l.lat + (size_t) 4096 * 1536 * 4 && l.bytes >= l.out + (size_t) 4096 * 1536 * 4);
    for (size_t o : {l.owned, l.vram, l.rank, l.ids, l.w, l.lat, l.out, l.bytes}) CHECK(o % lk::kPage == 0);
    CHECK(l.bytes < ((size_t) 64 << 20));   // (a small block: the experts are the helper's own memory)
    lk::Hdr h;
    lk::put_layout(h, l);
    CHECK(lk::same_layout(h, l));
    CHECK(!lk::same_layout(h, lk::layout(41, 512, 1536, 2048)));   // (another chunk: not this block)
    CHECK(!lk::same_layout(h, lk::layout(40, 512, 1536, 4096)));
    // the call's words on lines of their own: the lead's and the helper's stores do not share one
    CHECK(offsetof(lk::Hdr, rep) / 64 != offsetof(lk::Hdr, req) / 64);
    CHECK(offsetof(lk::Hdr, bad) / 64 != offsetof(lk::Hdr, rep) / 64);
    CHECK(offsetof(lk::Hdr, ready) / 64 != offsetof(lk::Hdr, lead_ready) / 64);
}

void owned() {
    const double blob = 3.8e6, per = 41 * blob;   // (an expert of every layer)
    CHECK(lk::owned_a_layer(90e9, per, 512) == 512);                 // all of Maya-L: 79.8 GB
    CHECK(lk::owned_a_layer(512 * per, per, 512) == 512);
    CHECK(lk::owned_a_layer(20e9, per, 512) == (int) (20e9 / per));  // a 24 GB card: a part of every layer
    CHECK(lk::owned_a_layer(per - 1, per, 512) == 0);
    CHECK(lk::owned_a_layer(0, per, 512) == 0 && lk::owned_a_layer(1e9, 0, 512) == 0);
    // which: the lead's order, its own VRAM experts passed over
    const int n = 8;
    const uint16_t rank[n] = {3, 0, 7, 1, 5, 2, 6, 4};   // (expert 1 the most routed, then 3, 5, 0, 7, 4, 6, 2)
    const uint8_t vram[n] = {0, 1, 0, 0, 0, 0, 0, 0};     // (the lead's VRAM holds expert 1)
    uint8_t own[n];
    CHECK(lk::pick_owned(rank, vram, n, 3, own) == 3);
    const uint8_t want3[n] = {1, 0, 0, 1, 0, 1, 0, 0};    // (3, 5, 0: the next three)
    CHECK(std::memcmp(own, want3, n) == 0);
    CHECK(lk::pick_owned(rank, vram, n, n, own) == n);    // (all fit: the lead's too - a move out of its VRAM finds them)
    for (uint8_t o : own) CHECK(o == 1);
    CHECK(lk::pick_owned(rank, vram, n, 0, own) == 0);
    const uint8_t all[n] = {1, 1, 1, 1, 1, 1, 1, 1};
    CHECK(lk::pick_owned(rank, all, n, 4, own) == 0);     // (every expert in the lead's VRAM: none left to take)
}

void split() {
    const int T = 3, nu = 4;
    const int ids[T * nu] = {0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 5, 7};
    float w[T * nu];
    for (int i = 0; i < T * nu; ++i) w[i] = 0.1f * (float) (i + 1);
    const uint8_t own[8] = {1, 1, 0, 0, 1, 1, 0, 0};      // the helper holds 0, 1, 4, 5
    const auto vram = [](int e) { return e == 1 || e == 6; };   // the lead's VRAM: 1 and 6
    struct E { int t, e; float w; };
    std::vector<E> cpu;
    const int mine = lk::split(ids, w, T, nu, own, [&](int e) { return !vram(e); },
                               [&](int t, int e, float x) { cpu.push_back({t, e, x}); });
    CHECK(mine == 4);                                     // (t0: 0; t1: 4, 5; t2: 5)
    CHECK(cpu.size() == 5);                               // (t0: 2, 3; t1: 7; t2: 3, 7)
    CHECK(cpu[0].t == 0 && cpu[0].e == 2 && cpu[0].w == w[2]);
    CHECK(cpu[2].t == 1 && cpu[2].e == 7 && cpu[2].w == w[7]);
    CHECK(cpu[4].t == 2 && cpu[4].e == 7 && cpu[4].w == w[11]);
    cpu.clear();                                          // (no helper: every lane pick is the CPU's, as without the link)
    CHECK(lk::split(ids, w, T, nu, nullptr, [&](int e) { return !vram(e); },
                    [&](int t, int e, float x) { cpu.push_back({t, e, x}); }) == 0);
    CHECK(cpu.size() == 9);
}

void waits() {
    lk::Hdr h;
    h.req.store(0);
    h.bad.store(0);
    const auto alive = [] { return true; };
    // an answer from another thread (the helper's GPU writes rep)
    {
        std::thread t([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            lk::poke(&h.rep, 7u);
        });
        CHECK(lk::wait(h, 7u, 5.0, alive, now_s) == lk::kDone);
        t.join();
    }
    CHECK(lk::wait(h, 7u, 5.0, alive, now_s) == lk::kDone);   // (already there)
    // a call the helper could not run
    h.bad.store(8u);
    CHECK(lk::wait(h, 8u, 5.0, alive, now_s) == lk::kBad);
    // the helper ended
    CHECK(lk::wait(h, 9u, 5.0, [] { return false; }, now_s) == lk::kGone);
    // no answer
    const double t0 = now_s();
    CHECK(lk::wait(h, 10u, 0.05, alive, now_s) == lk::kTimeout);
    CHECK(now_s() - t0 >= 0.05 && now_s() - t0 < 2.0);
}

void block() {
#if defined(__linux__)
    const lk::Layout l = lk::layout(2, 16, 64, 32);
    int fd = -1;
    lk::Hdr* a = (lk::Hdr*) lk::create(l.bytes, fd);
    CHECK(a != nullptr && fd >= 0);
    if (a == nullptr) return;
    CHECK(a->magic == 0 && a->req.load() == 0);          // (zero pages)
    a->magic = lk::kMagic;
    a->version = lk::kVersion;
    lk::put_layout(*a, l);
    lk::Hdr* b = (lk::Hdr*) lk::attach(fd, l.bytes);     // (the helper's mapping of the same pages)
    CHECK(b != nullptr && b != a);
    if (b != nullptr) {
        CHECK(b->magic == lk::kMagic && lk::same_layout(*b, l));
        ((uint8_t*) b)[l.owned + 5] = 1;
        CHECK(((uint8_t*) a)[l.owned + 5] == 1);
        a->req.store(3u, std::memory_order_release);
        CHECK(b->req.load(std::memory_order_acquire) == 3u);
        munmap(b, l.bytes);
    }
    CHECK(lk::attach(fd, l.bytes + lk::kPage) == nullptr);   // (a block smaller than the lead said: refused)
    lk::release(a, l.bytes, fd);
#endif
}
}  // namespace

int main() {
    layout();
    owned();
    split();
    waits();
    block();
    std::printf(fails ? "FAILED: %d\n" : "ok\n", fails);
    return fails ? 1 : 0;
}
