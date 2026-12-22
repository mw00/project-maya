#pragma once
// src/glimmer/glimmer_slots.hpp - conversations kept aside, so that requests which take turns (queued chats, an agent and its
// workers) read only their new tokens. A request that does not continue the conversation in the caches has that one copied
// away, and the kept one it continues the furthest copied back.
//   GLIMMER_SLOT_KEEP=1     on
//   GLIMMER_SLOT_FREE_MB=x  how much of card 0 stays free (default 500); GLIMMER_SLOT_VRAM_GB=x: at most this much is used
//   GLIMMER_SLOT_RAM_GB=x   page-locked system memory for those that no longer fit on the card (default 4)
// A kept conversation is its cache rows as they are, in blocks of one of the two kinds; the least recently used goes from
// the card to system memory, and from there away.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace strata::glimmer {

class SlotStore {
public:
    static constexpr size_t kBlock = size_t(32) << 20;
    static constexpr int kMinTokens = 256;      // fewer are read again as fast

    // A run of cache memory on card `dev`.
    struct Piece { uint8_t* p; size_t bytes; int dev; cudaStream_t stream; };

    struct Slot {
        std::vector<int32_t> tokens;            // rows [0, tokens.size()) of the caches
        int prompt_len = 0;                     // of them, the last request's prompt
        int64_t ring_high = 0;
        bool cvec = true;
        bool on_card = false;
        std::vector<uint8_t*> blocks;
    };

    static bool wanted() { return number("GLIMMER_SLOT_KEEP", 0) != 0; }
    // With what the first requests still allocate: measured 340 MiB with the image encoder on the card, ~60 MiB without.
    static size_t keep_free(bool vision) {
        return static_cast<size_t>((number("GLIMMER_SLOT_FREE_MB", 500) + (vision ? 360 : 100)) * 1048576.0);
    }
    bool on() const { return on_; }
    size_t card_bytes() const { return n_card_ * kBlock; }

    // spare: bytes of card 0 that may be used.
    void start(size_t spare) {
        const double cap = number("GLIMMER_SLOT_VRAM_GB", 1e6);
        const size_t want = std::min(spare, static_cast<size_t>(std::min(cap, 1e6) * 1073741824.0)) / kBlock;
        if (want > 0) {
            void* p = nullptr;
            if (cudaMalloc(&p, want * kBlock) == cudaSuccess) {
                card_ = static_cast<uint8_t*>(p);
                n_card_ = want;
                for (size_t i = 0; i < want; ++i) free_card_.push_back(card_ + i * kBlock);
            } else {
                cudaGetLastError();
            }
        }
        max_host_ = static_cast<size_t>(number("GLIMMER_SLOT_RAM_GB", 4) * 1073741824.0) / kBlock;
        on_ = n_card_ + max_host_ > 0;
        std::fprintf(stderr, "[glimmer] kept conversations: %.1f GiB on the GPU, up to %.1f GiB in system memory\n",
                     n_card_ * kBlock / 1073741824.0, max_host_ * kBlock / 1073741824.0);
    }

    ~SlotStore() {
        if (card_) cudaFree(card_);
        for (uint8_t* p : host_) cudaFreeHost(p);
    }

    std::list<Slot>& slots() { return slots_; }     // the least recently used first

    // Keep the rows that `pieces` name as slot `s`. `spare_me` is not given up for it. False: no room, nothing kept.
    bool put(Slot&& s, const std::vector<Piece>& pieces, const Slot* spare_me) {
        size_t bytes = 0;
        for (const Piece& p : pieces) bytes += p.bytes;
        const size_t n = (bytes + kBlock - 1) / kBlock;
        s.on_card = n <= room(true, spare_me);
        if (!s.on_card && n > room(false, spare_me)) return false;
        if (!make_room(s.on_card, n, spare_me) || !grab(s.on_card, n, s.blocks)) return false;
        copy(pieces, s.blocks, true);
        slots_.push_back(std::move(s));
        return true;
    }

    // Copy a slot's rows to `pieces`: the same runs as it was made of, each no longer than then (`full` has the lengths then).
    void load(const Slot& s, const std::vector<Piece>& pieces, const std::vector<size_t>& full) { copy(pieces, s.blocks, false, &full); }

    void drop(const Slot* s) {
        for (auto it = slots_.begin(); it != slots_.end(); ++it) {
            if (&*it != s) continue;
            release(*it);
            slots_.erase(it);
            return;
        }
    }
    void touch(const Slot* s) {
        for (auto it = slots_.begin(); it != slots_.end(); ++it)
            if (&*it == s) { slots_.splice(slots_.end(), slots_, it); return; }
    }

private:
    static double number(const char* name, double dflt) {
        const char* e = std::getenv(name);
        if (!e || !*e) return dflt;
        char* end = nullptr;
        const double v = std::strtod(e, &end);
        return end == e || !(v >= 0) ? dflt : v;
    }
    static void check(cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("kept conversations: ") + cudaGetErrorString(e));
    }
    std::vector<uint8_t*>& pool(bool card) { return card ? free_card_ : free_host_; }

    // Blocks of a kind that can be had at most, giving up every slot but `spare_me`.
    size_t room(bool card, const Slot* spare_me) const {
        size_t n = card ? n_card_ : max_host_;
        if (spare_me && spare_me->on_card == card) n -= std::min(n, spare_me->blocks.size());
        return n;
    }
    size_t at_hand(bool card) { return pool(card).size() + (card ? 0 : max_host_ - host_.size()); }

    bool grab(bool card, size_t n, std::vector<uint8_t*>& out) {
        auto& f = pool(card);
        while (!card && f.size() < n) {
            void* p = nullptr;
            if (host_.size() >= max_host_ || cudaHostAlloc(&p, kBlock, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            host_.push_back(static_cast<uint8_t*>(p));
            f.push_back(host_.back());
        }
        if (f.size() < n) return false;
        out.assign(f.end() - static_cast<long>(n), f.end());
        f.resize(f.size() - n);
        return true;
    }
    void release(Slot& s) {
        auto& f = pool(s.on_card);
        f.insert(f.end(), s.blocks.begin(), s.blocks.end());
        s.blocks.clear();
    }

    // Give up the least recently used slots of a kind until n blocks are free: from the card to system memory where it has room.
    bool make_room(bool card, size_t n, const Slot* spare_me) {
        for (auto it = slots_.begin(); it != slots_.end() && at_hand(card) < n;) {
            if (it->on_card != card || &*it == spare_me) { ++it; continue; }
            std::vector<uint8_t*> to;
            if (card && it->blocks.size() <= room(false, spare_me) && make_room(false, it->blocks.size(), spare_me) &&
                grab(false, it->blocks.size(), to)) {
                for (size_t i = 0; i < to.size(); ++i) check(cudaMemcpyAsync(to[i], it->blocks[i], kBlock, cudaMemcpyDeviceToHost, 0));
                check(cudaStreamSynchronize(0));
                release(*it);
                it->blocks = std::move(to);
                it->on_card = false;
                ++it;
            } else {
                release(*it);
                it = slots_.erase(it);
            }
        }
        return at_hand(card) >= n;
    }

    // The pieces lie in the blocks one after another; full: the lengths they were stored with, when these are shorter.
    void copy(const std::vector<Piece>& pieces, const std::vector<uint8_t*>& blocks, bool out, const std::vector<size_t>* full = nullptr) {
        size_t at = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            const Piece& p = pieces[i];
            for (size_t done = 0; done < p.bytes;) {
                const size_t off = at + done, n = std::min(p.bytes - done, kBlock - off % kBlock);
                uint8_t* b = blocks[off / kBlock] + off % kBlock;
                check(cudaSetDevice(p.dev));
                check(cudaMemcpyAsync(out ? b : p.p + done, out ? p.p + done : b, n, cudaMemcpyDefault, p.stream));
                done += n;
            }
            at += full ? (*full)[i] : p.bytes;
        }
        for (const Piece& p : pieces) check(cudaStreamSynchronize(p.stream));
        check(cudaSetDevice(0));
    }

    bool on_ = false;
    uint8_t* card_ = nullptr;
    size_t n_card_ = 0, max_host_ = 0;
    std::vector<uint8_t*> free_card_, free_host_, host_;
    std::list<Slot> slots_;
};

}  // namespace strata::glimmer
