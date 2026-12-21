// maya-hy4: where an expert's bytes lie on the host and where they go in its place on a GPU (or in a staging blob laid out
// alike).  Every copy of an expert while the engine runs goes through this (the load has its own): streaming in a prompt, the swaps while a chat runs, the peer's places,
// the checks.  Three pieces, so that three threads can copy one expert: gate, up and down, each a matrix of its own in a GGUF
// file.  An EXL3 expert is one run of bytes, in the slot as in the file, whatever its bitrate: there three cuts of that run.
// (Not in hy4_lane.hpp: that file's hash is in the prompt route's key, a change there has every PC measure its rates again.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hy4 {

template <class Cx>   // (CpuExperts: the layer's experts on the host)
struct ExpertPieces {
    static constexpr int kPieces = 3;
    const Cx& cx;
    const size_t* tr;   // [3]: gate's, up's and down's place in the blob (Layer::tr, of the layer whose place it is)
    const uint8_t* const* at = nullptr;   // (EXL3: each expert's first byte on the host, any address ...
    size_t whole = 0;                     //  ... and an expert's bytes, one size a layer; 0: a GGUF's three matrices)

    const uint8_t* from(size_t e, int p) const { return whole ? at[e] + cut(p) : p == 0 ? cx.G(e) : p == 1 ? cx.U(e) : cx.D(e); }
    size_t to(int p) const { return whole ? cut(p) : tr[p]; }
    size_t bytes(int p) const { return whole ? cut(p + 1) - cut(p) : p == 2 ? cx.d_stride : cx.g_stride; }
    size_t sum() const { return bytes(0) + bytes(1) + bytes(2); }   // (an expert's bytes on the host)
    size_t end() const { return to(2) + bytes(2); }                 // (what of the blob a copy to the GPU has to take)

    void put(size_t e, int p, uint8_t* blob) const { std::memcpy(blob + to(p), from(e, p), bytes(p)); }
    void put(size_t e, uint8_t* blob) const {
        for (int p = 0; p < kPieces; ++p) put(e, p, blob);
    }
    bool same(size_t e, const uint8_t* blob) const {
        for (int p = 0; p < kPieces; ++p)
            if (std::memcmp(blob + to(p), from(e, p), bytes(p)) != 0) return false;
        return true;
    }

private:
    size_t cut(int p) const { return p == kPieces ? whole : whole / kPieces * (size_t) p / 64 * 64; }   // (whole cache lines)
};
template <class Cx>
ExpertPieces<Cx> expert_pieces(const Cx& cx, const size_t* tr) { return {cx, tr}; }
template <class Cx>   // (EXL3: cx and the places of the matrices are not read)
ExpertPieces<Cx> expert_pieces(const Cx& cx, const std::vector<const uint8_t*>& at, size_t whole) { return {cx, nullptr, at.data(), whole}; }

}  // namespace hy4
