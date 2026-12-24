// src/ds4/ds4_elastic.hpp - a layer's expert arena whose end can be given back to the driver and taken again while the
// engine runs (MAYA_DS4_VRAM_ELASTIC=1, the serve loop's VRAM command, the server's POST /v1/vram).
//
// One address range, mapped in pieces (CUDA's virtual memory management): resize(n) keeps the pieces the first n bytes
// touch mapped and gives the others back, so every slot below stays at its address with its bytes.  The memory is
// mapped for its own GPU only: a grant to a peer would take the whole arena through the peer's BAR1 aperture, which on an
// RTX 4090 D (32 GiB) is smaller than the experts (ds4_peer_vmm.hpp has the same story).
//
// The plan (which layers give or get slots) is plain host code, tested without a GPU (tests/ds4_elastic_test.cu).
#pragma once
#include "ds4_peer_vmm.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace maya::ds4::elastic {

struct Arena {
    uint8_t* base = nullptr;
    size_t va = 0, piece = 0, gran = 0;
    int dev = -1;                // the CUDA device
    std::vector<char> mapped;    // [piece]

    bool ok() const { return base != nullptr; }
    // the bytes the driver holds while the first `need` bytes are kept (whole pieces, the last one what is left)
    size_t bytes_for(size_t need) const {
        if (piece == 0 || need == 0) return 0;
        return std::min(va, (need + piece - 1) / piece * piece);
    }
    size_t piece_bytes(size_t i) const { return std::min(piece, va - i * piece); }
    size_t held() const {
        size_t b = 0;
        for (size_t i = 0; i < mapped.size(); ++i) b += mapped[i] ? piece_bytes(i) : 0;
        return b;
    }
};

#if !defined(MAYA_USE_HIP)
inline bool map_piece(Arena& a, size_t i, std::string& why) {
    const vmm::Api& v = vmm::api();
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = a.dev;
    CUmemGenericAllocationHandle h = 0;
    const size_t b = a.piece_bytes(i);
    const CUdeviceptr at = (CUdeviceptr) (a.base + i * a.piece);
    CUresult r = v.create(&h, b, &prop, 0);
    if (r != CUDA_SUCCESS) {
        why = "cuMemCreate of " + std::to_string(b >> 20) + " MiB (CUresult " + std::to_string((int) r) + ")";
        return false;
    }
    r = v.map(at, b, 0, h, 0);
    (void) v.release(h);   // (the mapping keeps the memory: unmapping it gives the memory back)
    if (r != CUDA_SUCCESS) {
        why = "cuMemMap (CUresult " + std::to_string((int) r) + ")";
        return false;
    }
    CUmemAccessDesc acc{};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id = a.dev;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if ((r = v.set_access(at, b, &acc, 1)) != CUDA_SUCCESS) {
        (void) v.unmap(at, b);
        why = "cuMemSetAccess (CUresult " + std::to_string((int) r) + ")";
        return false;
    }
    a.mapped[i] = 1;
    return true;
}

// (nothing on the GPU may use the arena's end: the caller waited for the device)
inline void close(Arena& a) {
    const vmm::Api& v = vmm::api();
    if (a.base != nullptr && v.ok) {
        for (size_t i = 0; i < a.mapped.size(); ++i)
            if (a.mapped[i]) (void) v.unmap((CUdeviceptr) (a.base + i * a.piece), a.piece_bytes(i));
        (void) v.addr_free((CUdeviceptr) a.base, a.va);
    }
    a = Arena{};
}

// the pieces of the first `need` bytes mapped, the others given back.  False (`why`) when the driver has no memory for a
// piece or refuses one back: what was mapped so far stays, held() says how much
inline bool resize(Arena& a, size_t need, std::string& why) {
    const vmm::Api& v = vmm::api();
    const size_t n = a.piece == 0 ? 0 : a.bytes_for(need);
    for (size_t i = a.mapped.size(); i-- > 0;)
        if (i * a.piece >= n && a.mapped[i]) {
            const CUresult r = v.unmap((CUdeviceptr) (a.base + i * a.piece), a.piece_bytes(i));
            if (r != CUDA_SUCCESS) {
                why = "cuMemUnmap (CUresult " + std::to_string((int) r) + ")";
                return false;
            }
            a.mapped[i] = 0;
        }
    for (size_t i = 0; i < a.mapped.size() && i * a.piece < n; ++i)
        if (!a.mapped[i] && !map_piece(a, i, why)) return false;
    return true;
}

// `bytes` on CUDA device dev (the current one), in pieces of about `piece` bytes
inline bool open(Arena& a, int dev, size_t bytes, size_t piece, std::string& why) {
    const vmm::Api& v = vmm::api();
    a = Arena{};
    if (!v.ok) {
        why = v.why;
        return false;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t g = 0;
    CUresult r = v.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
    if (r != CUDA_SUCCESS || g == 0) {
        why = "cuMemGetAllocationGranularity (CUresult " + std::to_string((int) r) + ")";
        return false;
    }
    a.dev = dev;
    a.gran = g;
    a.piece = std::max<size_t>(1, (piece + g - 1) / g) * g;
    a.va = (bytes + g - 1) / g * g;
    CUdeviceptr p = 0;
    if ((r = v.reserve(&p, a.va, 0, 0, 0)) != CUDA_SUCCESS) {
        why = "cuMemAddressReserve (CUresult " + std::to_string((int) r) + ")";
        a = Arena{};
        return false;
    }
    a.base = (uint8_t*) p;
    a.mapped.assign((a.va + a.piece - 1) / a.piece, 0);
    if (!resize(a, bytes, why)) {
        close(a);
        return false;
    }
    return true;
}
#else
inline bool open(Arena&, int, size_t, size_t, std::string& why) {
    why = "CUDA builds only";
    return false;
}
inline bool resize(Arena&, size_t, std::string& why) {
    why = "CUDA builds only";
    return false;
}
inline void close(Arena& a) { a = Arena{}; }
#endif

// ---- the plan -----------------------------------------------------------------------------------------------------------
// one layer as the plan sees it.  A layer's members (a tensor-parallel pair) hold the same slots, each its own part
struct PlanLayer {
    int slots = 0, full = 0, floor = 0;       // now, at the load, the fewest it may keep
    std::vector<int> dev;                     // [member] its GPU's index
    std::vector<size_t> unit;                 // [member] bytes a slot
    std::vector<size_t> piece, va;            // [member] the arena's
    std::vector<float> out;                   // its VRAM experts' heat, ascending (the first to leave first)
    std::vector<float> in;                    // its RAM experts' heat, descending (the first to come back first)
    size_t bytes(size_t m, int s) const {
        if (s <= 0) return 0;
        return std::min(va[m], ((size_t) s * unit[m] + piece[m] - 1) / piece[m] * piece[m]);
    }
};

// delta[di] < 0: GPU di is that many bytes short of what is asked - slots given back until it is not, each time the
// layer's whose next expert is the coldest; > 0 on every GPU: that much may be taken - slots mapped again, each time the
// layer's whose next expert is the hottest.  -> the slots each layer is to have; delta: what is left of it
inline std::vector<int> plan(const std::vector<PlanLayer>& L, std::vector<int64_t>& delta) {
    std::vector<int> to(L.size());
    for (size_t i = 0; i < L.size(); ++i) to[i] = L[i].slots;
    const bool shrink = std::any_of(delta.begin(), delta.end(), [](int64_t d) { return d < 0; });
    typedef std::tuple<float, long, size_t> Ent;   // (heat, then the layer that gave or took the fewest so far, then its index)
    std::vector<size_t> at(L.size(), 0);
    if (shrink) {
        std::priority_queue<Ent, std::vector<Ent>, std::greater<Ent>> q;
        const auto push = [&](size_t i) {
            if (to[i] > L[i].floor && at[i] < L[i].out.size()) q.push(Ent(L[i].out[at[i]], (long) at[i], i));
        };
        for (size_t i = 0; i < L.size(); ++i) push(i);
        while (!q.empty() && std::any_of(delta.begin(), delta.end(), [](int64_t d) { return d < 0; })) {
            const size_t i = std::get<2>(q.top());
            q.pop();
            bool helps = false;   // (a layer none of whose GPUs is still short: left alone)
            for (int d : L[i].dev) helps = helps || delta[(size_t) d] < 0;
            if (!helps) continue;
            for (size_t m = 0; m < L[i].dev.size(); ++m)
                delta[(size_t) L[i].dev[m]] += (int64_t) (L[i].bytes(m, to[i]) - L[i].bytes(m, to[i] - 1));
            --to[i];
            ++at[i];
            push(i);
        }
        return to;
    }
    std::priority_queue<Ent> q;
    const auto push = [&](size_t i) {
        if (to[i] < L[i].full && at[i] < L[i].in.size()) q.push(Ent(L[i].in[at[i]], -(long) at[i], i));
    };
    for (size_t i = 0; i < L.size(); ++i) push(i);
    while (!q.empty()) {
        const size_t i = std::get<2>(q.top());
        q.pop();
        bool fits = true;
        for (size_t m = 0; m < L[i].dev.size(); ++m)
            fits = fits && (int64_t) (L[i].bytes(m, to[i] + 1) - L[i].bytes(m, to[i])) <= delta[(size_t) L[i].dev[m]];
        if (!fits) continue;   // (its next slot does not fit: nor would a later one of it)
        for (size_t m = 0; m < L[i].dev.size(); ++m)
            delta[(size_t) L[i].dev[m]] -= (int64_t) (L[i].bytes(m, to[i] + 1) - L[i].bytes(m, to[i]));
        ++to[i];
        ++at[i];
        push(i);
    }
    return to;
}

}  // namespace maya::ds4::elastic
