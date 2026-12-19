// Project Maya - qwen4moe
//
// q4m_moe.metal - the Metal entry points of the router and the routed experts (gpu/q4k_moe.h,
// docs/qwen4moe/GPU_DESIGN.md 4.7), the twin of gpu/q4g_moe.cu.

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_moe.h"

constant constexpr int q4m_moe_nt       = 256;  // gpu/q4g_moe.cu's q4g_moe_nt
constant constexpr int q4m_moe_small_nt = 64;   // gpu/q4g_moe.cu's q4g_moe_small_nt

Q4M_ENTRY(q4m_router, q4m_moe_nt, q4a_router, q4k_router<q4m_moe_nt>)
Q4M_ENTRY(q4m_moe_count, q4m_moe_small_nt, q4a_moe, q4k_moe_count<q4m_moe_small_nt>)
Q4M_ENTRY(q4m_moe_scan, q4m_moe_nt, q4a_moe, q4k_moe_scan<q4m_moe_nt>)
Q4M_ENTRY(q4m_moe_fill, q4m_moe_small_nt, q4a_moe, q4k_moe_fill<q4m_moe_small_nt>)
Q4M_ENTRY(q4m_moe_combine, q4m_moe_nt, q4a_moe, q4k_moe_combine<q4m_moe_nt>)

#define Q4M_MOE(T)                                                                                          \
    Q4M_ENTRY(q4m_moe_up_##T, q4m_moe_nt, q4a_moe, q4k_moe_up<q4m_moe_nt, q4::T_##T>)                      \
    Q4M_ENTRY(q4m_moe_down_##T, q4m_moe_nt, q4a_moe, q4k_moe_down<q4m_moe_nt, q4::T_##T>)                  \
    Q4M_ENTRY(q4m_moe_up_slots_##T, q4m_moe_nt, q4a_moe, q4k_moe_up_slots<q4m_moe_nt, q4::T_##T>)          \
    Q4M_ENTRY(q4m_moe_down_slots_##T, q4m_moe_nt, q4a_moe, q4k_moe_down_slots<q4m_moe_nt, q4::T_##T>)
Q4_WTYPES(Q4M_MOE)
#undef Q4M_MOE

// ---------------------------------------------------------------------------------------------------------------
// The decode down pass as Metal runs it (metal/q4m_backend.cpp), with the bits of q4k_moe_down:
//   q4m_moe_down_dec_<T> grid (ceil(n_embd / 16), T * k_il): one work-group per (row block, slot) writes the slot's d
//                        row into the lane buffer (q4m_down_slot_rows, as the prefill's down pass), then
//                        q4m_moe_combine adds the slots in slot order: the arithmetic of q4k_moe_down, with eight
//                        times the work-groups (q4k_moe_down runs a row's slots one after another)

template <int NT, uint32_t TYPE>
inline void q4m_moe_down_dec(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    (void) lds;
    const int col = it.by();
    if (col >= a.T * a.k_il) {
        return;
    }
    const int t    = col / a.k_il;
    const int j    = col - t * a.k_il;
    const int slot = t * a.k0 + j;
    const int e    = a.sel[(int64_t) t * a.lsel + j];
    if (!q4m_expert_live(a.down, e)) {
        return;  // the lane buffer holds the CPU lane's row of this slot already
    }
    switch (q4_seg_len(a.n_ff)) {
        case 1: q4m_down_slot_rows<NT, TYPE, 1>(it, a, e, slot); break;
        case 2: q4m_down_slot_rows<NT, TYPE, 2>(it, a, e, slot); break;
        case 4: q4m_down_slot_rows<NT, TYPE, 4>(it, a, e, slot); break;
        case 8: q4m_down_slot_rows<NT, TYPE, 8>(it, a, e, slot); break;
        case 16: q4m_down_slot_rows<NT, TYPE, 16>(it, a, e, slot); break;
        default: q4m_down_slot_rows<NT, TYPE, 32>(it, a, e, slot); break;
    }
}

#define Q4M_MOE_DEC(T)                                                                              \
    Q4M_ENTRY(q4m_moe_down_dec_##T, q4m_moe_nt, q4a_moe, q4m_moe_down_dec<q4m_moe_nt, q4::T_##T>)
Q4_WTYPES(Q4M_MOE_DEC)
#undef Q4M_MOE_DEC

// ---------------------------------------------------------------------------------------------------------------
// The Q6_K expert passes of decode, for dots of 512 values and more (segments of 32): metal/q4m_backend.cpp takes
// them for Q6_K experts whose x rows sit on 16 bytes, unless MAYA_Q4M_MOE=0. The arithmetic is q4k_moe_up's and
// q4m_moe_down_dec's value for value (lane l's q4x_fma chain over the segments l, l + 16, ... in order, then
// q4_sum16); the loads are reworked for an Apple GPU (measured on the M4 Max, 8 slots at n_embd 2048, n_ff 512:
// gate/up from 111 to 39 us, down from 51 to 24 us):
//   - a Q6_K block is 210 bytes, so every other block of a row starts 2 bytes past a word, and lanes 0..7 and 8..15
//     of a 16-group decode blocks of the two kinds: q4d<Q6_K> (q4d_bytes) takes word loads for one kind and halfword
//     loads for the other, and the SIMD-group runs both. Here a lane loads the nine aligned words at or below its 32
//     bytes of low bits and the nine at or below its 32 bytes of high bits, and shifts them into place by the byte
//     phase: one path for every lane;
//   - one word gives the 6-bit codes of four values (two masks, a shift, an or); each value is ds * (c - 32) with
//     ds = d * sc, the operations and operands of q4d<Q6_K>;
//   - the gate and up rows of a 16-group share the lane's 32 values of x, loaded as float4.

// the lane's 32 values of x at e0 (x + e0 on 16 bytes)
inline void q4m_x32(const float * x, int e0, thread float (&xv)[32]) {
    device const float4 * x4 = reinterpret_cast<device const float4 *>(x + e0);
    Q4_UNROLL
    for (int q = 0; q < 8; ++q) {
        const float4 f = x4[q];
        xv[4 * q]      = f.x;
        xv[4 * q + 1]  = f.y;
        xv[4 * q + 2]  = f.z;
        xv[4 * q + 3]  = f.w;
    }
}

// values i0 .. i0 + 31 (i0 % 32 == 0) of the Q6_K block at b (an even address): q4d<Q6_K>::run<32>'s values. The
// words read lie in the block, from at most 2 bytes before the run's first byte (h, qq as q4d's layout comment).
inline void q4m_q6k_seg32(const uint8_t * b, int i0, thread float (&v)[32]) {
    device const uchar * bd  = reinterpret_cast<device const uchar *>(b);
    const float          d   = q4d_f16((uint) *reinterpret_cast<device const ushort *>(bd + 208));
    const uint           scw = (uint) *reinterpret_cast<device const ushort *>(bd + 192 + (i0 >> 4));
    const int            h   = i0 >> 7;
    const int            qq  = (i0 >> 5) & 3;
    const ulong          plo = (ulong) (bd + 64 * h + ((qq & 1) << 5));
    const ulong          phi = (ulong) (bd + 128 + 32 * h);
    const uint           sh  = 8u * (uint) (plo & 3u);  // phi has the same phase (both offsets are multiples of 32)
    const uint           shc = 32u - sh;
    device const uint *  wl  = reinterpret_cast<device const uint *>(plo & ~(ulong) 3);
    device const uint *  wh  = reinterpret_cast<device const uint *>(phi & ~(ulong) 3);
    uint                 lo[9], hi[9];
    Q4_UNROLL
    for (int k = 0; k < 9; ++k) {
        lo[k] = wl[k];
        hi[k] = wh[k];
    }
    const float ds0 = d * (float) (int) (char) (scw & 0xffu);  // values 0 .. 15 of the run
    const float ds1 = d * (float) (int) (char) (scw >> 8);     // values 16 .. 31
    const uint  ls  = (uint) ((qq >> 1) << 2);
    const uint  hs  = (uint) (2 * qq);
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        const uint  l4 = sh == 0u ? lo[k] : (lo[k] >> sh) | (lo[k + 1] << shc);
        const uint  h4 = sh == 0u ? hi[k] : (hi[k] >> sh) | (hi[k + 1] << shc);
        const uint  c4 = ((l4 >> ls) & 0x0F0F0F0Fu) | (((h4 >> hs) & 0x03030303u) << 4);
        const float ds = k < 4 ? ds0 : ds1;
        Q4_UNROLL
        for (int q = 0; q < 4; ++q) {
            v[4 * k + q] = ds * ((float) ((c4 >> (8 * q)) & 0xffu) - 32.0f);
        }
    }
}

// lane's part of the dot of a Q6_K row with x over n values (n % 32 == 0), segments of 32: acc as q4m_row_chain's
inline float q4m_q6k_dot(int lane, const uint8_t * row, int n, const float * x) {
    float acc = 0.0f;
    for (int s = lane; s * 32 < n; s += 16) {
        const int e0 = s * 32;
        float     xv[32], v[32];
        q4m_x32(x, e0, xv);
        q4m_q6k_seg32(row + (uint64_t) (e0 >> 8) * 210, e0 & 255, v);
        Q4_UNROLL
        for (int q = 0; q < 32; ++q) {
            acc = q4x_fma(v[q], xv[q], acc);
        }
    }
    return acc;
}

// gate/up, grid (ceil(n_ff / (NT / 16)), k_il, T): q4k_moe_up's 16-groups and stores; at 64 threads (four rows a
// work-group) the rows spread over more of the GPU's cores (measured: 39 us, 42 us at 256)
template <int NT>
inline void q4m_moe_up_q6w(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    (void) lds;
    const int j = it.by();
    if (j >= a.k_il) {
        return;
    }
    const int t = it.bz();
    const int e = a.sel[(int64_t) t * a.lsel + j];
    if (!q4m_expert_live(a.down, e)) {
        return;
    }
    const bool       merged = a.gate_up.data != nullptr || a.gate_up.experts != nullptr;
    const q4_wdesc & wg     = merged ? a.gate_up : a.gate;
    const q4_wdesc & wu     = merged ? a.gate_up : a.up;
    const int        i      = it.bx() * (NT / 16) + q4_group16(it);
    const bool       on     = i < a.n_ff;
    const int        n      = on ? a.n_embd : 0;  // a row past n_ff reads nothing and keeps the shuffles
    const uint8_t *  rg     = q4d_expert(wg, e) + (on ? (uint64_t) i * wg.row_bytes : 0);
    const uint8_t *  ru     = q4d_expert(wu, e) + (on ? (uint64_t) (merged ? i + a.n_ff : i) * wu.row_bytes : 0);
    const float *    x      = a.cur + (int64_t) t * a.ldx;
    const int        l      = q4_lane16(it);
    float            ag = 0.0f, au = 0.0f;
    for (int s = l; s * 32 < n; s += 16) {
        const int e0 = s * 32;
        float     xv[32], v[32];
        q4m_x32(x, e0, xv);
        const uint64_t off = (uint64_t) (e0 >> 8) * 210;
        q4m_q6k_seg32(rg + off, e0 & 255, v);
        Q4_UNROLL
        for (int q = 0; q < 32; ++q) {
            ag = q4x_fma(v[q], xv[q], ag);
        }
        q4m_q6k_seg32(ru + off, e0 & 255, v);
        Q4_UNROLL
        for (int q = 0; q < 32; ++q) {
            au = q4x_fma(v[q], xv[q], au);
        }
    }
    const float vg = q4_sum16(it, ag);
    const float vu = q4_sum16(it, au);
    if (on && l == 0) {
        a.act[(int64_t) (t * a.k0 + j) * a.lda + i] = q4x_silu(vg) * vu;
    }
}
Q4M_ENTRY(q4m_moe_up_q6w, q4m_moe_small_nt, q4a_moe, q4m_moe_up_q6w<q4m_moe_small_nt>)

// down, grid (ceil(n_embd / (NT / 16)), T * k_il): q4m_moe_down_dec's work-groups, a slot's d row into the lane buffer
template <int NT>
inline void q4m_moe_down_q6w(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    (void) lds;
    const int col = it.by();
    if (col >= a.T * a.k_il) {
        return;
    }
    const int t    = col / a.k_il;
    const int j    = col - t * a.k_il;
    const int slot = t * a.k0 + j;
    const int e    = a.sel[(int64_t) t * a.lsel + j];
    if (!q4m_expert_live(a.down, e)) {
        return;  // the lane buffer holds the CPU lane's row of this slot already
    }
    const int       r   = it.bx() * (NT / 16) + q4_group16(it);
    const bool      on  = r < a.n_embd;
    const uint8_t * row = q4d_expert(a.down, e) + (on ? (uint64_t) r * a.down.row_bytes : 0);
    const float     acc = q4m_q6k_dot(q4_lane16(it), row, on ? a.n_ff : 0, a.act + (int64_t) slot * a.lda);
    const float     d   = q4_sum16(it, acc);
    if (on && q4_lane16(it) == 0) {
        a.lane[(int64_t) slot * a.ldlane + r] = d;
    }
}
Q4M_ENTRY(q4m_moe_down_q6w, q4m_moe_nt, q4a_moe, q4m_moe_down_q6w<q4m_moe_nt>)
