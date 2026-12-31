// Project Maya - qwen4moe
//
// q4t_layer.h - the proof kernels of the portability layer (docs/maya-core/GPU_DESIGN.md, sections 5 and 7; package
// G0): one body per primitive of maya-core/gpu/q4_gpu.h, written by its rules, so that the compile gate builds them
// for every target (tools/qwen4/gpu_compile_check.sh tests/maya-core/gpu/q4t_layer.h) and tests/maya-core/gpu/
// test_layer.cpp runs them under the emulation (widths 16, 32, 64), SYCL (sub-groups 16 and 32) and, in Step 9, on
// each GPU, against q4_canon.h and host arithmetic.
//
// Each kernel is a plain functor (pointers and scalars) with
//     Q4_DEV void operator()(const q4_item & it, unsigned char * lds) const;
// launched by q4t::launch (q4_test_util.h). Global index i = bx * nt + tid unless a kernel says otherwise.
//
// The q4tk_bad_* kernels break a rule on purpose (a shuffle or a barrier in divergent code, a missing barrier): the
// emulation must reject them (test_layer.cpp, emulation only; on a GPU they are undefined behaviour). They follow the
// lint (no vendor name, built-in index or double), since a dynamic rule is what they break.

#pragma once

#include "gpu/q4_gpu.h"
#include "q4t_hash.h"

#include <cstddef>
#include <cstdint>

// ----------------------------------------------------------------------------------------------------------------
// the build

// out[0] = Q4_WARP, the sub-group width the kernels were compiled for (the host compares it with the device's)
struct q4tk_width {
    int * out;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        if (it.tid() == 0 && it.bx() == 0) {
            out[0] = Q4_WARP;
        }
    }
};

// ----------------------------------------------------------------------------------------------------------------
// reductions

// out_sum[i] = q4_sum16 and out_max[i] = q4_max16 of in[] over the 16-group of thread i (every lane keeps its result,
// so the test sees that all 16 agree); n a multiple of 16
struct q4tk_sum16 {
    const float * in;
    float *       out_sum;
    float *       out_max;
    int           n;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        const int   i = it.bx() * it.nt() + it.tid();
        const float v = i < n ? in[i] : 0.0f;
        const float s = q4_sum16(it, v);
        const float m = q4_max16(it, v);
        if (i < n) {
            out_sum[i] = s;
            out_max[i] = m;
        }
    }
};

// q4_block_sum16<NT> and q4_block_max<NT> of the NT values of each work-group; every thread writes both results
template <int NT>
struct q4tk_block {
    const float * in;
    float *       out_sum;
    float *       out_max;

    Q4_DEV void operator()(const q4_item & it, unsigned char * lds) const {
        float *     red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));  // NT / 16: enough at every width
        const int   i   = it.bx() * NT + it.tid();
        const float v   = in[i];
        out_sum[i]      = q4_block_sum16<NT>(it, v, red);
        out_max[i]      = q4_block_max<NT>(it, v, red);
    }
};

// The canonical dot product and sum: the 16-group g of work-group bx takes row r = bx * (nt / 16) + g, of len[r]
// values at a + off[r] and b + off[r]; lane l writes dot[16 r + l] and sum[16 r + l]. Rows have different lengths
// in one sub-group, and a 16-group past the last row still calls q4_dot16 (k = 0) and stores nothing (rule R5).
struct q4tk_dot16 {
    const float * a;
    const float * b;
    const int *   off;
    const int *   len;
    float *       dot;
    float *       sum;
    int           rows;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        const int     r  = it.bx() * (it.nt() / 16) + q4_group16(it);
        const bool    in = r < rows;
        const int     k  = in ? len[r] : 0;
        const int     o  = in ? off[r] : 0;
        const float   d  = q4_dot16(it, a + o, b + o, k);
        const float   s  = q4_vsum16(it, a + o, k);
        if (in) {
            dot[16 * r + q4_lane16(it)] = d;
            sum[16 * r + q4_lane16(it)] = s;
        }
    }
};

// A GEMV row block with the vector in group-local memory: x[0..k) is staged in lds by the whole work-group, then the
// 16-group g of work-group bx computes y[r] = dot(w + r*k, x) for r = bx * (nt / 16) + g
struct q4tk_gemv_lds {
    const float * w;
    const float * x;
    float *       y;
    int           rows;
    int           k;

    Q4_DEV void operator()(const q4_item & it, unsigned char * lds) const {
        float * xs = q4_lds_take<float>(lds, (size_t) k);
        for (int e = it.tid(); e < k; e += it.nt()) {
            xs[e] = x[e];
        }
        q4_sync(it);
        const int   r  = it.bx() * (it.nt() / 16) + q4_group16(it);
        const bool  in = r < rows;
        const float d  = q4_dot16(it, w + (size_t) (in ? r : 0) * (size_t) k, xs, in ? k : 0);
        if (in && q4_lane16(it) == 0) {
            y[r] = d;
        }
    }
};

// ----------------------------------------------------------------------------------------------------------------
// lanes: ids, ballots, shuffles, whole-sub-group reductions (their results depend on the width; the test models it)

struct q4tk_lanes {
    const int *   vi;
    const float * vf;
    int *         ids;     // lane | warp_id << 8 | lane16 << 16 | group16 << 24
    q4_mask_t *   ballot;  // q4_ballot(vi & 1)
    int *         popc;    // q4_popc of it
    int *         wsum;    // q4_warp_sum_i32(vi)
    float *       wmax;    // q4_warp_max(vf)
    int *         xi;      // q4_shfl_xor(vi, mask)
    float *       xf;      // q4_shfl_xor(vf, mask)
    int *         si;      // q4_shfl(vi, (lane * mul + add) % Q4_WARP)
    float *       sf;
    int           mask;    // 0 < mask < Q4_WARP
    int           mul;
    int           add;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        const int   i    = it.bx() * it.nt() + it.tid();
        const int   v    = vi[i];
        const float f    = vf[i];
        const int   lane = q4_lane(it);
        ids[i]           = lane | (q4_warp_id(it) << 8) | (q4_lane16(it) << 16) | (q4_group16(it) << 24);
        const q4_mask_t m = q4_ballot(it, (v & 1) != 0);
        ballot[i]         = m;
        popc[i]           = q4_popc(m);
        wsum[i]           = q4_warp_sum_i32(it, v);
        wmax[i]           = q4_warp_max(it, f);
        xi[i]             = q4_shfl_xor(it, v, mask);
        xf[i]             = q4_shfl_xor(it, f, mask);
        const int src     = (lane * mul + add) % Q4_WARP;
        si[i]             = q4_shfl(it, v, src);
        sf[i]             = q4_shfl(it, f, src);
    }
};

// ----------------------------------------------------------------------------------------------------------------
// numbers

// FP16 <-> FP32 and BF16 <-> FP32: h2f[i] = q4_f16_to_f32(h[i]) for i < nh; for i < nf: f2h[i] = q4_f32_to_f16(f[i]),
// f2b[i] = q4_f32_to_bf16(f[i]), b2f[i] = q4_bf16_to_f32(top half of f[i])
struct q4tk_half {
    const uint16_t * h;
    float *          h2f;
    int              nh;
    const float *    f;
    uint16_t *       f2h;
    uint16_t *       f2b;
    float *          b2f;
    int              nf;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        const int i = it.bx() * it.nt() + it.tid();
        if (i < nh) {
            h2f[i] = q4_f16_to_f32(h[i]);
        }
        if (i < nf) {
            f2h[i] = q4_f32_to_f16(f[i]);
            f2b[i] = q4_f32_to_bf16(f[i]);
            b2f[i] = q4_bf16_to_f32((uint16_t) (q4_as_u32(f[i]) >> 16));
        }
    }
};

// out[i] = q4_dp4a(a[i], b[i], c[i])
struct q4tk_dp4a {
    const int * a;
    const int * b;
    const int * c;
    int *       out;
    int         n;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        const int i = it.bx() * it.nt() + it.tid();
        if (i < n) {
            out[i] = q4_dp4a(a[i], b[i], c[i]);
        }
    }
};

// The arithmetic the exact functions rely on (5.4): for each input triple, out[9 i + ...] =
//   0 a / b, 1 sqrt(|a|), 2 fma(a, b, c), 3 a * b + c (two roundings: no contraction), 4 a * b, 5 a + c,
//   6 rint(a), 7 a * 2^-100 (subnormal results are kept), 8 (float) (int) b (truncation)
// The test compares every bit with the host.
struct q4tk_fp_probe {
    const float * a;
    const float * b;
    const float * c;
    float *       out;
    int           n;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        const int i = it.bx() * it.nt() + it.tid();
        if (i >= n) {
            return;
        }
        const float x = a[i], y = b[i], z = c[i];
        float *     o = out + 9 * (size_t) i;
        o[0]          = x / y;
        o[1]          = q4_sqrtf(q4_fabsf(x));
        o[2]          = q4_fma(x, y, z);
        const float p = x * y;
        o[3]          = p + z;
        o[4]          = p;
        o[5]          = x + z;
        o[6]          = q4_rintf(x);
        o[7]          = x * 0x1p-100f;
        o[8]          = (y > -2147483648.0f && y < 2147483648.0f) ? (float) (int) y : 0.0f;
    }
};

// The exact functions on the device: parts[j * exact_parts + p] = exact_part_hash(j, n, p) for the part p = i (n
// inputs; the host combines the parts and compares with the golden hashes), and vals[j * nv + i] =
// exact_eval(j, v[i]) for i < nv (the bits of chosen inputs)
struct q4tk_exact {
    uint64_t *    parts;
    uint64_t      n;
    const float * v;
    float *       vals;
    int           nv;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        const int i = it.bx() * it.nt() + it.tid();
        if (i < q4t::exact_parts) {
            for (int j = 0; j < q4t::exact_n_fn; ++j) {
                parts[(size_t) j * q4t::exact_parts + i] = q4t::exact_part_hash(j, n, i);
            }
        }
        if (i < nv) {
            for (int j = 0; j < q4t::exact_n_fn; ++j) {
                vals[(size_t) j * nv + i] = q4t::exact_eval(j, v[i]);
            }
        }
    }
};

// ----------------------------------------------------------------------------------------------------------------
// memory, atomics, the grid

// q4_lds_take keeps 16-byte alignment, and q4_sync makes a write visible: flags[i] has bit 0 set when the three
// carved arrays are 16-byte aligned and spaced as asked, out[i] = what thread (tid + 1) % nt wrote before the barrier
struct q4tk_lds {
    float * out;
    int *   flags;

    Q4_DEV void operator()(const q4_item & it, unsigned char * lds) const {
        unsigned char * p  = lds;
        float *         a3 = q4_lds_take<float>(p, 3);  // 12 bytes, rounded up to 16
        int *           b5 = q4_lds_take<int>(p, 5);    // 20 bytes, rounded up to 32
        float *         c  = q4_lds_take<float>(p, (size_t) it.nt());
        const size_t    ua = (size_t) (uintptr_t) a3, ub = (size_t) (uintptr_t) b5, uc = (size_t) (uintptr_t) c;
        const bool      ok = (ua & 15) == 0 && ub - ua == 16 && uc - ub == 32 && (uc & 15) == 0;
        const int       i  = it.bx() * it.nt() + it.tid();
        c[it.tid()]        = (float) (it.bx() * 10000 + it.tid());
        if (it.tid() < 3) {
            a3[it.tid()] = 1.0f;
        }
        if (it.tid() < 5) {
            b5[it.tid()] = 2;
        }
        q4_sync(it);
        out[i]   = c[(it.tid() + 1) % it.nt()] + a3[it.tid() % 3] + (float) b5[it.tid() % 5];
        flags[i] = ok ? 1 : 0;
    }
};

// integer atomics: every thread adds 1 to counter[0] and 2 to ucounter[0]; seen[old value] = 1
struct q4tk_atomic {
    int *      counter;
    unsigned * ucounter;
    int *      seen;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        const int old = q4_atomic_add(counter, 1);
        q4_atomic_add(ucounter, 2u);
        seen[old] = 1;
        (void) it;
    }
};

// the work-item accessors over a 3-D grid: out[4 * lin + ...] = bx, by, bz, nbx + 1000 * nby + 1000000 * nbz with lin
// = ((bz * nby + by) * nbx + bx) * nt + tid
struct q4tk_grid {
    int * out;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        const size_t lin = (((size_t) it.bz() * (size_t) it.nby() + (size_t) it.by()) * (size_t) it.nbx() +
                            (size_t) it.bx()) * (size_t) it.nt() + (size_t) it.tid();
        out[4 * lin + 0] = it.bx();
        out[4 * lin + 1] = it.by();
        out[4 * lin + 2] = it.bz();
        out[4 * lin + 3] = it.nbx() + 1000 * it.nby() + 1000000 * it.nbz();
    }
};

// ----------------------------------------------------------------------------------------------------------------
// rule breaks (emulation only: test_layer.cpp checks that each launch fails with the rule's message)

// R5: a shuffle in lane-divergent code (lanes 8 and up return without taking part)
struct q4tk_bad_shfl_divergent {
    float * out;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        if (q4_lane(it) >= 8) {
            return;
        }
        out[it.tid()] = q4_shfl_xor(it, (float) it.tid(), 1);
    }
};

// R5: a shuffle by some lanes while the others of the sub-group go on to the barrier
struct q4tk_bad_shfl_barrier {
    float * out;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        float v = (float) it.tid();
        if (q4_lane(it) < 8) {
            v = q4_shfl_xor(it, v, 1);
        }
        q4_sync(it);
        out[it.tid()] = v;
    }
};

// R5: a ballot in lane-divergent code
struct q4tk_bad_ballot {
    q4_mask_t * out;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        if ((q4_lane(it) & 1) == 0) {
            out[it.tid()] = q4_ballot(it, true);
        }
    }
};

// R5: a barrier in divergent code (threads 32 and up return before it)
struct q4tk_bad_barrier_return {
    float * out;

    Q4_DEV void operator()(const q4_item & it, unsigned char * lds) const {
        float * xs = q4_lds_take<float>(lds, (size_t) it.nt());
        if (it.tid() >= 32) {
            return;
        }
        xs[it.tid()] = 1.0f;
        q4_sync(it);
        out[it.tid()] = xs[(it.tid() + 1) % 32];
    }
};

// A missing barrier: each thread reads the slot of the next thread without q4_sync. In the emulation's fiber mode
// thread t runs before thread t + 1 writes, so it reads the 0xff fill (a NaN): the race shows in the result; in the
// thread mode ThreadSanitizer reports it.
struct q4tk_bad_race {
    float * out;

    Q4_DEV void operator()(const q4_item & it, unsigned char * lds) const {
        float * xs                                 = q4_lds_take<float>(lds, (size_t) it.nt());
        xs[it.tid()]                               = (float) it.tid();
        out[(size_t) it.bx() * it.nt() + it.tid()] = xs[(it.tid() + 1) % it.nt()];
    }
};

// a valid kernel for the launch-shape checks (the shape is what is wrong)
struct q4tk_touch {
    int * out;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        if (it.tid() == 0 && it.bx() == 0 && it.by() == 0 && it.bz() == 0) {
            out[0] = 1;
        }
    }
};

// ----------------------------------------------------------------------------------------------------------------
// Entry points for the compile gate only, so that every body above is compiled for each target, not just parsed:
//   tools/qwen4/gpu_compile_check.sh -D Q4T_LAYER_ENTRIES tests/maya-core/gpu/q4t_layer.h tests/maya-core/gpu/q4t_hash.h
// (the tests instantiate the same bodies through q4t::launch).

#if defined(Q4T_LAYER_ENTRIES)
#    if defined(Q4_GPU_SYCL)
template <class F>
void q4t_layer_submit(sycl::queue & q, const F & f) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(Q4_LDS_MAX), h);
        h.parallel_for(q4s_range(1, 1, 1, 64), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
            f(q4_item(ndi), q4s_lds_ptr(lds));
        });
    });
}

void q4t_layer_entries(sycl::queue & q) {
    q4t_layer_submit(q, q4tk_width{});
    q4t_layer_submit(q, q4tk_sum16{});
    q4t_layer_submit(q, q4tk_block<64>{});
    q4t_layer_submit(q, q4tk_block<128>{});
    q4t_layer_submit(q, q4tk_block<256>{});
    q4t_layer_submit(q, q4tk_block<512>{});
    q4t_layer_submit(q, q4tk_dot16{});
    q4t_layer_submit(q, q4tk_gemv_lds{});
    q4t_layer_submit(q, q4tk_lanes{});
    q4t_layer_submit(q, q4tk_half{});
    q4t_layer_submit(q, q4tk_dp4a{});
    q4t_layer_submit(q, q4tk_fp_probe{});
    q4t_layer_submit(q, q4tk_exact{});
    q4t_layer_submit(q, q4tk_lds{});
    q4t_layer_submit(q, q4tk_atomic{});
    q4t_layer_submit(q, q4tk_grid{});
    q4t_layer_submit(q, q4tk_bad_shfl_divergent{});
    q4t_layer_submit(q, q4tk_bad_shfl_barrier{});
    q4t_layer_submit(q, q4tk_bad_ballot{});
    q4t_layer_submit(q, q4tk_bad_barrier_return{});
    q4t_layer_submit(q, q4tk_bad_race{});
    q4t_layer_submit(q, q4tk_touch{});
}
#    else
template <class F>
__global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry(const F f) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    f(q4_item(), lds);
}

template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_width>(const q4tk_width);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_sum16>(const q4tk_sum16);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_block<64>>(const q4tk_block<64>);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_block<128>>(const q4tk_block<128>);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_block<256>>(const q4tk_block<256>);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_block<512>>(const q4tk_block<512>);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_dot16>(const q4tk_dot16);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_gemv_lds>(const q4tk_gemv_lds);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_lanes>(const q4tk_lanes);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_half>(const q4tk_half);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_dp4a>(const q4tk_dp4a);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_fp_probe>(const q4tk_fp_probe);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_exact>(const q4tk_exact);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_lds>(const q4tk_lds);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_atomic>(const q4tk_atomic);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_grid>(const q4tk_grid);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_bad_shfl_divergent>(const q4tk_bad_shfl_divergent);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_bad_shfl_barrier>(const q4tk_bad_shfl_barrier);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_bad_ballot>(const q4tk_bad_ballot);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_bad_barrier_return>(const q4tk_bad_barrier_return);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_bad_race>(const q4tk_bad_race);
template __global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_layer_entry<q4tk_touch>(const q4tk_touch);
#    endif
#endif  // Q4T_LAYER_ENTRIES
