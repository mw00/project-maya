#pragma once
// CUDA's <cublas_v2.h> for the Intel build: the few BLAS calls the engines make (column-major GEMMs with FP16, BF16 or
// FP32 inputs and an FP32 result, their strided batches, SGEMV), as kernels on the handle's stream.  An element of
// the result is its terms summed in FP32 in the order of the inner index, whichever kernel computes it.
#include <cuda_runtime.h>

#include <string>
#include <type_traits>
#include <vector>

// oneMKL's SYCL BLAS, when the build found it (CMake: MAYA_SYCL_ONEMKL): the product path where its libraries are.  Without it
// the kernels below are the whole of this header.
#ifdef MAYA_SYCL_ONEMKL
#include <oneapi/mkl/blas.hpp>
#ifdef MAYA_SYCL_ONEMKL_DLL
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>   // (LoadLibraryA: oneMKL's DLL loaded before the first product)
#endif
#elif defined(MAYA_SYCL_ONEMKL_SHIM)
// (Linux: the engine itself links no oneMKL - it would not start without the .so files.  oneMKL's calls live in a
//  small library of our own beside the engine, MAYA_SYCL_ONEMKL_SHIM, loaded before the first product when
//  oneMKL's libraries are found.)
#include <dlfcn.h>
#include <link.h>
#include <unistd.h>
#endif

// the wide patch a thread of the product kernel owns, its sub-group and work-group (measured on an Arc B580)
#ifndef MAYA_SYCL_GEMM_RI
#define MAYA_SYCL_GEMM_RI 8
#define MAYA_SYCL_GEMM_RJ 4
#define MAYA_SYCL_GEMM_SG 16
#define MAYA_SYCL_GEMM_GI 16
#define MAYA_SYCL_GEMM_GJ 16
#endif

struct MayaSyclBlas {
    cudaStream_t s = nullptr;
};
using cublasHandle_t = MayaSyclBlas*;
using cublasStatus_t = int;
constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;
constexpr cublasStatus_t CUBLAS_STATUS_NOT_SUPPORTED = 15;
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cudaDataType { CUDA_R_16F = 2, CUDA_R_32F = 0, CUDA_R_16BF = 14 };
enum cublasComputeType_t { CUBLAS_COMPUTE_32F = 68, CUBLAS_COMPUTE_32F_PEDANTIC = 69, CUBLAS_COMPUTE_32F_FAST_TF32 = 77 };
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT = -1 };
enum cublasMath_t { CUBLAS_DEFAULT_MATH = 0, CUBLAS_PEDANTIC_MATH = 1 };

inline cublasStatus_t cublasCreate(cublasHandle_t* h) {
    *h = new MayaSyclBlas{};
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasDestroy(cublasHandle_t h) {
    delete h;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetStream(cublasHandle_t h, cudaStream_t s) {
    h->s = s;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetMathMode(cublasHandle_t, cublasMath_t) { return CUBLAS_STATUS_SUCCESS; }

namespace maya::sycl_compat {

// an element of a matrix of one of the three input types, as FP32
__forceinline__ float blas_at(const void* p, int type, size_t i) {
    if (type == CUDA_R_32F) return ((const float*) p)[i];
    const uint16_t u = ((const uint16_t*) p)[i];
    if (type == CUDA_R_16F) return (float) __builtin_bit_cast(_Float16, u);
    return __builtin_bit_cast(float, (uint32_t) u << 16);   // (BF16: an FP32's top half)
}

inline void blas_prof(const char* what, sycl::queue& q, double t0, bool at, int m, int n, int k, int batch, int a_type,
                      int b_type) {
    Prof& P = prof();
    const double t1 = Prof::now();
    if (P.mode >= 2) q.wait();
    char nm[112];
    if (P.mode >= 3)   // (3: a line a shape)
        std::snprintf(nm, sizeof nm, "(blas) %s %s m %d n %d k %d batch %d types %d %d", what, at ? "T" : "N", m,
                      n > 16 ? (n + 63) / 64 * 64 : n, k, batch, a_type, b_type);
    P.add(P.mode >= 3 ? nm : what, t1 - t0, Prof::now() - t1,
          (unsigned long long) batch * (unsigned long long) m * (unsigned long long) n * (unsigned long long) k);
}

// The plain form, every shape and type: a thread an element of the result, its terms summed in FP32 in the order of
// the inner index.
inline void gemm_plain(sycl::queue& q, bool at, size_t M, size_t N, size_t K, float alpha, const void* A, int a_type,
                       size_t la, size_t a_stride, const void* B, int b_type, size_t lb, size_t b_stride, float beta,
                       float* C, size_t lc, size_t c_stride, size_t batch) {
    q.parallel_for(sycl::range<3>(batch, N, M), [=](sycl::id<3> id) {
        const size_t b = id[0], j = id[1], i = id[2];
        const size_t a0 = b * a_stride, b0 = b * b_stride + j * lb;
        float acc = 0.0f;
        if (at)
            for (size_t l = 0; l < K; ++l) acc += blas_at(A, a_type, a0 + i * la + l) * blas_at(B, b_type, b0 + l);
        else
            for (size_t l = 0; l < K; ++l) acc += blas_at(A, a_type, a0 + l * la + i) * blas_at(B, b_type, b0 + l);
        float* c = C + b * c_stride + j * lc + i;
        *c = beta == 0.0f ? alpha * acc : alpha * acc + beta * *c;
    });
}

// a term added to an element's running sum: a multiply and an add (FU false - the plain form's bits), or the two fused
// into one operation with one rounding (FU true - the default for the wide products; an Arc B580 does about
// 1.5 times as many of these a second as of the pair)
template <bool FU>
__forceinline__ float blas_term(float acc, float a, float x) {
    if (FU) return sycl::fma(a, x, acc);
    return acc + a * x;
}

// four neighbouring elements (FP16 or BF16 at any address: one 64-bit read; FP32: one 16-byte read), as FP32
template <int TYPE>
__forceinline__ void blas_take4(const void* p, float* v) {
    if (TYPE == CUDA_R_32F) {
        __builtin_memcpy(v, p, 16);
        return;
    }
    uint64_t w;
    __builtin_memcpy(&w, p, 8);
    for (int t = 0; t < 4; ++t) {
        const uint16_t u = (uint16_t) (w >> (16 * t));
        v[t] = TYPE == CUDA_R_16F ? (float) __builtin_bit_cast(_Float16, u)
                                  : __builtin_bit_cast(float, (uint32_t) u << 16);
    }
}

// The prompt's products, A and B of one type (FP16, BF16 or FP32).  The plain form reads and converts both numbers
// of every term again for every element of C; an Intel GPU pays for a read far more than for the arithmetic.  Here a
// thread owns a patch of RI x RJ elements of C and walks K once for all of them, four terms a step, the RI * RJ sums
// in registers:
//   AT (op(A) = the transpose: C [i][j] = row i of the weights . column j of the activations, two runs of K
//      neighbours) - each of the RI + RJ runs is read four numbers at a time and converted once;
//   not AT (C [i][j] = the sum over l of A [l][i] B [j][l]: the attention's values gathered by its weights, the
//      low-rank pairs) - a step reads the patch's RI neighbours in each of four rows of A, and four numbers of each
//      of its RJ columns of B.
// Every element's terms are still added one by one in the order of the inner index, a multiply and an add each -
// the plain form's bits.  A patch across the edge of C repeats the last row / column and stores only what exists.
template <int TYPE, bool AT, int RI, int RJ, int SG>
inline void gemm_patch(sycl::queue& q, size_t M, size_t N, size_t K, float alpha, const void* Av, size_t la,
                       size_t a_stride, const void* Bv, size_t lb, size_t b_stride, float beta, float* C, size_t lc,
                       size_t c_stride, size_t batch, size_t group_i, size_t group_j) {
    static_assert(AT || RI % 4 == 0, "a patch's rows of A itself are read four at a time");
    using E = typename std::conditional<TYPE == CUDA_R_32F, float, uint16_t>::type;
    const E* A = (const E*) Av;
    const E* B = (const E*) Bv;
    const size_t ni = (M + RI - 1) / RI, nj = (N + RJ - 1) / RJ;
    const sycl::nd_range<3> r({batch, (nj + group_j - 1) / group_j * group_j, (ni + group_i - 1) / group_i * group_i},
                              {1, group_j, group_i});
    q.parallel_for(r, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(SG)]] {
        const size_t b = it.get_global_id(0), tj = it.get_global_id(1), ti = it.get_global_id(2);
        if (ti >= ni || tj >= nj) return;
        const E* x[RJ];
        for (int j = 0; j < RJ; ++j) x[j] = B + b * b_stride + (tj * RJ + j < N ? tj * RJ + j : N - 1) * lb;
        float acc[RI][RJ];
        for (int i = 0; i < RI; ++i)
            for (int j = 0; j < RJ; ++j) acc[i][j] = 0.0f;
        size_t k = 0;
        if (AT) {
            const E* a[RI];
            for (int i = 0; i < RI; ++i) a[i] = A + b * a_stride + (ti * RI + i < M ? ti * RI + i : M - 1) * la;
            for (; k + 4 <= K; k += 4) {
                float av[RI][4], xv[RJ][4];
                for (int i = 0; i < RI; ++i) blas_take4<TYPE>(a[i] + k, av[i]);
                for (int j = 0; j < RJ; ++j) blas_take4<TYPE>(x[j] + k, xv[j]);
                for (int t = 0; t < 4; ++t)
                    for (int i = 0; i < RI; ++i)
                        for (int j = 0; j < RJ; ++j) acc[i][j] += av[i][t] * xv[j][t];
            }
            for (; k < K; ++k)
                for (int i = 0; i < RI; ++i)
                    for (int j = 0; j < RJ; ++j) acc[i][j] += blas_at(a[i], TYPE, k) * blas_at(x[j], TYPE, k);
        } else {
            const E* a0 = A + b * a_stride;
            const size_t i0 = ti * RI;
            const bool whole = i0 + RI <= M;   // (the patch's RI neighbours all exist: read in fours)
            size_t ix[RI];
            for (int i = 0; i < RI; ++i) ix[i] = i0 + i < M ? i0 + i : M - 1;
            for (; k + 4 <= K; k += 4) {
                float av[4][RI], xv[RJ][4];
                for (int t = 0; t < 4; ++t) {
                    const E* row = a0 + (k + t) * la;
                    if (whole)
                        for (int i = 0; i < RI; i += 4) blas_take4<TYPE>(row + i0 + i, av[t] + i);
                    else
                        for (int i = 0; i < RI; ++i) av[t][i] = blas_at(row, TYPE, ix[i]);
                }
                for (int j = 0; j < RJ; ++j) blas_take4<TYPE>(x[j] + k, xv[j]);
                for (int t = 0; t < 4; ++t)
                    for (int i = 0; i < RI; ++i)
                        for (int j = 0; j < RJ; ++j) acc[i][j] += av[t][i] * xv[j][t];
            }
            for (; k < K; ++k)
                for (int i = 0; i < RI; ++i)
                    for (int j = 0; j < RJ; ++j)
                        acc[i][j] += blas_at(a0 + k * la, TYPE, ix[i]) * blas_at(x[j], TYPE, k);
        }
        for (int i = 0; i < RI; ++i)
            for (int j = 0; j < RJ; ++j) {
                if (ti * RI + i >= M || tj * RJ + j >= N) continue;
                float* c = C + b * c_stride + (tj * RJ + j) * lc + ti * RI + i;
                *c = beta == 0.0f ? alpha * acc[i][j] : alpha * acc[i][j] + beta * *c;
            }
    });
}

// The products of many columns (a prompt chunk's tokens).  The patch kernel above gives every lane its own columns of
// B and its own rows of A: each of a step's reads is 16 lanes at 16 far places, and on an Intel GPU those reads, not
// the arithmetic, set the pace (an Arc B580 adds terms from registers about 3 times as fast as the wide patch does).
// Here a work-group is ONE sub-group of 16 lanes, and it shares its RJ columns of B: their numbers depend on the
// group's index alone, so a step reads them once for the 16 lanes.  A lane owns RI rows of the result:
//   AT (the transpose: row r of the weights is a run of K neighbours) - lane l the rows (16 g + l) RI + i;
//   not AT (A [l][i]: the rows are neighbours in memory) - lane l the rows 16 RI g + 16 i + l, so the 16 lanes of a
//      read are 16 neighbours.
// A step takes KS values of the inner index; an element's terms are added one by one in that index's order, a
// multiply and an add each - the plain form's bits.  Rows and columns past the edge repeat the last one and are not
// stored.
template <int TYPE, bool AT, int RI, int RJ, int KS, bool FU = false>
inline void gemm_rows(sycl::queue& q, size_t M, size_t N, size_t K, float alpha, const void* Av, size_t la,
                      size_t a_stride, const void* Bv, size_t lb, size_t b_stride, float beta, float* C, size_t lc,
                      size_t c_stride, size_t batch) {
    const size_t nj = (N + RJ - 1) / RJ, ng = (M + 16 * RI - 1) / (16 * RI);
    const sycl::nd_range<3> r({batch, nj, ng * 16}, {1, 1, 16});
    q.parallel_for(r, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t b = it.get_group(0), tj = it.get_group(1), g = it.get_group(2), l = it.get_local_id(2);
        size_t row[RI], rc[RI];
        for (int i = 0; i < RI; ++i) {
            row[i] = AT ? (g * 16 + l) * RI + i : g * 16 * RI + 16 * i + l;
            rc[i] = row[i] < M ? row[i] : M - 1;
        }
        const void* a0 = (const char*) Av + b * a_stride * (TYPE == CUDA_R_32F ? 4 : 2);
        const void* b0 = (const char*) Bv + b * b_stride * (TYPE == CUDA_R_32F ? 4 : 2);
        size_t xo[RJ];
        for (int j = 0; j < RJ; ++j) xo[j] = (tj * RJ + j < N ? tj * RJ + j : N - 1) * lb;
        float acc[RI][RJ];
        for (int i = 0; i < RI; ++i)
            for (int j = 0; j < RJ; ++j) acc[i][j] = 0.0f;
        size_t k = 0;
        for (; k + KS <= K; k += KS) {
            float av[RI][KS], xv[RJ][KS];
            for (int t = 0; t < KS; ++t)
                for (int i = 0; i < RI; ++i)
                    av[i][t] = AT ? blas_at(a0, TYPE, rc[i] * la + k + t) : blas_at(a0, TYPE, (k + t) * la + rc[i]);
            for (int j = 0; j < RJ; ++j)
                for (int t = 0; t < KS; ++t) xv[j][t] = blas_at(b0, TYPE, xo[j] + k + t);
            for (int t = 0; t < KS; ++t)
                for (int i = 0; i < RI; ++i)
                    for (int j = 0; j < RJ; ++j) acc[i][j] = blas_term<FU>(acc[i][j], av[i][t], xv[j][t]);
        }
        for (; k < K; ++k)
            for (int i = 0; i < RI; ++i) {
                const float a = AT ? blas_at(a0, TYPE, rc[i] * la + k) : blas_at(a0, TYPE, k * la + rc[i]);
                for (int j = 0; j < RJ; ++j) acc[i][j] = blas_term<FU>(acc[i][j], a, blas_at(b0, TYPE, xo[j] + k));
            }
        for (int i = 0; i < RI; ++i)
            for (int j = 0; j < RJ; ++j) {
                if (row[i] >= M || tj * RJ + j >= N) continue;
                float* c = C + b * c_stride + (tj * RJ + j) * lc + row[i];
                *c = beta == 0.0f ? alpha * acc[i][j] : alpha * acc[i][j] + beta * *c;
            }
    });
}

// The transpose's products with the READS AS NEIGHBOURS (same sums again).  In gemm_rows a lane's rows of the weights
// are K numbers apart: the 16 lanes of a read hit 16 far places.  Here the columns of B - a prompt chunk's
// activations, small beside the weights - are first copied the other way round (Bt [l][j], a scratch of this queue), a
// lane owns RJ columns j = 16 RJ g + 16 j' + l, so the 16 lanes of a read are 16 neighbours of one row of Bt, and the
// sub-group shares its RI rows of the weights (read once for the 16 lanes).  An element is still its terms added one
// by one in the order of the inner index.
struct GemmScratch {
    sycl::queue* q = nullptr;
    void* p = nullptr;
    size_t bytes = 0;
};
inline void* gemm_scratch(sycl::queue& q, size_t bytes) {
    static GemmScratch tab[4];   // (a scratch a queue; a fifth queue takes the first one's place)
    GemmScratch* S = &tab[0];
    for (GemmScratch& t : tab)
        if (t.q == &q || !t.q) {
            S = &t;
            break;
        }
    if (S->q != &q || S->bytes < bytes) {
        if (S->p) S->q->wait(), sycl::free(S->p, *S->q);   // (kernels that read the old one have ended)
        S->p = sycl::malloc_device(bytes, q);
        S->q = &q, S->bytes = S->p ? bytes : 0;
    }
    return S->p;
}
template <int TYPE, int RI, int RJ, int KS, bool FU = false>
inline bool gemm_cols(sycl::queue& q, size_t M, size_t N, size_t K, float alpha, const void* Av, size_t la,
                      const void* Bv, size_t lb, float beta, float* C, size_t lc) {
    using E = typename std::conditional<TYPE == CUDA_R_32F, float, uint16_t>::type;
    const size_t ni = (M + RI - 1) / RI, ng = (N + 16 * RJ - 1) / (16 * RJ), Np = ng * 16 * RJ;
    E* Bt = (E*) gemm_scratch(q, K * Np * sizeof(E));
    if (!Bt) return false;
    const E* B = (const E*) Bv;
    q.parallel_for(sycl::range<2>(K, Np), [=](sycl::id<2> id) {
        Bt[id[0] * Np + id[1]] = B[(id[1] < N ? id[1] : N - 1) * lb + id[0]];
    });
    const sycl::nd_range<2> r({ni, ng * 16}, {1, 16});
    q.parallel_for(r, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t ti = it.get_group(0), g = it.get_group(1), l = it.get_local_id(1);
        const size_t c0 = g * 16 * RJ + l;
        size_t ao[RI];
        for (int i = 0; i < RI; ++i) ao[i] = (ti * RI + i < M ? ti * RI + i : M - 1) * la;
        float acc[RI][RJ];
        for (int i = 0; i < RI; ++i)
            for (int j = 0; j < RJ; ++j) acc[i][j] = 0.0f;
        size_t k = 0;
        for (; k + KS <= K; k += KS) {
            float av[RI][KS], xv[RJ][KS];
            for (int i = 0; i < RI; ++i)
                for (int t = 0; t < KS; ++t) av[i][t] = blas_at(Av, TYPE, ao[i] + k + t);
            for (int t = 0; t < KS; ++t)
                for (int j = 0; j < RJ; ++j) xv[j][t] = blas_at(Bt, TYPE, (k + t) * Np + c0 + 16 * j);
            for (int t = 0; t < KS; ++t)
                for (int i = 0; i < RI; ++i)
                    for (int j = 0; j < RJ; ++j) acc[i][j] = blas_term<FU>(acc[i][j], av[i][t], xv[j][t]);
        }
        for (; k < K; ++k)
            for (int j = 0; j < RJ; ++j) {
                const float x = blas_at(Bt, TYPE, k * Np + c0 + 16 * j);
                for (int i = 0; i < RI; ++i) acc[i][j] = blas_term<FU>(acc[i][j], blas_at(Av, TYPE, ao[i] + k), x);
            }
        for (int i = 0; i < RI; ++i)
            for (int j = 0; j < RJ; ++j) {
                if (ti * RI + i >= M || c0 + 16 * j >= N) continue;
                float* c = C + (c0 + 16 * j) * lc + ti * RI + i;
                *c = beta == 0.0f ? alpha * acc[i][j] : alpha * acc[i][j] + beta * *c;
            }
    });
    return true;
}

// An opt-in form with ANOTHER ORDER of the sum (MAYA_SYCL_GEMM=lanes; not the plain form's bits): a sub-group of 16
// owns a patch of RI x RJ elements and its lanes split the inner index - lane l the terms l, l + 16, l + 32 .. - so
// every read is 16 neighbours of a row of the weights or of a column of the activations; an element is its 16 lanes'
// sums added together at the end.  op(A) = the transpose, FP16 / BF16.
template <int TYPE, int RI, int RJ>
inline void gemm_lanes(sycl::queue& q, size_t M, size_t N, size_t K, float alpha, const void* Av, size_t la,
                       const void* Bv, size_t lb, float beta, float* C, size_t lc) {
    const size_t ni = (M + RI - 1) / RI, nj = (N + RJ - 1) / RJ;
    const sycl::nd_range<2> r({nj, ni * 16}, {1, 16});
    q.parallel_for(r, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t tj = it.get_group(0), ti = it.get_group(1), l = it.get_local_id(1);
        size_t ao[RI], xo[RJ];
        for (int i = 0; i < RI; ++i) ao[i] = (ti * RI + i < M ? ti * RI + i : M - 1) * la;
        for (int j = 0; j < RJ; ++j) xo[j] = (tj * RJ + j < N ? tj * RJ + j : N - 1) * lb;
        float acc[RI][RJ];
        for (int i = 0; i < RI; ++i)
            for (int j = 0; j < RJ; ++j) acc[i][j] = 0.0f;
        for (size_t k = l; k < K; k += 16) {
            float av[RI], xv[RJ];
            for (int i = 0; i < RI; ++i) av[i] = blas_at(Av, TYPE, ao[i] + k);
            for (int j = 0; j < RJ; ++j) xv[j] = blas_at(Bv, TYPE, xo[j] + k);
            for (int i = 0; i < RI; ++i)
                for (int j = 0; j < RJ; ++j) acc[i][j] += av[i] * xv[j];
        }
        const auto sg = it.get_sub_group();
        for (int i = 0; i < RI; ++i)
            for (int j = 0; j < RJ; ++j) {
                const float sum = sycl::reduce_over_group(sg, acc[i][j], sycl::plus<float>());
                if (l != 0 || ti * RI + i >= M || tj * RJ + j >= N) continue;
                float* c = C + (tj * RJ + j) * lc + ti * RI + i;
                *c = beta == 0.0f ? alpha * sum : alpha * sum + beta * *c;
            }
    });
}

#ifdef MAYA_SYCL_ONEMKL
// MAYA_SYCL_GEMM=mkl (the default where oneMKL is found): a product of FP16 (or FP32) matrices by oneMKL's gemm.  On an Arc B580 its FP16
// products run on the card's matrix engines - more than ten times the terms a second of the kernels above -
// in an order of its own: NOT the plain form's bits.  false: not taken (oneMKL refused it) - the caller's own kernel.
inline bool gemm_mkl(sycl::queue& q, bool at, size_t M, size_t N, size_t K, float alpha, const void* A, int type,
                     size_t la, size_t a_stride, const void* B, size_t lb, size_t b_stride, float beta, void* Cv,
                     int c_type, size_t lc, size_t c_stride, size_t batch) {
    namespace blas = oneapi::mkl::blas::column_major;
    const auto ta = at ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    const auto tb = oneapi::mkl::transpose::nontrans;
    const std::int64_t m = (std::int64_t) M, n = (std::int64_t) N, k = (std::int64_t) K, lda = (std::int64_t) la,
                       ldb = (std::int64_t) lb, ldc = (std::int64_t) lc;
    // (a strided batch whose results lie interleaved - the attention's values gathered for the heads of a K / V
    //  group, a head's rows between the others' - is refused by oneMKL's gemm_batch: one product a matrix then,
    //  where a matrix is big enough to pay for oneMKL's call, about 30 us of the host's time; a short prompt's
    //  stay with the caller's own kernel, one launch for the batch)
    const bool apart = batch == 1 || c_stride >= lc * N;
    if (!apart && M * N * K < ((size_t) 1 << 25)) return false;
    try {
        if (type == CUDA_R_16F && c_type == CUDA_R_16F) {
            const sycl::half* a = (const sycl::half*) A;
            const sycl::half* b = (const sycl::half*) B;
            sycl::half* ch = (sycl::half*) Cv;
            const sycl::half ah = (sycl::half) alpha, bh = (sycl::half) beta;
            if (batch == 1) blas::gemm(q, ta, tb, m, n, k, ah, a, lda, b, ldb, bh, ch, ldc);
            else if (apart)
                blas::gemm_batch(q, ta, tb, m, n, k, ah, a, lda, (std::int64_t) a_stride, b, ldb,
                                 (std::int64_t) b_stride, bh, ch, ldc, (std::int64_t) c_stride, (std::int64_t) batch);
            else
                for (size_t i = 0; i < batch; ++i)
                    blas::gemm(q, ta, tb, m, n, k, ah, a + i * a_stride, lda, b + i * b_stride, ldb, bh,
                               ch + i * c_stride, ldc);
        } else if (type == CUDA_R_16F && c_type == CUDA_R_32F) {
            const sycl::half* a = (const sycl::half*) A;
            const sycl::half* b = (const sycl::half*) B;
            float* C = (float*) Cv;
            if (batch == 1) blas::gemm(q, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, C, ldc);
            else if (apart)
                blas::gemm_batch(q, ta, tb, m, n, k, alpha, a, lda, (std::int64_t) a_stride, b, ldb,
                                 (std::int64_t) b_stride, beta, C, ldc, (std::int64_t) c_stride, (std::int64_t) batch);
            else
                for (size_t i = 0; i < batch; ++i)
                    blas::gemm(q, ta, tb, m, n, k, alpha, a + i * a_stride, lda, b + i * b_stride, ldb, beta,
                               C + i * c_stride, ldc);
        } else if (type == CUDA_R_32F && c_type == CUDA_R_32F) {
            const float* a = (const float*) A;
            const float* b = (const float*) B;
            float* C = (float*) Cv;
            if (batch == 1) blas::gemm(q, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, C, ldc);
            else if (apart)
                blas::gemm_batch(q, ta, tb, m, n, k, alpha, a, lda, (std::int64_t) a_stride, b, ldb,
                                 (std::int64_t) b_stride, beta, C, ldc, (std::int64_t) c_stride, (std::int64_t) batch);
            else
                for (size_t i = 0; i < batch; ++i)
                    blas::gemm(q, ta, tb, m, n, k, alpha, a + i * a_stride, lda, b + i * b_stride, ldb, beta,
                               C + i * c_stride, ldc);
        } else {
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}
#elif defined(MAYA_SYCL_ONEMKL_SHIM)
// Linux: the same product through the library beside the engine (src/platform/sycl_onemkl_shim.cpp: the function
// above compiled with oneMKL); false until onemkl_load() found it.
using onemkl_gemm_fn = bool (*)(void*, bool, size_t, size_t, size_t, float, const void*, int, size_t, size_t,
                                const void*, size_t, size_t, float, void*, int, size_t, size_t, size_t);
inline onemkl_gemm_fn& onemkl_fn() {
    static onemkl_gemm_fn f = nullptr;
    return f;
}
inline bool gemm_mkl(sycl::queue& q, bool at, size_t M, size_t N, size_t K, float alpha, const void* A, int type,
                     size_t la, size_t a_stride, const void* B, size_t lb, size_t b_stride, float beta, void* C,
                     int c_type, size_t lc, size_t c_stride, size_t batch) {
    const onemkl_gemm_fn f = onemkl_fn();
    return f && f(&q, at, M, N, K, alpha, A, type, la, a_stride, B, lb, b_stride, beta, C, c_type, lc, c_stride, batch);
}
#endif

// MAYA_SYCL_GEMM=plain: every product by the plain form (tests: the two forms give the same bits); =t16: the wide
// patch for the transposed FP16 / BF16 products whatever their shape, the others plain; =patch: a patch a lane for
// every shape, the forms before the shared columns (A/B); =rows: the shared columns without the copy of the
// activations the other way round (A/B); =lanes: the experts' products with the lanes along the inner
// index - faster, another order of the sums (opt-in); =exact: every product with the plain form's bits (the
// default fuses a term into its sum for the experts' and projections' products of more than 16 columns: one rounding
// a term instead of two, the order of the inner index kept - on an Arc B580 a third faster, and the same generated
// tokens on the nine test prompts; =fused names it); =wide: =exact with 8 x 6 patches for 512 columns or more
// (A/B); =mkl: FP16 and FP32 products by oneMKL (an order of its own) - the default where its libraries are found
// The PRODUCT PATH of a run.  Where oneMKL's libraries are there, FP16 and FP32 products go to oneMKL (the card's
// matrix engines; =mkl names it); where they are not - a build without oneMKL, or its DLLs not on this PC - the
// compat layer's own kernels in their fused form (=fused names it), with no setting to change.  =exact and the
// A/B names above stay selectable.  product_path().line is the one line a start logs.
struct ProductPath {
    int forms = 6;
    std::string line;
};

#if defined(MAYA_SYCL_ONEMKL) && defined(MAYA_SYCL_ONEMKL_DLL)
// Windows: oneMKL's DLL is linked delay-loaded (CMake), so the engine starts without it.  It is looked for before
// the first product: in a folder `mkl` beside the engine, then by name (beside the engine, on PATH), then in
// MKLROOT's bin, then in the folder the build found it in - a folder put on this process's PATH first, for the
// DLLs it loads in turn.  where: the file taken, or the places looked in.
inline bool onemkl_load(std::string& where) {
    const char* dll = MAYA_SYCL_ONEMKL_DLL;
    const auto path_of = [](HMODULE h) {
        char b[1024];
        const DWORD n = GetModuleFileNameA(h, b, sizeof b);
        return std::string(b, n < sizeof b ? n : 0);
    };
    const auto from = [&](std::string d) {
        for (char& ch : d)
            if (ch == '/') ch = '\\';
        const std::string f = d + "\\" + dll;
        if (GetFileAttributesA(f.c_str()) == INVALID_FILE_ATTRIBUTES) return false;
        const char* path = std::getenv("PATH");
        const std::string old = path ? path : "";
        _putenv_s("PATH", (d + ";" + old).c_str());
        if (HMODULE h = LoadLibraryA(f.c_str())) {
            where = path_of(h);
            return true;
        }
        _putenv_s("PATH", old.c_str());
        return false;
    };
    std::string exe = path_of(nullptr);
    const size_t cut = exe.find_last_of("/\\");
    exe = cut == std::string::npos ? std::string(".") : exe.substr(0, cut);
    if (from(exe + "/mkl")) return true;
    if (HMODULE h = LoadLibraryA(dll)) {
        where = path_of(h);
        return true;
    }
    if (const char* r = std::getenv("MKLROOT"))
        if (*r && from(std::string(r) + "/bin")) return true;
    if (from(MAYA_SYCL_ONEMKL_BIN)) return true;
    where = std::string(dll) + " not in the engine's mkl folder, beside the engine, on PATH or in MKLROOT";
    return false;
}
#elif defined(MAYA_SYCL_ONEMKL)
inline bool onemkl_load(std::string& where) {   // (oneMKL linked in: the library beside the Linux engine itself)
    where = "linked";
    return true;
}
#elif defined(MAYA_SYCL_ONEMKL_SHIM)
// Linux: the engine starts without oneMKL.  Before the first product oneMKL's libraries (MAYA_SYCL_ONEMKL_SO, in
// the order they need each other) are looked for in a folder `mkl` beside the engine, then where the loader looks
// by itself (LD_LIBRARY_PATH, the system's library folders), then in MKLROOT's lib, then in the folder the build
// found them in; with them loaded, the library beside the engine is loaded and its one function taken.  where: the
// file taken, or the places looked in.
inline bool onemkl_load(std::string& where) {
    std::vector<std::string> names;
    {
        const std::string all = MAYA_SYCL_ONEMKL_SO;
        for (size_t a = 0; a < all.size();) {
            size_t b = all.find(':', a);
            if (b == std::string::npos) b = all.size();
            if (b > a) names.push_back(all.substr(a, b - a));
            a = b + 1;
        }
    }
    if (names.empty()) {
        where = "this build has no oneMKL";
        return false;
    }
    const std::string last = names.back();   // (libmkl_sycl_blas.so.<n>: the one the others are loaded for)
    std::string exe;
    {
        char b[4096];
        const ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1);
        exe.assign(b, n > 0 ? (size_t) n : 0);
        const size_t cut = exe.find_last_of('/');
        exe = cut == std::string::npos ? std::string(".") : exe.substr(0, cut);
    }
    const std::string shim = exe + "/" + MAYA_SYCL_ONEMKL_SHIM;
    if (access(shim.c_str(), R_OK) != 0) {
        where = std::string(MAYA_SYCL_ONEMKL_SHIM) + " not beside the engine";
        return false;
    }
    struct Seen {
        const std::string* name;
        std::string path;
    };
    const auto take = [&]() {   // (loads when oneMKL's libraries are loaded already or the loader finds them)
        void* h = dlopen(shim.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) return false;
        void* f = dlsym(h, "maya_onemkl_gemm");
        if (!f) return false;
        onemkl_fn() = (onemkl_gemm_fn) f;
        Seen seen{&last, last};
        dl_iterate_phdr(
            [](struct dl_phdr_info* i, size_t, void* d) {
                Seen* s = (Seen*) d;
                if (i->dlpi_name && std::string(i->dlpi_name).find(*s->name) != std::string::npos) {
                    s->path = i->dlpi_name;
                    return 1;
                }
                return 0;
            },
            &seen);
        where = seen.path;
        return true;
    };
    const auto from = [&](const std::string& d) {
        if (access((d + "/" + last).c_str(), R_OK) != 0) return false;
        // (lazy and global: oneMKL's libraries name no one another and each has symbols the others define)
        for (const std::string& n : names)
            if (!dlopen((d + "/" + n).c_str(), RTLD_LAZY | RTLD_GLOBAL)) return false;
        return take();
    };
    if (from(exe + "/mkl")) return true;
    if (take()) return true;
    if (const char* r = std::getenv("MKLROOT"))
        if (*r && from(std::string(r) + "/lib")) return true;
    if (from(MAYA_SYCL_ONEMKL_LIB)) return true;
    where = last + " not in the engine's mkl folder, on the library path or in MKLROOT";
    return false;
}
#else
inline bool onemkl_load(std::string& where) {
    where = "this build has no oneMKL";
    return false;
}
#endif

// oneMKL's libraries, looked for once a process (the tests ask before they call gemm_mkl themselves)
inline bool onemkl_ready(std::string* where = nullptr) {
    static std::string w;
    static const bool ok = onemkl_load(w);
    if (where) *where = w;
    return ok;
}

inline const ProductPath& product_path() {
    static const ProductPath v = [] {
        const char* e = std::getenv("MAYA_SYCL_GEMM");
        const std::string m = e ? e : "";
        ProductPath p;
        const int named = m == "plain" ? 0 : m == "t16" ? 1 : m == "patch" ? 2 : m == "rows" ? 3 : m == "lanes" ? 4 :
                          m == "exact" ? 5 : m == "wide" ? 7 : m == "fused" ? 6 : -1;
        if (named >= 0) {
            p.forms = named;
            p.line = "product path: Maya's own kernels (MAYA_SYCL_GEMM=" + m + ")";
            return p;
        }
        std::string where;
        if (onemkl_ready(&where)) {
            p.forms = 8;
            p.line = "product path: oneMKL (" + where + ")";
        } else {
            p.forms = 6;
            p.line = "product path: Maya's own kernels - oneMKL not found (" + where + ")";
        }
        return p;
    }();
    return v;
}

inline int gemm_forms() { return product_path().forms; }

// The patch by the product's shape (the same sums whichever is taken; one prompt's own time under each on an Arc
// B580):
//   op(A) = the transpose, more than 16 columns - the wide patch above, RI x RJ;
//   few columns (a prompt's experts each take the few tokens routed to them: C is 2,304 rows by 1 to 16 columns,
//     thousands of launches a prompt) - the wide patch gives such a C a handful of threads, an EU in ten at work, and
//     repeats the last column up to RJ: 1 x 1 for up to 4 columns, 1 x 2 up to 8, 2 x 2 up to 16 (a fifth to a
//     third of the wide patch's time), a work-group a run of rows;
//   A itself - 4 x 4 (the wide patch takes 1.8 times as long there).
// narrow false: the wide patch for every shape (MAYA_SYCL_GEMM=t16).
template <int TYPE, bool AT>
inline void gemm_patch_run(sycl::queue& q, bool narrow, bool shared, size_t M, size_t N, size_t K, float alpha,
                           const void* A, size_t la, size_t a_stride, const void* B, size_t lb, size_t b_stride,
                           float beta, float* C, size_t lc, size_t c_stride, size_t batch) {
#define MAYA_GEMM_P(RI, RJ, GI, GJ)                                                                                    \
    gemm_patch<TYPE, AT, RI, RJ, MAYA_SYCL_GEMM_SG>(q, M, N, K, alpha, A, la, a_stride, B, lb, b_stride, beta, C, lc,  \
                                                    c_stride, batch, GI, GJ)
#define MAYA_GEMM_R(RI, RJ, KS)                                                                                        \
    gemm_rows<TYPE, AT, RI, RJ, KS>(q, M, N, K, alpha, A, la, a_stride, B, lb, b_stride, beta, C, lc, c_stride, batch)
    // the shared columns (same sums; own time on an Arc B580, FP16): the transpose with 17 to 511 columns - a
    // prompt's experts - 1.2 to 2.3 times the wide patch's terms a second (2,048 columns: the wide patch's
    // four-at-a-time reads still win); A itself - the attention's values gathered by its weights - about 4 times.
    // FP32 keeps the patches.
    const bool is16 = TYPE != CUDA_R_32F;
    if constexpr (AT) {
        if (shared && is16 && N > 16 && N < 512 && M >= 512) return MAYA_GEMM_R(2, 16, 8);
    } else {
        if (shared && is16 && N > 16 && M >= 64) return MAYA_GEMM_R(4, 8, 8);
    }
#undef MAYA_GEMM_R
    if constexpr (AT) {
        if (narrow && N <= 4) return MAYA_GEMM_P(1, 1, 256, 1);
        if (narrow && N <= 8) return MAYA_GEMM_P(1, 2, 256, 1);
        if (narrow && N <= 16) return MAYA_GEMM_P(2, 2, 256, 1);
    } else {
        if (narrow) return MAYA_GEMM_P(4, 4, MAYA_SYCL_GEMM_GI, MAYA_SYCL_GEMM_GJ);
    }
    MAYA_GEMM_P(MAYA_SYCL_GEMM_RI, MAYA_SYCL_GEMM_RJ, MAYA_SYCL_GEMM_GI, MAYA_SYCL_GEMM_GJ);
#undef MAYA_GEMM_P
}

// C [m][n] (column-major, ldc) = alpha op(A) B + beta C, `batch` of them `stride` elements apart in each matrix;
// op(A) = A [m][k] or the transpose of A [k][m]; B [k][n].  beta 0: C is not read.
inline cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                           float alpha, const void* A, int a_type, int lda, long long a_stride, const void* B,
                           int b_type, int ldb, long long b_stride, float beta, void* Cv, int c_type, int ldc,
                           long long c_stride, int batch) {
    if (tb != CUBLAS_OP_N || (c_type != CUDA_R_32F && c_type != CUDA_R_16F)) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (c_type == CUDA_R_16F && (a_type != CUDA_R_16F || b_type != CUDA_R_16F)) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (m <= 0 || n <= 0 || batch <= 0) return CUBLAS_STATUS_SUCCESS;
    const bool at = ta == CUBLAS_OP_T;
    const size_t M = (size_t) m, N = (size_t) n, K = (size_t) (k > 0 ? k : 0), la = (size_t) lda, lb = (size_t) ldb,
                 lc = (size_t) ldc;
    sycl::queue& q = queue_of(h->s);
    const double t0 = prof().mode ? Prof::now() : 0;
    const int forms = gemm_forms();
    const bool is16 = a_type == CUDA_R_16F || a_type == CUDA_R_16BF;
    const bool patches = a_type == b_type && K >= 4 &&
                         (forms >= 2 ? is16 || a_type == CUDA_R_32F : forms == 1 && at && is16);
#if defined(MAYA_SYCL_ONEMKL) || defined(MAYA_SYCL_ONEMKL_SHIM)
    if (forms == 8 && a_type == b_type && (a_type == CUDA_R_16F || a_type == CUDA_R_32F) && K > 0 &&
        gemm_mkl(q, at, M, N, K, alpha, A, a_type, la, (size_t) a_stride, B, lb, (size_t) b_stride, beta, Cv, c_type,
                 lc, (size_t) c_stride, (size_t) batch)) {
        if (prof().mode) blas_prof("gemm, oneMKL", q, t0, at, m, n, k, batch, a_type, b_type);
        return CUBLAS_STATUS_SUCCESS;
    }
#endif
    if (c_type == CUDA_R_16F) {
        sycl::half* ch = (sycl::half*) Cv;
        q.parallel_for(sycl::range<3>((size_t) batch, N, M), [=](sycl::id<3> id) {
            const size_t b = id[0], j = id[1], i = id[2];
            const size_t a0 = b * (size_t) a_stride, b0 = b * (size_t) b_stride + j * lb;
            float acc = 0.0f;
            if (at)
                for (size_t l = 0; l < K; ++l) acc += blas_at(A, a_type, a0 + i * la + l) * blas_at(B, b_type, b0 + l);
            else
                for (size_t l = 0; l < K; ++l) acc += blas_at(A, a_type, a0 + l * la + i) * blas_at(B, b_type, b0 + l);
            sycl::half* c = ch + b * (size_t) c_stride + j * lc + i;
            *c = (sycl::half) (beta == 0.0f ? alpha * acc : alpha * acc + beta * (float) *c);
        });
        if (prof().mode) blas_prof("gemm, f16 plain", q, t0, at, m, n, k, batch, a_type, b_type);
        return CUBLAS_STATUS_SUCCESS;
    }
    float* C = (float*) Cv;
#define MAYA_GEMM_GO(TYPE, AT)                                                                                         \
    gemm_patch_run<TYPE, AT>(q, forms >= 2, forms >= 3, M, N, K, alpha, A, la, (size_t) a_stride, B, lb,               \
                             (size_t) b_stride, beta, C, lc, (size_t) c_stride, (size_t) batch)
    // (the neighbour reads: 32 columns or more, a scratch of at most 64 MiB)
    const bool fused = forms == 6 || forms == 8;   // (8: what oneMKL does not take)
    const bool cols = forms >= 5 && at && is16 && a_type == b_type && batch == 1 && N >= 32 && M >= 64 && K >= 16 &&
                      K * (N + 64) * 2 <= ((size_t) 64 << 20);
    if (forms == 4 && at && is16 && a_type == b_type && batch == 1 && N >= 8 && M >= 512 && M <= 4096 && K >= 256) {
        if (a_type == CUDA_R_16F) gemm_lanes<CUDA_R_16F, 8, 8>(q, M, N, K, alpha, A, la, B, lb, beta, C, lc);
        else gemm_lanes<CUDA_R_16BF, 8, 8>(q, M, N, K, alpha, A, la, B, lb, beta, C, lc);
    } else if (fused && cols && N >= 128 &&
               (a_type == CUDA_R_16F
                    ? gemm_cols<CUDA_R_16F, 8, 4, 8, true>(q, M, N, K, alpha, A, la, B, lb, beta, C, lc)
                    : gemm_cols<CUDA_R_16BF, 8, 4, 8, true>(q, M, N, K, alpha, A, la, B, lb, beta, C, lc))) {
    } else if (fused && at && is16 && a_type == b_type && batch == 1 && N > 16 && M >= 512 && K >= 16) {
        // (fewer columns: a thread is as long as its walk along K whatever the patch, and the fused walk is shorter)
        if (a_type == CUDA_R_16F)
            gemm_rows<CUDA_R_16F, true, 2, 16, 8, true>(q, M, N, K, alpha, A, la, 0, B, lb, 0, beta, C, lc, 0, 1);
        else gemm_rows<CUDA_R_16BF, true, 2, 16, 8, true>(q, M, N, K, alpha, A, la, 0, B, lb, 0, beta, C, lc, 0, 1);
    } else if (forms == 7 && cols && N >= 512 &&
               (a_type == CUDA_R_16F
                    ? gemm_cols<CUDA_R_16F, 8, 6, 4>(q, M, N, K, alpha, A, la, B, lb, beta, C, lc)
                    : gemm_cols<CUDA_R_16BF, 8, 6, 4>(q, M, N, K, alpha, A, la, B, lb, beta, C, lc))) {
    } else if (cols && (a_type == CUDA_R_16F
                            ? gemm_cols<CUDA_R_16F, 8, 4, 8>(q, M, N, K, alpha, A, la, B, lb, beta, C, lc)
                            : gemm_cols<CUDA_R_16BF, 8, 4, 8>(q, M, N, K, alpha, A, la, B, lb, beta, C, lc))) {
    } else if (!patches)
        gemm_plain(q, at, M, N, K, alpha, A, a_type, la, (size_t) a_stride, B, b_type, lb, (size_t) b_stride, beta, C,
                   lc, (size_t) c_stride, (size_t) batch);
    else if (a_type == CUDA_R_16F)
        at ? MAYA_GEMM_GO(CUDA_R_16F, true) : MAYA_GEMM_GO(CUDA_R_16F, false);
    else if (a_type == CUDA_R_16BF)
        at ? MAYA_GEMM_GO(CUDA_R_16BF, true) : MAYA_GEMM_GO(CUDA_R_16BF, false);
    else
        at ? MAYA_GEMM_GO(CUDA_R_32F, true) : MAYA_GEMM_GO(CUDA_R_32F, false);
#undef MAYA_GEMM_GO
    if (prof().mode)
        blas_prof(!patches ? "gemm" : at && is16 ? "gemm, patches" : "gemm, patches (the other forms)", q, t0, at, m,
                  n, k, batch, a_type, b_type);
    return CUBLAS_STATUS_SUCCESS;
}

}  // namespace maya::sycl_compat

inline cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                                   const void* alpha, const void* A, cudaDataType a_type, int lda, const void* B,
                                   cudaDataType b_type, int ldb, const void* beta, void* C, cudaDataType c_type,
                                   int ldc, cublasComputeType_t, cublasGemmAlgo_t) {
    return maya::sycl_compat::gemm(h, ta, tb, m, n, k, *(const float*) alpha, A, a_type, lda, 0, B, b_type, ldb, 0,
                                   *(const float*) beta, C, c_type, ldc, 0, 1);
}
inline cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,
                                                 int n, int k, const void* alpha, const void* A, cudaDataType a_type,
                                                 int lda, long long a_stride, const void* B, cudaDataType b_type,
                                                 int ldb, long long b_stride, const void* beta, void* C,
                                                 cudaDataType c_type, int ldc, long long c_stride, int batch,
                                                 cublasComputeType_t, cublasGemmAlgo_t) {
    return maya::sycl_compat::gemm(h, ta, tb, m, n, k, *(const float*) alpha, A, a_type, lda, a_stride, B, b_type,
                                   ldb, b_stride, *(const float*) beta, C, c_type, ldc, c_stride, batch);
}
inline cublasStatus_t cublasSgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                                  const float* alpha, const float* A, int lda, const float* B, int ldb,
                                  const float* beta, float* C, int ldc) {
    return maya::sycl_compat::gemm(h, ta, tb, m, n, k, *alpha, A, CUDA_R_32F, lda, 0, B, CUDA_R_32F, ldb, 0, *beta, C,
                                   CUDA_R_32F, ldc, 0, 1);
}
// y = alpha op(A) x + beta y, A [m][n] column-major: a GEMM with one column (unit increments only)
inline cublasStatus_t cublasSgemv(cublasHandle_t h, cublasOperation_t ta, int m, int n, const float* alpha,
                                  const float* A, int lda, const float* x, int incx, const float* beta, float* y,
                                  int incy) {
    if (incx != 1 || incy != 1) return CUBLAS_STATUS_NOT_SUPPORTED;
    const bool t = ta == CUBLAS_OP_T;
    return maya::sycl_compat::gemm(h, ta, CUBLAS_OP_N, t ? n : m, 1, t ? m : n, *alpha, A, CUDA_R_32F, lda, 0, x,
                                   CUDA_R_32F, t ? m : n, 0, *beta, y, CUDA_R_32F, t ? n : m, 0, 1);
}
