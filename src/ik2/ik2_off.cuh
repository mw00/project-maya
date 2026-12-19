// src/ik2/ik2_off.cuh - maya-ik2's offload token path: a token's routed experts that the VRAM tier does not hold,
// fetched by the GPU itself from pinned host memory into a staging cache in VRAM, with no host step between the
// router and the experts (so a token stays one CUDA graph, as on the resident path).
//
// The resident path's expert kernels run unchanged on what this leaves in the routed slots' table (blob): a VRAM
// tier slot, or the staging slot a miss was copied into - the same bytes, so the same bits as with every expert
// resident.  The staging slots are a small cache of their own (tags on the device, a clock hand), so an expert a
// looped core's later pass (or the next token) picks again is not copied twice.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "maya/gpu_kernel.h"   // (MAYA_SHARED / MAYA_LAUNCH: a block's shared arrays and the launches)
#ifdef MAYA_USE_HIP
#include "ik2_kernels.cuh"
#endif

namespace ik2::k {

constexpr int kOffMaxK = 16;   // routed experts a token (Mini: 8)

/// A staging pool (one a slot size): n slots of sb bytes, a tag a slot (layer * E + expert, -1 free), the visit that
/// last used it (a slot of the running visit is never the victim), and the clock hand.  Device memory throughout.
struct OffStage {
    uint8_t* data = nullptr;
    size_t sb = 0;
    int n = 0;
    int* tag = nullptr;
    uint32_t* used = nullptr;
    int* hand = nullptr;
};

/// What one visit copies: the plan writes it, the copy reads it (device memory).
struct OffFetch {
    int n;
    int pad[3];
    const uint8_t* src[kOffMaxK];
    uint8_t* dst[kOffMaxK];
};

/// The offload's counters (device memory, read by the host between requests): a pick a token, by expert
/// (heat [n_layer * E]), and the visit counter and the totals - picks, tier hits, staging hits, copies.
struct OffCount {
    uint32_t seq;
    uint32_t pad;
    unsigned long long picks, tier, stage, fetched, bytes, cpu;
    unsigned long long ahead;   // (IK2_AHEAD: the look-ahead's copies)
};

// ---- the lane-parity mode (IK2_LANE): every expert in ik2_exact.h's arithmetic, so the CPU lane can take misses too

/// A visit's CPU work, written by the GPU into host memory mapped for it (the lane polls seq); x [C] at kLaneJobX.
struct LaneJob {
    uint32_t seq;
    uint32_t n;
    int layer;
    int pad;
    int slot[kOffMaxK], e[kOffMaxK];
    float sg[kOffMaxK], su[kOffMaxK];
};
constexpr size_t kLaneJobX = 512;   // (bytes: the job's x starts here)
/// The lane's answer, in mapped host memory (the GPU polls seq): y [n][C] raw down sums at kLaneDoneY.
struct LaneDone {
    uint32_t seq;
    uint32_t pad[15];
};
constexpr size_t kLaneDoneY = 64;
/// What the split weighs (device memory, the host's measured figures): microseconds an expert by format (0 NVFP4, 1
/// Q8_0) - on the CPU lane, copied over the bus, computed on the GPU - and the lane's round trip; force 1: every miss
/// fetched, 2: every miss on the CPU (tests)
struct LaneCost {
    float cpu[2], fetch[2], gpu[2], lat;
    int force;
};
/// The visit's CPU share on the device (the plan writes it, the wait reads it)
struct LaneState {
    uint32_t seq;
    int n;
    uint32_t err;
    int pad;
    int slot[kOffMaxK];
};

/// off_fetch_plan with the CPU lane beside the fetch: each miss not in staging fetched or given to the lane, the split
/// the one the costs (fmt: the layer's) say finishes first; the lane's picks get cls 1 (the GPU skips them), the
/// others cls 0.  x [C] (the experts' input), sg / su [K] (route_token's) go into the job.  One warp.
/// (split: lane parity on the split - a pick marked held elsewhere left to that GPU, cls 2)
void off_lane_plan(const uint8_t** blob, const int* top, int K, int key0, const uint8_t* host, size_t hstride,
                   OffStage st, OffFetch* fl, OffCount* cnt, uint32_t* heat, const LaneCost* cost, int fmt,
                   const float* x, int C, const float* sg, const float* su, int layer, LaneJob* job, LaneState* ls,
                   int* cls, cudaStream_t s, bool split = false);
/// h [K][F] = swiglu(gate . x sg, up . x su) for the slots of cls 0 (ik2_exact.h's sums; gate and up of type ty, up at
/// eb0 after gate)
void off_gate_up_x(const uint8_t* const* blob, const int* cls, int K, int ty, size_t eb0, const float* x, int C, int F,
                   const float* sg, const float* su, float gcap, float ucap, float* h, cudaStream_t s);
/// y [K][C] = down . h (raw sums) for the slots of cls 0 (down of type ty at off_down)
void off_down_x(const uint8_t* const* blob, const int* cls, int K, int ty, size_t off_down, const float* h, int C,
                int F, float* y, cudaStream_t s);
/// An EXL3 pack's expert for the exact kernels (ik2_exact_x3.h): each role's (0 gate, 1 up, 2 down) FP16 suh, FP16
/// svh and trellis at byte offsets from the expert's blob, and its K2 (2 K; mul1 codebook)
struct OffX3 {
    size_t suh[3], svh[3], tr[3];
    int k2[3];
};
/// off_gate_up_x for an EXL3 pack's experts: h [K][F] for the slots of cls 0 in ik2_exact_x3.h's sums
void off_gate_up_x3(const uint8_t* const* blob, const int* cls, int K, const OffX3& lay, const float* x, int C, int F,
                    const float* sg, const float* su, float gcap, float ucap, float* h, cudaStream_t s);
/// off_down_x for an EXL3 pack's experts: y [K][C] (raw sums) for the slots of cls 0
void off_down_x3(const uint8_t* const* blob, const int* cls, int K, const OffX3& lay, const float* h, int C, int F,
                 float* y, cudaStream_t s);
/// The lane's rows of this visit into y (none: nothing waited for); a lane silent for 20 s sets ls->err and goes on.
void off_lane_wait(LaneState* ls, const LaneDone* done, int C, float* y, cudaStream_t s);

/// The misses of one visit (blob[i] null: not in the tier) into staging: a slot holding the expert already (tag) is
/// reused, else the clock's next slot that the visit does not use is taken and the expert listed for the copy.
/// host: the layer's pinned experts as the device sees them (expert e at host + e * hstride), key0 = layer * E.
/// heat (null: not counted): heat[key0 + top[i]] += 1.  One launch of one warp.
void off_fetch_plan(const uint8_t** blob, const int* top, int K, int key0, const uint8_t* host, size_t hstride,
                    OffStage st, OffFetch* fl, OffCount* cnt, uint32_t* heat, cudaStream_t s);
/// off_fetch_plan on another GPU of the split, for its share of the misses (it fetches them over its own link): only
/// the picks whose block is `mark` (its table's marker for those experts) found in its staging or copied there, their
/// blob filled; the other picks left alone (its own experts' blocks, or null: not its).  No heat.  One warp.
void off_peer_plan(const uint8_t** blob, const int* top, int K, int key0, const uint8_t* host, size_t hstride,
                   OffStage st, OffFetch* fl, OffCount* cnt, const uint8_t* mark, cudaStream_t s);
/// The split's misses in parts (IK2_PART): each GPU of the split copies its share of a missing expert's rows - the
/// gate and up rows of its part of h, the down rows of its part of y - over its own link, so one miss takes every
/// link at once.  A part: three byte ranges (r = gate, up, down) from the expert's start in host memory (so) to its
/// staging slot (doff), n16 16-byte words each; the slot holds gate | up | down part rows back to back.
struct OffPart {
    size_t so[3], doff[3], n16[3];
};
/// Up to 8 GPUs' OffPart descriptors for reassembling a whole expert from VRAM parts (IK2_SPLIT_TP prefill).
struct OffParts {
    OffPart p[8];
};
/// off_peer_plan for parts: a pick whose block is `mark` found in staging (by key0 + its expert: a part's own tags)
/// or listed for its part's copy; pblob [K] its slot (null: not a part pick), its blob set to kHeldElsewhere (1) so
/// the whole experts' kernels leave it; pbytes: a part's bytes (the counters).  One warp.
/// guard (GPU 0: its part slots share the staging's bytes with the prompts' ring): the pool's whole staging tag 0 -
/// kPartGuard while no prompt wrote there since the last plan (a prompt's ring frees every tag of it); otherwise the
/// part slots' tags are cleared first and it is set again.  Null: no check (the other GPUs' part slots are theirs).
constexpr int kPartGuard = -2;
/// resident (IK2_SPLIT_TP): a pick whose block is this GPU's own part of the expert (a pointer, not a mark) is a part
/// pick as it is - pblob that block, blob kHeldElsewhere, nothing copied.
void off_part_plan(const uint8_t** blob, const int* top, int K, int key0, const uint8_t* host, size_t hstride,
                   OffStage st, OffFetch* fl, OffCount* cnt, const uint8_t* mark, const uint8_t** pblob,
                   size_t pbytes, cudaStream_t s, int* guard = nullptr, bool resident = false);
/// off_part_plan for a verify window's groups (group_route's blob / n / row [S][GM], top [S] the picks): a group whose
/// block is `mark` - the first cap of them in group order, the same groups on every GPU - found in staging or listed
/// for its part's copy (fl [n_fl] runs of kOffMaxK), its slot in pblob [g], its blob kHeldElsewhere; a mark group past
/// cap gets a null blob (GPU 0 fetches it whole into the window's staging, the other GPUs leave it); every other
/// group's pblob null.  cap <= st.n, cap <= n_fl kOffMaxK.  One warp.
/// resident: as off_part_plan's (a group of a resident part takes no slot, so cap does not count it).
void off_part_plan_win(const uint8_t** blob, const int* n, const int* row, int GM, const int* top, int S, int key0,
                       const uint8_t* host, size_t hstride, OffStage st, OffFetch* fl, int n_fl, OffCount* cnt,
                       const uint8_t* mark, const uint8_t** pblob, size_t pbytes, int cap, int* guard, cudaStream_t s,
                       bool resident = false);
/// The listed copies of a part (OffPart's ranges of each listed expert), host-mapped memory to VRAM; n_fl lists.
void off_fetch_copy_part(const OffFetch* fl, const OffPart& p, int blocks, cudaStream_t s, int n_fl = 1);
/// Every GPU's buffer of a part's step (peer pointers or host memory every GPU maps, read in place by the kernel);
/// o: part j's columns of a whole row, [o[j], o[j + 1]) - a part's buffer [rows][o[j + 1] - o[j]]
struct OffPtrs {
    const void* p[8];
    int o[9];
};
/// h [K][F] from every GPU's part [K][Fd_j] (src.p[j], j < nf): its columns src.o
void part_gather_h(const OffPtrs& src, int nf, int K, int F, uint16_t* h, cudaStream_t s);
/// y [K][C]: every row another GPU made (blob kHeldElsewhere) - a part pick's (hold[top[s]] == mark) from every
/// GPU's part of y [K][Cd_j] (src.p[j], its columns src.o), a whole one's (hold 1 + p, p < nf - 1) from peer p's rows
/// [K][C] (whole.p[p]); one kernel reading where they are - IK2_PART's take
void part_take_y(const OffPtrs& src, const OffPtrs& whole, int nf, int K, int C, const uint8_t* const* blob,
                 const int* top, const uint8_t* hold, int mark, float* y, cudaStream_t s);
/// part_gather_h for a verify window: the rows of its part groups' members (pblob [g] set, n / row [S][GM] as
/// group_route's) into h [S][F] from every GPU's part [S][Fd_j]
void part_gather_h_win(const OffPtrs& src, int nf, int S, int F, const uint8_t* const* pblob, const int* n,
                       const int* row, int GM, uint16_t* h, cudaStream_t s);
/// n16 16-byte words from src to dst (a part's rows out to the host memory every GPU maps: whole lines, not a row's
/// value at a time)
void part_push(const void* src, void* dst, size_t n16, cudaStream_t s);
/// Reassemble one whole expert into dst from nf GPUs' resident VRAM parts (src.p[d], parts.p[d]), 16 bytes at a time
/// (inverse of off_fetch_copy_part; used by IK2_SPLIT_TP prefill when peers are accessible).
void part_reassemble(const OffPtrs& src, const OffParts& parts, int nf, uint8_t* dst, int blocks, cudaStream_t s);
/// A verify window's groups (group_route's blob / n / tok / row [S][GM]) a pick at a time: pblob [r], ptok [r] for
/// each member's pick r - so the one-token expert kernels run the window's picks, each pick's row at its own index
void group_picks(const uint8_t* const* blob, const int* n, const int* tok, const int* row, int GM, int S,
                 const uint8_t** pblob, int* ptok, cudaStream_t s);
/// part_take_y for a verify window (GPU 0's groups): each member of a group marked kHeldElsewhere - in parts (hold of
/// its expert == mark): its row from every GPU's part of y [S][Cd_j] (columns src.o); held by peer p (hold 1 + p):
/// from its rows [S][C] (whole.p[p]) - one kernel reading where they are
void part_take_win(const OffPtrs& src, const OffPtrs& whole, int nf, int S, int C, const uint8_t* const* blob,
                   const int* n, const int* row, int GM, const int* top, const uint8_t* hold, int mark, float* y,
                   cudaStream_t s);
/// The look-ahead (IK2_AHEAD): the next visit's likely picks (pred [n], -1 skipped) whose table entry (tab: that
/// visit's layer's E blocks) is `mark` - the experts this GPU fetches - found in staging or copied there (fl, an
/// off_fetch_copy) under the next visit's number, at most cap of them, so that visit's plan finds them by tag.  Run
/// after this visit's plan in stream order and before the next one's; the visit counter is read only (cnt->ahead
/// counts the copies).  One warp.
void off_ahead_plan(const uint8_t* const* tab, const uint8_t* mark, const int* pred, int n, int key0,
                    const uint8_t* host, size_t hstride, OffStage st, OffFetch* fl, OffCount* cnt, int cap,
                    cudaStream_t s);
/// off_fetch_plan for a verify window (drafting on the offload path): the window's picks grouped by expert
/// (group_route's blob / n / row [S][GM], top [S] the picks) - a group the tier does not hold found in staging or
/// listed for one copy, its blob filled.  fl [n_fl]: the copies in runs of kOffMaxK (an off_fetch_copy each);
/// st.n >= S.  The experts' bytes are the tier's, so the window's kernels give the token path's results.
void off_fetch_plan_win(const uint8_t** blob, const int* n, const int* row, int GM, const int* top, int S, int key0,
                        const uint8_t* host, size_t hstride, OffStage st, OffFetch* fl, int n_fl, OffCount* cnt,
                        uint32_t* heat, cudaStream_t s);
/// The listed copies (an expert's `bytes` each, bytes % 16 == 0), host-mapped memory to VRAM, 16 bytes a thread at
/// a time; blocks: the grid.
void off_fetch_copy(const OffFetch* fl, size_t bytes, int blocks, cudaStream_t s);
#ifdef MAYA_USE_SYCL
/// Intel, the host's copies (IK2_HFETCH): after off_fetch_plan, a visit's picks in two lists - held [K] the picks whose
/// expert is in VRAM already (the fetched ones null: the experts' kernels skip them), got [K] the fetched ones alone -
/// and the plan's list where the host reads it (hl: host memory).  One thread.
void off_fetch_split(const uint8_t* const* blob, int K, const OffFetch* fl, const uint8_t** held, const uint8_t** got,
                     OffFetch* hl, cudaStream_t s);
#endif

#ifdef MAYA_USE_HIP
/// AMD coherent host-memory mailbox for multi-GPU split (e.g. XTX over USB4 + Gorgon Halo unified memory):
/// one dedicated slot per visit (n_slots = n_visit) with system-scope atomic gen handshakes, zero cross-device
/// hipStreamWaitEvent, and full static HIP graph capture on both GPUs.
struct HipMailLayout {
    size_t err = 0;         // header offset: uint32_t err word (128 B after gen at offset 0)
    size_t slots_off = 0;   // byte offset of slot 0
    size_t x_word = 0;      // per-slot offset: uint32_t x ready gen
    size_t y_word = 0;      // per-slot offset: uint32_t y ready gen
    size_t x = 0;           // per-slot offset: float x [max_t * C]
    size_t aux = 0;         // per-slot offset: float/int aux [max(E, 2 * max_t * K)]
    size_t rows = 0;        // per-slot offset: float rows [max_t * K * C] (or [max_t * C] in summed mode)
    size_t slot = 0;        // bytes per slot
    size_t trace = 0;       // optional in-graph wall_clock64 trace buffer [n_slots * 8 + 2]
    size_t total = 0;       // total allocation bytes
};
HipMailLayout hip_mail_layout(int n_slots, int C, int E, int K, int max_t);
void hip_mail_send(const float* x, const float* aux, int n_x, int n_aux, float* slot_x, float* slot_aux,
                   uint32_t* x_word, const uint32_t* gen_d, cudaStream_t s);
void hip_mail_recv(const float* slot_x, const float* slot_aux, const uint32_t* x_word, const uint32_t* gen_d,
                   uint32_t* err_d, int n_x, int n_aux, float* dst_x, float* dst_aux, cudaStream_t s);
void hip_mail_send_route(const float* x, const float* logits, const float* bias, int C, int E, int K, float scale,
                         const uint8_t* const* tab, const float* sg_t, const float* su_t, const float* sd_t, int* top,
                         float* w, const uint8_t** blob, int* tok, int* inv, float* sg, float* su, float* wt,
                         uint32_t* heat, int heat_off, float* slot_x, float* slot_aux, uint32_t* x_word,
                         const uint32_t* gen_d, cudaStream_t s);
void hip_mail_recv_route(const float* slot_x, const float* slot_aux, const uint32_t* x_word, const uint32_t* gen_d,
                         uint32_t* err_d, int C, int E, int K, float scale, const float* bias,
                         const uint8_t* const* tab, const float* sg_t, const float* su_t, const float* sd_t,
                         float* dst_x, int* top, float* w, const uint8_t** blob, int* tok, int* inv, float* sg,
                         float* su, float* wt, cudaStream_t s);
void hip_mail_send_route_q(const float* x, const float* logits, const float* bias, int C, int E, int K, float scale,
                           const uint8_t* const* tab, const float* sg_t, const float* su_t, const float* sd_t,
                           int* top, float* w, const uint8_t** blob, int* tok, int* inv, float* sg, float* su,
                           float* wt, uint32_t* heat, int heat_off, void* qx_dst, void* slot_x, void* slot_aux,
                           uint32_t* x_word, const uint32_t* gen_d, cudaStream_t s);
void hip_mail_recv_route_q(const void* slot_x, const void* slot_aux, const uint32_t* x_word, const uint32_t* gen_d,
                           uint32_t* err_d, int C, int K, const uint8_t* const* tab, const float* sg_t,
                           const float* su_t, const float* sd_t, void* qx_dst, int* top, float* w,
                           const uint8_t** blob, int* tok, int* inv, float* sg, float* su, float* wt, cudaStream_t s);
void hip_mail_pub_tok(const uint8_t* const* blob, const float* y, int K, int C, float* slot_rows, uint32_t* y_word,
                      const uint32_t* gen_d, cudaStream_t s);
void hip_mail_pub_tok_sum(const uint8_t* const* blob, const float* wt, const float* y, int K, int C, float* slot_rows,
                          uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s);
void hip_mail_take_tok(const uint8_t* const* blob, const float* slot_rows, const uint32_t* y_word,
                       const uint32_t* gen_d, uint32_t* err_d, int K, int C, float* y, cudaStream_t s);
void hip_mail_combine_conv_sum(const uint8_t* const* blob, const float* y, const int* inv, const float* wt,
                               const float* slot_rows, const uint32_t* y_word, const uint32_t* gen_d, uint32_t* err_d,
                               int K, int C, float* hist, const float* w, const float* res, float* out, cudaStream_t s);
void hip_mail_pub_win(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const float* y, int G,
                      int C, float* slot_rows, uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s);
void hip_mail_pub_win_sum(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const int* inv,
                          const float* wt, const float* y, int T, int K, int C, float* slot_rows, uint32_t* y_word,
                          const uint32_t* gen_d, cudaStream_t s);
void hip_mail_take_win(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const float* slot_rows,
                       const uint32_t* y_word, const uint32_t* gen_d, uint32_t* err_d, int G, int C, float* y,
                       cudaStream_t s);
void hip_mail_combine_win_sum(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const float* y,
                              const int* inv, const float* wt, const float* slot_rows, const uint32_t* y_word,
                              const uint32_t* gen_d, uint32_t* err_d, int T, int K, int C, float* out, cudaStream_t s);
/// FP16 mailbox transport variants (IK2_HIP_MAIL_F16=1: FP16 both ways; =2: FP16 x rounded in-place + int32 associative y).
void hip_mail_send_f16(float* x, const float* aux, int n_x, int n_aux, uint16_t* slot_x16, float* slot_aux,
                       uint32_t* x_word, const uint32_t* gen_d, bool round_x, cudaStream_t s);
void hip_mail_recv_f16(const uint16_t* slot_x16, const float* slot_aux, const uint32_t* x_word, const uint32_t* gen_d,
                       uint32_t* err_d, int n_x, int n_aux, float* dst_x, float* dst_aux, cudaStream_t s);
void hip_mail_pub_tok_sum_f16(const uint8_t* const* blob, const float* wt, const float* y, int K, int C,
                              uint16_t* slot_rows16, uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s);
void hip_mail_combine_conv_sum_f16(const uint8_t* const* blob, const float* y, const int* inv, const float* wt,
                                   const uint16_t* slot_rows16, const uint32_t* y_word, const uint32_t* gen_d,
                                   uint32_t* err_d, int K, int C, float* hist, const float* w, const float* res,
                                   float* out, cudaStream_t s);
void hip_mail_pub_win_sum_f16(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const int* inv,
                              const float* wt, const float* y, int T, int K, int C, uint16_t* slot_rows16,
                              uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s);
void hip_mail_combine_win_sum_f16(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const float* y,
                                  const int* inv, const float* wt, const uint16_t* slot_rows16, const uint32_t* y_word,
                                  const uint32_t* gen_d, uint32_t* err_d, int T, int K, int C, float* out,
                                  cudaStream_t s);
/// Partition-invariant associative int32 fixed-point MoE sum (off == mtp == on == hot regardless of XTX/Halo split).
void hip_mail_pub_tok_sum_i32(const uint8_t* const* blob, const float* wt, const float* y, int K, int C,
                              int32_t* slot_rows, uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s);
void hip_mail_combine_conv_sum_i32(const uint8_t* const* blob, const float* y, const int* inv, const float* wt,
                                   const int32_t* slot_rows, const uint32_t* y_word, const uint32_t* gen_d,
                                   uint32_t* err_d, int K, int C, float* hist, const float* w, const float* res,
                                   float* out, cudaStream_t s);
void hip_mail_wait_combine_res_rms_i32(const uint8_t* const* blob, const float* y, const int* inv, const float* wt,
                                       const int32_t* slot_rows, const uint32_t* y_word, const uint32_t* gen_d,
                                       uint32_t* err_d, int K, int C, float* hist, const float* w, const float* res,
                                       float* out, const ResStates& st, int n_prev, const float* q, int nq,
                                       float res_eps, float rms_eps, const RmsOuts& outs, cudaStream_t s,
                                       float* save_blk = nullptr);
/// Pre-allocate HIP fused-router atomic counter before HIP graph capture.
void hip_mail_fuse_init();
/// Fused FFN attn_res_rms (nq=1) + MailQx32 pack into qx_dst (local VRAM) and slot_qx (PCIe host mailbox).
void hip_attn_res_rms_mailq(const ResStates& st, int n, const float* q, float res_eps, float rms_eps, const float* nw,
                            int C, float* out_xq, void* qx_dst, void* slot_qx, cudaStream_t s);
/// Fused router16 FP16 matvec (exact mv_f16_rdna_t1_4w order) + last-block top-K + slot_aux + x_word signal.
void hip_router_send_route_q(const uint16_t* router16, const float* x, float* logits, const float* bias, int C, int E,
                             int K, float scale, const uint8_t* const* tab, const float* sg_t, const float* su_t,
                             const float* sd_t, int* top, float* w, const uint8_t** blob, int* tok, int* inv, float* sg,
                             float* su, float* wt, uint32_t* heat, int heat_off, void* slot_aux, uint32_t* x_word,
                             const uint32_t* gen_d, int vis, cudaStream_t s);
/// Single co-resident XTX launch fusing FFN attn_res_rms + MailQx32 + router16 + top-K + slot_aux + x_word (-48 launches/tok).
bool hip_attn_res_rms_router_send_q(const ResStates& st, int n, const float* q, float res_eps, float rms_eps,
                                    const float* nw, const uint16_t* router16, float* out_xq, void* qx_dst,
                                    void* slot_qx, float* logits, const float* bias, int C, int E, int K, float scale,
                                    const uint8_t* const* tab, const float* sg_t, const float* su_t, const float* sd_t,
                                    int* top, float* w, const uint8_t** blob, int* tok, int* inv, float* sg, float* su,
                                    float* wt, uint32_t* heat, int heat_off, void* slot_aux, uint32_t* x_word,
                                    const uint32_t* gen_d, int vis, cudaStream_t s);
void hip_mail_pub_win_sum_i32(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const int* inv,
                              const float* wt, const float* y, int T, int K, int C, int32_t* slot_rows,
                              uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s);
void hip_mail_combine_win_sum_i32(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const float* y,
                                  const int* inv, const float* wt, const int32_t* slot_rows, const uint32_t* y_word,
                                  const uint32_t* gen_d, uint32_t* err_d, int T, int K, int C, float* out,
                                  cudaStream_t s);
void moe_rows_combine_masked_i32(const float* y, const int* inv, const float* wtr, int T, int K, int C,
                                 int32_t* out_i32, cudaStream_t s);
void moe_rows_combine_masked_f16_i32(const uint16_t* y16, const int* inv, const float* wtr, int T, int K, int C,
                                     int32_t* out_i32, cudaStream_t s);
void moe_rows_combine_masked_i32_range(const float* y, const int* inv, const float* wtr, int T, int K, int C,
                                       int row_lo, int row_hi, bool add_out, int32_t* out_i32, cudaStream_t s);
void moe_rows_combine_masked_f16_i32_range(const uint16_t* y16, const int* inv, const float* wtr, int T, int K, int C,
                                           int row_lo, int row_hi, bool add_out, int32_t* out_i32, cudaStream_t s);
void scatter_add_rows_i32(const float* y, const int* idx, const float* wr, int n_rows, int C, int32_t* out_i32, int ld,
                          cudaStream_t s);
void scatter_add_rows_f16_i32(const uint16_t* y16, const int* idx, const float* wr, int n_rows, int C,
                              int32_t* out_i32, int ld, cudaStream_t s);
void add_i32_to_f32_scale(float* dst_and_i32, const int32_t* peer_i32, size_t n, cudaStream_t s);
/// Pure-DMA lossless int24 + local-VRAM overflow list wire (25% less PCIe H2D, bit-exact with int32).
static constexpr size_t kHipI24OvfBytes = 4096;
static inline size_t hip_i24_bytes(size_t n) { return n * 3 + kHipI24OvfBytes; }
void moe_rows_combine_masked_f16_i24(const uint16_t* y16, const int* inv, const float* wtr, int T, int K, int C,
                                     uint8_t* out_i24, cudaStream_t s);
void moe_rows_combine_masked_i24(const float* y, const int* inv, const float* wtr, int T, int K, int C,
                                 uint8_t* out_i24, cudaStream_t s);
void add_i24_to_f32_scale(float* dst_and_i32, const uint8_t* peer_i24, size_t n, cudaStream_t s);
/// Planar Q8_0 mailbox transport (IK2_HIP_MAIL_Q8=1: Q8 both ways; =2: Q8 x rounded in-place + int32 associative y).
void hip_mail_send_q8(float* x, const float* aux, int n_x, int n_aux, uint8_t* slot_xq8, float* slot_aux,
                      uint32_t* x_word, const uint32_t* gen_d, bool round_x, cudaStream_t s);
void hip_mail_recv_q8(const uint8_t* slot_xq8, const float* slot_aux, const uint32_t* x_word, const uint32_t* gen_d,
                      uint32_t* err_d, int n_x, int n_aux, float* dst_x, float* dst_aux, cudaStream_t s);
void hip_mail_pub_tok_sum_q8(const uint8_t* const* blob, const float* wt, const float* y, int K, int C,
                             uint8_t* slot_rowsq8, uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s);
void hip_mail_combine_conv_sum_q8(const uint8_t* const* blob, const float* y, const int* inv, const float* wt,
                                  const uint8_t* slot_rowsq8, const uint32_t* y_word, const uint32_t* gen_d,
                                  uint32_t* err_d, int K, int C, float* hist, const float* w, const float* res,
                                  float* out, cudaStream_t s);
void hip_mail_pub_win_sum_q8(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const int* inv,
                             const float* wt, const float* y, int T, int K, int C, uint8_t* slot_rowsq8,
                             uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s);
void hip_mail_combine_win_sum_q8(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const float* y,
                                 const int* inv, const float* wt, const uint8_t* slot_rowsq8, const uint32_t* y_word,
                                 const uint32_t* gen_d, uint32_t* err_d, int T, int K, int C, float* out,
                                 cudaStream_t s);
/// Planar Q8_0 transport for prompt prefill over USB4 (IK2_PF1_Q8=1): [n] int8 followed by [n/32] FP16 scales
/// (1.0625 B/val: ~2x smaller than FP16, ~3.76x smaller than F32; n must be a multiple of 32).
inline size_t q8p_bytes(size_t n) { return n + (n >> 5) * 2; }
void quant_f16_to_q8p(const uint16_t* x16, size_t n, uint8_t* out_q8p, cudaStream_t s);
void dequant_q8p_to_f16(const uint8_t* q8p, size_t n, uint16_t* out_x16, cudaStream_t s);
void moe_rows_combine_masked_q8p(const float* y, const int* inv, const float* wtr, int T, int K, int C,
                                 uint8_t* out_q8p, cudaStream_t s);
void moe_rows_combine_masked_f16_q8p(const uint16_t* y16, const int* inv, const float* wtr, int T, int K, int C,
                                     uint8_t* out_q8p, cudaStream_t s);
void add_q8p_to_f32(float* dst, const uint8_t* q8p, size_t n, cudaStream_t s);
void hip_mail_stamp(uint64_t* dst, cudaStream_t s);
#endif

#ifdef MAYA_USE_SYCL
/// Intel SYCL fused plan + split (replaces off_fetch_plan + off_fetch_split in one launch).
void off_hfetch_plan(const uint8_t** blob, const int* top, int K, int key0, const uint8_t* host, size_t hstride,
                     OffStage st, OffCount* cnt, uint32_t* heat, const uint8_t** held, const uint8_t** got,
                     OffFetch* hl, cudaStream_t s);
#endif

}  // namespace ik2::k
