// src/ik2/ik2_lane.hpp - maya-ik2's CPU lane for the offload path's lane-parity mode (IK2_LANE): the routed experts a
// visit gives it (ik2_off.cuh's LaneJob, in host memory the GPU writes), computed in ik2_exact.h's arithmetic - the
// same bits as the GPU's off_gate_up_x / off_down_x - on Hy4's lane threads (hy4::Lane: a physical core each, NUMA
// nodes, the busy-PC reserve), the rows answered in LaneDone for the GPU to pull.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace hy4 {
class Lane;
}

namespace ik2::lane {

/// out[i] = ik2_exact.h's row_dot of rows r0 + i of W (rows of K values, type ty: NVFP4, Q8_0 or an IQ type) with x [K]: the
/// fastest form this CPU runs (AVX-512, AVX2 + FMA, or the reference), all of them the same bits.
void rows(int ty, const uint8_t* W, int K, int r0, int r1, const float* x, float* out);
/// the form rows() uses here ("avx512", "avx2", "scalar"); force (tests): that form from now on (false: not here)
const char* rows_form();
bool rows_force(const char* form);

/// A layer's experts in host memory: expert e's gate at base + e * stride, up at + off_up, down at + off_down; fmt:
/// the layer's class in the split's figures (ik2_off.cuh's LaneCost: 0 / 1)
struct LayerW {
    const uint8_t* base = nullptr;
    size_t stride = 0, off_up = 0, off_down = 0;
    int ty_gu = 0, ty_d = 0, fmt = 0;
    // (an EXL3 pack's layer, x3 set: each role's - 0 gate, 1 up, 2 down - FP16 suh, FP16 svh and trellis at these
    //  offsets from an expert's start, its K2; ik2_exact_x3.h's arithmetic)
    bool x3 = false;
    size_t x3_suh[3] = {0, 0, 0}, x3_svh[3] = {0, 0, 0}, x3_tr[3] = {0, 0, 0};
    int x3_k2[3] = {0, 0, 0};
};
/// An EXL3 matrix (k inputs, n outputs, K2, ik2_exact_x3.h's layout): xr [k] = its input rotation of x [k]; then
/// y [128] = outputs n0 .. n0 + 127 in the header's sums (the fastest form here - the same bits as every other)
void x3_rot_in(const float* x, const uint16_t* suh, int k, float* xr);
void x3_block(const uint32_t* tr, const uint16_t* svh, int k, int n, int K2, const float* xr, int n0, float* y);
/// x3_block in its parts: part [128] = chain j's sums (tile rows kt = j mod 4) of outputs n0 .. n0 + 127; then y [128]
/// from the four parts [4][128] (the chains' sum, the output transform)
void x3_chain(const uint32_t* tr, int k, int n, int K2, const float* xr, int n0, int j, float* part);
void x3_finish(const float* parts, const uint16_t* svh, int n0, float* y);
/// whether this CPU's form takes K2 (else x3_block is the scalar reference)
bool x3_fast(int K2);
/// One EXL3 expert (an x3 layer's layout, its bytes at `expert`): h [F] = swiglu(gate . x, up . x), y [C] = down . h -
/// the lane's rows for one expert, on the calling thread (checks)
void x3_expert(const LayerW& L, const uint8_t* expert, const float* x, int C, int F, float gcap, float ucap, float* h,
               float* y);

/// The NUMA placement of the experts the lane reads (Linux, 2+ nodes with CPUs): each span's pages on its node -
/// first touched from a thread bound to that node (MPOL_BIND where the node's free and file pages hold its share,
/// else preferred), so it must run before anything writes them (the reads, and the pinning: pinned pages never move).
/// The caller splits each expert's gate / up / down rows into parts(), part q on node q; returns the nodes used (1:
/// none - one node, not Linux, IK2_LANE_NUMA=0), which the Servers made after it go by (a piece's node by its rows).
struct Span {
    uint8_t* p = nullptr;
    size_t bytes = 0;
    int node = 0;
};
int numa_parts();                       // (the nodes a placement would use here: 1 when it would not run)
int place(const std::vector<Span>& spans);
/// part q of R rows split over n parts: rows [q R / n, (q + 1) R / n)
inline int part_row(int q, int R, int n) { return (int) ((long long) q * R / n); }
/// the share of pages of [p, p + bytes) on node `node` (a sample of up to 64 pages; -1: not known)
double on_node(const void* p, size_t bytes, int node);

/// the logical CPUs this process may run on, and the CPU time all programs and this process have used so far
/// (microseconds over all CPUs; false: not known here) - Hy4's lane's figures
int logical_cpus();
bool cpu_times(double& all_us, double& self_us);
/// the same over the CPUs this process may run on (exact: each of them read; else the whole PC's)
bool cpu_times_own(double& all_us, double& self_us, bool& exact);
/// a wait of ~20 us that leaves the core to its other logical CPU (pauses; a yield where there is none)
void relax();

/// The lane: a thread polls the job's seq (spins while jobs come, naps when they stop), runs each job's experts on
/// the lane threads (gate / up rows and the SwiGLU, then down rows, in pieces) and writes the rows and its seq.
class Server {
public:
    /// threads: the lane's workers besides the polling thread (< 0: one a physical core but two); job / done: the
    /// mailboxes' host addresses (ik2_off.cuh's layouts)
    Server(int threads, int C, int F, float gcap, float ucap, std::vector<LayerW> layers, void* job, void* done);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;
    int threads() const;
    /// the lane's workers made again (n besides the polling thread; < 0: Hy4's default size, a physical core each
    /// but one, with its measured reserve on a busy PC) - at the start only, before any job
    void set_threads(int n);
    /// the lane's size from now on, between jobs or while they run: n threads take part (the polling one counted,
    /// 1 .. threads()), the others asleep - the same rows whichever size computes them
    void set_active(int n);
    int active() const;
    /// microseconds an expert as measured while it runs (by the layers' fmt; 0: none yet), and the experts done
    double us_expert(int fmt) const;
    unsigned long long experts() const { return n_done_.load(); }
    /// one job run here and now (the polling thread not involved): n experts of layer l - the calibration's timing
    double time_experts(int layer, const int* e, int n, const float* x, int reps);
    double last_gu_us() const { return t_gu_; }   // (the last job's gate / up pieces, us: tests)

private:
    void loop();
    void run(uint32_t seq);
    void compute(int layer, const int* e, const float* sg, const float* su, int n, const float* x, float* y);
    void parts_setup();
    int C_, F_;
    float gcap_, ucap_;
    int parts_ = 1;                      // (place()'s nodes: each piece taken first by its rows' node's workers)
    std::vector<int> gu_node_, d_node_;  // (a job's pieces' nodes, for up to kOffMaxK experts)
    std::vector<LayerW> L_;
    uint8_t *job_, *done_;
    std::unique_ptr<hy4::Lane> lane_;
    std::vector<float> h_;   // [16][F]
    // (an EXL3 layer's jobs: the chains' parts, gate's and up's outputs, the pieces' counters)
    std::vector<float> x3p_, x3g_;
    std::unique_ptr<std::atomic<int>[]> x3c_;
    std::atomic<bool> quit_{false};
    std::atomic<unsigned long long> n_done_{0};
    std::atomic<double> us_[2];
    struct Hist {
        unsigned long long n = 0;
        double sum = 0, max = 0, gu = 0;   // (gu: the gate / up pieces' share of sum)
    };
    double t_gu_ = 0;   // (the last compute's gate / up pieces, us)
    std::vector<Hist> hist_ = std::vector<Hist>(16);
    std::thread th_;
};

}  // namespace ik2::lane
