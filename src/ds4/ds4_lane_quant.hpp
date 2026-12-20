#pragma once
#include <algorithm>
#include <cstdint>

namespace maya::ds4 {

// Choose exactly one quantization path for CPU-lane IQ activations (x -> Q8_K)
// so each active window row is quantized once regardless of MAYA_DS4_LANE_PAR_QUANT
// and MAYA_DS4_LANE_XQ settings.
enum class LaneXQuantMode : unsigned char { kSerial, kParallel, kFlowTickets };

inline LaneXQuantMode choose_lane_x_quant(bool par_q, bool xq_tickets, int nb, int nq) {
    if (xq_tickets) return LaneXQuantMode::kFlowTickets;
    if (par_q && nb > 0 && nq > 0 && (int64_t) nq * nb > 1) return LaneXQuantMode::kParallel;
    return LaneXQuantMode::kSerial;
}

struct LaneParQuantPlan {
    int bpb = 0;
    int jpt = 0;
    int jobs = 0;
};

inline LaneParQuantPlan lane_par_quant_plan(int nq, int nb, int workers) {
    if (nq <= 0 || nb <= 0) return {};
    const int w = std::max(1, workers);
    const int bpb = std::max(2, (nq * nb + w - 1) / w);
    const int jpt = (nb + bpb - 1) / bpb;
    return {bpb, jpt, nq * jpt};
}

struct LaneParQuantSlice {
    int row = 0;
    int b0 = 0;
    int cnt = 0;
};

inline LaneParQuantSlice lane_par_quant_slice(const LaneParQuantPlan& p, int nb, int j) {
    const int row = j / p.jpt;
    const int b0 = (j % p.jpt) * p.bpb;
    const int cnt = std::min(p.bpb, nb - b0);
    return {row, b0, cnt};
}

}  // namespace maya::ds4
