#include "../src/ds4/ds4_lane_quant.hpp"
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using namespace maya::ds4;
    int cases = 0, par_cases = 0, xq_cases = 0, serial_cases = 0;
    for (int par_i = 0; par_i < 2; ++par_i) {
        const bool par_q = par_i != 0;
        for (int xq_i = 0; xq_i < 2; ++xq_i) {
            const bool xq_tickets = xq_i != 0;
            for (int nb : {0, 1, 2, 3, 16, 20, 32}) {
                for (int nq : {0, 1, 2, 3, 4, 8, 16}) {
                    for (int workers : {1, 2, 4, 8, 16, 32, 64}) {
                        const auto mode = choose_lane_x_quant(par_q, xq_tickets, nb, nq);
                        if (xq_tickets) CHECK(mode == LaneXQuantMode::kFlowTickets);
                        else if (par_q && nb > 0 && nq * nb > 1) CHECK(mode == LaneXQuantMode::kParallel);
                        else CHECK(mode == LaneXQuantMode::kSerial);

                        const int cols = nb > 0 ? nb : 1;
                        std::vector<int> visits((size_t) nq * (size_t) cols, 0);
                        if (mode == LaneXQuantMode::kParallel) {
                            const auto qp = lane_par_quant_plan(nq, nb, workers);
                            CHECK(qp.bpb >= 2 && qp.jpt >= 1 && qp.jobs == nq * qp.jpt);
                            for (int j = 0; j < qp.jobs; ++j) {
                                const auto sl = lane_par_quant_slice(qp, nb, j);
                                CHECK(sl.row >= 0 && sl.row < nq);
                                CHECK(sl.b0 >= 0 && sl.cnt > 0 && sl.b0 + sl.cnt <= nb);
                                for (int b = 0; b < sl.cnt; ++b)
                                    ++visits[(size_t) sl.row * (size_t) cols + (size_t) (sl.b0 + b)];
                            }
                            ++par_cases;
                        } else if (mode == LaneXQuantMode::kSerial) {
                            for (int q = 0; q < nq; ++q)
                                for (int b = 0; b < cols; ++b)
                                    ++visits[(size_t) q * (size_t) cols + (size_t) b];
                            ++serial_cases;
                        } else {
                            for (int q = 0; q < nq; ++q)
                                for (int b = 0; b < cols; ++b)
                                    ++visits[(size_t) q * (size_t) cols + (size_t) b];
                            ++xq_cases;
                        }
                        for (int v : visits) CHECK(v == 1);
                        ++cases;
                    }
                }
            }
        }
    }
    CHECK(par_cases > 0 && xq_cases > 0 && serial_cases > 0);
    std::printf("ds4_lane_quant_test: %d cases passed (parallel=%d flow=%d serial=%d)\n",
                cases, par_cases, xq_cases, serial_cases);
    return 0;
}
