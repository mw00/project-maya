// probe_lanes: which elements of one block share an accumulator lane in a dot kernel (Q8 activation, one block); see probe_core.hpp.
// usage: probe_lanes <q8_0|q4_K|q5_K|q6_K|iq4_xs|iq3_xxs> [trials]
#include "probe_core.hpp"

int main(int argc, char** argv) {
    const std::string name = argc > 1 ? argv[1] : "q8_0";
    const int trials = argc > 2 ? atoi(argv[2]) : 40;
    ProbeType* t = find_probe_type(name);
    if (!t) { printf("unknown type\n"); return 1; }
    const DotKernel* k = dot_kernel(t->type, Arith::Avx2, Isa::Avx2);
    printf("kernel %s, block %d elements\n", k->name, t->elems);
    std::mt19937_64 rng(5);
    LanePartition lp = lane_partition(*t, k, rng, trials);
    print_partition(lp, t->elems);
    return 0;
}
