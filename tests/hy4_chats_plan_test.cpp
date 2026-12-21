// tests/hy4_chats_plan_test.cpp - how many conversations a start of maya-hy4 plans, with the engine's own lines: grow_wanted,
// the block of Model::load that asks for fewer, and chats_plan_why_not, cut out by tools/test_hy4_chats_plan.py.  The plan
// itself is made up: `holds` conversations fit, more of them cost the drafter its room (0: it has none beside one either),
// more than `head` of them put the output head on the first GPU, and more than `dense` of them shorten the dense span.
//   hy4_chats_plan_test <GPUs> <--parallel> <holds> <head> <dense>   prints "<conversations> <loads|refused>" and the line before READY
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "hy4_chats_max.hpp"

using namespace hy4;

struct Load {
    struct Gpu {};
    struct Layer {
        int gpu = 0;
    };
    struct {
        int chats = 1;
        bool dfly2 = true, trial = false;
    } o;
    int tp = 0, head_gpu = 0, holds = 8, head = 8, dense = 8;
    bool hs_on = false, df_room = true;
    std::vector<Gpu> G;
    std::vector<Layer> L;
    std::string chats_off, chats_note;
    int kv_res() const { return 0; }
    static bool rows_env() { return rows_asked(std::getenv("HY4_ROWS")); }
#include "chats_plan_rules.inc"
    struct Sum {
        bool ok;
        int span;
        bool same(const Sum& b) const { return ok == b.ok; }   // (as the engine's: without the span)
    };
    void plan() {
        bool ok1 = false;
        auto start_choice = [&] {
            df_room = o.chats <= holds;
            head_gpu = o.chats <= head ? (int) G.size() - 1 : 0;
            return true;
        };
        auto sum = [&](bool ok) { return Sum{ok, o.chats <= dense ? 24576 : 16384}; };
        auto why_not = [](const Sum&, const Sum&) { return std::string("the plan changes"); };
#include "chats_plan_block.inc"
    }
};

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    Load m;
    const int gpus = std::atoi(argv[1]);
    m.G.resize((size_t) gpus);
    for (int i = 0; i < 4; ++i) m.L.push_back({i * gpus / 4});
    m.o.chats = std::atoi(argv[2]);
    m.holds = std::atoi(argv[3]);
    m.head = std::atoi(argv[4]);
    m.dense = std::atoi(argv[5]);
    m.plan();
    // (load_layer asks grow_wanted again, and chats_alloc refuses several conversations where it said yes: the load ends)
    std::printf("%d %s\n%s\n", m.o.chats, m.o.chats > 1 && m.grow_wanted() ? "refused" : "loads", m.chats_note.c_str());
    return 0;
}
