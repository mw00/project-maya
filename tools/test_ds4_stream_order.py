"""Exercise the production CPU expert planner without a model or GPU (#2073)."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class StreamOrderTests(unittest.TestCase):
    def test_expert_order_across_requests(self):
        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("a host C++ compiler is needed")
        source = (Path(__file__).resolve().parents[1] / "src/ds4/ds4_model.cu").read_text()
        start = source.index("    void plan_streams() {")
        end = source.index("\n    }", start) + len("\n    }")
        # Like test_ds4_prompt_skip, compile the whole method with just its host inputs.
        fixture = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Layer {
    bool mtp = false;
    int il = 1, n_exp = 5, pv_n = 1, hp_n = 0, nm = 1, n_cls = 1;
    int *vs_pin = nullptr, *hp_base = nullptr, *hp_vs_dev = nullptr;
    std::vector<int> slot{-1, 0, -1, -1, -1}, hp_slot, host_list;
};
struct Model {
    struct { bool expert_cache = false; } o;
    struct { int n_exp = 5; } g;
    std::vector<Layer> L{Layer{}};
    std::vector<uint32_t> prof_load{20, 10, 2, 1, 0, 1, 50, 7, 7, 0};
    std::vector<uint32_t> prof = prof_load;
    bool hp_active() const { return false; }
    Layer& member(Layer& l, int) { return l; }
METHOD
};

int main() {
    Model m;
    int slots[5];
    m.L[0].vs_pin = slots;
    auto expect = [&](const char* label, std::vector<int> order) {
        std::fill_n(slots, 5, -1);
        m.plan_streams();
        bool ok = m.L[0].host_list == order && slots[1] == 0;
        for (int i = 0; i < 4; ++i) ok = ok && slots[order[i]] == i + 1;
        if (!ok) {
            std::fprintf(stderr, "unexpected expert order or virtual slots in %s\n", label);
            std::exit(1);
        }
    };
    // Expert 1 is resident. Equal heat on experts 2 and 3 keeps their index order.
    expect("initial request", {2, 3, 0, 4});
    m.prof[9] += 50;
    m.prof[8] += 10;
    expect("repeat after unrelated traffic", {2, 3, 0, 4});
    m.o.expert_cache = true;
    expect("adaptive caching", {4, 3, 2, 0});
    m.o.expert_cache = false;
    m.prof_load.assign(10, 0);
    expect("empty initial heat", {0, 2, 3, 4});
    m.prof_load.resize(5);
    expect("no profile for this layer", {0, 2, 3, 4});
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "order.cpp"
            exe = Path(tmp) / ("order.exe" if os.name == "nt" else "order")
            src.write_text(fixture.replace("METHOD", source[start:end]))
            subprocess.run([compiler, "-std=c++17", str(src), "-o", str(exe)], check=True, timeout=60)
            subprocess.run([str(exe)], env={**os.environ, "DS4_SKIP_HEAT": "1"}, check=True, timeout=10)
