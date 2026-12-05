// src/mgpu/topo_main.cpp - `strata-topo`: probe the GPUs and print the topology (text, or JSON with --json).
//
//   strata-topo [--json] [--out FILE] [--no-measure] [--devices 0,1] [--reps N] [--mib N]
//               [--no-doorbell] [--force-doorbell] [--no-p2p] [--force-p2p] [--keep-p2p]
//
// stdout carries only the report (JSON with --json); problems go to stderr.  Exit 0: at least one device was probed; 3: the runtime has none.
// The Terminal's `strata topo --json` runs this program.  It changes nothing on the machine: a few hundred MiB of buffers while it measures, freed on exit.
#include "maya/qwen/mgpu/probe.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

void usage() {
    std::fputs("usage: strata-topo [--json] [--out FILE] [--no-measure] [--devices 0,1] [--reps N] [--mib N]\n"
               "                   [--no-doorbell] [--force-doorbell] [--no-p2p] [--force-p2p] [--keep-p2p]\n"
               "  Probes every GPU the runtime enumerates: PCIe link, copy and memory bandwidth, and for every pair the P2P path, the\n"
               "  staged route and the mapped-flag round trip (all measured).  --json prints the topology as JSON on stdout.\n"
               "  --no-measure  only what the runtime and the OS say, no copies and no kernels\n"
               "  --no-p2p      never enable peer access (same as MAYA_PEER_NO_P2P=1)\n"
               "  --force-p2p   try peer access even on a host-bridge board (#2666 shape: can fault a CUDA context there; for machines you can lose)\n"
               "  --keep-p2p    leave peer access enabled on the pairs that were proven\n"
               "  --force-doorbell  measure the flag round trip even on a card with a display watchdog\n",
               stderr);
}

}  // namespace

int main(int argc, char** argv) {
    maya::qwen::mgpu::ProbeOptions opt;
    bool json = false;
    std::string out;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "strata-topo: %s needs a value\n", what); std::exit(2); }
            return argv[++i];
        };
        if (a == "--json") json = true;
        else if (a == "--out") out = next("--out");
        else if (a == "--no-measure") opt.measure = false;
        else if (a == "--no-doorbell") opt.doorbell = false;
        else if (a == "--force-doorbell") opt.force_doorbell = true;
        else if (a == "--no-p2p") opt.allow_p2p = false;
        else if (a == "--force-p2p") opt.force_p2p = true;
        else if (a == "--keep-p2p") opt.keep_peer_access = true;
        else if (a == "--reps") opt.reps = std::max(1, std::atoi(next("--reps")));
        else if (a == "--mib") opt.bw_bytes = (size_t) std::max(4, std::atoi(next("--mib"))) << 20;
        else if (a == "--devices") {
            std::string v = next("--devices");
            size_t pos = 0;
            while (pos < v.size()) {
                size_t c = v.find(',', pos);
                if (c == std::string::npos) c = v.size();
                if (c > pos) opt.devices.push_back(std::atoi(v.substr(pos, c - pos).c_str()));
                pos = c + 1;
            }
        } else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { std::fprintf(stderr, "strata-topo: unknown argument %s\n", a.c_str()); usage(); return 2; }
    }
    const maya::qwen::mgpu::DeviceSet set = maya::qwen::mgpu::probe(opt);
    const std::string text = json ? set.to_json(true) : set.to_text();
    if (!out.empty()) {
        std::FILE* f = std::fopen(out.c_str(), "wb");
        if (f == nullptr) { std::fprintf(stderr, "strata-topo: cannot write %s\n", out.c_str()); return 4; }
        std::fwrite(text.data(), 1, text.size(), f);
        std::fclose(f);
    } else {
        std::fwrite(text.data(), 1, text.size(), stdout);
    }
    for (const std::string& w : set.warnings) std::fprintf(stderr, "strata-topo: warning: %s\n", w.c_str());
    return set.size() == 0 ? 3 : 0;
}
