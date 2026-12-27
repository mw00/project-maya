// Project Maya - nemochonk
#include "nc_cuda.h"

#include <iostream>
#include <set>
#include <sstream>

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)

int main() {
    nc::kv_config cfg;
    nc::kv_options opts;
    CHECK(opts.resolve(2048, "cpu", cfg).empty() && cfg.identity() == "f16");
    for (const auto mode : {"auto", "f16", "fp16", "q8", "f32"}) {
        CHECK(opts.set("--kv", mode).empty());
        CHECK(opts.resolve(2048, "cpu", cfg).empty());
        CHECK(cfg.identity() == (std::string(mode) == "fp16" ? "f16" : mode));
        CHECK(!cfg.extended() && cfg.ring_rows(2048) == 0);
    }
    CHECK(!opts.set("--kv", "kvarn4").empty());
    const auto q8 = nc::kv_config{"q8"}.bytes(524288, 0);
    CHECK(q8.total() * 9 * 2 == (6120ull << 20));
    CHECK(nc::kv_config{"auto"}.bytes(524288, 0).k == 524288ull * 512);
    CHECK(nc::kv_config{"auto"}.bytes(524288, 0, 128).k == 524288ull * 272);
    CHECK(opts.set("--kv-tail", "128").empty());
    CHECK(!opts.resolve(2048, "cuda", cfg).empty());
    CHECK(opts.set("--kv", "q8").empty());
    CHECK(opts.resolve(2048, "cuda", cfg).empty() && cfg.extended() && !cfg.packed());
    CHECK(cfg.tail_start(127) == 0 && cfg.tail_start(128) == 1);
    CHECK(cfg.ring_rows(2048) == 256);
    CHECK(cfg.bytes(129, 256).total() == 680 * 129 + 1024 * 256);
    for (const auto backend : {"cpu", "hip", "sycl"}) { CHECK(!opts.resolve(2048, backend, cfg).empty()); }
    CHECK(opts.set("--kv-kvarn-iters", "16").empty());
    CHECK(!opts.resolve(2048, "cuda", cfg).empty());
    CHECK(opts.set("--k", "kvarn2").empty() && opts.set("--v", "kvarn6").empty());
    CHECK(!opts.resolve(2048, "cuda", cfg).empty());
    for (const auto flag : {"--k", "--v"}) {
        opts = {};
        for (const auto value : {"q8", "kvarn", "kvarn1", "kvarn9", "kvarn08", "kvarn4x"}) {
            CHECK(!opts.set(flag, value).empty());
        }
        CHECK(opts.set(flag, "kvarn8").empty() && !opts.resolve(2048, "cuda", cfg).empty());
    }
    CHECK(opts.set("--k", "kvarn4").empty());
    CHECK(!opts.resolve(2048, "cpu", cfg).empty());
    CHECK(opts.resolve(2048, "cuda", cfg).empty() && cfg.fit_iters == 16 && cfg.tail == 0);
    CHECK(cfg.tail_start(127) == 0 && cfg.tail_start(128) == 128);
    for (const auto bad : {"", "-128", "1e2", "128x", "2147483648"}) {
        CHECK(!opts.set("--kv-tail", bad).empty());
    }
    for (const auto bad : {"1", "129", "2176"}) {
        CHECK(opts.set("--kv-tail", bad).empty() && !opts.resolve(2048, "cuda", cfg).empty());
    }
    CHECK(opts.set("--kv-tail", "2048").empty() && opts.resolve(2048, "cuda", cfg).empty());
    CHECK(cfg.ring_rows(2048) == 2048);
    CHECK(opts.set("--kv-kvarn-iters", "12").empty() && !opts.resolve(2048, "cuda", cfg).empty());

    nc::hparams hp;
    hp.n_layer = 2;
    hp.head_count_kv = {0, 1};
    hp.head_dim = hp.value_dim = 256;
    hp.idx_n_head = 4;
    hp.idx_head_dim = 128;
    hp.idx_top_k = 2048;
    std::set<std::string> identities;
    std::ostringstream pairs;
    for (int k = 1; k <= 9; ++k) {
        for (int v = 1; v <= 9; ++v) {
            const bool valid = k >= 2 && k <= 8 && v >= 2 && v <= 8;
            CHECK(nc::kvarn_pair(k, v) == valid);
            if (!valid) { continue; }
            pairs << (k == 2 && v == 2 ? "" : ",") << "[" << k << "," << v << "]";
            CHECK(opts.set("--v", "kvarn" + std::to_string(v)).empty());
            CHECK(opts.set("--k", "kvarn" + std::to_string(k)).empty());
            for (int fit : {8, 16}) {
                CHECK(opts.set("--kv-kvarn-iters", std::to_string(fit)).empty());
                for (int tail : {0, 128, 512, 1024, 1792, 2048}) {
                    CHECK(opts.set("--kv-tail", std::to_string(tail)).empty());
                    CHECK(opts.resolve(8192, "cuda", cfg).empty());
                    CHECK(cfg.k_bits == k && cfg.v_bits == v && cfg.fit_iters == fit && cfg.tail == tail);
                    CHECK(nc::kv_validate_shape(cfg, hp).empty());
                    CHECK(identities.insert(cfg.identity()).second);
                    const auto ring = cfg.ring_rows(8192);
                    CHECK(ring == tail + 256);
                    const auto b = cfg.bytes(129, ring);
                    CHECK(b.k == 4u * (768 + 2048 * k) && b.v == 4u * (768 + 2048 * v));
                    CHECK(b.index == 129 * 136 && b.fp16_k == 512u * ring && b.fp16_v == b.fp16_k);
                    CHECK(cfg.bytes(524288, 0).total() == 524288ull * (160 + 32 * (k + v)));
                }
            }
        }
    }
    CHECK(identities.size() == 588);
    const nc::kv_config k7v7{"kvarn", 7, 7, 1024, 16};
    const auto packed = k7v7.bytes(32768, k7v7.ring_rows(32768, 8));
    CHECK(8 * (nc::kv_config{"q8"}.bytes(32768, 0).total() - packed.total()) == (8ull << 20));
    hp.head_dim = 128;
    CHECK(!nc::kv_validate_shape(cfg, hp).empty());
    std::ostringstream caps;
    nc::kv_capabilities(caps, true);
    CHECK(caps.str().find("\"kvarn_pairs\":[" + pairs.str() + "]}") != std::string::npos);
    std::cout << "PASS 49 ordered pairs, " << identities.size() << " configurations\n";
}
