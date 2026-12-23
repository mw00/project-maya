// Project Maya - nemochonk
// Exercise extended state through the public CUDA backend, including MTP's one-row lag.
#include "nc_cuda.h"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using bytes = std::vector<uint8_t>;
using tokens = std::vector<int32_t>;

void check(bool ok, const std::string & what) {
    if (!ok) { throw std::runtime_error(what); }
}

template<class F>
void reject(const char * what, F fn) {
    try {
        fn();
    } catch (const nc::error &) {
        return;
    }
    throw std::runtime_error(std::string("accepted ") + what);
}

bytes save(nc::backend & be, int seq) {
    bytes out;
    be.seq_write(seq, out);
    return out;
}

std::vector<float> append(nc::backend & be, int seq, const tokens & ids) {
    std::vector<float> logits;
    nc::append_options opt;
    opt.logits_out = &logits;
    const nc::seq_input input{(int64_t) ids.size(), ids.data(), nullptr};
    check(be.append(seq, input, opt).n_done == input.n, "incomplete append");
    check(logits.size() == be.info().n_vocab && !logits.empty(), "missing logits");
    for (float x : logits) { check(std::isfinite(x), "nonfinite logits"); }
    return logits;
}

struct continuation {
    tokens drafts;
    std::vector<float> logits;
};

continuation resume(nc::backend & be, int seq) {
    continuation out;
    if (be.info().mtp) {
        be.draft(seq, 31, 3, 0.0f, out.drafts);
        check(out.drafts.size() == 3, "missing MTP drafts");
    }
    // Close the open group with a different token, then read across the boundary.
    out.logits = append(be, seq, {31});
    const auto next = append(be, seq, {30, 29});
    out.logits.insert(out.logits.end(), next.begin(), next.end());
    return out;
}

void compare(const std::string & label, const continuation & a, const continuation & b) {
    check(a.drafts == b.drafts, label + " changed MTP drafts");
    check(a.logits.size() == b.logits.size() &&
          std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float)) == 0,
          label + " changed logits");
}

struct snapshot {
    bytes seq, rp;
};

void reject_incompatible(const nc::model & model, nc::cuda_backend_options opt, const snapshot & saved) {
    // Swapping K and V preserves the combined tile size.
    for (const nc::kv_config & cfg : {nc::kv_config{"kvarn", 3, 4, 128, 16},
                                      nc::kv_config{"kvarn", 4, 3, 256, 16},
                                      nc::kv_config{"kvarn", 4, 3, 128, 8}}) {
        opt.kv_cfg = cfg;
        auto be = nc::make_cuda_backend(model, opt);
        const int s = be->seq_new();
        append(*be, s, {1, 2, 3});
        const auto before = save(*be, s);
        reject("incompatible sequence", [&] { be->seq_read(s, saved.seq.data(), saved.seq.size()); });
        reject("incompatible restore point", [&] { be->rp_read(saved.rp.data(), saved.rp.size()); });
        check(save(*be, s) == before, "incompatible read mutated live sequence");
        be->seq_free(s);
        std::cout << "PASS rejected " << cfg.identity() << " mismatch\n";
    }
}

snapshot run(const nc::model & model, const nc::cuda_backend_options & opt) {
    auto owner = nc::make_cuda_backend(model, opt);
    auto & be = *owner;
    const auto & info = be.info();
    std::cout << info.description << std::endl;
    check(be.state_io() && info.kv_type == opt.kv_cfg.identity() && info.mtp == opt.mtp, "wrong backend");
    check((info.description.find("/stream 256,") != std::string::npos) == (opt.kv_streaming == "on"),
          "wrong streaming route");
    if (opt.devices.size() == 2) {
        check(info.description.find("tensor-parallel (TP=2") != std::string::npos, "TP inactive");
    }

    // Both lengths end one row before a seal. The suffix wraps the ring
    // repeatedly, overwriting the original open group.
    constexpr int cut = 383, end = 5119;
    tokens prefix(cut), suffix(end - cut);
    for (int i = 0; i < cut; ++i) { prefix[i] = 1 + i * 7 % 29; }
    for (int i = 0; i < end - cut; ++i) { suffix[i] = 1 + i * 11 % 29; }
    const int src = be.seq_new(), dst = be.seq_new();
    append(be, dst, prefix);
    const auto original = save(be, dst);
    const auto fresh = resume(be, dst);

    append(be, src, prefix);
    const auto rp = be.rp_take(src);
    snapshot saved;
    be.rp_write(rp.id, saved.rp);
    check(rp.pos == cut && rp.bytes == saved.rp.size() && be.rp_bytes_at(cut) == rp.bytes,
          "restore point size or position mismatch");
    be.rp_free(rp.id);
    append(be, src, suffix);
    // Consume the copy before any save or draft can synchronize the devices.
    be.seq_copy(src, dst);
    const auto immediate = append(be, dst, {31});
    be.seq_copy(src, dst);
    saved.seq = save(be, src);
    check(be.seq_len(dst) == end && save(be, dst) == saved.seq, "wrapped copy changed state");
    const auto baseline = resume(be, src);
    check(std::memcmp(immediate.data(), baseline.logits.data(), immediate.size() * sizeof(float)) == 0,
          "immediate append after copy changed logits");
    compare("slot copy", baseline, resume(be, dst));

    be.seq_clear(dst);
    append(be, dst, {9, 8, 7});
    const auto before = save(be, dst);
    reject("truncated sequence", [&] { be.seq_read(dst, saved.seq.data(), saved.seq.size() - 1); });
    reject("truncated restore point", [&] { be.rp_read(saved.rp.data(), saved.rp.size() - 1); });
    check(save(be, dst) == before, "truncated read mutated live sequence");
    be.seq_read(dst, saved.seq.data(), saved.seq.size());
    check(be.seq_len(dst) == end && save(be, dst) == saved.seq, "full import changed state");
    compare("full import", baseline, resume(be, dst));

    const auto imported = be.rp_read(saved.rp.data(), saved.rp.size());
    check(imported.pos == cut, "wrong imported position");
    be.seq_restore(dst, imported.id);
    be.rp_free(imported.id);
    check(be.seq_len(dst) == cut && save(be, dst) == original, "deep rewind changed prefix state");
    compare("deep rewind", fresh, resume(be, dst));
    be.seq_free(dst);
    be.seq_free(src);
    std::cout << "PASS wrapped copy, serialization and deep rewind (" << saved.seq.size() << " bytes)\n";
    return saved;
}
} // namespace

int main(int argc, char ** argv) try {
    const bool tp = argc == 3 && std::string(argv[2]) == "--tp";
    if (argc != 2 && !tp) {
        std::cerr << "usage: nc_test_kvarn_state <tiny-kvarn-mtp.gguf> [--tp]\n";
        return 2;
    }
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && count < (tp ? 2 : 1))) {
        std::cerr << "Insufficient CUDA devices\n";
        return 77;
    }
    check(status == cudaSuccess, cudaGetErrorString(status));
    const auto model = nc::model::load(argv[1]);
    check(model->has_mtp(), "fixture needs inline MTP");
    nc::cuda_backend_options opt;
    opt.devices = {0};
    if (tp) { opt.devices.push_back(1); }
    opt.n_ctx = 8192;
    opt.n_seq_max = 2;
    opt.n_ubatch = 256;
    opt.repeatable = true;
    opt.kv = "kvarn";
    opt.kv_cfg = {"kvarn", 4, 3, 128, 16};
    opt.kv_streaming = "off";
    const auto saved = run(*model, opt);
    if (!tp) { reject_incompatible(*model, opt, saved); }
    opt.kv_streaming = "on";
    opt.kv_resident = 256;
    opt.mtp = true;
    run(*model, opt);
    opt.kv = "q8+pt";
    opt.kv_cfg = {"q8", 0, 0, 128, 16};
    run(*model, opt);
    return 0;
} catch (const std::exception & e) {
    std::cerr << "nc_test_kvarn_state: FAIL: " << e.what() << "\n";
    return 1;
}
