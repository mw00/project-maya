// Project Maya - nemochonk
//
// MTP parity and speculative decoding tests on CPU and CUDA:
//   - model loading (inline MTP and sidecar mtp-*.gguf auto-discovery / explicit --mtp)
//   - CPU vs CUDA draft_row logits parity (every logit across n_vocab)
//   - CPU vs CUDA draft_p greedy token and p_top parity
//   - spec_decoder greedy decode parity: MTP on vs MTP off (exact token identity)
//   - restore point rollback (rp_take / seq_restore) with MTP active
#include "nc_backend.h"
#include "nc_draft.h"
#include "nc_model.h"
#include "nc_sampler.h"

#if defined(NC_WITH_CUDA) || defined(NC_WITH_HIP) || defined(NC_WITH_SYCL)
#include "nc_cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

std::vector<int32_t> run_decode(nc::backend & be, const std::vector<int32_t> & prompt, int n_new, bool use_mtp,
                                int32_t window, nc::draft_stats * stats_out = nullptr) {
    const uint32_t V = be.info().n_vocab;
    const int32_t  seq = be.seq_new();
    std::vector<float> logits;
    nc::seq_input in;
    in.n      = (int64_t) prompt.size();
    in.tokens = prompt.data();
    nc::append_options ao;
    ao.logits     = nc::logits_mode::last;
    ao.logits_out = &logits;
    be.append(seq, in, ao);

    std::vector<int32_t> live = prompt;
    nc::sampler smp((int32_t) V);
    nc::sampling_params sp;
    sp.temperature = 0.0f;
    smp.reset(sp, 1);
    smp.accept(prompt.data(), prompt.size());

    std::vector<uint8_t> end_mask(V, 0);
    std::vector<int32_t> out;
    nc::decode_setup ds;
    ds.be           = &be;
    ds.seq          = seq;
    ds.live         = &live;
    ds.smp          = &smp;
    ds.end_mask     = end_mask.data();
    ds.prompt       = prompt.data();
    ds.n_prompt     = prompt.size();
    ds.max_new      = n_new;
    ds.stat_every   = 0;
    ds.draft.mtp    = use_mtp;
    ds.draft.lookup = false;
    ds.draft.window = window;
    ds.draft.n_min  = use_mtp ? (window - 1) : 0;
    ds.draft.min_p  = 0.0f;
    ds.emit         = [&](const std::string & s) {
        if (s.size() > 2 && s[0] == 'T' && s[1] == ' ') {
            out.push_back((int32_t) std::atoi(s.c_str() + 2));
        }
    };
    nc::spec_decoder dec(ds);
    dec.begin(logits.data());
    while (!dec.done()) {
        dec.round();
    }
    dec.settle();
    if (stats_out) {
        *stats_out = dec.stats();
    }
    be.seq_free(seq);
    return out;
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float mx = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

bool check_backend(const std::string & label, nc::backend & be, const std::vector<int32_t> & prompt,
                   std::vector<float> & draft_row0_out, std::vector<int32_t> & draft_ids_out) {
    if (!be.info().mtp) {
        std::cerr << label << ": info().mtp is false\n";
        return false;
    }
    // 1. Compare MTP on vs MTP off greedy decode
    const auto plain = run_decode(be, prompt, 12, false, 1);
    nc::draft_stats st;
    const auto spec  = run_decode(be, prompt, 12, true, 4, &st);
    if (plain != spec) {
        std::cerr << label << ": MTP greedy tokens differ from plain decode!\n";
        return false;
    }
    if (st.offered[(int) nc::draft_source::mtp] == 0) {
        std::cerr << label << ": expected MTP drafts offered > 0\n";
        return false;
    }
    std::cout << label << ": greedy parity ok (12 tokens, mtp offered=" << st.offered[(int) nc::draft_source::mtp]
              << ", kept=" << st.kept[(int) nc::draft_source::mtp] << ")\n";

    // 2. Check draft_row + draft_p + rp_take/seq_restore
    const int32_t seq = be.seq_new();
    std::vector<float> lg;
    nc::seq_input in;
    in.n      = (int64_t) prompt.size();
    in.tokens = prompt.data();
    nc::append_options ao;
    ao.logits     = nc::logits_mode::last;
    ao.logits_out = &lg;
    be.append(seq, in, ao);

    const int32_t next_tok = (int32_t) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    float p_top0 = 0.0f;
    if (!be.draft_row(seq, next_tok, true, draft_row0_out, p_top0)) {
        std::cerr << label << ": draft_row returned false\n";
        return false;
    }
    std::vector<float> p_vec;
    const int32_t nd = be.draft_p(seq, next_tok, 3, 0.0f, draft_ids_out, p_vec);
    if (nd != 3 || draft_ids_out.empty() || std::fabs(p_vec[0] - p_top0) > 1e-5f) {
        std::cerr << label << ": draft_p mismatch (nd=" << nd << ", p0=" << (p_vec.empty() ? -1.0f : p_vec[0])
                  << " vs " << p_top0 << ")\n";
        return false;
    }

    // Check restore point rollback keeps draft_row identical
    const nc::restore_point rp = be.rp_take(seq);
    int32_t extra = next_tok;
    nc::seq_input in2;
    in2.n      = 1;
    in2.tokens = &extra;
    nc::append_options ao2;
    ao2.logits = nc::logits_mode::none;
    be.append(seq, in2, ao2);
    be.seq_restore(seq, rp.id);
    be.rp_free(rp.id);

    std::vector<float> row_after;
    float p_after = 0.0f;
    if (!be.draft_row(seq, next_tok, true, row_after, p_after) ||
        max_abs_diff(draft_row0_out, row_after) > 1e-5f) {
        std::cerr << label << ": draft_row changed after rp_take/seq_restore (diff="
                  << max_abs_diff(draft_row0_out, row_after) << ")\n";
        return false;
    }
    be.seq_free(seq);
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "usage: nc_test_mtp <model.gguf> [mtp.gguf] [--dump-row FILE] [--expect-dedup] "
                     "[--expect-distinct] [--expect-native-mtp] [--expect-fail [SUBSTR]] [--cpu-only]\n";
        return 2;
    }
    nc::model_load_options opt;
    std::string dump_row;
    bool expect_dedup      = false;
    bool expect_distinct   = false;
    bool expect_native_mtp = false;
    bool expect_fail       = false;
    bool cpu_only          = false;
    std::string expect_fail_substr;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dump-row" && i + 1 < argc) {
            dump_row = argv[++i];
        } else if (arg == "--expect-dedup") {
            expect_dedup = true;
        } else if (arg == "--expect-distinct") {
            expect_distinct = true;
        } else if (arg == "--expect-native-mtp") {
            expect_native_mtp = true;
        } else if (arg == "--expect-fail") {
            expect_fail = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                expect_fail_substr = argv[++i];
            }
        } else if (arg == "--cpu-only") {
            cpu_only = true;
        } else if (opt.mtp_path.empty()) {
            opt.mtp_path = arg;
        }
    }
    opt.require_mtp = true;
    if (expect_fail) {
        try {
            (void) nc::model::load(argv[1], opt);
            std::cerr << "expected model load to fail, but it succeeded\n";
            return 1;
        } catch (const nc::error & e) {
            const std::string msg = e.what();
            if (!expect_fail_substr.empty() && msg.find(expect_fail_substr) == std::string::npos) {
                std::cerr << "expected error containing '" << expect_fail_substr << "', got: " << msg << "\n";
                return 1;
            }
            std::cout << "nc_test_mtp: expected failure observed (" << msg << ")\n";
            return 0;
        }
    }
    std::unique_ptr<nc::model> m = nc::model::load(argv[1], opt);
    if (!m->has_mtp()) {
        std::cerr << "model has no MTP\n";
        return 1;
    }
    if (expect_native_mtp) {
        const nc::layer_tensors & mtp_l = m->layers[m->hp.n_layer];
        if (!mtp_l.attn_norm || mtp_l.attn_norm->name != "mtp_layers.0.attention_norm.weight" ||
            !mtp_l.nextn_eh_proj || mtp_l.nextn_eh_proj->name != "mtp_linear.weight") {
            std::cerr << "expected native Mistral MTP layer tensors to be loaded\n";
            return 1;
        }
    }
    if (expect_dedup && (m->mtp_token_embd != m->token_embd || m->mtp_output != m->output)) {
        std::cerr << "expected identical or inherited sidecar token_embd/output to share trunk tensors (#2052)\n";
        return 1;
    }
    if (expect_distinct && (m->mtp_token_embd == m->token_embd || m->mtp_output != m->output)) {
        std::cerr << "expected perturbed sidecar token_embd to stay distinct while identical output deduplicates (#2052)\n";
        return 1;
    }

    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5};
    nc::cpu_backend_options copt;
    copt.n_ctx = 64;
    copt.kv    = "f32";
    copt.mtp   = true;
    auto cpu_be = nc::make_cpu_backend(*m, copt);

    std::vector<float>   cpu_row;
    std::vector<int32_t> cpu_drafts;
    if (!check_backend("cpu", *cpu_be, prompt, cpu_row, cpu_drafts)) {
        return 1;
    }
    if (!dump_row.empty()) {
        std::FILE * f = std::fopen(dump_row.c_str(), "wb");
        if (!f) {
            std::cerr << "cannot write " << dump_row << "\n";
            return 1;
        }
        std::fwrite(cpu_row.data(), sizeof(float), cpu_row.size(), f);
        std::fclose(f);
    }

#if defined(NC_WITH_CUDA) || defined(NC_WITH_HIP) || defined(NC_WITH_SYCL)
    if (!cpu_only) {
#if defined(NC_WITH_HIP)
        const char * gpu_label = "hip";
#elif defined(NC_WITH_SYCL)
        const char * gpu_label = "sycl";
#else
        const char * gpu_label = "cuda";
#endif
        nc::cuda_backend_options gopt;
        gopt.devices = {0};
        gopt.n_ctx   = 64;
        gopt.kv      = "f32";
        gopt.mtp     = true;
        auto gpu_be = nc::make_cuda_backend(*m, gopt);

        std::vector<float>   gpu_row;
        std::vector<int32_t> gpu_drafts;
        if (!check_backend(gpu_label, *gpu_be, prompt, gpu_row, gpu_drafts)) {
            return 1;
        }
        const float diff = max_abs_diff(cpu_row, gpu_row);
        std::cout << "cpu vs " << gpu_label << " mtp draft_row maxdiff=" << diff << "\n";
        if (diff > 1e-3f || cpu_drafts != gpu_drafts) {
            std::cerr << "CPU vs " << gpu_label << " MTP parity failed! diff=" << diff << "\n";
            return 1;
        }
    }
#else
    (void) cpu_only;
#endif
    std::cout << "nc_test_mtp: PASS\n";
    return 0;
}
