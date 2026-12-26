// Project Maya - nemochonk
//
// Invariant and regression tests for TP MTP full-logits plumbing (issue #1926):
//   - Verifies TP MTP graph key (mode_k) separates want_full_logits=false (greedy)
//     from want_full_logits=true (sampled/nucleus/full-row) with zero collisions.
//   - Verifies src/nemochonk/gpu/nc_gpu_backend.cu plumbs want_full_logits through
//     run_mtp_batch_tp -> mtp_graphs_ key -> run_mtp_batch_tp_impl (both graph
//     capture and eager paths), guards gemv_bf16_output_fused_cuda_kernel<true>
//     with !want_full_logits, passes want_full_logits=true at all TP callers that
//     read ws.logits (draft_nucleus and draft_row), and keeps want_full_logits=false
//     at greedy TP draft_p callers.
//   - Audits every gemv_bf16_output_fused_cuda_kernel call site in nc_gpu_backend.cu
//     so no fused kernel skips writing ws.logits when a caller needs full logits.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * name, const std::string & detail = "") {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s%s%s\n", name, detail.empty() ? "" : " (",
                     detail.empty() ? "" : (detail + ")").c_str());
    }
}

struct TpMtpGraphKeyModel {
    uintptr_t seq     = 0;
    int       T       = 0;
    uint8_t   use_sel = 0;
    uint8_t   flag_k  = 0;
    uint8_t   mode_k  = 0;
    uint8_t   ablate  = 0;
    uint8_t   kv_mode = 0;

    bool operator<(const TpMtpGraphKeyModel & o) const {
        if (seq != o.seq) { return seq < o.seq; }
        if (T != o.T) { return T < o.T; }
        if (use_sel != o.use_sel) { return use_sel < o.use_sel; }
        if (flag_k != o.flag_k) { return flag_k < o.flag_k; }
        if (mode_k != o.mode_k) { return mode_k < o.mode_k; }
        if (ablate != o.ablate) { return ablate < o.ablate; }
        return kv_mode < o.kv_mode;
    }
};

uint8_t encode_tp_mtp_mode_k(bool want_logits, bool want_top, bool want_full_logits) {
    return static_cast<uint8_t>((want_logits ? 1 : 0) |
                                (want_top ? 2 : 0) |
                                (want_full_logits ? 4 : 0));
}

void test_graph_key_separation() {
    std::set<uint8_t> modes;
    std::map<TpMtpGraphKeyModel, int> graph_map;
    int next_id = 1;
    for (int wl = 0; wl <= 1; ++wl) {
        for (int wt = 0; wt <= 1; ++wt) {
            for (int wf = 0; wf <= 1; ++wf) {
                const uint8_t mk = encode_tp_mtp_mode_k(wl != 0, wt != 0, wf != 0);
                modes.insert(mk);
                TpMtpGraphKeyModel key{0x1000u, 1, 0u, 3u, mk, 0u, 1u};
                auto res = graph_map.emplace(key, next_id++);
                check(res.second, "all (want_logits, want_top, want_full_logits) graph keys must be unique");
            }
        }
    }
    check(modes.size() == 8u, "mode_k must span 8 distinct values across 3 booleans");

    const TpMtpGraphKeyModel greedy_key{0x1000u, 1, 0u, 3u, encode_tp_mtp_mode_k(true, true, false), 0u, 1u};
    const TpMtpGraphKeyModel sampled_key{0x1000u, 1, 0u, 3u, encode_tp_mtp_mode_k(true, true, true), 0u, 1u};
    check(greedy_key.mode_k != sampled_key.mode_k, "greedy and sampled TP MTP mode_k must differ");
    check(graph_map.at(greedy_key) != graph_map.at(sampled_key),
          "greedy and sampled TP MTP entries must not collide in mtp_graphs_");
}

std::filesystem::path find_backend_source() {
#ifdef NC_REPO_ROOT
    {
        const std::filesystem::path p = std::filesystem::path(NC_REPO_ROOT) / "src" / "nemochonk" / "gpu" / "nc_gpu_backend.cu";
        if (std::filesystem::exists(p)) { return p; }
    }
#endif
    const std::filesystem::path from_file =
        std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() / "src" / "nemochonk" / "gpu" / "nc_gpu_backend.cu";
    if (std::filesystem::exists(from_file)) { return from_file; }
    return std::filesystem::path("src") / "nemochonk" / "gpu" / "nc_gpu_backend.cu";
}

// Extract a brace-balanced function body starting at signature needle.
std::string extract_function(const std::string & src, const std::string & needle) {
    const size_t pos = src.find(needle);
    if (pos == std::string::npos) { return {}; }
    const size_t brace0 = src.find('{', pos);
    if (brace0 == std::string::npos) { return {}; }
    int depth = 0;
    bool in_str = false;
    bool in_char = false;
    bool in_line_cmt = false;
    bool in_block_cmt = false;
    for (size_t i = brace0; i < src.size(); ++i) {
        const char c = src[i];
        const char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
        if (in_line_cmt) {
            if (c == '\n') { in_line_cmt = false; }
            continue;
        }
        if (in_block_cmt) {
            if (c == '*' && next == '/') { in_block_cmt = false; ++i; }
            continue;
        }
        if (in_str) {
            if (c == '\\') { ++i; continue; }
            if (c == '"') { in_str = false; }
            continue;
        }
        if (in_char) {
            if (c == '\\') { ++i; continue; }
            if (c == '\'') { in_char = false; }
            continue;
        }
        if (c == '/' && next == '/') { in_line_cmt = true; ++i; continue; }
        if (c == '/' && next == '*') { in_block_cmt = true; ++i; continue; }
        if (c == '"') { in_str = true; continue; }
        if (c == '\'') { in_char = true; continue; }
        if (c == '{') { ++depth; }
        else if (c == '}') {
            --depth;
            if (depth == 0) {
                return src.substr(pos, i - pos + 1);
            }
        }
    }
    return {};
}

// Extract every call expression `callee(...)` inside a text region.
std::vector<std::string> extract_calls(const std::string & body, const std::string & callee) {
    std::vector<std::string> calls;
    size_t pos = 0;
    while ((pos = body.find(callee, pos)) != std::string::npos) {
        const size_t lparen = pos + callee.size();
        if (lparen >= body.size() || body[lparen] != '(') {
            pos = lparen;
            continue;
        }
        if (pos > 0) {
            const char prev = body[pos - 1];
            if ((prev >= 'a' && prev <= 'z') || (prev >= 'A' && prev <= 'Z') ||
                (prev >= '0' && prev <= '9') || prev == '_') {
                pos = lparen;
                continue;
            }
        }
        int depth = 0;
        size_t i = lparen;
        for (; i < body.size(); ++i) {
            if (body[i] == '(') { ++depth; }
            else if (body[i] == ')') {
                --depth;
                if (depth == 0) {
                    calls.push_back(body.substr(pos, i - pos + 1));
                    ++i;
                    break;
                }
            }
        }
        pos = i;
    }
    return calls;
}

void test_backend_source_invariants() {
    const std::filesystem::path src_path = find_backend_source();
    std::ifstream ifs(src_path, std::ios::in | std::ios::binary);
    check(ifs.good(), "open src/nemochonk/gpu/nc_gpu_backend.cu", src_path.string());
    if (!ifs.good()) { return; }

    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string src = oss.str();

    // 1. run_mtp_batch_tp_impl signature and !want_full_logits guard
    const std::string impl_fn = extract_function(src, "uint32_t run_mtp_batch_tp_impl(");
    check(!impl_fn.empty(), "locate run_mtp_batch_tp_impl");
    if (!impl_fn.empty()) {
        const size_t hdr_end = impl_fn.find('{');
        const std::string hdr = impl_fn.substr(0, hdr_end);
        check(hdr.find("bool want_full_logits = false") != std::string::npos,
              "run_mtp_batch_tp_impl declares bool want_full_logits = false");

        const size_t fused_pos = impl_fn.find("gemv_bf16_output_fused_cuda_kernel<true>");
        check(fused_pos != std::string::npos,
              "run_mtp_batch_tp_impl retains fused BF16 CUDA output kernel for greedy path");
        if (fused_pos != std::string::npos) {
            const size_t win_start = (fused_pos > 260u) ? (fused_pos - 260u) : 0u;
            const std::string guard = impl_fn.substr(win_start, fused_pos - win_start);
            check(guard.find("want_top && !want_full_logits") != std::string::npos,
                  "run_mtp_batch_tp_impl guards fused BF16 output kernel with want_top && !want_full_logits");
        }
    }

    // 2. run_mtp_batch_tp signature, graph key separation, and forwarding
    const std::string tp_fn = extract_function(src, "void run_mtp_batch_tp(");
    check(!tp_fn.empty(), "locate run_mtp_batch_tp");
    if (!tp_fn.empty()) {
        const size_t hdr_end = tp_fn.find('{');
        const std::string hdr = tp_fn.substr(0, hdr_end);
        check(hdr.find("bool want_full_logits = false") != std::string::npos,
              "run_mtp_batch_tp declares bool want_full_logits = false");

        const size_t mode_pos = tp_fn.find("mode_k");
        const size_t map_pos  = tp_fn.find("mtp_graphs_.find(");
        check(mode_pos != std::string::npos && map_pos != std::string::npos && mode_pos < map_pos,
              "run_mtp_batch_tp computes mode_k before mtp_graphs_.find");
        if (mode_pos != std::string::npos && map_pos != std::string::npos && mode_pos < map_pos) {
            const std::string key_block = tp_fn.substr(mode_pos, map_pos - mode_pos);
            check(key_block.find("want_full_logits") != std::string::npos,
                  "run_mtp_batch_tp includes want_full_logits in mode_k for mtp_graphs_ key");
        }

        const auto impl_calls = extract_calls(tp_fn, "run_mtp_batch_tp_impl");
        check(impl_calls.size() == 2u, "run_mtp_batch_tp calls run_mtp_batch_tp_impl twice (graph + eager)",
              "found=" + std::to_string(impl_calls.size()));
        for (size_t i = 0; i < impl_calls.size(); ++i) {
            check(impl_calls[i].find("want_full_logits") != std::string::npos,
                  "run_mtp_batch_tp forwards want_full_logits to run_mtp_batch_tp_impl",
                  "call_index=" + std::to_string(i));
        }
    }

    // 3. draft_p (greedy TP callers): keep want_full_logits=false
    const std::string draft_p_fn = extract_function(src, "int32_t draft_p(");
    check(!draft_p_fn.empty(), "locate draft_p");
    if (!draft_p_fn.empty()) {
        const auto calls = extract_calls(draft_p_fn, "run_mtp_batch_tp");
        check(calls.size() == 2u, "draft_p has 2 run_mtp_batch_tp call sites",
              "found=" + std::to_string(calls.size()));
        for (size_t i = 0; i < calls.size(); ++i) {
            check(calls[i].find("/*want_full_logits=*/false") != std::string::npos,
                  "draft_p greedy TP caller passes /*want_full_logits=*/false",
                  "call_index=" + std::to_string(i));
        }
    }

    // 4. draft_row (TP caller reading ws.logits): must pass want_full_logits=true
    const std::string draft_row_fn = extract_function(src, "bool draft_row(");
    check(!draft_row_fn.empty(), "locate draft_row");
    if (!draft_row_fn.empty()) {
        const auto calls = extract_calls(draft_row_fn, "run_mtp_batch_tp");
        check(calls.size() == 1u, "draft_row has 1 run_mtp_batch_tp call site",
              "found=" + std::to_string(calls.size()));
        for (size_t i = 0; i < calls.size(); ++i) {
            check(calls[i].find("/*want_full_logits=*/true") != std::string::npos,
                  "draft_row TP caller passes /*want_full_logits=*/true");
        }
    }

    // 5. draft_nucleus (TP callers followed by extract_nucleus_rows): must pass want_full_logits=true
    const std::string draft_nuc_fn = extract_function(src, "bool draft_nucleus(");
    check(!draft_nuc_fn.empty(), "locate draft_nucleus");
    if (!draft_nuc_fn.empty()) {
        const auto calls = extract_calls(draft_nuc_fn, "run_mtp_batch_tp");
        check(calls.size() == 2u, "draft_nucleus has 2 run_mtp_batch_tp call sites",
              "found=" + std::to_string(calls.size()));
        for (size_t i = 0; i < calls.size(); ++i) {
            check(calls[i].find("/*want_full_logits=*/true") != std::string::npos,
                  "draft_nucleus TP caller passes /*want_full_logits=*/true",
                  "call_index=" + std::to_string(i));
        }
    }

    // 6. Global audit of EVERY gemv_bf16_output_fused_cuda_kernel launch in nc_gpu_backend.cu
    size_t pos = 0;
    int n_online_true = 0;
    int n_online_false = 0;
    const std::string tok = "gemv_bf16_output_fused_cuda_kernel<";
    while ((pos = src.find(tok, pos)) != std::string::npos) {
        const size_t arg_start = pos + tok.size();
        const size_t win_start = (pos > 280u) ? (pos - 280u) : 0u;
        const std::string ctx = src.substr(win_start, pos - win_start);
        if (src.compare(arg_start, 4, "true") == 0) {
            ++n_online_true;
            check(ctx.find("!want_full_logits") != std::string::npos,
                  "every gemv_bf16_output_fused_cuda_kernel<true> launch must be guarded by !want_full_logits",
                  "site=" + std::to_string(n_online_true));
        } else if (src.compare(arg_start, 5, "false") == 0) {
            ++n_online_false;
            check(ctx.find("want_argmax") != std::string::npos,
                  "every gemv_bf16_output_fused_cuda_kernel<false> launch must be guarded by want_argmax",
                  "site=" + std::to_string(n_online_false));
        }
        pos = arg_start;
    }
    check(n_online_true == 3, "expected 3 gemv_bf16_output_fused_cuda_kernel<true> launch sites (one in draft_batch)",
          "found=" + std::to_string(n_online_true));
    check(n_online_false == 2, "expected 2 gemv_bf16_output_fused_cuda_kernel<false> launch sites",
          "found=" + std::to_string(n_online_false));
}

}  // namespace

int main() {
    test_graph_key_separation();
    test_backend_source_invariants();

    if (g_fail > 0) {
        std::fprintf(stderr, "nc_test_tp_mtp_logits: %d passed, %d failed\n", g_pass, g_fail);
        return 1;
    }
    std::printf("nc_test_tp_mtp_logits: PASS (%d checks)\n", g_pass);
    return 0;
}
