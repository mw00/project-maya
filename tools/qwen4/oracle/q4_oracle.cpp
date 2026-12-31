// Project Maya - qwen4moe
//
// q4_oracle.cpp: the llama.cpp oracle of the qwen4moe tests.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
//
// The program links libllama of that commit (a CPU build) and runs a tiny Qwen4 MoE GGUF (arch qwen4exp) with pinned
// settings. It writes Q4O1 dumps (format: tests/maya-core/q4o.h) that the qwen4moe tests compare against:
//   batch    the fixed 40-token prompt in one ubatch, logits at every position; with --intermediates, the tensors the
//            eval callback sees (MoE router choices, QSA selections, per-layer activations)
//   decode   prefill 16 tokens in one batch, then one token per decode
//   chunked  n_batch = n_ubatch = 5, the prompt in 8 decodes of 5 tokens
//   seq2     two sequences (ids 0 and 1, different tokens) in one batch, then single-token steps on both
//   mtp      the MTP head in a LLAMA_CONTEXT_TYPE_MTP context, fed the way common/speculative.cpp (draft-mtp) feeds it
//   state    llama_state_seq_get_data after a one-ubatch prefill, restored into a fresh context, 4 more decodes
//   long     a 64-token prompt (the 40 and a second turn) in one ubatch, logits at every position; with
//            --intermediates, the records of every position (MoE router, QSA selection, PLE)
//   cut      a draft of 8 tokens after a prefill of 40, then llama_memory_seq_rm with the cut inside a QSA pool
//            (n_rs_seq 8: llama.cpp's rollback of the last ubatch), and other tokens; also the same tokens without the
//            cut in a fresh context; the QSA records (indexer_score, indexer_top_k) of the tail's first call
// and, with --tokenize, the tokenizer cases as JSON. tests/maya-core/oracle/README.md documents every record.
//
// With --prompt-ids NAME=FILE (any qwen4exp file, e.g. the real model; tests/maya-core/real_oracle/README.md) it
// runs given token ids instead of the fixed prompt: a greedy continuation (the prompt in one call, then one token per
// call, argmax each time), then the prompt and the continuation teacher-forced in one ubatch with logits at every
// position. Every logits row is written as raw f32 to DIR/NAME/, with a small NAME.q4o of the ids and settings.
//
// Settings (fixed unless an option changes them): CPU only, F32 K and V cache (the QSA indexer cache takes type_k),
// flash attention off, 2 threads, n_ctx 256, no weight repacking (use_extra_bufts = false), and
// LLAMA_ATTN_ROT_DISABLE=1 (it only matters for a quantised cache). Every run is deterministic for a given machine
// and build: running it twice gives the same bytes.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include "q4o.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------------------------------------------------
// fixed inputs (the README lists them with their text)

// tokenized with parse_special = true and add_special = false; checked against the model's tokenizer at start-up
const char * const k_prompt_text =
    "<|im_start|>user\nThe quick brown fox jumps.<|im_end|>\n<|im_start|>assistant\n"
    "I see <|vision_start|><|image_pad|><|vision_end|> in 2026, ok!";

const std::vector<llama_token> k_prompt = {
    557, 84, 326, 198, 319, 336, 466, 300, 81, 390, 77, 287, 391, 554, 82, 13, 558, 198, 557, 289,
    395, 443, 198, 40, 339, 68, 220, 565, 568, 566, 368, 220, 17, 15, 17, 21, 11, 416, 74, 0,
};
constexpr int k_prompt_eos_pos   = 16;  // the PLE EOS token (558, <|im_end|>), except in q4tiny-conv (see below)
constexpr int k_prompt_image_pos = 28;  // the image token (568, <|image_pad|>), fed as a plain token id

// the second sequence of the seq2 run
const char * const k_seq1_text = "def add(a, b):\n    return a+";
const std::vector<llama_token> k_seq1 = { 448, 259, 67, 67, 7, 64, 11, 300, 432, 284, 316, 397, 259, 10 };

constexpr int k_decode_prefill = 16;
constexpr int k_chunk          = 5;
constexpr int k_seq0_batch     = 12;  // seq 0: prompt[0..11] in the batch, then prompt[12..15] as steps
constexpr int k_seq1_batch     = 10;  // seq 1: k_seq1[0..9] in the batch, then k_seq1[10..13] as steps
constexpr int k_seq2_steps     = 4;
constexpr int k_mtp_steps      = 3;
constexpr int k_batch_cap      = 64;  // n_batch = n_ubatch of every context except the chunked one

// tokens decoded after the state restore: <|im_end|> \n <|im_start|> user, at positions 40..43
const std::vector<llama_token> k_state_tail = { 558, 198, 557, 84 };

// the long run: the prompt and a second turn, 64 tokens (n_batch), so that QSA drops most visible pools (16 of them
// at the last position, against the 2 a layer keeps in q4tiny-sparse and q4tiny-conv)
const char * const k_long_more_text = "<|im_end|>\n<|im_start|>user\nWhy?<|im_end|>\n<|im_start|>assistant\nBecause";
const std::vector<llama_token> k_long_more = {
    558, 198, 557, 84, 326, 198, 54, 71, 88, 30, 558, 198, 557, 289, 395, 443, 198, 33, 68, 66, 64, 84, 82, 68,
};

// the cut run: in a context with n_rs_seq k_cut_rs, the long prompt's first k_cut_prefill tokens in one call and its
// next k_cut_draft in one call (a draft, as speculative decoding feeds it), then llama_memory_seq_rm(mem, 0,
// k_cut_pos, -1): the cut keeps 40 and 41 of the pool of cells 40..43 (ratio 4), whose pooled key the tail then
// completes with other tokens (42 and 43 both differ from the draft's 557 84). The tail is decoded in calls of
// k_cut_tail_sizes; the first call's QSA records (indexer_score, indexer_top_k) are kept: rows 43..47 see pool 10,
// row 47 also pool 11, both rebuilt after the cut.
constexpr int      k_cut_prefill = 40;
constexpr int      k_cut_draft   = 8;
constexpr int      k_cut_pos     = 42;
constexpr uint32_t k_cut_rs      = 8;
const char * const k_cut_tail_text = "Yes!<|im_end|>\n<|im_start|>user";
const std::vector<llama_token> k_cut_tail = { 56, 344, 0, 558, 198, 557, 84, 326 };
const std::vector<int> k_cut_tail_sizes = { 6, 1, 1 };

std::vector<llama_token> long_prompt() {
    std::vector<llama_token> v = k_prompt;
    v.insert(v.end(), k_long_more.begin(), k_long_more.end());
    return v;
}

// positions kept in batch_probe.q4o (and in the batch logits of --logit-rows probe): the first token, the token after
// the EOS (its PLE window is cut; in q4tiny-sparse QSA already drops pools there) and the last token (its own pool
// competes with the others)
const std::vector<int> k_default_probes = { 0, 17, 39 };

// eval-callback base names (the name without its "-<layer>" suffix) of --intermediates compact
//   kept for every position, in batch.q4o: MoE router, QSA selection, and PLE (its short convolution reads the
//   positions before, so a per-op check needs all of them; ple_gated_value is left out, as it is W_value * ple_embd
//   times ple_gate)
const std::set<std::string> k_compact_rows = {
    "ffn_moe_probs", "ffn_moe_topk", "ffn_moe_weights_norm",
    "indexer_score", "indexer_top_k", "indexer_sel",
    "ple_embd", "ple_gate", "ple_conv_out",
};
//   kept for the probe positions only, in batch_probe.q4o: the activations of the per-op checks. "kqv_out" is not
//   listed: qwen4exp.cpp names the attention output "kqv_out" and then renames the same tensor "attn_pregate", and the
//   head mixer's "hc_mixed" is renamed "result_norm" the same way
const std::set<std::string> k_compact_probe = {
    "model.input_embed", "hc_init",
    "hc_norm", "hc_inject", "hc_gate", "hc_mixed",
    "Qcur", "Kcur", "Vcur", "indexer_k_raw", "indexer_q", "attn_pregate", "attn_output",
    "linear_attn_qkv_mixed", "z", "beta", "alpha", "conv_output_silu",
    "q_conv_predelta", "k_conv_predelta", "v_conv_predelta", "final_output", "linear_attn_out",
    "hc_combine",
    "ffn_moe_out", "ffn_shexp", "shared_expert_gate_sigmoid", "ffn_out",
    "l_last", "h_nextn", "result_norm", "result_output",
};
//   added to both for --dump-pos (free prompts): the router logits and raw weights, the gated PLE value and attention
const std::set<std::string> k_free_extra = {
    "ffn_moe_logits", "ffn_moe_weights", "ple_gated_value", "attn_gated",
};

// tokenizer cases of --tokenize, each run with parse_special false and true
const char * const k_tok_texts[] = {
    "",
    " ",
    "   ",
    "\n",
    "\n\n\n",
    "\t",
    "\r\n",
    "Hello",
    " Hello",
    "Hello world",
    "Hello, world!",
    "HELLO World",
    "hello   world  ",
    "The quick brown fox jumps over the lazy dog.",
    "It's I'm we'll they've don't she'd",
    "IT'S I'M WE'LL",
    "1 12 123 1234 12345",
    "2026-12-04 3.14159 -0.5e10",
    "a+b=c; x*y/z % 7",
    "def add(a, b):\n    return a+b",
    "if (x == 1) {\n\treturn;\n}",
    "foo_bar-baz.qux/path?q=1&r=2",
    "https://example.com/index.html",
    "na\xc3\xafve caf\xc3\xa9 r\xc3\xa9sum\xc3\xa9",
    "Gr\xc3\xbc\xc3\x9f" "e aus K\xc3\xb6ln",
    "\xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82, \xd0\xbc\xd0\xb8\xd1\x80",
    "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x81\xae\xe3\x83\x86\xe3\x82\xad\xe3\x82\xb9\xe3\x83\x88",
    "\xe4\xb8\xad\xe6\x96\x87\xe6\xb5\x8b\xe8\xaf\x95",
    "\xed\x95\x9c\xea\xb5\xad\xec\x96\xb4",
    "\xf0\x9f\x98\x80 \xf0\x9f\x91\x8d\xf0\x9f\x8f\xbd \xf0\x9f\x87\xa9\xf0\x9f\x87\xaa",
    "\xce\xa9\xe2\x89\x88\xc3\xa7\xe2\x88\x9a\xe2\x88\xab\xc2\xb5\xe2\x89\xa4\xe2\x89\xa5\xc3\xb7",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n",
    "<|vision_start|><|image_pad|><|vision_end|>",
    "<think>\nhmm\n</think>\n\nanswer",
    "<|im_start|>assistant\n<think>",
    "<|im_start|>assistant\n<think>Check 2+2 first.</think>It is 4.<|im_end|>",
    "<|im_start|>assistant\n<think></think>Done.<|im_end|>\n",
    "<tool_call>\n{\"name\": \"f\"}\n</tool_call>",
    "<|im_start|>tool\n{\"ok\": true}<|im_end|>\n",
    " <|im_end|> ",
    "<|im_start|x <|im_end",
    "<|IM_START|>",
    "!!!???...,,,",
    "\"quoted\" 'single' `back`",
    "    leading spaces and trailing    ",
    "line1\nline2\r\nline3\n",
};
// texts also run with add_special = true: the vocab adds neither BOS nor EOS, so their ids must not change
const char * const k_tok_add_special_texts[] = {
    "",
    "Hello world",
    "<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n",
};

// ---------------------------------------------------------------------------------------------------------------------
// errors and logging

[[noreturn]] void fail(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "q4_oracle: error: ");
    std::vfprintf(stderr, fmt, ap);
    std::fprintf(stderr, "\n");
    va_end(ap);
    std::exit(1);
}

bool           g_verbose  = false;
ggml_log_level g_last_lvl = GGML_LOG_LEVEL_NONE;

void log_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_CONT) {
        level = g_last_lvl;
    } else {
        g_last_lvl = level;
    }
    if (g_verbose || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// settings

struct settings {
    std::string        model;
    std::string        out;
    std::string        tokenize_out;
    std::vector<std::string> runs = { "batch", "decode", "chunked", "seq2", "mtp", "state", "long", "cut" };
    std::string        intermediates = "none";  // none | compact | all
    std::string        logit_rows    = "all";   // all | probe (batch run only)
    std::vector<int>   probes        = k_default_probes;
    int                threads       = 2;
    uint32_t           n_ctx         = 256;
    ggml_type          kv            = GGML_TYPE_F32;
    bool               fa            = false;
    bool               repack        = false;
    bool               smoke         = false;
    bool               free          = false;  // not a tiny fixture: no check of the fixed prompt ids
    std::vector<std::string> prompt_ids;      // NAME=FILE of --prompt-ids, in order
    int                greedy        = 32;    // tokens generated per --prompt-ids prompt (0: the forced run only)
    std::vector<int>   dump_pos;              // --dump-pos: forced-run positions whose eval-callback tensors are kept
};

void usage() {
    std::fprintf(stderr,
        "usage: q4_oracle --model FILE.gguf --out DIR [options]\n"
        "       q4_oracle --model FILE.gguf --tokenize OUT.json\n"
        "       q4_oracle --model FILE.gguf --smoke\n"
        "       q4_oracle --model FILE.gguf --out DIR --prompt-ids NAME=FILE [--prompt-ids ...] [--greedy N]\n"
        "free prompts (any qwen4exp file, e.g. part 1 of a split model; implies --free):\n"
        "  --prompt-ids NAME=FILE token ids, separated by white space, commas or brackets (llama-tokenize --ids):\n"
        "                         N greedy tokens, then prompt + continuation in one ubatch; writes DIR/NAME.q4o and\n"
        "                         every logits row as raw f32 to DIR/NAME/: forced_PPPP.f32 for position PPPP of\n"
        "                         the one-ubatch run, greedy_PPPP.f32 for the greedy run's row at position PPPP\n"
        "  --prompt-ids NAME=FILE@U  the same, but the forced run feeds its tokens in calls of U (n_batch = n_ubatch\n"
        "                         = U; 1 is token by token) instead of one ubatch\n"
        "  --greedy N             tokens generated per prompt (default 32); end tokens do not stop it; 0: no greedy\n"
        "                         run, the forced run on the ids alone\n"
        "  --dump-pos LIST        comma list of forced-run positions: the forced run is repeated with the eval\n"
        "                         callback (its logits must not move) and the tensors of --intermediates (compact\n"
        "                         when not given, plus the router logits) are kept for these positions only, in\n"
        "                         DIR/NAME.dump.q4o: one record per tensor name, dims [positions, ...]\n"
        "  --free                 skip the check of the fixed prompt ids (--tokenize on another vocabulary)\n"
        "options:\n"
        "  --runs LIST            comma list of batch,decode,chunked,seq2,mtp,state,long,cut (default: all; mtp is\n"
        "                         skipped for a file without an MTP block)\n"
        "  --intermediates MODE   none (default) | compact | all: eval-callback tensors of the batch run (the long\n"
        "                         run keeps those of every position with compact or all)\n"
        "  --probe LIST           positions kept in batch_probe.q4o (default 0,17,39)\n"
        "  --logit-rows MODE      all (default) | probe: logits rows stored by the batch run\n"
        "  --threads N            default 2\n"
        "  --n-ctx N              default 256\n"
        "  --kv-type T            f32 (default) | f16 | bf16 | q8_0 | q4_0: K and V cache type\n"
        "  --fa                   flash attention on (default off)\n"
        "  --repack               allow weight repacking (use_extra_bufts = true; default off)\n"
        "  --verbose              print the llama.cpp log\n");
}

std::vector<std::string> split_list(const std::string & s) {
    std::vector<std::string> out;
    size_t b = 0;
    while (b <= s.size()) {
        const size_t e = s.find(',', b);
        const std::string item = s.substr(b, e == std::string::npos ? std::string::npos : e - b);
        if (!item.empty()) {
            out.push_back(item);
        }
        if (e == std::string::npos) {
            break;
        }
        b = e + 1;
    }
    return out;
}

int parse_int(const std::string & s, const char * what) {
    char * end = nullptr;
    errno = 0;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (s.empty() || *end != '\0' || errno != 0 || v < INT32_MIN || v > INT32_MAX) {
        fail("bad %s '%s'", what, s.c_str());
    }
    return (int) v;
}

settings parse_args(int argc, char ** argv) {
    settings s;
    auto value = [&](int & i) -> std::string {
        if (i + 1 >= argc) {
            fail("%s needs a value", argv[i]);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model") {
            s.model = value(i);
        } else if (a == "--out") {
            s.out = value(i);
        } else if (a == "--tokenize") {
            s.tokenize_out = value(i);
        } else if (a == "--runs") {
            s.runs = split_list(value(i));
        } else if (a == "--intermediates") {
            s.intermediates = value(i);
        } else if (a == "--logit-rows") {
            s.logit_rows = value(i);
        } else if (a == "--probe") {
            s.probes.clear();
            for (const auto & p : split_list(value(i))) {
                s.probes.push_back(parse_int(p, "probe position"));
            }
        } else if (a == "--threads") {
            s.threads = parse_int(value(i), "thread count");
        } else if (a == "--n-ctx") {
            s.n_ctx = (uint32_t) parse_int(value(i), "context size");
        } else if (a == "--kv-type") {
            const std::string t = value(i);
            if (t == "f32") {
                s.kv = GGML_TYPE_F32;
            } else if (t == "f16") {
                s.kv = GGML_TYPE_F16;
            } else if (t == "bf16") {
                s.kv = GGML_TYPE_BF16;
            } else if (t == "q8_0") {
                s.kv = GGML_TYPE_Q8_0;
            } else if (t == "q4_0") {
                s.kv = GGML_TYPE_Q4_0;
            } else {
                fail("unknown --kv-type '%s'", t.c_str());
            }
        } else if (a == "--fa") {
            s.fa = true;
        } else if (a == "--repack") {
            s.repack = true;
        } else if (a == "--smoke") {
            s.smoke = true;
        } else if (a == "--free") {
            s.free = true;
        } else if (a == "--prompt-ids") {
            s.prompt_ids.push_back(value(i));
            s.free = true;
        } else if (a == "--greedy") {
            s.greedy = parse_int(value(i), "token count");
        } else if (a == "--dump-pos") {
            for (const auto & p : split_list(value(i))) {
                s.dump_pos.push_back(parse_int(p, "dump position"));
            }
        } else if (a == "--verbose") {
            g_verbose = true;
        } else if (a == "--help" || a == "-h") {
            usage();
            std::exit(0);
        } else {
            usage();
            fail("unknown argument '%s'", a.c_str());
        }
    }
    if (s.model.empty()) {
        usage();
        fail("--model is required");
    }
    if (s.tokenize_out.empty() && !s.smoke && s.out.empty()) {
        usage();
        fail("--out, --tokenize or --smoke is required");
    }
    if (s.intermediates != "none" && s.intermediates != "compact" && s.intermediates != "all") {
        fail("--intermediates must be none, compact or all");
    }
    if (s.logit_rows != "all" && s.logit_rows != "probe") {
        fail("--logit-rows must be all or probe");
    }
    if (s.threads < 1) {
        fail("--threads must be at least 1");
    }
    if (!s.prompt_ids.empty() && (s.out.empty() || s.smoke || s.greedy < 0)) {
        fail("--prompt-ids needs --out, no --smoke, and --greedy of at least 0");
    }
    if (!s.dump_pos.empty()) {
        if (s.prompt_ids.empty()) {
            fail("--dump-pos needs --prompt-ids");
        }
        std::sort(s.dump_pos.begin(), s.dump_pos.end());
        s.dump_pos.erase(std::unique(s.dump_pos.begin(), s.dump_pos.end()), s.dump_pos.end());
        if (s.dump_pos.front() < 0) {
            fail("dump position %d is negative", s.dump_pos.front());
        }
        if (s.intermediates == "none") {
            s.intermediates = "compact";
        }
    }
    for (int p : s.probes) {
        if (p < 0 || p >= (int) k_prompt.size()) {
            fail("probe position %d is outside the prompt (0..%zu)", p, k_prompt.size() - 1);
        }
    }
    for (const auto & r : s.runs) {
        if (r != "batch" && r != "decode" && r != "chunked" && r != "seq2" && r != "mtp" && r != "state" && r != "long" &&
            r != "cut") {
            fail("unknown run '%s'", r.c_str());
        }
    }
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------
// eval-callback collector

// the layer suffix "-<digits>" that llama.cpp's graph callback appends, removed
std::string base_name(const std::string & n) {
    const size_t p = n.rfind('-');
    if (p == std::string::npos || p == 0 || p + 1 >= n.size()) {
        return n;
    }
    for (size_t i = p + 1; i < n.size(); ++i) {
        if (!std::isdigit((unsigned char) n[i])) {
            return n;
        }
    }
    return n.substr(0, p);
}

// true for a name set by llama.cpp's model graph, false for the names ggml derives or makes up
bool is_graph_name(const char * name) {
    if (name == nullptr || name[0] == '\0') {
        return false;
    }
    const std::string n = name;
    if (n.find(" (") != std::string::npos || n[0] == ' ' || n[0] == '(') {
        return false;  // "x (view)", "x (reshaped)", "x (copy of y)", ...
    }
    if (n.rfind("node_", 0) == 0 || n.rfind("leaf_", 0) == 0) {
        return false;  // ggml's automatic names for unnamed tensors
    }
    if (n.rfind("cache_", 0) == 0) {
        return false;  // views of the KV and recurrent caches
    }
    return true;
}

struct collector {
    std::string mode;  // compact | all | rows (the k_compact_rows names only: the long run) | qsa (the cut's tail)
    bool        on = true;  // off: nothing is taken (the cut run collects one call only)

    std::vector<q4o::record>  items;    // in evaluation order, names not yet made unique
    std::set<std::string>     skipped;  // graph names left out, with the reason

    // --dump-pos (free prompts): only the tokens `keep` (indices into the ubatch of the current call, which has
    // call_tokens tokens) are kept, from tensors whose outermost dimension is the token axis (a 1-token call is kept
    // whole); no tensor is asked for while `active` is false
    bool             slice       = false;
    bool             active      = true;
    int64_t          call_tokens = 0;
    std::vector<int> keep;

    bool wants(const ggml_tensor * t) {
        if (!on || !active || !is_graph_name(t->name)) {
            return false;
        }
        const std::string base = base_name(t->name);
        if (mode == "qsa" && base != "indexer_score" && base != "indexer_top_k") {
            return false;
        }
        if (mode == "compact" && !k_compact_rows.count(base) && !k_compact_probe.count(base) &&
            !(slice && k_free_extra.count(base))) {
            return false;
        }
        if (mode == "rows" && !k_compact_rows.count(base)) {
            return false;
        }
        if (t->op == GGML_OP_RMS_NORM) {
            // asking for it would end the graph view between RMS_NORM and the MUL that the CPU backend fuses with it,
            // and the unfused pair rounds differently; the weighted result after the MUL is named and kept
            skipped.insert(std::string(t->name) + " (RMS_NORM, kept fused)");
            return false;
        }
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32 && t->type != GGML_TYPE_F16) {
            skipped.insert(std::string(t->name) + " (type " + ggml_type_name(t->type) + ")");
            return false;
        }
        const ggml_tensor * owner = t->view_src ? t->view_src : t;
        if (t->data == nullptr || owner->buffer == nullptr || !ggml_backend_buffer_is_host(owner->buffer)) {
            skipped.insert(std::string(t->name) + " (not in host memory)");
            return false;
        }
        if (slice && call_tokens > 1 && t->ne[ggml_n_dims(t) - 1] != call_tokens) {
            skipped.insert(std::string(t->name) + " (token axis is not the outermost)");
            return false;
        }
        return true;
    }

    // the elements with lo[d] <= i_d < hi[d], element by element through the strides (views such as ffn_moe_topk
    // and hc_inject are not contiguous), as 4-byte F32 (F16 widened) or I32 values
    static void copy_elems(const ggml_tensor * t, const int64_t lo[4], const int64_t hi[4], unsigned char *& dst) {
        const char * base = (const char *) t->data;
        for (int64_t i3 = lo[3]; i3 < hi[3]; ++i3) {
            for (int64_t i2 = lo[2]; i2 < hi[2]; ++i2) {
                for (int64_t i1 = lo[1]; i1 < hi[1]; ++i1) {
                    for (int64_t i0 = lo[0]; i0 < hi[0]; ++i0) {
                        const char * p = base + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
                        if (t->type == GGML_TYPE_F16) {
                            ggml_fp16_t h;
                            std::memcpy(&h, p, sizeof(h));
                            const float f = ggml_fp16_to_fp32(h);
                            std::memcpy(dst, &f, 4);
                        } else {
                            std::memcpy(dst, p, 4);  // F32 or I32, both 4 bytes
                        }
                        dst += 4;
                    }
                }
            }
        }
    }

    void take(const ggml_tensor * t) {
        q4o::record r;
        r.name = t->name;
        r.type = t->type == GGML_TYPE_I32 ? q4o::dtype::i32 : q4o::dtype::f32;
        const int nd = ggml_n_dims(t);
        const int64_t lo[4] = { 0, 0, 0, 0 };
        const int64_t hi[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
        if (!slice) {
            for (int i = nd - 1; i >= 0; --i) {
                r.dims.push_back((uint64_t) t->ne[i]);
            }
            r.data.resize((size_t) ggml_nelements(t) * 4);
            unsigned char * dst = r.data.data();
            copy_elems(t, lo, hi, dst);
        } else {
            // [kept tokens, inner dims...]: the token axis is dimension nd - 1, or the whole tensor for one token
            const bool one = call_tokens == 1;
            const int  td  = one ? nd : nd - 1;
            r.dims.push_back((uint64_t) keep.size());
            for (int i = td - 1; i >= 0; --i) {
                r.dims.push_back((uint64_t) t->ne[i]);
            }
            const int64_t row = one ? ggml_nelements(t) : ggml_nelements(t) / t->ne[td];
            r.data.resize((size_t) row * keep.size() * 4);
            unsigned char * dst = r.data.data();
            for (int k : keep) {
                int64_t l[4] = { lo[0], lo[1], lo[2], lo[3] };
                int64_t h[4] = { hi[0], hi[1], hi[2], hi[3] };
                if (!one) {
                    l[td] = k;
                    h[td] = k + 1;
                }
                copy_elems(t, l, h, dst);
            }
        }
        items.push_back(std::move(r));
    }

    static bool callback(ggml_tensor * t, bool ask, void * user_data) {
        auto * c = static_cast<collector *>(user_data);
        if (ask) {
            return c->wants(t);
        }
        c->take(t);
        return true;  // false would skip the rest of this graph split
    }

    // a name evaluated n > 1 times in one graph becomes name#0 .. name#(n-1), in evaluation order
    void make_names_unique() {
        std::map<std::string, int> count;
        for (const auto & r : items) {
            count[r.name]++;
        }
        std::map<std::string, int> seen;
        for (auto & r : items) {
            if (count[r.name] > 1) {
                const int k = seen[r.name]++;
                r.name += "#" + std::to_string(k);
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// llama.cpp helpers

llama_model * load_model(const settings & s, bool load_mtp) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers    = 0;
    mp.use_extra_bufts = s.repack;
    mp.check_tensors   = true;
    mp.load_mtp        = load_mtp;
    llama_model * m = llama_model_load_from_file(s.model.c_str(), mp);
    if (m == nullptr) {
        fail("cannot load '%s'", s.model.c_str());
    }
    return m;
}

llama_context * make_ctx(llama_model * m, const settings & s, uint32_t n_batch, uint32_t n_seq,
                         llama_context_type type, collector * col, llama_context * other, uint32_t n_rs = 0) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx                 = s.n_ctx;
    cp.n_batch               = n_batch;
    cp.n_ubatch              = n_batch;
    cp.n_seq_max             = n_seq;
    cp.n_rs_seq              = n_rs;  // 0 except in the cut run
    cp.n_outputs_max         = 0;  // n_batch
    cp.n_outputs_max_per_seq = 0;  // n_outputs_max
    cp.n_threads             = s.threads;
    cp.n_threads_batch       = s.threads;
    cp.ctx_type              = type;
    cp.flash_attn_type       = s.fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k                = s.kv;
    cp.type_v                = s.kv;
    cp.no_perf               = true;
    cp.kv_unified            = false;
    cp.embeddings            = false;
    cp.ctx_other             = other;
    if (col != nullptr) {
        cp.cb_eval           = collector::callback;
        cp.cb_eval_user_data = col;
    }
    llama_context * ctx = llama_init_from_model(m, cp);
    if (ctx == nullptr) {
        fail("cannot create a context");
    }
    return ctx;
}

struct entry {
    llama_token  id;
    llama_pos    pos;
    llama_seq_id seq;
    bool         out;
    const float * state;  // MTP: the h row paired with this token, nullptr otherwise
};

// one llama_process call; returns the batch index of every entry
std::vector<int32_t> process(llama_context * ctx, llama_batch_ext * b, const std::vector<entry> & es, size_t n_state) {
    llama_batch_ext_clear(b);
    std::vector<int32_t> idx;
    for (const auto & e : es) {
        const int32_t i = llama_batch_ext_add_token(b, e.seq, e.id);
        if (i < 0) {
            fail("llama_batch_ext_add_token returned %d", i);
        }
        const llama_pos pos[4] = { e.pos, 0, 0, 0 };  // a text token reads pos[0] only
        if (!llama_batch_ext_set_pos(b, i, pos) || !llama_batch_ext_set_output_logits(b, i, e.out)) {
            fail("cannot set up batch entry %d", i);
        }
        if (e.state != nullptr) {
            const llama_embd st = { e.state, 1, n_state };
            if (!llama_batch_ext_set_embd_state(b, i, st)) {
                fail("llama_batch_ext_set_embd_state failed for entry %d", i);
            }
        }
        idx.push_back(i);
    }
    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
    if (rc != 0) {
        fail("llama_process returned %d", rc);
    }
    return idx;
}

void append_logits(llama_context * ctx, int32_t i, int n_vocab, std::vector<float> & dst) {
    const float * l = llama_get_logits_ith(ctx, i);
    if (l == nullptr) {
        fail("no logits for batch entry %d", i);
    }
    dst.insert(dst.end(), l, l + n_vocab);
}

int argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[best]) {
            best = i;
        }
    }
    return best;
}

bool all_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return INFINITY;
    }
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, (double) std::fabs((double) a[i] - (double) b[i]));
    }
    return m;
}

int n_vocab_of(const llama_model * m) {
    return llama_vocab_n_tokens(llama_model_get_vocab(m));
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special, bool parse_special) {
    int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), nullptr, 0, add_special, parse_special);
    if (n == INT32_MIN) {
        fail("tokenization overflow");
    }
    std::vector<llama_token> ids((size_t) std::max(0, n < 0 ? -n : n));
    if (!ids.empty()) {
        n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), add_special, parse_special);
        if (n < 0) {
            fail("tokenization failed");
        }
        ids.resize((size_t) n);
    }
    return ids;
}

std::string detokenize(const llama_vocab * vocab, const std::vector<llama_token> & ids, bool unparse_special) {
    std::string out(ids.size() * 16 + 16, '\0');
    int n = llama_detokenize(vocab, ids.data(), (int32_t) ids.size(), out.data(), (int32_t) out.size(), false, unparse_special);
    if (n < 0) {
        out.resize((size_t) -n);
        n = llama_detokenize(vocab, ids.data(), (int32_t) ids.size(), out.data(), (int32_t) out.size(), false, unparse_special);
    }
    if (n < 0) {
        fail("detokenization failed");
    }
    out.resize((size_t) n);
    return out;
}

std::string piece(const llama_vocab * vocab, llama_token id) {
    char buf[256];
    const int n = llama_token_to_piece(vocab, id, buf, (int32_t) sizeof(buf), 0, true);
    if (n < 0) {
        fail("token %d has a piece longer than %zu bytes", id, sizeof(buf));
    }
    return std::string(buf, (size_t) n);
}

// the fixed token lists must be what this model's tokenizer makes of their text
void check_fixed_tokens(const llama_model * m) {
    const llama_vocab * vocab = llama_model_get_vocab(m);
    if (tokenize(vocab, k_prompt_text, false, true) != k_prompt) {
        fail("the model's tokenizer does not turn the prompt text into the fixed prompt ids");
    }
    if (tokenize(vocab, k_seq1_text, false, true) != k_seq1) {
        fail("the model's tokenizer does not turn the seq2 text into the fixed seq 1 ids");
    }
    if (tokenize(vocab, std::string(k_prompt_text) + k_long_more_text, false, true) != long_prompt()) {
        fail("the model's tokenizer does not turn the long prompt's text into the fixed long prompt ids");
    }
    if (tokenize(vocab, k_cut_tail_text, false, true) != k_cut_tail) {
        fail("the model's tokenizer does not turn the cut tail's text into its fixed ids");
    }
    if (k_prompt[k_prompt_eos_pos] != 558 || k_prompt[k_prompt_image_pos] != 568) {
        fail("internal: the prompt lost its EOS or image token");
    }
    if ((int) long_prompt().size() > k_batch_cap || k_cut_prefill + k_cut_draft > (int) long_prompt().size() ||
        k_cut_pos <= k_cut_prefill || k_cut_pos >= k_cut_prefill + k_cut_draft || k_cut_draft > (int) k_cut_rs + 1 ||
        std::accumulate(k_cut_tail_sizes.begin(), k_cut_tail_sizes.end(), 0) != (int) k_cut_tail.size()) {
        fail("internal: the long prompt or the cut constants do not fit");
    }
    // the tail must change the cell the cut falls on, else that cell is the draft's again
    if (k_cut_tail[0] == long_prompt()[k_cut_pos] || k_cut_tail[1] == long_prompt()[k_cut_pos + 1]) {
        fail("internal: the cut tail starts with the draft's tokens");
    }
    // the PLE EOS is either the tokenizer EOS 558 (the window is cut after position 16) or, as in the real files,
    // the padding id <|endoftext|> (q4tiny-conv: the fixed prompt then has no PLE EOS and 558 cuts nothing)
    char buf[64];
    if (llama_model_meta_val_str(m, "qwen4exp.ple.eos_token_id", buf, sizeof(buf)) > 0 && std::atoi(buf) != 558) {
        char pad[64];
        if (llama_model_meta_val_str(m, "tokenizer.ggml.padding_token_id", pad, sizeof(pad)) <= 0 ||
            std::atoi(pad) != std::atoi(buf)) {
            fail("the file's PLE EOS id is %s: the fixed prompt assumes 558 or the padding id", buf);
        }
        const std::vector<llama_token> lp = long_prompt();
        if (std::find(lp.begin(), lp.end(), (llama_token) std::atoi(buf)) != lp.end() ||
            std::find(k_cut_tail.begin(), k_cut_tail.end(), (llama_token) std::atoi(buf)) != k_cut_tail.end()) {
            fail("internal: the prompt, the long prompt or the cut tail holds the padding id %s", buf);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// dump helpers

uint64_t u64(size_t v) {
    return (uint64_t) v;
}

void add_scalar(q4o::file & f, const std::string & name, int32_t v) {
    f.add_i32(name, {}, &v);
}

void add_cfg(q4o::file & f, const settings & s, llama_context * ctx, uint32_t n_batch, uint32_t n_seq) {
    add_scalar(f, "cfg.n_ctx", (int32_t) llama_n_ctx(ctx));
    add_scalar(f, "cfg.n_batch", (int32_t) n_batch);
    add_scalar(f, "cfg.n_ubatch", (int32_t) n_batch);
    add_scalar(f, "cfg.n_seq_max", (int32_t) n_seq);
    add_scalar(f, "cfg.threads", s.threads);
    add_scalar(f, "cfg.type_k", (int32_t) s.kv);
    add_scalar(f, "cfg.type_v", (int32_t) s.kv);
    add_scalar(f, "cfg.flash_attn", s.fa ? 1 : 0);
    add_scalar(f, "cfg.repack", s.repack ? 1 : 0);
}

std::vector<int32_t> iota_i32(int n, int start = 0) {
    std::vector<int32_t> v((size_t) n);
    for (int i = 0; i < n; ++i) {
        v[(size_t) i] = start + i;
    }
    return v;
}

void write_dump(const settings & s, const std::string & run, const q4o::file & f) {
    std::filesystem::create_directories(s.out);
    const std::string path = (std::filesystem::path(s.out) / (run + ".q4o")).string();
    q4o::write(path, f);
    size_t bytes = q4o::serialize(f).size();
    std::printf("  wrote %s (%zu records, %zu bytes)\n", path.c_str(), f.records.size(), bytes);
}

// keeps the rows of the outermost dimension at the probe positions; false if that dimension is not the token axis
bool slice_rows(q4o::record & r, uint64_t n_tokens, const std::vector<int> & probes) {
    if (r.dims.empty() || r.dims[0] != n_tokens) {
        return false;
    }
    const size_t row = r.data.size() / (size_t) n_tokens;
    std::vector<unsigned char> d;
    d.reserve(row * probes.size());
    for (int p : probes) {
        d.insert(d.end(), r.data.begin() + (ptrdiff_t) ((size_t) p * row), r.data.begin() + (ptrdiff_t) ((size_t) (p + 1) * row));
    }
    r.data.swap(d);
    r.dims[0] = u64(probes.size());
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// runs

// the prompt (or the given tokens) in one ubatch with logits at every position; col != nullptr records the
// eval-callback tensors
std::vector<float> batch_logits(const settings & s, llama_model * m, collector * col,
                                const std::vector<llama_token> & toks = k_prompt) {
    const int nv = n_vocab_of(m);
    llama_context * ctx = make_ctx(m, s, k_batch_cap, 1, LLAMA_CONTEXT_TYPE_DEFAULT, col, nullptr);
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    std::vector<entry> es;
    for (size_t i = 0; i < toks.size(); ++i) {
        es.push_back({ toks[i], (llama_pos) i, 0, true, nullptr });
    }
    const auto idx = process(ctx, b, es, 0);
    std::vector<float> logits;
    for (int32_t i : idx) {
        append_logits(ctx, i, nv, logits);
    }
    llama_batch_ext_free(b);
    llama_free(ctx);
    return logits;
}

void run_batch(const settings & s, llama_model * m, std::vector<float> & logits_out) {
    const int nv = n_vocab_of(m);
    const int T  = (int) k_prompt.size();

    logits_out = batch_logits(s, m, nullptr);
    if (!all_finite(logits_out)) {
        fail("batch: non-finite logits");
    }

    q4o::file f;
    f.add_i32("tokens", { u64(k_prompt.size()) }, k_prompt);
    f.add_i32("positions", { u64(T) }, iota_i32(T));
    f.add_i32("process_sizes", { 1 }, std::vector<int32_t>{ T });
    if (s.logit_rows == "probe") {
        std::vector<int32_t> rows;
        std::vector<float> l;
        for (int p : s.probes) {
            rows.push_back(p);
            l.insert(l.end(), logits_out.begin() + (ptrdiff_t) p * nv, logits_out.begin() + (ptrdiff_t) (p + 1) * nv);
        }
        f.add_i32("logit_positions", { u64(rows.size()) }, rows);
        f.add_f32("logits", { u64(rows.size()), u64(nv) }, l);
    } else {
        f.add_i32("logit_positions", { u64(T) }, iota_i32(T));
        f.add_f32("logits", { u64(T), u64(nv) }, logits_out);
    }

    q4o::file probe;
    if (s.intermediates != "none") {
        collector col;
        col.mode = s.intermediates;
        const std::vector<float> logits_cb = batch_logits(s, m, &col);
        col.make_names_unique();

        // the callback splits the graph into views; with RMS_NORM kept fused, the logits must not move
        const double d = max_abs_diff(logits_cb, logits_out);
        std::printf("  batch: eval callback on vs off, max |logit diff| = %.3g\n", d);
        if (d != 0.0) {
            fail("batch: the eval callback changed the logits (max diff %.3g)", d);
        }
        for (const auto & n : col.skipped) {
            std::printf("  batch: not recorded: %s\n", n.c_str());
        }

        if (s.intermediates == "all") {
            for (auto & r : col.items) {
                f.records.push_back(std::move(r));
            }
        } else {
            probe.add_i32("tokens", { u64(k_prompt.size()) }, k_prompt);
            std::vector<int32_t> pp(s.probes.begin(), s.probes.end());
            probe.add_i32("probe_positions", { u64(pp.size()) }, pp);
            for (auto & r : col.items) {
                const std::string base = base_name(r.name.substr(0, r.name.find('#')));
                if (k_compact_rows.count(base)) {
                    f.records.push_back(std::move(r));
                } else if (slice_rows(r, u64(T), s.probes)) {
                    probe.records.push_back(std::move(r));
                } else {
                    std::printf("  batch: not recorded: %s (token axis is not the outermost)\n", r.name.c_str());
                }
            }
        }
    }

    llama_context * ctx = make_ctx(m, s, k_batch_cap, 1, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr, nullptr);
    add_cfg(f, s, ctx, k_batch_cap, 1);
    llama_free(ctx);

    write_dump(s, "batch", f);
    if (!probe.records.empty()) {
        write_dump(s, "batch_probe", probe);
    }
}

// prefill k_decode_prefill tokens, then one token per decode
std::vector<float> run_decode(const settings & s, llama_model * m) {
    const int nv = n_vocab_of(m);
    const int T  = (int) k_prompt.size();
    llama_context * ctx = make_ctx(m, s, k_batch_cap, 1, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr, nullptr);
    llama_batch_ext * b = llama_batch_ext_init(ctx);

    std::vector<float> logits;
    std::vector<int32_t> sizes;
    std::vector<entry> es;
    for (int i = 0; i < k_decode_prefill; ++i) {
        es.push_back({ k_prompt[(size_t) i], i, 0, true, nullptr });
    }
    for (int32_t i : process(ctx, b, es, 0)) {
        append_logits(ctx, i, nv, logits);
    }
    sizes.push_back(k_decode_prefill);
    for (int p = k_decode_prefill; p < T; ++p) {
        for (int32_t i : process(ctx, b, { { k_prompt[(size_t) p], p, 0, true, nullptr } }, 0)) {
            append_logits(ctx, i, nv, logits);
        }
        sizes.push_back(1);
    }
    if (!all_finite(logits)) {
        fail("decode: non-finite logits");
    }

    q4o::file f;
    f.add_i32("tokens", { u64(T) }, k_prompt);
    f.add_i32("positions", { u64(T) }, iota_i32(T));
    f.add_i32("process_sizes", { u64(sizes.size()) }, sizes);
    f.add_i32("logit_positions", { u64(T) }, iota_i32(T));
    f.add_f32("logits", { u64(T), u64(nv) }, logits);
    add_cfg(f, s, ctx, k_batch_cap, 1);
    llama_batch_ext_free(b);
    llama_free(ctx);
    write_dump(s, "decode", f);
    return logits;
}

// n_batch = n_ubatch = k_chunk
std::vector<float> run_chunked(const settings & s, llama_model * m) {
    const int nv = n_vocab_of(m);
    const int T  = (int) k_prompt.size();
    llama_context * ctx = make_ctx(m, s, k_chunk, 1, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr, nullptr);
    llama_batch_ext * b = llama_batch_ext_init(ctx);

    std::vector<float> logits;
    std::vector<int32_t> sizes;
    for (int c = 0; c < T; c += k_chunk) {
        std::vector<entry> es;
        for (int p = c; p < std::min(T, c + k_chunk); ++p) {
            es.push_back({ k_prompt[(size_t) p], p, 0, true, nullptr });
        }
        for (int32_t i : process(ctx, b, es, 0)) {
            append_logits(ctx, i, nv, logits);
        }
        sizes.push_back((int32_t) es.size());
    }
    if (!all_finite(logits)) {
        fail("chunked: non-finite logits");
    }

    q4o::file f;
    f.add_i32("tokens", { u64(T) }, k_prompt);
    f.add_i32("positions", { u64(T) }, iota_i32(T));
    f.add_i32("process_sizes", { u64(sizes.size()) }, sizes);
    f.add_i32("logit_positions", { u64(T) }, iota_i32(T));
    f.add_f32("logits", { u64(T), u64(nv) }, logits);
    add_cfg(f, s, ctx, k_chunk, 1);
    llama_batch_ext_free(b);
    llama_free(ctx);
    write_dump(s, "chunked", f);
    return logits;
}

// two sequences in one batch, then k_seq2_steps steps of one token on each
void run_seq2(const settings & s, llama_model * m, const std::vector<float> & batch_logits_ref) {
    const int nv = n_vocab_of(m);
    llama_context * ctx = make_ctx(m, s, k_batch_cap, 2, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr, nullptr);
    llama_batch_ext * b = llama_batch_ext_init(ctx);

    std::vector<int32_t> toks, seqs, poss, sizes;
    std::vector<float> logits;
    auto submit = [&](const std::vector<entry> & es) {
        for (int32_t i : process(ctx, b, es, 0)) {
            append_logits(ctx, i, nv, logits);
        }
        for (const auto & e : es) {
            toks.push_back(e.id);
            seqs.push_back(e.seq);
            poss.push_back(e.pos);
        }
        sizes.push_back((int32_t) es.size());
    };

    std::vector<entry> es;
    for (int i = 0; i < k_seq0_batch; ++i) {
        es.push_back({ k_prompt[(size_t) i], i, 0, true, nullptr });
    }
    for (int i = 0; i < k_seq1_batch; ++i) {
        es.push_back({ k_seq1[(size_t) i], i, 1, true, nullptr });
    }
    submit(es);
    for (int st = 0; st < k_seq2_steps; ++st) {
        submit({ { k_prompt[(size_t) (k_seq0_batch + st)], k_seq0_batch + st, 0, true, nullptr },
                 { k_seq1[(size_t) (k_seq1_batch + st)], k_seq1_batch + st, 1, true, nullptr } });
    }
    if (!all_finite(logits)) {
        fail("seq2: non-finite logits");
    }

    // seq 0 holds prompt[0..15]: its logits must follow the one-sequence batch run
    double d = 0.0;
    for (size_t r = 0; r < toks.size(); ++r) {
        if (seqs[r] != 0) {
            continue;
        }
        const size_t p = (size_t) poss[r];
        for (int v = 0; v < nv; ++v) {
            d = std::max(d, (double) std::fabs(logits[r * (size_t) nv + (size_t) v] - batch_logits_ref[p * (size_t) nv + (size_t) v]));
        }
    }
    std::printf("  seq2: seq 0 vs batch, max |logit diff| = %.3g\n", d);

    q4o::file f;
    f.add_i32("tokens", { u64(toks.size()) }, toks);
    f.add_i32("seq_ids", { u64(seqs.size()) }, seqs);
    f.add_i32("positions", { u64(poss.size()) }, poss);
    f.add_i32("process_sizes", { u64(sizes.size()) }, sizes);
    f.add_f32("logits", { u64(toks.size()), u64(nv) }, logits);
    add_cfg(f, s, ctx, k_batch_cap, 2);
    llama_batch_ext_free(b);
    llama_free(ctx);
    write_dump(s, "seq2", f);
}

// the MTP head, fed like common/speculative.cpp (draft-mtp, one MTP block, no shared memory):
//   catch-up: the MTP context decodes the prompt tokens x_k at position k, each paired with the target's h_nextn row
//             of the previous token (h_{k-1}); the first token takes a zero row (pending_h starts at zero)
//   draft:    the target's next token (argmax of its last logits) at position 40 with h_39, then each drafted token
//             at the next position with the MTP context's own h_nextn row of the step before
// The speculative driver decodes the catch-up without outputs; here every catch-up token has its logits on, which
// does not change what the MTP context computes or caches.
void run_mtp(const settings & s, const std::vector<float> & batch_logits_ref) {
    llama_model * m = load_model(s, true);
    if (llama_model_n_layer_nextn(m) <= 0) {
        std::printf("  mtp: the file has no MTP block, skipped\n");
        llama_model_free(m);
        return;
    }
    const int    nv    = n_vocab_of(m);
    const int    T     = (int) k_prompt.size();
    const size_t n_out = (size_t) llama_model_n_embd_out(m);

    llama_context * tgt = make_ctx(m, s, k_batch_cap, 1, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr, nullptr);
    llama_set_embeddings_nextn(tgt, true, false);  // unmasked: an h row for every token
    llama_context * dft = make_ctx(m, s, k_batch_cap, 1, LLAMA_CONTEXT_TYPE_MTP, nullptr, tgt);
    llama_set_embeddings_nextn(dft, true, true);
    if (llama_n_ctx(dft) != llama_n_ctx(tgt)) {
        fail("mtp: the draft context size differs from the target's");
    }
    llama_batch_ext * bt = llama_batch_ext_init(tgt);
    llama_batch_ext * bd = llama_batch_ext_init(dft);

    // target prefill
    std::vector<entry> es;
    for (int i = 0; i < T; ++i) {
        es.push_back({ k_prompt[(size_t) i], i, 0, true, nullptr });
    }
    const auto idx_t = process(tgt, bt, es, 0);
    std::vector<float> tgt_logits;
    std::vector<float> h_tgt;  // [T, n_out]
    for (int32_t i : idx_t) {
        append_logits(tgt, i, nv, tgt_logits);
        const float * h = llama_get_embeddings_nextn_ith(tgt, i);
        if (h == nullptr) {
            fail("mtp: no h_nextn row for target entry %d", i);
        }
        h_tgt.insert(h_tgt.end(), h, h + n_out);
    }
    const double d_tgt = max_abs_diff(tgt_logits, batch_logits_ref);
    std::printf("  mtp: target logits (MTP loaded, h_nextn on) vs batch, max |logit diff| = %.3g\n", d_tgt);

    // catch-up with the shifted rows
    std::vector<float> h_in((size_t) T * n_out, 0.0f);
    for (int k = 1; k < T; ++k) {
        std::copy(h_tgt.begin() + (ptrdiff_t) ((size_t) (k - 1) * n_out), h_tgt.begin() + (ptrdiff_t) ((size_t) k * n_out),
                  h_in.begin() + (ptrdiff_t) ((size_t) k * n_out));
    }
    es.clear();
    for (int k = 0; k < T; ++k) {
        es.push_back({ k_prompt[(size_t) k], k, 0, true, h_in.data() + (size_t) k * n_out });
    }
    std::vector<float> mtp_logits;
    for (int32_t i : process(dft, bd, es, n_out)) {
        append_logits(dft, i, nv, mtp_logits);
    }

    // draft chain
    std::vector<int32_t> d_tok, d_pos, d_arg;
    std::vector<float> d_h, d_logits;
    std::vector<float> h_prev(h_tgt.end() - (ptrdiff_t) n_out, h_tgt.end());
    llama_token tok = argmax(tgt_logits.data() + (size_t) (T - 1) * (size_t) nv, nv);
    for (int st = 0; st < k_mtp_steps; ++st) {
        const llama_pos pos = T + st;
        const auto idx = process(dft, bd, { { tok, pos, 0, true, h_prev.data() } }, n_out);
        std::vector<float> l;
        append_logits(dft, idx[0], nv, l);
        const float * h = llama_get_embeddings_nextn_ith(dft, idx[0]);
        if (h == nullptr) {
            fail("mtp: no h_nextn row for draft step %d", st);
        }
        d_tok.push_back(tok);
        d_pos.push_back(pos);
        d_h.insert(d_h.end(), h_prev.begin(), h_prev.end());
        d_logits.insert(d_logits.end(), l.begin(), l.end());
        tok = argmax(l.data(), nv);
        d_arg.push_back(tok);
        h_prev.assign(h, h + n_out);
    }
    if (!all_finite(mtp_logits) || !all_finite(d_logits) || !all_finite(h_tgt) || !all_finite(d_h)) {
        fail("mtp: non-finite values");
    }

    q4o::file f;
    f.add_i32("tokens", { u64(T) }, k_prompt);
    f.add_i32("positions", { u64(T) }, iota_i32(T));
    f.add_f32("mtp_h_in", { u64(T), u64(n_out) }, h_in);
    f.add_f32("mtp_logits", { u64(T), u64(nv) }, mtp_logits);
    f.add_i32("draft_tokens", { u64(d_tok.size()) }, d_tok);
    f.add_i32("draft_positions", { u64(d_pos.size()) }, d_pos);
    f.add_f32("draft_h_in", { u64(d_tok.size()), u64(n_out) }, d_h);
    f.add_f32("draft_logits", { u64(d_tok.size()), u64(nv) }, d_logits);
    f.add_i32("draft_argmax", { u64(d_arg.size()) }, d_arg);
    add_cfg(f, s, dft, k_batch_cap, 1);

    llama_batch_ext_free(bt);
    llama_batch_ext_free(bd);
    llama_free(dft);
    llama_free(tgt);
    llama_model_free(m);
    write_dump(s, "mtp", f);
}

// llama_state_seq_get_data after a one-ubatch prefill, then k_state_tail decoded once in that context and once in a
// fresh context restored with llama_state_seq_set_data
void run_state(const settings & s, llama_model * m) {
    const int nv = n_vocab_of(m);
    const int T  = (int) k_prompt.size();

    llama_context * a = make_ctx(m, s, k_batch_cap, 1, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr, nullptr);
    llama_batch_ext * ba = llama_batch_ext_init(a);
    std::vector<entry> es;
    for (int i = 0; i < T; ++i) {
        es.push_back({ k_prompt[(size_t) i], i, 0, i == T - 1, nullptr });
    }
    process(a, ba, es, 0);

    std::vector<uint8_t> blob(llama_state_seq_get_size(a, 0));
    if (blob.empty() || llama_state_seq_get_data(a, blob.data(), blob.size(), 0) != blob.size()) {
        fail("state: llama_state_seq_get_data failed");
    }

    auto tail = [&](llama_context * ctx, llama_batch_ext * b) {
        std::vector<float> logits;
        for (size_t i = 0; i < k_state_tail.size(); ++i) {
            const auto idx = process(ctx, b, { { k_state_tail[i], T + (llama_pos) i, 0, true, nullptr } }, 0);
            append_logits(ctx, idx[0], nv, logits);
        }
        return logits;
    };
    const std::vector<float> cont = tail(a, ba);

    llama_context * bctx = make_ctx(m, s, k_batch_cap, 1, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr, nullptr);
    llama_batch_ext * bb = llama_batch_ext_init(bctx);
    if (llama_state_seq_set_data(bctx, blob.data(), blob.size(), 0) == 0) {
        fail("state: llama_state_seq_set_data failed");
    }
    const std::vector<float> restored = tail(bctx, bb);
    if (!all_finite(cont) || !all_finite(restored)) {
        fail("state: non-finite logits");
    }
    std::printf("  state: restored vs continued, max |logit diff| = %.3g (state blob %zu bytes)\n",
                max_abs_diff(restored, cont), blob.size());

    const size_t n = k_state_tail.size();
    q4o::file f;
    f.add_i32("prompt_tokens", { u64(T) }, k_prompt);
    f.add_i32("tokens", { u64(n) }, k_state_tail);
    f.add_i32("positions", { u64(n) }, iota_i32((int) n, T));
    f.add_f32("logits", { u64(n), u64(nv) }, restored);
    f.add_f32("logits_continue", { u64(n), u64(nv) }, cont);
    const int64_t blob_size = (int64_t) blob.size();
    f.add_i64("state_bytes", {}, &blob_size);
    add_cfg(f, s, bctx, k_batch_cap, 1);

    llama_batch_ext_free(bb);
    llama_free(bctx);
    llama_batch_ext_free(ba);
    llama_free(a);
    write_dump(s, "state", f);
}

// the long prompt in one ubatch with logits at every position; with --intermediates (compact or all) the records of
// k_compact_rows at every position. Its first 40 tokens are the prompt, so those rows follow the batch run (causal).
void run_long(const settings & s, llama_model * m, const std::vector<float> & batch_ref) {
    const int nv = n_vocab_of(m);
    const std::vector<llama_token> toks = long_prompt();
    const int T = (int) toks.size();

    const std::vector<float> logits = batch_logits(s, m, nullptr, toks);
    if (!all_finite(logits)) {
        fail("long: non-finite logits");
    }
    if (!batch_ref.empty() && batch_ref.size() <= logits.size()) {
        const std::vector<float> head(logits.begin(), logits.begin() + (ptrdiff_t) batch_ref.size());
        std::printf("  long: rows 0..%zu vs batch, max |logit diff| = %.3g\n", k_prompt.size() - 1,
                    max_abs_diff(head, batch_ref));
    }

    q4o::file f;
    f.add_i32("tokens", { u64(T) }, toks);
    f.add_i32("positions", { u64(T) }, iota_i32(T));
    f.add_i32("process_sizes", { 1 }, std::vector<int32_t>{ T });
    f.add_i32("logit_positions", { u64(T) }, iota_i32(T));
    f.add_f32("logits", { u64(T), u64(nv) }, logits);
    if (s.intermediates != "none") {
        collector col;
        col.mode = "rows";
        const std::vector<float> logits_cb = batch_logits(s, m, &col, toks);
        col.make_names_unique();
        const double d = max_abs_diff(logits_cb, logits);
        std::printf("  long: eval callback on vs off, max |logit diff| = %.3g\n", d);
        if (d != 0.0) {
            fail("long: the eval callback changed the logits (max diff %.3g)", d);
        }
        for (auto & r : col.items) {
            f.records.push_back(std::move(r));
        }
    }
    llama_context * ctx = make_ctx(m, s, k_batch_cap, 1, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr, nullptr);
    add_cfg(f, s, ctx, k_batch_cap, 1);
    llama_free(ctx);
    write_dump(s, "long", f);
}

// the cut, in contexts with n_rs_seq k_cut_rs: long[0..40) and the draft long[40..48) in two calls, then
// llama_memory_seq_rm(mem, 0, 42, -1) inside the pool of cells 40..43, then the tail at 42.. in calls of
// k_cut_tail_sizes. llama.cpp's recurrent memory refuses a partial seq_rm without n_rs_seq (rs_max 0); with it, it
// takes back up to n-1 tokens of a last ubatch of n <= n_rs_seq + 1 tokens. The same tokens are also fed without the
// cut in a fresh context (long[0..40), long[40..42), the tail): logits_straight, the tail's rows there. Both contexts
// collect the QSA records of the tail's first call (the eval callback is on only there, in both); they must agree bit
// for bit: llama.cpp rebuilds the pooled keys the cut made stale.
void run_cut(const settings & s, llama_model * m, const std::vector<float> & batch_ref) {
    const int nv = n_vocab_of(m);
    const std::vector<llama_token> lp = long_prompt();

    struct fed {
        std::vector<int32_t> toks, poss, sizes;
        std::vector<float>   logits;
    };
    auto feed = [&](llama_context * ctx, llama_batch_ext * b, fed & out, const llama_token * ids, int pos0,
                    const std::vector<int> & sizes) {
        int i = 0;
        for (int n_call : sizes) {
            std::vector<entry> es;
            for (int j = 0; j < n_call; ++j) {
                es.push_back({ ids[i + j], pos0 + i + j, 0, true, nullptr });
            }
            for (int32_t k : process(ctx, b, es, 0)) {
                append_logits(ctx, k, nv, out.logits);
            }
            for (const auto & e : es) {
                out.toks.push_back(e.id);
                out.poss.push_back(e.pos);
            }
            out.sizes.push_back(n_call);
            i += n_call;
        }
    };
    auto new_ctx = [&](collector * col) {
        llama_context * ctx = make_ctx(m, s, k_batch_cap, 1, LLAMA_CONTEXT_TYPE_DEFAULT, col, nullptr, k_cut_rs);
        if (llama_n_rs_seq(ctx) != k_cut_rs) {
            fail("cut: the context runs with n_rs_seq %u, not %u", llama_n_rs_seq(ctx), k_cut_rs);
        }
        return ctx;
    };
    const int n_first = k_cut_tail_sizes[0];
    auto feed_tail = [&](llama_context * ctx, llama_batch_ext * b, fed & out, collector & col) {
        col.on = true;
        feed(ctx, b, out, k_cut_tail.data(), k_cut_pos, { n_first });
        col.on = false;
        feed(ctx, b, out, k_cut_tail.data() + n_first, k_cut_pos + n_first,
             std::vector<int>(k_cut_tail_sizes.begin() + 1, k_cut_tail_sizes.end()));
        col.make_names_unique();
    };
    collector col, col2;
    col.mode = col2.mode = "qsa";
    col.on = col2.on = false;

    // with the cut
    llama_context *   ctx = new_ctx(&col);
    llama_batch_ext * b   = llama_batch_ext_init(ctx);
    fed               cut;
    feed(ctx, b, cut, lp.data(), 0, { k_cut_prefill, k_cut_draft });
    const int32_t  n_calls_before = (int32_t) cut.sizes.size();
    llama_memory_t mem            = llama_get_memory(ctx);
    if (!llama_memory_seq_rm(mem, 0, k_cut_pos, -1)) {
        fail("cut: llama_memory_seq_rm(mem, 0, %d, -1) refused the cut", k_cut_pos);
    }
    if (llama_memory_seq_pos_max(mem, 0) != k_cut_pos - 1) {
        fail("cut: after the cut sequence 0 ends at %d, not %d", llama_memory_seq_pos_max(mem, 0), k_cut_pos - 1);
    }
    feed_tail(ctx, b, cut, col);

    // without it
    llama_context *   ctx2 = new_ctx(&col2);
    llama_batch_ext * b2   = llama_batch_ext_init(ctx2);
    fed               straight;
    feed(ctx2, b2, straight, lp.data(), 0, { k_cut_prefill, k_cut_pos - k_cut_prefill });
    const size_t n_pre = straight.logits.size();
    feed_tail(ctx2, b2, straight, col2);
    const std::vector<float> tail_straight(straight.logits.begin() + (ptrdiff_t) n_pre, straight.logits.end());
    if (!all_finite(cut.logits) || !all_finite(tail_straight)) {
        fail("cut: non-finite logits");
    }
    // the QSA records of the tail's first call: one indexer_score and one indexer_top_k per QSA layer, n_first rows,
    // the same bits with and without the cut
    int n_score = 0, n_topk = 0;
    for (const auto & r : col.items) {
        const std::string base = base_name(r.name);
        n_score += base == "indexer_score" ? 1 : 0;
        n_topk += base == "indexer_top_k" ? 1 : 0;
        if (r.name.find('#') != std::string::npos || r.dims.size() != 2 || r.dims[0] != (uint64_t) n_first) {
            fail("cut: the tail's record %s is not one [%d, n] record of its layer", r.name.c_str(), n_first);
        }
    }
    if (n_score == 0 || n_score != n_topk) {
        fail("cut: the tail's first call gave %d indexer_score and %d indexer_top_k records", n_score, n_topk);
    }
    bool same_qsa = col.items.size() == col2.items.size();
    for (size_t i = 0; same_qsa && i < col.items.size(); ++i) {
        same_qsa = col.items[i].name == col2.items[i].name && col.items[i].dims == col2.items[i].dims &&
                   col.items[i].data == col2.items[i].data;
    }
    std::printf("  cut: the tail's QSA records (%d layers, positions %d..%d) %s without the cut\n", n_score, k_cut_pos,
                k_cut_pos + n_first - 1, same_qsa ? "equal the ones" : "DIFFER from the ones");
    if (!same_qsa) {
        fail("cut: llama.cpp's QSA records of the tail differ with and without the cut");
    }

    const size_t             n_tail = k_cut_tail.size();
    const std::vector<float> tail_cut(cut.logits.end() - (ptrdiff_t) (n_tail * (size_t) nv), cut.logits.end());
    std::printf("  cut: the tail after the cut vs without it, max |logit diff| = %.3g\n",
                max_abs_diff(tail_cut, tail_straight));
    if (!batch_ref.empty() && batch_ref.size() == (size_t) k_cut_prefill * (size_t) nv) {
        const std::vector<float> head(cut.logits.begin(), cut.logits.begin() + (ptrdiff_t) batch_ref.size());
        std::printf("  cut: rows 0..%d (n_rs_seq %u) vs batch, max |logit diff| = %.3g\n", k_cut_prefill - 1, k_cut_rs,
                    max_abs_diff(head, batch_ref));
    }

    const size_t N = cut.toks.size();
    q4o::file    f;
    f.add_i32("tokens", { u64(N) }, cut.toks);
    f.add_i32("positions", { u64(N) }, cut.poss);
    f.add_i32("process_sizes", { u64(cut.sizes.size()) }, cut.sizes);
    add_scalar(f, "cut_calls", n_calls_before);
    add_scalar(f, "cut_pos", k_cut_pos);
    f.add_f32("logits", { u64(N), u64(nv) }, cut.logits);
    f.add_f32("logits_straight", { u64(n_tail), u64(nv) }, tail_straight);
    for (auto & r : col.items) {
        f.records.push_back(std::move(r));
    }
    add_cfg(f, s, ctx, k_batch_cap, 1);
    add_scalar(f, "cfg.n_rs_seq", (int32_t) llama_n_rs_seq(ctx));

    llama_batch_ext_free(b2);
    llama_free(ctx2);
    llama_batch_ext_free(b);
    llama_free(ctx);
    write_dump(s, "cut", f);
}

// ---------------------------------------------------------------------------------------------------------------------
// free prompts (--prompt-ids): token ids from a file, a greedy continuation, then everything teacher-forced

std::string json_str(const std::string & s);  // below, with the tokenizer cases

struct free_prompt {
    std::string              name;
    std::vector<llama_token> ids;
    int                      ubatch = 0;  // tokens per call of the forced run (NAME=FILE@U); 0: all in one ubatch
};

free_prompt read_free_prompt(const std::string & arg) {
    const size_t eq = arg.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 >= arg.size()) {
        fail("--prompt-ids needs NAME=FILE, not '%s'", arg.c_str());
    }
    free_prompt p;
    p.name = arg.substr(0, eq);
    for (const char c : p.name) {
        if (!std::isalnum((unsigned char) c) && c != '_' && c != '-') {
            fail("prompt name '%s': letters, digits, '_' and '-' only", p.name.c_str());
        }
    }
    std::string path = arg.substr(eq + 1);
    // a trailing "@U" (digits only) sets the forced run's tokens per call
    const size_t at = path.rfind('@');
    if (at != std::string::npos && at > 0 && at + 1 < path.size() &&
        path.find_first_not_of("0123456789", at + 1) == std::string::npos) {
        p.ubatch = parse_int(path.substr(at + 1), "tokens per call");
        if (p.ubatch < 1) {
            fail("--prompt-ids %s: the tokens per call must be at least 1", arg.c_str());
        }
        path.resize(at);
    }
    std::FILE * fp = std::fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        fail("cannot read '%s'", path.c_str());
    }
    std::string text;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
        text.append(buf, n);
    }
    std::fclose(fp);
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = (unsigned char) text[i];
        if (std::isdigit(c)) {
            size_t j = i;
            while (j < text.size() && std::isdigit((unsigned char) text[j])) {
                ++j;
            }
            p.ids.push_back(parse_int(text.substr(i, j - i), "token id"));
            i = j;
        } else if (std::isspace(c) || c == ',' || c == '[' || c == ']') {
            ++i;
        } else {
            fail("'%s': unexpected byte 0x%02x at offset %zu (token ids only)", path.c_str(), c, i);
        }
    }
    if (p.ids.empty()) {
        fail("'%s' holds no token ids", path.c_str());
    }
    return p;
}

void write_raw_f32(const std::filesystem::path & path, const float * v, size_t n) {
    std::FILE * fp = std::fopen(path.string().c_str(), "wb");
    if (fp == nullptr) {
        fail("cannot write '%s'", path.string().c_str());
    }
    const bool ok = std::fwrite(v, sizeof(float), n, fp) == n;
    if (std::fclose(fp) != 0 || !ok) {
        fail("write error on '%s'", path.string().c_str());
    }
}

std::filesystem::path row_file(const std::filesystem::path & dir, const char * kind, int pos) {
    char name[64];
    std::snprintf(name, sizeof(name), "%s_%04d.f32", kind, pos);
    return dir / name;
}

double seconds_since(const std::chrono::steady_clock::time_point & t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// eval-callback tensors of a forced run at the --dump-pos positions, gathered over the calls of the run
struct free_dump {
    std::vector<int>         pos;    // the positions kept, ascending
    std::vector<std::string> order;  // tensor names in the order they were first seen
    std::map<std::string, std::map<int, q4o::record>> rows;  // name -> position -> its row, dims [1, inner...]
    std::set<std::string>    skipped;

    // the records of one call, whose kept tokens (in order) are the positions call_pos
    void add_call(collector & col, const std::vector<int> & call_pos) {
        col.make_names_unique();
        for (auto & r : col.items) {
            const size_t row = r.data.size() / call_pos.size();
            if (!rows.count(r.name)) {
                order.push_back(r.name);
            }
            for (size_t k = 0; k < call_pos.size(); ++k) {
                q4o::record one;
                one.name    = r.name;
                one.type    = r.type;
                one.dims    = r.dims;
                one.dims[0] = 1;
                one.data.assign(r.data.begin() + (ptrdiff_t) (k * row), r.data.begin() + (ptrdiff_t) ((k + 1) * row));
                rows[r.name][call_pos[k]] = std::move(one);
            }
        }
        col.items.clear();
        skipped.insert(col.skipped.begin(), col.skipped.end());
        col.skipped.clear();
    }

    // one record per name, dims [positions, inner...]; the inner dims are flattened where the calls disagree on
    // them (a 1-token call drops trailing dims of size 1)
    void write_to(q4o::file & f) const {
        for (const auto & name : order) {
            const auto & by_pos = rows.at(name);
            if (by_pos.size() != pos.size()) {
                std::printf("  dump: %s is missing at %zu of %zu positions, not written\n", name.c_str(),
                            pos.size() - by_pos.size(), pos.size());
                continue;
            }
            const q4o::record & first = by_pos.begin()->second;
            bool same = true, same_n = true;
            for (const auto & kv : by_pos) {
                same   = same && kv.second.dims == first.dims && kv.second.type == first.type;
                same_n = same_n && kv.second.data.size() == first.data.size() && kv.second.type == first.type;
            }
            if (!same_n) {
                std::printf("  dump: %s has rows of different sizes, not written\n", name.c_str());
                continue;
            }
            q4o::record r;
            r.name = name;
            r.type = first.type;
            r.dims = same ? first.dims : std::vector<uint64_t>{ 1, first.numel() };
            r.dims[0] = u64(pos.size());
            for (int p : pos) {
                const auto & d = by_pos.at(p).data;
                r.data.insert(r.data.end(), d.begin(), d.end());
            }
            f.records.push_back(std::move(r));
        }
    }
};

// The forced run: the T tokens of `all` in calls of `ub` tokens (n_batch = n_ubatch = ub), logits at every position,
// returned as T rows of n_vocab. With fd, the eval-callback tensors at fd->pos are gathered into it. f, when given,
// receives the context settings (cfg.*).
std::vector<float> forced_logits(const settings & s, llama_model * m, const std::vector<llama_token> & all, int ub,
                                 free_dump * fd, std::vector<int32_t> & sizes, q4o::file * f) {
    const int nv = n_vocab_of(m);
    const int T  = (int) all.size();
    collector col;
    col.mode  = s.intermediates;
    col.slice = true;
    llama_context * ctx = make_ctx(m, s, (uint32_t) ub, 1, LLAMA_CONTEXT_TYPE_DEFAULT, fd ? &col : nullptr, nullptr);
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    std::vector<float> logits((size_t) T * (size_t) nv);
    sizes.clear();
    for (int i0 = 0; i0 < T; i0 += ub) {
        const int n = std::min(ub, T - i0);
        std::vector<entry> es;
        for (int i = i0; i < i0 + n; ++i) {
            es.push_back({ all[(size_t) i], i, 0, true, nullptr });
        }
        std::vector<int> call_pos;
        if (fd) {
            col.keep.clear();
            for (int q : fd->pos) {
                if (q >= i0 && q < i0 + n) {
                    col.keep.push_back(q - i0);
                    call_pos.push_back(q);
                }
            }
            col.active      = !col.keep.empty();
            col.call_tokens = n;
        }
        const auto idx = process(ctx, b, es, 0);
        for (int i = 0; i < n; ++i) {
            const float * l = llama_get_logits_ith(ctx, idx[(size_t) i]);
            if (l == nullptr) {
                fail("forced: no logits at position %d", i0 + i);
            }
            std::copy(l, l + nv, logits.begin() + (ptrdiff_t) ((size_t) (i0 + i) * (size_t) nv));
        }
        sizes.push_back(n);
        if (fd && col.active) {
            fd->add_call(col, call_pos);
        }
    }
    if (f) {
        add_cfg(*f, s, ctx, (uint32_t) ub, 1);
    }
    llama_batch_ext_free(b);
    llama_free(ctx);
    return logits;
}

// P prompt tokens, N = s.greedy generated ones, T = P + N. Contexts have n_batch = n_ubatch = T, so the prompt (greedy
// run) and all T tokens (forced run) are one ubatch each, unless NAME=FILE@U splits the forced run into calls of U.
void run_free(const settings & s, llama_model * m, const free_prompt & p) {
    const llama_vocab * vocab = llama_model_get_vocab(m);
    const int nv = n_vocab_of(m);
    const int P  = (int) p.ids.size();
    const int N  = s.greedy;
    const int T  = P + N;
    for (const llama_token t : p.ids) {
        if (t < 0 || t >= nv) {
            fail("%s: token id %d is outside the vocabulary of %d", p.name.c_str(), t, nv);
        }
    }
    if ((uint32_t) T > s.n_ctx) {
        fail("%s: %d prompt + %d generated tokens do not fit --n-ctx %u", p.name.c_str(), P, N, s.n_ctx);
    }
    const uint32_t cap = (uint32_t) T;
    const int      ub  = p.ubatch > 0 ? std::min(p.ubatch, T) : T;
    const std::filesystem::path dir = std::filesystem::path(s.out) / p.name;
    std::filesystem::create_directories(dir);
    std::printf("%s: %d prompt tokens, %d greedy tokens\n", p.name.c_str(), P, N);
    if (ub != T) {
        std::printf("  forced run in calls of %d tokens\n", ub);
    }

    // 1. greedy, as llama-simple does it: the prompt in one call with logits at its last token, then one token per
    //    call; row k (position P-1+k) chooses continuation token k by argmax (the first index of the maximum)
    std::vector<llama_token> cont;
    std::vector<float> greedy_rows;
    std::vector<int32_t> g_sizes, g_pos;
    if (N > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        llama_context * ctx = make_ctx(m, s, cap, 1, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr, nullptr);
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        std::vector<entry> es;
        for (int i = 0; i < P; ++i) {
            es.push_back({ p.ids[(size_t) i], i, 0, i == P - 1, nullptr });
        }
        int32_t last = process(ctx, b, es, 0).back();
        g_sizes.push_back(P);
        for (int k = 0; k < N; ++k) {
            const int pos = P - 1 + k;
            const size_t at = greedy_rows.size();
            append_logits(ctx, last, nv, greedy_rows);
            const float * l = greedy_rows.data() + at;
            for (int v = 0; v < nv; ++v) {
                if (!std::isfinite(l[v])) {
                    fail("%s: greedy: non-finite logit at position %d", p.name.c_str(), pos);
                }
            }
            write_raw_f32(row_file(dir, "greedy", pos), l, (size_t) nv);
            const llama_token t = argmax(l, nv);
            cont.push_back(t);
            g_pos.push_back(pos);
            if (k + 1 < N) {
                last = process(ctx, b, { { t, P + k, 0, true, nullptr } }, 0)[0];
                g_sizes.push_back(1);
            }
        }
        llama_batch_ext_free(b);
        llama_free(ctx);
        std::string text;
        for (const llama_token t : cont) {
            text += piece(vocab, t);
        }
        std::printf("  greedy: %.1f s; continuation:", seconds_since(t0));
        for (const llama_token t : cont) {
            std::printf(" %d", t);
        }
        std::printf("\n  greedy text: %s\n", json_str(text).c_str());
    }

    // 2. forced: prompt + continuation in one call (or in calls of ub tokens), logits at every position
    std::vector<llama_token> all = p.ids;
    all.insert(all.end(), cont.begin(), cont.end());
    q4o::file f;
    std::vector<float> logits;
    std::vector<int32_t> sizes;
    {
        const auto t0 = std::chrono::steady_clock::now();
        q4o::file cfg;
        logits = forced_logits(s, m, all, ub, nullptr, sizes, &cfg);
        double max_diff = 0.0;
        int top1_same = 0;
        for (int i = 0; i < T; ++i) {
            const float * l = logits.data() + (size_t) i * nv;
            for (int v = 0; v < nv; ++v) {
                if (!std::isfinite(l[v])) {
                    fail("%s: forced: non-finite logit at position %d", p.name.c_str(), i);
                }
            }
            write_raw_f32(row_file(dir, "forced", i), l, (size_t) nv);
            if (i >= P - 1 && i < T - 1) {
                const int k = i - (P - 1);
                const float * g = greedy_rows.data() + (size_t) k * nv;
                for (int v = 0; v < nv; ++v) {
                    max_diff = std::max(max_diff, (double) std::fabs((double) l[v] - (double) g[v]));
                }
                top1_same += argmax(l, nv) == cont[(size_t) k];
            }
        }
        std::printf("  forced: %.1f s; argmax = greedy token at %d of %d positions; max |logit diff| forced vs greedy "
                    "rows %.4g\n", seconds_since(t0), top1_same, N, max_diff);

        f.add_i32("prompt_tokens", { u64(P) }, p.ids);
        f.add_i32("continuation", { u64(N) }, cont);
        f.add_i32("tokens", { u64(T) }, all);
        f.add_i32("positions", { u64(T) }, iota_i32(T));
        f.add_i32("process_sizes", { u64(sizes.size()) }, sizes);
        f.add_i32("logit_positions", { u64(T) }, iota_i32(T));
        f.add_i32("greedy_process_sizes", { u64(g_sizes.size()) }, g_sizes);
        f.add_i32("greedy_logit_positions", { u64(g_pos.size()) }, g_pos);
        add_scalar(f, "n_vocab", nv);
        for (auto & r : cfg.records) {
            f.records.push_back(std::move(r));
        }
    }
    q4o::write((std::filesystem::path(s.out) / (p.name + ".q4o")).string(), f);
    std::printf("  wrote %s.q4o and %d + %d rows of %d floats in %s\n", p.name.c_str(), T, N, nv, dir.string().c_str());

    // 3. --dump-pos: the forced run again with the eval callback; its logits must be those of step 2 bit for bit
    if (!s.dump_pos.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        free_dump fd;
        for (int q : s.dump_pos) {
            if (q < T) {
                fd.pos.push_back(q);
            }
        }
        if (fd.pos.empty()) {
            std::printf("  dump: no --dump-pos position below %d\n", T);
            return;
        }
        std::vector<int32_t> sizes_cb;
        const std::vector<float> logits_cb = forced_logits(s, m, all, ub, &fd, sizes_cb, nullptr);
        const double d = max_abs_diff(logits_cb, logits);
        bool same_bits = logits_cb.size() == logits.size() &&
                         std::memcmp(logits_cb.data(), logits.data(), logits.size() * sizeof(float)) == 0;
        std::printf("  dump: %.1f s; eval callback on vs off: logits %s (max |diff| %.3g)\n", seconds_since(t0),
                    same_bits ? "bit-identical" : "DIFFER", d);
        if (!same_bits) {
            fail("%s: the eval callback changed the forced logits (max diff %.3g)", p.name.c_str(), d);
        }
        for (const auto & n : fd.skipped) {
            std::printf("  dump: not recorded: %s\n", n.c_str());
        }
        q4o::file df;
        std::vector<int32_t> pp(fd.pos.begin(), fd.pos.end());
        df.add_i32("dump_positions", { u64(pp.size()) }, pp);
        df.add_i32("tokens", { u64(T) }, all);
        df.add_i32("process_sizes", { u64(sizes.size()) }, sizes);
        fd.write_to(df);
        const std::string path = (std::filesystem::path(s.out) / (p.name + ".dump.q4o")).string();
        q4o::write(path, df);
        std::printf("  wrote %s (%zu records)\n", path.c_str(), df.records.size());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// tokenizer cases

bool valid_utf8(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char) s[i];
        size_t n = 0;
        uint32_t cp = 0;
        if (c < 0x80) {
            i += 1;
            continue;
        } else if ((c & 0xe0) == 0xc0) {
            n = 1;
            cp = c & 0x1f;
        } else if ((c & 0xf0) == 0xe0) {
            n = 2;
            cp = c & 0x0f;
        } else if ((c & 0xf8) == 0xf0) {
            n = 3;
            cp = c & 0x07;
        } else {
            return false;
        }
        for (size_t k = 1; k <= n; ++k) {
            if (i + k >= s.size()) {
                return false;
            }
            const unsigned char cc = (unsigned char) s[i + k];
            if ((cc & 0xc0) != 0x80) {
                return false;
            }
            cp = (cp << 6) | (cc & 0x3f);
        }
        const uint32_t min_cp = n == 1 ? 0x80 : n == 2 ? 0x800 : 0x10000;
        if (cp < min_cp || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) {
            return false;
        }
        i += n + 1;
    }
    return true;
}

std::string json_str(const std::string & s) {
    std::string o = "\"";
    for (const char ch : s) {
        const unsigned char c = (unsigned char) ch;
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:
                if (c < 0x20 || c == 0x7f) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o += ch;
                }
        }
    }
    return o + "\"";
}

std::string hex(const std::string & s) {
    static const char * d = "0123456789abcdef";
    std::string o;
    for (const char ch : s) {
        const unsigned char c = (unsigned char) ch;
        o += d[c >> 4];
        o += d[c & 15];
    }
    return o;
}

std::string json_ids(const std::vector<llama_token> & ids) {
    std::string o = "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        o += (i ? ", " : "") + std::to_string(ids[i]);
    }
    return o + "]";
}

void run_tokenize(const settings & s) {
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * m = llama_model_load_from_file(s.model.c_str(), mp);
    if (m == nullptr) {
        fail("cannot load '%s'", s.model.c_str());
    }
    if (!s.free) {
        check_fixed_tokens(m);
    }
    const llama_vocab * vocab = llama_model_get_vocab(m);
    const int nv = llama_vocab_n_tokens(vocab);

    std::string j = "{\n";
    j += "  \"format\": \"q4oracle-tokenize-1\",\n";
    j += "  \"specification\": \"llama.cpp PR #33626 (commit c1ba741d)\",\n";
    j += "  \"model\": " + json_str(std::filesystem::path(s.model).filename().string()) + ",\n";
    j += "  \"n_vocab\": " + std::to_string(nv) + ",\n";
    j += "  \"bos\": " + std::to_string(llama_vocab_bos(vocab)) + ",\n";
    j += "  \"eos\": " + std::to_string(llama_vocab_eos(vocab)) + ",\n";
    j += "  \"eot\": " + std::to_string(llama_vocab_eot(vocab)) + ",\n";
    j += "  \"nl\": " + std::to_string(llama_vocab_nl(vocab)) + ",\n";
    j += "  \"pad\": " + std::to_string(llama_vocab_pad(vocab)) + ",\n";
    j += std::string("  \"add_bos\": ") + (llama_vocab_get_add_bos(vocab) ? "true" : "false") + ",\n";
    j += std::string("  \"add_eos\": ") + (llama_vocab_get_add_eos(vocab) ? "true" : "false") + ",\n";

    std::vector<llama_token> eog;
    for (llama_token t = 0; t < nv; ++t) {
        if (llama_vocab_is_eog(vocab, t)) {
            eog.push_back(t);
        }
    }
    j += "  \"eog_ids\": " + json_ids(eog) + ",\n";

    j += "  \"special_tokens\": [\n";
    bool first = true;
    for (llama_token t = 0; t < nv; ++t) {
        const int attr = (int) llama_vocab_get_attr(vocab, t);
        if (attr == LLAMA_TOKEN_ATTR_NORMAL) {
            continue;
        }
        const std::string text = llama_vocab_get_text(vocab, t);
        j += first ? "" : ",\n";
        first = false;
        j += "    {\"id\": " + std::to_string(t) + ", \"text\": " + (valid_utf8(text) ? json_str(text) : json_str(hex(text))) +
             ", \"attr\": " + std::to_string(attr) +
             ", \"control\": " + (llama_vocab_is_control(vocab, t) ? "true" : "false") +
             ", \"eog\": " + (llama_vocab_is_eog(vocab, t) ? "true" : "false") + "}";
    }
    j += "\n  ],\n";

    j += "  \"cases\": [\n";
    first = true;
    int n_cases = 0;
    auto add_case = [&](const std::string & text, bool add_special, bool parse_special) {
        const auto ids = tokenize(vocab, text, add_special, parse_special);
        std::string pieces = "[";
        for (size_t i = 0; i < ids.size(); ++i) {
            pieces += (i ? ", " : "") + json_str(hex(piece(vocab, ids[i])));
        }
        pieces += "]";
        const std::string detok = detokenize(vocab, ids, true);
        const std::string plain = detokenize(vocab, ids, false);
        j += first ? "" : ",\n";
        first = false;
        j += "    {\"text\": " + json_str(text) +
             ", \"add_special\": " + (add_special ? "true" : "false") +
             ", \"parse_special\": " + (parse_special ? "true" : "false") +
             ",\n     \"ids\": " + json_ids(ids) +
             ",\n     \"pieces_hex\": " + pieces +
             ",\n     \"detok\": " + (valid_utf8(detok) ? json_str(detok) : "null") +
             ", \"detok_hex\": " + json_str(hex(detok)) +
             ",\n     \"detok_no_special\": " + (valid_utf8(plain) ? json_str(plain) : "null") +
             ", \"detok_no_special_hex\": " + json_str(hex(plain)) + "}";
        n_cases++;
    };
    for (const char * t : k_tok_texts) {
        add_case(t, false, false);
        add_case(t, false, true);
    }
    for (const char * t : k_tok_add_special_texts) {
        add_case(t, true, true);
    }
    add_case(k_prompt_text, false, true);
    j += "\n  ]\n}\n";

    std::FILE * fp = std::fopen(s.tokenize_out.c_str(), "wb");
    if (fp == nullptr) {
        fail("cannot write '%s'", s.tokenize_out.c_str());
    }
    const bool ok = std::fwrite(j.data(), 1, j.size(), fp) == j.size();
    if (std::fclose(fp) != 0 || !ok) {
        fail("write error on '%s'", s.tokenize_out.c_str());
    }
    std::printf("wrote %s (%d cases, %zu eog ids)\n", s.tokenize_out.c_str(), n_cases, eog.size());
    llama_model_free(m);
}

// ---------------------------------------------------------------------------------------------------------------------

void print_model(const llama_model * m) {
    char desc[256];
    llama_model_desc(m, desc, sizeof(desc));
    std::printf("model: %s; %d layers + %d MTP, n_embd_out %d, n_vocab %d\n", desc, llama_model_n_layer(m),
                llama_model_n_layer_nextn(m), llama_model_n_embd_out(m), n_vocab_of(m));
}

bool has_run(const settings & s, const char * r) {
    return std::find(s.runs.begin(), s.runs.end(), r) != s.runs.end();
}

}  // namespace

int main(int argc, char ** argv) {
    settings s = parse_args(argc, argv);

    // a quantised cache keeps llama.cpp's default rotation; otherwise the switch is inert, but pinned
    if (!ggml_is_quantized(s.kv)) {
#ifdef _WIN32
        _putenv_s("LLAMA_ATTN_ROT_DISABLE", "1");
#else
        setenv("LLAMA_ATTN_ROT_DISABLE", "1", 1);
#endif
    }

    // ggml-cpu's tiled K-quant matmul (GGML_CPU_TILED_MM, on by default at c1ba741d: tiled/tiled.cpp:572-581) is
    // taken per expert when 8 or more tokens of the ubatch are routed to it, so a row depends on the other tokens of
    // its ubatch. Pin it (the goldens were made with it on) unless the caller set it, and print it with the settings.
    if (std::getenv("GGML_CPU_TILED_MM") == nullptr) {
#ifdef _WIN32
        _putenv_s("GGML_CPU_TILED_MM", "1");
#else
        setenv("GGML_CPU_TILED_MM", "1", 1);
#endif
    }
    std::printf("GGML_CPU_TILED_MM=%s\n", std::getenv("GGML_CPU_TILED_MM"));

    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    std::printf("system: %s\n", llama_print_system_info());

    if (!s.tokenize_out.empty()) {
        run_tokenize(s);
        if (s.out.empty() && !s.smoke) {
            llama_backend_free();
            return 0;
        }
    }

    if (!s.prompt_ids.empty()) {
        std::vector<free_prompt> prompts;
        for (const auto & a : s.prompt_ids) {
            prompts.push_back(read_free_prompt(a));
        }
        const auto t0 = std::chrono::steady_clock::now();
        llama_model * m = load_model(s, false);
        std::printf("model loaded in %.1f s (check_tensors on)\n", seconds_since(t0));
        print_model(m);
        for (const auto & p : prompts) {
            run_free(s, m, p);
        }
        llama_model_free(m);
        llama_backend_free();
        return 0;
    }

    llama_model * m = load_model(s, false);
    print_model(m);
    if (!s.free) {
        check_fixed_tokens(m);
    }

    if (s.smoke) {
        const std::vector<float> l = batch_logits(s, m, nullptr);
        const int nv = n_vocab_of(m);
        if (!all_finite(l)) {
            fail("smoke: non-finite logits");
        }
        std::printf("smoke: %zu tokens decoded in one ubatch, logits finite, argmax at the last position %d\n",
                    k_prompt.size(), argmax(l.data() + (k_prompt.size() - 1) * (size_t) nv, nv));
        if (s.out.empty()) {
            llama_model_free(m);
            llama_backend_free();
            return 0;
        }
    }

    std::vector<float> ref;
    if (has_run(s, "batch") || has_run(s, "seq2") || has_run(s, "mtp") || has_run(s, "decode") || has_run(s, "chunked") ||
        has_run(s, "long") || has_run(s, "cut")) {
        if (has_run(s, "batch")) {
            run_batch(s, m, ref);
        } else {
            ref = batch_logits(s, m, nullptr);
        }
    }
    if (has_run(s, "decode")) {
        const auto l = run_decode(s, m);
        std::printf("  decode vs batch, max |logit diff| = %.3g\n", max_abs_diff(l, ref));
    }
    if (has_run(s, "chunked")) {
        const auto l = run_chunked(s, m);
        std::printf("  chunked vs batch, max |logit diff| = %.3g\n", max_abs_diff(l, ref));
    }
    if (has_run(s, "seq2")) {
        run_seq2(s, m, ref);
    }
    if (has_run(s, "state")) {
        run_state(s, m);
    }
    if (has_run(s, "long")) {
        run_long(s, m, ref);
    }
    if (has_run(s, "cut")) {
        run_cut(s, m, ref);
    }
    llama_model_free(m);

    if (has_run(s, "mtp")) {
        run_mtp(s, ref);
    }

    llama_backend_free();
    return 0;
}
