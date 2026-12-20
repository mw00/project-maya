// include/strata/core/tap_plan.hpp - which layer's tensor a DFlash2 tap row is taken from (header-only, no GPU).
//
// A drafter pack names the target layers whose hidden state it reads (`cfg taps`, tools/dflash2_pack.py: dc["target_layer_ids"]).
// There are two styles of tap (generate.cpp --draft-tap):
//
//   output       the layer's completed output - the residual after its FFN write, averaged over the hyper-connection streams
//                (kernels::df2_tap_gr).  This is what every pinned pack was measured with (incoai/Qwen3.8-Flash-Next-DFlash2) and stays
//                the default: a start with no --draft-tap reads exactly the bytes it read before.
//   block-input  the input of the NEXT layer - after that layer's hyper-connection mix and per-stream GemmaRMSNorm, immediately
//                before attention (the tensor Qwen4's attention consumes; vLLM's aux_hidden_state_layers hook captures it at layer+1,
//                shape [tokens, n_embd]).  The RadixArk Qwen4-35B-A3B-DFlash2 checkpoint and SGLang's DFLASH taps are trained on it.
//                Taken from the verifier's `mixed` buffer of the tapped layer.
//
// One place maps a pack's target ids to the layer a stage of a layer split taps, so the capture, the gathered row (slot0) and the
// count the drafter allocated can never disagree.  The vLLM ring/KV and selector notes do not apply here: Strata's drafter keeps its
// own fixed K/V ring (kRing slots) and its selector reads only the rows it computed.
#pragma once

#include <string>
#include <vector>

namespace strata::core::tap_plan {

enum class Style { Output, BlockInput };

/// `--draft-tap`'s value.  "" is not a style: the caller keeps its default.  `block` is accepted as the short word for block-input.
inline bool parse_style(const char* text, Style* out) {
    if (text == nullptr || out == nullptr) return false;
    const std::string s(text);
    if (s.empty() || s == "output") { *out = Style::Output; return true; }
    if (s == "block-input" || s == "block_input" || s == "block") { *out = Style::BlockInput; return true; }
    return false;
}

inline const char* style_name(Style s) { return s == Style::BlockInput ? "block-input" : "output"; }

/// Default tap style when the caller did not pass `--draft-tap` explicitly:
///   1. an explicit `cfg tap <style>` in the pack index always wins;
///   2. otherwise a Qwen4 DFlash2 pack (`cfg source` naming Qwen4/RadixArk, or the Qwen4-35B-A3B trunk geometry
///      n_embd=2048, n_layers=40) defaults to `block-input` (matching terminal/strata_control/drafting.py QWEN4_TAP);
///   3. every other pack (including pinned incoai/Flash-Next packs, n_embd=2560, n_layers=48) keeps `output`.
inline Style resolve_default(const std::string& pack_tap, const std::string& pack_source, int n_embd, int n_layers) {
    if (!pack_tap.empty()) {
        Style s = Style::Output;
        if (parse_style(pack_tap.c_str(), &s)) return s;
    }
    std::string lower = pack_source;
    for (char& ch : lower) if (ch >= 'A' && ch <= 'Z') ch = (char) (ch - 'A' + 'a');
    if (lower.find("qwen4") != std::string::npos || lower.find("radixark") != std::string::npos)
        return Style::BlockInput;
    if (n_embd == 2048 && n_layers == 40) return Style::BlockInput;
    return Style::Output;
}

/// The tensor a target layer id names: the completed output of `requested`, or the block input of the layer after it.
inline int layer_of(int requested, Style s) { return s == Style::BlockInput ? requested + 1 : requested; }

/// Is this target id one the model can serve?  Both styles stop one short of the last layer: an output tap there is the model head's
/// own input (nothing follows to read it), and a block-input tap at layer n_layers - 1 needs layer n_layers, which does not exist.
inline bool requested_ok(int requested, int n_layers) { return requested >= 0 && requested < n_layers - 1; }

/// How many taps the whole chain keeps: the drafter's tap count (its landing buffer is [rows][this][n_embd]).
inline int total(const std::vector<int>& requested, int n_layers) {
    int n = 0;
    for (int r : requested) if (requested_ok(r, n_layers)) ++n;
    return n;
}

/// The tap layers a stage [lb, le) keeps, in the pack's order (its buffer's slot order).
inline std::vector<int> stage_layers(const std::vector<int>& requested, Style s, int lb, int le, int n_layers) {
    std::vector<int> out;
    for (int r : requested) {
        if (!requested_ok(r, n_layers)) continue;
        const int l = layer_of(r, s);
        if (l < lb || l >= le) continue;
        out.push_back(l);
    }
    return out;
}

/// The slot in the pack's order where this stage's first kept tap goes in the gathered row ([rows][total][n_embd]).
inline int slot0(const std::vector<int>& requested, Style s, int lb, int n_layers) {
    int n = 0;
    for (int r : requested) {
        if (!requested_ok(r, n_layers)) continue;
        if (layer_of(r, s) < lb) ++n;
    }
    return n;
}

}  // namespace strata::core::tap_plan
