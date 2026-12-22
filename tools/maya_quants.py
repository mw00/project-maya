"""tools/maya_quants.py - Maya's quants by the names users see: the model first, then the tier by its routed experts'
bits, the same meaning for every model - XS ~1.6-1.7, S ~2-2.5, M ~3-3.5, L ~4+ (a rebuild: -v2, -v3).

    on screen       "MiniMax M3.1 · Maya-XS"                        shown(family, key), config_label(cfg)
    setup ids       --model minimax-maya-xs                         resolve(name)
    files           <Model>-Maya-<Tier>-<maintype>-0000N-of-0000M.gguf, one repo per model (<Model>-Maya-GGUF)
    configs         maya-minimax-maya-xs.json                       config_stem(family, key)

Qwen4-35B-A3B has no Maya quant: unsloth's 23 GGUFs keep unsloth's names, with no tier ("Qwen4-35B-A3B · UD-Q4_K_XL",
--model qwen4-ud-q4_k_xl, maya-qwen4-ud-q4_k_xl.json - QWEN4_QUANTS).

Every name a quant had before stays an alias, so nothing installed or typed before breaks: a GLM download's name
(--model Maya-S24, Maya-S-v2-IQ2_XXS, EXL3-3.05bpw ...), --ds4-quant maya-xs, --mm3-quant gguf-xs, and the installer
records of configs written before (their "quant" / "ds4_quant" / "mm3_quant" keys are what the setup still writes).
The files already published keep their names (their manifests list them).
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

FAMILIES = ("glm", "deepseek", "minimax", "qwen", "hy4", "ik2", "ling", "qwen4moe", "nemochonk")
# ("qwen": CYBER-FROST-3.8-PS, the Qwen3.8-Flash-Next fine-tune - qwen4exp, on the `maya` engine's own Qwen path)
# ("ik2": thinkingmachines' Inkling 2 on maya-ik2 - Inkling-2-Mini, and the 594B Inkling-2-Small on the same engine:
#  its files are one more file set of the family, IK2_SMALL_QUANT; its name IK2_SMALL / IK2_SMALL_SHOWN)
# ("qwen4moe": Qwen4-35B-A3B on maya-qwen4moe, the Qwen4 MoE engine.  Its own key, never "qwen": Qwen3.8 and
#  CYBER-FROST keep "qwen" and the `maya` engine, though both GGUFs say qwen4exp.  The same word everywhere the family
#  is named: the engine (maya-qwen4moe), its INFO engine_kind, the setup's installer record and --qwen4moe-quant,
#  tools/qwen4moe_detect.py's FAMILY; the configs say qwen4 - maya-qwen4-<key>.json)
QWEN4 = "qwen4moe"
MODEL = {"glm": "GLM-5.3-Flash", "deepseek": "DeepSeek-V4.1-Flash-1017", "minimax": "MiniMax-M3.1-Flash",
         "qwen": "CYBER-FROST-3.8-PS", "hy4": "Hy4-Flash", "ik2": "Inkling-2-Mini", "ling": "Ling-3.2-air",
         QWEN4: "Qwen4-35B-A3B", "nemochonk": "NemoChonk-Nano-95B-A7B-Preview"}   # (NemoChonk: maya-nemochonk)
SHOWN = {"glm": "GLM-5.3-Flash", "deepseek": "DeepSeek V4.1", "minimax": "MiniMax M3.1",
         "qwen": "Qwen-3.8-Flash-Next (CYBER-FROST)", "hy4": "Hy4-Flash",
         "ik2": "Inkling 2 Mini", "ling": "Ling-3.2-air",
         QWEN4: "Qwen4-35B-A3B", "nemochonk": "NemoChonk Nano 95B-A7B"}   # the model's name on screen (the chat header: serve/web/lib.js's
                                                         # modelName(id, true), "Qwen-3.8-Flash-Next"); its ids stay
SEP = " · "

# Each model's own defaults - what its config gets (the setup, the dashboard's switch to it) and what a config without
# them runs with: its sampling as its developer publishes it (no top-k, min-p or penalties unless they name one) and the
# thinking level a request without one gets.  Every quant of a model the same (Maya's, unsloth's, orcarouter's, EXL3).
#   GLM-5.3-Flash: zai-org/GLM-5.3-Flash generation_config.json - temperature 1.0, top_p 0.95; the level its card's
#     default, Max (the owner, 2026-10-27; it was Maya's High)
#   DeepSeek-V4.1-Flash-1017: deepseek-ai's card ("Recommended sampling parameters") - temperature 1.0, top_p 1.0;
#     the level its encoder's default, high (a reasoning effort of 75); orcarouter's card names none (its base's)
#   MiniMax-M3.1-Flash: MiniMaxAI's card and generation_config.json (54e4e69) - temperature 1.0, top_p 0.95; no
#     default effort named, so "auto" (the template's own: the model decides whether to think)
MODEL_DEFAULTS = {
    "glm": ({"temperature": 1.0, "top_p": 0.95}, "max"),
    "deepseek": ({"temperature": 1.0, "top_p": 1.0}, "high"),
    "minimax": ({"temperature": 1.0, "top_p": 0.95}, "auto"),
    # CYBER-FROST-3.8-PS: Blackfrost-AI/CYBER-FROST-3.8-BF16 generation_config.json and card - temperature 1.0, top_p
    # 0.95, top_k 20; thinking on, its template's default effort xhigh
    "qwen": ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "xhigh"),
    # Hy4-flash: tencent/Hy4-flash generation_config.json and card ("Recommended sampling parameters") - temperature
    # 0.9, top_p 1.0, no top-k (its -1); reasoning_effort high its template's default (no_think: direct answers)
    "hy4": ({"temperature": 0.9, "top_p": 1.0}, "high"),
    # Inkling-2-Small (maya-ik2, docs/INKLING2.md): thinkingmachines' card and files name no sampling (its
    # generation_config.json, 885d78b: the end and pad tokens only), so plain sampling - temperature 1.0, top_p 1.0;
    # the level its template's own default, 0.9 - "high" by name (the template is Inkling-2-Mini's, the same file and
    # the same levels)
    "ik2": ({"temperature": 1.0, "top_p": 1.0}, "high"),
    # Inkling-2-Mini (the setup's Inkling 2; model_key "ik2-mini"), its author's values (PR
    # #1095): thinkingmachines/Inkling-2-Mini's generation_config.json - temperature 1.0, top_p 1.0, no top-k, no
    # penalties; the level its template's own default, 0.9 - "high" by name (the page offers none / low / medium /
    # high / max: its xhigh is max's 0.99; a client's "minimal" reaches its template as its own 0.1, where the server
    # reads it as off for the other models)
    "ik2-mini": ({"temperature": 1.0, "top_p": 1.0}, "high"),
    # GLM-5.3 (744B, glm-dsa: model_key "glm53", serve/glm_dsa_product.py): zai-org/GLM-5.3's
    # generation_config.json and card - temperature 1.0, top_p 0.95 (no top-k, min-p or penalties); reasoning_effort
    # low / high / max, max its default.  Its own entry, so that no quant of it takes GLM-5.3-Flash's tuned values
    # (QUANT_SAMPLING / QUANT_THINK_BUDGET are keyed by this key, not by the family both share)
    "glm53": ({"temperature": 1.0, "top_p": 0.95}, "max"),
    # Ling-3.2-air (maya-ling): inclusionAI/Ling-3.2-air's generation_config.json - do_sample, temperature 1.0,
    # top_p 0.95, top_k 20 (no min-p, no penalties); its chat template has one switch, enable_thinking, on unless a
    # request turns it off ("detailed thinking on" / "off" in the system turn) - "high" by name, the page offers
    # Off and High (serve/frontend.py thinking_levels)
    "ling": ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "high"),
    # Qwen4-35B-A3B (maya-qwen4moe): Qwen/Qwen4-35B-A3B's card ("Thinking Mode": temperature 1.0, top_p 0.95, top_k
    # 20; its min_p 0, presence_penalty 0 and repetition_penalty 1.0 change nothing), and unsloth's GGUFs say the same
    # (general.sampling.temp / .top_p / .top_k at QWEN4_REVISION); the level the card's default, reasoning_effort
    # high ("By default, Qwen4 operates in thinking mode reasoning_effort=high"; the page offers none / low / high /
    # max, max the template's xhigh - docs/QWEN4MOE_PLAN.md, section 3A)
    QWEN4: ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "high"),
    # NemoChonk-Nano-95B-A7B-Preview (maya-nemochonk): mistralai/NemoChonk-Nano-95B-A7B-Preview card ("Recommended
    # sampling": temperature 1.0, top_p 1.0, min_p 0.005; reasoning_effort low / high / max, high default).
    "nemochonk": ({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}, "high"),
}
GLM53 = "glm53"


# A quant with its own sampling (the owner validated it on that quant, 2026-11-02): GLM-5.3-Flash Maya-XS - temperature
# 0.7, top_p 0.95, min_p 0.05, no penalties.  Every other quant keeps its model's (MODEL_DEFAULTS).  Keyed by
# (model_key, tier): a GLM-5.3 (744B) quant of the same tier is ("glm53", ...), never GLM-5.3-Flash's.
QUANT_SAMPLING = {("glm", "Maya-XS"): {"temperature": 0.7, "top_p": 0.95, "min_p": 0.05},
                  # Qwen3.8-Flash-Next itself (unsloth's UD-IQ2_XS, by its installer "quant"): Qwen/Qwen3.8-Flash-Next's
                  # card, thinking mode - temperature 1.0, top_p 0.95, top_k 20, min_p 0
                  ("qwen", "Qwen3.8-Flash-Next-UD-IQ2_XS"): {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
                  # DeepSeek-V4.1-Flash-1214 Maya-XS (the owner, 15 Dec 2026: "for Maya XS, set the balanced mode as the
                  # default"): the web page's Balanced preset (serve/web/state.js PRESETS.balanced).  By its setup
                  # key: unsloth's 1214 files and 1017's Maya-XS keep DeepSeek's own (MODEL_DEFAULTS["deepseek"])
                  ("deepseek", "1214-maya-xs"): {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}}


def model_defaults(cfg: dict) -> tuple:
    """(sampling, reasoning_effort): a config's model's own defaults (MODEL_DEFAULTS by its model: model_key, the
    quant's own sampling where it has one: QUANT_SAMPLING), copies."""
    key = model_key(cfg)
    sampling, effort = MODEL_DEFAULTS.get(key, MODEL_DEFAULTS["glm"])
    own = QUANT_SAMPLING.get((key, config_key(cfg))) or QUANT_SAMPLING.get((key, tier_of(cfg)), sampling)
    return dict(own), effort


_g53 = None


def is_glm53(cfg: dict) -> bool:
    """Whether `cfg` runs GLM-5.3 (744B, glm-dsa) rather than GLM-5.3-Flash: its pack's header says so
    (serve/glm_dsa_product.py's config_is_glm_dsa).  Read where it is asked: a config without a glm-dsa pack - every
    config but GLM-5.3's - is answered as before."""
    global _g53
    if not isinstance(cfg, dict) or "--glm-pack" not in [str(a) for a in (cfg.get("args") or [])[:-1]]:
        return False
    if _g53 is None:
        try:
            from serve import glm_dsa_product as g53
        except ImportError:                            # (tools/ alone on the path: the module by its file)
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "maya_glm_dsa_product", Path(__file__).resolve().parents[1] / "serve" / "glm_dsa_product.py")
            g53 = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(g53)
        _g53 = g53
    return _g53.config_is_glm_dsa(cfg)


def model_key(cfg: dict) -> str:
    """The model a config runs, as MODEL_DEFAULTS, QUANT_SAMPLING and QUANT_THINK_BUDGET are keyed: its family
    (family_of), and "glm53" for GLM-5.3 (744B), which shares the "glm" family (engine, server, setup) with
    GLM-5.3-Flash but not its defaults."""
    fam = family_of(cfg)
    if fam == "ik2" and is_ik2_mini(cfg):
        return IK2_MINI
    return GLM53 if fam == "glm" and is_glm53(cfg) else fam


IK2_MINI = "ik2-mini"


def is_ik2_mini(cfg: dict) -> bool:
    """An Inkling 2 config that runs Inkling-2-Mini (the setup's: its installer record; one written by hand: its
    model_name or its GGUF's name) rather than Inkling-2-Small."""
    inst = cfg.get("installer") or {}
    if inst.get("ik2_quant"):
        return str(inst["ik2_quant"]).lower() not in IK2_SMALL_QUANTS
    args = [str(a) for a in cfg.get("args") or []]
    gguf = args[args.index("--model") + 1] if "--model" in args[:-1] else ""
    return "mini" in str(cfg.get("model_name") or "").lower() or "mini" in Path(gguf).name.lower()


# The thinking budget (the config's "thinking_budget": tokens, 0 = no limit; the reasoning ends there and the answer
# starts).  GLM-5.3-Flash Maya-XS thinks past 32K on a plain three.js prompt and never answers; 8192 gave complete,
# valid answers fastest.  Only the quants listed here get another default (the owner, 2026-11-02: Maya-XS only); every
# other quant and model keeps 32768.  Keyed by (model_key, tier): a quant's catalog entry in QUANTS (and maya.MODELS)
# carries the tier, so adding the GLM Maya-XS entry there is all it needs to pick this up.
# Qwen4-35B-A3B keeps 32768 as well: its card asks for up to 262,144 reasoning tokens on agentic tasks
# (THINK_BUDGET_MAX, the most the dashboard's field takes, so a user can set it), but no context past 32K has been run
# end to end on maya-qwen4moe yet (serve/models.py CONTEXT_TESTED) - a larger default waits for the long-context runs.
OLD_THINK_BUDGET = 32768
GLM_THINK_BUDGET = 8192
QUANT_THINK_BUDGET = {("glm", "Maya-XS"): GLM_THINK_BUDGET}


def tier_of(cfg: dict) -> str:
    """The tier ("Maya-XS") of the quant a config was set up with (installer.quant: a catalog key or a tier; Qwen4,
    none of whose quants is Maya's: unsloth's name of its installer's qwen4moe_quant, "UD-Q4_K_XL")."""
    fam, quant = family_of(cfg), str((cfg.get("installer") or {}).get("quant") or "")
    if fam == QWEN4:                                   # (no Maya tier: unsloth's name, whichever of its names the
        k = config_key(cfg) or qwen4_key(quant) or quant.lower()   # installer's "quant" holds)
        return QWEN4_NAMES.get(k, quant)
    for f, key, tier, _ in QUANTS:
        if f == fam and quant in (key, tier):
            return tier
    return quant
THINK_BUDGET_MIN, THINK_BUDGET_MAX = 256, 262144


def default_thinking_budget(cfg: dict) -> int:
    """The thinking budget a config without one runs with: its quant's (QUANT_THINK_BUDGET, by model_key), else
    32768.  Inkling 2 has none unless one is set (0: the owner, 2026-11-25 - its budget is an option, not a default)."""
    if family_of(cfg) == "ik2":
        return 0
    return QUANT_THINK_BUDGET.get((model_key(cfg), tier_of(cfg)), OLD_THINK_BUDGET)


def thinking_budget_for(cfg: dict) -> int | None:
    """The "thinking_budget" a setup or a switch writes into `cfg`, or None for 'leave it as it is'.  A value the user
    set (installer.thinking_budget_set, written by the dashboard's field) or any value but the old default stays; a
    config of a quant with its own default (QUANT_THINK_BUDGET) and none set, or still at the old 32768, gets it."""
    new = default_thinking_budget(cfg)
    if new in (OLD_THINK_BUDGET, 0) or (cfg.get("installer") or {}).get("thinking_budget_set"):
        return None
    value = cfg.get("thinking_budget")
    return new if value is None or value == OLD_THINK_BUDGET else None


# GLM-5.3 (744B), a request that asks for Max itself (the owner, 2026-11-07: "normal use stays quick, people who ask
# for max effort get the long budget"): its budget stays the default 32768 (what the config and the dashboard's field
# say, and what a request left at its default level, Max, gets), and a request that names Max may think up to 65536
# tokens - as far as its room allows (serve/server.py THINK_LONG_RESERVE) - while the budget is that default (its
# card's evaluations ran with 64K and more new tokens).  A budget the user set - the dashboard's field
# (installer.thinking_budget_set) or any other value in the config - applies at every level, Max included.  GLM-5.3
# only: the server gives it to a glm-dsa pack (main, Service.think_budget_max); every other model has one budget.
GLM53_MAX_THINK_BUDGET = 65536


def thinking_budget_is_default(cfg: dict) -> bool:
    """Whether `cfg` runs its model's default thinking budget: none set, or exactly the default
    (default_thinking_budget), and not marked as the user's own (installer.thinking_budget_set: the dashboard's
    field)."""
    if (cfg.get("installer") or {}).get("thinking_budget_set"):
        return False
    value = cfg.get("thinking_budget")
    return value is None or value == default_thinking_budget(cfg)


def check_thinking_budget(value) -> int:
    """A thinking budget from the dashboard: 0 (no limit) or 256..262144 tokens; ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        raise ValueError("the thinking budget must be a whole number of tokens")
    value = int(value)
    if value != 0 and not THINK_BUDGET_MIN <= value <= THINK_BUDGET_MAX:
        raise ValueError(f"the thinking budget is 0 (no limit) or {THINK_BUDGET_MIN} to {THINK_BUDGET_MAX} tokens")
    return value


# ggml's blocks (ggml/src/ggml-common.h: weights a block, bytes a block) of the types the routed experts come in
GGML_BLOCKS = {"IQ1_S": (256, 50), "IQ1_M": (256, 56), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ2_S": (256, 82),
               "IQ3_XXS": (256, 98), "IQ3_S": (256, 110), "IQ4_XS": (256, 136), "IQ4_NL": (32, 18), "Q2_K": (256, 84),
               "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_0": (32, 34),
               "MXFP4": (32, 17), "BF16": (1, 2), "F16": (1, 2)}


# The Qwen4 engine's setup module imports nothing of Maya's (clean room): this table is handed to it here, and its
# list of the quants Maya does not offer (NOT_OFFERED) is read for QWEN4_QUANTS below.  It is loaded by its own path,
# beside this file, so the owner's decision is read however this module was imported (as "maya_quants" with tools/
# on the path, or as "tools.maya_quants" with only the tree's root on it), and it is registered under its own name,
# so maya.py's plain "import qwen4moe_setup" gets this one module and sees the use_names below.  It sits beside this
# file: one that cannot be loaded is a broken tree, and is said - never a reason to offer quants the owner withheld.
def _setup_module():
    mod = sys.modules.get("qwen4moe_setup")
    if mod is not None:                          # (already imported by name: maya.py's way)
        return mod
    path = Path(__file__).with_name("qwen4moe_setup.py")
    spec = importlib.util.spec_from_file_location("qwen4moe_setup", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"tools/qwen4moe_setup.py cannot be loaded: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["qwen4moe_setup"] = mod
    return mod


_qwen4moe_setup = _setup_module()
_qwen4moe_setup.use_names(sys.modules[__name__])


# Qwen4-35B-A3B (maya-qwen4moe): unsloth's 23 GGUFs (QWEN4_REPO at QWEN4_REVISION, Apache-2.0), read in place - none is
# Maya's own, so none takes a Maya tier: each is one of the other files (OTHERS) by unsloth's name.  Its key is
# unsloth's name in lower case, its setup id qwen4-<key>, its config maya-qwen4-<key>.json, its full name the model's
# and unsloth's (Qwen4-35B-A3B-UD-Q4_K_XL, the files' own stem), shown "Qwen4-35B-A3B · UD-Q4_K_XL"; the bits of its
# experts (qwen4_bits) go in the catalog's note.  resolve also takes unsloth's Hugging Face name for them
# (unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL).
# The routed experts' types, as the files' headers name them: ffn_gate_exps, ffn_up_exps and ffn_down_exps of the 40
# trunk layers (block_count 41 less nextn_predict_layers 1; the MTP layer, blk.40, left out) - 120 tensors of the same
# size, so the bits a weight are the mean of theirs.  Read from every file of the repo at QWEN4_REVISION.
QWEN4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN4_REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"
QWEN4_ISTA_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
QWEN4_ISTA_REVISION = "59927ab1c064e8e822557d052bc92023ec7e26c3"
QWEN4_ISTA_QUANTS = ("GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")
QWEN4_EXPERT_TYPES = {                                                        # bits
    "UD-IQ1_S": {"IQ1_S": 48, "IQ1_M": 16, "IQ2_XXS": 48, "IQ2_XS": 8},       # 1.84
    "UD-IQ1_M": {"IQ1_M": 16, "IQ2_XXS": 72, "IQ2_XS": 24, "IQ2_S": 8},       # 2.10
    "UD-IQ2_XXS": {"IQ2_XXS": 48, "IQ2_XS": 40, "IQ2_S": 24, "IQ3_XXS": 8},   # 2.31
    "UD-IQ2_XS": {"IQ2_XS": 48, "IQ2_S": 56, "IQ3_XXS": 16},                  # 2.53
    "UD-IQ2_S": {"IQ2_S": 64, "IQ3_XXS": 40, "IQ3_S": 16},                    # 2.85
    "UD-IQ2_M": {"IQ2_S": 16, "IQ3_XXS": 72, "IQ3_S": 32},                    # 3.10
    "UD-Q2_K_XL": {"IQ3_XXS": 80, "IQ3_S": 24, "IQ4_XS": 16},                 # 3.30
    "UD-IQ3_XXS": {"IQ3_XXS": 48, "IQ3_S": 40, "IQ4_XS": 24, "Q4_K": 8},      # 3.52
    "UD-IQ3_S": {"IQ3_XXS": 16, "IQ3_S": 40, "IQ4_XS": 48, "Q4_K": 16},       # 3.85
    "UD-Q3_K_XL": {"IQ3_S": 48, "IQ4_XS": 32, "Q4_K": 40},                    # 4.01
    "UD-IQ4_XS": {"IQ4_XS": 80, "Q4_K": 40},                                  # 4.33
    "UD-IQ4_NL": {"IQ4_XS": 48, "Q4_K": 56, "Q5_K": 16},                      # 4.53
    "UD-Q4_K_S": {"IQ4_XS": 16, "Q4_K": 64, "Q5_K": 40},                      # 4.80
    "UD-Q4_K_M": {"IQ4_XS": 16, "Q4_K": 48, "Q5_K": 48, "Q6_K": 8},           # 5.00
    "UD-Q4_K_XL": {"Q4_K": 48, "Q5_K": 48, "Q6_K": 24},                       # 5.31
    "UD-Q5_K_S": {"IQ4_XS": 16, "Q4_K": 16, "Q5_K": 56, "Q6_K": 32},          # 5.48
    "UD-Q5_K_M": {"Q5_K": 80, "Q6_K": 40},                                    # 5.85
    "UD-Q5_K_XL": {"Q5_K": 64, "Q6_K": 56},                                   # 6.00
    "UD-Q6_K": {"Q5_K": 32, "Q6_K": 88},                                      # 6.28
    "UD-Q6_K_XL": {"Q6_K": 120},                                              # 6.56
    "Q8_0": {"Q8_0": 120},                                                    # 8.50
    "UD-Q8_K_XL": {"Q8_0": 120},                                              # 8.50
    # ISTA-DASLab GSQ-RCO quants (QWEN4_ISTA_REPO at QWEN4_ISTA_REVISION, Apache-2.0; owner, 7 Dec 2026)
    "GSQ-RCO-IQ2_S": {"IQ1_S": 6, "IQ1_M": 6, "IQ2_XXS": 33, "IQ2_XS": 28, "IQ2_S": 15, "IQ3_XXS": 2, "IQ3_S": 30},      # 2.50
    "GSQ-RCO-Q2_K_XL": {"IQ1_S": 3, "IQ2_XXS": 21, "IQ2_XS": 19, "IQ2_S": 28, "IQ3_XXS": 5, "IQ3_S": 44},                # 2.75
    "GSQ-RCO-IQ3_XXS": {"IQ1_M": 2, "IQ2_XXS": 11, "IQ2_XS": 9, "IQ2_S": 22, "IQ3_XXS": 10, "IQ3_S": 66},                # 3.01
    "GSQ-RCO-IQ3_S": {"IQ1_M": 2, "IQ2_XXS": 4, "IQ2_XS": 2, "IQ2_S": 5, "IQ3_XXS": 16, "IQ3_S": 91},                    # 3.26
    "BF16": {"BF16": 120},                                                    # 16.00
}
# FITQ quants of Qwen4-35B-A3B (FITQ 1.0, a trellis quant format: one model.fitq with its MTP layer and n-gram table
# inside; docs/qwen4moe/FITQ.md), in Maya's own repo: their routed experts' bits a weight, from the file's header (the
# experts' bytes - sign vectors and row scales included - over their weights; tools/qwen4/download.json "fitq")
QWEN4_FITQ_REPO = "peasantsmith/Qwen4-35B-A3B-FITQ"
def _fitq_bits() -> dict:
    """{FITQ quant: its routed experts' bits a weight} from tools/qwen4/fitq_table.json (the header's own figures,
    tools/qwen4/fitq_table.py); {} when the table cannot be read."""
    try:
        rows = json.loads((Path(__file__).resolve().parent / "qwen4" / "fitq_table.json").read_text(encoding="utf-8"))
        return {n: float(r["expert_bits"]) for n, r in rows["quants"].items() if r.get("expert_bits")}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


QWEN4_FITQ_BITS = _fitq_bits()                                     # ({"FITQ-4.0bpw": 3.89})
QWEN4_NAMES = {**{n.lower(): n for n in QWEN4_EXPERT_TYPES},      # key -> quant's name ("ud-q4_k_xl": "UD-Q4_K_XL")
               **{n.lower(): n for n in QWEN4_FITQ_BITS}}
# the model by its name alone (its files then asked, or --qwen4moe-quant): tools/qwen4moe_setup.py's MODEL_IDS (MODEL's
# name among them), Qwen's own repo name, unsloth's and ISTA-DASLab's
QWEN4_IDS = ("qwen4", QWEN4, "qwen4-35b-a3b", "qwen4-35b", "qwen4-a3b", "qwen/qwen4-35b-a3b", QWEN4_REPO.lower(),
             QWEN4_ISTA_REPO.lower(), QWEN4_FITQ_REPO.lower())
# the download manifest (the files of each quant, pinned by the repo's commit, with their sizes and sha256) - the one
# name for it: tools/qwen4moe_setup.py (MANIFEST, and its reader: load_manifest, listed, download_gb) takes it from
# here, and the Models page's catalog reads it through that reader (serve/model_pull.py)
QWEN4_MANIFEST = Path(__file__).resolve().parent / "qwen4" / "download.json"


def qwen4_by(name: str) -> str:
    """Who published a Qwen4 GGUF quant ("ISTA-DASLab" for GSQ-RCO-*, else "unsloth")."""
    canon = QWEN4_NAMES.get(str(name or "").strip().lower(), name)
    return "ISTA-DASLab" if canon in QWEN4_ISTA_QUANTS else "peasantsmith" if canon in QWEN4_FITQ_BITS else "unsloth"


def qwen4_bits(name: str) -> float:
    """A Qwen4 quant's routed-expert bits a weight, by its name or key ("UD-Q4_K_XL": 5.31; "FITQ-4.0bpw": 3.89, its
    row scales and sign vectors counted)."""
    canon = QWEN4_NAMES.get(str(name).lower(), name)
    if canon in QWEN4_FITQ_BITS:
        return QWEN4_FITQ_BITS[canon]
    mix = QWEN4_EXPERT_TYPES[canon]
    return sum(n * GGML_BLOCKS[t][1] * 8 / GGML_BLOCKS[t][0] for t, n in mix.items()) / sum(mix.values())


def qwen4_key(name: str) -> str | None:
    """The key of a Qwen4 quant a name gives ("ud-q4_k_xl", "gsq-rco-iq2_s"), by its file name
    (Qwen4-35B-A3B-UD-Q4_K_XL), its Hugging Face name ([hf.co/]unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL or
    ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:[GSQ-RCO-]IQ2_S), or by qwen4-<key> / qwen4moe-<key>, any case; None
    otherwise.  (The setup id: QWEN4_QUANTS.)"""
    low = (name or "").strip().lower().removeprefix("hf.co/")
    fitq_prefix = f"{QWEN4_FITQ_REPO.lower()}:"
    if low.startswith(fitq_prefix):                  # (peasantsmith/Qwen4-35B-A3B-FITQ:[FITQ-]4.0bpw)
        rest = low[len(fitq_prefix):]
        rest = rest if rest.startswith("fitq-") else f"fitq-{rest}"
        return rest if rest in QWEN4_NAMES else None
    ista_prefix = f"{QWEN4_ISTA_REPO.lower()}:"
    if low.startswith(ista_prefix):
        rest = low[len(ista_prefix):]
        if rest in QWEN4_NAMES:
            return rest
        if f"gsq-rco-{rest}" in QWEN4_NAMES:
            return f"gsq-rco-{rest}"
        return None
    for prefix in ("qwen4-35b-a3b-", f"{QWEN4_REPO.lower()}:", "qwen4moe-", "qwen4-"):
        if low.startswith(prefix) and low[len(prefix):] in QWEN4_NAMES:
            return low[len(prefix):]
    return None


# unsloth's Qwen4 quants the setup offers, the smallest first: (family, the setup's key - its --qwen4moe-quant value -,
# unsloth's name, its setup id), as QUANTS lists Maya's own; not in QUANTS: none of them has a Maya tier (OTHERS names
# them).  The quants the setup does not offer (tools/qwen4moe_setup.py NOT_OFFERED, which carries the reason: BF16,
# the owner's decision of 4 Dec 2026) are left out; they stay in QWEN4_EXPERT_TYPES and QWEN4_NAMES, so a BF16 GGUF
# of a user's own still resolves, is named, is shown and loads - it is just not offered by the setup or the Models page
_q4_offered = getattr(_qwen4moe_setup, "OFFERED", None)
QWEN4_QUANTS = (tuple((QWEN4, name.lower(), name, f"qwen4-{name.lower()}") for name in _q4_offered
                      if name.lower() in QWEN4_NAMES)
                if _q4_offered is not None else
                tuple((QWEN4, key, name, f"qwen4-{key}") for key, name in QWEN4_NAMES.items()
                      if name not in (getattr(_qwen4moe_setup, "NOT_OFFERED", None) or {})
                      and name not in (getattr(_qwen4moe_setup, "HELD", None) or {})))


# Maya's own quants: (family, the setup's key for it, its tier, its setup id).  The key is what the setup and the
# configs' installer records use: a GLM download's MODELS key, a --ds4-quant / --mm3-quant value
QUANTS = (
    ("glm", "Maya-S-v2-IQ2_XXS", "Maya-S", "glm-maya-s"),
    ("glm", "Maya-S24", "Maya-S24", "glm-maya-s24"),
    ("glm", "Maya-XS-IQ1_S", "Maya-XS", "glm-maya-xs"),
    ("glm", "Maya-M", "Maya-M", "glm-maya-m"),
    ("glm", "Maya-M-Derisked", "Maya-M-Derisked", "glm-maya-m-derisked"),
    ("glm", "Maya-L", "Maya-L", "glm-maya-l"),
    ("deepseek", "1214-maya-xs", "Maya-XS", "deepseek-1214-maya-xs"),
    ("deepseek", "1214-maya-s", "Maya-S", "deepseek-1214-maya-s"),
    ("deepseek", "1214-maya-m", "Maya-M", "deepseek-1214-maya-m"),
    ("deepseek", "maya-xs", "Maya-XS", "deepseek-maya-xs"),
    ("deepseek", "maya-s", "Maya-S", "deepseek-maya-s"),
    ("deepseek", "maya-m", "Maya-M", "deepseek-maya-m"),
    ("minimax", "gguf-xs", "Maya-XS", "minimax-maya-xs"),
    ("minimax", "gguf-s", "Maya-S", "minimax-maya-s"),
    ("hy4", "maya-xs", "Maya-XS", "hy4-flash-maya-xs"),
    ("hy4", "maya-s", "Maya-S", "hy4-flash-maya-s"),
    ("hy4", "maya-m", "Maya-M", "hy4-flash-maya-m"),
    ("hy4", "maya-l", "Maya-L", "hy4-flash-maya-l"),
    # Ling-3.2-air (maya-ling): a size is offered once tools/ling/download.json lists its files (tools/ling_fit.py's
    # listed / published) - until then its row is here and nowhere on screen
    ("ling", "maya-s", "Maya-S", "ling-3.2-air-maya-s"),
    ("ling", "maya-m", "Maya-M", "ling-3.2-air-maya-m"),
    ("ling", "maya-l", "Maya-L", "ling-3.2-air-maya-l"),
    # NemoChonk-Nano-95B-A7B-Preview (maya-nemochonk): Maya-S (IQ2 mix), Maya-M (IQ3_S), Maya-L (MXFP4 + BF16);
    # a size is offered once tools/nemochonk/download.json lists its files.
    ("nemochonk", "maya-s", "Maya-S", "nemochonk-maya-s"),
    ("nemochonk", "maya-m", "Maya-M", "nemochonk-maya-m"),
    ("nemochonk", "maya-l", "Maya-L", "nemochonk-maya-l"),
)
# the other files the setup offers, as shown after the model's name (a GLM download not listed: its own name); also
# the ones an install can still have though the list no longer offers them (DeepSeek's UD-Q4_K_XL: maya.DS4_BY_HAND)
OTHERS = {("deepseek", "gguf-q8"): "UD-Q8_K_XL", ("deepseek", "gguf-q4"): "UD-Q4_K_XL",
          # (unsloth's smaller UD quants: maya.DS4_UD, chosen by hand too)
          ("deepseek", "gguf-iq1_s"): "UD-IQ1_S", ("deepseek", "gguf-iq1_m"): "UD-IQ1_M",
          ("deepseek", "gguf-iq2_xxs"): "UD-IQ2_XXS", ("deepseek", "gguf-q2_k_xl"): "UD-Q2_K_XL",
          ("deepseek", "gguf-iq3_xxs"): "UD-IQ3_XXS", ("deepseek", "gguf-iq3_s"): "UD-IQ3_S",
          ("deepseek", "gguf-q3_k_xl"): "UD-Q3_K_XL",
          ("deepseek", "exl3-2.25"): "EXL3 2.25 bpw", ("deepseek", "exl3"): "EXL3 2.9 bpw",
          ("deepseek", "exl3-3.5"): "EXL3 3.5 bpw",
          ("deepseek", "1214-exl3"): "EXL3 2.9 bpw", ("deepseek", "1214-exl3-3.5"): "EXL3 3.5 bpw",
          ("deepseek", "abliterated-128g"): "orcarouter Abliterated Mix-128G",
          ("deepseek", "abliterated-256g"): "orcarouter Abliterated Mix-256G",
          ("deepseek", "gguf"): "GGUF", ("deepseek", "1214-gguf"): "GGUF",
          ("minimax", "exl3"): "EXL3 3.5 bpw", ("qwen", "q5_k_m"): "Q5_K_M",
          # (Mistral 5 Flash: Mia-AiLab's EXL3 quant with TensorFold's EXL3 drafter - NEMOCHONK_FLASH_QUANTS)
          ("nemochonk", "flash-exl3-3.0"): "EXL3 3.0 bpw (Mia-AiLab) + EXL3 drafter (TensorFold)",
          ("qwen", "ud-iq2_xs"): "unsloth UD-IQ2_XS",   # (the base model in unsloth's GGUF: maya.QWEN_UD)
          ("hy4", "q4_k_m"): "Q4_K_M",                  # (AngelSlim's Q4_K_M of Hy4-flash: maya.HY4)
          ("ik2", "maya-l"): "Maya-L",                  # (Maya's GGUF of Inkling-2-Mini, the setup's since v1.1.82)
          ("ik2", "ud-q4_k_xl"): "unsloth UD-Q4_K_XL",  # (unsloth's GGUF of Inkling-2-Mini: the setup's before)
          ("ik2", "exl3"): "EXL3",                      # (an EXL3 quant packed by tools/ik2/pack_exl3.py: the user's)
          ("ik2", "iq2_xxs-mix"): "IQ2_XXS-mix",        # (Inkling-2-Small's GGUF, peasantsmith/Inkling-2-Small-GGUF)
          ("ik2", "iq1_s-mix"): "IQ1_S-mix",            # (its smaller GGUF, the same repo: 129.7 GB)
          **{(QWEN4, n.lower()): n for n in QWEN4_NAMES.values()},   # (unsloth's 23 GGUFs, ISTA's, the FITQ ones)
          **{("deepseek", f"1214-gguf-{k}"): f"unsloth {n}" for k, n in (   # (unsloth's GGUFs of DeepSeek-V4.1-Flash-1214:
              ("q8", "UD-Q8_K_XL"), ("q4", "UD-Q4_K_XL"), ("iq1_s", "UD-IQ1_S"), ("iq1_m", "UD-IQ1_M"),   # DS4_1214_UD_QUANTS)
              ("iq2_xxs", "UD-IQ2_XXS"), ("q2_k_xl", "UD-Q2_K_XL"), ("iq3_xxs", "UD-IQ3_XXS"), ("iq3_s", "UD-IQ3_S"),
              ("q3_k_xl", "UD-Q3_K_XL"))}}
# files of the base model rather than CYBER-FROST: the model's name on screen without "(CYBER-FROST)"
DS4_1214 = "DeepSeek-V4.1-Flash-1214"
DS4_1214_SHOWN = "DeepSeek V4.1 1214"
# unsloth's GGUFs of DeepSeek-V4.1-Flash-1214 (maya.DS4_1214_UD, tools/ds4/download_1214.json's "unsloth"): (family, the
# setup's key, unsloth's name for them, the setup id) - read by setup_id / full_name / resolve as Qwen4's are
DS4_1214_UD_QUANTS = tuple(("deepseek", f"1214-gguf-{k}", n, f"deepseek-1214-{n.lower()}") for k, n in (
    ("q8", "UD-Q8_K_XL"), ("q4", "UD-Q4_K_XL"), ("iq1_s", "UD-IQ1_S"), ("iq1_m", "UD-IQ1_M"), ("iq2_xxs", "UD-IQ2_XXS"),
    ("q2_k_xl", "UD-Q2_K_XL"), ("iq3_xxs", "UD-IQ3_XXS"), ("iq3_s", "UD-IQ3_S"), ("q3_k_xl", "UD-Q3_K_XL")))
# LibertAIDAI's EXL3 quants of DeepSeek-V4.1-Flash-1214 (tools/ds4/download-1214-2.9bpw.json and
# download-1214-3.5bpw.json; replacing 1017's exl3 / exl3-3.5 in the setup picker and Models page)
DS4_1214_EXL3_QUANTS = (
    ("deepseek", "1214-exl3", "EXL3-2.9bpw", "deepseek-1214-exl3-2.9bpw"),
    ("deepseek", "1214-exl3-3.5", "EXL3-3.5bpw", "deepseek-1214-exl3-3.5bpw"),
)
# Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview) on maya-nemochonk, the Nano's engine: Mia-AiLab's EXL3 quant at
# 3.0 bits, packed by the setup into Maya's split GGUF (tools/nemochonk/pack_exl3.py), with TensorFold's calibrated EXL3
# drafter experts (tools/nemochonk/tf_mtp_pack.cpp). Offered once its manifest pins every file
# (tools/nemochonk/download-flash-exl3-3.0.json, maya.nemochonk_flash_published): (family, the setup's key, the quant's
# name, the setup id) - read by setup_id / full_name / resolve as DeepSeek 1214's EXL3 quants are
NEMOCHONK_FLASH = "NemoChonk-Flash-422B-A24B-Preview"
NEMOCHONK_FLASH_SHOWN = "Mistral 5 Flash"
NEMOCHONK_FLASH_QUANTS = (
    ("nemochonk", "flash-exl3-3.0", "EXL3-3.0bpw", "nemochonk-flash-exl3-3.0"),
)
NEMOCHONK_FLASH_ALIASES = {"flash-exl3-3.0": ("mistral-5-flash", "mistral5-flash", "nemochonk-flash",
                                              "nemochonk-flash-422b", "nemochonk-flash-422b-a24b",
                                              "nemochonk-flash-422b-a24b-preview", "mistral-5-flash-exl3-3.0")}


def nemochonk_flash(key) -> bool:
    """Whether a NemoChonk file set (the setup's key) is Mistral 5 Flash's (NEMOCHONK_FLASH_QUANTS), not the Nano's."""
    return str(key or "").lower() in {k for _, k, _, _ in NEMOCHONK_FLASH_QUANTS}


DS4_1214_QUANTS = (("1214-maya-xs", "1214-maya-s", "1214-maya-m")
                   + tuple(k for _, k, _, _ in DS4_1214_UD_QUANTS)
                   + tuple(k for _, k, _, _ in DS4_1214_EXL3_QUANTS))
# DeepSeek-V4.1-Flash-1214 by the model's own names: the model, its files then asked (Maya-XS / Maya-S / Maya-M on top -
# maya.choose_ds4_1214_quant); resolve gives it as ("deepseek", DS4_1214_MODEL_KEY).
DS4_1214_MODEL_KEY = "1214"
DS4_1214_MODEL_ALIASES = ("deepseek-v4.1-flash-1214", "deepseek-v4.1-1214", "deepseek-1214", "ds1214")
DS4_1214_ALIASES = ("deepseek-v4.1-flash-1214-maya-xs", "deepseek-v4.1-1214-maya-xs", "ds1214-maya-xs")
DS4_1214_S_ALIASES = ("deepseek-v4.1-flash-1214-maya-s", "deepseek-v4.1-1214-maya-s", "ds1214-maya-s")
DS4_1214_M_ALIASES = ("deepseek-v4.1-flash-1214-maya-m", "deepseek-v4.1-1214-maya-m", "ds1214-maya-m")
DS4_1214_EXL3_29_ALIASES = ("deepseek-1214-exl3", "deepseek-1214-exl3-2.9", "ds1214-exl3", "ds1214-exl3-2.9",
                            "ds1214-exl3-2.9bpw", "deepseek-v4.1-1214-exl3-2.9bpw")
DS4_1214_EXL3_35_ALIASES = ("deepseek-1214-exl3-3.5", "ds1214-exl3-3.5", "ds1214-exl3-3.5bpw",
                            "deepseek-v4.1-1214-exl3-3.5bpw")
# Other publishers' DeepSeek-V4.1-Flash-1017 GGUFs (unsloth's 1017 UD GGUFs and orcarouter's abliterated Mix-128G /
# Mix-256G) and LibertAIDAI's 1017 EXL3 quants (exl3 / exl3-3.5, replaced by their 1214 EXL3 quants) are no longer
# listed in the setup picker or the Models page; they still work when added by name or by hand, and existing installs
# keep working.
DS4_1017_RETIRED = ("gguf-q8", "gguf-q4", "gguf-iq1_s", "gguf-iq1_m", "gguf-iq2_xxs", "gguf-q2_k_xl",
                    "gguf-iq3_xxs", "gguf-iq3_s", "gguf-q3_k_xl", "abliterated-128g", "abliterated-256g",
                    "abliterated", "exl3", "exl3-3.5")
# unsloth's low- and 3-bit DeepSeek-V4.1-Flash-1214 GGUFs (IQ1 / IQ2 / Q2_K_XL / IQ3 / Q3_K_XL) are no longer listed
# in the setup picker or the Models page (the owner, 17 Dec 2026); they still work when added by name or by hand, and
# existing installs keep working.
DS4_1214_RETIRED = ("1214-gguf-iq1_s", "1214-gguf-iq1_m", "1214-gguf-iq2_xxs", "1214-gguf-q2_k_xl",
                    "1214-gguf-iq3_xxs", "1214-gguf-iq3_s", "1214-gguf-q3_k_xl")
DS4_RETIRED = DS4_1017_RETIRED + DS4_1214_RETIRED
MODEL_KEY = {("deepseek", "1214-maya-xs"): DS4_1214, ("deepseek", "1214-maya-s"): DS4_1214,
             ("deepseek", "1214-maya-m"): DS4_1214,
             **{(f, k): DS4_1214 for f, k, _, _ in DS4_1214_EXL3_QUANTS},
             **{(f, k): NEMOCHONK_FLASH for f, k, _, _ in NEMOCHONK_FLASH_QUANTS}}
SHOWN_KEY = {("deepseek", "1214-maya-xs"): DS4_1214_SHOWN,
             ("deepseek", "1214-maya-s"): DS4_1214_SHOWN,
             ("deepseek", "1214-maya-m"): DS4_1214_SHOWN,
             ("deepseek", "1214-gguf"): DS4_1214_SHOWN,
             **{(f, k): DS4_1214_SHOWN for f, k, _, _ in DS4_1214_UD_QUANTS},
             **{(f, k): DS4_1214_SHOWN for f, k, _, _ in DS4_1214_EXL3_QUANTS},
             **{(f, k): NEMOCHONK_FLASH_SHOWN for f, k, _, _ in NEMOCHONK_FLASH_QUANTS},
             ("qwen", "ud-iq2_xs"): "Qwen-3.8-Flash-Next",
             ("ik2", "iq2_xxs-mix"): "Inkling 2 Small",   # (Inkling 2's other size: its own name on screen)
             ("ik2", "iq1_s-mix"): "Inkling 2 Small"}
# CYBER-FROST-3.8-PS: its one GGUF (peasantsmith/CYBER-FROST-3.8-PS-GUFF) - the setup ids it is asked for by
QWEN_IDS = ("cyber-frost", "cyber-frost-3.8", "cyber-frost-3.8-ps", "cyber-frost-3.8-ps-q5_k_m", "cyber-frost-q5_k_m")
# unsloth's UD-IQ2_XS of Qwen3.8-Flash-Next: the setup ids it is asked for by (the first: the Models page's)
QWEN_UD_IDS = ("qwen-ud-iq2_xs", "qwen3.8-flash-next-ud-iq2_xs", "qwen3.8-ud-iq2_xs", "qwen3.8-flash-next-ud-iq2-xs")
# Hy4-flash: AngelSlim's Q4_K_M GGUF (two shards) - the setup ids it is asked for by (the first: the Models page's).
# "hy4-flash" and "hy4" alone are the model: its files are then asked (Maya's quants and this one), or --hy4-quant
HY4_IDS = ("hy4-flash-q4_k_m", "hy4-q4_k_m")
# Inkling-2-Mini (maya-ik2): two file sets, Maya's Inkling-2-Mini-Maya-L-NVFP4 (IK2_QUANT: a new setup's) and
# unsloth's UD-Q4_K_XL (IK2_UNSLOTH: the setup's before v1.1.82 - an install of it keeps it, nothing downloaded
# again).  The setup ids it is asked for by: the model (the files then: those already here, else Maya's) or one file
# set by its own id (IK2_FILE_IDS)
IK2_QUANT = "maya-l"
IK2_UNSLOTH = "ud-q4_k_xl"
# (an EXL3 quant of Inkling-2-Mini packed for maya-ik2 by tools/ik2/pack_exl3.py: the user's own pack, nothing
#  downloaded - --model inkling-2-mini-exl3 with --model-dir its folder)
IK2_EXL3 = "exl3"
IK2_FILE_IDS = {"inkling-2-mini-maya-l": IK2_QUANT, "inkling-2-mini-ud-q4_k_xl": IK2_UNSLOTH,
                "inkling-2-mini-exl3": IK2_EXL3}
IK2_IDS = ("inkling-2-mini", "inkling2-mini", "ik2-mini", *IK2_FILE_IDS)
# Inkling-2-Small (594B, the same engine and family): its GGUF (peasantsmith/Inkling-2-Small-GGUF, tools/ik2/
# download.json's "small") - one more file set of the family, with its own name, config and defaults (model_key "ik2")
IK2_SMALL = "Inkling-2-Small"
IK2_SMALL_SHOWN = "Inkling 2 Small"
IK2_SMALL_QUANT = "iq2_xxs-mix"
# (its two file sets: IQ2_XXS-mix, ~150 GB - the setup's where it fits - and IQ1_S-mix, 129.7 GB - the setup's where
#  the larger one does not fit; download.json's "small" and its "sizes").  The model's name alone: the setup picks
IK2_SMALL_IQ1S = "iq1_s-mix"
IK2_SMALL_QUANTS = (IK2_SMALL_QUANT, IK2_SMALL_IQ1S)
IK2_SMALL_FILE_IDS = {"inkling-2-small-iq2_xxs-mix": IK2_SMALL_QUANT, "inkling-2-small-iq1_s-mix": IK2_SMALL_IQ1S,
                      "inkling-2-small-iq1s": IK2_SMALL_IQ1S}
IK2_SMALL_IDS = ("inkling-2-small", "inkling2-small", "ik2-small", *IK2_SMALL_FILE_IDS)


def ik2_small_key(key) -> bool:
    """Whether an Inkling 2 file set (the setup's key) is Inkling-2-Small's."""
    return str(key or "").lower() in IK2_SMALL_QUANTS


def ik2_fit_size(key) -> str:
    """tools/ik2_fit.py's size of an Inkling 2 file set: "mini", "small" (IQ2_XXS-mix) or "small-iq1s" (IQ1_S-mix)."""
    k = str(key or "").lower()
    return ("small-iq1s" if k == IK2_SMALL_IQ1S else "small" if k in IK2_SMALL_QUANTS else
            "mini-exl3" if k == IK2_EXL3 else "mini")
# --mm3-quant also takes the tier as DeepSeek's --ds4-quant does (maya-xs), beside its first names (gguf-xs)
MM3_QUANT_ALIASES = {"maya-xs": "gguf-xs", "maya-s": "gguf-s"}


def tier(family: str, key: str | None) -> str | None:
    """A Maya quant's tier ("Maya-XS"), or None for any other files."""
    return next((t for f, k, t, _ in QUANTS if f == family and k == key), None)


def setup_id(family: str, key: str | None) -> str | None:
    """A Maya quant's setup id ("minimax-maya-xs"; unsloth's Qwen4 quants too, "qwen4-ud-q4_k_xl"), or None."""
    return next((i for f, k, _, i in (*QUANTS, *QWEN4_QUANTS, *DS4_1214_UD_QUANTS, *DS4_1214_EXL3_QUANTS,
                                      *NEMOCHONK_FLASH_QUANTS)
                 if f == family and k == key), None)


def full_name(family: str, key: str | None) -> str | None:
    """A Maya quant's full name, model first ("MiniMax-M3.1-Flash-Maya-XS"; unsloth's Qwen4 quants by their files'
    own, "Qwen4-35B-A3B-UD-Q4_K_XL"), or None."""
    if family == QWEN4:
        return f"{MODEL[family]}-{QWEN4_NAMES[key]}" if key in QWEN4_NAMES else None
    ud = next((n for f, k, n, _ in (*DS4_1214_UD_QUANTS, *DS4_1214_EXL3_QUANTS) if f == family and k == key), None)
    if ud:                                             # (1214 third-party quants: "DeepSeek-V4.1-Flash-1214-UD-IQ1_S", "-EXL3-2.9bpw")
        return f"{DS4_1214}-{ud}"
    nc = next((n for f, k, n, _ in NEMOCHONK_FLASH_QUANTS if f == family and k == key), None)
    if nc:                                             # (Mistral 5 Flash: "NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw")
        return f"{NEMOCHONK_FLASH}-{nc}"
    t = tier(family, key)
    return f"{MODEL_KEY.get((family, key), MODEL[family])}-{t}" if t else None


def shown(family: str, key: str | None = None, gb: float | None = None) -> str:
    """The files as users see them, the model's name first: "MiniMax M3.1 · Maya-XS", with gb "... (93 GB)"; never a
    bare tier.  Files that are not a Maya quant by their own name ("DeepSeek V4.1 · UD-Q8_K_XL"); no key: the model."""
    name = SHOWN_KEY.get((family, key)) or SHOWN.get(family, family)
    what = tier(family, key) or OTHERS.get((family, key)) or key
    return (name + SEP + what if what else name) + (f" ({gb:.0f} GB)" if gb else "")


def config_stem(family: str, key: str | None) -> str | None:
    """A Maya quant's config name under the scheme (maya-minimax-maya-xs), or None where the config keeps the name it
    always had (GLM's maya-<download>.json, DeepSeek's maya-ds4.json, MiniMax's EXL3 maya-mm3.json - installs and
    their run scripts point at them; a second DeepSeek quant beside the first: maya.ds4_config_path's own name).  MiniMax's GGUFs, new with the scheme, are the first named by it."""
    if family == "deepseek" and key in DS4_1214_QUANTS:
        return f"maya-{setup_id(family, key)}"
    if family == "qwen":
        return "maya-qwen-ud-iq2_xs" if key == "ud-iq2_xs" else "maya-cyber-frost"
    if family == "hy4" and key == "q4_k_m":            # (AngelSlim's Q4_K_M: the config's name since its first setup)
        return "maya-hy4-flash"
    if family == "ik2":                                # (Inkling-2-Mini: one config, whichever file set it runs;
        return "maya-inkling-2-small" if ik2_small_key(key) else "maya-inkling-2-mini"   # Small: its own)
    if family == "ling":                               # (a Maya size: its own config; any other GGUF of the model: one)
        return f"maya-{setup_id(family, key)}" if setup_id(family, key) else "maya-ling-3.2-air"
    if family == QWEN4:                                # (unsloth's quant by its key; a GGUF of the user's own: one -
        k = str(key or "").lower()                     #  never None: the setup writes f"{config_stem(...)}.json")
        return f"maya-qwen4-{k}" if k in QWEN4_NAMES else "maya-qwen4"
    if family == "nemochonk":
        return f"maya-{setup_id(family, key)}" if setup_id(family, key) else "maya-nemochonk"
    return f"maya-{setup_id(family, key)}" if family in ("minimax", "hy4") and setup_id(family, key) else None


def resolve(name: str, glm_downloads=()) -> tuple | None:
    """(family, the setup's key) for a model named on the command line, or None for a name Maya does not know:
    a setup id (glm-maya-s, deepseek-maya-xs, minimax-maya-xs ...) or a quant's full name (MiniMax-M3.1-Flash-Maya-XS),
    any case; a GLM download by its name before (glm_downloads: the setup's MODELS keys, Maya-S24 ...); or a model's
    own name (DeepSeek-V4.1-Flash-1017, MiniMax-M3.1-Flash: its files then asked, or --ds4-quant / --mm3-quant) -
    key None."""
    low = (name or "").strip().lower()
    for f, k, _, i in QUANTS:
        if low in (i, full_name(f, k).lower()):
            return f, k
    for k in glm_downloads:
        if low == k.lower():
            return "glm", k
    if low in DS4_1214_ALIASES:
        return "deepseek", "1214-maya-xs"
    if low in DS4_1214_S_ALIASES:
        return "deepseek", "1214-maya-s"
    if low in DS4_1214_M_ALIASES:
        return "deepseek", "1214-maya-m"
    if low in DS4_1214_EXL3_29_ALIASES:
        return "deepseek", "1214-exl3"
    if low in DS4_1214_EXL3_35_ALIASES:
        return "deepseek", "1214-exl3-3.5"
    if low in DS4_1214_MODEL_ALIASES:                  # (the 1214 model itself: its files asked)
        return "deepseek", DS4_1214_MODEL_KEY
    for f, k, _, i in (*DS4_1214_UD_QUANTS, *DS4_1214_EXL3_QUANTS):   # (1214 GGUFs and EXL3 quants: setup ids and full names)
        if low in (i, full_name(f, k).lower()):
            return f, k
    for f, k, _, i in NEMOCHONK_FLASH_QUANTS:         # (Mistral 5 Flash: its setup id, full name and aliases)
        if low in (i, full_name(f, k).lower(), *NEMOCHONK_FLASH_ALIASES.get(k, ())):
            return f, k
    if low in QWEN_IDS:
        return "qwen", "q5_k_m"
    if low in QWEN_UD_IDS:
        return "qwen", "ud-iq2_xs"
    if low in HY4_IDS:
        return "hy4", "q4_k_m"
    if low == "hy4":                                   # (the model by its short name: its files then asked)
        return "hy4", None
    if low in IK2_IDS:                                 # (Inkling-2-Mini: the model, or one of its file sets)
        return "ik2", IK2_FILE_IDS.get(low)
    if low in IK2_SMALL_IDS:                           # (Inkling-2-Small: a file set by its id; the model: the larger)
        return "ik2", IK2_SMALL_FILE_IDS.get(low, IK2_SMALL_QUANT)
    if low in ("ling", "ling-3.2-air", "ling32", "ling32-air"):
        return "ling", None
    if qwen4_key(low):                                 # (Qwen4: one of unsloth's quants by unsloth's names for it)
        return QWEN4, qwen4_key(low)
    if low in QWEN4_IDS:                               # (... or the model alone: its files then asked)
        return QWEN4, None
    for f in ("deepseek", "minimax", "qwen", "hy4", QWEN4):
        if low == MODEL[f].lower():
            return f, None
    if low in ("nemochonk", "nemochonk-nano", "nemochonk-nano-95b", "nemochonk-nano-95b-a7b",
               "nemochonk-nano-95b-a7b-preview", "mistral-5-nano", "mistral5-nano"):
        return "nemochonk", "maya-l"
    return None


def family_of(cfg: dict) -> str:
    """"minimax" for a MiniMax-M3.1-Flash config (maya-mm3), "qwen" for CYBER-FROST-3.8-PS (the `maya` engine with its
    n-gram table, --ple-gguf), "qwen4moe" for Qwen4-35B-A3B (maya-qwen4moe, its GGUF read in place), "hy4" for
    Hy4-flash (maya-hy4, whose --pack is its own), "ik2" for Inkling 2 (maya-ik2:
    Inkling-2-Mini and Inkling-2-Small), "deepseek" for a
    DeepSeek-V4.1-Flash config (maya-ds4's --pack: also the configs from before the programs' names of v1.1.16), else
    "glm"."""
    inst = cfg.get("installer") or {}
    exe = Path(str(cfg.get("exe", ""))).name
    if inst.get("family") == "nemochonk" or exe.startswith("maya-nemochonk"):
        return "nemochonk"
    if inst.get("family") == QWEN4 or exe.startswith("maya-qwen4moe"):   # (before "qwen": Qwen3.8's, the `maya` engine)
        return QWEN4
    if inst.get("family") == "hy4" or exe.startswith("maya-hy4"):
        return "hy4"
    if inst.get("family") == "ling" or exe.startswith("maya-ling"):
        return "ling"
    if inst.get("family") == "ik2" or exe.startswith("maya-ik2"):   # (Inkling-2-Mini and Inkling-2-Small)
        return "ik2"
    if inst.get("family") == "minimax" or exe.startswith("maya-mm3"):
        return "minimax"
    args = cfg.get("args") or []
    if inst.get("family") == "qwen" or "--ple-gguf" in args[:-1]:
        return "qwen"
    return "deepseek" if inst.get("family") == "deepseek" or "--pack" in args[:-1] or \
        exe.startswith(("maya-ds4", "strata-ds4")) else "glm"   # (the engine's name before v1.1.16)


def _ds4_pack_info(cfg: dict) -> dict[str, str]:
    """Format and model lines read from a DeepSeek pack's ds4.txt (format, model_name, model_dir)."""
    args = [str(a) for a in cfg.get("args") or []]
    pack = next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "--pack"), None)
    if not pack:
        return {}
    info: dict[str, str] = {"pack": pack}
    try:
        with open(Path(pack) / "ds4.txt", encoding="utf-8", errors="replace") as f:
            for line in f:
                k, _, v = line.strip().partition(" ")
                if k in ("format", "model_name", "model_dir") and v.strip():
                    info[k] = v.strip()
    except OSError:
        pass
    return info


def _ds4_match_quant(text: str, is_1214: bool) -> str | None:
    """Match a known DeepSeek quant key from a model name or folder name, or None."""
    s = (text or "").strip()
    if not s:
        return None
    low = s.lower()
    hit = resolve(s)
    if hit and hit[0] == "deepseek" and hit[1] and hit[1] != DS4_1214_MODEL_KEY:
        return hit[1]
    use_1214 = is_1214 or "1214" in low
    for k, name in (
        ("q8", "ud-q8_k_xl"), ("q4", "ud-q4_k_xl"), ("iq1_s", "ud-iq1_s"), ("iq1_m", "ud-iq1_m"),
        ("iq2_xxs", "ud-iq2_xxs"), ("q2_k_xl", "ud-q2_k_xl"), ("iq3_xxs", "ud-iq3_xxs"),
        ("iq3_s", "ud-iq3_s"), ("q3_k_xl", "ud-q3_k_xl"),
    ):
        if name in low:
            return f"1214-gguf-{k}" if use_1214 else f"gguf-{k}"
    norm = low.replace("_", "-")
    for key in ("maya-xs", "maya-s", "maya-m"):
        if key in norm:
            if use_1214:
                return f"1214-{key}" if f"1214-{key}" in DS4_1214_QUANTS else None
            return key
    if "mix-128g" in norm:
        return "abliterated-128g"
    if "mix-256g" in norm:
        return "abliterated-256g"
    return None


def _ds4_fallback_key(cfg: dict) -> str:
    """Infer a DeepSeek quant key when installer.ds4_quant is missing (#1813).

    Reads the real pack's ds4.txt (format gguf, model_name, model_dir) and config paths before falling back to
    legacy "exl3", so a GGUF pack is never mislabelled as EXL3 or given a bpw from its folder name.
    """
    inst = cfg.get("installer") or {}
    info = _ds4_pack_info(cfg)
    pack = info.get("pack")
    candidates = [
        info.get("model_name"),
        Path(info["model_dir"]).name if info.get("model_dir") else None,
        inst.get("quant"),
        Path(str(inst["model_dir"])).name if inst.get("model_dir") else None,
        Path(pack).parent.name if pack else None,
    ]
    all_text = " ".join(str(x) for x in (
        info.get("model_name"), info.get("model_dir"), inst.get("quant"),
        inst.get("model_dir"), pack, cfg.get("model_name"),
    ) if x).lower()
    is_1214 = "1214" in all_text
    is_gguf = info.get("format", "").lower() == "gguf"
    for cand in candidates:
        matched = _ds4_match_quant(cand or "", is_1214)
        if matched:
            return matched
    if is_gguf or ("gguf" in all_text and "exl3" not in all_text):
        return "1214-gguf" if is_1214 else "gguf"
    return "exl3"


def config_key(cfg: dict) -> str | None:
    """The setup's key of a config's files, from its installer record (configs of every release: DeepSeek's and
    MiniMax's before their quants were recorded are the EXL3 quant's); None for a config the setup did not write."""
    inst = cfg.get("installer")
    if not isinstance(inst, dict):
        return None
    fam = family_of(cfg)
    if fam == "deepseek":
        return inst.get("ds4_quant") or _ds4_fallback_key(cfg)
    if fam == "minimax":
        return inst.get("mm3_quant") or "exl3"
    if fam == "hy4":
        return inst.get("hy4_quant") or "maya-xs"
    if fam == "qwen":   # (its keys are lower case: a hand-edited "UD-IQ2_XS" is the same files and the same name)
        return str(inst.get("qwen_quant") or "q5_k_m").lower()
    if fam == "hy4":
        return str(inst.get("hy4_quant") or "q4_k_m").lower()
    if fam == "ik2":
        return str(inst.get("ik2_quant") or IK2_UNSLOTH).lower()   # (a record without one: before Maya's file)
    if fam == "ling":                                  # (a Maya size's key, "maya-s"; a GGUF of the user's own: none)
        return str(inst["ling_quant"]).lower() if inst.get("ling_quant") else None
    if fam == QWEN4:                                   # (unsloth's quant, "ud-q4_k_xl" - any case, or any of its names;
        q = inst.get("qwen4moe_quant")                 #  a GGUF of the user's own: none)
        hit = resolve(str(q)) if q else None           # (a full name: "Qwen4-35B-A3B-UD-Q4_K_XL")
        return hit[1] if hit and hit[0] == QWEN4 else (qwen4_key(str(q)) or str(q).lower()) if q else None
    if fam == "nemochonk":
        return str(inst.get("nemochonk_quant") or inst.get("quant") or "maya-l").lower()
    return inst.get("quant")


EXL3_BPW = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)[ _-]?bpw(?![a-z])", re.I)


def exl3_bits(cfg: dict) -> str | None:
    """"EXL3 2.25 bpw" from the model folder's name (DeepSeek-V4.1-Flash-1017-EXL3-2.25bpw: a DeepSeek or MiniMax EXL3
    quant of other bits than the setup's, set up by hand under the "exl3" key), else None - the setup's own label then."""
    fam, key = family_of(cfg), config_key(cfg)
    if fam not in ("deepseek", "minimax") or not str(key).lower().startswith("exl3"):
        return None
    if fam == "deepseek" and _ds4_pack_info(cfg).get("format", "").lower() == "gguf":
        return None
    inst = cfg.get("installer") or {}
    args = [str(a) for a in cfg.get("args") or []]
    pack = next((args[i + 1] for i, a in enumerate(args[:-1]) if a in ("--glm-pack", "--pack")), None)
    for d in (inst.get("model_dir"), Path(pack).parent if pack else None):
        m = EXL3_BPW.search(Path(str(d)).name) if d else None
        if m:
            return f"EXL3 {m.group(1)} bpw"
    return None


def config_label(cfg: dict) -> str | None:
    """What a config runs, as users see it ("GLM-5.3-Flash · Maya-S24"; GLM-5.3 itself: "GLM-5.3 (744B) · UD-IQ2_M"), or
    None for a config the setup did not write."""
    if not isinstance(cfg.get("installer"), dict):
        return None
    if is_glm53(cfg):
        what = glm53_quant(config_key(cfg))
        return _g53.LABEL + (SEP + what if what else "")
    fam, bits = family_of(cfg), exl3_bits(cfg)
    return SHOWN.get(fam, fam) + SEP + bits if bits else shown(fam, config_key(cfg))


def glm53_quant(key) -> str | None:
    """A GLM-5.3 (744B) config's files as shown after its name: the setup's quant name less the model's own
    ("GLM-5.3-UD-IQ2_M" -> "UD-IQ2_M"); None when the config names none."""
    if not key:
        return None
    key = str(key)
    return key[len("GLM-5.3-"):] if key.lower().startswith("glm-5.3-") and len(key) > len("GLM-5.3-") else key


def retired_notice(cfg: dict, manual: bool = False) -> str | None:
    """One plain line for a quant no longer listed in the setup picker or the Models page, else None.
    manual=True: explicitly added by name on the command line; manual=False: existing install starting."""
    if not isinstance(cfg, dict) or family_of(cfg) != "deepseek":
        return None
    key = str(config_key(cfg) or "").lower()
    if key not in DS4_RETIRED and str(cfg.get("model_name") or "").lower() != "deepseek-v4.1-flash-abliterated":
        return None
    name = config_label(cfg) or str(cfg.get("model_name") or "this DeepSeek GGUF")
    if manual:
        return f"{name}: not in the picker any more; added because you asked for it by name."
    if key in DS4_1214_RETIRED:
        return (f"{name} is no longer listed in the setup picker or the Models page (your existing install keeps "
                f"working); {DS4_1214} Maya-XS, Maya-S and Maya-M are Maya's own files for this range.")
    if key in ("exl3", "exl3-3.5"):
        return (f"{name} is no longer listed in the setup picker or the Models page (your existing install keeps "
                f"working); LibertAIDAI's {DS4_1214} EXL3 quants are the current ones.")
    return (f"{name} is no longer listed in the setup picker or the Models page (your existing install keeps working); "
            f"{DS4_1214} (Maya's own files, with the refusal-direction switch) is the current one.")



