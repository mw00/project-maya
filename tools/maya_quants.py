"""tools/maya_quants.py - Maya's quants by the names users see: the model first, then the tier by its routed experts'
bits, the same meaning for every model - XS ~1.6-1.7, S ~2-2.5, M ~3-3.5, L ~4+ (a rebuild: -v2, -v3).

    on screen       "MiniMax M3.1 · Maya-XS"                        shown(family, key), config_label(cfg)
    setup ids       --model minimax-maya-xs                         resolve(name)
    files           <Model>-Maya-<Tier>-<maintype>-0000N-of-0000M.gguf, one repo per model (<Model>-Maya-GGUF)
    configs         maya-minimax-maya-xs.json                       config_stem(family, key)

Every name a quant had before stays an alias, so nothing installed or typed before breaks: a GLM download's name
(--model Maya-S24, Maya-S-v2-IQ2_XXS, EXL3-3.05bpw ...), --ds4-quant maya-xs, --mm3-quant gguf-xs, and the installer
records of configs written before (their "quant" / "ds4_quant" / "mm3_quant" keys are what the setup still writes).
The files already published keep their names (their manifests list them).
"""
from __future__ import annotations

import re
from pathlib import Path

FAMILIES = ("glm", "deepseek", "minimax", "qwen", "hy4", "ik2", "ling")
# ("qwen": CYBER-FROST-3.8-PS, the Qwen3.8-Flash-Next fine-tune - qwen4exp, on the `maya` engine's own Qwen path)
# ("ik2": thinkingmachines' Inkling 2 on maya-ik2 - Inkling-2-Mini, and the 594B Inkling-2-Small on the same engine:
#  its files are one more file set of the family, IK2_SMALL_QUANT; its name IK2_SMALL / IK2_SMALL_SHOWN)
MODEL = {"glm": "GLM-5.3-Flash", "deepseek": "DeepSeek-V4.1-Flash-1017", "minimax": "MiniMax-M3.1-Flash",
         "qwen": "CYBER-FROST-3.8-PS", "hy4": "Hy4-Flash", "ik2": "Inkling-2-Mini", "ling": "Ling-3.2-air"}   # ("hy4": Tencent's Hy4-flash, on maya-hy4)
SHOWN = {"glm": "GLM-5.3-Flash", "deepseek": "DeepSeek V4.1", "minimax": "MiniMax M3.1",
         "qwen": "Qwen-3.8-Flash-Next (CYBER-FROST)", "hy4": "Hy4-Flash",
         "ik2": "Inkling 2 Mini", "ling": "Ling-3.2-air"}   # the model's name on screen (the chat header: serve/web/lib.js's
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
}
GLM53 = "glm53"


# A quant with its own sampling (the owner validated it on that quant, 2026-11-02): GLM-5.3-Flash Maya-XS - temperature
# 0.7, top_p 0.95, min_p 0.05, no penalties.  Every other quant keeps its model's (MODEL_DEFAULTS).  Keyed by
# (model_key, tier): a GLM-5.3 (744B) quant of the same tier is ("glm53", ...), never GLM-5.3-Flash's.
QUANT_SAMPLING = {("glm", "Maya-XS"): {"temperature": 0.7, "top_p": 0.95, "min_p": 0.05},
                  # Qwen3.8-Flash-Next itself (unsloth's UD-IQ2_XS, by its installer "quant"): Qwen/Qwen3.8-Flash-Next's
                  # card, thinking mode - temperature 1.0, top_p 0.95, top_k 20, min_p 0
                  ("qwen", "Qwen3.8-Flash-Next-UD-IQ2_XS"): {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}}


def model_defaults(cfg: dict) -> tuple:
    """(sampling, reasoning_effort): a config's model's own defaults (MODEL_DEFAULTS by its model: model_key, the
    quant's own sampling where it has one: QUANT_SAMPLING), copies."""
    key = model_key(cfg)
    sampling, effort = MODEL_DEFAULTS.get(key, MODEL_DEFAULTS["glm"])
    return dict(QUANT_SAMPLING.get((key, tier_of(cfg)), sampling)), effort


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
OLD_THINK_BUDGET = 32768
GLM_THINK_BUDGET = 8192
QUANT_THINK_BUDGET = {("glm", "Maya-XS"): GLM_THINK_BUDGET}


def tier_of(cfg: dict) -> str:
    """The tier ("Maya-XS") of the quant a config was set up with (installer.quant: a catalog key or a tier)."""
    fam, quant = family_of(cfg), str((cfg.get("installer") or {}).get("quant") or "")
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

# Maya's own quants: (family, the setup's key for it, its tier, its setup id).  The key is what the setup and the
# configs' installer records use: a GLM download's MODELS key, a --ds4-quant / --mm3-quant value
QUANTS = (
    ("glm", "Maya-S-v2-IQ2_XXS", "Maya-S", "glm-maya-s"),
    ("glm", "Maya-S24", "Maya-S24", "glm-maya-s24"),
    ("glm", "Maya-XS-IQ1_S", "Maya-XS", "glm-maya-xs"),
    ("glm", "Maya-M", "Maya-M", "glm-maya-m"),
    ("glm", "Maya-M-Derisked", "Maya-M-Derisked", "glm-maya-m-derisked"),
    ("glm", "Maya-L", "Maya-L", "glm-maya-l"),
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
          ("deepseek", "abliterated-128g"): "orcarouter Abliterated Mix-128G",
          ("deepseek", "abliterated-256g"): "orcarouter Abliterated Mix-256G",
          ("minimax", "exl3"): "EXL3 3.5 bpw", ("qwen", "q5_k_m"): "Q5_K_M",
          ("qwen", "ud-iq2_xs"): "unsloth UD-IQ2_XS",   # (the base model in unsloth's GGUF: maya.QWEN_UD)
          ("hy4", "q4_k_m"): "Q4_K_M",                  # (AngelSlim's Q4_K_M of Hy4-flash: maya.HY4)
          ("ik2", "maya-l"): "Maya-L",                  # (Maya's GGUF of Inkling-2-Mini, the setup's since v1.1.82)
          ("ik2", "ud-q4_k_xl"): "unsloth UD-Q4_K_XL",  # (unsloth's GGUF of Inkling-2-Mini: the setup's before)
          ("ik2", "exl3"): "EXL3",                      # (an EXL3 quant packed by tools/ik2/pack_exl3.py: the user's)
          ("ik2", "iq2_xxs-mix"): "IQ2_XXS-mix",        # (Inkling-2-Small's GGUF, peasantsmith/Inkling-2-Small-GGUF)
          ("ik2", "iq1_s-mix"): "IQ1_S-mix"}            # (its smaller GGUF, the same repo: 129.7 GB)
# files of the base model rather than CYBER-FROST: the model's name on screen without "(CYBER-FROST)"
SHOWN_KEY = {("qwen", "ud-iq2_xs"): "Qwen-3.8-Flash-Next",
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
    """A Maya quant's setup id ("minimax-maya-xs"), or None."""
    return next((i for f, k, _, i in QUANTS if f == family and k == key), None)


def full_name(family: str, key: str | None) -> str | None:
    """A Maya quant's full name, model first ("MiniMax-M3.1-Flash-Maya-XS"), or None."""
    t = tier(family, key)
    return f"{MODEL[family]}-{t}" if t else None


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
    if family == "qwen":
        return "maya-qwen-ud-iq2_xs" if key == "ud-iq2_xs" else "maya-cyber-frost"
    if family == "hy4" and key == "q4_k_m":            # (AngelSlim's Q4_K_M: the config's name since its first setup)
        return "maya-hy4-flash"
    if family == "ik2":                                # (Inkling-2-Mini: one config, whichever file set it runs;
        return "maya-inkling-2-small" if ik2_small_key(key) else "maya-inkling-2-mini"   # Small: its own)
    if family == "ling":                               # (a Maya size: its own config; any other GGUF of the model: one)
        return f"maya-{setup_id(family, key)}" if setup_id(family, key) else "maya-ling-3.2-air"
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
    for f in ("deepseek", "minimax", "qwen", "hy4"):
        if low == MODEL[f].lower():
            return f, None
    return None


def family_of(cfg: dict) -> str:
    """"minimax" for a MiniMax-M3.1-Flash config (maya-mm3), "qwen" for CYBER-FROST-3.8-PS (the `maya` engine with its
    n-gram table, --ple-gguf), "hy4" for Hy4-flash (maya-hy4, whose --pack is its own), "ik2" for Inkling 2 (maya-ik2:
    Inkling-2-Mini and Inkling-2-Small), "deepseek" for a
    DeepSeek-V4.1-Flash config (maya-ds4's --pack: also the configs from before the programs' names of v1.1.16), else
    "glm"."""
    inst = cfg.get("installer") or {}
    exe = Path(str(cfg.get("exe", ""))).name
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


def config_key(cfg: dict) -> str | None:
    """The setup's key of a config's files, from its installer record (configs of every release: DeepSeek's and
    MiniMax's before their quants were recorded are the EXL3 quant's); None for a config the setup did not write."""
    inst = cfg.get("installer")
    if not isinstance(inst, dict):
        return None
    fam = family_of(cfg)
    if fam == "deepseek":
        return inst.get("ds4_quant") or "exl3"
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
    return inst.get("quant")


EXL3_BPW = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)[ _-]?bpw(?![a-z])", re.I)


def exl3_bits(cfg: dict) -> str | None:
    """"EXL3 2.25 bpw" from the model folder's name (DeepSeek-V4.1-Flash-1017-EXL3-2.25bpw: a DeepSeek or MiniMax EXL3
    quant of other bits than the setup's, set up by hand under the "exl3" key), else None - the setup's own label then."""
    fam, key = family_of(cfg), config_key(cfg)
    if fam not in ("deepseek", "minimax") or not str(key).lower().startswith("exl3"):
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
