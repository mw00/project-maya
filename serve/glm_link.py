"""GLM-5.3 and GLM-5.3-Flash on an AMD APU with an NVIDIA card beside it (Linux): both GPUs as one model.

The NVIDIA card leads (the CUDA build of maya: attention, the dense weights, the router, the KV cache, the MTP block,
the head and the most-routed experts in its VRAM); the AMD GPU is the expert helper (the HIP build's maya-glm-helper,
started by the lead: it computes every other expert in place, in the RAM both share) - MAYA_GLM_EXPERT_HELPER=link.
A SYCL build of maya leads the same way from one Intel card or from several by the layer split (sycl/README.md): each
card's part of the engine starts a helper program of its own on an AMD GPU of its own, so a config that names several
cards needs as many AMD GPUs, and with fewer it starts without the helper and says why.  The link mode is opt-in
there ("mixed_gpus": true; no speed check of its own).

A GLM config's "mixed_gpus": true - both GPUs; false - the AMD GPU alone; not set - the AMD GPU alone until the
setup's measurement (maya.py's link calibration: the decode speed of both ways on this PC) writes true or false, so
link mode is on only where it measured faster.  `--mixed-gpus on|off` sets it.  A start that cannot use both GPUs
(no NVIDIA card answers, a build missing) runs on the AMD GPU alone and says why.  Configs without the key, and every
other PC, start exactly as before.

Answers in link mode repeat run to run: the engine moves experts between the tiers on a fixed schedule and drafts a
fixed MTP length there (glmfast::repeatable); the speed check runs the adaptive draft search once and keeps the length
it used most (installer.mixed_gpus_calibration.mtp_draft), which every link start then drafts."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

# engine settings tuned for the AMD GPU's own prompt reading: the NVIDIA lead reads the prompts in link mode
AMD_ONLY_ENV = ("MAYA_HIPBLASLT_TUNING", "MAYA_GLM_PREFILL_SUB", "MAYA_GLM_PREFILL_MB")

# "helper_prompt" of a config: where a prompt takes an expert the helper owns and no host tier holds (the engine's
# MAYA_GLM_HELPER_PROMPT, include/maya/core/glm_helper_link.hpp) - a discrete helper's (a Radeon card beside the lead)
HELPER_PROMPTS = ("ram", "ssd", "p2p", "helper")


def nvidia_cards() -> list[int]:
    """The NVIDIA cards nvidia-smi lists, by its index (none: no nvidia-smi, or it fails)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(x) for x in out.split() if x.strip().isdigit()]


def is_glm(cfg: dict) -> bool:
    """A GLM-5.3 / GLM-5.3-Flash config (the GLM engine's --glm-pack)."""
    args = cfg.get("args") or []
    return "--glm-pack" in args[:-1]


def is_exl3(cfg: dict) -> bool:
    """The config's pack is an EXL3 quant's (tools/exl3_pack.py writes exl3.txt into the pack folder)."""
    args = cfg.get("args") or []
    return is_glm(cfg) and (Path(args[args.index("--glm-pack") + 1]) / "exl3.txt").is_file()


def is_sycl(cfg: dict) -> bool:
    """A config on the SYCL build of maya: it leads from an Intel card."""
    return cfg.get("backend") == "sycl"


def amd_cards() -> list[int]:
    """The AMD GPUs the amdgpu driver lists, by HIP's index (setup.amd_gpus; none: no such GPU here)."""
    import setup                                   # maya's installer: nothing runs on importing it
    return [g["index"] for g in setup.amd_gpus()]


def cuda_exe(cfg: dict) -> Path:
    """The CUDA build of maya beside the config's HIP build (build-hip/maya -> build-cuda/maya), or "mixed_exe"."""
    if cfg.get("mixed_exe"):
        return Path(cfg["mixed_exe"])
    exe = Path(cfg["exe"]).resolve()
    return exe.parents[1] / "build-cuda" / exe.name


def helper_exe(cfg: dict) -> Path:
    """The HIP build's helper program: "helper_exe" in the config, else beside the config's own maya (of a SYCL lead:
    in the build-hip folder of its checkout)."""
    if cfg.get("helper_exe"):
        return Path(cfg["helper_exe"])
    exe = Path(cfg["exe"]).resolve()
    return exe.parents[1] / "build-hip" / "maya-glm-helper" if is_sycl(cfg) else exe.with_name("maya-glm-helper")


def helper_gpu(cfg: dict) -> int:
    """The AMD GPU the first helper runs on, by HIP's index ("helper_gpu" in the config; else the first): the engine
    names a helper's device with one number (MAYA_GLM_HELPER_DEVICE, src/program/glm_helper_server.cpp)."""
    return int(cfg.get("helper_gpu", 0))


def helper_prompt(cfg: dict[str, Any]) -> str | None:
    """Where a prompt takes an expert the helper owns and no host tier holds ("helper_prompt" in the config): "ram" -
    the lead keeps a host copy of every such expert in its RAM tier; "ssd" - the pack's bytes; "p2p" - out of the
    helper's VRAM through the link; "helper" - computed there.  Not set: the engine's own default.  A bad value refuses
    the start (a typo'd config should not quietly change where a prompt's experts come from)."""
    value = cfg.get("helper_prompt")
    if value is None:
        return None
    if not isinstance(value, str) or value not in HELPER_PROMPTS:
        raise SystemExit(f"[maya] config helper_prompt={value!r}: expected one of {', '.join(HELPER_PROMPTS)}")
    return value


def helper_cards(cfg: dict, listed: list[int]) -> list[int]:
    """The AMD GPUs the helpers run on, by HIP's index and in the lead's order (its n-th link starts on the n-th): the
    first helper's card, then the others the amdgpu driver lists, at most one a trunk card."""
    first = helper_gpu(cfg)
    return [first] + [i for i in listed if i != first][:max(0, len(cfg.get("gpu") or [0]) - 1)]


def sycl_helpers(cfg: dict[str, Any]) -> list[int]:
    """The AMD GPUs the helpers of a SYCL config run on, by HIP's index and in the lead's order (its n-th link starts
    on the n-th): what link_config gave the engine; none where the link is off."""
    env = cfg.get("env")
    named = env.get("HIP_VISIBLE_DEVICES", "") if is_sycl(cfg) and cfg.get("mixed_gpus_active") and env else ""
    return [int(i) for i in named.split(",") if i.strip().isdigit()]


def pair_label(backend: str | None) -> str:
    """What the model's label says of the two vendors' cards beside each other: the SYCL build's Intel cards with
    AMD helpers, else an NVIDIA card with an AMD one."""
    return " · Intel + AMD" if backend == "sycl" else " · AMD + NVIDIA"


def why_not(cfg: dict, cards: list[int] | None = None) -> str | None:
    """Why this config cannot run on both GPUs here (None: it can).  `cards`: nvidia_cards() (asked when None)."""
    if os.name == "nt" or not os.path.exists("/proc"):
        return "Linux only"
    if not is_glm(cfg):
        return "a GLM config on the AMD GPU only" if not is_sycl(cfg) else "a GLM config only"
    if int(cfg.get("parallel") or 1) > 1:
        return "not with --parallel"
    if is_sycl(cfg):
        # a layer split starts a helper program a trunk card, each on an AMD GPU of its own (the port's rules on
        # src/core/glm_model.cu and remote_experts.cpp; maya's own build refuses the link beside a split)
        if not helper_exe(cfg).is_file():
            return f"no helper program at {helper_exe(cfg)} (cmake --build build-hip --target maya-glm-helper)"
        named = len(cfg.get("gpu") or [0])
        listed = amd_cards()
        if helper_gpu(cfg) not in listed:
            return f"no AMD GPU for the helper (helper_gpu {helper_gpu(cfg)}; the amdgpu driver lists {listed or 'none'})"
        if len(helper_cards(cfg, listed)) < named:
            return (f"{named} trunk cards need {named} AMD GPUs for their helpers, the amdgpu driver lists "
                    f"{len(listed)} ({', '.join(str(i) for i in listed) or 'none'})")
        return None
    if not (cards if cards is not None else nvidia_cards()):
        return "no NVIDIA card answers nvidia-smi"
    if not cuda_exe(cfg).is_file():
        return f"no CUDA build of maya at {cuda_exe(cfg)} (cmake -S . -B build-cuda -DMAYA_ENABLE_CUDA=ON " \
               "-DMAYA_ENABLE_HIP=OFF; cmake --build build-cuda --target maya)"
    if not helper_exe(cfg).is_file():
        return f"no helper program at {helper_exe(cfg)} (cmake --build build-hip --target maya-glm-helper)"
    return None


def mtp_draft(cfg: dict) -> int | None:
    """The MTP draft length the speed check kept for link mode (installer.mixed_gpus_calibration.mtp_draft), or None."""
    n = ((cfg.get("installer") or {}).get("mixed_gpus_calibration") or {}).get("mtp_draft")
    return n if isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= 8 else None


def draft_pick(log_text: str) -> int | None:
    """The draft length the engine's adaptive search used most, from its "rounds by draft length 1:5 2:88" lines."""
    counts: dict[int, int] = {}
    for m in re.finditer(r"rounds by draft length((?: \d+:\d+)+)", log_text):
        for n, c in re.findall(r"(\d+):(\d+)", m.group(1)):
            counts[int(n)] = counts.get(int(n), 0) + int(c)
    return max(counts, key=lambda k: (counts[k], -k)) if counts else None


def link_config(cfg: dict, cards: list[int] | None = None) -> dict:
    """The config as the lead runs it with the AMD GPU as the helper: a SYCL build from its own card, the one the config
    names; else the CUDA build of the first NVIDIA card."""
    out = dict(cfg)
    env = {k: v for k, v in (cfg.get("env") or {}).items() if k not in AMD_ONLY_ENV}
    prompt = helper_prompt(cfg)
    if prompt is not None:
        env["MAYA_GLM_HELPER_PROMPT"] = prompt
    if is_exl3(cfg):
        # an EXL3 quant: the helper computes its experts too (decode windows and prompt chunks) - the engine's opt-in
        env.setdefault("MAYA_GLM_HELPER_EXL3", "1")
    if is_sycl(cfg):
        env.update({"MAYA_GLM_EXPERT_HELPER": "link", "MAYA_GLM_HELPER_EXE": str(helper_exe(cfg)),
                    "HIP_VISIBLE_DEVICES": ",".join(str(i) for i in helper_cards(cfg, amd_cards()))})
        env.setdefault("MAYA_GLM_CPU_CAL", str(Path(cfg["exe"]).resolve().parent.parent / "data" / "glm-link-cpu-cal.txt"))
        # this lead's tier blocks go to the helper whole (held memory, a block a buffer): in pieces of 1 GiB the helper
        # refused an expert that ended past a piece's end, and the lead ended with "invalid cache insertion"
        env.setdefault("MAYA_GLM_HELPER_REG_GB", "0")
        out["env"] = env
        out["mixed_gpus_active"] = True
        return out
    cards = cards if cards is not None else nvidia_cards()
    amd = [str(i) for i in (cfg.get("gpu") or [0])]
    out["exe"] = str(cuda_exe(cfg))
    out["backend"] = "cuda"
    out["gpu"] = [(cfg.get("mixed_gpu") if cfg.get("mixed_gpu") is not None else cards[0])]
    env.update({"MAYA_GLM_EXPERT_HELPER": "link", "MAYA_GLM_SPLIT": "0", "MAYA_GLM_HELPER_EXE": str(helper_exe(cfg)),
                "HIP_VISIBLE_DEVICES": ",".join(amd)})
    # repeatable answers: the engine drafts a fixed length in link mode - the one the speed check's search kept
    n = mtp_draft(cfg)
    if n is not None and "MAYA_GLM_MTP_FIXED" not in env and "MAYA_GLM_MTP_ADAPT" not in env:
        env["MAYA_GLM_MTP_FIXED"] = str(n)
    # ... and plans the prompts' CPU share from the CPU lane's start-up timing as the first start measured it (kept)
    env.setdefault("MAYA_GLM_CPU_CAL", str(Path(cfg["exe"]).resolve().parent.parent / "data" / "glm-link-cpu-cal.txt"))
    out["env"] = env
    if out.get("vision"):   # the encoder (a HIP build) stays on the AMD GPU, loaded once: nothing to lend it there
        out["vision"] = dict(out["vision"], resident=True)
    out["mixed_gpus_active"] = True
    return out


def at_start(cfg: dict) -> tuple[dict, str]:
    """(the config to start, the line the server prints): unchanged unless "mixed_gpus" is true."""
    if cfg.get("mixed_gpus") is not True or not is_glm(cfg):
        return cfg, ""
    cards = None if is_sycl(cfg) else nvidia_cards()
    why = why_not(cfg, cards)
    if why:
        alone = "the Intel card(s) alone" if is_sycl(cfg) else "the AMD GPU alone"
        return cfg, f"[maya] both GPUs (mixed_gpus): not this start - {why}; the model runs on {alone}"
    out = link_config(cfg, cards)
    if is_sycl(out):
        named = out.get("gpu") or [0]
        if len(named) > 1:
            lead, who, alone = "Intel cards " + ", ".join(str(g) for g in named) + " lead", \
                "each AMD GPU computes the other experts of one card's layers", "the Intel cards alone"
        else:
            lead, who, alone = "Intel card " + str(named[0]) + " leads", "the AMD GPU computes the other experts", \
                "the Intel card alone"
        return out, (f"[maya] both GPUs ON (mixed_gpus, link mode): {lead}, {who}; answers can be worded slightly "
                     f"differently from {alone} (--mixed-gpus off turns it off)")
    return out, (f"[maya] both GPUs ON (mixed_gpus, link mode): NVIDIA GPU {out['gpu'][0]} leads, the AMD GPU computes "
                 "the other experts; answers can be worded slightly differently from the AMD GPU alone "
                 "(--mixed-gpus off turns it off)")
