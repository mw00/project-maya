"""GLM-5.3 and GLM-5.3-Flash on an AMD APU with an NVIDIA card beside it (Linux): both GPUs as one model.

The NVIDIA card leads (the CUDA build of maya: attention, the dense weights, the router, the KV cache, the MTP block,
the head and the most-routed experts in its VRAM); the AMD GPU is the expert helper (the HIP build's maya-glm-helper,
started by the lead: it computes every other expert in place, in the RAM both share) - MAYA_GLM_EXPERT_HELPER=link.

A GLM config's "mixed_gpus": true - both GPUs; false - the AMD GPU alone; not set - the AMD GPU alone until the
setup's measurement (maya.py's link calibration: the decode speed of both ways on this PC) writes true or false, so
link mode is on only where it measured faster.  `--mixed-gpus on|off` sets it.  A start that cannot use both GPUs
(no NVIDIA card answers, a build missing) runs on the AMD GPU alone and says why.  Configs without the key, and every
other PC, start exactly as before.

A build of maya for Intel GPUs leads the same way (a config's "backend": "intel"): from one Intel card, or from
several by the layer split, each card's part of the engine with a helper program of its own on an AMD GPU of its own
(the cards in the config's order, the AMD GPUs as the amdgpu driver lists them; "helper_gpu" names the first
helper's).  The link mode is opt-in there ("mixed_gpus": true; no speed check of its own), and the helper program is
"helper_exe" in the config (a HIP build of maya's maya-glm-helper: an Intel build has none beside it).

Answers in link mode repeat run to run: the engine moves experts between the tiers on a fixed schedule and drafts a
fixed MTP length there (glmfast::repeatable); the speed check runs the adaptive draft search once and keeps the length
it used most (installer.mixed_gpus_calibration.mtp_draft), which every link start then drafts."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

# engine settings tuned for the AMD GPU's own prompt reading: the NVIDIA lead reads the prompts in link mode
AMD_ONLY_ENV = ("MAYA_HIPBLASLT_TUNING", "MAYA_GLM_PREFILL_SUB", "MAYA_GLM_PREFILL_MB")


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


def is_intel(cfg: dict) -> bool:
    """A config on maya's build for Intel GPUs ("backend": "intel"): it leads the link from its own card(s)."""
    return cfg.get("backend") == "intel"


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
    """The HIP build's helper program: "helper_exe" in the config, else beside the config's HIP maya."""
    if cfg.get("helper_exe"):
        return Path(cfg["helper_exe"])
    return Path(cfg["exe"]).resolve().with_name("maya-glm-helper")


def helper_gpu(cfg: dict) -> int:
    """The AMD GPU the first helper runs on, by HIP's index ("helper_gpu" in the config; else the first): the engine
    names a helper's device with one number (MAYA_GLM_HELPER_DEVICE, src/program/glm_helper_server.cpp)."""
    return int(cfg.get("helper_gpu", 0))


def helper_cards(cfg: dict, listed: list[int]) -> list[int]:
    """The AMD GPUs the helpers of an Intel lead run on, by HIP's index and in the lead's order (its n-th link starts
    on the n-th): the first helper's card, then the others the amdgpu driver lists, at most one a card of the config."""
    first = helper_gpu(cfg)
    return [first] + [i for i in listed if i != first][:max(0, len(cfg.get("gpu") or [0]) - 1)]


def why_not(cfg: dict, cards: list[int] | None = None) -> str | None:
    """Why this config cannot run on both GPUs here (None: it can).  `cards`: nvidia_cards() (asked when None)."""
    if os.name == "nt" or not os.path.exists("/proc"):
        return "Linux only"
    if is_intel(cfg):
        return "not with --parallel" if int(cfg.get("parallel") or 1) > 1 else why_not_intel(cfg)
    if cfg.get("backend") != "hip" or not is_glm(cfg):
        return "a GLM config on the AMD GPU only"
    if int(cfg.get("parallel") or 1) > 1:
        return "not with --parallel"
    if not (cards if cards is not None else nvidia_cards()):
        return "no NVIDIA card answers nvidia-smi"
    if not cuda_exe(cfg).is_file():
        return f"no CUDA build of maya at {cuda_exe(cfg)} (cmake -S . -B build-cuda -DMAYA_ENABLE_CUDA=ON " \
               "-DMAYA_ENABLE_HIP=OFF; cmake --build build-cuda --target maya)"
    if not helper_exe(cfg).is_file():
        return f"no helper program at {helper_exe(cfg)} (cmake --build build-hip --target maya-glm-helper)"
    return None


def why_not_intel(cfg: dict) -> str | None:
    """Why a config on maya's Intel build cannot run with the helper here (None: it can): a GLM model; a helper
    program; an AMD GPU for each card the config names, the first helper's named by "helper_gpu"."""
    if not is_glm(cfg):
        return "a GLM config only"
    if not helper_exe(cfg).is_file():
        return f"no helper program at {helper_exe(cfg)} (the config's helper_exe: a HIP build's maya-glm-helper)"
    listed = amd_cards()
    if helper_gpu(cfg) not in listed:
        return f"no AMD GPU for the helper (helper_gpu {helper_gpu(cfg)}; the amdgpu driver lists {listed or 'none'})"
    named = len(cfg.get("gpu") or [0])
    if len(helper_cards(cfg, listed)) < named:
        return (f"{named} Intel cards need {named} AMD GPUs for their helpers; the amdgpu driver lists "
                f"{len(listed)} ({', '.join(str(i) for i in listed) or 'none'})")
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
    """The config as the lead runs it: maya's Intel build from its own cards with the helpers (intel_link_config), else
    the NVIDIA lead - its CUDA build on the first NVIDIA card, the AMD GPU as the helper."""
    out = dict(cfg)
    if is_intel(cfg):
        return intel_link_config(cfg)
    cards = cards if cards is not None else nvidia_cards()
    amd = [str(i) for i in (cfg.get("gpu") or [0])]
    out["exe"] = str(cuda_exe(cfg))
    out["backend"] = "cuda"
    out["gpu"] = [(cfg.get("mixed_gpu") if cfg.get("mixed_gpu") is not None else cards[0])]
    env = {k: v for k, v in (cfg.get("env") or {}).items() if k not in AMD_ONLY_ENV}
    env.update({"MAYA_GLM_EXPERT_HELPER": "link", "MAYA_GLM_SPLIT": "0", "MAYA_GLM_HELPER_EXE": str(helper_exe(cfg)),
                "HIP_VISIBLE_DEVICES": ",".join(amd)})
    # an EXL3 quant: the helper computes its experts too (decode windows and prompt chunks) - the engine's opt-in
    if is_exl3(cfg):
        env.setdefault("MAYA_GLM_HELPER_EXL3", "1")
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


def intel_link_config(cfg: dict) -> dict:
    """The config as maya's Intel build runs it with the helpers: its own cards as it names them, the helper program on
    each of helper_cards(), and the link let through the layer split's loader (the engine's MAYA_GLM_LINK_SPLIT)."""
    out = dict(cfg)
    env = dict(cfg.get("env") or {})
    env.update({"MAYA_GLM_EXPERT_HELPER": "link", "MAYA_GLM_HELPER_EXE": str(helper_exe(cfg)),
                "MAYA_GLM_LINK_SPLIT": "1",
                "HIP_VISIBLE_DEVICES": ",".join(str(i) for i in helper_cards(cfg, amd_cards()))})
    env.setdefault("MAYA_GLM_CPU_CAL", str(Path(cfg["exe"]).resolve().parent.parent / "data" / "glm-link-cpu-cal.txt"))
    # the lead's tier blocks go to the helper whole (held memory, a block a buffer): in pieces of 1 GiB the helper
    # refused an expert that ended past a piece's end, and the lead ended with "invalid cache insertion"
    env.setdefault("MAYA_GLM_HELPER_REG_GB", "0")
    out["env"] = env
    out["mixed_gpus_active"] = True
    return out


def at_start(cfg: dict) -> tuple[dict, str]:
    """(the config to start, the line the server prints): unchanged unless "mixed_gpus" is true."""
    if cfg.get("mixed_gpus") is not True or not is_glm(cfg):
        return cfg, ""
    if is_intel(cfg):
        why = why_not(cfg)
        if why:
            return cfg, f"[maya] both GPUs (mixed_gpus): not this start - {why}; the model runs on the Intel cards alone"
        out = intel_link_config(cfg)
        named = out.get("gpu") or [0]
        lead = f"Intel cards {', '.join(str(g) for g in named)} lead" if len(named) > 1 else f"Intel card {named[0]} leads"
        who = ("each AMD GPU computes the other experts of one card's layers" if len(named) > 1
               else "the AMD GPU computes the other experts")
        return out, (f"[maya] both GPUs ON (mixed_gpus, link mode): {lead}, {who}; answers can be worded slightly "
                     "differently from the Intel cards alone (--mixed-gpus off turns it off)")
    if not cfg.get("mixed_exe") and os.environ.get("MAYA_MIXED_SKIP_MANAGED") == "1":
        return cfg, ("[maya] both GPUs (mixed_gpus): stale managed partner build failed to refresh for this start; "
                     "the model runs on the AMD GPU alone")
    cards = nvidia_cards()
    why = why_not(cfg, cards)
    if why:
        return cfg, f"[maya] both GPUs (mixed_gpus): not this start - {why}; the model runs on the AMD GPU alone"
    out = link_config(cfg, cards)
    return out, (f"[maya] both GPUs ON (mixed_gpus, link mode): NVIDIA GPU {out['gpu'][0]} leads, the AMD GPU computes "
                 "the other experts; answers can be worded slightly differently from the AMD GPU alone "
                 "(--mixed-gpus off turns it off)")
