"""Two GPUs of different makers in one PC as one DeepSeek-V4.1 model (on by itself where it is found: a DeepSeek
config on an AMD GPU (HIP), Linux, an NVIDIA card that nvidia-smi lists and a CUDA build of maya-ds4 beside the HIP one;
"mixed_gpus": false in the config / maya.py --mixed-gpus off turns it off, a layer count sets the card's share).  An AMD APU's GPU (the config's HIP engine) runs the trunk's later layers,
the head, the sampling and the drafter; an NVIDIA card beside it (a CUDA build of maya-ds4) the first layers - as many
as its free VRAM holds with every expert resident, measured at each start (maya-ds4 --mixed-plan).  A prompt's rows go
from one engine to the other through shared pinned memory.

One start: the server starts both engines (the HIP one as the "part", the CUDA one as the "front" the server talks to)
and watches both.  If either ends - the NVIDIA card or its link gone, a crash, a kill - the request in progress fails
with a clear line, and the next request starts the model on the HIP GPU alone (it loads the first layers then, which
the part never held: no RAM spent on them while both run); the next Maya start tries both GPUs again.

Answer-changing (on by default as the owner's exception): the NVIDIA card computes its layers in FP16, so answers can
be worded differently from the HIP GPU alone (prompt answers match in tests).  A request with pictures,
log-probabilities or refusal ablation runs on the HIP GPU alone (the engines are swapped for it, a load of a minute or
so), the next request on both again; a config with --parallel above 1 runs on the HIP GPU alone.  Linux only for now
(Windows has no shared-memory path for it yet): Windows and PCs without a second maker's card run as before."""
from __future__ import annotations

import os
import re
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from serve import gpu_map

PLAN_TIMEOUT_S = 180
PLAN_SETTLE_S = 90   # (back on both GPUs: how long the NVIDIA card may take to free the front's memory)
SPLIT_HOST = "127.0.0.1"   # the split's two engines always run on the same PC
# found two GPUs and no "mixed_gpus" in the config: on by itself only where it is faster at decode too (the owner's
# rule): the helper layout (MODE) is - decode and prompts both measured faster (below); the split's decode is not.
# (False: a config without "mixed_gpus" runs on the AMD GPU alone and the start says both are available)
AUTO = True
# "mixed_mode" (config): "helper" - the AMD GPU runs the whole model and the NVIDIA card computes the experts its VRAM
# holds (the most-routed, experts only) for the AMD GPU's decode windows and prompt chunks, through shared memory (one
# conversation; a card or link gone: the AMD GPU goes on alone, the request too); "split" - the card runs the first
# layers (as before).  Radeon 8065S + V100 32 GB, Maya-XS, two starts each, interleaved (2026-11-13, after the fix
# that makes the lead read the card's sums): helper - decode rounds 76 / 66 / 89 ms vs alone's 87 / 68 / 104 (+18 / +6 /
# +11 % tokens a second), prompts +13 / +11 / +14 % at 2K/8K/32K; without DS4_RHELPER_LATE (the AMD GPU waiting for the
# card before its own experts) decode is less than half of alone's; split - decode
# -1..-3 %, prompts +25 / +42 / +72 % (`maya --mixed-gpus split` for long-document reading)
MODE = "helper"
# the helper's engine settings: its VRAM all experts (no layer's dense weights), prompt chunks up to 4096 rows
HELPER_ARGS = ["--max-context", "4352", "--threads", "on", "--dspark", "off", "--mmap-experts", "on",
               "--prefill-chunk", "4096", "--reserve-mib", "1024"]
HELPER_ENV = {"DS4_RHELPER_HOT": "1", "DS4_RHELPER_ONLY": "1", "DS4_BORROW": "0"}
# Names that belong to one run of the pair. When the server starts the engines once more because the VRAM reserve
# came out short (server.py: self.__init__ with the lead's environment), both engines would inherit them from the
# run before: the card's engine got DS4_RHELPER beside its DS4_RHELPER_SERVE and stopped ("one of them"), and the
# lead kept the old DS4_RHELPER_SKIP_OUT (setdefault) while the card's engine waits for the new file.
RUN_KEYS = ("DS4_RHELPER", "DS4_RHELPER_SERVE", "DS4_RHELPER_SKIP_OUT", "DS4_RHELPER_SKIP_FILE",
            "NC_RHELPER", "NC_RHELPER_SERVE", "NC_RHELPER_MODE")


def run_env_clean(env) -> dict:
    """A copy of the environment without an earlier run's names (RUN_KEYS, also with MAYA_ in front)."""
    return {k: v for k, v in dict(env).items() if k.removeprefix("MAYA_") not in RUN_KEYS}
# (prompt chunks through the card too: measured faster; DS4_RHELPER_LATE: the card's sums waited for after the AMD
#  GPU's own experts - the two compute side by side, the same sums)
LEAD_ENV = {"DS4_RHELPER_HOT": "1", "DS4_RHELPER_PROMPT": "1", "DS4_RHELPER_LATE": "1"}
# flags the two-GPU run leaves out: abliteration's projection is not carried through the link (the engines would
# disagree), and the AMD GPU's VRAM reserve is not the NVIDIA card's
ABLATE_FLAGS = {"--ablate": 1, "--ablate-default": 1, "--ablate-layer": 1, "--ablate-scale": 1}


# the engines whose configs this two-GPU run takes, by their model's name on screen, and whether each one's run is in.
# Qwen4-35B-A3B (maya-qwen4moe): its configs on an AMD GPU are recognised, but its engine has no two-GPU run yet (an
# NVIDIA card computing experts for the AMD GPU: docs/QWEN4MOE_PLAN.md, decision 3 - after the merge), so they run on
# the AMD GPU alone and a "mixed_gpus" in one is said, not used; True here once the engine has it
ENGINES = {"maya-ds4": "DeepSeek", "maya-qwen4moe": "Qwen4-35B-A3B", "maya-nemochonk": "NemoChonk"}
READY = {"maya-ds4": True, "maya-qwen4moe": False, "maya-nemochonk": True}


def engine_of(cfg: dict) -> str | None:
    """The two-GPU engine a config runs (maya-ds4, maya-qwen4moe), or None."""
    name = Path(str(cfg.get("exe", ""))).name
    return next((e for e in ENGINES if e in name), None)


class Unavailable(Exception):
    """Why the two-GPU run cannot start: the model then runs on the HIP GPU alone (again: a later start may work)."""

    def __init__(self, why: str, again: bool = True):
        super().__init__(why)
        self.again = again


def nvidia_listed() -> bool:
    """nvidia-smi lists a card (Linux; no nvidia-smi: none)."""
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
        return r.returncode == 0 and "GPU 0" in r.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


def amd_listed() -> bool:
    """An AMD ROCm/HIP GPU is present (Linux: KFD topology node with simd_count > 0, or amd-smi/rocm-smi)."""
    kfd_nodes = Path("/sys/class/kfd/kfd/topology/nodes")
    if kfd_nodes.is_dir():
        try:
            for p in kfd_nodes.iterdir():
                props = p / "properties"
                if props.is_file():
                    txt = props.read_text(encoding="utf-8", errors="ignore")
                    m = re.search(r"^simd_count\s+(\d+)", txt, re.M)
                    if m and int(m.group(1)) > 0:
                        return True
        except OSError:
            pass
    for cmd in (["amd-smi", "list"], ["rocm-smi", "--showproductname"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            if r.returncode == 0 and ("GPU" in r.stdout or "GFX" in r.stdout.upper()):
                return True
        except (OSError, subprocess.TimeoutExpired):
            continue
    return False


def intel_listed() -> bool:
    """A discrete Intel Arc card (setup.intel_gpus: Arc; none when setup cannot be read)."""
    try:
        import setup as S
        return bool(S.intel_gpus())
    except Exception:  # noqa: BLE001 - no reading of the adapters: none
        return False


def windows() -> bool:
    return os.name == "nt"


def cuda_exe(cfg: dict) -> str:
    return cfg.get("mixed_exe") or str(Path(cfg["exe"]).resolve().parents[1] / "build-cuda" / Path(cfg["exe"]).name)


def _helper_backend(cfg: dict) -> str:
    """The other vendor's backend for a NemoChonk two-GPU run: mixed_helper_backend when set, else the other vendor's
    card that is present (AMD HIP, then Intel Arc), else 'hip' as before."""
    be = cfg.get("backend")
    if be == "cuda":
        want = str(cfg.get("mixed_helper_backend") or "").lower()
        if want in ("hip", "intel"):
            return want
        if amd_listed():
            return "hip"
        if intel_listed():
            return "intel"
        return "hip"
    return "cuda"


def helper_exe(cfg: dict) -> str:
    if cfg.get("mixed_exe"):
        return cfg["mixed_exe"]
    root = Path(cfg["exe"]).resolve().parents[1]
    hb = _helper_backend(cfg)
    if hb == "intel":
        build_dir = "build-sycl"
    elif hb == "hip":
        build_dir = "build-hip"
    else:
        build_dir = "build-cuda"
        if not (root / build_dir / Path(cfg["exe"]).name).is_file():
            build_dir = "build"            # (the default CUDA build folder on a PC set up for CUDA)
    return str(root / build_dir / Path(cfg["exe"]).name)


def _pair_ok(cfg: dict, eng: str | None) -> tuple[bool, str | None]:
    """Check whether (engine, backend) is a supported cross-vendor pair: CUDA+AMD, or NemoChonk with an Intel Arc
    (SYCL) helper (Windows and Linux; the engine's remote helper is shared memory on both)."""
    be = cfg.get("backend")
    if eng == "maya-nemochonk":
        if be in ("hip", "cuda", "intel"):
            return True, None
        return False, "a NemoChonk config on CUDA, AMD HIP or Intel SYCL only"
    if be == "hip" and eng is not None:
        return True, None
    return False, "a DeepSeek config on the AMD GPU only"


def is_off(v) -> bool:
    """True for any config value that explicitly disables mixed_gpus."""
    return v is False or (isinstance(v, (int, float)) and not isinstance(v, bool) and v == 0) or (
        v is not None and str(v).strip().lower() in ("off", "false", "0", ""))


def _skip_managed_partner(cfg: dict) -> bool:
    """Current launch only: launcher failed to refresh the stale managed partner binary.
    Preserves custom mixed_exe paths and the user's saved mixed_gpus preference."""
    return not cfg.get("mixed_exe") and os.environ.get("MAYA_MIXED_SKIP_MANAGED") == "1"


def auto_found(cfg: dict) -> bool:
    """Two GPUs found for a config that does not set "mixed_gpus": Linux, a supported CUDA+AMD pair
    (DeepSeek on HIP + NVIDIA CUDA card; or NemoChonk on HIP + NVIDIA CUDA card OR CUDA + AMD HIP GPU)
    and the partner backend build of its engine present."""
    eng = engine_of(cfg)
    if eng is None or not READY[eng] or _skip_managed_partner(cfg):
        return False
    if windows() and eng != "maya-nemochonk":
        return False
    ok, _ = _pair_ok(cfg, eng)
    if not ok:
        return False
    if eng == "maya-nemochonk":
        hb = _helper_backend(cfg)
        partner_ok = {"hip": amd_listed, "intel": intel_listed, "cuda": nvidia_listed}.get(hb, lambda: False)()
    else:
        partner_ok = amd_listed() if cfg.get("backend") == "cuda" else nvidia_listed()
    return partner_ok and Path(helper_exe(cfg)).is_file()


def why_not(cfg: dict) -> str | None:
    """Why this config cannot run on both GPUs here (None: it can) - the setup's speed check asks first."""
    if windows() and engine_of(cfg) != "maya-nemochonk":
        return "Linux only"
    eng = engine_of(cfg)
    ok, why = _pair_ok(cfg, eng)
    if not ok or eng is None:
        return why or "a DeepSeek config on the AMD GPU only"
    if not READY[eng]:
        return f"not for {ENGINES[eng]} yet: its engine runs on the AMD GPU alone for now (its two-GPU run comes later)"
    if int(cfg.get("parallel") or 1) > 1:
        return "not with --parallel"
    if eng == "maya-nemochonk" and cfg.get("backend") == "intel":
        if not nvidia_listed():
            return "no NVIDIA card answers nvidia-smi"
        if not Path(helper_exe(cfg)).is_file():
            return f"no CUDA build of {eng} at {helper_exe(cfg)} (set mixed_exe in the config)"
        return None
    if cfg.get("backend") == "cuda":
        if eng == "maya-nemochonk" and _helper_backend(cfg) == "intel":
            if not intel_listed():
                return "no Intel Arc card found"
        elif not amd_listed():
            return "no AMD ROCm/HIP GPU found"
        if not Path(helper_exe(cfg)).is_file():
            return (f"no helper build of {eng} at {helper_exe(cfg)} "
                    "(set mixed_exe in the config, or build the partner backend's engine)")
    else:
        if not nvidia_listed():
            return "no NVIDIA card answers nvidia-smi"
        if not Path(helper_exe(cfg)).is_file():
            return f"no CUDA build of {eng} at {helper_exe(cfg)} (maya --setup builds it)"
    return None


def config_of(cfg: dict) -> dict | None:
    """The config's two-GPU setting ("mixed_gpus": true / a layer count / false; not set: on when auto_found), None
    when off or not for this config."""
    if cfg.get("mixed_gpus_active") or "--glm-pack" in (cfg.get("args") or [])[:-1]:
        return None   # (GLM's two GPUs: serve/glm_link.py's link mode, the same "mixed_gpus" key)
    v = cfg.get("mixed_gpus")
    if is_off(v):
        return None
    if _skip_managed_partner(cfg):
        if v is not None:
            print("[maya] two GPUs: stale managed partner build failed to refresh for this start - "
                  "running on the lead GPU alone", flush=True)
        return None
    eng = engine_of(cfg)
    if v is None:
        if not auto_found(cfg):
            return None   # (Windows, no second vendor GPU or no partner build: as before, not a line said)
        pair_label = "an AMD GPU beside the NVIDIA card" if cfg.get("backend") == "cuda" else "an NVIDIA card beside the AMD GPU"
        model_label = ENGINES.get(eng or "", "DeepSeek")
        if not AUTO:
            print(f"[maya] two GPUs: {pair_label} - available, off until verified "
                  f"(`maya --mixed-gpus on` runs {model_label} on both)", flush=True)
            return None
        print(f"[maya] two GPUs: {pair_label} - {model_label} runs on both (on by itself; "
              "`maya --mixed-gpus off` or \"mixed_gpus\": false in the config turns it off)", flush=True)
        v = True
    if cfg.get("backend") == "hip" and eng is not None and not READY[eng]:
        print(f"[maya] two GPUs (mixed_gpus): not for {ENGINES[eng]} yet - its engine runs on the AMD GPU alone for "
              "now", flush=True)
        return None
    ok, _ = _pair_ok(cfg, eng)
    if not ok or eng is None:
        print("[maya] two GPUs (mixed_gpus): only CUDA + AMD (HIP) configs for DeepSeek or NemoChonk "
              "- this config runs as before", flush=True)
        return None
    if eng == "maya-nemochonk":
        be = cfg.get("backend")
        helper_be = _helper_backend(cfg)
        experts = str(cfg.get("mixed_helper_experts", "auto")).lower()
        if experts not in ("auto", "hot", "cold"):
            print(f"[maya] two GPUs: mixed_helper_experts {experts!r} is not \"auto\", \"hot\" or \"cold\" - auto", flush=True)
            experts = "auto"
        return {"engine": eng, "lead_backend": be, "helper_backend": helper_be,
                "layers": "auto", "exe": helper_exe(cfg), "gpu": int(cfg.get("mixed_gpu", 0)),
                "mode": "helper", "experts": experts, "cpus": cpu_list(cfg.get("mixed_helper_cpus"))}
    layers = "auto" if v is True or str(v).lower() in ("on", "true", "auto") else int(v)
    mode = str(cfg.get("mixed_mode", MODE)).lower()
    if mode not in ("helper", "split"):
        print(f"[maya] two GPUs: mixed_mode {mode!r} is not \"helper\" or \"split\" - {MODE}", flush=True)
        mode = MODE
    experts = str(cfg.get("mixed_helper_experts", "hot")).lower()
    if experts not in ("hot", "cold"):
        print(f"[maya] two GPUs: mixed_helper_experts {experts!r} is not \"hot\" or \"cold\" - hot", flush=True)
        experts = "hot"
    return {"engine": eng, "lead_backend": "hip", "helper_backend": "cuda",
            "layers": layers, "exe": cuda_exe(cfg), "gpu": int(cfg.get("mixed_gpu", 0)), "mode": mode,
            "experts": experts, "cpus": cpu_list(cfg.get("mixed_helper_cpus"))}


def cpu_list(v) -> list[int]:
    """ "14,15,30-31" or [14, 15, 30, 31] -> the CPU numbers ([]: not set, or not readable - said)."""
    if v is None or v == "" or v is False:
        return []
    try:
        out: list[int] = []
        for part in (v if isinstance(v, (list, tuple)) else str(v).split(",")):
            a, _, b = str(part).strip().partition("-")
            out.extend(range(int(a), int(b or a) + 1))
        return sorted(set(out))
    except ValueError:
        print(f"[maya] two GPUs: mixed_helper_cpus {v!r} is not a list of CPU numbers - not set", flush=True)
        return []


def strip_flags(args: list[str], flags: dict[str, int]) -> list[str]:
    out, i = [], 0
    while i < len(args):
        if args[i] in flags:
            i += 1 + flags[args[i]]
            continue
        out.append(args[i])
        i += 1
    return out


def set_flag(args: list[str], flag: str, value: str, keep: bool = False) -> list[str]:
    """args with `flag value` (replaced; keep: a value already given stays)."""
    if flag in args[:-1]:
        if not keep:
            args[args.index(flag) + 1] = value
        return args
    return args + [flag, value]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((SPLIT_HOST, 0))
        return s.getsockname()[1]


def end_with_parent():
    """(preexec_fn) Linux: the part ends when the server does (SIGTERM on the parent's death)."""
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001 - not Linux: the server's stop ends it
        pass


def plan(exe: str, pack: str, env: dict, cwd: str | None) -> tuple[int, str]:
    """maya-ds4 --mixed-plan on the NVIDIA card: (layers that fit, the numbers it went by)."""
    try:
        r = subprocess.run([exe, "--pack", pack, "--mixed-plan"], cwd=cwd, env=env, capture_output=True, text=True,
                           timeout=PLAN_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Unavailable(f"the NVIDIA card's engine did not answer ({e})") from None
    m = re.search(r"^MIXED_PLAN (\d+) (.*)$", r.stdout, re.M)
    if r.returncode != 0 or not m:
        tail = (r.stderr or r.stdout or "").strip().splitlines()[-1:] or ["no output"]
        raise Unavailable(f"the NVIDIA card's engine could not plan its layers ({tail[0]})")
    return int(m.group(1)), m.group(2)


def _helper_vram(log, start: int) -> dict | None:
    """The DS4 helper flushes its VRAM line just before signalling ready. Read this launch's tail once."""
    try:
        end = os.fstat(log.fileno()).st_size
        offset = max(start, end - 65536)
        tail = os.pread(log.fileno(), max(0, end - offset), offset)
    except OSError:
        return None
    for raw in reversed(tail.splitlines()):
        if raw.startswith(b"VRAM "):
            row = gpu_map.parse(raw.decode("ascii", "replace"))
            if row and row.get("pci") and "helper" in row:
                return row
    return None


def engine_class(base, wait_gpu_release):
    """The server's engine class for a two-GPU config: `base` (StrataEngine) with the second engine beside it."""

    class MixedEngine(base):
        mixed_off = None   # why the two-GPU run stopped (then: the HIP GPU alone until Maya starts again)

        def __init__(self, exe, args, cwd=None, log=None, env=None, mixed=None):
            if mixed is not None:
                self.mixed_cfg = mixed
            self.mixed_on, self.part, self._closed, self.helper_mode = False, None, False, False
            spawn = (exe, list(args), cwd, log, env)
            if getattr(self, "mixed_cfg", None) and not self.mixed_off:
                try:
                    self._start_mixed(spawn)
                    self.spawn = spawn   # (restart / set_context: the HIP engine's command, both engines start from it)
                    return
                except Unavailable as e:
                    p = getattr(self, "proc", None)   # (a front that started: ended before the AMD GPU loads alone)
                    if p is not None and p.poll() is None:
                        p.kill()
                        p.wait(timeout=20)
                        wait_gpu_release(p.pid)
                    self._stop_part()
                    self._fall(str(e), e.again)
            base.__init__(self, *spawn)

        def _fall(self, why: str, again: bool = True):
            self.mixed_off = why
            lead_names = {"cuda": "NVIDIA GPU", "hip": "AMD GPU", "intel": "Intel Arc GPU"}
            lead_name = lead_names.get((getattr(self, "mixed_cfg", None) or {}).get("lead_backend"), "lead GPU")
            print(f"[maya] two GPUs (--mixed-gpus): {why} - the model runs on the {lead_name} alone" +
                  (" from here (it loads all its layers now; Maya's next start tries both GPUs again)" if again else ""),
                  flush=True)

        def _start_mixed(self, spawn):
            exe, args, cwd, log, env = spawn
            m = self.mixed_cfg
            is_nc = m.get("engine") == "maya-nemochonk" or "maya-nemochonk" in Path(str(exe)).name
            if os.name == "nt" and not is_nc:
                raise Unavailable("not on Windows yet (no shared-memory path between the two engines there)", False)
            if "--parallel" in args[:-1] and int(args[args.index("--parallel") + 1]) > 1:
                raise Unavailable("it runs one conversation at a time, and this config has --parallel "
                                  f"{args[args.index('--parallel') + 1]}", False)
            if is_nc:
                return self._start_nemochonk_helper(spawn)
            if not Path(m["exe"]).is_file():
                raise Unavailable(f"no CUDA build of maya-ds4 at {m['exe']} (mixed_exe in the config names another)",
                                  False)
            if "--pack" not in args[:-1]:
                raise Unavailable("the config names no --pack", False)
            pack = args[args.index("--pack") + 1]
            common = set_flag(strip_flags(list(args), ABLATE_FLAGS), "--threads", "on")
            ablate = "--ablate" in args[:-1]   # (a request that ablates runs on the AMD GPU alone, which loads it)
            fenv = dict(env or os.environ)
            fenv.pop("HIP_VISIBLE_DEVICES", None)
            fenv["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            fenv["CUDA_VISIBLE_DEVICES"] = str(m["gpu"])
            if m.get("mode") == "helper":
                return self._start_helper(spawn, pack, fenv)
            k, why = plan(m["exe"], pack, fenv, cwd)
            # back on both GPUs after a request ran on the AMD GPU alone: the card frees the front's memory in its own
            # time, so plan again until it fits as many layers as the first start found (or PLAN_SETTLE_S passed)
            best, t0 = getattr(self, "k_seen", 0), time.time()
            while k < best and time.time() - t0 < PLAN_SETTLE_S:
                time.sleep(2.0)
                k, why = plan(m["exe"], pack, fenv, cwd)
            if k < best:
                print(f"[maya] two GPUs: the NVIDIA card has less room than at the first start after "
                      f"{time.time() - t0:.0f} s", flush=True)
            elif best and time.time() - t0 > 1:
                print(f"[maya] two GPUs: the NVIDIA card had its memory back after {time.time() - t0:.0f} s", flush=True)
            self.k_seen = max(best, k)
            print(f"[maya] two GPUs: {why}", flush=True)
            if m["layers"] != "auto":
                k = int(m["layers"])
                print(f"[maya] two GPUs: {k} layers on the NVIDIA card, as the config says (mixed_gpus)", flush=True)
            if k < 1:
                raise Unavailable("the NVIDIA card has no room for one layer with its experts")
            port = free_port()
            part_env = dict(os.environ if env is None else env, MAYA_POOL_BIND=SPLIT_HOST, MAYA_POOL_PEER=SPLIT_HOST)
            part_log = (str(Path(log).with_suffix("")) + ".part.log") if log else os.devnull
            self.part_log = part_log
            with open(part_log, "a", encoding="utf-8") as plog:
                self.part = subprocess.Popen([exe, *common, "--part-from", str(k), "--part-serve", str(port)], cwd=cwd,
                                             stdin=subprocess.DEVNULL, stdout=plog, stderr=subprocess.STDOUT, env=part_env,
                                             preexec_fn=end_with_parent if os.name != "nt" else None)
            front = strip_flags(common, {"--reserve-mib": 1})
            front = set_flag(front, "--remote-part", f"{SPLIT_HOST}:{port}")
            front = set_flag(front, "--mmap-experts", "on")   # (its own experts all in VRAM: none copied into RAM)
            front = set_flag(front, "--prefill-chunk", "4096", keep=True)   # (measured: 1024 read slower through it)
            fenv["MAYA_MIXED_FRONT"] = str(k)
            print(f"[maya] two GPUs: layers 0-{k - 1} on the NVIDIA card, the rest on the AMD GPU (its log: {part_log})",
                  flush=True)
            ready = threading.Event()
            threading.Thread(target=self._watch_load, args=(ready,), daemon=True).start()
            try:
                base.__init__(self, m["exe"], front, cwd, log, fenv)
            except RuntimeError as e:
                why = "the AMD GPU's engine stopped while loading" if self.part.poll() is not None else str(e)
                raise Unavailable(f"{why} (logs: {log}, {part_log})") from None
            finally:
                ready.set()
            if self.part.poll() is not None:
                raise Unavailable(f"the AMD GPU's engine stopped (exit {self.part.returncode}; its log: {part_log})")
            self.mixed_on = True
            self.info["mixed_gpus"] = k
            if ablate:   # (INFO ablate as the AMD GPU alone has it: a request may ask, and then runs there)
                d = args[args.index("--ablate-default") + 1] if "--ablate-default" in args[:-1] else "off"
                self.info["ablate"] = 1
                self.info["ablate_default"] = 1 if d == "on" else 0
            print("[maya] two GPUs: on - `maya --mixed-gpus off` (or \"mixed_gpus\": false in the config) runs the "
                  "model on the AMD GPU alone", flush=True)

        def _start_helper(self, spawn, pack, fenv):
            """mixed_mode "helper": the AMD GPU's engine as always (the whole model) and, beside it, the NVIDIA card's
            engine holding the most-routed experts only, which computes them for the AMD GPU's decode windows and
            prompt chunks (both engines find each other by a shared-memory block of their own name)."""
            exe, args, cwd, log, env = spawn
            m = self.mixed_cfg
            name = f"maya-rh-{os.getpid()}-{int(time.time())}"
            henv = run_env_clean(fenv)
            henv.update(HELPER_ENV)
            henv["DS4_RHELPER_SERVE"] = name
            lead_env = dict(LEAD_ENV)
            if m.get("experts") == "cold":
                # the AMD GPU's engine writes how many experts of each layer are its own, the card's engine waits for
                # that list and takes the ones after them
                skip = str(Path(tempfile.gettempdir()) / (name + ".skip"))
                try:
                    os.unlink(skip)
                except OSError:
                    pass
                henv["DS4_RHELPER_SKIP_FILE"] = skip
                lead_env = {"DS4_RHELPER_HOT": "0", "DS4_RHELPER_COLD": "1", "DS4_RHELPER_PROMPT": "0",
                            "DS4_RHELPER_LATE": "0", "DS4_RHELPER_SKIP_OUT": skip}
            cpus = [c for c in m.get("cpus") or [] if hasattr(os, "sched_setaffinity")]

            def helper_pre():
                end_with_parent()
                if cpus:
                    try:
                        os.sched_setaffinity(0, cpus)
                    except OSError:
                        pass   # (a CPU that is not there: the engine runs on all, as without the setting)
            part_log = (str(Path(log).with_suffix("")) + ".helper.log") if log else os.devnull
            self.part_log = part_log
            lenv = run_env_clean(env or os.environ)
            for k_, v_ in lead_env.items():
                lenv.setdefault(k_, v_)   # (the config's env wins: a switch can be turned off for a test)
            lenv["DS4_RHELPER"] = name
            what = "the experts its VRAM does not hold" if m.get("experts") == "cold" else "its most-routed experts"
            print(f"[maya] two GPUs: the model on the AMD GPU, the NVIDIA card computes {what} for it"
                  f"{' on CPUs ' + ','.join(map(str, cpus)) if cpus else ''} (its log: {part_log})", flush=True)
            with (open(part_log, "a+b") if log else tempfile.TemporaryFile()) as plog:
                start = os.fstat(plog.fileno()).st_size
                self.part = subprocess.Popen([m["exe"], "--pack", pack, "--serve", *HELPER_ARGS], cwd=cwd,
                                             stdin=subprocess.DEVNULL, stdout=plog, env=henv, preexec_fn=helper_pre,
                                             stderr=subprocess.STDOUT if log else subprocess.DEVNULL)
                ready = threading.Event()
                threading.Thread(target=self._watch_load, args=(ready,), daemon=True).start()
                try:
                    base.__init__(self, exe, list(args), cwd, log, lenv)
                except RuntimeError as e:
                    why = "the NVIDIA card's engine stopped while loading" if self.part.poll() is not None else str(e)
                    raise Unavailable(f"{why} (logs: {log}, {part_log})") from None
                finally:
                    ready.set()
                self.helper_vram = _helper_vram(plog, start)
            self.mixed_on = True
            self.helper_mode = True
            self.info["mixed_gpus"] = "helper"
            print("[maya] two GPUs: on - `maya --mixed-gpus off` (or \"mixed_gpus\": false in the config) runs the "
                  "model on the AMD GPU alone", flush=True)

        def _start_nemochonk_helper(self, spawn):
            """Cross-vendor remote helper for maya-nemochonk over shared memory (POSIX /dev/shm, Windows Local\\section):
            CUDA/HIP + Intel SYCL helper, AMD + NVIDIA, any two builds of the engine on one PC."""
            exe, args, cwd, log, env = spawn
            m = self.mixed_cfg
            lead_be = m.get("lead_backend") or ("cuda" if m.get("helper_backend") == "hip" else "hip")
            helper_be = m.get("helper_backend") or ("hip" if lead_be == "cuda" else "cuda")
            labels = {"cuda": "NVIDIA CUDA GPU", "hip": "AMD HIP GPU", "intel": "Intel Arc (SYCL) GPU"}
            lead_label = labels.get(lead_be, lead_be)
            helper_label = labels.get(helper_be, helper_be)
            helper_eng = {"intel": "sycl"}.get(helper_be, helper_be)
            if not Path(m["exe"]).is_file():
                raise Unavailable(f"no {helper_be.upper()} build of maya-nemochonk at {m['exe']} "
                                  "(mixed_exe in the config names another)", False)
            model_path = None
            for flag in ("--model", "--gguf", "-m"):
                if flag in args[:-1]:
                    model_path = args[args.index(flag) + 1]
                    break
            if not model_path:
                raise Unavailable("the NemoChonk config names no --model", False)
            mtp_path = args[args.index("--mtp") + 1] if "--mtp" in args[:-1] else None
            name = f"maya-nc-rh-{os.getpid()}-{time.time_ns()}"
            henv = run_env_clean(env or os.environ)
            if helper_be == "cuda":
                henv.pop("HIP_VISIBLE_DEVICES", None)
                henv.pop("ROCR_VISIBLE_DEVICES", None)
                henv.pop("ONEAPI_DEVICE_SELECTOR", None)
                henv["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                henv["CUDA_VISIBLE_DEVICES"] = str(m["gpu"])
            elif helper_be == "intel":
                henv.pop("CUDA_VISIBLE_DEVICES", None)
                henv.pop("HIP_VISIBLE_DEVICES", None)
                henv.pop("ROCR_VISIBLE_DEVICES", None)
                henv["ONEAPI_DEVICE_SELECTOR"] = f"level_zero:{int(m['gpu'])}"
                henv.setdefault("ZES_ENABLE_SYSMAN", "1")
                henv.setdefault("SYCL_CACHE_PERSISTENT", "1")
            else:
                henv.pop("CUDA_VISIBLE_DEVICES", None)
                henv.pop("HIP_VISIBLE_DEVICES", None)
                henv.pop("ONEAPI_DEVICE_SELECTOR", None)
                henv["ROCR_VISIBLE_DEVICES"] = str(m["gpu"])
            hargs = [m["exe"], "--backend", helper_eng, "--model", model_path,
                     "--rhelper-serve", name, "--gpus", "0"]
            if mtp_path:
                hargs.extend(["--mtp", mtp_path])
            cpus = [c for c in m.get("cpus") or [] if hasattr(os, "sched_setaffinity")]

            def helper_pre():
                end_with_parent()
                if cpus:
                    try:
                        os.sched_setaffinity(0, cpus)
                    except OSError:
                        pass

            part_log = (str(Path(log).with_suffix("")) + ".helper.log") if log else os.devnull
            self.part_log = part_log
            hkw = {} if os.name == "nt" else {"preexec_fn": helper_pre}
            with open(part_log, "a", encoding="utf-8") as plog:
                self.part = subprocess.Popen(hargs, cwd=cwd, stdin=subprocess.DEVNULL,
                                             stdout=plog, stderr=subprocess.STDOUT, env=henv, **hkw)
            lenv = run_env_clean(env or os.environ)
            lenv["MAYA_NC_RHELPER"] = name
            experts = m.get("experts") or "auto"
            lenv.setdefault("MAYA_NC_RHELPER_MODE", experts)
            print(f"[maya] two GPUs (NemoChonk): lead on {lead_label}, {helper_label} serves MoE experts "
                  f"(mode={experts}{', CPUs ' + ','.join(map(str, cpus)) if cpus else ''}; log: {part_log})",
                  flush=True)
            ready = threading.Event()
            threading.Thread(target=self._watch_load, args=(ready,), daemon=True).start()
            try:
                base.__init__(self, exe, list(args), cwd, log, lenv)
            except RuntimeError as e:
                why = f"the {helper_label}'s helper stopped while loading" if self.part.poll() is not None else str(e)
                raise Unavailable(f"{why} (logs: {log}, {part_log})") from None
            finally:
                ready.set()
            self.mixed_on = True
            self.helper_mode = True
            self.info["mixed_gpus"] = "helper"
            print(f"[maya] two GPUs (NemoChonk): on - `maya --mixed-gpus off` (or \"mixed_gpus\": false in the config) "
                  f"runs on the {lead_label} alone", flush=True)

        def use(self, alone: str | None):
            """Before a request (the caller holds the engine): alone (why) - the AMD GPU alone for it (the two engines
            stopped, it loads every layer); None - both GPUs again if this one ran alone for an earlier request."""
            spawn = getattr(self, "spawn", None)
            if spawn is None or self.mixed_off or self._closed or self.helper_mode:
                return   # (helper mode: the AMD GPU's engine is the whole model and takes every request itself)
            keep = (self._rids, self._routes, self._routes_lock)   # (as restart(): the request numbers go on)
            try:
                self._use(alone, spawn)
            finally:
                self._rids, self._routes, self._routes_lock = keep

        def _use(self, alone, spawn):
            if alone and self.mixed_on:
                print(f"[maya] two GPUs: this request {alone} - it runs on the AMD GPU alone (loading it, a minute or "
                      "so); the next request without it runs on both again", flush=True)
                self._end_engine()
                self._stop_part()
                self.ended = False
                self.mixed_on = False
                self.alone_for = alone
                base.__init__(self, *spawn)
            elif not alone and getattr(self, "alone_for", None) and not self.mixed_on:
                print("[maya] two GPUs: back on both GPUs (loading them, a minute or so)", flush=True)
                self._end_engine()
                self.ended = False
                self.alone_for = None
                try:
                    self._start_mixed(spawn)
                    self.spawn = spawn   # (as at the first start: the HIP engine's command)
                except Unavailable as e:
                    self.spawn = spawn
                    p = getattr(self, "proc", None)
                    if p is not None and p.poll() is None:
                        p.kill()
                        p.wait(timeout=20)
                        wait_gpu_release(p.pid)
                    self._stop_part()
                    self._fall(str(e), e.again)
                    base.__init__(self, *spawn)

        def _end_engine(self):
            """The running engine ended (QUIT; killed if it does not end in time) and its GPU memory back, before the
            other layout starts - StrataEngine.stop is a request's STOP (its later definition), which leaves the engine
            running: the NVIDIA card then still held the front's memory when both GPUs were planned again."""
            p = getattr(self, "proc", None)
            if p is None:
                return
            try:
                if p.poll() is None:
                    p.stdin.write("QUIT\n")
                    p.stdin.flush()
                    p.wait(timeout=60)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                try:
                    p.kill()
                    p.wait(timeout=20)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self.ended = True
            wait_gpu_release(p.pid)

        def _watch_load(self, ready: threading.Event):
            """While the front loads (it waits for the part): a part that ends ends the front too, at once."""
            while not ready.wait(1.0):
                if self.part is not None and self.part.poll() is not None:
                    p = getattr(self, "proc", None)
                    if p is not None and p.poll() is None:
                        p.kill()
                    return

        def _part_alive(self) -> bool:
            return self.part is not None and self.part.poll() is None

        def _stop_part(self):
            p, self.part = self.part, None
            if p is None:
                return
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=20)
            wait_gpu_release(p.pid)

        def death_note(self) -> str:
            if not self.mixed_on or self.helper_mode:
                return base.death_note(self)
            side = "the NVIDIA card's engine" if self._part_alive() else "the AMD GPU's engine"
            return (f"Two GPUs (--mixed-gpus): {side} ended, so this request could not finish; the next request runs the "
                    f"model on the AMD GPU alone (logs: {self.log_path}, {getattr(self, 'part_log', '')}).")

        def alive(self) -> bool:
            # (helper mode: the AMD GPU's engine goes on alone, with every expert, when the card's engine ends)
            return base.alive(self) and (not self.mixed_on or self.helper_mode or self._part_alive())

        def restart(self):
            if self.mixed_on:
                if not self._closed and not (base.alive(self) and self._part_alive()):
                    who = "the NVIDIA card's engine" if self._part_alive() else "the AMD GPU's engine"
                    if self._part_alive() and getattr(self, "proc", None) is not None:
                        code = self.proc.poll()
                        who += f" ended (exit {code})" if code is not None else " ended"
                    else:
                        who += " ended"
                    self._fall(who)
                self._stop_part()
            self._closed = False
            base.restart(self)

        def close(self):
            self._closed = True
            base.close(self)
            self._stop_part()

    return MixedEngine
