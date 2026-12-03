#!/usr/bin/env python3
"""Run one or more HIP heads sharing one pool of CUDA expert workers."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT.parent / "project-maya"
PACK = ROOT.parent / "maya-data/deepseek-iq2_xxs"
MAX_HIP_HEADS = 8


def t10_indices():
    """Map PCI-ordered CUDA ordinals to the NVML indices used by the Monitor."""
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id,name", "--format=csv,noheader"],
        text=True, timeout=10,
    ).splitlines()
    devices = sorted((row.split(",", 2) for row in rows), key=lambda row: row[1].strip().lower())
    return {i: int(index) for i, (index, _, name) in enumerate(devices) if name.strip() == "Tesla T10"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--helpers", default="1,6", help="PCI-ordered T10 ordinals, 'auto' for all T10s, or empty for no helpers")
    p.add_argument("--hip-heads", help="comma-separated HIP ordinals; default selects the XTX on 116")
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--parallel", type=int, choices=(1, 2), default=1,
                   help="number of concurrent conversations on the HIP engine")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--dspark", choices=("on", "none"), default="none")
    p.add_argument("--vision", choices=("on", "off"), default="off", help="enable the HIP head's built-in vision encoder")
    p.add_argument("--decode-only", action="store_true", help="keep bulk prefill on the lead for A/B testing")
    p.add_argument("--prefill-wire", choices=("f32", "f16"), default="f32")
    p.add_argument("--prefill-chunk", type=int, choices=(512, 1024, 2048, 2560, 3072, 3584, 4096), default=1024)
    p.add_argument("--prefill-swap", type=int, choices=range(65), metavar="0..64", default=4,
                   help="maximum on-demand expert loads a helper accepts per layer chunk; 0 disables")
    p.add_argument("--pin-helper-outputs", action="store_true",
                   help="try pinning helper result pages in the HIP process for asynchronous DMA")
    p.add_argument("--profile-prefill", action="store_true", help="record lead GPU times by stage")
    p.add_argument("--prefill-layout", choices=("auto", "chunk-major"), default="auto")
    p.add_argument("--kv-dir", type=Path, help="persist the lead's KV slots here across clean restarts")
    p.add_argument("--state", type=Path, required=True)
    a = p.parse_args()
    try:
        ids = [int(x) for x in a.helpers.split(",")] if a.helpers and a.helpers != "auto" else []
        heads = [int(x) for x in a.hip_heads.split(",")] if a.hip_heads is not None else [0]
    except ValueError:
        p.error("GPU lists must contain comma-separated ordinals")
    detected = {}
    if a.helpers:
        try:
            detected = t10_indices()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            p.error(f"could not enumerate T10 helpers: {exc}")
        if a.helpers == "auto":
            ids = list(detected)
        if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(detected):
            p.error(f"each helper must be a distinct detected T10 ordinal; detected: {list(detected)}")
    if not 1 <= len(heads) <= MAX_HIP_HEADS or len(set(heads)) != len(heads) or min(heads) < 0:
        p.error(f"select up to {MAX_HIP_HEADS} distinct nonnegative HIP ordinals")
    if len(heads) > 1 and a.kv_dir is not None:
        p.error("use a fresh state without --kv-dir for the experimental multi-head layout")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((a.host, a.port))

    state = a.state.resolve()
    state.mkdir(parents=True, exist_ok=False)
    hip, cuda = (ROOT / f"build-{name}" / "maya-ds4" for name in ("hip", "cuda"))
    front_profile = state / "front-profile.bin"
    seed = ORIGINAL / "data/expert-profile-ds4.bin"
    shutil.copyfile(seed, front_profile)
    lib = "/usr/local/cuda-13.3/lib64:/usr/local/cuda-13.3/targets/x86_64-linux/lib"
    clean = dict(os.environ)
    for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
                "MAYA_API_KEY", "MAYA_MIXED_FRONT", "DS4_SPLIT", "DS4_RHELPER", "DS4_RHELPER_SERVE", "DS4_RHELPER_POOL",
                "DS4_RHELPER_SHARD", "DS4_RHELPER_POOL_PREFILL", "DS4_RHELPER_RESIDENCY", "DS4_RHELPER_POOL_F16",
                "DS4_RHELPER_POOL_SWAP", "DS4_RHELPER_POOL_PIN_OUT", "DS4_RHELPER_POOL_LEADS"):
        clean.pop(key, None)
    front_env = dict(ROCR_VISIBLE_DEVICES="GPU-02b51d3f1d81e016", DS4_BORROW="0", MAYA_DS4_SLOT_KEEP="0",
                     DS4_LANE_CAL=str(state / "front-lane.txt"), MAYA_DS4_LATE_FILE="none",
                     MAYA_DS4_LT_STORE=str(state / "front-lt.txt"))
    if a.hip_heads is not None:
        front_env.pop("ROCR_VISIBLE_DEVICES")
    kv_lock = None
    if a.kv_dir is not None:
        kv_dir = a.kv_dir.resolve()
        kv_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        kv_lock = (kv_dir / ".launcher.lock").open("a")
        try:
            fcntl.flock(kv_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f"KV directory already in use: {kv_dir}")
        front_env.update(MAYA_DS4_SLOT_KEEP="1", MAYA_DS4_SLOT_DIR=str(kv_dir))
        clean.update(MAYA_ENGINE_QUIT_S="90", MAYA_ENGINE_WRAP_S="10")
    common = ["--pack", str(PACK), "--threads", "on", "--tp", "1",
              "--mmap-experts", "on", "--no-expert-cache"]
    names = [f"/maya-pool-{uuid.uuid4().hex}-{idx}" for idx in ids]
    if names:
        front_env["DS4_RHELPER_POOL"] = ",".join(names)
        front_env["DS4_RHELPER_RESIDENCY"] = str(state / "lead-residency.bin")
        if not a.decode_only:
            front_env["DS4_RHELPER_POOL_PREFILL"] = "1"
            front_env["DS4_PROMPT_PICK"] = "length:64"
            front_env["DS4_CHUNK_MIN"] = "64"
            front_env["DS4_RHELPER_POOL_F16"] = str(int(a.prefill_wire == "f16"))
            front_env["DS4_RHELPER_POOL_SWAP"] = str(a.prefill_swap)
            front_env["DS4_RHELPER_POOL_PIN_OUT"] = str(int(a.pin_helper_outputs))
    if a.profile_prefill:
        front_env["DS4_PROF"] = "1"
        front_env["DS4_FLOW_STATS"] = "1"
    if a.prefill_layout == "chunk-major":
        front_env["DS4_LAYER_MAJOR"] = "0"
        front_env["DS4_FLOW_BUFFERED"] = str(a.context)
    cfg = dict(cwd=str(ROOT), backend="hip", gpu=heads, mixed_gpus=False, model_name="testmodel",
               installer={"family": "deepseek", "quant": "DeepSeek-V4.1-Flash-1017"},
               tokenizer=str(PACK / "tokenizer"), log=str(state / "engine.log"), host=a.host, port=a.port,
               lib_dirs=["/opt/rocm/core/lib"], exe=str(hip), parallel=a.parallel,
               sampling={"temperature": 1.0, "top_p": 0.95}, reasoning_effort=50, env=front_env,
               args=[*common, "--parallel", str(a.parallel), "--vision", a.vision,
                     "--expert-profile", str(front_profile), "--max-context", str(a.context),
                     "--dspark", a.dspark, "--prefill-chunk", str(a.prefill_chunk)])
    config = state / "runtime.json"

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    workers = []
    api = None
    try:
        for shard, (idx, name) in enumerate(zip(ids, names)):
            profile = state / f"worker-{idx}-profile.bin"
            shutil.copyfile(seed, profile)
            env = dict(clean, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(idx), LD_LIBRARY_PATH=lib,
                       DS4_RHELPER_SERVE=name, DS4_RHELPER_HOT="1", DS4_RHELPER_ONLY="1",
                       DS4_RHELPER_SHARD=f"{shard}/{len(ids)}/0", DS4_BORROW="0", DS4_WARM_CAP_GB="0",
                       DS4_RHELPER_RESIDENCY=front_env["DS4_RHELPER_RESIDENCY"],
                       DS4_RHELPER_POOL_LEADS=str(len(heads)),
                       DS4_RHELPER_POOL_SWAP=front_env.get("DS4_RHELPER_POOL_SWAP", "0"),
                       DS4_LANE_CAL="none", MAYA_DS4_LT_STORE="", MAYA_DS4_LATE_FILE="none",
                       MAYA_DS4_SLOT_KEEP="0")
            with (state / f"worker-{idx}.log").open("wb") as log:
                workers.append(subprocess.Popen(
                    [str(cuda), *common, "--parallel", "1", "--vision", "off", "--max-context", "4352", "--dspark", "none",
                     "--prefill-chunk", str(a.prefill_chunk), "--reserve-mib", "1024",
                     "--expert-profile", str(profile), "--serve"],
                    cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True))
        for worker in workers:
            if worker.poll() is not None:
                raise RuntimeError(f"helper exited during startup: see {state}")
        if workers:
            cfg["expert_pool_workers"] = {detected[idx]: worker.pid for idx, worker in zip(ids, workers)}
        config.write_text(json.dumps(cfg, indent=2) + "\n")
        api = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--engine", "maya",
                                 "--config", str(config), "--port", str(a.port), "--api-key", "", "--parent-pipe"],
                                cwd=ROOT, env=clean, stdin=subprocess.PIPE, start_new_session=True)
        return api.wait()
    finally:
        for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        if api is not None and api.stdin:
            # Tell Maya to send QUIT before touching the workers' processes.
            api.stdin.close()
            if kv_lock is not None:
                try:
                    api.wait(timeout=110)
                except subprocess.TimeoutExpired:
                    print("Maya did not finish its KV shutdown in time", file=sys.stderr)
        children = ([api] if api is not None else []) + workers
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        deadline = time.monotonic() + 5
        for child in children:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for name in names:
            (Path("/dev/shm") / name[1:]).unlink(missing_ok=True)
        if kv_lock is not None:
            kv_lock.close()


if __name__ == "__main__":
    sys.exit(main())
