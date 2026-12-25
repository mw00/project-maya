#!/usr/bin/env python3
"""Compare standalone CPU and opt-in GPU encoding with the same projector and RGB input.

Example: python3 tools/qwen4/vision/bench_encode_image.py --engine build-hip/maya-qwen4moe \
    --mmproj /path/to/mmproj.gguf --image /path/to/image.rgb --size 544x472 \
    --output-dir /path/outside/repo --vram-device /sys/class/drm/card1/device
"""

import argparse
import array
import hashlib
import itertools
import json
import math
import re
import subprocess
import time
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--mmproj", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True, help="Raw 8-bit RGB")
    p.add_argument("--size", required=True, help="Raw RGB image dimensions, WxH")
    p.add_argument("--output-dir", type=Path, required=True, help="Outside the source tree")
    p.add_argument("--vram-device", type=Path, required=True,
                   help="AMDGPU /sys/class/drm/cardN/device for VRAM samples")
    p.add_argument("--keep-free-mib", type=int, default=2048)
    p.add_argument("--pairs", type=int, default=2, help="Alternating off/on and on/off pairs")
    p.add_argument("--timeout", type=float, default=120)
    a = p.parse_args()
    if a.keep_free_mib < 2048 or a.pairs < 1:
        p.error("keep-free-mib must be >=2048 and pairs must be positive")
    width, height = (int(s) for s in a.size.lower().split("x"))
    if width <= 0 or height <= 0 or a.image.stat().st_size != width * height * 3:
        p.error("image must contain exactly WxH 8-bit RGB pixels")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    total_file = a.vram_device / "mem_info_vram_total"
    used_file = a.vram_device / "mem_info_vram_used"
    total = int(total_file.read_text())
    provenance = {"engine_sha256": sha256(a.engine), "projector_sha256": sha256(a.mmproj),
                  "image_sha256": sha256(a.image), "image_size": a.size, "pairs": a.pairs,
                  "keep_free_mib": a.keep_free_mib, "reserve_gb": math.ceil(a.keep_free_mib / 1024),
                  "sample_interval_s": 0.02}
    records = []
    result = None
    sequence = [mode for i in range(a.pairs) for mode in (("off", "on") if i % 2 == 0 else ("on", "off"))]
    try:
        for i, mode in enumerate(sequence):
            target = a.output_dir / f"rows-{mode}-{i}.bin"
            command = [str(a.engine.resolve()), "--mmproj", str(a.mmproj.resolve()),
                       "--encode-image", str(a.image.resolve()), "--size", a.size,
                       "--dump-image", str(target), "--vision-gpu", mode,
                       "--reserve-gb", str(math.ceil(a.keep_free_mib / 1024))]
            log_path = a.output_dir / f"run-{mode}-{i}.log"
            with log_path.open("w+") as log:
                proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                start = time.monotonic()
                try:
                    free_min = total - int(used_file.read_text())
                    while proc.poll() is None:
                        free_min = min(free_min, total - int(used_file.read_text()))
                        if free_min < a.keep_free_mib * 1048576:
                            raise RuntimeError(f"VRAM headroom below {a.keep_free_mib} MiB in {mode} run")
                        if time.monotonic() - start > a.timeout:
                            raise TimeoutError(f"{mode} run exceeded {a.timeout}s")
                        time.sleep(0.02)
                    free_min = min(free_min, total - int(used_file.read_text()))
                finally:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                log.seek(0)
                output = log.read()
            if free_min < a.keep_free_mib * 1048576:
                raise RuntimeError(f"VRAM headroom below {a.keep_free_mib} MiB in {mode} run")
            match = re.search(r"(\d+) rows of (\d+) in ([\d.]+) ms \(([\d.]+) ms warm\)", output)
            device = re.search(r"the blocks ran on ([^\n(]+?)(?: \([^\n]*\))?(?:\n|$)", output)
            rec = {"mode": mode, "exit": proc.returncode, "wall_s": round(time.monotonic() - start, 4),
                   "engine_ms": float(match.group(3)) if match else None,
                   "warm_ms": float(match.group(4)) if match else None,
                   "rows": int(match.group(1)) if match else None,
                   "width": int(match.group(2)) if match else None,
                   "device": device.group(1).strip() if device else None,
                   "min_free_vram_mib_sampled": round(free_min / 1048576, 1),
                   "sha256": sha256(target) if target.exists() else None}
            records.append(rec)
            print(json.dumps(rec), flush=True)
            if proc.returncode or not match or not device or (mode == "off") != (rec["device"] == "cpu"):
                raise RuntimeError(f"unexpected {mode} run; engine output: {output}")
        x = array.array("f"); x.frombytes((a.output_dir / "rows-off-0.bin").read_bytes())
        first_on = sequence.index("on")
        y = array.array("f"); y.frombytes((a.output_dir / f"rows-on-{first_on}.bin").read_bytes())
        if len(x) != len(y) or not x or not all(math.isfinite(z) for z in itertools.chain(x, y)):
            raise RuntimeError("output shape mismatch or non-finite rows")
        diff = math.sqrt(sum((i-j)**2 for i, j in zip(x, y)))
        ref = math.sqrt(sum(i*i for i in x))
        if not ref or len(x) != records[0]["rows"] * records[0]["width"]:
            raise RuntimeError("zero CPU reference or inconsistent output dimensions")
        result = {"provenance": provenance, "runs": records, "elements": len(x),
                  "max_abs_delta": max(abs(i-j) for i,j in zip(x,y)), "relative_l2_delta": diff / ref,
                  "cpu_engine_ms": [r["engine_ms"] for r in records if r["mode"] == "off"],
                  "gpu_engine_ms": [r["engine_ms"] for r in records if r["mode"] == "on"]}
        print(json.dumps({"comparison": {k: v for k, v in result.items() if k != "runs"}}))
    finally:
        (a.output_dir / "summary.json").write_text(json.dumps(result or {"provenance": provenance, "runs": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
