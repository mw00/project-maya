#!/usr/bin/env python3
"""End-to-end unit & parity test for NemoChonk vision (mmproj, CPU + GPU tower, token splice, GENI, MTP with images)."""
from __future__ import annotations

import argparse
import math
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "qwen4"))
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
import make_tiny_gguf  # noqa: E402
from q4gguf import GGUFWriter, UINT32, INT32, FLOAT32, BOOL, STRING  # noqa: E402
from serve import nemochonk_vision as NV  # noqa: E402

GGML_TYPE_BF16 = 30
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def f32_to_bf16_bytes(arr: np.ndarray) -> tuple[bytes, np.ndarray]:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u = u + np.uint32(0x7FFF) + lsb
    b16 = (u >> 16).astype("<u2")
    rt = (b16.astype(np.uint32) << 16).view(np.float32)
    return b16.tobytes(), rt


def write_tiny_mmproj(path: pathlib.Path, n_out: int, seed: int = 7, pixtral: bool = False) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_layer = 2
    n_embd = 64
    n_ff = 128
    n_head = 4
    patch = 4
    merge = 2
    max_sz = 64

    w = GGUFWriter()
    w.add_string("general.architecture", "clip")
    w.add_string("general.type", "mmproj")
    w.add_bool("clip.has_vision_encoder", True)
    w.add_string("clip.projector_type", "pixtral" if pixtral else "nemochonk")
    w.add_uint32("clip.vision.embedding_length", n_embd)
    w.add_uint32("clip.vision.feed_forward_length", n_ff)
    w.add_uint32("clip.vision.block_count", n_layer)
    w.add_uint32("clip.vision.attention.head_count", n_head)
    w.add_uint32("clip.vision.patch_size", patch)
    w.add_uint32("clip.vision.image_size", max_sz)
    w.add_uint32("clip.vision.spatial_merge_size", merge)
    w.add_uint32("clip.vision.projection_dim", n_out)
    if pixtral:
        w.add_float32("clip.rope.freq_base", 10000.0)
    else:
        w.add_float32("clip.vision.rope.freq_base", 10000.0)
    w.add_uint32("nemochonk.vision_encoder.max_image_size", max_sz)
    w.add_bool("nemochonk.vision_encoder.add_pre_mm_projector_layer_norm", True)
    w.add_bool("nemochonk.vision_encoder.adapter_bias", False)
    w.add_bool("nemochonk.vision_encoder.projector_gelu_tanh_approximate", True)
    w.add_int32("nemochonk.vision_encoder.image_token_id", 10)
    w.add_int32("nemochonk.vision_encoder.image_break_token_id", 12)
    w.add_int32("nemochonk.vision_encoder.image_end_token_id", 13)

    tensors: dict[str, np.ndarray] = {}

    def output_name(name: str) -> str:
        if not pixtral:
            return name
        fixed = {
            "vision_encoder.patch_conv.weight": "v.patch_embd.weight",
            "vision_encoder.ln_pre.weight": "v.pre_ln.weight",
            "pre_mm_projector_norm.weight": "mm.input_norm.weight",
            "patch_merger.merging_layer.weight": "mm.patch_merger.weight",
            "vision_language_adapter.w_in.weight": "mm.1.weight",
            "vision_language_adapter.w_out.weight": "mm.2.weight",
        }
        if name in fixed:
            return fixed[name]
        prefix = "vision_encoder.transformer.layers."
        if name.startswith(prefix):
            i, leaf = name[len(prefix):].split(".", 1)
            layer_names = {
                "attention_norm.weight": "ln1.weight",
                "attention.wq.weight": "attn_q.weight",
                "attention.wk.weight": "attn_k.weight",
                "attention.wv.weight": "attn_v.weight",
                "attention.wo.weight": "attn_out.weight",
                "ffn_norm.weight": "ln2.weight",
                "feed_forward.w1.weight": "ffn_gate.weight",
                "feed_forward.w2.weight": "ffn_down.weight",
                "feed_forward.w3.weight": "ffn_up.weight",
            }
            return f"v.blk.{i}.{layer_names[leaf]}"
        raise ValueError(name)

    def add_mat(name: str, shape_pt: tuple[int, ...], scale: float = 0.08):
        arr = (rng.standard_normal(shape_pt) * scale).astype(np.float32)
        raw, rt = f32_to_bf16_bytes(arr)
        tensors[name] = rt
        ggml_dims = tuple(reversed(shape_pt))
        if pixtral and name in ("vision_encoder.patch_conv.weight", "patch_merger.merging_layer.weight"):
            w.add_tensor(output_name(name), rt.astype("<f4").tobytes(), ggml_type="F32", ne=ggml_dims)
        else:
            w.add_tensor(output_name(name), raw, ggml_type="BF16", ne=ggml_dims)

    def add_norm(name: str, dim: int):
        arr = (1.0 + rng.standard_normal((dim,)) * 0.1).astype(np.float32)
        raw, rt = f32_to_bf16_bytes(arr)
        tensors[name] = rt
        if pixtral:
            w.add_tensor(output_name(name), rt.astype("<f4").tobytes(), ggml_type="F32", ne=(dim,))
        else:
            w.add_tensor(name, raw, ggml_type="BF16", ne=(dim,))

    add_mat("vision_encoder.patch_conv.weight", (n_embd, 3, patch, patch), 0.1)
    add_norm("vision_encoder.ln_pre.weight", n_embd)
    for i in range(n_layer):
        p = f"vision_encoder.transformer.layers.{i}."
        add_norm(p + "attention_norm.weight", n_embd)
        for nm in ("wq", "wk", "wv", "wo"):
            add_mat(p + f"attention.{nm}.weight", (n_embd, n_embd), 0.08)
        add_norm(p + "ffn_norm.weight", n_embd)
        add_mat(p + "feed_forward.w1.weight", (n_ff, n_embd), 0.08)
        add_mat(p + "feed_forward.w2.weight", (n_embd, n_ff), 0.08)
        add_mat(p + "feed_forward.w3.weight", (n_ff, n_embd), 0.08)
    add_norm("pre_mm_projector_norm.weight", n_embd)
    add_mat("patch_merger.merging_layer.weight", (n_embd, n_embd * merge * merge), 0.06)
    add_mat("vision_language_adapter.w_in.weight", (n_out, n_embd), 0.08)
    add_mat("vision_language_adapter.w_out.weight", (n_out, n_out), 0.08)

    w.write(path)
    return tensors


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(ms.astype(np.float32) + eps)) * w


def ref_pixtral(tensors: dict[str, np.ndarray], rgb_u8: np.ndarray) -> np.ndarray:
    h, w, _ = rgb_u8.shape
    ps, m, n_head = 4, 2, 4
    ph, pw = h // ps, w // ps
    n = ph * pw
    d = 64
    hd = d // n_head

    chw = ((rgb_u8.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
    patches = chw.reshape(3, ph, ps, pw, ps).transpose(1, 3, 0, 2, 4).reshape(n, 3 * ps * ps)
    x = patches @ tensors["vision_encoder.patch_conv.weight"].reshape(d, -1).T
    x = rms_norm(x, tensors["vision_encoder.ln_pre.weight"])

    freqs = 1.0 / (10000.0 ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    fh = np.outer(np.arange(ph, dtype=np.float64), freqs[0::2])
    fw = np.outer(np.arange(pw, dtype=np.float64), freqs[1::2])
    ang = np.concatenate([
        np.broadcast_to(fh[:, None, :], (ph, pw, hd // 4)),
        np.broadcast_to(fw[None, :, :], (ph, pw, hd // 4)),
    ], axis=-1).reshape(n, hd // 2)
    cs = np.cos(ang).astype(np.float32)[:, None, :]
    sn = np.sin(ang).astype(np.float32)[:, None, :]

    def rope(t: np.ndarray) -> np.ndarray:
        t = t.reshape(n, n_head, hd // 2, 2)
        x0, x1 = t[..., 0], t[..., 1]
        return np.stack([x0 * cs - x1 * sn, x0 * sn + x1 * cs], axis=-1).reshape(n, n_head, hd)

    scale = 1.0 / math.sqrt(hd)
    for i in range(2):
        p = f"vision_encoder.transformer.layers.{i}."
        hn = rms_norm(x, tensors[p + "attention_norm.weight"])
        q = rope(hn @ tensors[p + "attention.wq.weight"].T)
        k = rope(hn @ tensors[p + "attention.wk.weight"].T)
        v = (hn @ tensors[p + "attention.wv.weight"].T).reshape(n, n_head, hd)
        att = np.zeros_like(q)
        for hi in range(n_head):
            sc = (q[:, hi, :] @ k[:, hi, :].T) * scale
            sc = sc - np.max(sc, axis=-1, keepdims=True)
            pr = np.exp(sc)
            pr /= np.sum(pr, axis=-1, keepdims=True)
            att[:, hi, :] = pr @ v[:, hi, :]
        x = x + att.reshape(n, d) @ tensors[p + "attention.wo.weight"].T

        hn = rms_norm(x, tensors[p + "ffn_norm.weight"])
        g = hn @ tensors[p + "feed_forward.w1.weight"].T
        u = hn @ tensors[p + "feed_forward.w3.weight"].T
        act = (g / (1.0 + np.exp(-g))) * u
        x = x + act @ tensors[p + "feed_forward.w2.weight"].T

    x = rms_norm(x, tensors["pre_mm_projector_norm.weight"])
    ny, nx = ph // m, pw // m
    merged = x.reshape(ny, m, nx, m, d).transpose(0, 2, 4, 1, 3).reshape(ny * nx, d * m * m)
    x = merged @ tensors["patch_merger.merging_layer.weight"].T
    mid = x @ tensors["vision_language_adapter.w_in.weight"].T
    mid = 0.5 * mid * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (mid + 0.044715 * mid ** 3)))
    return mid @ tensors["vision_language_adapter.w_out.weight"].T


def write_mmi1(path: pathlib.Path, pics: list[tuple[int, np.ndarray]]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<4si", b"MMI1", len(pics)))
        for start, rgb in pics:
            h, w, _ = rgb.shape
            f.write(struct.pack("<qii", start, w, h))
            f.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())


def run_serve_geni(engine: str, gguf: pathlib.Path, mmproj: pathlib.Path, backend: str,
                   drafting: str, prompt_ids: list[int], mmi1: pathlib.Path, spec_flags: str) -> tuple[list[int], str]:
    cmd = [engine, "--serve", "--model", str(gguf), "--mmproj", str(mmproj), "--backend", backend,
           "--kv", "f32", "--max-context", "128", "--drafting", drafting, "--spec-min-p", "0"]
    if backend in ("cuda", "hip", "sycl"):
        cmd += ["--gpus", "0"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert p.stdin is not None and p.stdout is not None
    info_line = ""
    while True:
        line = p.stdout.readline()
        if not line:
            err = p.stderr.read() if p.stderr else ""
            raise RuntimeError(f"engine exited before READY: {err}")
        if line.startswith("INFO "):
            info_line = line.strip()
        if line.startswith("READY "):
            ids_s = ",".join(str(x) for x in prompt_ids)
            p.stdin.write(f"GENI 8 temperature=0 {spec_flags} {mmi1} {ids_s}\n")
            p.stdin.flush()
            break
    toks = []
    while True:
        line = p.stdout.readline()
        if not line:
            err = p.stderr.read() if p.stderr else ""
            raise RuntimeError(f"engine exited before DONE: {err}")
        if line.startswith("T "):
            toks.append(int(line.split()[1]))
        elif line.startswith("ERR ") or line.startswith("REFUSED "):
            raise RuntimeError(f"engine error: {line.strip()}")
        elif line.startswith("DONE "):
            break
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=30)
    return toks, info_line


def run_serve_geni_multi(engine: str, gguf: pathlib.Path, mmproj: pathlib.Path, backend: str,
                         turns: list[tuple[str, list[int], pathlib.Path | None, str]],
                         extra_env: dict[str, str] | None = None) -> list[tuple[list[int], int, str]]:
    cmd = [engine, "--serve", "--model", str(gguf), "--mmproj", str(mmproj), "--backend", backend,
           "--kv", "f32", "--max-context", "256", "--drafting", "off", "--spec-min-p", "0",
           "--prompt-cache", "16"]
    if backend in ("cuda", "hip", "sycl"):
        cmd += ["--gpus", "0"]
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    assert p.stdin is not None and p.stdout is not None
    while True:
        line = p.stdout.readline()
        if not line:
            err = p.stderr.read() if p.stderr else ""
            raise RuntimeError(f"engine exited before READY: {err}")
        if line.startswith("READY "):
            break
    results: list[tuple[list[int], int, str, int]] = []
    for kind, prompt_ids, mmi1, flags in turns:
        ids_s = ",".join(str(x) for x in prompt_ids)
        if kind == "GENI":
            assert mmi1 is not None
            p.stdin.write(f"GENI 8 temperature=0 {flags} {mmi1} {ids_s}\n")
        else:
            p.stdin.write(f"GEN 8 temperature=0 {flags} {ids_s}\n")
        p.stdin.flush()
        toks: list[int] = []
        reused = 0
        finish = ""
        vis_reads = 0
        while True:
            line = p.stdout.readline()
            if not line:
                err = p.stderr.read() if p.stderr else ""
                raise RuntimeError(f"engine exited before DONE: {err}")
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
            elif line.startswith("NOTE the vision tower reads a picture"):
                vis_reads += 1
            elif line.startswith("ERR ") or line.startswith("REFUSED "):
                raise RuntimeError(f"engine error: {line.strip()}")
            elif line.startswith("DONE "):
                f = line.split()
                finish = f[5]
                reused = int(f[8])
                break
        results.append((toks, reused, finish, vis_reads))
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=30)
    return results


def test_stop_during_vision(engine: str, gguf: pathlib.Path, mmproj: pathlib.Path, backend: str,
                            prompt_ids: list[int], mmi1: pathlib.Path) -> None:
    cmd = [engine, "--serve", "--model", str(gguf), "--mmproj", str(mmproj), "--backend", backend,
           "--kv", "f32", "--max-context", "256", "--drafting", "off", "--spec-min-p", "0"]
    if backend in ("cuda", "hip", "sycl"):
        cmd += ["--gpus", "0"]
    env = dict(os.environ)
    env["MAYA_NC_VISION_CPU"] = "1"
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    assert p.stdin is not None and p.stdout is not None
    while True:
        line = p.stdout.readline()
        if not line:
            err = p.stderr.read() if p.stderr else ""
            raise RuntimeError(f"engine exited before READY: {err}")
        if line.startswith("READY "):
            break
    ids_s = ",".join(str(x) for x in prompt_ids)
    # Send GENI immediately followed by STOP; engine must cancel cleanly without ERR and serve the next request.
    t0 = time.monotonic()
    p.stdin.write(f"GENI 8 temperature=0 {mmi1} {ids_s}\nSTOP\n")
    p.stdin.flush()
    saw_done = False
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited before cancelled DONE")
        if line.startswith("ERR ") or line.startswith("REFUSED "):
            raise RuntimeError(f"unexpected error on vision cancel: {line.strip()}")
        if line.startswith("DONE "):
            saw_done = True
            assert line.split()[5] == "cancel", line
            break
    elapsed = time.monotonic() - t0
    assert saw_done and elapsed < 10.0, (saw_done, elapsed)
    # Next request on the same server must succeed cleanly (FIFO not wedged)
    p.stdin.write(f"GENI 4 temperature=0 {mmi1} {ids_s}\n")
    p.stdin.flush()
    toks = []
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited before follow-up DONE")
        if line.startswith("T "):
            toks.append(int(line.split()[1]))
        elif line.startswith("ERR ") or line.startswith("REFUSED "):
            raise RuntimeError(f"follow-up failed after vision cancel: {line.strip()}")
        elif line.startswith("DONE "):
            break
    assert len(toks) == 4, toks
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=30)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--backend", default="all", help="all, cpu, cuda, hip, sycl")
    a = ap.parse_args()

    avail = subprocess.check_output([a.engine, "--backends"], text=True).split()
    backends = [b for b in ("cpu", "cuda", "hip", "sycl") if b in avail] if a.backend == "all" else [a.backend]

    with tempfile.TemporaryDirectory(prefix="nc-vis-test-", ignore_cleanup_errors=True) as td:
        d = pathlib.Path(td)
        gguf = d / "tiny.gguf"
        make_tiny_gguf.write_tiny_gguf(gguf, seed=0, mtp=True)
        # Inspect tiny text model n_embd from --info
        info_txt = subprocess.check_output([a.engine, "--info", "--model", str(gguf)], text=True)
        import re
        m = re.search(r"hidden\s+(\d+)", info_txt)
        assert m, info_txt
        n_embd_text = int(m.group(1))

        mmproj = d / "mmproj-tiny.gguf"
        tensors = write_tiny_mmproj(mmproj, n_out=n_embd_text)
        mmproj_pixtral = d / "mmproj-pixtral-tiny.gguf"
        write_tiny_mmproj(mmproj_pixtral, n_out=n_embd_text, pixtral=True)

        rng = np.random.default_rng(42)
        rgb1 = rng.integers(0, 256, size=(16, 24, 3), dtype=np.uint8)  # 2x3 merged tokens
        rgb2 = rng.integers(0, 256, size=(8, 16, 3), dtype=np.uint8)   # 1x2 merged tokens
        ref1 = ref_pixtral(tensors, rgb1)
        mmi1_single = d / "pic1.mmi1"
        write_mmi1(mmi1_single, [(2, rgb1)])

        # Build prompt with 1 image (start=2, nx=3, ny=2 -> 2*(3+1)=8 tokens) and 2 images
        span1 = [10, 10, 10, 12, 10, 10, 10, 13]
        span2 = [10, 10, 13]
        prompt1 = [1, 3] + span1 + [5, 6, 4]
        prompt2 = [1, 3] + span1 + [7] + span2 + [4]
        mmi1_two = d / "pics2.mmi1"
        write_mmi1(mmi1_two, [(2, rgb1), (2 + len(span1) + 1, rgb2)])

        cpu_logits = None
        cpu_toks = None
        for be in backends:
            # 1. Standalone vision encode parity vs NumPy reference, in both GGUF layouts
            for mp, layout in ((mmproj, "nemochonk"), (mmproj_pixtral, "pixtral")):
                emb_bin = d / f"emb_{be}_{layout}.bin"
                cmd = [a.engine, "--mmproj", str(mp), "--backend", be, "--encode-image", str(mmi1_single),
                       "--dump-embd", str(emb_bin)]
                if be != "cpu":
                    cmd += ["--gpus", "0"]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                raw = emb_bin.read_bytes()
                nr, ne = struct.unpack("<II", raw[:8])
                got = np.frombuffer(raw[8:], dtype="<f4").reshape(nr, ne)
                assert got.shape == ref1.shape, (got.shape, ref1.shape)
                max_abs = float(np.max(np.abs(got - ref1)))
                cos = float(np.min(np.sum(got * ref1, axis=-1) / (np.linalg.norm(got, axis=-1) * np.linalg.norm(ref1, axis=-1))))
                print(f"[{be}/{layout}] vision encode vs ref: shape={got.shape} max_abs={max_abs:.2e} min_cos={cos:.6f}")
                assert cos > 0.9995 and max_abs < (1e-4 if be == "cpu" else 5e-3), (be, layout, max_abs, cos)

            # 2. One-shot --mmi1 logits parity
            lg_bin = d / f"lg_{be}.bin"
            cmd = [a.engine, "--model", str(gguf), "--mmproj", str(mmproj), "--backend", be, "--kv", "f32",
                   "--ids", ",".join(str(x) for x in prompt1), "--mmi1", str(mmi1_single),
                   "-n", "0", "--dump-logits", str(lg_bin), "--max-context", "128"]
            if be != "cpu":
                cmd += ["--gpus", "0"]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            b = lg_bin.read_bytes()
            nv, _ = struct.unpack("<II", b[:8])
            lg = np.frombuffer(b[8:], dtype="<f4").reshape(nv)
            if cpu_logits is None:
                cpu_logits = lg
            else:
                ldiff = float(np.max(np.abs(lg - cpu_logits)))
                print(f"[{be}] multimodal trunk logits vs cpu: max_abs={ldiff:.2e} argmax={int(lg.argmax())} (cpu={int(cpu_logits.argmax())})")
                assert int(lg.argmax()) == int(cpu_logits.argmax()) and ldiff < 2e-3

            # 3. --serve GENI + MTP ON == MTP OFF (single image + multi-image!)
            toks_off, info_line = run_serve_geni(a.engine, gguf, mmproj, be, "off", prompt1, mmi1_single, "spec=1")
            assert "vision=nemochonk" in info_line and "image_break=12" in info_line and "image_end=13" in info_line, info_line
            toks_mtp, _ = run_serve_geni(a.engine, gguf, mmproj, be, "mtp", prompt1, mmi1_single, "spec=4 spec_mtp=1")
            print(f"[{be}] GENI single-img MTP off={toks_off} mtp={toks_mtp}")
            assert toks_off == toks_mtp and len(toks_off) == 8, (be, toks_off, toks_mtp)
            if cpu_toks is None:
                cpu_toks = toks_off
            else:
                assert toks_off == cpu_toks, (be, toks_off, cpu_toks)

            # 4. Multi-image GENI + MTP ON == MTP OFF
            toks2_off, _ = run_serve_geni(a.engine, gguf, mmproj, be, "off", prompt2, mmi1_two, "spec=1")
            toks2_mtp, _ = run_serve_geni(a.engine, gguf, mmproj, be, "mtp", prompt2, mmi1_two, "spec=4 spec_mtp=1")
            print(f"[{be}] GENI two-img    MTP off={toks2_off} mtp={toks2_mtp}")
            assert toks2_off == toks2_mtp and len(toks2_off) == 8, (be, toks2_off, toks2_mtp)

            # 5. Issue #1915 Part B: per-picture prefix cache reuse (append, replace middle, remove, text-only)
            #    must be 100% bit-exact vs cold=1!
            rgb1_alt = rng.integers(0, 256, size=(16, 24, 3), dtype=np.uint8)
            rgb3 = rng.integers(0, 256, size=(8, 16, 3), dtype=np.uint8)
            # Long-enough prefix with marks so restore points sit right at picture starts
            p_base = [1, 3, 5, 6] + span1 + [7, 8, 9]                    # pic1 at 4, len 15
            pic1_at = 4
            pic2_at = len(p_base) + 2                                    # 17
            p_add2 = p_base + [14, 15] + span2 + [16, 17]                # pic1@4, pic2@17, len 22
            pic3_at = len(p_add2) + 2                                    # 24
            p_add3 = p_add2 + [18, 19] + span2 + [20, 21]                # pic1@4, pic2@17, pic3@24, len 29
            p_text_only = [1, 3, 5, 6, 22, 23, 24, 25]                   # shares 0..3 before pic1@4

            m_p1 = d / "pfx1.mmi1"
            m_p2 = d / "pfx2.mmi1"
            m_p3 = d / "pfx3.mmi1"
            m_p2_alt = d / "pfx2_alt.mmi1"
            write_mmi1(m_p1, [(pic1_at, rgb1)])
            write_mmi1(m_p2, [(pic1_at, rgb1), (pic2_at, rgb2)])
            write_mmi1(m_p3, [(pic1_at, rgb1), (pic2_at, rgb2), (pic3_at, rgb3)])
            write_mmi1(m_p2_alt, [(pic1_at, rgb1_alt), (pic2_at, rgb2)])

            # Cold reference answers
            cold_res = run_serve_geni_multi(a.engine, gguf, mmproj, be, [
                ("GENI", p_add2, m_p2, "cold=1"),
                ("GENI", p_add3, m_p3, "cold=1"),
                ("GENI", p_add2, m_p2_alt, "cold=1"),
                ("GENI", p_base + [26], m_p1, "cold=1"),
                ("GEN",  p_text_only, None, "cold=1"),
            ])
            # Warm multi-turn sequence exercising append -> append -> replace middle -> remove -> text-only
            warm_res = run_serve_geni_multi(a.engine, gguf, mmproj, be, [
                ("GENI", p_base, m_p1, f"marks={pic1_at}"),
                ("GENI", p_add2, m_p2, f"marks={pic1_at},{pic2_at}"),
                ("GENI", p_add3, m_p3, f"marks={pic1_at},{pic2_at},{pic3_at}"),
                ("GENI", p_add2, m_p2_alt, f"marks={pic1_at},{pic2_at}"),
                ("GENI", p_base + [26], m_p1, f"marks={pic1_at}"),
                ("GEN",  p_text_only, None, ""),
            ])
            # Append pic2 after pic1: Turn 0 generated tokens past p_base, so convo restores its (len-1) checkpoint
            assert warm_res[1][1] == len(p_base) - 1, (be, "append pic2 reused", warm_res[1][1], len(p_base) - 1)
            assert warm_res[1][0] == cold_res[0][0], (be, "append pic2 parity", warm_res[1][0], cold_res[0][0])
            # Append pic3 after pic1+pic2: must reuse len(p_add2) - 1 tokens (entire prior 2-pic prompt!)
            assert warm_res[2][1] == len(p_add2) - 1, (be, "append pic3 reused", warm_res[2][1], len(p_add2) - 1)
            assert warm_res[2][0] == cold_res[1][0], (be, "append pic3 parity", warm_res[2][0], cold_res[1][0])
            # Replace pic1 at pos 4: reuse must stop <= pic1_at (4) and match cold bit-exact
            assert warm_res[3][1] <= pic1_at, (be, "replace pic1 reused", warm_res[3][1], pic1_at)
            assert warm_res[3][0] == cold_res[2][0], (be, "replace pic1 parity", warm_res[3][0], cold_res[2][0])
            # Remove pic2 (and restore pic1 original): reuse must stop <= pic1_at and match cold
            assert warm_res[4][1] <= pic1_at, (be, "remove pic2 reused", warm_res[4][1], pic1_at)
            assert warm_res[4][0] == cold_res[3][0], (be, "remove pic2 parity", warm_res[4][0], cold_res[3][0])
            # Text-only after picture: reuse stops at pic1_at (4) and matches cold
            assert warm_res[5][1] == pic1_at, (be, "text-only after pic reused", warm_res[5][1], pic1_at)
            assert warm_res[5][0] == cold_res[4][0], (be, "text-only parity", warm_res[5][0], cold_res[4][0])
            print(f"[{be}] picture prefix reuse PASS (reused: add2={warm_res[1][1]}, add3={warm_res[2][1]}, "
                  f"replace={warm_res[3][1]}, text={warm_res[5][1]})")

            # 6. Issue #2215: pictures wholly covered by reused KV skip vision encoding even with cache disabled
            nocache_res = run_serve_geni_multi(a.engine, gguf, mmproj, be, [
                ("GENI", p_base, m_p1, f"marks={pic1_at}"),
                ("GENI", p_add2, m_p2, f"marks={pic1_at},{pic2_at}"),
                ("GENI", p_add3, m_p3, f"marks={pic1_at},{pic2_at},{pic3_at}"),
                ("GENI", p_add3 + [27], m_p3, f"marks={pic1_at},{pic2_at},{pic3_at}"),
            ], extra_env={"MAYA_NC_VISION_CACHE_MIB": "0"})
            assert nocache_res[0][3] == 1, (be, "turn 0 encodes pic1", nocache_res[0])
            assert nocache_res[1][3] == 1, (be, "turn 1 skips reused pic1, encodes only pic2", nocache_res[1])
            assert nocache_res[2][3] == 1, (be, "turn 2 skips reused pic1+pic2, encodes only pic3", nocache_res[2])
            assert nocache_res[3][3] == 0, (be, "turn 3 skips all 3 reused pictures", nocache_res[3])
            assert nocache_res[1][0] == cold_res[0][0], (be, "nocache turn 1 parity", nocache_res[1][0], cold_res[0][0])
            assert nocache_res[2][0] == cold_res[1][0], (be, "nocache turn 2 parity", nocache_res[2][0], cold_res[1][0])
            print(f"[{be}] reused-prefix picture encode skip PASS (reads={[r[3] for r in nocache_res]})")

            # 7. Issue #1915 Part A: STOP cancel during vision + MAYA_NC_VISION_CPU=1 fallback parity
            test_stop_during_vision(a.engine, gguf, mmproj, be, p_base, m_p1)
            vcpu_res = run_serve_geni_multi(a.engine, gguf, mmproj, be,
                                            [("GENI", p_add2, m_p2, "cold=1")],
                                            extra_env={"MAYA_NC_VISION_CPU": "1"})
            assert vcpu_res[0][0] == cold_res[0][0], (be, "MAYA_NC_VISION_CPU=1 parity", vcpu_res[0][0], cold_res[0][0])
            print(f"[{be}] vision STOP cancel + MAYA_NC_VISION_CPU=1 parity PASS")

    print("ALL VISION TESTS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
