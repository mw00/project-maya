#!/usr/bin/env python3
"""Parity test of maya-nemochonk on a tiny NemoChonk model with EXL3 routed experts (src/nemochonk/nc_exl3.h).

Builds a tiny checkpoint in the layout of an exllamav3 quantisation of a Mistral 5 release (every routed expert and
every 128-multiple dense matrix an EXL3 set of random trellis bits: any bit string is a valid encoding), packs it
with tools/nemochonk/pack_exl3.py, and compares the engine's logits on every backend with
tests/nemochonk/ref_nemochonk.py run on the same weights decoded to floats:

  1) --dense f32: the engine must match the reference (the EXL3 experts are the only quantised part);
  2) --dense q8_0: the dense matrices are re-quantised, so only the argmax and a loose bound are checked;
  3) a longer prompt and greedy generation, CPU against every GPU backend (the grouped and the per-token paths);
  4) --dense exl3: the dense EXL3 matrices stay EXL3 blobs. With MAYA_NC_DENSE_EXL3=1 the engine runs them as they
     are and must match the reference on the same weights (the float matrices the pack still stores as Q8_0 are
     rounded the same way for it); with the default it decodes them to Q8_0 at load and must give what the q8_0 pack
     gives; and each family on its own (shexp,latent / head / gdp / sparse,ffn) must match the reference on that mix
     (the other families' matrices rounded to Q8_0), so a family that is wrong shows alone.

On a CUDA / HIP backend the native matrices run in the dense kernels of gpu/nc_exl3_gpu.cu (a decode step) and as BF16
rows of the matrix in the engine's GEMM kernels (a prompt batch); the backend's 'dense EXL3 native (...)' line must name
every family, and the long prompt is run again without the input split and through the decode kernels. A tensor-parallel
placement (--placement 'tpmx=MAYA_NC_TP_MIXED=1 --gpus 0,1,2 ...') runs the same checks on the cards' shares.

Reading a GPU's numbers. The tiny model picks: its sparse mixers read the top 3 keys of the indexer and its MoE
layers route to the top 3 of 8 experts, and at 40 tokens both have near ties (the long prompt's last position has
three indexer keys within 0.4 % of each other for the third place; the short prompt has one in the same layer). The
exact paths never notice. A path that rounds - 8-bit activations into a Q8_0 matrix (a GPU's T <= 8 kernels), BF16
activations and BF16 rows of a dense EXL3 matrix (its prompt kernels) - can take the other key, and the logits then
differ by 0.6 .. 1 at a logit scale of 2.5 although every product is right to a fraction of a percent. Measured on
the first HIP run and reproduced by rounding the reference the same way: 'decoded' against the q8_0 pack 0.647 on
the short prompt is that one indexer pick (with the reference's pick forced, the rounded reference is within 0.083
of the GPU's q8_0 logits and, unforced, within 0.13 of its decoded ones); the native long prompt fed in steps,
0.8645 at every step size, is the last position's third key (the rounded reference with that key: 0.8658). So the
dense checks' verdict is taken on a second tiny model that does not pick - every key read (index_topk 64), every
expert routed (8 of 8) - where the same rounding stays small and steady (emulated over 12 prompts: decode kernels
0.004 .. 0.018, BF16 rows 0.019 .. 0.057, Q8_0 with 8-bit activations 0.05 .. 0.15), and the same runs on the
picking model are printed as information.

The CPU decodes in F32. The device kernels (gpu/nc_exl3_gpu.cu, the shared EXL3 decode core) rotate an expert's input
in FP16 as exllamav3 does, so a GPU backend is held to the argmax and a bound of FP16 size, and its greedy tokens are
compared with the CPU's from the first one on (a later near-tie may legitimately fall the other way).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shlex
import struct
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
sys.path.insert(0, str(ROOT / "tests" / "nemochonk"))
import exl3_format as F  # noqa: E402
import ref_nemochonk as R  # noqa: E402
import synth as S  # noqa: E402

PACK = ROOT / "tools" / "nemochonk" / "pack_exl3.py"
EXL3_DENSE = ("attention.wq", "attention.wk", "attention.wv", "attention.wo", "attention.wo_gate", "ffn.ffn.w1",
              "ffn.ffn.w2", "routed_expert_down_proj", "routed_expert_up_proj", "shared_experts.w1",
              "shared_experts.w2", "attention.indexer.wq_b")
# the float matrices a pack stores as Q8_0 with --dense q8_0 and --dense exl3 alike
Q8_FLOAT = ("tok_embeddings", "attention.w_decay", "attention.w_beta", "attention.indexer.wq_b",
            "attention.indexer.wk")
DENSE_FAMILIES = ("shexp,latent", "head", "gdp", "sparse,ffn")


def tiny_params(pattern: str = "M-M*E*E*EME", picks: bool = True) -> dict:
    """picks False: the model without discrete choices - the indexer keeps every key and every expert is routed."""
    sharing = ",".join("full" if c == "*" else "off" for c in pattern)
    return S.make_params(
        pattern=pattern, sharing=sharing,
        dim=128, hidden_dim=256, head_dim=128, n_heads=2, n_kv_heads=1, vocab_size=128,
        gdp_heads=2, gdp_qk_dim=128, gdp_v_dim=64, gdp_householders=3, gdp_conv=4,
        index_topk=3 if picks else 64, index_heads=2, index_dim=4,
        moe_experts=8, moe_topk=3 if picks else 8, moe_intermediate=256, moe_latent=128, moe_shared=1,
        routed_scale=3.16, router_bias_space="logit", num_residuals=3, max_forget=0.1,
        mtp=False,
    )


def build_checkpoints(d: pathlib.Path, seed: int = 0, expert_bits: int = 3,
                      picks: bool = True) -> tuple[pathlib.Path, pathlib.Path]:
    """Writes d/exl3 (the EXL3 source for the pack tool), d/ref (the same weights as floats, for the reference) and
    d/refx (d/ref with the float matrices of Q8_FLOAT rounded to Q8_0: what a --dense exl3 pack computes with when
    every EXL3 matrix runs natively) and, for each entry of DENSE_FAMILIES, d/refx-<families> (d/refx with the EXL3
    matrices of every other family rounded to Q8_0 as well)."""
    params = tiny_params(picks=picks)
    tensors = S.make_weights(params, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    src: dict[str, tuple[str, tuple, bytes]] = {}
    ref: dict[str, tuple[str, tuple, bytes]] = {}

    def put_exl3(base: str, n_out: int, n_in: int, K: int, std: float) -> None:
        t, suh, svh = F.random_set(rng, n_in, n_out, K, std)
        src[base + ".trellis"] = ("I16", t.shape, t.astype("<i2").tobytes())
        src[base + ".suh"] = ("F16", suh.shape, suh.astype("<f2").tobytes())
        src[base + ".svh"] = ("F16", svh.shape, svh.astype("<f2").tobytes())
        src[base + ".mul1"] = ("I32", (), struct.pack("<I", F.MUL1))
        w = F.full(t, suh, svh)
        ref[base + ".weight"] = ("F32", w.shape, w.astype("<f4").tobytes())

    n_exl3 = 0
    for name in sorted(tensors):
        dt, shape, raw = tensors[name]
        if ".experts." in name and ".shared_experts." not in name:
            if name.endswith(".weight_scale"):
                continue
            base = name[:-len(".weight")]
            n_out, half = shape                       # MXFP4: [rows][cols / 2]
            put_exl3(base, n_out, half * 2, expert_bits, 1.0 / np.sqrt(half * 2))
            n_exl3 += 1
            continue
        base = name[:-len(".weight")] if name.endswith(".weight") else None
        if base is not None and len(shape) == 2 and shape[0] % 128 == 0 and shape[1] % 128 == 0 and \
                (base == "output" or any(base.endswith("." + s) for s in EXL3_DENSE)):
            put_exl3(base, shape[0], shape[1], 6 if base == "output" else 5, 1.0 / np.sqrt(shape[1]))
            n_exl3 += 1
            continue
        src[name] = tensors[name]
        ref[name] = tensors[name]
    refx = dict(ref)
    n_q8 = 0
    for name, (dt, shape, raw) in ref.items():
        base = name[:-len(".weight")] if name.endswith(".weight") else ""
        if (base + ".trellis") in src or len(shape) != 2 or shape[1] % 32 or \
                not (base == "tok_embeddings" or any(base.endswith("." + s) for s in Q8_FLOAT)):
            continue
        if dt == "BF16":
            w = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape)
        else:
            w = np.frombuffer(raw, dtype={"F32": "<f4", "F16": "<f2"}[dt]).astype(np.float32).reshape(shape)
        wq = F.deq8_0(F.q8_0(w), shape[1]).reshape(shape)
        refx[name] = ("F32", shape, wq.astype("<f4").tobytes())
        n_q8 += 1
    assert n_q8 > 4, n_q8

    def family(base: str) -> str:
        if base == "output":
            return "head"
        if base.endswith(".shared_experts.w1") or base.endswith(".shared_experts.w2"):
            return "shexp"
        if base.endswith("routed_expert_down_proj") or base.endswith("routed_expert_up_proj"):
            return "latent"
        if base.endswith(".ffn.ffn.w1") or base.endswith(".ffn.ffn.w2"):
            return "ffn"
        layer = base[:base.index(".attention.")]              # a mixer's: GDP layers have a decay projection
        return "gdp" if (layer + ".attention.w_decay.weight") in ref else "sparse"

    mixes = []
    for fams in DENSE_FAMILIES:
        mix = dict(refx)
        n_fam = 0
        for name, (dt, shape, raw) in refx.items():
            base = name[:-len(".weight")] if name.endswith(".weight") else ""
            if (base + ".trellis") not in src or (".experts." in name and ".shared_experts." not in name):
                continue
            if family(base) in fams.split(","):
                n_fam += 1
                continue
            w = np.frombuffer(raw, dtype="<f4").reshape(shape)
            mix[name] = ("F32", shape, F.deq8_0(F.q8_0(w), shape[1]).reshape(shape).astype("<f4").tobytes())
        assert n_fam > 0, fams
        mixes.append(("refx-" + fams, mix))
    for sub, tt in [("exl3", src), ("ref", ref), ("refx", refx)] + mixes:
        (d / sub).mkdir(parents=True, exist_ok=True)
        (d / sub / "params.json").write_text(json.dumps(params, indent=2) + "\n")
        S._write_safetensors(d / sub / "model.safetensors", tt)
    assert n_exl3 > 16
    return d / "exl3", d / "ref"


def pack(src: pathlib.Path, out: pathlib.Path, dense: str) -> pathlib.Path:
    subprocess.run([sys.executable, "-I", str(PACK), str(src), str(out), "--dense", dense, "--tiny-tokenizer"],
                   check=True, stdout=subprocess.DEVNULL)
    first = sorted(out.parent.glob(out.name + "-00001-of-*.gguf"))
    assert len(first) == 1, first
    return first[0]


class EngineFailed(Exception):
    pass


LAST_STDERR = [""]


def run_engine(cmd: list[str], env: dict | None) -> str:
    e = None
    if env:
        e = dict(os.environ)
        e.update(env)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=e)
    if r.returncode != 0:
        raise EngineFailed("engine failed, exit %d (%s%s):\n%s" % (
            r.returncode, " ".join("%s=%s" % kv for kv in (env or {}).items()) + (" " if env else ""),
            " ".join(cmd), r.stderr[-4000:]))
    LAST_STDERR[0] = r.stderr
    return r.stdout


def dense_note() -> tuple[int, int]:
    """(matrices native, matrices decoded to Q8_0) of the last engine run's 'dense EXL3:' line; (-1, -1) without one."""
    for line in LAST_STDERR[0].splitlines():
        if "dense EXL3:" in line:
            w = line.split("dense EXL3:")[1].split()
            return int(w[0]), int(line.split("),")[1].split()[0])
    return -1, -1


def dense_gpu_note() -> str:
    """The CUDA / HIP backend's 'dense EXL3 native (families; ...): GPU0 N matrices ...' line of the last run, or ''."""
    for line in LAST_STDERR[0].splitlines():
        if "dense EXL3 native (" in line:
            return line.split("dense EXL3 native ")[1]
    return ""


def engine_logits(engine: str, gguf: pathlib.Path, backend: str, ids: list[int], out: pathlib.Path,
                  gpu_args: list[str] | None = None, env: dict | None = None) -> np.ndarray:
    cmd = [engine, "--model", str(gguf), "--ids", ",".join(map(str, ids)), "-n", "0", "--kv", "f32",
           "--dump-logits", str(out), "--max-context", "128"]
    if backend != "cpu":
        cmd += ["--backend", backend] + (gpu_args if gpu_args is not None else ["--gpus", "0"])
    run_engine(cmd, env)
    b = out.read_bytes()
    nv, _ = struct.unpack("<II", b[:8])
    return np.frombuffer(b[8:], dtype="<f4").reshape(nv, -1)[:, -1]


def engine_generate(engine: str, gguf: pathlib.Path, backend: str, ids: list[int], n: int,
                    gpu_args: list[str] | None = None, env: dict | None = None) -> list[int]:
    cmd = [engine, "--model", str(gguf), "--ids", ",".join(map(str, ids)), "-n", str(n), "--kv", "f32",
           "--greedy", "--max-context", "128"]
    if backend != "cpu":
        cmd += ["--backend", backend] + (gpu_args if gpu_args is not None else ["--gpus", "0"])
    out = run_engine(cmd, env)
    for line in out.splitlines():
        if line.startswith("ids"):
            return [int(x) for x in line[3:].replace(",", " ").split()]
    raise EngineFailed("engine printed no ids line:\n" + out[-2000:])


def serve_profile(engine: str, gguf: pathlib.Path, backend: str, gpu_args: list[str], env: dict,
                  prof: pathlib.Path) -> str:
    """The expert profile a server writes while it serves (MAYA_NC_PROFILE_SAVE_S): two requests more than the
    interval apart, then SIGTERM - which ends the engine without its destructor, as a service manager's stop does.
    Returns '' when the file is there with counts in it, else what is wrong."""
    e = dict(os.environ)
    e.update(env)
    e.update({"MAYA_NC_PROFILE": str(prof), "MAYA_NC_PROFILE_SAVE_S": "1"})
    cmd = [engine, "--serve", "--model", str(gguf), "--backend", backend] + gpu_args + [
        "--kv", "f32", "--max-context", "128", "--drafting", "off"]
    errf = prof.with_suffix(".stderr")          # (a file: a pipe nobody reads would block the engine when it fills)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(errf, "w"), text=True, env=e)
    assert p.stdin is not None and p.stdout is not None

    def until(prefix: str) -> bool:
        while True:
            line = p.stdout.readline()
            if not line:
                return False
            if line.startswith(prefix):
                return True

    try:
        if not until("READY "):
            return "the server did not come up: " + errf.read_text(errors="replace")[-1500:]
        for i in range(2):
            p.stdin.write("GEN 8 temperature=0 1,2,3,4,5\n")
            p.stdin.flush()
            if not until("DONE "):
                return "no DONE for request %d" % (i + 1)
            time.sleep(1.3)
        p.stdin.write("GEN 2 temperature=0 1,2,3,4,5,6\n")     # (a request after the interval: the engine saves)
        p.stdin.flush()
        if not until("DONE "):
            return "no DONE for the last request"
    finally:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    if not prof.is_file():
        return "no profile file"
    b = prof.read_bytes()
    if b[:8] != b"NCEPROF1" or len(b) < 20:
        return "not a profile (%d bytes)" % len(b)
    counts = np.frombuffer(b[20:20 + (len(b) - 20) // 8 * 8], dtype="<u8")
    return "" if int(counts.sum()) > 0 else "a profile with no counts (%d bytes)" % len(b)


def parse_placement(text: str) -> tuple[str, list[str], dict]:
    """LABEL=[NAME=VALUE ...] [engine arguments]: a GPU placement to test - leading NAME=VALUE words are environment
    variables, the rest replaces the default '--gpus 0'."""
    label, _, rest = text.partition("=")
    words, env = shlex.split(rest), {}
    while words and "=" in words[0] and not words[0].startswith("-"):
        k, _, v = words.pop(0).partition("=")
        env[k] = v
    return label, words, env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(ROOT / "build" / "maya-nemochonk"))
    ap.add_argument("--keep", default=None, help="build the models in this directory and keep them")
    ap.add_argument("--placement", action="append", default=[], metavar="LABEL=ARGS",
                    help="a GPU placement to test instead of '--gpus 0' (repeatable), e.g. "
                         "'mixed=--gpus 0,1,2 --expert-cache 0'; leading NAME=VALUE words are environment variables")
    ap.add_argument("--profile-check", action="append", default=[], metavar="LABEL",
                    help="on this placement (a lead + helper layout) also check that a server writes its expert "
                         "profile while serving (repeatable)")
    a = ap.parse_args()
    placements = [parse_placement(t) for t in a.placement] or [("gpu0", ["--gpus", "0"], {})]
    with tempfile.TemporaryDirectory(prefix="nc-exl3-", ignore_cleanup_errors=True) as td:
        d = pathlib.Path(a.keep) if a.keep else pathlib.Path(td)
        d.mkdir(parents=True, exist_ok=True)
        src, refdir = build_checkpoints(d)
        g32 = pack(src, d / "f32" / "tiny", "f32")
        gq8 = pack(src, d / "q8" / "tiny", "q8_0")
        gx = pack(src, d / "x" / "tiny", "exl3")
        mref = R.NemoChonk(refdir)
        mrefx = R.NemoChonk(d / "refx")
        short = [1, 2, 3, 4, 5]
        long = [1] + [3 + (7 * i) % 120 for i in range(39)]
        ref_s = mref.forward(short).astype(np.float32)[:, -1]
        ref_l = mref.forward(long).astype(np.float32)[:, -1]
        refx_s = mrefx.forward(short).astype(np.float32)[:, -1]
        refx_l = mrefx.forward(long).astype(np.float32)[:, -1]
        scale = float(np.max(np.abs(ref_s)))
        backends = subprocess.check_output([a.engine, "--backends"], text=True).split()
        ok = True
        dok = True
        cpu_gen = None
        # The dense EXL3 checks: judged on the model without picks (the module's note), printed for the picking one
        dn_dir = d / "nopick"
        dn_src, dn_ref = build_checkpoints(dn_dir, picks=False)
        mdn, mdnx = R.NemoChonk(dn_ref), R.NemoChonk(dn_dir / "refx")
        dense_sets = [
            {"key": "np-", "label": "all keys, all experts", "verdict": True, "dir": dn_dir,
             "gq8": pack(dn_src, dn_dir / "q8" / "tiny", "q8_0"), "gx": pack(dn_src, dn_dir / "x" / "tiny", "exl3"),
             "ref_l": mdn.forward(long).astype(np.float32)[:, -1],
             "refx_s": mdnx.forward(short).astype(np.float32)[:, -1],
             "refx_l": mdnx.forward(long).astype(np.float32)[:, -1],
             "scale": float(np.max(np.abs(mdn.forward(short).astype(np.float32)[:, -1]))),
             "ref_fam": {}, "cpu_genx": None},
            {"key": "", "label": "top-3 picks", "verdict": False, "dir": d, "gq8": gq8, "gx": gx,
             "ref_l": ref_l, "refx_s": refx_s, "refx_l": refx_l, "scale": scale, "ref_fam": {}, "cpu_genx": None},
        ]
        for backend in [b for b in ("cpu", "cuda", "hip", "sycl") if b in backends]:
            for label, gpu_args, env in ([("cpu", None, {})] if backend == "cpu" else placements):
                name = backend if backend == "cpu" else "%s[%s]" % (backend, label)
                good = True
                good_pre, dgood, in_dense = True, False, False
                try:
                    for tag, ids, ref in (("short", short, ref_s), ("long", long, ref_l)):
                        eng = engine_logits(a.engine, g32, backend, ids, d / ("logits-%s-%s-%s.bin" % (backend, label, tag)),
                                            gpu_args, env)
                        diff = float(np.max(np.abs(eng - ref)))
                        same = int(eng.argmax()) == int(ref.argmax())
                        print("%s %s (%d tokens): argmax ref=%d engine=%d maxdiff=%.3e (logit scale %.2f)" %
                              (name, tag, len(ids), ref.argmax(), eng.argmax(), diff, scale))
                        tol = 2e-3 if backend == "cpu" else 3e-2
                        good = good and same and diff < tol * max(1.0, scale)
                    eng = engine_logits(a.engine, gq8, backend, short, d / ("logits-%s-%s-q8.bin" % (backend, label)),
                                        gpu_args, env)
                    diff = float(np.max(np.abs(eng - ref_s)))
                    print("%s q8_0 dense: argmax ref=%d engine=%d maxdiff=%.3e" %
                          (name, ref_s.argmax(), eng.argmax(), diff))
                    # (against the F32-dense reference: Q8_0's own error, and on a GPU the dense kernels' too - the same
                    #  Q8_0 set measured 0.129 on an RX 7900 XTX and 0.125 on a Radeon 8060S at a logit scale of 2.5,
                    #  0.073 on the CPU, with the EXL3-only sets exact to 1e-3 on every placement)
                    q8_tol = 0.05 if backend == "cpu" else 0.10
                    good = good and int(eng.argmax()) == int(ref_s.argmax()) and diff < q8_tol * max(1.0, scale)
                    # The dense EXL3 checks keep a verdict of their own (DENSE PASS / DENSE FAIL below): the engine
                    # without MAYA_NC_DENSE_EXL3 and a q8_0 pack is judged by the rest
                    good_pre, good, in_dense = good, True, True
                    for ms in dense_sets:
                        V, dn = ms["verdict"], "%s %s" % (name, ms["label"])
                        info = "" if V else " (info)"
                        gq8_d, gx_d, dscale = ms["gq8"], ms["gx"], max(1.0, ms["scale"])
                        fn = lambda what: d / ("logits-%s-%s-%s%s.bin" % (backend, label, ms["key"], what))
                        gpu = backend in ("cuda", "hip")
                        # what a path may differ by from the reference on the same weights, times the logit scale: the CPU is F32;
                        # a GPU's decode kernels (T <= 8) rotate the input in FP16 and the pack's Q8_0 float matrices (decay, beta,
                        # the indexer's) take 8-bit activations there; its prompt batches multiply BF16 rows by BF16 activations
                        tol_dec = 2e-3 if not gpu else 1.5e-2
                        tol_rows = 2e-3 if not gpu else 3e-2
                        if gpu:
                            # (information, no verdict: what a GPU's Q8_0 dense path does to the long prompt, whole - BF16
                            #  activations - and 8 rows a step - 8-bit activations)
                            for what, extra in (("whole", []), ("8 rows a step", ["--prefill-chunk", "8"])):
                                eng = engine_logits(a.engine, gq8_d, backend, long, fn("q8-info"),
                                                    (gpu_args or ["--gpus", "0"]) + extra, env)
                                print("%s q8_0 dense long, %s (info): maxdiff=%.3e" %
                                      (dn, what, float(np.max(np.abs(eng - ms["ref_l"])))))
                        # --dense exl3, every family native: the reference on the same weights
                        nat = dict(env, MAYA_NC_DENSE_EXL3="1")
                        for tag, ids, ref, tol in (("short", short, ms["refx_s"], tol_dec), ("long", long, ms["refx_l"], tol_rows)):
                            eng = engine_logits(a.engine, gx_d, backend, ids, fn("x-" + tag), gpu_args, nat)
                            n_nat, n_dec = dense_note()
                            diff = float(np.max(np.abs(eng - ref)))
                            same = int(eng.argmax()) == int(ref.argmax())
                            print("%s exl3 dense native %s (%d tokens)%s: argmax ref=%d engine=%d maxdiff=%.3e (tol %.1e; %d native, "
                                  "%d decoded)" % (dn, tag, len(ids), info, ref.argmax(), eng.argmax(), diff, tol * dscale, n_nat,
                                                   n_dec))
                            if V:
                                good = good and same and diff < tol * dscale
                            if backend == "sycl":      # (no EXL3 dense kernels there: the loader decodes every matrix)
                                good = good and n_nat == 0 and n_dec > 16
                            else:
                                good = good and n_nat > 16 and n_dec == 0
                            if gpu:
                                # the backend's own line: every family, on the devices that run dense tensors
                                line = dense_gpu_note()
                                print("%s exl3 dense native %s: %s" % (dn, tag, line or "NO 'dense EXL3 native' line"))
                                good = good and all(f in line.split(";")[0] for f in
                                                    ("head", "gdp", "sparse", "ffn", "latent", "shexp"))
                        if gpu:
                            # the decode kernels on the long prompt: fed in steps of 8 / 5 / 1 rows (a row's result does not
                            # depend on the rows beside it: the three agree), without the input split, and as one batch 8 rows a
                            # launch in place of the matrix's BF16 rows (a batch the backend takes that way when a workspace has
                            # no room for them: the routed norm must then write F32 rows - 2.708 here when it did not)
                            for what, extra, xenv in (("8 rows a step", ["--prefill-chunk", "8"], {}),
                                                      ("5 rows a step", ["--prefill-chunk", "5"], {}),
                                                      ("1 row a step", ["--prefill-chunk", "1"], {}),
                                                      ("8 rows a step, no split", ["--prefill-chunk", "8"],
                                                       {"MAYA_NC_DENSE_EXL3_SPLIT": "0"}),
                                                      ("one batch, 8 rows a launch", [], {"MAYA_NC_DENSE_EXL3_ROWS_MIN": "64"}),
                                                      ("one batch, 8 rows a launch, no split", [],
                                                       {"MAYA_NC_DENSE_EXL3_ROWS_MIN": "64", "MAYA_NC_DENSE_EXL3_SPLIT": "0"})):
                                eng = engine_logits(a.engine, gx_d, backend, long, fn("x-alt"),
                                                    (gpu_args or ["--gpus", "0"]) + extra, dict(nat, **xenv))
                                diff = float(np.max(np.abs(eng - ms["refx_l"])))
                                print("%s exl3 dense native long, %s%s: argmax ref=%d engine=%d maxdiff=%.3e (tol %.1e)" %
                                      (dn, what, info, ms["refx_l"].argmax(), eng.argmax(), diff, tol_dec * dscale))
                                if V:
                                    good = good and int(eng.argmax()) == int(ms["refx_l"].argmax()) and diff < tol_dec * dscale
                        # the default: decoded to Q8_0 at load - the q8_0 pack's matrices up to a last bit of the decode
                        # (the CPU: 1.4e-3).  On a GPU both runs go through the Q8_0 kernels, and rounding the
                        # activations does not keep a small difference small: with a last-bit difference of that size
                        # the reference rounded as the kernels round gives 0.055 .. 0.11 between the two runs with
                        # 8-bit activations (T <= 8; the path's own error is 0.05 .. 0.15) and 0.016 .. 0.023 with BF16
                        # ones (a prompt batch) at a logit scale of 2.5 .. 2.9 - the bound is that path's error, no less
                        for tag, ids, tol_q8 in (("short", short, 5e-3 if not gpu else 6e-2),
                                                 ("long", long, 5e-3 if not gpu else 3e-2)):
                            eq8 = engine_logits(a.engine, gq8_d, backend, ids, fn("q8-" + tag), gpu_args, env)
                            eng = engine_logits(a.engine, gx_d, backend, ids, fn("xq-" + tag), gpu_args, env)
                            n_nat, n_dec = dense_note()
                            diff = float(np.max(np.abs(eng - eq8)))
                            print("%s exl3 dense decoded %s%s: maxdiff to the q8_0 pack %.3e (tol %.1e; %d native, %d decoded)" %
                                  (dn, tag, info, diff, tol_q8 * dscale, n_nat, n_dec))
                            if V:
                                good = good and diff < tol_q8 * dscale
                            good = good and n_nat == 0 and n_dec > 16
                            good = good and dense_gpu_note() == ""
                        # one family at a time, the rest decoded: the reference on that mix
                        for fam in DENSE_FAMILIES:
                            if fam not in ms["ref_fam"]:
                                ms["ref_fam"][fam] = R.NemoChonk(ms["dir"] / ("refx-" + fam)).forward(long).astype(np.float32)[:, -1]
                            refm = ms["ref_fam"][fam]
                            eng = engine_logits(a.engine, gx_d, backend, long, fn("x-" + fam), gpu_args,
                                                dict(env, MAYA_NC_DENSE_EXL3=fam))
                            n_nat, n_dec = dense_note()
                            diff = float(np.max(np.abs(eng - refm)))
                            tol = 1e-2 if not gpu else 3e-2
                            print("%s exl3 dense native %s%s: argmax ref=%d engine=%d maxdiff=%.3e (tol %.1e; %d native, %d decoded)" %
                                  (dn, fam, info, refm.argmax(), eng.argmax(), diff, tol * dscale, n_nat, n_dec))
                            if V:
                                good = good and int(eng.argmax()) == int(refm.argmax()) and diff < tol * dscale
                            good = good and n_dec > 0 and (n_nat > 0 or backend == "sycl")
                        genx = engine_generate(a.engine, gx_d, backend, long, 12, gpu_args, nat)
                        print("%s exl3 dense native greedy: %s" % (dn, genx))
                        if backend == "cpu":
                            ms["cpu_genx"] = genx
                        elif ms["cpu_genx"] is not None:
                            same_n = next((i for i, (x, y) in enumerate(zip(genx, ms["cpu_genx"])) if x != y),
                                          min(len(genx), len(ms["cpu_genx"])))
                            print("%s exl3 dense native greedy: %d of %d tokens as the cpu's" % (dn, same_n, len(ms["cpu_genx"])))
                            if V:
                                good = good and same_n >= 1
                        good = good and len(genx) >= 12
                    dgood, good, in_dense = good, good_pre, False
                    gen = engine_generate(a.engine, g32, backend, long, 12, gpu_args, env)
                    print("%s greedy: %s" % (name, gen))
                    if backend == "cpu":
                        cpu_gen = gen
                    elif cpu_gen is not None:
                        same_n = next((i for i, (x, y) in enumerate(zip(gen, cpu_gen)) if x != y),
                                      min(len(gen), len(cpu_gen)))
                        print("%s greedy: %d of %d tokens as the cpu's" % (name, same_n, len(cpu_gen)))
                        good = good and same_n >= 1
                    good = good and len(gen) >= 12
                    if backend != "cpu" and label in a.profile_check:
                        why = serve_profile(a.engine, g32, backend, gpu_args, env, d / ("profile-%s.nc_eprof" % label))
                        print("%s profile written while serving: %s" % (name, "yes" if not why else "NO - " + why))
                        good = good and not why
                except EngineFailed as e:      # (a placement that fails does not hide the others' results)
                    print("%s: %s" % (name, e))
                    if in_dense:               # (the dense runs failed: the checks after them were not run)
                        dgood, good = False, good_pre
                    else:
                        good = False
                print("%s: %s" % (name, "ok" if good else "FAILED"))
                print("%s dense EXL3: %s" % (name, "ok" if dgood else "FAILED"))
                ok = ok and good
                dok = dok and dgood
        print("DENSE PASS" if dok else "DENSE FAIL")
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
