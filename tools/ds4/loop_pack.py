"""A looped DeepSeek-V4.1 adapter (sushi-dsv41-loop-v1 dir) as one GGUF for maya-ds4 --loop-adapter.

    python tools/ds4/loop_pack.py <adapter dir> <out.gguf> [--zero]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))   # tools/: the GGUF writer
import gguf_writer  # noqa: E402

FORMAT = "sushi-dsv41-loop-v1"
VERSION = 1
TARGETS = ["shexp_w1", "shexp_w2", "shexp_w3", "wkv", "wo_a", "wo_b", "wq_a", "wq_b"]
# a site's key in the adapters, its name in the GGUF
SITES = [("attn.linears.wq_a", "wq_a"), ("attn.linears.wkv", "wkv"), ("attn.linears.wq_b", "wq_b"),
         ("attn.linears.wo_b", "wo_b"), ("ffn.shared_experts.w1", "s1"), ("ffn.shared_experts.w3", "s3"),
         ("ffn.shared_experts.w2", "s2")]


class PackError(Exception):
    pass


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_safetensors(p: pathlib.Path) -> dict[str, np.ndarray]:
    """Every tensor of a safetensors file of F32 tensors, each inside the file's data."""
    raw = p.read_bytes()
    if len(raw) < 8:
        raise PackError(f"{p}: not a safetensors file")
    (n,) = struct.unpack_from("<Q", raw, 0)
    if n > len(raw) - 8 or n > 1 << 26:
        raise PackError(f"{p}: its header runs past the file")
    head = json.loads(raw[8:8 + n].decode("utf-8"))
    data = memoryview(raw)[8 + n:]
    out = {}
    for name, t in head.items():
        if name == "__metadata__":
            continue
        if t.get("dtype") != "F32":
            raise PackError(f"{p}: {name} is {t.get('dtype')}, not F32")
        shape = [int(x) for x in t["shape"]]
        a, b = (int(x) for x in t["data_offsets"])
        if not 0 <= a <= b <= len(data) or b - a != 4 * math.prod(shape):
            raise PackError(f"{p}: {name} lies outside the file or has an odd size")
        out[name] = np.frombuffer(data[a:b], dtype="<f4").reshape(shape).copy()
    return out


def need(cond: bool, msg: str) -> None:
    if not cond:
        raise PackError(msg)


def pos_int(cfg: dict, key: str) -> int:
    v = cfg.get(key)
    need(isinstance(v, int) and not isinstance(v, bool) and v > 0, f"loop.json: {key} is not a positive integer")
    return v


def check_tensor(name: str, a: np.ndarray, shape: list[int]) -> np.ndarray:
    need(list(a.shape) == shape, f"{name}: shape {list(a.shape)}, expected {shape}")
    need(bool(np.isfinite(a).all()), f"{name}: a value that is not finite")
    return a


def load(d: pathlib.Path) -> tuple[dict, list[tuple[str, np.ndarray]]]:
    """loop.json's numbers (maya.loop.* keys) and the GGUF's tensors, in order, from adapter dir d."""
    cfg = json.loads((d / "loop.json").read_text(encoding="utf-8"))
    need(cfg.get("format") == FORMAT, f"loop.json: format {cfg.get('format')!r}, expected {FORMAT!r}")
    core = cfg.get("core")
    need(isinstance(core, list) and len(core) == 2 and all(isinstance(x, int) for x in core) and 0 < core[0] < core[1],
         "loop.json: core is not [first, end)")
    coda = cfg.get("coda")
    need(isinstance(coda, list) and len(coda) > 0 and coda == list(range(core[1], core[1] + len(coda))),
         "loop.json: the coda is not the layers right after the core")
    passes, er, hidden, hc, rank = (pos_int(cfg, k) for k in ("passes", "entry_rank", "hidden", "hc_mult", "lora_rank"))
    need(passes >= 2, "loop.json: fewer than 2 trained passes")
    scale = cfg.get("lora_scale")
    need(isinstance(scale, (int, float)) and math.isfinite(scale) and scale > 0, "loop.json: lora_scale")
    need(cfg.get("lora_round") == "trainer", f"loop.json: lora_round {cfg.get('lora_round')!r}: only 'trainer' runs")
    need(isinstance(cfg.get("control"), bool), "loop.json: control is not true or false")
    entry_file = d / "entry.safetensors"
    need(sha256_file(entry_file) == cfg.get("entry_sha256"), f"{entry_file}: sha256 is not loop.json's entry_sha256")
    meta = {"core_first": core[0], "core_end": core[1], "coda_end": core[1] + len(coda), "passes": passes,
            "entry_rank": er, "hidden": hidden, "hc": hc, "lora_rank": rank, "lora_scale": float(scale),
            "control": cfg["control"]}
    tensors: list[tuple[str, np.ndarray]] = []
    ent = read_safetensors(entry_file)
    zg = cfg.get("zero_gates") or {}
    for q in range(1, passes):
        p = f"entry.p{q}."
        gs = check_tensor(p + "gs", ent.get(p + "gs", np.zeros(0, np.float32)), [hc, hidden])
        gm = check_tensor(p + "gm", ent.get(p + "gm", np.zeros(0, np.float32)), [hc, hidden])
        if zg.get(f"p{q}"):
            need(not gs.any() and not gm.any(), f"entry p{q}: zero_gates set, gates not zero")
        tensors += [(f"entry.{q}.gs", gs), (f"entry.{q}.gm", gm),
                    (f"entry.{q}.a", check_tensor(p + "a", ent.get(p + "a", np.zeros(0, np.float32)), [2 * hidden, er])),
                    (f"entry.{q}.b", check_tensor(p + "b", ent.get(p + "b", np.zeros(0, np.float32)), [er, hidden]))]
    groups = None
    dims: dict[str, tuple[int, int]] = {}
    for part, layers in (("core", list(range(core[0], core[1]))), ("coda", coda)):
        ad = (cfg.get("adapters") or {}).get(part) or {}
        need(ad.get("layers") == layers, f"loop.json: adapters.{part}.layers are not the {part}'s")
        need(sorted(ad.get("targets") or []) == TARGETS, f"loop.json: adapters.{part}.targets")
        f = d / part / "adapter.safetensors"
        need(sha256_file(f) == ad.get("adapter_sha256"), f"{f}: sha256 is not loop.json's")
        ac = json.loads((d / part / "adapter_config.json").read_text(encoding="utf-8"))
        need(ac.get("rank") == rank and isinstance(ac.get("alpha"), (int, float)) and ac["alpha"] / rank == scale,
             f"{part}/adapter_config.json: alpha / rank is not loop.json's lora_scale")
        need(ac.get("adapter_layers") == layers and not ac.get("expert_adapter_layers"),
             f"{part}/adapter_config.json: its layers")
        g = ac.get("wo_a_groups")
        need(isinstance(g, int) and g > 0 and (groups is None or g == groups), f"{part}: wo_a_groups")
        groups = g
        st = read_safetensors(f)
        keys = [(k, s) for k, s in SITES] + [(f"attn.linears.wo_a.g{i}", f"wo_a.{i}") for i in range(g)]
        need(len(st) == 2 * len(keys) * len(layers), f"{f}: {len(st)} tensors, expected {2 * len(keys) * len(layers)}")
        for L in layers:
            for k, s in keys:
                a, b = st.get(f"blocks.{L}.{k}.lora_a"), st.get(f"blocks.{L}.{k}.lora_b")
                need(a is not None and b is not None, f"{f}: no blocks.{L}.{k} pair")
                need(a.ndim == 2 and b.ndim == 2 and a.shape[1] == rank and b.shape[0] == rank,
                     f"{f}: blocks.{L}.{k} is not rank {rank}")
                site = s.split(".")[0]
                io = dims.setdefault(site, (a.shape[0], b.shape[1]))
                tensors += [(f"blk.{L}.{s}.lora_a", check_tensor(f"blocks.{L}.{k}.lora_a", a, [io[0], rank])),
                            (f"blk.{L}.{s}.lora_b", check_tensor(f"blocks.{L}.{k}.lora_b", b, [rank, io[1]]))]
    meta["wo_a_groups"] = groups
    src = cfg.get("source") or {}
    meta["source"] = f"{FORMAT} {src.get('run', '?')} step {src.get('step', '?')}"
    return meta, tensors


def digest(meta: dict, tensors: list[tuple[str, np.ndarray]]) -> str:
    h = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for name, a in tensors:
        h.update(name.encode() + b"\0" + np.ascontiguousarray(a, dtype="<f4").tobytes())
    return h.hexdigest()


def write(path: pathlib.Path, meta: dict, tensors: list[tuple[str, np.ndarray]]) -> str:
    w = gguf_writer.GGUFWriter()
    w.add("general.architecture", "deepseek-v4.1-loop")
    w.add("maya.loop.version", VERSION, "u32")
    for k in ("core_first", "core_end", "coda_end", "passes", "entry_rank", "hidden", "hc", "lora_rank", "wo_a_groups"):
        w.add(f"maya.loop.{k}", int(meta[k]), "u32")
    w.add("maya.loop.lora_scale", float(meta["lora_scale"]), "f32")
    w.add("maya.loop.control", bool(meta["control"]), "bool")
    w.add("maya.loop.source", meta["source"])
    dg = digest(meta, tensors)
    w.add("maya.loop.digest", dg)
    for name, a in tensors:   # ne[0] the row: the reverse of numpy's shape
        a = np.ascontiguousarray(a, dtype="<f4")
        w.tensors.append(gguf_writer._Tensor(name, [int(x) for x in reversed(a.shape)], "F32", a.tobytes()))
    w.write(path)
    return dg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir", type=pathlib.Path, help="the adapter: loop.json, entry.safetensors, core/, coda/")
    ap.add_argument("out", type=pathlib.Path, help="the GGUF to write")
    ap.add_argument("--zero", action="store_true", help="every value 0: the identity adapter")
    a = ap.parse_args(argv)
    try:
        meta, tensors = load(a.dir)
    except (PackError, OSError, ValueError, KeyError) as e:
        print(f"loop_pack: {e}", file=sys.stderr)
        return 1
    if a.zero:
        tensors = [(n, np.zeros_like(t)) for n, t in tensors]
        meta["source"] += " zeroed"
    dg = write(a.out, meta, tensors)
    n = sum(t.size for _, t in tensors)
    print(f"{a.out}: {len(tensors)} tensors, {n} values, core {meta['core_first']}..{meta['core_end'] - 1}, "
          f"coda {meta['core_end']}..{meta['coda_end'] - 1}, {meta['passes']} trained passes, digest {dg[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
