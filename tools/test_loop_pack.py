"""tools/ds4/loop_pack.py on a tiny made-up adapter; run .venv/bin/python -m unittest discover -s tools -p test_loop_pack.py."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "ds4"))
import gguf_reader  # noqa: E402
import loop_pack  # noqa: E402

HID, HC, ER, R, G = 8, 4, 2, 2, 2
CORE, CODA = [2, 4], [4]
DIMS = {"attn.linears.wq_a": (HID, 6), "attn.linears.wkv": (HID, 4), "attn.linears.wq_b": (6, 12),
        "attn.linears.wo_b": (6, HID), "ffn.shared_experts.w1": (HID, 5), "ffn.shared_experts.w3": (HID, 5),
        "ffn.shared_experts.w2": (5, HID), **{f"attn.linears.wo_a.g{g}": (6, 3) for g in range(G)}}


def write_st(path: Path, tensors: dict) -> None:
    head, blobs, off = {}, [], 0
    for name, a in tensors.items():
        b = np.ascontiguousarray(a, dtype="<f4").tobytes()
        head[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def make_adapter(d: Path, rng: np.random.Generator) -> dict:
    """A 3-pass adapter (core layers 2, 3; coda layer 4) in d; its tensors by source name."""
    src = {}
    ent = {}
    for q in (1, 2):
        for k, shape in (("gs", (HC, HID)), ("gm", (HC, HID)), ("a", (2 * HID, ER)), ("b", (ER, HID))):
            ent[f"entry.p{q}.{k}"] = rng.standard_normal(shape).astype(np.float32)
    write_st(d / "entry.safetensors", ent)
    src.update(ent)
    cfg = {"format": loop_pack.FORMAT, "core": CORE, "coda": CODA, "passes": 3, "entry_rank": ER, "hidden": HID,
           "hc_mult": HC, "lora_rank": R, "lora_scale": 2.0, "lora_round": "trainer", "control": False,
           "zero_gates": {"p1": False, "p2": False},
           "entry_sha256": hashlib.sha256((d / "entry.safetensors").read_bytes()).hexdigest(),
           "adapters": {}, "source": {"run": "tiny", "step": 7}}
    for part, layers in (("core", list(range(*CORE))), ("coda", CODA)):
        (d / part).mkdir()
        st = {}
        for L in layers:
            for k, (i, o) in DIMS.items():
                st[f"blocks.{L}.{k}.lora_a"] = rng.standard_normal((i, R)).astype(np.float32)
                st[f"blocks.{L}.{k}.lora_b"] = rng.standard_normal((R, o)).astype(np.float32)
        write_st(d / part / "adapter.safetensors", st)
        src.update(st)
        sha = hashlib.sha256((d / part / "adapter.safetensors").read_bytes()).hexdigest()
        cfg["adapters"][part] = {"layers": layers, "adapter_sha256": sha, "targets": loop_pack.TARGETS}
        (d / part / "adapter_config.json").write_text(json.dumps(
            {"rank": R, "alpha": 4.0, "adapter_layers": layers, "expert_adapter_layers": [], "wo_a_groups": G}))
    (d / "loop.json").write_text(json.dumps(cfg))
    return src


def read_gguf(p: Path) -> tuple[dict, dict]:
    g = gguf_reader.GGUFFile(p)
    raw = p.read_bytes()
    out = {}
    for t in g.tensors:
        a = np.frombuffer(raw, dtype="<f4", count=t.elements, offset=g.data_start + t.offset)
        out[t.name] = (t.shape, a)
    return g.metadata, out


class LoopPackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name) / "adapter"
        self.d.mkdir()
        self.src = make_adapter(self.d, np.random.default_rng(1))
        self.out = Path(self.tmp.name) / "loop.gguf"

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_tensor_kept_with_its_numbers(self):
        self.assertEqual(loop_pack.main([str(self.d), str(self.out)]), 0)
        meta, ts = read_gguf(self.out)
        self.assertEqual((meta["maya.loop.core_first"], meta["maya.loop.core_end"], meta["maya.loop.coda_end"]), (2, 4, 5))
        self.assertEqual((meta["maya.loop.passes"], meta["maya.loop.lora_rank"], meta["maya.loop.wo_a_groups"]), (3, R, G))
        self.assertEqual(meta["maya.loop.lora_scale"], 2.0)
        self.assertEqual(len(ts), 8 + 3 * 2 * len(DIMS))
        site = {"attn.linears.wq_a": "wq_a", "attn.linears.wkv": "wkv", "attn.linears.wq_b": "wq_b",
                "attn.linears.wo_b": "wo_b", "ffn.shared_experts.w1": "s1", "ffn.shared_experts.w3": "s3",
                "ffn.shared_experts.w2": "s2", **{f"attn.linears.wo_a.g{g}": f"wo_a.{g}" for g in range(G)}}
        for name, a in self.src.items():
            if name.startswith("entry.p"):
                gname = "entry." + name[len("entry.p"):]
            else:
                _, L, rest = name.split(".", 2)
                k, ab = rest.rsplit(".", 1)
                gname = f"blk.{L}.{site[k]}.{ab}"
            shape, v = ts[gname]
            self.assertEqual(shape, list(reversed(a.shape)), gname)   # ne[0]: the row
            self.assertEqual(v.tobytes(), a.tobytes(), gname)

    def test_zero_writes_zeros_and_another_digest(self):
        loop_pack.main([str(self.d), str(self.out)])
        dg = read_gguf(self.out)[0]["maya.loop.digest"]
        z = Path(self.tmp.name) / "zero.gguf"
        self.assertEqual(loop_pack.main([str(self.d), str(z), "--zero"]), 0)
        meta, ts = read_gguf(z)
        self.assertNotEqual(meta["maya.loop.digest"], dg)
        self.assertTrue(all(not v.any() for _, v in ts.values()))

    def test_a_file_other_than_loop_json_names_is_refused(self):
        p = self.d / "core" / "adapter.safetensors"
        p.write_bytes(p.read_bytes()[:-4] + b"\0\0\0\0")
        self.assertEqual(loop_pack.main([str(self.d), str(self.out)]), 1)
        self.assertFalse(self.out.exists())

    def test_a_value_that_is_not_finite_is_refused(self):
        ent = {k: v for k, v in self.src.items() if k.startswith("entry.")}
        ent["entry.p2.b"][0, 0] = np.nan
        write_st(self.d / "entry.safetensors", ent)
        cfg = json.loads((self.d / "loop.json").read_text())
        cfg["entry_sha256"] = hashlib.sha256((self.d / "entry.safetensors").read_bytes()).hexdigest()
        (self.d / "loop.json").write_text(json.dumps(cfg))
        with self.assertRaisesRegex(loop_pack.PackError, "not finite"):
            loop_pack.load(self.d)


if __name__ == "__main__":
    unittest.main()
