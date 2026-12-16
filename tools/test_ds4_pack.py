"""tools/ds4/pack.py's chat template and exl3_k_map.json check: the model repo's own template goes into the pack (this
directory's only for a repo without one), and the K map is checked against every EXL3 matrix's trellis.

    python -m unittest tools.test_ds4_pack
"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "ds4"))
import pack  # noqa: E402


def model_dir(root: pathlib.Path, template: str | None) -> pathlib.Path:
    """A model directory with just enough of a tokenizer.json for write_tokenizer (and maybe a template)."""
    m = root / "model"
    m.mkdir()
    (m / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
        "added_tokens": [{"id": 3, "content": "<｜end▁of▁sentence｜>", "special": True}]}))
    if template is not None:
        (m / "chat_template.jinja").write_text(template, encoding="utf-8")
    return m


def fake_st(ks: dict[str, int]) -> types.SimpleNamespace:
    """SafeTensors' t: name -> (file, dtype, shape, offset, bytes); a trellis's last dim is 16 K."""
    return types.SimpleNamespace(t={n: ("f", "I16", [320, 144, 16 * k], 0, 0) for n, k in ks.items()})


K_MAP = {"codebook": "mul1", "mul1_multiplier": pack.MUL1, "routed": {"0": 4, "1": 3}, "shared": {"0": 6, "1": 6},
         "shared_overrides": {}, "engram": {"1": 6}, "mtp_bits": 6, "head_bits": 6, "attn_default": 6,
         "indexer_wk_bits": 8, "num_hidden_layers": 2}
TENSORS = {"layers.0.ffn.experts.7.w1.trellis": 4, "layers.1.ffn.experts.0.w2.trellis": 3,
           "layers.0.ffn.shared_experts.w3.trellis": 6, "layers.1.engram.wkv.trellis": 6,
           "layers.1.attn.wq_a.trellis": 6, "layers.0.attn.indexer.wk.trellis": 8, "mtp.0.attn.wq_b.trellis": 6,
           "head.trellis": 6}


class Template(unittest.TestCase):
    def test_the_repos_own(self):
        with tempfile.TemporaryDirectory() as d:
            m = model_dir(pathlib.Path(d), "{{ 'the repo template' }}")
            out = pathlib.Path(d) / "tok"
            self.assertEqual(pack.write_tokenizer(out, m), m / "chat_template.jinja")
            self.assertEqual((out / "chat_template.jinja").read_text(encoding="utf-8"), "{{ 'the repo template' }}")

    def test_ours_without_one(self):
        with tempfile.TemporaryDirectory() as d:
            m = model_dir(pathlib.Path(d), None)
            out = pathlib.Path(d) / "tok"
            self.assertEqual(pack.write_tokenizer(out, m), pack.TEMPLATE)
            self.assertEqual((out / "chat_template.jinja").read_text(encoding="utf-8"),
                             pack.TEMPLATE.read_text(encoding="utf-8"))


class KMap(unittest.TestCase):
    def check(self, km: dict | None, ks: dict[str, int]):
        with tempfile.TemporaryDirectory() as d:
            m = pathlib.Path(d)
            if km is not None:
                (m / "exl3_k_map.json").write_text(json.dumps(km))
            return pack.check_k_map(m, fake_st(ks))

    def test_agrees(self):
        self.assertEqual(self.check(K_MAP, {**TENSORS, "layers.0.attn_norm.weight": 0}), len(TENSORS))

    def test_no_map(self):
        self.assertIsNone(self.check(None, TENSORS))

    def test_libertaidai_mixed_precision(self):
        km = {**K_MAP, "attn_default": 5, "mtp_bits": 4,
              "shared": {"29": 4},
              "shared_overrides": {"29": {"note": "layer 29 shared is mixed 4/5; infer from trellis"}}}
        ks = {"layers.0.attn.wq_a.trellis": 6, "layers.0.attn.wkv.trellis": 6,
              "layers.0.attn.wq_b.trellis": 5, "layers.1.attn.wq_a.trellis": 5,
              "layers.29.ffn.shared_experts.w1.trellis": 4,
              "layers.29.ffn.shared_experts.w2.trellis": 5,
              "layers.29.ffn.shared_experts.w3.trellis": 4}
        for layer in (0, 1):
            for matrix in ("ffn.experts.0.w1", "ffn.experts.0.w2", "ffn.experts.0.w3"):
                ks[f"mtp.{layer}.{matrix}.trellis"] = 4
            for matrix in ("ffn.shared_experts.w1", "ffn.shared_experts.w2", "attn.wq_a",
                           "attn.wo_a.slice.0", "main_proj"):
                ks[f"mtp.{layer}.{matrix}.trellis"] = 6
        self.assertEqual(self.check(km, ks), len(ks) - 3)
        for name in ("mtp.0.ffn.experts.0.w1.trellis", "mtp.1.attn.wq_a.trellis",
                     "layers.0.attn.wkv.trellis", "layers.1.attn.wq_a.trellis"):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.check(km, {**ks, name: ks[name] - 1})

    def test_libertaidai_1214_drafter_dense_at_mtp_bits(self):
        """LibertAIDAI's 1214 quant has the drafter's dense matrices at mtp_bits (K 4), not head_bits (#1729)."""
        km = {**K_MAP, "mtp_bits": 4, "head_bits": 6}
        ks = {"head.trellis": 6, "mtp.0.ffn.experts.0.w1.trellis": 4}
        for matrix in ("ffn.shared_experts.w1", "attn.wq_a", "attn.wkv", "attn.wo_a.slice.0", "main_proj"):
            ks[f"mtp.0.{matrix}.trellis"] = 4
        self.assertEqual(self.check(km, ks), len(ks))
        for name, k in (("mtp.0.attn.wq_a.trellis", 5), ("head.trellis", 4), ("mtp.0.ffn.experts.0.w1.trellis", 6)):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.check(km, {**ks, name: k})
        with self.assertRaises(SystemExit) as e:
            self.check(km, {**ks, "mtp.0.main_proj.trellis": 5})
        self.assertIn("mtp.0.main_proj.trellis: K 5, the map 6 or 4", str(e.exception))

    def test_numeric_shared_override(self):
        km = {**K_MAP, "shared_overrides": {"0": 5}}
        ks = {"layers.0.ffn.shared_experts.w3.trellis": 5}
        self.assertEqual(self.check(km, ks), 1)
        with self.assertRaises(SystemExit):
            self.check(km, {next(iter(ks)): 6})

    def test_a_wrong_k_stops(self):
        with self.assertRaises(SystemExit) as e:
            self.check(K_MAP, {**TENSORS, "layers.1.ffn.experts.0.w2.trellis": 4})
        self.assertIn("layers.1.ffn.experts.0.w2.trellis: K 4, the map 3", str(e.exception))

    def test_another_codebook_stops(self):
        with self.assertRaises(SystemExit):
            self.check({**K_MAP, "codebook": "3inst"}, TENSORS)
        with self.assertRaises(SystemExit):
            self.check({**K_MAP, "mul1_multiplier": 1}, TENSORS)


class FakeSt:
    """SafeTensors' t and has() alone: name -> (file, dtype, shape, offset, bytes)."""
    def __init__(self, t: dict):
        self.t = t
        self.files = []

    def has(self, name: str) -> bool:
        return name in self.t


def need_st(**extra) -> FakeSt:
    """Every tensor need() asks for in a one-layer model with an Engram layer, the head as EXL3."""
    t = {}
    for n in ("attn.wq_a.trellis", "attn.wq_b.trellis", "attn.wkv.trellis", "attn.wo_b.trellis", "attn.attn_sink",
              "attn.q_norm.weight", "attn.kv_norm.weight", "attn_norm.weight", "ffn_norm.weight", "ffn.gate.weight",
              "ffn.gate.bias", "hc_attn_fn", "hc_ffn_fn", "ffn.shared_experts.w1.trellis"):
        t["layers.0." + n] = ("a", "I16", (1,), 0, 2)
    t["layers.0.engram.embed.weight"] = ("e", "F8_E4M3", (1, 1), 0, 1)
    for n in ("embed.weight", "norm.weight", "head.trellis"):
        t[n] = ("a", "BF16", (1,), 0, 2)
    t.update(extra)
    return FakeSt({k: v for k, v in t.items() if v is not None})


class Need(unittest.TestCase):
    T = {"num_hidden_layers": 1, "engram_layer_ids": [0]}

    def test_complete(self):
        self.assertEqual(pack.need(need_st(), self.T), [])

    def test_a_bf16_head(self):   # (#806: a quant that kept the head as BF16 head.weight)
        self.assertEqual(pack.need(need_st(**{"head.trellis": None, "head.weight": ("a", "BF16", (1,), 0, 2)}),
                                   self.T), [])
        self.assertEqual(pack.need(need_st(**{"head.trellis": None}), self.T), ["head.trellis"])

    def test_int4_engram_tables(self):   # (#806: a quant's own U8 + embed.scale tables, not DeepSeek's FP8)
        miss = pack.need(need_st(**{"layers.0.engram.embed.weight": ("e", "U8", (1, 1), 0, 1)}), self.T)
        self.assertEqual(len(miss), 1)
        self.assertIn("INT4 (U8)", miss[0])
        self.assertIn("47 / 48", miss[0])
        self.assertIn("DeepSeek-V4.1-Flash-1214", miss[0])   # (a 1214 quant needs 1214's tables, not 1017's)

    def test_missing_engram_tables_name_both_checkpoints(self):
        miss = pack.need(need_st(**{"layers.0.engram.embed.weight": None}), self.T)
        self.assertTrue(any("DeepSeek-V4.1-Flash-1017" in x and "1214" in x for x in miss), miss)


def experts(order: str, n: int = 3, sizes=(100, 10, 10)) -> FakeSt:
    """n experts of layer 0 in one file: 'expert' = each expert's 9 pieces back to back, 'type' = every trellis first,
    then every suh, then every svh (#806's shards)."""
    pcs = [(r, q, sizes[i]) for r in ("w1", "w3", "w2") for i, q in enumerate(("trellis", "suh", "svh"))]
    order_ = ([(e, p) for e in range(n) for p in pcs] if order == "expert"
              else [(e, p) for q in ("trellis", "suh", "svh") for e in range(n) for p in pcs if p[1] == q])
    t, off = {}, 0
    for e, (r, q, nb) in order_:
        nb = nb * 4096   # (pieces of a real size: the engine's slack is 1 MiB)
        t["layers.0.ffn.experts.%d.%s.%s" % (e, r, q)] = ("s", "I16", (320, 144, 48), off, nb)
        off += nb
    return FakeSt(t)


class TypeOrdered(unittest.TestCase):
    def test_expert_major(self):
        self.assertIsNone(pack.type_ordered(experts("expert", 40)))

    def test_by_type_stops(self):
        msg = pack.type_ordered(experts("type", 40))
        self.assertIsNotNone(msg)
        self.assertIn("layers.0.ffn.experts.0: its pieces are not together", msg)
        self.assertIn("ordered by type", msg)

    def test_mixed_layouts_are_read_by_pieces(self):   # (several layouts in a layer: the engine reads piece by piece)
        st = experts("type", 40)
        k = "layers.0.ffn.experts.1.w1.trellis"
        f, dt, sh, off, nb = st.t[k]
        st.t[k] = (f, dt, (320, 144, 32), off, nb)
        self.assertIsNone(pack.type_ordered(st))


def write_st(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]):
    """A .safetensors file: name -> (dtype, shape, bytes)."""
    h, off = {}, 0
    for name, (dt, shape, b) in tensors.items():
        h[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(b)]}
        off += len(b)
    hb = json.dumps(h).encode()
    path.write_bytes(len(hb).to_bytes(8, "little") + hb + b"".join(b for _, _, b in tensors.values()))


class DrafterExperts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = pathlib.Path(tmp.name) / "base"
        self.model.mkdir()
        self.donor = self.model.parent / "drafter.safetensors"
        self.config = {"compress_ratios": [0, 0], "num_hidden_layers": 1,
                       "dspark_block_size": 4, "dspark_n_routed_experts": 2}
        self.weights = {}
        base = {"layers.0.ffn.experts.0.w1.trellis": ("base.safetensors", "I16", (1, 2, 48), 0, 192),
                "mtp.0.ffn.shared_experts.w1.trellis": ("base.safetensors", "I16", (1, 2, 96), 192, 384)}
        for e in range(2):
            for w in ("w1", "w2", "w3"):
                prefix = f"mtp.0.ffn.experts.{e}.{w}"
                for part, dtype, shape, data in (
                    ("trellis", "I16", (1, 2, 48), bytes(192)),
                    ("suh", "F16", (16,), bytes(32)),
                    ("svh", "F16", (32,), bytes(64)),
                    ("mul1", "I32", (), pack.MUL1.to_bytes(4, "little")),
                ):
                    name = f"{prefix}.{part}"
                    self.weights[name] = (dtype, shape, data)
                    base_shape = (1, 2, 64) if part == "trellis" else shape
                    base[name] = ("base.safetensors", dtype, base_shape, 0, 256 if part == "trellis" else len(data))
        self.st = FakeSt(base)
        self.st.files = ["base.safetensors"]

    def test_only_routed_drafter_experts_change(self):
        write_st(self.donor, self.weights)
        before = self.st.t.copy()
        self.assertEqual(pack.use_drafter_experts(self.st, self.model, self.donor, self.config), 24)
        self.assertEqual(self.st.files, ["base.safetensors", "../drafter.safetensors"])
        self.assertEqual(self.st.t.keys(), before.keys())
        for name, original in before.items():
            if name in self.weights:
                dtype, shape, data = self.weights[name]
                ref, new_dtype, new_shape, off, nb = self.st.t[name]
                self.assertEqual((ref, new_dtype, new_shape, nb), ("../drafter.safetensors", dtype, shape, len(data)))
                self.assertEqual(self.donor.read_bytes()[off:off + nb], data)
            else:
                self.assertEqual(self.st.t[name], original)

    def test_incompatible_donors_fail_before_mutating_the_index(self):
        trellis = "mtp.0.ffn.experts.0.w1.trellis"
        mul1 = "mtp.0.ffn.experts.0.w1.mul1"
        before = self.st.t.copy()
        for weights, msg in (
            ({n: v for n, v in self.weights.items() if n != trellis}, "missing donor tensor"),
            ({**self.weights, "embed.weight": ("F16", (1,), bytes(2))}, "unexpected donor tensor"),
            ({**self.weights, trellis: ("I16", (1, 2, 64), bytes(256))}, "incompatible dtype, shape or byte range"),
            ({**self.weights, mul1: ("I32", (), bytes(4))}, "expected the EXL3 mul1 codebook"),
            (dict(sorted(self.weights.items(), key=lambda pair: pair[0].rsplit(".", 1)[1])),
             "repack the donor"),
        ):
            with self.subTest(msg=msg):
                write_st(self.donor, weights)
                with self.assertRaisesRegex(ValueError, msg):
                    pack.use_drafter_experts(self.st, self.model, self.donor, self.config)
                self.assertEqual(self.st.t, before)
                self.assertEqual(self.st.files, ["base.safetensors"])

    def test_cli_requires_nondefault_output_for_donor(self):
        args = ["pack.py", "--model", str(self.model), "--drafter-experts", str(self.donor)]
        for extra in ([], ["--out", str(self.model / "maya-ds4")]):
            with patch.object(sys, "argv", args + extra), patch.object(sys.stderr, "write") as err:
                with self.assertRaises(SystemExit) as failure:
                    pack.main()
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("--drafter-experts requires --out separate", err.call_args.args[0])


class MarkovNames(unittest.TestCase):
    """exllamav3 renames the drafter's markov head (turboderp's EXL3 quants): SafeTensors lists it under DeepSeek's names."""

    def test_exllamav3_names(self):
        import st
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:   # (Windows: the maps stay open)
            m = pathlib.Path(td)
            write_st(m / "model-00001-of-00001.safetensors", {
                "mtp.2.markov_head.markov_w1.weight": ("BF16", [4, 2], bytes(range(16))),
                "mtp.2.markov_head.markov_w2.weight": ("F16", [4, 2], bytes(range(16, 32))),
                "mtp.2.confidence_head.proj.weight": ("F16", [1, 4], bytes(8))})
            (m / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
                k: "model-00001-of-00001.safetensors" for k in ("mtp.2.markov_head.markov_w1.weight",
                                                                 "mtp.2.markov_head.markov_w2.weight",
                                                                 "mtp.2.confidence_head.proj.weight")}}))
            s = st.SafeTensors(m)
            self.assertEqual(sorted(s.t), ["mtp.2.confidence_head.proj.weight", "mtp.2.markov_head.embed.weight",
                                           "mtp.2.markov_head.head.weight"])
            self.assertEqual(s.t["mtp.2.markov_head.embed.weight"][1:3], ("BF16", (4, 2)))
            self.assertEqual(bytes(s.raw("mtp.2.markov_head.head.weight")), bytes(range(16, 32)))

    def test_deepseeks_own_names_unchanged(self):
        import st
        self.assertEqual(st.deepseek_name("mtp.2.markov_head.embed.weight"), "mtp.2.markov_head.embed.weight")
        self.assertEqual(st.deepseek_name("layers.0.attn.wq_a.trellis"), "layers.0.attn.wq_a.trellis")


class DenseBf16(unittest.TestCase):
    """#1734: with fp8_dense.py's maya-dense-bf16.safetensors beside the model, its index loop overwrote the parsed
    arguments (`a, b = ...`), and `a.vision` right after it stopped the pack with an AttributeError."""

    def test_the_dense_file_keeps_the_arguments(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            m = pathlib.Path(td) / "quant"
            m.mkdir()
            (m / "config.json").write_text(json.dumps({"text_config": {},
                                                       "quantization_config": {"quant_method": "exl3"}}))
            write_st(m / "model-00001-of-00001.safetensors", {"layers.0.attn.wq_a.trellis": ("I16", [2, 2], bytes(8))})
            (m / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": {"layers.0.attn.wq_a.trellis": "model-00001-of-00001.safetensors"}}))
            write_st(m / "maya-dense-bf16.safetensors", {"pad": ("BF16", [4], bytes(8)),
                                                         "layers.0.attn.wkv.weight": ("BF16", [2, 2], bytes(8))})
            v = pathlib.Path(td) / "my-vision"
            seen = {}

            class Reached(Exception):
                pass

            def stop(s, model, vdir):
                seen.update(st=s, vdir=vdir)
                raise Reached

            with patch.object(sys, "argv", ["pack.py", "--model", str(m), "--vision", str(v)]), \
                    patch.object(pack, "vision_bf16", stop):
                with self.assertRaises(Reached):
                    pack.main()
            self.assertEqual(seen["vdir"], v.resolve())
            fn, dt, shape, off, nb = seen["st"].t["layers.0.attn.wkv.weight"]
            self.assertEqual((fn, dt, shape, nb), ("maya-dense-bf16.safetensors", "BF16", (2, 2), 8))
            n = int.from_bytes((m / "maya-dense-bf16.safetensors").read_bytes()[:8], "little")
            self.assertEqual(off, 8 + n + 8)   # (after "pad": the tensor's own offsets, not the arguments')


class EngramWkvOrphan(unittest.TestCase):
    """#1729: DeepSeek's Engram shards 47 / 48 beside the model carry layers.1/14.engram.wkv.weight in FP8 and its
    F8_E8M0 scale; beside the quant's own non-FP8 wkv (F16/BF16 or an EXL3 trellis) they left a dense F8_E8M0
    orphan that --pack-info refused."""

    def main_st(self, own: dict, official: dict, dense: bool = False):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            m = pathlib.Path(td) / "quant"
            m.mkdir()
            (m / "config.json").write_text(json.dumps({"text_config": {},
                                                       "quantization_config": {"quant_method": "exl3"}}))
            write_st(m / "model-00001-of-00001.safetensors", own)
            (m / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": {k: "model-00001-of-00001.safetensors" for k in own}}))
            write_st(m / "model-00047-of-00048.safetensors", official)
            if dense:
                write_st(m / "maya-dense-bf16.safetensors", {})
            seen = {}

            class Reached(Exception):
                pass

            def stop(s, model, vdir):
                seen["st"] = s
                raise Reached

            with patch.object(sys, "argv", ["pack.py", "--model", str(m)]), \
                    patch.object(pack, "vision_bf16", stop):
                with self.assertRaises(Reached):
                    pack.main()
            return seen["st"]

    OFFICIAL = {"layers.1.engram.wkv.weight": ("F8_E4M3", [2, 2], bytes(4)),
                "layers.1.engram.wkv.scale": ("F8_E8M0", [2, 2], bytes(4))}

    def test_quant_f16_keeps_its_wkv_and_drops_the_fp8_scale(self):
        own = {"layers.1.engram.wkv.weight": ("F16", [2, 2], bytes(8)),
               "layers.1.engram.embed.weight": ("F8_E4M3", [2, 2], bytes(4))}
        s = self.main_st(own, self.OFFICIAL)
        self.assertEqual(s.t["layers.1.engram.wkv.weight"][1], "F16")
        self.assertNotIn("layers.1.engram.wkv.scale", s.t)
        self.assertEqual(s.t["layers.1.engram.embed.weight"][1], "F8_E4M3")

    def test_quant_exl3_drops_the_official_wkv_fp8_and_scale(self):
        own = {"layers.1.engram.wkv.trellis": ("I16", [2, 2], bytes(8)),
               "layers.1.engram.wkv.suh": ("F16", [2], bytes(4)),
               "layers.1.engram.wkv.svh": ("F16", [2], bytes(4)),
               "layers.1.engram.wkv.mul1": ("I32", [1], pack.MUL1.to_bytes(4, "little"))}
        s = self.main_st(own, self.OFFICIAL)
        self.assertEqual(sorted(k for k in s.t if ".engram.wkv." in k),
                         ["layers.1.engram.wkv.mul1", "layers.1.engram.wkv.suh",
                          "layers.1.engram.wkv.svh", "layers.1.engram.wkv.trellis"])

    def test_official_fp8_wkv_alone_is_kept(self):
        own = {"layers.0.attn.wq_a.trellis": ("I16", [2, 2], bytes(8))}
        s = self.main_st(own, self.OFFICIAL, dense=True)
        self.assertEqual(s.t["layers.1.engram.wkv.weight"][1], "F8_E4M3")
        self.assertEqual(s.t["layers.1.engram.wkv.scale"][1], "F8_E8M0")


class VisionBf16(unittest.TestCase):
    """#886: a quant's own vision tower in F16 (turboderp's EXL3) is replaced by a BF16 copy - DeepSeek's shard 1 in
    the folder, else vision_pack.py's folder - and a warning says what to do when neither is there."""

    QUANT = "model-00001-of-00002.safetensors"

    def model(self, root: pathlib.Path, dt: str = "F16", shard1: bool = False) -> pathlib.Path:
        m = root / "quant"
        m.mkdir()
        own = {"vision.patch_embed.proj.weight": (dt, [4, 12], bytes(96)), "aligner.w1.bias": (dt, [4], bytes(8)),
               "layers.0.attn.wq_a.trellis": ("I16", [2, 2], bytes(8))}
        write_st(m / self.QUANT, own)
        (m / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: self.QUANT for k in own}}))
        if shard1:   # (the checkpoint's patch embedding as a 4-D [hidden][3][p][p], and a name the quant lacks)
            write_st(m / pack.SHARD1, {"vision.patch_embed.proj.weight": ("BF16", [4, 3, 2, 2], bytes(range(96))),
                                       "aligner.w1.bias": ("BF16", [4], bytes(8)),
                                       "vision.norm.weight": ("BF16", [4], bytes(8))})
        return m

    def test_shard1_wins_over_the_quants_f16(self):
        import st
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            m = self.model(pathlib.Path(td), shard1=True)
            s = st.SafeTensors(m)
            self.assertEqual(s.t["vision.patch_embed.proj.weight"][:3], (self.QUANT, "F16", (4, 12)))
            line = pack.vision_bf16(s, m, m.parent / "vision")
            self.assertIn("3 tensors in BF16 from %s" % pack.SHARD1, line)   # (its whole tower)
            self.assertIn("F16", line)
            fn, dt, shape, off, nb = s.t["vision.patch_embed.proj.weight"]
            self.assertEqual((fn, dt, shape, nb), (pack.SHARD1, "BF16", (4, 12), 96))
            self.assertEqual(bytes(s.raw("vision.patch_embed.proj.weight")), bytes(range(96)))
            self.assertEqual(s.t["aligner.w1.bias"][:3], (pack.SHARD1, "BF16", (4,)))
            self.assertEqual(s.t["vision.norm.weight"][:2], (pack.SHARD1, "BF16"))   # (added as before)
            self.assertEqual(s.t["layers.0.attn.wq_a.trellis"][0], self.QUANT)          # (nothing else moves)

    def test_the_vision_folder_when_shard1_is_not_there(self):
        import st
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            m = self.model(pathlib.Path(td))
            v = pathlib.Path(td) / "vision"
            v.mkdir()
            (v / "vision.bin").write_bytes(bytes(512))
            (v / "vision.json").write_text(json.dumps({"tensors": [
                ["aligner.w1.bias", "BF16", 0, 8, [4]], ["vision.patch_embed.proj.weight", "BF16", 256, 96, [4, 12]]]}))
            s = st.SafeTensors(m)
            line = pack.vision_bf16(s, m, v)
            self.assertIn("../vision/vision.bin", line)
            self.assertIn("../vision/vision.bin", s.files)
            self.assertEqual(s.t["vision.patch_embed.proj.weight"], ("../vision/vision.bin", "BF16", (4, 12), 256, 96))
            self.assertEqual(s.t["aligner.w1.bias"], ("../vision/vision.bin", "BF16", (4,), 0, 8))

    def exl3_tower(self, root: pathlib.Path, shard1: bool = False) -> pathlib.Path:
        """turboderp's 2.25 bpw: the tower's matrices in EXL3 (.trellis / .suh / .svh / .mul1), its biases F16."""
        m = root / "quant"
        m.mkdir()
        own = {"vision.blocks.0.attn.q_proj.trellis": ("I16", [1, 1, 16], bytes(32)),
               "vision.blocks.0.attn.q_proj.suh": ("F16", [4], bytes(8)),
               "vision.blocks.0.attn.q_proj.svh": ("F16", [4], bytes(8)),
               "vision.blocks.0.attn.q_proj.mul1": ("I32", [1], bytes(4)),
               "vision.blocks.0.attn.q_proj.bias": ("F16", [4], bytes(8)),
               "vision.blocks.0.attn.k_proj.bias": ("F16", [4], bytes(8)),   # (a name DeepSeek's tower has not: wqkv)
               "layers.0.attn.wq_a.trellis": ("I16", [2, 2], bytes(8))}
        write_st(m / self.QUANT, own)
        (m / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: self.QUANT for k in own}}))
        if shard1:
            write_st(m / pack.SHARD1, {"vision.blocks.0.attn.q_proj.weight": ("BF16", [4, 4], bytes(32)),
                                       "vision.blocks.0.attn.q_proj.bias": ("BF16", [4], bytes(8))})
        return m

    def test_an_exl3_tower_from_the_vision_folder(self):
        import st
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            m = self.exl3_tower(pathlib.Path(td))
            v = pathlib.Path(td) / "vision"
            v.mkdir()
            (v / "vision.bin").write_bytes(bytes(512))
            (v / "vision.json").write_text(json.dumps({"tensors": [
                ["vision.blocks.0.attn.q_proj.bias", "BF16", 0, 8, [4]],
                ["vision.blocks.0.attn.q_proj.weight", "BF16", 64, 32, [4, 4]]]}))
            s = st.SafeTensors(m)
            line = pack.vision_bf16(s, m, v)
            self.assertIn("2 tensors in BF16 from ../vision/vision.bin", line)
            self.assertEqual(s.t["vision.blocks.0.attn.q_proj.weight"], ("../vision/vision.bin", "BF16", (4, 4), 64, 32))
            self.assertEqual(s.t["vision.blocks.0.attn.q_proj.bias"][:2], ("../vision/vision.bin", "BF16"))
            for p in (".trellis", ".suh", ".svh", ".mul1"):   # (the quant's EXL3 pieces of it: not in the pack)
                self.assertNotIn("vision.blocks.0.attn.q_proj" + p, s.t)
            self.assertNotIn("vision.blocks.0.attn.k_proj.bias", s.t)          # (the quant's own layout: left out)
            self.assertEqual(s.t["layers.0.attn.wq_a.trellis"][0], self.QUANT)   # (the model's own EXL3 stays)

    def test_an_exl3_tower_from_shard1(self):
        import st
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            m = self.exl3_tower(pathlib.Path(td), shard1=True)
            s = st.SafeTensors(m)
            line = pack.vision_bf16(s, m, None)
            self.assertIn("2 tensors in BF16 from %s" % pack.SHARD1, line)
            self.assertEqual(s.t["vision.blocks.0.attn.q_proj.weight"][:2], (pack.SHARD1, "BF16"))
            self.assertNotIn("vision.blocks.0.attn.q_proj.trellis", s.t)
            self.assertNotIn("vision.blocks.0.attn.k_proj.bias", s.t)

    def tower_1214(self, root: pathlib.Path) -> pathlib.Path:
        """A quant of DeepSeek-V4.1-Flash-1214 with its own F16 tower, and DeepSeek's 1214 shard 1 beside it: the
        aligner and the patch embedding only (1214 keeps its 32 blocks one a shard in shards 3-34)."""
        m = root / "quant"
        m.mkdir()
        own = {"vision.blocks.0.attn.qkv.weight": ("F16", [4, 4], bytes(32)),
               "vision.blocks.1.attn.qkv.weight": ("F16", [4, 4], bytes(32)),
               "aligner.w1.bias": ("F16", [4], bytes(8)),
               "layers.0.attn.wq_a.trellis": ("I16", [2, 2], bytes(8))}
        write_st(m / self.QUANT, own)
        (m / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: self.QUANT for k in own}}))
        write_st(m / pack.SHARD1, {"aligner.w1.bias": ("BF16", [4], bytes(8)),
                                   "vision.patch_embed.proj.weight": ("BF16", [4, 3, 2, 2], bytes(96))})
        return m

    def test_1214s_shard1_alone_is_not_the_tower(self):   # (#1729: it was taken as the whole tower, the blocks dropped)
        import st
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            m = self.tower_1214(pathlib.Path(td))
            s = st.SafeTensors(m)
            line = pack.vision_bf16(s, m, pathlib.Path(td) / "vision")
            self.assertIn("WARNING", line)
            self.assertIn("only part of the vision tower", line)
            self.assertIn("DeepSeek-V4.1-Flash-1214-Maya-GGUF", line)
            self.assertIn("vision.blocks.0.attn.qkv.weight", s.t)   # (nothing removed: pictures off, said)

    def test_1214s_shard1_and_the_vision_folder(self):
        import st
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            m = self.tower_1214(pathlib.Path(td))
            v = pathlib.Path(td) / "vision"
            v.mkdir()
            (v / "vision.bin").write_bytes(bytes(512))
            (v / "vision.json").write_text(json.dumps({"tensors": [
                ["vision.blocks.0.attn.qkv.weight", "BF16", 0, 32, [4, 4]],
                ["vision.blocks.1.attn.qkv.weight", "BF16", 256, 32, [4, 4]]]}))
            s = st.SafeTensors(m)
            line = pack.vision_bf16(s, m, v)
            self.assertNotIn("WARNING", line)
            self.assertEqual(s.t["vision.blocks.0.attn.qkv.weight"][:2], ("../vision/vision.bin", "BF16"))
            self.assertEqual(s.t["vision.blocks.1.attn.qkv.weight"][:2], ("../vision/vision.bin", "BF16"))
            self.assertEqual(s.t["aligner.w1.bias"][:2], (pack.SHARD1, "BF16"))

    def test_an_exl3_tower_without_a_copy_warns(self):
        import st
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            m = self.exl3_tower(pathlib.Path(td))
            s = st.SafeTensors(m)
            self.assertIn("WARNING", pack.vision_bf16(s, m, pathlib.Path(td) / "vision"))
            self.assertIn("vision.blocks.0.attn.q_proj.trellis", s.t)   # (nothing removed: pictures off, said)

    def test_a_warning_without_a_bf16_copy(self):
        import st
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            m = self.model(pathlib.Path(td))
            s = st.SafeTensors(m)
            line = pack.vision_bf16(s, m, m.parent / "vision")
            self.assertIn("WARNING", line)
            self.assertIn(pack.SHARD1, line)
            self.assertIn("DeepSeek-V4.1-Flash-1214-Maya-GGUF", line)   # (1214's tower is not 1017's shard 1)
            self.assertEqual(s.t["vision.patch_embed.proj.weight"][1], "F16")

    def test_a_bf16_tower_is_left_alone(self):
        import st
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            m = self.model(pathlib.Path(td), dt="BF16", shard1=True)
            s = st.SafeTensors(m)
            self.assertIsNone(pack.vision_bf16(s, m, None))
            self.assertEqual(s.t["vision.patch_embed.proj.weight"][:2], (self.QUANT, "BF16"))

    def test_flat_patch(self):
        self.assertEqual(pack.flat_patch("vision.patch_embed.proj.weight", (1024, 3, 14, 14)), (1024, 588))
        self.assertEqual(pack.flat_patch("vision.patch_embed.proj.weight", (1024, 588)), (1024, 588))
        self.assertEqual(pack.flat_patch("aligner.w1.weight", (2, 3, 4)), (2, 3, 4))


class DrafterGGUF(unittest.TestCase):
    """--drafter: a GGUF-style DSpark drafter (.json beside its .bin) referenced into an EXL3 pack with no mtp.* layers."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.model = self.root / "quant"
        self.model.mkdir()
        self.drafter_dir = self.root / "drafter"
        self.drafter_dir.mkdir()
        self.dj = self.drafter_dir / "dspark-xs2.json"
        self.dbin = self.drafter_dir / "dspark-xs2.bin"
        self.dbin.write_bytes(bytes(6400))
        self.dinfo = {"from": "dspark.bin", "experts": "IQ2_XXS", "dense": "Q8_0", "tensors": [
            ["mtp.0.attn.attn_sink", "F32", 0, 256, [64]],
            ["mtp.0.attn.q_norm.weight", "BF16", 256, 1024, [512]],
            ["mtp.0.attn.wo_a.weight", "Q8_0", 1280, 4096, [16, 8]],
            ["mtp.1.ffn.experts.0.w1.weight", "IQ2_XXS", 5376, 1024, [4, 2]],
        ]}
        self.dj.write_text(json.dumps(self.dinfo))
        self.config = {"text_config": {"num_hidden_layers": 1, "engram_layer_ids": [], "o_groups": 8},
                       "quantization_config": {"quant_method": "exl3"}}
        (self.model / "config.json").write_text(json.dumps(self.config))
        self.tensors = {}
        need_names = ("attn.wq_a.trellis", "attn.wq_b.trellis", "attn.wkv.trellis", "attn.wo_b.trellis",
                      "attn.attn_sink", "attn.q_norm.weight", "attn.kv_norm.weight", "attn_norm.weight",
                      "ffn_norm.weight", "ffn.gate.weight", "ffn.gate.bias", "hc_attn_fn", "hc_ffn_fn",
                      "ffn.shared_experts.w1.trellis")
        for n in need_names:
            dt, shape = ("I16", [2, 2]) if n.endswith(".trellis") else ("BF16", [2])
            self.tensors["layers.0." + n] = (dt, shape, bytes(8 if dt == "I16" else 4))
        for n in ("embed.weight", "norm.weight"):
            self.tensors[n] = ("BF16", [2], bytes(4))
        self.tensors["head.trellis"] = ("I16", [2, 2], bytes(8))
        shard = "model-00001-of-00001.safetensors"
        write_st(self.model / shard, self.tensors)
        (self.model / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {k: shard for k in self.tensors}}))
        self.st = FakeSt({k: (shard, dt, tuple(shape), self._off(k), len(b))
                          for k, (dt, shape, b) in self.tensors.items()})
        self.st.files = [shard]
        self.t = self.config["text_config"]

    def _off(self, name: str) -> int:
        h = {}
        off = 0
        for k, (dt, shape, b) in self.tensors.items():
            h[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(b)]}
            off += len(b)
        base = 8 + len(json.dumps(h).encode())
        off = base
        for k, (_, _, b) in self.tensors.items():
            if k == name:
                return off
            off += len(b)
        raise KeyError(name)

    def run_main(self, *extra: str) -> str:
        buf = io.StringIO()
        argv = ["pack.py", "--model", str(self.model), *extra]
        with patch.object(sys, "argv", argv), patch.object(pack, "write_engram", return_value=(0, 0)), \
                patch.object(pack, "write_tokenizer", return_value=self.model / "chat_template.jinja"), \
                contextlib.redirect_stdout(buf):
            pack.main()
        return buf.getvalue()

    def test_adds_every_tensor_at_the_bins_path_and_slices_wo_a(self):
        out = self.root / "with-drafter"
        said = self.run_main("--drafter", str(self.dj), "--out", str(out))
        self.assertIn("DSpark: 11 tensors (IQ2_XXS) from ../drafter/dspark-xs2.bin", said)
        lines = (out / "tensors.txt").read_text().splitlines()
        self.assertIn("file 1 ../drafter/dspark-xs2.bin", lines)
        want = [
            "t mtp.0.attn.attn_sink F32 1 0 256 64",
            "t mtp.0.attn.q_norm.weight BF16 1 256 1024 512",
            "t mtp.1.ffn.experts.0.w1.weight IQ2_XXS 1 5376 1024 4 2",
        ] + [f"t mtp.0.attn.wo_a.slice.{i}.weight Q8_0 1 {1280 + i * 512} 512 2 8" for i in range(8)]
        for line in want:
            self.assertIn(line, lines, line)
        self.assertFalse(any(l.startswith("t mtp.0.attn.wo_a.weight ") for l in lines))   # (split, not whole)

    def test_packing_without_a_drafter_is_unchanged(self):
        out = self.run_main("--out", str(self.root / "plain"))
        lines = (self.root / "plain" / "tensors.txt").read_text().splitlines()
        shard = "model-00001-of-00001.safetensors"
        expected = [f"file 0 {shard}"] + [
            f"t {k} {dt} 0 {self._off(k)} {len(b)} " + " ".join(map(str, shape))
            for k, (dt, shape, b) in self.tensors.items()]
        self.assertEqual(lines, expected)
        self.assertFalse(any("mtp." in line or "dspark" in line for line in lines))
        # (two runs write the same bytes; nothing the new flag touches when it is absent)
        self.run_main("--out", str(self.root / "plain2"))
        for name in ("tensors.txt", "ds4.txt"):
            self.assertEqual((self.root / "plain" / name).read_bytes(), (self.root / "plain2" / name).read_bytes())

    def test_use_drafter_rejects_bad_drafters_without_mutating_the_pack(self):
        before_t, before_files = dict(self.st.t), list(self.st.files)
        cases = []
        missing_json, missing_bin = self.root / "none.json", self.root / "none.bin"
        cases.append((missing_json, "no such file"))
        orphan = self.drafter_dir / "orphan.json"
        orphan.write_text(json.dumps(self.dinfo))
        cases.append((orphan, "its .bin is missing"))
        spaced = self.root / "with space" / "dspark.json"
        spaced.parent.mkdir()
        (spaced.parent / "dspark.bin").write_bytes(bytes(6400))
        spaced.write_text(json.dumps(self.dinfo))
        cases.append((spaced, "whitespace"))
        bad = self.root / "bad"
        bad.mkdir()
        (bad / "dspark.bin").write_bytes(bytes(6400))
        for tensors, msg in (
            ([["layers.0.attn.wo_a.weight", "F32", 0, 256, [64]]], "not a mtp.* tensor"),
            ([["mtp.0.attn.attn_sink", "F32", 0, 9000, [64]]], "outside"),
            ([["mtp.0.attn.attn_sink", "F32", 0, 256, [64]],
              ["mtp.0.attn.attn_sink", "F32", 256, 256, [64]]], "duplicate tensor"),
            ([["mtp.0.attn.attn_sink", "F32", 0, 256]], "malformed tensor entry"),
            ([["mtp.0.attn.attn_sink", "F32", -1, 256, [64]]], "outside"),
            ([["mtp.0.attn.attn_sink", "Q9_UNKNOWN", 0, 256, [64]]], "not a dtype the engine reads"),
            ([], "lists no tensors"),
        ):
            j = bad / f"dspark{len(cases)}.json"
            j.with_suffix(".bin").write_bytes(bytes(6400))
            j.write_text(json.dumps({"tensors": tensors}))
            cases.append((j, msg))
        for j, msg in cases:
            with self.subTest(msg=msg):
                with self.assertRaisesRegex(ValueError, msg):
                    pack.use_drafter(self.st, self.model, j, self.t)
                self.assertEqual(self.st.t, before_t)
                self.assertEqual(self.st.files, before_files)
        # (base already carries mtp.*: a donor for EXL3 mtp.* layers, not --drafter)
        st = FakeSt({**self.st.t, "mtp.0.ffn.experts.0.w1.trellis": ("x", "I16", (1,), 0, 2)})
        st.files = list(self.st.files)
        with self.assertRaisesRegex(ValueError, "already has mtp.*"):
            pack.use_drafter(st, self.model, self.dj, self.t)
        self.assertNotIn("mtp.0.attn.attn_sink", st.t)

    def test_cross_drive_is_refused(self):   # (Windows: relpath raises when the .bin is on another drive)
        with patch.object(pack.os.path, "relpath", side_effect=ValueError("different drives")), \
                self.assertRaisesRegex(ValueError, "must be on the model's drive"):
            pack.use_drafter(self.st, self.model, self.dj, self.t)

    def test_cli_drafter_and_donor_are_mutually_exclusive(self):
        donor = self.root / "donor.safetensors"
        donor.write_bytes(bytes(8))
        argv = ["pack.py", "--model", str(self.model), "--drafter", str(self.dj),
                "--drafter-experts", str(donor)]
        with patch.object(sys, "argv", argv), patch.object(sys.stderr, "write") as err:
            with self.assertRaises(SystemExit) as failure:
                pack.main()
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("--drafter and --drafter-experts are mutually exclusive", err.call_args.args[0])

    def test_cli_reports_an_in_bounds_error(self):
        bad = self.root / "badjson"
        bad.mkdir()
        (bad / "dspark.bin").write_bytes(bytes(16))
        j = bad / "dspark.json"
        j.write_text(json.dumps({"tensors": [["mtp.0.attn.attn_sink", "F32", 0, 256, [64]]]}))
        with patch.object(sys, "argv", ["pack.py", "--model", str(self.model), "--drafter", str(j),
                                        "--out", str(self.root / "bad-out")]):
            with self.assertRaises(SystemExit) as failure:
                pack.main()
        self.assertIn("outside", str(failure.exception))


if __name__ == "__main__":
    unittest.main()
