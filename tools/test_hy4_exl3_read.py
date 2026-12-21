"""tools/hy4/exl3_read.py on made-up models of a few MB: every tensor found at its bytes, and every way a file can be wrong
refused with the tensor's name.

    python -m unittest tools.test_hy4_exl3_read
"""
from __future__ import annotations

import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "hy4"))
import exl3_read as R  # noqa: E402

# three layers: a dense one, one with an indexer, one with a window and twice the heads.  kv_a: 96 outputs, stored as 128
GEO = dict(arch="hy_v4_flash", n_layer=3, n_embd=256, n_vocab=384, n_ff=384, n_dense_lead=1, n_expert=12, n_ff_exp=128,
           n_expert_shared=1, n_expert_latent=256, q_lora=128, kv_lora=64, k_mla=64, v_mla=128, rope_dim=32, ix_heads=2,
           ix_dim=32, ix_kpool=4, hc=4, heads="2,2,4", swa="0,0,1", indexer="1,1,0")
X5 = "model.layers.1.mlp.experts.5."


def exl3(name: str, k: int, n: int, bits: float, fill: int) -> list:
    """A matrix's four tensors, in the order exllamav3 writes them."""
    s = -(-n // 128) * 128
    svh = struct.pack("<e", 1.0 + fill) * n + b"\0\x80" * (s - n)      # (the padding's scales: -0.0)
    shape = [k // 16, s // 16, int(16 * bits)]
    return [(name + ".suh", "F16", [k], struct.pack("<e", 2.0 + fill) * k), (name + ".svh", "F16", [s], svh),
            (name + ".mul1", "I32", [], struct.pack("<i", 1)),
            (name + ".trellis", "I16", shape, bytes([fill]) * (shape[0] * shape[1] * shape[2] * 2))]


def model(bits=lambda il, role: 2.5, dense=6, experts=True) -> dict:
    """name -> [type, shape, bytes], in the order of the file.  Written out by hand, not with the reader's own table."""
    t, E = [], 256

    def f(name, *shape, dtype="BF16"):
        n = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
        for x in shape:
            n *= x
        t.append((name, dtype, list(shape), bytes([len(t) % 251]) * n))
    f("model.embed_tokens.weight", 384, E)
    f("model.norm.weight", E)
    f("model.hc_head.hc_head_fn", 4, 4 * E, dtype="F32")
    f("model.hc_head.hc_head_base", 4, dtype="F32")
    f("model.hc_head.hc_head_scale", 1, dtype="F32")
    t += exl3("lm_head", E, 384, dense, 3)
    for il, H in enumerate((2, 2, 4)):
        h = "model.layers.%d." % il
        a, m = h + "self_attn.", h + "mlp."
        for x in ("input_layernorm", "post_attention_layernorm", "self_attn.post_proj_norm",
                  "mlp.combine_output_norm" if il else "mlp.post_fc2_norm"):
            f(h + x + ".weight", E)
        f(a + "q_a_layernorm.weight", 128)
        f(a + "kv_a_layernorm.weight", 64)
        f(a + "learnable_sink_param", H, dtype="F32")
        f(a + "kv_b_proj.weight", H * 160, 64, dtype="F16")
        for x in ("hc_attn_layer", "hc_mlp_layer"):
            f(h + x + ".hc_pre.hc_fn", 8, 4 * E, dtype="F32")
            f(h + x + ".hc_pre.hc_base", 8, dtype="F32")
            f(h + x + ".hc_pre.hc_scale", 2, dtype="F32")
        for x, k, n in (("q_a_proj", E, 128), ("q_b_proj", 128, H * 64), ("kv_a_proj_with_mqa", E, 96),
                        ("linear_gate", E, H * 128), ("o_proj", H * 128, E)):
            t += exl3(a + x, k, n, dense, 4)
        if il < 2:
            x = a + "compressed_indexer."
            f(x + "query_projection.weight", 64, 128)
            f(x + "token_key_projection.weight", 32, E)
            f(x + "head_weight_projection.weight", 2, E)
            f(x + "token_key_norm.weight", 32)
            f(x + "key_value_projection.weight", 32, 32, dtype="F32")
            f(x + "key_gate_projection.weight", 32, 32, dtype="F32")
            f(x + "key_norm.weight", 32, dtype="F32")
            f(x + "intra_group_ape", 4, 32, dtype="F32")
        if il == 0:
            for r, k, n in (("gate", E, 384), ("up", E, 384), ("down", 384, E)):
                t += exl3(m + r + "_proj", k, n, dense, 5)
            continue
        f(m + "gate.weight", 12, E, dtype="F16")
        f(m + "gate.e_score_correction_bias", 12, dtype="F32")
        for x, k, n in (("routed_expert_down_proj", E, 256), ("routed_expert_up_proj", 256, E),
                        ("shared_experts.gate_proj", E, 128), ("shared_experts.up_proj", E, 128),
                        ("shared_experts.down_proj", 128, E)):
            t += exl3(m + x, k, n, dense, 6)
        for e in sorted(range(12), key=str) if experts else ():         # (text order: 0, 1, 10, 11, 2 ...)
            for r, k, n in (("down", 128, 256), ("gate", 256, 128), ("up", 256, 128)):
                t += exl3(m + "experts.%d.%s_proj" % (e, r), k, n, bits(il, r), 10 + e)
    return {n: [d, s, b] for n, d, s, b in t}


def write(path: pathlib.Path, tensors: dict, edit=None):
    """One file; `edit` changes its header before it is written.  The header's length is odd, as it is in real files."""
    h, at = {"__metadata__": {"format": "pt"}}, 0
    for name, (dtype, shape, b) in tensors.items():
        h[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(b)]}
        at += len(b)
    if edit:
        edit(h)
    j = json.dumps(h).encode()
    j += b" " * (1 + len(j) % 2)
    path.write_bytes(struct.pack("<Q", len(j)) + j + b"".join(b for *_, b in tensors.values()))


def folder(path: pathlib.Path, tensors: dict, edit=None, index=None) -> pathlib.Path:
    """Two files (the second from layer 2 on) and their index."""
    path.mkdir()
    second = {n for n in tensors if n.startswith("model.layers.2.")}
    parts = {"a.safetensors": {n: v for n, v in tensors.items() if n not in second},
             "b.safetensors": {n: v for n, v in tensors.items() if n in second}}
    for f, x in parts.items():
        write(path / f, x, edit if f[0] == "a" else None)
    said = {n: f for f, x in parts.items() for n in x}
    if index:
        index(said)
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": said}))
    return path


class Exl3Read(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir, self.n = pathlib.Path(tmp.name), 0
        self.geo = self.dir / "hy4.txt"
        self.geo.write_text("".join("%s %s\n" % x for x in GEO.items()))

    def put(self, tensors: dict, **k) -> pathlib.Path:
        self.n += 1
        return folder(self.dir / ("m%d" % self.n), tensors, **k)

    def read(self, tensors: dict, **k) -> R.Model:
        return R.read_model(self.geo, self.put(tensors, **k))

    def refused(self, tensors: dict, *said: str, only=True, **k):
        with self.assertRaises(R.PackError) as e:
            self.read(tensors, **k)
        for s in said:
            self.assertIn(s, str(e.exception))
        if only:
            self.assertEqual(len(e.exception.problems), 1, str(e.exception))

    def bytes_of(self, t: R.Tensor) -> bytes:
        return t.file.read_bytes()[t.offset:t.offset + t.bytes]

    # ---- right models
    def test_every_tensor_is_found_at_its_bytes(self):
        t = model()
        m = self.read(t)
        self.assertEqual(m.left, ())
        self.assertEqual(sorted(m.layers), [1, 2])
        seen = set()
        for ours, (theirs, ne) in R.wanted(R.read_geometry(self.geo))[0].items():
            if ours.endswith("attn_kv_b"):
                k, v = (m.floats[ours[:-4] + x] for x in ("k_b.weight", "v_b.weight"))
                H = 4 if ours.startswith("blk.2") else 2
                self.assertEqual((k.ne, k.rows, v.ne, v.rows), ((32, 64, H), (0, 32), (64, 128, H), (32, 128)))
                self.assertEqual(k.tensor, v.tensor)
                got = k.tensor
            else:
                got = m.floats[ours].tensor
                self.assertEqual(m.floats[ours].ne, ne)
            self.assertEqual(self.bytes_of(got), t[theirs][2], theirs)
            seen.add(theirs)
        for ours, (theirs, (k, n)) in R.wanted(R.read_geometry(self.geo))[1].items():
            x = m.mats[ours]
            self.assertEqual((x.k, x.n, x.k2), (k, n, 12), ours)
            for part in ("trellis", "suh", "svh"):
                self.assertEqual(self.bytes_of(getattr(x, part)), t[theirs + "." + part][2], theirs)
            seen |= {theirs + s for s in (".trellis", ".suh", ".svh", ".mul1")}
        for il, layer in m.layers.items():
            self.assertEqual((layer.k2, len(layer.experts)), ((5, 5, 5), 12))
            for e, x in enumerate(layer.experts):            # (by number, whatever the file's order)
                data = x.file.read_bytes()[x.offset:x.offset + x.bytes]
                for r, at in zip(R.ROLES, x.at):
                    self.assertEqual(at[0] % 4, 0)
                    for part, a in zip(("trellis", "suh", "svh"), at):
                        name = "model.layers.%d.mlp.experts.%d.%s_proj.%s" % (il, e, r, part)
                        self.assertEqual(data[a:a + len(t[name][2])], t[name][2], name)
                        seen |= {name, name.rsplit(".", 1)[0] + ".mul1"}
        self.assertEqual(seen, set(t))                       # (nothing in the files that was not looked at)

    def test_the_experts_alone(self):
        """The matrices beside them at any bitrate, or missing: said, not refused.  The experts keep every check."""
        def alone(t, **k):
            return R.read_experts(self.geo, self.put(t, **k))

        def refused(t, said, **k):
            with self.assertRaises(R.PackError) as e:
                alone(t, **k)
            self.assertIn(said, str(e.exception))
        whole = self.read(model())
        for dense in (4, 5, 8):                  # (a whole model of these is refused: the dense kernels take K 2, 2.5, 3, 6)
            t = model(dense=dense)
            m = alone(t)
            for il, layer in m.layers.items():   # (each at its own bytes, wherever the others' sizes moved it)
                self.assertEqual(len(layer.experts), 12)
                for e, x in enumerate(layer.experts):
                    data = x.file.read_bytes()[x.offset:x.offset + x.bytes]
                    for r, at in zip(R.ROLES, x.at):
                        for part, o in zip(("trellis", "suh", "svh"), at):
                            want = t["model.layers.%d.mlp.experts.%d.%s_proj.%s" % (il, e, r, part)][2]
                            self.assertEqual(data[o:o + len(want)], want)
            self.assertEqual({il: y.k2 for il, y in m.layers.items()}, {1: (5, 5, 5), 2: (5, 5, 5)})
            self.assertEqual(set(m.skipped), {n for n in t if ".experts." not in n})
            self.assertEqual({k for k in m.skipped.values() if k}, {2 * dense})
            self.assertIn("matrices at K %d" % dense, R.skipped_text(m))
            with self.assertRaises(R.PackError):
                self.read(t)
        self.assertEqual([y.k2 for y in whole.layers.values()], [y.k2 for y in alone(model()).layers.values()])
        t = model(dense=4)                       # one of them missing, one kept unquantized, one quantized that ours has as floats
        del t["model.layers.1.self_attn.o_proj.suh"]
        for x in ("trellis", "suh", "svh", "mul1"):
            del t["lm_head." + x]
        t["lm_head.weight"] = ["F16", [384, 256], bytes(384 * 256 * 2)]
        del t["model.layers.1.self_attn.kv_b_proj.weight"]
        t.update({n: [d, s, b] for n, d, s, b in exl3("model.layers.1.self_attn.kv_b_proj", 128, 384, 8, 1)})
        self.assertNotIn("form", R.skipped_text(alone(t)))
        t["model.embed_tokens.signs"] = ["I16", [4, 4], bytes(32)]           # (a packed embedding)
        m = alone(t)
        self.assertEqual(len(m.layers[1].experts), 12)
        self.assertIn("does not know: model.embed_tokens.signs", R.skipped_text(m))
        for bits in (3.5, 4, 1, 6):              # the experts' own bitrate: what the engine does not take is refused
            refused(model(lambda il, role: bits), "the kernels take K 1.5, 2, 2.5, 3 here")
        refused(model(lambda il, role: 3.5 if il == 2 else 2.5), "model.layers.2.mlp.experts.0.gate_proj: 56 words a tile")
        t = model(dense=4)
        del t[X5 + "up_proj.svh"]
        refused(t, X5 + "up_proj.svh: missing")
        t = model(dense=4)
        t["model.layers.1.mlp.something.weight"] = ["F32", [1], b"1234"]
        refused(t, "model.layers.1.mlp.something.weight: not a tensor of this model")

        def longer(h):
            h["model.layers.1.self_attn.o_proj.suh"]["shape"][0] += 1
        refused(model(dense=4), "o_proj.suh:", edit=longer)      # (a file whose header is wrong is not taken at all)

    def test_a_matrix_stored_wider_than_it_is(self):
        x = self.read(model()).mats["blk.1.attn_kv_a_mqa.weight"]
        self.assertEqual((x.n, x.stored, x.trellis.shape), (96, 128, (16, 8, 96)))
        t = model()
        svh = t["model.layers.1.self_attn.kv_a_proj_with_mqa.svh"]
        svh[2] = svh[2][:-2] + struct.pack("<e", 1.0)
        self.refused(t, "layers.1.self_attn.kv_a_proj_with_mqa.svh: not 0 behind output 96")

    def test_bitrates(self):
        for k in (2, 2.5, 3):
            m = self.read(model(lambda il, role: k))
            self.assertEqual({x.k2 for x in m.layers.values()}, {(int(2 * k),) * 3})
        m = self.read(model(lambda il, role: 3 if il == 1 else 2 if role == "down" else 2.5))    # (by layer, and down alone)
        self.assertEqual([m.layers[il].k2 for il in (1, 2)], [(6, 6, 6), (5, 5, 4)])

    def test_the_other_matrices_from_a_folder_of_their_own(self):
        plain = {k: v for k, v in model(dense=2.5).items() if not k.startswith("lm_head.")}
        plain["lm_head.weight"] = ["F16", [384, 256], bytes(384 * 256 * 2)]
        a = self.put(plain)
        mats = {k: v for k, v in model(experts=False).items() if k.endswith((".trellis", ".suh", ".svh", ".mul1"))}
        b = self.put(mats)
        m = R.read_model(self.geo, a, b)
        self.assertEqual({x.k2 for x in m.mats.values()}, {12})
        self.assertEqual({x.trellis.file.parent for x in m.mats.values()}, {b})
        self.assertIn("output.weight", m.mats)
        self.assertNotIn("output.weight", m.floats)
        self.assertEqual({x.tensor.file.parent for x in m.floats.values()}, {a})
        self.assertEqual({e.file.parent for x in m.layers.values() for e in x.experts}, {a})
        for more, said in (({"model.norm.weight": plain["model.norm.weight"]}, "model.norm.weight: not a tensor"),
                           ({"lm_head.weight": plain["lm_head.weight"]}, "lm_head.weight: not a tensor"),
                           ({X5 + "down_proj.mul1": plain[X5 + "down_proj.mul1"]}, X5 + "down_proj.mul1: not a tensor")):
            with self.subTest(said), self.assertRaisesRegex(R.PackError, said):
                R.read_model(self.geo, a, self.put({**mats, **more}))
        del mats["lm_head.suh"]
        with self.assertRaisesRegex(R.PackError, "lm_head.suh: missing"):
            R.read_model(self.geo, a, self.put(mats))
        with self.assertRaisesRegex(R.PackError, "%s: .*model.embed_tokens.weight: missing" % b.name):
            R.read_model(self.geo, b)

    # ---- wrong ones
    def test_a_missing_tensor(self):
        for name in model():
            if "experts." not in name or name.startswith((X5, "model.layers.1.mlp.shared")):
                with self.subTest(name):
                    t = model()
                    del t[name]
                    self.refused(t, name + ": missing")

    def test_a_tensor_nobody_asked_for(self):
        for name in ("model.layers.3.input_layernorm.weight", "model.layers.1.mlp.experts.12.gate_proj.suh", "lm_head.bias",
                     "model.layers.2.self_attn.compressed_indexer.key_norm.weight", X5 + "gate_proj.mcg"):
            with self.subTest(name):
                self.refused({**model(), name: ["F32", [1], bytes(4)]}, name + ": not a tensor of this model")

    def test_a_wrong_type_or_shape(self):
        for name, dtype, shape, said in (
                ("model.norm.weight", "I16", [256], "I16, F32 or F16 or BF16 expected"),
                ("model.norm.weight", "BF16", [2, 128], "shape [2, 128], [256] expected"),
                ("model.layers.2.self_attn.kv_b_proj.weight", "F16", [64, 640], "shape [64, 640], [640, 64] expected"),
                ("lm_head.trellis", "I16", [24, 16, 96], "shape [24, 16, 96], [16, 24, 96] expected"),
                ("lm_head.trellis", "F16", [16, 24, 96], "F16, I16 expected"),
                ("lm_head.suh", "BF16", [256], "BF16, F16 expected"),
                (X5 + "up_proj.trellis", "I16", [8, 16, 40], "shape [8, 16, 40], [16, 8, 40] expected")):
            with self.subTest(name=name, dtype=dtype, shape=shape):
                t = model()
                t[name][:2] = dtype, shape
                self.refused(t, name + ": " + said)

    def test_a_matrix_that_is_not_quantized(self):
        n = "model.layers.0.self_attn.q_a_proj"
        t = {k: v for k, v in model().items() if not k.startswith(n + ".")}
        t[n + ".weight"] = ["F16", [128, 256], bytes(128 * 256 * 2)]
        self.refused(t, n + ".weight: not quantized")

    def test_a_head_that_is_not_quantized(self):
        def plain(t, shape, dtype="F16"):
            t = {k: v for k, v in t.items() if not k.startswith("lm_head.")}
            t["lm_head.weight"] = [dtype, shape, bytes(2 * shape[0] * shape[1])]
            return t
        m = R.read_model(self.geo, self.put(plain(model(), [384, 256])))
        self.assertNotIn("output.weight", m.mats)
        self.assertEqual((m.floats["output.weight"].ne, m.floats["output.weight"].tensor.dtype), ((256, 384), "F16"))
        self.refused(plain(model(), [256, 384]), "lm_head.weight: shape [256, 384], [384, 256] expected")
        self.refused(plain(model(), [384, 256], "I16"), "lm_head.weight: I16")
        self.refused({k: v for k, v in model().items() if not k.startswith("lm_head.")}, "lm_head.trellis: missing", only=False)

    def test_bitrates_the_kernels_do_not_take(self):
        def one(bits, role="gate"):
            t = model()
            k, n = (128, 256) if role == "down" else (256, 128)
            for name, *v in exl3(X5 + role + "_proj", k, n, bits, 1):
                t[name] = v
            return t
        self.refused(one(4), X5 + "gate_proj: 64 words a tile (K 4), the kernels take K 1.5, 2, 2.5, 3 here")
        self.refused(one(2.25), X5 + "gate_proj: 36 words a tile (K 2.25), the")
        self.refused(one(3), X5[:-1] + ": K 3 / 2.5 / 2.5, gate and up have to share theirs")
        self.refused(one(3, "down"), X5[:-1] + ": K 2.5 / 2.5 / 3, the layer's first has 2.5 / 2.5 / 2.5")
        self.refused(model(dense=5), "lm_head: 80 words a tile (K 5), the kernels take K 2, 2.5, 3, 6 here", only=False)

    def test_an_expert_in_two_pieces(self):
        t = model()
        x = t.pop(X5 + "up_proj.trellis")
        self.refused({**t, X5 + "up_proj.trellis": x}, X5[:-1] + ": its parts are not one piece", only=False)

    def test_files_that_are_not_whole(self):
        d = self.put(model())
        whole = (d / "b.safetensors").read_bytes()
        for data, said in ((whole[:-1], "its tensors end at"), (whole + b"\0", "its tensors end at"),
                           (whole[:100], "cut off in its header"), (b"", "not a safetensors file"),
                           (whole[:8] + b"[" + whole[9:], "header:")):
            (d / "b.safetensors").write_bytes(data)
            with self.subTest(said=said, n=len(data)), self.assertRaisesRegex(R.PackError, "b.safetensors: .*" + said):
                R.read_model(self.geo, d)

    def test_headers_that_do_not_add_up(self):
        def shift(name, a, b):
            def edit(h):
                o = h[name]["data_offsets"]
                h[name]["data_offsets"] = [o[0] + a, o[1] + b]
            return edit
        t, n = model(), "model.norm.weight"
        self.refused(t, n + ": 510 bytes for BF16 [256]", edit=shift(n, 0, -2), only=False)
        self.refused(t, n + ": begins at", edit=shift(n, 2, 2), only=False)                  # (a hole, then an overlap)
        self.refused(t, n + ": unknown type Q9", edit=lambda h: h[n].update(dtype="Q9"))

    def test_the_index_and_the_files(self):
        n = "model.norm.weight"
        self.refused(model(), n + ": in a.safetensors, the index says b.safetensors", index=lambda x: x.update({n: "b.safetensors"}))
        self.refused(model(), n + ": in a.safetensors, the index says nothing of it", index=lambda x: x.pop(n))
        self.refused(model(), "gone.weight: in the index, not in a.safetensors", index=lambda x: x.update({"gone.weight": "a.safetensors"}))
        self.refused(model(), "c.safetensors: in the index, not in the folder", index=lambda x: x.update({"y": "c.safetensors"}))
        d = self.put(model())
        write(d / "c.safetensors", {n: model()[n]})
        with self.assertRaises(R.PackError) as e:
            R.read_model(self.geo, d)
        self.assertIn("c.safetensors: in the folder, not in the index", str(e.exception))
        self.assertIn(n + ": in a.safetensors and in c.safetensors", str(e.exception))

    def test_the_engram_tables_in_a_file_the_index_does_not_name(self):
        n, extra = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight", ["I8", [4], bytes(4)]
        for names, said in (([n], {}), ([n, "x.weight"], {}), ([n], {n: "a.safetensors"}), ([], {})):
            d = self.put(model(), index=lambda x: x.update(said))
            write(d / "engram.safetensors", {k: extra for k in names})
            with self.subTest(names=names, said=said):
                if names == [n] and not said:
                    self.assertIn(n, R.read_model(self.geo, d).left)
                    continue
                with self.assertRaises(R.PackError) as e:
                    R.read_model(self.geo, d)
                self.assertIn(n + ": in engram.safetensors, the index says a.safetensors" if said else
                              "engram.safetensors: in the folder, not in the index", str(e.exception))

    def test_the_engram_tables_left_out_though_the_index_names_them(self):
        n = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
        want = R.read_model(self.geo, self.put(model()))
        got = R.read_model(self.geo, self.put(model(), index=lambda x: x.update({n: "engram.safetensors"})))
        self.assertEqual(sorted(got.left), sorted(want.left))
        self.refused(model(), "c.safetensors: in the index, not in the folder",         # (one other tensor in it: needed)
                     index=lambda x: x.update({n: "c.safetensors", "y": "c.safetensors"}))

    def test_a_geometry_without_a_number(self):
        for k in GEO:
            self.geo.write_text("".join("%s %s\n" % x for x in GEO.items() if x[0] != k))
            with self.subTest(k), self.assertRaisesRegex(R.PackError, k):
                R.read_geometry(self.geo)

    def test_the_command(self):
        def run(d):
            return subprocess.run([sys.executable, str(HERE / "hy4" / "exl3_read.py"), "--geometry", str(self.geo),
                                   "--experts", str(d)], capture_output=True, text=True)
        p = run(self.put(model()))
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        self.assertIn("experts: K 2.5 / 2.5 / 2.5 (gate / up / down) in 2 layers\n24 experts", p.stdout)
        t = model()
        del t["model.norm.weight"]
        p = run(self.put(t))
        self.assertEqual((p.returncode, p.stdout), (1, ""))
        self.assertIn("model.norm.weight: missing", p.stderr)


if __name__ == "__main__":
    unittest.main()
