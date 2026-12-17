"""tools/hy4/exl3_read.py - reads the headers of an EXL3 (exllamav3) Hy4-flash model and checks every tensor in them.

    python tools/hy4/exl3_read.py --geometry <a maya-hy4 pack>/hy4.txt --experts <EXL3 folder> [--dense <EXL3 folder>]
                                  [--experts-only]

The first half of a packer: it says where each of the engine's tensors lies, and writes nothing. --experts is a whole
model, --dense (optional) one of the matrices beside the routed experts alone, taken instead of the model's (a 6-bit
set beside 2.5-bit experts; the unquantized tensors stay the whole model's). The shapes come from the geometry of a
GGUF pack of the same model (tools/hy4/pack_gguf.py), not from the files.  --experts-only: the routed experts are all that is
taken (pack_exl3.py); the model's other tensors may have any bitrate, or be missing, and are listed in `skipped`.

Checked: the files against the folder's index (each tensor once, where the index says; a file the index does not name may
hold only what stays in GGUF files, as the Engram tables' does), each tensor's bytes against its
type and shape, the tensors against the file's end (no hole, no overlap, nothing cut off), each shape against the geometry,
each bitrate against what the kernels take.  A tensor that is missing, one nobody asked for, and an unknown type are errors
with their names; nothing is replaced by a default.  What stays in GGUF files (Engram, the DFly2 drafter, the vision tower)
is listed in `left`, not read.

Values are not read, with one exception: kv_a_proj_with_mqa is stored wider than it is (sides are multiples of 128), and
the output scales of the columns behind its end have to be 0.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys
from typing import NamedTuple

SIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
FLOATS = ("F32", "F16", "BF16")
ROLES = ("gate", "up", "down")
PARTS = ("trellis", "suh", "svh", "mul1", "weight", "bias")   # the parts of a matrix this reader knows ...
OWN = ("_param", "_fn", "_base", "_scale", "_correction_bias", "_ape")   # ... and the tensors of Hy4-flash that have no part
SIDE = 128                       # an EXL3 matrix's sides are multiples of this
K2_EXPERTS = (3, 4, 5, 6)        # the bitrates (2 K) the engine's kernels are to take: K 1.5, 2, 2.5, 3 ...
K2_DENSE = (4, 5, 6, 12)         # ... the other matrices: not 1.5, but 6
HEAD = "lm_head"                 # the one matrix exllamav3 may leave unquantized (its head_bits 16): then it is in `floats`
LEFT = (".engram_layer.", "model.dfly_layers.", "vit.")   # stays GGUF
MAX_HEADER = 1 << 28
SHOWN = 20


def k_text(k2: int) -> str:
    return "%g" % (k2 / 2)


class PackError(Exception):
    """Every problem found, each with its tensor's or file's name."""

    def __init__(self, problems: list):
        self.problems = list(problems)
        more = len(self.problems) - SHOWN
        super().__init__("\n".join(self.problems[:SHOWN] + (["... and %d more" % more] if more > 0 else [])))


class Tensor(NamedTuple):
    file: pathlib.Path
    dtype: str
    shape: tuple                 # (as stored: outputs first)
    offset: int                  # (in the file)
    bytes: int


class Float(NamedTuple):
    """A tensor kept unquantized.  attn_k_b and attn_v_b both name kv_b_proj's: `rows` (first, count) of each head."""
    tensor: Tensor
    ne: tuple                    # (the engine's dims: inputs first)
    rows: tuple | None = None


class Mat(NamedTuple):
    """An EXL3 matrix of k inputs and n outputs; `stored` outputs are in the file (the columns from n on are padding)."""
    k: int
    n: int
    stored: int
    k2: int                      # (2 K)
    trellis: Tensor
    suh: Tensor
    svh: Tensor


class Expert(NamedTuple):
    """One routed expert, one piece of one file.  `at`: (trellis, suh, svh) of gate, up and down, in bytes from offset."""
    file: pathlib.Path
    offset: int
    bytes: int
    at: tuple


class Layer(NamedTuple):
    k2: tuple                    # (gate, up, down)
    experts: tuple               # (by number: the files have them in text order, 0, 1, 10, 100 ...)


class Model(NamedTuple):
    floats: dict                 # engine name -> Float
    mats: dict                   # engine name -> Mat
    layers: dict                 # block -> Layer
    left: tuple                  # (tensors of the folders that stay GGUF)
    skipped: dict = {}           # experts only: the model's other tensors, not checked against it -> an EXL3 matrix's 2 K, else 0


# ------------------------------------------------------------------ files
def read_file(path: pathlib.Path) -> dict:
    """One safetensors file's header: name -> Tensor."""
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(8)
        n = struct.unpack("<Q", head)[0] if len(head) == 8 else 0
        if n < 2 or n > MAX_HEADER or 8 + n > size:
            raise PackError(["%s: not a safetensors file, or cut off in its header" % path.name])
        try:
            h = json.loads(f.read(n), object_pairs_hook=_once)
        except ValueError as e:
            raise PackError(["%s: header: %s" % (path.name, e)]) from None
    bad, out, spans = [], {}, []
    for name, v in h.items():
        if name == "__metadata__":
            continue
        dtype, shape, (a, b) = v["dtype"], tuple(v["shape"]), v["data_offsets"]
        if dtype not in SIZE:
            bad.append("%s: unknown type %s (%s)" % (name, dtype, path.name))
        elif b - a != math.prod(shape) * SIZE[dtype]:
            bad.append("%s: %d bytes for %s %s (%s)" % (name, b - a, dtype, list(shape), path.name))
        out[name] = Tensor(path, dtype, shape, 8 + n + a, b - a)
        spans.append((a, b, name))
    end = 0
    for a, b, name in sorted(spans):
        if a != end:
            bad.append("%s: begins at %d, the tensor before it ends at %d (%s)" % (name, a, end, path.name))
        end = max(end, b)
    if 8 + n + end != size:
        bad.append("%s: %d bytes, its tensors end at %d" % (path.name, size, 8 + n + end))
    if bad:
        raise PackError(bad)
    return out


def stays(name: str) -> bool:
    """Whether a tensor stays in the GGUF files."""
    return any(name.startswith(x) or x[0] == "." and x in name for x in LEFT)


def _once(pairs: list) -> dict:
    d = dict(pairs)
    if len(d) != len(pairs):
        names = [k for k, _ in pairs]
        raise ValueError("%s is there twice" % next(k for k in names if names.count(k) > 1))
    return d


def read_folder(folder: pathlib.Path) -> dict:
    """Every tensor of a model's folder, as its index has them (without an index: of its .safetensors files)."""
    here = sorted(p.name for p in folder.glob("*.safetensors"))
    if not here:
        raise PackError(["%s: no .safetensors files" % folder])
    index = folder / "model.safetensors.index.json"
    said = json.loads(index.read_text(encoding="utf-8"))["weight_map"] if index.exists() else None
    bad, out = [], {}
    if said is not None:
        need = {f for n, f in said.items() if not stays(n)}        # (a file of nothing but the n-gram tables may be left out)
        bad += ["%s: in the index, not in the folder" % f for f in sorted(need - set(here))]
        said = {n: f for n, f in said.items() if f in need or f in here}
    for f in here:
        try:
            got = read_file(folder / f)
        except PackError as e:
            bad += e.problems
            continue
        apart = said is not None and f not in said.values()
        if apart and not (got and all(map(stays, got))):
            bad.append("%s: in the folder, not in the index" % f)
        for name, t in got.items():
            if name in out:
                bad.append("%s: in %s and in %s" % (name, out[name].file.name, f))
            elif apart and name in said:
                bad.append("%s: in %s, the index says %s" % (name, f, said[name]))
            elif not apart and said is not None and said.get(name) != f:
                bad.append("%s: in %s, the index says %s" % (name, f, said.get(name, "nothing of it")))
            out[name] = t
    if said is not None and not bad:
        bad += ["%s: in the index, not in %s" % (n, f) for n, f in sorted(said.items()) if n not in out]
    if bad:
        raise PackError(bad)
    return out


def read_geometry(path: pathlib.Path) -> dict:
    """hy4.txt's numbers, the ones the shapes need."""
    kv = dict(line.split(" ", 1) for line in path.read_text(encoding="utf-8").splitlines() if " " in line)
    one = ("n_layer", "n_embd", "n_vocab", "n_ff", "n_dense_lead", "n_expert", "n_ff_exp", "n_expert_shared",
           "n_expert_latent", "q_lora", "kv_lora", "k_mla", "v_mla", "rope_dim", "ix_heads", "ix_dim", "ix_kpool", "hc")
    each = ("heads", "swa", "indexer")
    bad = ["%s: no %s" % (path.name, k) for k in one + each if k not in kv]
    if kv.get("arch") != "hy_v4_flash":
        bad.append("%s: arch %s, not hy_v4_flash" % (path.name, kv.get("arch")))
    if bad:
        raise PackError(bad)
    g = {k: int(kv[k]) for k in one}
    for k in each:
        g[k] = [int(x) for x in kv[k].split(",")]
        if len(g[k]) < g["n_layer"]:
            raise PackError(["%s: %s has %d values for %d layers" % (path.name, k, len(g[k]), g["n_layer"])])
    return g


# ------------------------------------------------------------------ what a Hy4-flash model has
def wanted(g: dict) -> tuple:
    """(floats, mats): engine name -> (the files' name, its dims, inputs first).  The routed experts are not in it."""
    E, hc, lat = g["n_embd"], g["hc"], g["n_expert_latent"]
    nope = g["k_mla"] - g["rope_dim"]
    floats = {"token_embd.weight": ("model.embed_tokens.weight", (E, g["n_vocab"])),
              "output_norm.weight": ("model.norm.weight", (E,)),
              "output_hc_fn.weight": ("model.hc_head.hc_head_fn", (hc * E, hc)),
              "output_hc_base.weight": ("model.hc_head.hc_head_base", (hc,)),
              "output_hc_scale.weight": ("model.hc_head.hc_head_scale", (1,))}
    mats = {"output.weight": (HEAD, (E, g["n_vocab"]))}
    for il in range(g["n_layer"]):
        p, h, H = "blk.%d." % il, "model.layers.%d." % il, g["heads"][il]
        a, m, dense = h + "self_attn.", h + "mlp.", il < g["n_dense_lead"]
        floats.update({
            p + "attn_norm.weight": (h + "input_layernorm.weight", (E,)),
            p + "ffn_norm.weight": (h + "post_attention_layernorm.weight", (E,)),
            p + "post_attention_norm.weight": (a + "post_proj_norm.weight", (E,)),
            p + "post_ffw_norm.weight": (m + ("post_fc2_norm.weight" if dense else "combine_output_norm.weight"), (E,)),
            p + "attn_q_a_norm.weight": (a + "q_a_layernorm.weight", (g["q_lora"],)),
            p + "attn_kv_a_norm.weight": (a + "kv_a_layernorm.weight", (g["kv_lora"],)),
            p + "attn_sinks.weight": (a + "learnable_sink_param", (H,)),
            p + "attn_kv_b": (a + "kv_b_proj.weight", (g["kv_lora"], H * (nope + g["v_mla"])))})
        for ours, theirs in (("attn", "hc_attn_layer"), ("ffn", "hc_mlp_layer")):
            q = h + theirs + ".hc_pre."
            floats.update({p + "hc_%s_fn.weight" % ours: (q + "hc_fn", (hc * E, 2 * hc)),
                           p + "hc_%s_base.weight" % ours: (q + "hc_base", (2 * hc,)),
                           p + "hc_%s_scale.weight" % ours: (q + "hc_scale", (2,))})
        mats.update({
            p + "attn_q_a.weight": (a + "q_a_proj", (E, g["q_lora"])),
            p + "attn_q_b.weight": (a + "q_b_proj", (g["q_lora"], H * g["k_mla"])),
            p + "attn_kv_a_mqa.weight": (a + "kv_a_proj_with_mqa", (E, g["kv_lora"] + g["rope_dim"])),
            p + "attn_gate.weight": (a + "linear_gate", (E, H * g["v_mla"])),
            p + "attn_output.weight": (a + "o_proj", (H * g["v_mla"], E))})
        if g["indexer"][il]:
            x, D = a + "compressed_indexer.", g["ix_dim"]
            floats.update({
                p + "indexer.attn_q_b.weight": (x + "query_projection.weight", (g["q_lora"], g["ix_heads"] * D)),
                p + "indexer.attn_k.weight": (x + "token_key_projection.weight", (E, D)),
                p + "indexer.proj.weight": (x + "head_weight_projection.weight", (E, g["ix_heads"])),
                p + "indexer.k_norm.weight": (x + "token_key_norm.weight", (D,)),
                p + "indexer_compressor_value.weight": (x + "key_value_projection.weight", (D, D)),
                p + "indexer_compressor_gate.weight": (x + "key_gate_projection.weight", (D, D)),
                p + "indexer_compressor_norm.weight": (x + "key_norm.weight", (D,)),
                p + "indexer_compressor_ape.weight": (x + "intra_group_ape", (D, g["ix_kpool"]))})
        for r in ROLES:
            def dims(width):
                return (width, E) if r == "down" else (E, width)
            if dense:
                mats[p + "ffn_%s.weight" % r] = (m + r + "_proj", dims(g["n_ff"]))
            else:
                mats[p + "ffn_%s_shexp.weight" % r] = (m + "shared_experts.%s_proj" % r,
                                                       dims(g["n_ff_exp"] * g["n_expert_shared"]))
        if not dense:
            floats.update({p + "ffn_gate_inp.weight": (m + "gate.weight", (E, g["n_expert"])),
                           p + "exp_probs_b.bias": (m + "gate.e_score_correction_bias", (g["n_expert"],))})
            mats.update({p + "ffn_routed_down.weight": (m + "routed_expert_down_proj", (E, lat)),
                         p + "ffn_routed_up.weight": (m + "routed_expert_up_proj", (lat, E))})
    return floats, mats


class Check:
    """One folder's tensors, taken one by one: what is left over at the end nobody asked for."""

    def __init__(self, tensors: dict):
        self.t, self.rest, self.bad = tensors, set(tensors), []

    def take(self, name: str, dtypes: tuple, shape: tuple) -> Tensor | None:
        t = self.t.get(name)
        if t is None:
            self.bad.append("%s: missing" % name)
            return None
        self.rest.discard(name)
        if t.dtype not in dtypes:
            self.bad.append("%s: %s, %s expected" % (name, t.dtype, " or ".join(dtypes)))
        elif t.shape != shape:
            self.bad.append("%s: shape %s, %s expected" % (name, list(t.shape), list(shape)))
        else:
            return t
        return None

    def mat(self, name: str, k: int, n: int, rates: tuple) -> Mat | None:
        t, stored = self.t.get(name + ".trellis"), -(-n // SIDE) * SIDE
        if t is None and name + ".weight" in self.t:
            self.rest.discard(name + ".weight")
            self.bad.append("%s.weight: not quantized, an EXL3 matrix expected" % name)
            return None
        if k % SIDE:
            self.bad.append("%s: %d inputs, not a multiple of %d" % (name, k, SIDE))
        words = t.shape[2] if t is not None and len(t.shape) == 3 else 0
        parts = (self.take(name + ".trellis", ("I16",), (k // 16, stored // 16, words)),
                 self.take(name + ".suh", ("F16",), (k,)), self.take(name + ".svh", ("F16",), (stored,)),
                 self.take(name + ".mul1", ("I32",), ()))
        if None in parts or k % SIDE:
            return None
        k2 = words // 8                  # (a tile of 16 x 16 weights of K bits: 16 K words of 16 bits)
        if words % 8 or k2 not in rates:
            self.bad.append("%s: %d words a tile (K %g), the kernels take K %s here" %
                            (name, words, words / 16, ", ".join(map(k_text, rates))))
            return None
        m = Mat(k, n, stored, k2, *parts[:3])
        if stored != n and any(_tail(m)):
            self.bad.append("%s.svh: not 0 behind output %d" % (name, n))
            return None
        return m

    def layer(self, g: dict, il: int) -> Layer | None:
        experts, rates, lat, ff, before = [], None, g["n_expert_latent"], g["n_ff_exp"], len(self.bad)
        for e in range(g["n_expert"]):
            name = "model.layers.%d.mlp.experts.%d" % (il, e)
            ms = [self.mat("%s.%s_proj" % (name, r), *((ff, lat) if r == "down" else (lat, ff)), K2_EXPERTS) for r in ROLES]
            if None in ms:
                continue
            k2 = tuple(m.k2 for m in ms)
            rates = rates or k2
            if k2 != rates or k2[0] != k2[1]:
                self.bad.append("%s: K %s, %s" % (name, " / ".join(map(k_text, k2)), "gate and up have to share theirs"
                                                  if k2[0] != k2[1] else "the layer's first has " +
                                                  " / ".join(map(k_text, rates))))
                continue
            parts = [x for m in ms for x in (m.trellis, m.suh, m.svh)]
            every = parts + [self.t["%s.%s_proj.mul1" % (name, r)] for r in ROLES]
            at, end = min(x.offset for x in every), max(x.offset + x.bytes for x in every)
            if len({x.file for x in every}) != 1 or end - at != sum(x.bytes for x in every):
                self.bad.append("%s: its parts are not one piece of one file" % name)
                continue
            rel = tuple(x.offset - at for x in parts)
            if any(x % 4 for x in rel[::3]):
                self.bad.append("%s: a trellis %s bytes from its start, not a multiple of 4" % (name, rel[::3]))
                continue
            experts.append(Expert(every[0].file, at, end - at, tuple(zip(*[iter(rel)] * 3))))
        return Layer(rates, tuple(experts)) if len(self.bad) == before else None


def _tail(m: Mat) -> bytes:
    """The output scales behind the matrix's end, without the sign of a zero."""
    with m.svh.file.open("rb") as f:
        f.seek(m.svh.offset + 2 * m.n)
        return bytes(b & 0x7F if i % 2 else b for i, b in enumerate(f.read(2 * (m.stored - m.n))))


def check_experts(tensors: dict, g: dict) -> Model:
    """The routed experts alone, checked as in a whole model.  The other tensors are only known by their names."""
    c, known = Check(tensors), set()
    for name, _ in (x for part in wanted(g) for x in part.values()):
        known |= {name, name.removesuffix(".weight")}
    layers = {il: c.layer(g, il) for il in range(g["n_dense_lead"], g["n_layer"])}
    left = tuple(sorted(filter(stays, c.rest)))
    skipped = {}
    for n in sorted(c.rest - set(left)):
        if n in known or n.rpartition(".")[0] in known:    # (also a part this reader has no name for: embed_tokens.signs)
            t = tensors[n]
            skipped[n] = t.shape[2] // 8 if n.endswith(".trellis") and len(t.shape) == 3 else 0
        else:
            c.bad.append("%s: not a tensor of this model" % n)
    if c.bad:
        raise PackError(c.bad)
    return Model({}, {}, layers, left, skipped)


def check_folder(tensors: dict, g: dict, whole: bool) -> Model:
    """A folder's tensors against the geometry: a whole model's, or the matrices beside the routed experts alone."""
    c, (floats, mats) = Check(tensors), wanted(g)
    F, M, L = {}, {}, {}
    for ours, (name, ne) in floats.items() if whole else ():
        t = c.take(name, FLOATS, ne[::-1])
        if t is None:
            continue
        if ours.endswith(".attn_kv_b"):      # each head's rows: the keys', then the values'
            p, nope, v = ours[:-len("attn_kv_b")], g["k_mla"] - g["rope_dim"], g["v_mla"]
            H = ne[1] // (nope + v)
            F[p + "attn_k_b.weight"] = Float(t, (nope, ne[0], H), (0, nope))     # (turned round: inputs are the keys')
            F[p + "attn_v_b.weight"] = Float(t, (ne[0], v, H), (nope, v))
        else:
            F[ours] = Float(t, ne)
    for ours, (name, (k, n)) in mats.items():
        if whole and name == HEAD and name + ".trellis" not in tensors and name + ".weight" in tensors:
            t = c.take(name + ".weight", FLOATS, (n, k))
            if t is not None:
                F[ours] = Float(t, (k, n))
            continue
        M[ours] = c.mat(name, k, n, K2_DENSE)
    if whole:
        for il in range(g["n_dense_lead"], g["n_layer"]):
            L[il] = c.layer(g, il)
    left = tuple(sorted(filter(stays, c.rest)))
    c.bad += ["%s: not a tensor of this model" % n for n in sorted(c.rest - set(left))]
    if c.bad:
        raise PackError(c.bad)
    return Model(F, M, L, left)


def read_model(geometry: pathlib.Path, experts: pathlib.Path, dense: pathlib.Path | None = None) -> Model:
    """A whole model, its other matrices (the head too) those of `dense` where that is given.  Both folders are checked."""
    g, bad, got = read_geometry(geometry), [], []
    for folder, has in ((experts, True),) + (((dense, False),) if dense else ()):
        try:
            got.append(check_folder(read_folder(folder), g, has))
        except PackError as e:
            bad += ["%s: %s" % (folder.name, p) for p in e.problems]
    if bad:
        raise PackError(bad)
    m = got[0]
    return m._replace(mats=got[1].mats, floats={k: v for k, v in m.floats.items() if k not in got[1].mats}) if dense else m


def read_experts(geometry: pathlib.Path, experts: pathlib.Path) -> Model:
    """A whole model's routed experts; its other tensors are not looked into (Model.skipped)."""
    try:
        return check_experts(read_folder(experts), read_geometry(geometry))
    except PackError as e:
        raise PackError(["%s: %s" % (experts.name, p) for p in e.problems]) from None


def skipped_text(m: Model) -> str:
    """What read_experts passed over, in one line."""
    ks = sorted({k for k in m.skipped.values() if k})
    odd = [n for n in m.skipped if n.rpartition(".")[2] not in PARTS and not n.endswith(OWN)]
    return "not used and not checked: %d tensors beside the routed experts%s%s" % (
        len(m.skipped), ", %d of them matrices at K %s" % (sum(map(bool, m.skipped.values())), ", ".join(map(k_text, ks))) if ks else "",
        ", and in a form this reader does not know: %s" % ", ".join(odd[:3]) if odd else "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--geometry", type=pathlib.Path, required=True, help="hy4.txt of a GGUF pack of the same model")
    ap.add_argument("--experts", type=pathlib.Path, required=True, help="the EXL3 model's folder")
    ap.add_argument("--dense", type=pathlib.Path, help="an EXL3 folder of the other matrices alone, taken instead")
    ap.add_argument("--experts-only", action="store_true", help="the routed experts alone; the rest at any bitrate, or missing")
    a = ap.parse_args()
    if a.dense and a.experts_only:
        ap.error("--dense and --experts-only exclude each other")
    try:
        m = read_experts(a.geometry, a.experts) if a.experts_only else read_model(a.geometry, a.experts, a.dense)
    except (PackError, OSError) as e:
        print("exl3_read: %s" % e, file=sys.stderr)
        return 1
    by: dict = {}
    for il, layer in m.layers.items():
        by.setdefault(" / ".join(map(k_text, layer.k2)), []).append(il)
    for k, ls in by.items():
        print("experts: K %s (gate / up / down) in %d layers" % (k, len(ls)))
    print("%d experts, %.2f GB" % (sum(len(x.experts) for x in m.layers.values()),
                                  sum(e.bytes for x in m.layers.values() for e in x.experts) / 1e9))
    if "output.weight" in m.floats:
        print("the output head is not quantized (%s)" % m.floats["output.weight"].tensor.dtype)
    if a.experts_only:
        print("%s; %d left to the GGUF files" % (skipped_text(m), len(m.left)))
        return 0
    print("%d other matrices, K %s; %d tensors kept as they are; %d left to the GGUF files" %
          (len(m.mats), ", ".join(map(k_text, sorted({x.k2 for x in m.mats.values()}))), len(m.floats), len(m.left)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
