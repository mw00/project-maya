"""tools/ds4/pack_gguf.py --engram single-file and table-replacement checks on tiny synthetic DeepSeek-V4.1 GGUFs.

    python -m unittest tools.test_ds4_pack_gguf
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
PACK = HERE / "ds4" / "pack_gguf.py"
ARCH = "deepseek41"

# ggml type -> (values a block, bytes a block)
BLOCK = {0: (1, 4), 8: (32, 34), 14: (256, 210), 20: (32, 18), 30: (1, 2), 42: (64, 18)}
D, HD, ROWS = 256, 256, 64


def write_gguf(path: pathlib.Path, kv: dict, tensors: list):
    """Minimal GGUF v3 writer: kv {key: (type_id, value)}, tensors [(name, ggml_type, dims_ne0_first)]."""
    def s(x: str) -> bytes:
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def val(t: int, v) -> bytes:
        if t == 8:
            return s(v)
        if t == 9:
            at, items = v
            return struct.pack("<IQ", at, len(items)) + b"".join(val(at, x) for x in items)
        return struct.pack("<" + {4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q"}[t], v)

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, (t, v) in kv.items():
        head += s(k) + struct.pack("<I", t) + val(t, v)
    off, infos, datas = 0, b"", []
    for i, (name, typ, dims) in enumerate(tensors):
        per, bpb = BLOCK[typ]
        n = 1
        for x in dims:
            n *= x
        nb = n // per * bpb
        infos += (s(name) + struct.pack("<I", len(dims)) +
                  struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", typ, off))
        datas.append(bytes([(i + 1) % 251]) * nb)
        off += (nb + 31) // 32 * 32
    head += infos
    head += b"\0" * ((32 - len(head) % 32) % 32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(head)
        for d in datas:
            f.write(d + b"\0" * ((32 - len(d) % 32) % 32))


def base_kv(split_count: int = 2, rows: int = ROWS) -> dict:
    a = lambda k: ARCH + "." + k  # noqa: E731
    tokens = ["<bos>", "<eos>", "<pad>", "hello", "world"]
    return {
        "general.architecture": (8, ARCH),
        "split.count": (4, split_count),
        a("block_count"): (4, 2),
        a("embedding_length"): (4, D),
        a("attention.head_count"): (4, 4),
        a("attention.key_length"): (4, 64),
        a("rope.dimension_count"): (4, 32),
        a("attention.q_lora_rank"): (4, 64),
        a("attention.output_lora_rank"): (4, 64),
        a("attention.output_group_count"): (4, 2),
        a("expert_count"): (4, 2),
        a("expert_used_count"): (4, 1),
        a("expert_feed_forward_length"): (4, 256),
        a("attention.sliding_window"): (4, 128),
        a("hyper_connection.count"): (4, 4),
        a("hyper_connection.sinkhorn_iterations"): (4, 20),
        a("hyper_connection.epsilon"): (6, 1e-6),
        a("attention.indexer.head_count"): (4, 2),
        a("attention.indexer.key_length"): (4, 64),
        a("attention.indexer.top_k"): (4, 64),
        a("attention.indexer.candidate_source_layer"): (4, 1),
        a("attention.indexer.candidate_top_k_blocks"): (4, 16),
        a("attention.indexer.candidate_block_size"): (4, 8),
        a("rope.scaling.original_context_length"): (4, 4096),
        a("rope.scaling.factor"): (6, 1.0),
        a("rope.scaling.yarn_beta_fast"): (6, 32.0),
        a("rope.scaling.yarn_beta_slow"): (6, 1.0),
        a("attention.layer_norm_rms_epsilon"): (6, 1e-6),
        a("expert_weights_scale"): (6, 1.0),
        a("swiglu_clamp_exp"): (9, (6, [10.0, 10.0])),
        a("rope.freq_base"): (6, 10000.0),
        a("attention.compress_rope_freq_base"): (6, 160000.0),
        a("attention.compress_ratios"): (9, (5, [0, 2])),
        a("attention.kv_source_layers"): (9, (5, [1])),
        a("attention.indexer.source_layers"): (9, (5, [1])),
        a("context_length"): (4, 4096),
        a("engram.layers"): (9, (5, [1])),
        a("engram.max_ngram_size"): (4, 3),
        a("engram.head_count"): (4, 2),
        a("engram.head_dim"): (4, HD),
        a("engram.pad_token_id"): (4, 2),
        a("engram.token_map"): (9, (5, [0, 1, 2, 3, 4])),
        a("engram.multipliers"): (9, (11, [7, 13, 19])),
        a("engram.primes"): (9, (11, [13, 17, 13, 17])),
        a("engram.offsets"): (9, (11, [0, 16, 32, 48])),
        a("engram.num_embeddings"): (9, (5, [rows])),
        "tokenizer.ggml.tokens": (9, (8, tokens)),
        "tokenizer.ggml.token_type": (9, (5, [3, 3, 3, 1, 1])),
        "tokenizer.ggml.merges": (9, (8, [])),
        "tokenizer.ggml.bos_token_id": (4, 0),
        "tokenizer.ggml.eos_token_id": (4, 1),
        "tokenizer.ggml.padding_token_id": (4, 2),
    }


def trunk_tensors() -> list:
    return [
        ("token_embd.weight", 30, [D, 5]),
        ("output_norm.weight", 0, [D]),
        ("output.weight", 30, [D, 5]),
        ("blk.1.engram_wkv.weight", 30, [D, HD]),
        ("blk.1.engram_q.weight", 0, [HD, D]),
        ("blk.1.engram_k.weight", 0, [HD, D]),
    ]


def parse_tensors_txt(path: pathlib.Path) -> tuple[dict[int, str], dict[str, tuple[str, int, int, int, list[int]]]]:
    files, tensors = {}, {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts[0] == "file":
            files[int(parts[1])] = parts[2]
        elif parts[0] == "t":
            tensors[parts[1]] = (parts[2], int(parts[3]), int(parts[4]), int(parts[5]), [int(x) for x in parts[6:]])
    return files, tensors


def run_pack(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(PACK), *args], capture_output=True, text=True)


class PackGgufEngramTest(unittest.TestCase):
    def make_two_shard_model(self, root: pathlib.Path) -> pathlib.Path:
        m = root / "maya-s"
        write_gguf(m / "model-00001-of-00002.gguf", base_kv(split_count=2), trunk_tensors())
        write_gguf(m / "model-00002-of-00002.gguf", {"split.no": (4, 1)},
                   [("blk.1.engram_embd.weight", 14, [HD, ROWS])])
        return m

    def make_iq4_engram(self, path: pathlib.Path, dims: list[int] | None = None, extra_kv: dict | None = None):
        kv = {"general.architecture": (8, "deepseek41-engram"), "deepseek41.engram.source": (8, "test")}
        if extra_kv:
            kv.update(extra_kv)
        write_gguf(path, kv, [("blk.1.engram_embd.weight", 20, dims or [HD, ROWS])])

    def test_baseline_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = self.make_two_shard_model(root)
            out = root / "pack-base"
            p = run_pack("--model", str(m), "--out", str(out))
            self.assertEqual(p.returncode, 0, p.stderr)
            files, tensors = parse_tensors_txt(out / "tensors.txt")
            self.assertEqual(files, {0: "model-00001-of-00002.gguf", 1: "model-00002-of-00002.gguf"})
            self.assertEqual(tensors["layers.1.engram.embed.weight"][0], "Q6_K")
            self.assertEqual(tensors["layers.1.engram.embed.weight"][1], 1)

    def test_single_file_engram_fills_missing(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = root / "trunk-only"
            write_gguf(m / "model-00001-of-00001.gguf", base_kv(split_count=1), trunk_tensors())
            eg = root / "other" / "DeepSeek-Engram-IQ4_NL.gguf"
            self.make_iq4_engram(eg)
            out = root / "pack-fill"
            p = run_pack("--model", str(m), "--engram", str(eg), "--out", str(out))
            self.assertEqual(p.returncode, 0, p.stderr)
            files, tensors = parse_tensors_txt(out / "tensors.txt")
            self.assertEqual(files, {0: "model-00001-of-00001.gguf", 1: "../other/DeepSeek-Engram-IQ4_NL.gguf"})
            self.assertEqual(tensors["layers.1.engram.embed.weight"][0], "IQ4_NL")
            self.assertEqual(tensors["layers.1.engram.embed.weight"][1], 1)

    def test_single_file_engram_replaces_existing_and_drops_empty_shard(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = self.make_two_shard_model(root)
            base_out = root / "pack-base"
            self.assertEqual(run_pack("--model", str(m), "--out", str(base_out)).returncode, 0)
            base_engram_sha = hashlib.sha256((base_out / "engram.bin").read_bytes()).hexdigest()

            # Standalone IQ4_NL Engram sitting beside an unrelated trunk shard in another folder
            sibling = root / "gsq-rco"
            write_gguf(sibling / "unrelated-trunk.gguf", {"general.architecture": (8, ARCH)}, [("output_norm.weight", 0, [D])])
            eg = sibling / "DeepSeek-Engram-IQ4_NL.gguf"
            self.make_iq4_engram(eg)

            out = root / "pack-hybrid"
            p = run_pack("--model", str(m), "--engram", str(eg), "--out", str(out))
            self.assertEqual(p.returncode, 0, p.stderr)
            files, tensors = parse_tensors_txt(out / "tensors.txt")
            # Shard 2 held only the replaced Q6_K Engram table and must be dropped from tensors.txt
            self.assertEqual(files, {0: "model-00001-of-00002.gguf", 1: "../gsq-rco/DeepSeek-Engram-IQ4_NL.gguf"})
            dt, fi, _, nb, shape = tensors["layers.1.engram.embed.weight"]
            self.assertEqual((dt, fi, nb, shape), ("IQ4_NL", 1, (HD * ROWS // 32) * 18, [ROWS, HD]))
            self.assertEqual(tensors["layers.1.engram.wkv.weight"][1], 0)
            self.assertEqual(hashlib.sha256((out / "engram.bin").read_bytes()).hexdigest(), base_engram_sha)

    def test_directory_engram_replaces_existing(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = self.make_two_shard_model(root)
            eg_dir = root / "engram-iq4"
            self.make_iq4_engram(eg_dir / "engram-00001.gguf")
            out = root / "pack-dir-override"
            p = run_pack("--model", str(m), "--engram", str(eg_dir), "--out", str(out))
            self.assertEqual(p.returncode, 0, p.stderr)
            files, tensors = parse_tensors_txt(out / "tensors.txt")
            self.assertEqual(files, {0: "model-00001-of-00002.gguf", 1: "../engram-iq4/engram-00001.gguf"})
            self.assertEqual(tensors["layers.1.engram.embed.weight"][0], "IQ4_NL")

    def test_single_shard_override_keeps_trunk_shard(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = root / "single"
            write_gguf(m / "model-00001-of-00001.gguf", base_kv(split_count=1),
                       trunk_tensors() + [("blk.1.engram_embd.weight", 14, [HD, ROWS])])
            eg = root / "engram.gguf"
            self.make_iq4_engram(eg)
            out = root / "pack-single"
            p = run_pack("--model", str(m), "--engram", str(eg), "--out", str(out))
            self.assertEqual(p.returncode, 0, p.stderr)
            files, tensors = parse_tensors_txt(out / "tensors.txt")
            self.assertEqual(files, {0: "model-00001-of-00001.gguf", 1: "../engram.gguf"})
            self.assertEqual(tensors["layers.1.engram.embed.weight"][0], "IQ4_NL")
            self.assertEqual(tensors["embed.weight"][1], 0)

    def test_rejects_shape_mismatch_without_own_hash(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = self.make_two_shard_model(root)
            for bad_dims in ([HD, ROWS + 16], [HD // 2, ROWS]):
                with self.subTest(dims=bad_dims):
                    eg = root / f"bad_{bad_dims[0]}_{bad_dims[1]}.gguf"
                    self.make_iq4_engram(eg, dims=bad_dims)
                    p = run_pack("--model", str(m), "--engram", str(eg), "--out", str(root / "out"))
                    self.assertNotEqual(p.returncode, 0)
                    self.assertIn("does not match the quant's", p.stderr)

    def test_allows_row_count_change_when_engram_carries_own_hash(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = self.make_two_shard_model(root)
            eg = root / "rehashed.gguf"
            self.make_iq4_engram(
                eg,
                dims=[HD, 96],
                extra_kv={
                    ARCH + ".engram.primes": (9, (11, [19, 23, 19, 23])),
                    ARCH + ".engram.offsets": (9, (11, [0, 24, 48, 72])),
                },
            )
            out = root / "pack-rehashed"
            p = run_pack("--model", str(m), "--engram", str(eg), "--out", str(out))
            self.assertEqual(p.returncode, 0, p.stderr)
            _, tensors = parse_tensors_txt(out / "tensors.txt")
            self.assertEqual(tensors["layers.1.engram.embed.weight"][4], [96, HD])

    def test_rejects_non_gguf_and_no_engram_tensors(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = self.make_two_shard_model(root)
            not_gguf = root / "not.gguf"
            not_gguf.write_bytes(b"NOPE1234")
            p1 = run_pack("--model", str(m), "--engram", str(not_gguf), "--out", str(root / "out1"))
            self.assertNotEqual(p1.returncode, 0)
            self.assertIn("not a GGUF file", p1.stderr)

            empty_eg = root / "no-engram.gguf"
            write_gguf(empty_eg, {"general.architecture": (8, "deepseek41-engram")}, [("output_norm.weight", 0, [D])])
            p2 = run_pack("--model", str(m), "--engram", str(empty_eg), "--out", str(root / "out2"))
            self.assertNotEqual(p2.returncode, 0)
            self.assertIn("no Engram tensors used", p2.stderr)


class PackGgufTablesAndPlanTest(unittest.TestCase):
    """unsloth's 1214 layouts: a table type the engine cannot read is refused with the way round it; the pack planned from
    header prefixes (--sizes, --dry-run) as from the whole files."""

    def model(self, root: pathlib.Path, table_type: int) -> pathlib.Path:
        m = root / "ud"
        write_gguf(m / "model-00001-of-00002.gguf", base_kv(split_count=2), trunk_tensors())
        write_gguf(m / "model-00002-of-00002.gguf", {"split.no": (4, 1)}, [("blk.1.engram_embd.weight", table_type,
                                                                            [HD, ROWS])])
        return m

    def test_q8_0_and_bf16_tables_refused_with_the_fix(self):
        for typ, name in ((8, "Q8_0"), (30, "BF16")):
            with self.subTest(table=name), tempfile.TemporaryDirectory() as d:
                root = pathlib.Path(d)
                m = self.model(root, typ)
                p = run_pack("--model", str(m), "--out", str(root / "out"))
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("is in %s - the engine reads tables in Q6_K, Q5_K, IQ4_NL, MXFP8" % name, p.stderr)
                self.assertIn("--without model-00002-of-00002.gguf", p.stderr)
                self.assertFalse((root / "out" / "tensors.txt").exists())
                # the way round it: Maya's Q6_K tables (here: a Q6_K table GGUF) in place of the shard
                eg = root / "tables" / "t-00001-of-00001.gguf"
                write_gguf(eg, {"split.no": (4, 0)}, [("blk.1.engram_embd.weight", 14, [HD, ROWS])])
                p = run_pack("--model", str(m), "--out", str(root / "out"), "--shards", "model-00001-of-00002.gguf",
                             "--without", "model-00002-of-00002.gguf", "--engram", str(eg.parent))
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(parse_tensors_txt(root / "out" / "tensors.txt")[1]["layers.1.engram.embed.weight"][0],
                                 "Q6_K")

    def test_plan_from_header_prefixes_equals_the_whole_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = self.model(root, 14)
            whole = run_pack("--model", str(m), "--dry-run")
            self.assertEqual(whole.returncode, 0, whole.stderr)
            self.assertIn("DRY RUN ud:", whole.stdout)
            self.assertFalse((m / "maya-ds4").exists())   # (nothing written)
            pre = root / "prefix" / "ud"
            pre.mkdir(parents=True)
            sizes = {}
            sys.path.insert(0, str(PACK.parent))
            import pack_gguf   # noqa: E402
            for f in sorted(m.glob("*.gguf")):
                b = f.read_bytes()
                sizes[f.name] = len(b)
                (pre / f.name).write_bytes(b[:pack_gguf.Gguf(f).data_start])   # (the header alone)
            (root / "sizes.json").write_text(json.dumps(sizes))
            plan = run_pack("--model", str(pre), "--dry-run", "--sizes", str(root / "sizes.json"))
            self.assertEqual(plan.returncode, 0, plan.stderr)
            self.assertEqual(plan.stdout.replace(str(pre), "M"), whole.stdout.replace(str(m), "M"))
            self.assertNotEqual(run_pack("--model", str(pre), "--sizes", str(root / "sizes.json")).returncode, 0)
            (pre / "model-00001-of-00002.gguf").write_bytes((m / "model-00001-of-00002.gguf").read_bytes()[:100])
            cut = run_pack("--model", str(pre), "--dry-run", "--sizes", str(root / "sizes.json"))
            self.assertIn("header ends past the bytes there", cut.stderr)

    def test_q2_0_routed_experts_packed(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = root / "q2_0"
            tensors = trunk_tensors() + [
                ("blk.1.engram_embd.weight", 14, [HD, ROWS]),
                ("blk.0.ffn_gate_exps.weight", 42, [D, D, 2]),
                ("blk.0.ffn_up_exps.weight", 42, [D, D, 2]),
                ("blk.0.ffn_down_exps.weight", 42, [D, D, 2]),
            ]
            write_gguf(m / "model-00001-of-00001.gguf", base_kv(split_count=1), tensors)
            out = root / "pack-q2_0"
            p = run_pack("--model", str(m), "--out", str(out))
            self.assertEqual(p.returncode, 0, p.stderr)
            _, pt = parse_tensors_txt(out / "tensors.txt")
            want_bytes = (D * D // 64) * 18
            for e in (0, 1):
                for r in ("w1", "w3", "w2"):
                    dt, fi, _, nb, shape = pt[f"layers.0.ffn.experts.{e}.{r}.weight"]
                    self.assertEqual((dt, fi, nb, shape), ("Q2_0", 0, want_bytes, [D, D]))

    def test_q2_0_engram_table_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = root / "q2_0-eg"
            write_gguf(m / "model-00001-of-00001.gguf", base_kv(split_count=1),
                       trunk_tensors() + [("blk.1.engram_embd.weight", 42, [HD, ROWS])])
            p = run_pack("--model", str(m), "--out", str(root / "out"))
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("is in Q2_0 - the engine reads tables in Q6_K, Q5_K, IQ4_NL, MXFP8", p.stderr)

    def test_q2_0_partial_block_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = root / "q2_0-partial"
            tensors = trunk_tensors() + [
                ("blk.1.engram_embd.weight", 14, [HD, ROWS]),
                ("blk.0.ffn_gate_exps.weight", 42, [96, D, 2]),
            ]
            # 96 is divisible by 32 (Q8_0/IQ4_NL) but not by 64 (Q2_0)
            write_gguf(m / "model-00001-of-00001.gguf", base_kv(split_count=1), tensors)
            p = run_pack("--model", str(m), "--out", str(root / "out"))
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("rows of 96 are not whole Q2_0 blocks", p.stderr)

    def test_q2_0_dense_tensor_packed(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = root / "q2_0-dense"
            tensors = trunk_tensors() + [
                ("blk.1.engram_embd.weight", 14, [HD, ROWS]),
                ("blk.0.ffn_gate_shexp.weight", 42, [D, D]),
            ]
            write_gguf(m / "model-00001-of-00001.gguf", base_kv(split_count=1), tensors)
            out = root / "pack-q2_0-dense"
            p = run_pack("--model", str(m), "--out", str(out))
            self.assertEqual(p.returncode, 0, p.stderr)
            _, pt = parse_tensors_txt(out / "tensors.txt")
            dt, fi, _, nb, shape = pt["layers.0.ffn.shared_experts.w1.weight"]
            self.assertEqual((dt, fi, nb, shape), ("Q2_0", 0, (D * D // 64) * 18, [D, D]))


def write_safetensors(path: pathlib.Path, tensors: list):
    """Minimal safetensors writer: tensors [(name, dtype, shape, nbytes)]."""
    hdr = {}
    off = 0
    chunks = []
    for i, (name, dtype, shape, nb) in enumerate(tensors):
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nb]}
        chunks.append(bytes([(i + 3) % 251]) * nb)
        off += nb
    hb = json.dumps(hdr).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb)
        for c in chunks:
            f.write(c)


class PackGgufSafetensorsEngramTest(unittest.TestCase):
    """tools/ds4/pack_gguf.py --engram pointing at official DeepSeek FP8 safetensors Engram shards."""

    def make_st_dir(self, d: pathlib.Path, rows: int = ROWS, cfg: dict | None = None,
                    include_scale: bool = True, weight_dt: str = "F8_E4M3") -> pathlib.Path:
        items = [("layers.1.engram.embed.weight", weight_dt, [rows, HD], rows * HD)]
        if include_scale:
            items.append(("layers.1.engram.embed.scale", "F8_E8M0", [rows, HD // 32], rows * (HD // 32)))
        # Orphan wkv/q/k tensors present in official shards 47/48 must be ignored.
        items.append(("layers.1.engram.wkv.weight", "F8_E4M3", [4, 32], 128))
        write_safetensors(d / "model-00047-of-00048.safetensors", items)
        if cfg is not None:
            (d / "config.json").write_text(json.dumps(cfg))
        return d

    def test_fills_missing_engram_from_safetensors_dir(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = root / "quant"
            write_gguf(m / "model-00001-of-00001.gguf", base_kv(split_count=1), trunk_tensors())
            eg = self.make_st_dir(root / "official", cfg={
                "text_config": {
                    "engram_layer_ids": [1],
                    "engram_num_embeddings": [ROWS],
                    "engram_head_dim": HD,
                    "engram_max_ngram_size": 3,
                    "engram_n_heads": 2,
                    "engram_pad_token_id": 2,
                }
            })
            out = root / "out"
            p = run_pack("--model", str(m), "--engram", str(eg), "--out", str(out))
            self.assertEqual(p.returncode, 0, p.stderr)
            files, tensors = parse_tensors_txt(out / "tensors.txt")
            self.assertEqual(files, {0: "model-00001-of-00001.gguf", 1: "../official/model-00047-of-00048.safetensors"})
            self.assertEqual(tensors["layers.1.engram.embed.weight"][:2], ("F8_E4M3", 1))
            self.assertEqual(tensors["layers.1.engram.embed.scale"][:2], ("F8_E8M0", 1))
            self.assertEqual(tensors["layers.1.engram.embed.weight"][4], [ROWS, HD])
            self.assertEqual(tensors["layers.1.engram.embed.scale"][4], [ROWS, HD // 32])
            self.assertEqual(tensors["layers.1.engram.wkv.weight"][1], 0)

    def test_replaces_existing_engram_and_drops_empty_shard(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = root / "quant"
            write_gguf(m / "model-00001-of-00002.gguf", base_kv(split_count=2), trunk_tensors())
            write_gguf(m / "model-00002-of-00002.gguf", {"split.no": (4, 1)},
                       [("blk.1.engram_embd.weight", 14, [HD, ROWS])])
            base_out = root / "base"
            self.assertEqual(run_pack("--model", str(m), "--out", str(base_out)).returncode, 0)
            base_sha = hashlib.sha256((base_out / "engram.bin").read_bytes()).hexdigest()
            eg = self.make_st_dir(root / "official")
            out = root / "out"
            p = run_pack("--model", str(m), "--engram", str(eg), "--out", str(out))
            self.assertEqual(p.returncode, 0, p.stderr)
            files, tensors = parse_tensors_txt(out / "tensors.txt")
            self.assertEqual(files, {0: "model-00001-of-00002.gguf", 1: "../official/model-00047-of-00048.safetensors"})
            self.assertEqual(tensors["layers.1.engram.embed.weight"][:2], ("F8_E4M3", 1))
            self.assertEqual(tensors["layers.1.engram.embed.scale"][:2], ("F8_E8M0", 1))
            self.assertEqual(hashlib.sha256((out / "engram.bin").read_bytes()).hexdigest(), base_sha)

    def test_single_safetensors_file_and_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = root / "quant"
            write_gguf(m / "model-00001-of-00001.gguf", base_kv(split_count=1), trunk_tensors())
            eg = self.make_st_dir(root / "official") / "model-00047-of-00048.safetensors"
            p = run_pack("--model", str(m), "--engram", str(eg), "--dry-run")
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("DRY RUN quant:", p.stdout)
            self.assertIn("F8_E4M3", p.stdout)
            self.assertIn("F8_E8M0", p.stdout)
            self.assertFalse((m / "maya-ds4").exists())

    def test_rejects_mismatched_config_json(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = root / "quant"
            write_gguf(m / "model-00001-of-00001.gguf", base_kv(split_count=1), trunk_tensors())
            eg = self.make_st_dir(root / "official", cfg={"text_config": {"engram_num_embeddings": [ROWS + 1]}})
            p = run_pack("--model", str(m), "--engram", str(eg), "--out", str(root / "out"))
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("does not match the GGUF", p.stderr)

    def test_rejects_mismatched_config_json_single_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = root / "quant"
            write_gguf(m / "model-00001-of-00001.gguf", base_kv(split_count=1), trunk_tensors())
            eg = self.make_st_dir(root / "official", cfg={"text_config": {"engram_num_embeddings": [ROWS + 1]}})
            shard = eg / "model-00047-of-00048.safetensors"
            p = run_pack("--model", str(m), "--engram", str(shard), "--out", str(root / "out"))
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("does not match the GGUF", p.stderr)

    def test_rejects_missing_scale_and_wrong_dtype(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m = root / "quant"
            write_gguf(m / "model-00001-of-00001.gguf", base_kv(split_count=1), trunk_tensors())
            eg1 = self.make_st_dir(root / "noscale", include_scale=False)
            p1 = run_pack("--model", str(m), "--engram", str(eg1), "--out", str(root / "out1"))
            self.assertNotEqual(p1.returncode, 0)
            self.assertIn("layers.1.engram.embed.scale", p1.stderr)
            eg2 = self.make_st_dir(root / "baddt", weight_dt="BF16")
            p2 = run_pack("--model", str(m), "--engram", str(eg2), "--out", str(root / "out2"))
            self.assertNotEqual(p2.returncode, 0)
            self.assertIn("expected F8_E4M3", p2.stderr)


class PackGgufDsparkPrunedTest(unittest.TestCase):
    """End-to-end pack_gguf.py checks for expert-pruned DeepSeek-V4.1-Flash trunks with a DSpark drafter."""

    @staticmethod
    def parse_ds4_txt(path: pathlib.Path) -> dict[str, str]:
        out = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if " " in line:
                k, v = line.split(" ", 1)
                out[k] = v
        return out

    def make_model_and_drafter(self, root: pathlib.Path, n_experts: int) -> tuple[pathlib.Path, pathlib.Path]:
        m = root / "pruned"
        kv = base_kv(split_count=1)
        kv[ARCH + ".embedding_length"] = (4, 5120)
        kv[ARCH + ".block_count"] = (4, 40)
        kv[ARCH + ".expert_count"] = (4, n_experts)
        kv[ARCH + ".dspark.target_layers"] = (9, (5, [37, 38, 39]))
        # Use [1, 128800] BF16 for token_embd.weight so vocab > 128799 while keeping the synthetic GGUF tiny.
        tensors = [
            ("token_embd.weight", 30, [1, 128800]),
            ("output_norm.weight", 0, [D]),
            ("output.weight", 30, [D, 5]),
            ("blk.1.engram_embd.weight", 14, [HD, ROWS]),
            ("blk.1.engram_wkv.weight", 30, [D, HD]),
            ("blk.1.engram_q.weight", 0, [HD, D]),
            ("blk.1.engram_k.weight", 0, [HD, D]),
        ]
        write_gguf(m / "model-00001-of-00001.gguf", kv, tensors)
        ddir = root / "dspark"
        ddir.mkdir(parents=True, exist_ok=True)
        (ddir / "dspark.bin").write_bytes(b"\0" * (128 * 17 + 8))
        dtensors = [["mtp.0.attn_norm.weight", "BF16", 0, 8, [4]]] + [
            ["mtp.0.ffn.experts.%d.w1.weight" % e, "MXFP4", 8 + e * 17, 17, [1, 32]] for e in range(128)
        ]
        dj = ddir / "dspark.json"
        dj.write_text(json.dumps({"tensors": dtensors}), encoding="utf-8")
        return m, dj

    def test_pruned_v41_flash_trunk_fills_dspark_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m, dj = self.make_model_and_drafter(root, n_experts=192)
            out = root / "pack"
            p = run_pack("--model", str(m), "--drafter", str(dj), "--out", str(out))
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("DeepSeek-V4.1-Flash's own values", p.stdout)
            geo = self.parse_ds4_txt(out / "ds4.txt")
            self.assertEqual(
                {
                    "dspark_block_size": geo["dspark_block_size"],
                    "dspark_noise_token_id": geo["dspark_noise_token_id"],
                    "dspark_markov_rank": geo["dspark_markov_rank"],
                    "dspark_n_routed_experts": geo["dspark_n_routed_experts"],
                    "dspark_num_experts_per_tok": geo["dspark_num_experts_per_tok"],
                    "dspark_target_layer_ids": geo["dspark_target_layer_ids"],
                },
                {
                    "dspark_block_size": "5",
                    "dspark_noise_token_id": "128799",
                    "dspark_markov_rank": "256",
                    "dspark_n_routed_experts": "128",
                    "dspark_num_experts_per_tok": "3",
                    "dspark_target_layer_ids": "37,38,39",
                },
            )
            files, tensors = parse_tensors_txt(out / "tensors.txt")
            self.assertEqual(files, {0: "model-00001-of-00001.gguf", 1: "../dspark/dspark.bin"})
            self.assertEqual(tensors["mtp.0.attn_norm.weight"][1], 1)
            self.assertEqual(tensors["mtp.0.ffn.experts.127.w1.weight"][1], 1)

    def test_out_of_range_expert_count_skips_drafter_with_warning(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            m, dj = self.make_model_and_drafter(root, n_experts=512)
            out = root / "pack"
            p = run_pack("--model", str(m), "--drafter", str(dj), "--out", str(out))
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("WARNING: the DSpark drafter", p.stderr)
            self.assertIn("dspark_block_size", p.stderr)
            geo = self.parse_ds4_txt(out / "ds4.txt")
            self.assertEqual(geo["dspark_block_size"], "0")
            self.assertEqual(geo["dspark_noise_token_id"], "0")
            self.assertEqual(geo["dspark_markov_rank"], "0")
            self.assertEqual(geo["dspark_n_routed_experts"], "0")
            self.assertEqual(geo["dspark_num_experts_per_tok"], "0")
            self.assertEqual(geo["dspark_target_layer_ids"], "37,38,39")
            files, tensors = parse_tensors_txt(out / "tensors.txt")
            self.assertEqual(files, {0: "model-00001-of-00001.gguf"})
            self.assertFalse(any(name.startswith("mtp.") for name in tensors))


if __name__ == "__main__":
    unittest.main()
