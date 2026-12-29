"""Read back the tiny NemoChonk sparse attention fixtures without an engine."""
import pathlib
import sys
import tempfile
import unittest

TOOLS = pathlib.Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS / "nemochonk"))
from make_tiny_gguf import write_tiny_gguf  # noqa: E402
from q4gguf import GGUFReader  # noqa: E402


class TinyGGUFTest(unittest.TestCase):
    def check_geometry(self, path, *, kvarn, mtp=False, sidecar=False):
        heads, width, idx_heads, idx_width, topk = (
            (16, 256, 4, 128, 2048) if kvarn else (2, 128, 2, 4, 3)
        )
        with GGUFReader(path) as model:
            self.assertLess(model.file_size, 4 * 1024 * 1024)
            self.assertEqual(model.get("general.architecture"), "nemochonk")
            self.assertEqual(model.get("nemochonk.context_length"), 8192 if kvarn else 1048576)
            self.assertEqual(model.get("nemochonk.nextn_predict_layers", 0), int(mtp))
            mask = [0, 0, 1, 1, 1, 0] + ([1] if mtp else [])
            self.assertEqual(model.get("nemochonk.block_count"), len(mask))
            for key, value in {
                "head_count": heads, "head_count_kv": mask,
                "key_length": width, "value_length": width,
                "indexer.head_count": idx_heads, "indexer.key_length": idx_width,
                "indexer.top_k": topk,
            }.items():
                self.assertEqual(model.get("nemochonk.attention." + key), value, key)

            shapes = {t.name: t.ne for t in model.tensors}
            self.assertEqual("blk.6.nextn.eh_proj.weight" in shapes, mtp)
            if sidecar:
                self.assertTrue(all(name.startswith("blk.6.") for name in shapes))
            for i, sparse in enumerate(mask):
                if not sparse or (sidecar and i != 6):
                    continue
                for key, shape in {
                    "attn_q": (16, heads * width), "attn_output": (heads * width, 16),
                    "attn_k": (16, width), "attn_v": (16, width),
                    "indexer.attn_q_b": (16, idx_heads * idx_width),
                    "indexer.attn_k": (16, idx_width), "indexer.proj": (16, idx_heads),
                }.items():
                    name = f"blk.{i}.{key}.weight"
                    self.assertEqual(shapes[name], shape, name)

    def test_legacy_default(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "tiny.gguf"
            write_tiny_gguf(path)
            self.check_geometry(path, kvarn=False)

    def test_kvarn_inline_and_sidecar(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "tiny.gguf"
            sidecar = path.with_name("mtp-tiny.gguf")
            write_tiny_gguf(path, kvarn=True, mtp=True)
            self.check_geometry(path, kvarn=True, mtp=True)
            write_tiny_gguf(path, kvarn=True, mtp=True, mtp_sidecar=sidecar)
            self.check_geometry(path, kvarn=True)
            self.check_geometry(sidecar, kvarn=True, mtp=True, sidecar=True)


if __name__ == "__main__":
    unittest.main()
