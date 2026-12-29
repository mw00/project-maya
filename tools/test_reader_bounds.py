"""Bounds checks in the GGUF and safetensors readers: a truncated file or a negative offset is refused by name,
not read as a short/misplaced slice or a bare struct.error."""
import json
import pathlib
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402
import exl3_pack  # noqa: E402


class TruncatedGguf(unittest.TestCase):
    def read(self, data):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "cut.gguf"
            p.write_bytes(data)
            with self.assertRaises(ValueError) as cm:
                GGUFFile(p)
            return str(cm.exception)

    def test_short_string_length(self):
        msg = self.read(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + b"\x01\x02\x03")
        self.assertIn("cut.gguf", msg)
        self.assertIn("string's length", msg)

    def test_short_scalar_value(self):
        msg = self.read(b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
                        + struct.pack("<Q", 1) + b"k" + struct.pack("<I", 4) + b"\x01\x02")
        self.assertIn("cut.gguf", msg)
        self.assertIn("value", msg)

    def test_short_value_type_and_array_type(self):
        msg = self.read(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1) + b"k" + b"\x04\x00")
        self.assertIn("value type", msg)
        msg = self.read(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1) + b"k"
                        + struct.pack("<I", 9) + b"\x04\x00")
        self.assertIn("element type", msg)

    def test_short_tensor_dimension_count(self):
        msg = self.read(b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
                        + struct.pack("<Q", 1) + b"k" + struct.pack("<II", 4, 7)
                        + struct.pack("<Q", 1) + b"t" + b"\x01\x02")
        self.assertIn("dimension count", msg)


class SafeTensorsOffsets(unittest.TestCase):
    def load(self, offsets):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d)
            (p / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"t": "m.safetensors"}}))
            hdr = json.dumps({"t": {"dtype": "U8", "shape": [4], "data_offsets": offsets}}).encode()
            (p / "m.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"DATA")
            return exl3_pack.SafeTensors(p)

    def test_negative_data_offset_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            self.load([-4, 0])
        self.assertIn("m.safetensors", str(cm.exception))

    def test_past_the_end_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            self.load([0, 9])
        self.assertIn("m.safetensors", str(cm.exception))

    def test_in_range_offsets_are_kept(self):
        st = self.load([0, 4])
        self.assertEqual(bytes(st.raw("t")), b"DATA")


if __name__ == "__main__":
    unittest.main()
