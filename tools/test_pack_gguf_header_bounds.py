"""pack_gguf's own Gguf reader: a truncated header is refused by name, not a bare struct.error or MemoryError."""
import pathlib
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "ds4"))
from pack_gguf import Gguf  # noqa: E402


class TruncatedGguf(unittest.TestCase):
    def read(self, data):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "cut.gguf"
            p.write_bytes(data)
            with self.assertRaises(SystemExit) as cm:
                Gguf(p)
            return str(cm.exception)

    def test_short_header(self):
        msg = self.read(b"GGUF" + b"\x03\x00\x00")
        self.assertIn("cut.gguf", msg)
        self.assertIn("header ends inside", msg)

    def test_short_metadata_type(self):
        msg = self.read(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1) + b"k" + b"\x04\x00")
        self.assertIn("metadata type", msg)

    def test_short_scalar_value(self):
        msg = self.read(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1) + b"k"
                        + struct.pack("<I", 4) + b"\x01\x02")
        self.assertIn("metadata value", msg)

    def test_short_dimension_count(self):
        msg = self.read(b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + struct.pack("<Q", 1) + b"k"
                        + struct.pack("<II", 4, 7) + struct.pack("<Q", 1) + b"t" + b"\x01\x02")
        self.assertIn("dimension count", msg)

    def test_too_many_dimensions(self):
        msg = self.read(b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + struct.pack("<Q", 1) + b"k"
                        + struct.pack("<II", 4, 7) + struct.pack("<Q", 1) + b"t" + struct.pack("<I", 0xFFFFFFFF))
        self.assertIn("dimensions", msg)


if __name__ == "__main__":
    unittest.main()
