import pathlib
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402


class HugeStringClaims(unittest.TestCase):
    """A GGUF string (a key or a value) claiming gigabytes is refused by name, not a bare MemoryError."""

    def test_a_key_claiming_2_62_bytes_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "huge.gguf"
            p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) +   # v3, 0 tensors, 2 KV pairs
                          struct.pack("<Q", 1 << 62) + b"x")        # first KV: a key claiming 2^62 bytes
            with self.assertRaises(ValueError) as cm:
                GGUFFile(p)
            self.assertIn("not a GGUF file", str(cm.exception))

    def test_a_value_claiming_2_62_bytes_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "huge.gguf"
            p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) +
                          struct.pack("<Q", 1) + b"k" +             # key: "k"
                          struct.pack("<I", 8) + struct.pack("<Q", 1 << 62) + b"x")   # a string value claiming 2^62
            with self.assertRaises(ValueError) as cm:
                GGUFFile(p)
            self.assertIn("not a GGUF file", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
