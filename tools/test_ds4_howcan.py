"""Offline tests for the optional DS4 basis export. No model or network required."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tools.ds4 import extract_howcan as export


class HowCanTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name) / "basis.pt"
        self.dst = Path(temp.name) / "basis.bin"

    def test_bad_storage(self):
        for member, size in [("data.pkl", 1), (export.MEMBER, 4), (export.MEMBER, export.SIZE)]:
            with self.subTest(member=member, size=size):
                with ZipFile(self.src, "w") as z:
                    z.writestr(member, bytes(size))
                with self.assertRaises(ValueError):
                    export.extract(self.src, self.dst)
                self.assertFalse(self.dst.exists())

    def test_exact_bytes_and_no_overwrite(self):
        data = bytes(range(256)) * (export.SIZE // 256)
        with ZipFile(self.src, "w") as z:
            z.writestr(export.MEMBER, data)
            z.writestr("subspace_L15_1214/data.pkl", b"invalid pickle")
        with patch.object(export, "SHA256", hashlib.sha256(data).hexdigest()):
            export.extract(self.src, self.dst)
            self.assertEqual(self.dst.read_bytes(), data)
            with self.assertRaises(FileExistsError):
                export.extract(self.src, self.dst)
