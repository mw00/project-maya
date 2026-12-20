"""Offline migration of independent server histories."""
import json
import tempfile
import unittest
from pathlib import Path

from serve import import_savings, savings


class ImportSavings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.target = root / "shared.json"
        self.sources = [root / "a.json", root / "b.json"]
        for i, path in enumerate(self.sources):
            ledger = savings.Ledger(path, path.name, "glm-5.3-flash")
            ledger.doc["since"] = ledger.doc["models"][path.name]["since"] = 10 + i
            ledger.add(20, 5, 3, who="test")

    def change(self, edit):
        path = self.sources[1]
        doc = json.loads(path.read_text())
        edit(doc)
        path.write_text(json.dumps(doc))

    def test_reopen_and_continue(self):
        ledger = savings.Ledger(self.sources[0], "a.json", "glm-5.3-flash")
        ledger.set_price(ledger.model, {"input": 1, "cached": 0.5, "output": 2})
        original = [path.read_bytes() for path in self.sources]
        self.assertEqual(import_savings.publish(self.target, self.sources), 2)
        shared = savings.Ledger(self.target, "b.json", ledger.model)
        self.assertEqual(shared.doc["since"], 10)
        self.assertEqual(shared.ref["cached"], 0.5)
        self.assertEqual(shared.usage()["totals"], {"read": 40, "cached": 10, "written": 6, "requests": 2})
        shared.add(1, 0, 1)
        saved = self.target.read_bytes()
        with self.assertRaises(FileExistsError):
            import_savings.publish(self.target, self.sources)
        self.assertEqual(self.target.read_bytes(), saved)
        self.assertEqual([p.read_bytes() for p in self.sources], original)

    def test_overlapping_profile(self):
        self.change(lambda d: d["models"].update({"a.json": d["models"].pop("b.json")}))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            import_savings.publish(self.target, self.sources)
        self.assertFalse(self.target.exists())

    def test_duplicate_source(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            import_savings.publish(self.target, self.sources * 2)
        self.assertFalse(self.target.exists())

    def test_bad_usage(self):
        self.change(lambda d: next(iter(d["usage"]["days"].values())).update({"bad": [1, 2, 0, 1]}))
        with self.assertRaises(ValueError):
            import_savings.publish(self.target, self.sources)
        self.assertFalse(self.target.exists())

    def test_conflicting_prices(self):
        for i, path in enumerate(self.sources):
            ledger = savings.Ledger(path, path.name, "glm-5.3-flash")
            ledger.set_price(ledger.model, {"input": i + 1, "cached": 0.5, "output": 2})
        with self.assertRaisesRegex(ValueError, "conflicting"):
            import_savings.publish(self.target, self.sources)
        self.assertFalse(self.target.exists())
