"""tools/test_mtp_fetch_repo.py - mtp_fetch.py as Strata v0.2.26's for another checkpoint's repository (Qwen4-35B-A3B's
at its pinned revision): --repo, the ranges read over several connections and handed on in order, a range read only
from a 206 with the asked Content-Range (#327), an inventory of another repository read again, a dropped connection
continued with fewer connections (#3214).  A fake checkpoint behind a mocked urlopen - nothing is downloaded.

    python -m unittest tools.test_mtp_fetch_repo
"""
import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mtp_fetch as M  # noqa: E402


def shard(tensors):
    """A safetensors file: [u64 header length][JSON header][data]."""
    header, data = {}, b""
    for name, blob in tensors:
        header[name] = {"dtype": "BF16", "shape": [len(blob) // 2], "data_offsets": [len(data), len(data) + len(blob)]}
        data += blob
    h = json.dumps(header).encode()
    return struct.pack("<Q", len(h)) + h + data


A, B, X = bytes(range(64)), bytes(range(100, 164)) * 2, b"\x07" * 48
FILES = {"model-1.safetensors": shard([("model.x", X), ("mtp.a", A)]), "model-2.safetensors": shard([("mtp.b", B)])}
INDEX = json.dumps({"weight_map": {"model.x": "model-1.safetensors", "mtp.a": "model-1.safetensors",
                                   "mtp.b": "model-2.safetensors"}}).encode()
HASHES = {"mtp.a": hashlib.sha256(A).hexdigest(), "mtp.b": hashlib.sha256(B).hexdigest()}
QWEN4 = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/"


class Response(io.BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status, self.headers = status, headers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Mirror:
    """urlopen for the fake checkpoint.  `ignore_range`: 200 and the whole file (`cut`: cut to the asked length, as
    the proxy in #327 did)."""

    def __init__(self, ignore_range=False, cut=False):
        self.ignore_range, self.cut, self.ranges = ignore_range, cut, []

    def __call__(self, req, timeout=None):
        name = req.full_url.rsplit("/", 1)[1]
        body = INDEX if name == "model.safetensors.index.json" else FILES[name]
        rng = req.get_header("Range")
        if rng is None:
            return Response(body, 200, {"Content-Length": str(len(body))})
        a, b = map(int, rng.split("=")[1].split("-"))
        self.ranges.append((name, a, b))
        if self.ignore_range:
            return Response(body[:b - a + 1] if self.cut else body, 200, {})
        return Response(body[a:b + 1], 206, {"Content-Range": "bytes %d-%d/%d" % (a, b, len(body))})

    @staticmethod
    def span(name, tensor):
        raw = FILES[name]
        n = struct.unpack("<Q", raw[:8])[0]
        meta = json.loads(raw[8:8 + n])[tensor]
        return 8 + n + meta["data_offsets"][0], 8 + n + meta["data_offsets"][1] - 1


class RepoOption(unittest.TestCase):
    def run_main(self, *extra):
        seen = {}
        with mock.patch.object(sys, "argv", ["mtp_fetch.py", "inventory", "--out", "unused", *extra]), \
                mock.patch.object(M, "REPO", M.REPO), \
                mock.patch.object(M, "inventory", lambda out: seen.update(repo=M.REPO, out=out)):
            M.main()
        return seen

    def test_another_repository_gets_its_closing_slash(self):
        for given in (QWEN4[:-1], QWEN4):
            with self.subTest(given=given):
                self.assertEqual(self.run_main("--repo", given), {"repo": QWEN4, "out": "unused"})

    def test_without_the_option_flash_nexts(self):
        self.assertEqual(self.run_main()["repo"], "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/")


class FetchCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.patches = [mock.patch.object(M.time, "sleep", lambda s: None), mock.patch.object(M, "REPO", QWEN4)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def fetch(self, mirror):
        with mock.patch.object(M.urllib.request, "urlopen", mirror), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            M.fetch(str(self.out), None)
        return err.getvalue()

    def tensor(self, name):
        return (self.out / "tensors" / (name + ".bin")).read_bytes()


class Ranges(FetchCase):
    def test_check_range(self):
        M.check_range(206, "bytes 10-19/100", 10, 19)
        for status, cr in ((200, None), (200, "bytes 10-19/100"), (206, "bytes 0-9/100"), (206, None)):
            with self.subTest(status=status, cr=cr), self.assertRaises(IOError):
                M.check_range(status, cr, 10, 19)

    def test_a_mirror_that_ignores_range_is_refused(self):
        for cut in (False, True):                 # (the whole file, or cut to the asked length: #327's proxy)
            with self.subTest(cut=cut), mock.patch.object(M.urllib.request, "urlopen", Mirror(True, cut)), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(IOError, "not honoured"):
                M.get(M.REPO + "model-1.safetensors", 8, 15)

    def test_fetch_from_an_honest_mirror(self):
        self.fetch(Mirror())
        self.assertEqual((self.tensor("mtp.a"), self.tensor("mtp.b")), (A, B))
        manifest = json.loads((self.out / "mtp-manifest.json").read_text())
        self.assertEqual({r["name"]: r["sha256"] for r in manifest}, HASHES)

    def test_ranges_are_read_in_parallel_and_come_back_in_order(self):
        data = bytes(range(256)) * 40
        seen = []

        def get(url, a, b):
            seen.append((a, b))
            return data[a:b + 1]

        for workers in (1, 4, 32):
            seen.clear()
            with self.subTest(workers=workers), mock.patch.object(M, "get", get):
                got = b"".join(M.ranged("u", 100, len(data) - 1, 1000, workers))
            self.assertEqual(got, data[100:])
            self.assertEqual(sorted(seen)[0], (100, 1099))

    def test_a_slow_first_range_does_not_stop_the_ones_behind_it(self):
        gate, started = threading.Event(), []

        def get(url, a, b):
            started.append(a)
            if a == 0:
                gate.wait(5)
            return bytes(b - a + 1)

        def release():                            # (the first range goes once the later ones have been started)
            for _ in range(200):
                if len(started) >= 9:
                    break
                threading.Event().wait(0.01)
            gate.set()

        threading.Thread(target=release, daemon=True).start()
        with mock.patch.object(M, "get", get):
            list(M.ranged("u", 0, 40 * 1000 - 1, 1000, 4))
        self.assertGreaterEqual(len(started), 9)  # (four connections, nine ranges started before range 0 ended)

    def test_a_failing_range_stops_the_parallel_read(self):
        def get(url, a, b):
            if a >= 2000:
                raise IOError("boom")
            return bytes(b - a + 1)

        with mock.patch.object(M, "get", get), self.assertRaises(IOError):
            list(M.ranged("u", 0, 9999, 1000, 4))

    def test_an_inventory_of_another_repository_is_read_again(self):
        self.fetch(Mirror())
        inv = json.loads((self.out / "mtp-inventory.json").read_text())
        inv["repo"] = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/"
        for r in inv["tensors"]:
            r["start"] += 1                       # (that repository's ranges: not this one's)
            r["end"] += 1
        (self.out / "mtp-inventory.json").write_text(json.dumps(inv))
        (self.out / "tensors" / "mtp.b.bin").write_bytes(B[:10])     # (half a tensor from there)
        mirror = Mirror()
        self.fetch(mirror)
        self.assertEqual(json.loads((self.out / "mtp-inventory.json").read_text())["repo"], QWEN4)
        self.assertEqual((self.tensor("mtp.a"), self.tensor("mtp.b")), (A, B))
        whole = [r for r in mirror.ranges if r[2] - r[1] + 1 in (len(A), len(B))]
        self.assertEqual(whole, [("model-1.safetensors",) + Mirror.span("model-1.safetensors", "mtp.a"),
                                 ("model-2.safetensors",) + Mirror.span("model-2.safetensors", "mtp.b")])

    def test_a_partial_tensor_is_resumed(self):
        self.fetch(Mirror())
        (self.out / "tensors" / "mtp.b.bin").write_bytes(B[:10])
        mirror = Mirror()
        self.fetch(mirror)
        a, b = Mirror.span("model-2.safetensors", "mtp.b")
        self.assertEqual([r for r in mirror.ranges if r[0] == "model-2.safetensors"],
                         [("model-2.safetensors", a + 10, b)])
        self.assertEqual(self.tensor("mtp.b"), B)


class Flaky(FetchCase):
    def test_a_connection_that_drops_mid_tensor_does_not_end_the_run(self):
        """#3214: a tensor's range fails past get()'s own retries once: the tensor goes on with fewer connections."""
        honest, fails = Mirror(), [0]

        def mirror(req, timeout=None):
            if req.get_header("Range") and req.full_url.endswith("model-2.safetensors") and fails[0] < 12:
                a, b = map(int, req.get_header("Range").split("=")[1].split("-"))
                if (a, b) == Mirror.span("model-2.safetensors", "mtp.b"):
                    fails[0] += 1
                    raise IOError("timed out")
            return honest(req, timeout)

        err = self.fetch(mirror)
        self.assertEqual(self.tensor("mtp.b"), B)
        self.assertIn("continuing with", err)

    def test_a_link_that_never_works_ends_with_a_plain_sentence(self):
        """Four tries of the tensor (waits of 5, 10 and 15 s between them), then the sentence."""
        first = Mirror.span("model-2.safetensors", "mtp.b")[0]

        def mirror(req, timeout=None):
            rng = req.get_header("Range")
            if rng and req.full_url.endswith("model-2.safetensors") and int(rng.split("=")[1].split("-")[0]) >= first:
                raise IOError("timed out")
            return Mirror()(req, timeout)

        waits = []
        with mock.patch.object(M.time, "sleep", waits.append), self.assertRaises(SystemExit) as cm:
            self.fetch(mirror)
        self.assertIn("mtp.b: the download keeps failing", str(cm.exception))
        self.assertEqual([w for w in waits if w in (5, 10, 15, 20)], [5, 10, 15])   # (get()'s own: 1 to 16, doubling)


if __name__ == "__main__":
    unittest.main()
