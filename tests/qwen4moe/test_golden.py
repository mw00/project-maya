#!/usr/bin/env python3
# Project Maya - qwen4moe
#
# tests/qwen4moe/test_golden.py - tests of tools/qwen4/golden.py (the quality gate of every Qwen4 quant) on the tiny
# models. The reference is llama.cpp's own output, made by tools/qwen4/oracle on a tiny model:
# tests/qwen4moe/oracle/q4tiny-full/batch.q4o holds logits at all 40 positions of the oracle's fixed prompt, so the
# tool's reference, its "_logits_" transport file and its scores are checked against rows nothing in Maya computed.
# The last test runs the engine itself (maya-qwen4moe --kld ... --kld-save) and is skipped when the tiny GGUF or the
# engine binary is not there, so the suite also runs on a checkout without bench/.
#
#     python tests/qwen4moe/test_golden.py [--engine BIN] [--gguf FILE]
#     ctest --test-dir build-q4 -R q4_golden --output-on-failure

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "qwen4"))
import golden as G  # noqa: E402
import q4oracle  # noqa: E402

ORACLE = ROOT / "tests" / "qwen4moe" / "oracle" / "q4tiny-full"
ENGINE = None
GGUF = None
N_CTX = 40  # the oracle's fixed prompt; positions 20..38 are the 19 the gate scores


def oracle_rows():
    """The oracle's tokens and its 40 logits rows of q4tiny-full."""
    f = q4oracle.read(str(ORACLE / "batch.q4o"))
    return f["tokens"].array().astype(np.int32), f["logits"].array().astype(np.float32)


class GoldenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="q4golden-")
        cls.dir = Path(cls.tmp.name)
        cls.ids, cls.logits = oracle_rows()
        cls.corpus = cls.dir / "corpus.json"
        with open(cls.corpus, "w") as f:
            json.dump({"version": 1, "name": "tiny-gate", "n_ctx": N_CTX,
                       "prompts": [{"name": "batch", "kind": "mixed", "text": "the oracle's fixed prompt",
                                    "ids": [int(i) for i in cls.ids]}]}, f, indent=1)
        cls.ref = cls.dir / "ref.golden"
        cls.kld = cls.dir / "ref.kld"
        run(cls, ["make-ref", "--corpus", str(cls.corpus), "--rows", str(ORACLE), "--out", str(cls.ref)])
        run(cls, ["make-kld", "--corpus", str(cls.corpus), "--rows", str(ORACLE), "--out", str(cls.kld)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # --- the arithmetic -------------------------------------------------------------------------------------------

    def test_reduce_matches_the_definition(self):
        rng = np.random.default_rng(11)
        rows = rng.normal(0.0, 3.0, (5, 300))
        ids, logp, tail = G.reduce_rows(rows, top=128)
        lp = G.log_softmax(rows)
        self.assertEqual(ids.shape, (5, 128))
        self.assertEqual(ids.dtype, np.int32)
        for i in range(5):
            top = np.sort(lp[i])[::-1][:128]
            np.testing.assert_allclose(logp[i], top, rtol=0, atol=1e-5)
            self.assertAlmostEqual(float(np.exp(logp[i]).sum() + tail[i]), 1.0, places=6)
            self.assertAlmostEqual(float(tail[i]), float(1.0 - np.exp(lp[i])[ids[i]].sum()), places=6)
            # every id is really in the top 128: no id left out has a higher log probability
            left = np.setdiff1d(np.arange(300), ids[i])
            self.assertLessEqual(float(lp[i][left].max()), float(logp[i].min()) + 1e-12)

    def test_a_tie_takes_the_lower_id(self):
        rows = np.zeros((1, 200))
        rows[0, :130] = 1.0
        ids, logp, tail = G.reduce_rows(rows, top=128)
        self.assertEqual(ids[0, :128].tolist(), list(range(128)))  # ascending: logp equal, the lower id first
        p_hi = 1.0 / (130.0 + 70.0 * np.exp(-1.0))  # two ids at 1.0 and 70 at 0.0 are left outside the 128
        self.assertAlmostEqual(float(tail[0]), 1.0 - 128.0 * p_hi, places=6)

    def test_a_tie_straddling_the_cut_keeps_the_lower_ids(self):
        # the partition may hand back any 128 of a tie group that crosses the cut; the rule is the lower ids
        rows = np.zeros((1, 1000))
        rows[0, :130] = 1.0
        ids, logp, tail = G.reduce_rows(rows, top=128)
        self.assertEqual(ids[0].tolist(), list(range(128)))
        self.assertTrue(bool(np.all(logp[0] == logp[0, 0])))

    def test_kl_is_exact_when_the_top_128_hold_the_mass(self):
        rng = np.random.default_rng(5)
        lp = np.full(400, -60.0)
        lp[:100] = np.linspace(0.0, -4.0, 100)
        lp -= np.log(np.exp(lp).sum())
        other = lp + rng.normal(0.0, 0.25, lp.size)
        other -= np.log(np.exp(other).sum())
        ids, val, tail = G.reduce_logp(lp)
        self.assertLess(float(tail[0]), 1e-20)
        exact = float(np.sum(np.exp(lp) * (lp - other)))
        self.assertAlmostEqual(G.position_kl(ids[0], val[0].astype(np.float64), float(tail[0]),
                                             other.astype(np.float64)), exact, delta=1e-7)
        self.assertAlmostEqual(G.position_kl(ids[0], val[0].astype(np.float64), float(tail[0]),
                                             lp.astype(np.float64)), 0.0, delta=1e-7)

    def test_a_truncated_reference_understates_a_heavy_tail(self):
        # the KL is not allowed to claim more than the whole distribution holds when the reference's tail is huge
        rng = np.random.default_rng(6)
        lp = G.log_softmax(rng.normal(0.0, 1.0, (1, 400)))[0]
        other = G.log_softmax(rng.normal(0.0, 1.0, (1, 400)))[0]
        ids, val, tail = G.reduce_logp(lp)
        exact = float(np.sum(np.exp(lp) * (lp - other)))
        self.assertLessEqual(G.position_kl(ids[0], val[0].astype(np.float64), float(tail[0]),
                                           other.astype(np.float64)), exact + 1e-9)

    # --- the corpus -----------------------------------------------------------------------------------------------

    def test_prepare_freezes_the_ids(self):
        # a stand-in tokenizer: one id a character, so a text of n characters gives n ids
        tok = self.dir / "tok.py"
        tok.write_text("import sys\nt = sys.stdin.read()\nprint(' '.join(['7'] * len(t)))\n")
        art = self.dir / "art.json"
        art.write_text(json.dumps({"version": 1, "name": "art", "n_ctx": 12,
                                   "prompts": [{"name": "long", "kind": "a", "text": "x" * 40},
                                               {"name": "short", "kind": "b", "text": "x" * 5}]}))
        out = self.dir / "frozen.json"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(G.main(["prepare", "--corpus", str(art), "--tokenize",
                                     "%s %s" % (sys.executable, tok), "--out", str(out)]), 1)
        self.assertIn("short 5", err.getvalue())
        self.assertFalse(out.exists())
        art.write_text(json.dumps({"version": 1, "name": "art", "n_ctx": 12,
                                   "prompts": [{"name": "long", "kind": "a", "text": "x" * 40},
                                               {"name": "longer", "kind": "b", "text": "y" * 19}]}))
        run(self, ["prepare", "--corpus", str(art), "--tokenize", "%s %s" % (sys.executable, tok),
                   "--out", str(out)])
        d = json.loads(out.read_text())
        self.assertEqual([len(p["ids"]) for p in d["prompts"]], [12, 12])
        self.assertEqual([p["tokens"] for p in d["prompts"]], [40, 19])
        self.assertEqual(d["prompts"][0]["ids"], [7] * 12)

    def test_prepare_keeps_the_end_of_a_long_prompt(self):
        # the corpus' prompts end on the turn the model is to answer, so the frozen window is the last n_ctx ids
        tok = self.dir / "tok_count.py"
        tok.write_text("import sys\nt = sys.stdin.read()\nprint(' '.join(str(i) for i in range(len(t))))\n")
        art = self.dir / "tail.json"
        art.write_text(json.dumps({"version": 1, "name": "tail", "n_ctx": 12,
                                   "prompts": [{"name": "count", "kind": "a", "text": "x" * 40}]}))
        out = self.dir / "tail-frozen.json"
        run(self, ["prepare", "--corpus", str(art), "--tokenize", "%s %s" % (sys.executable, tok),
                   "--out", str(out)])
        d = json.loads(out.read_text())
        self.assertEqual(d["prompts"][0]["ids"], list(range(28, 40)))
        self.assertEqual(d["prompts"][0]["tokens"], 40)

    # --- the container --------------------------------------------------------------------------------------------

    def test_the_container_round_trips_and_is_deterministic(self):
        meta = {"format": "qwen4-golden", "version": 1, "top": 4, "n_ctx": 8, "n_vocab": 6, "prompts": [{"name": "a"}]}
        arrays = {"ids": np.arange(8, dtype=np.int32).reshape(2, 4), "logp": np.full((2, 4), -0.5, np.float32),
                  "tail": np.array([0.1, 0.2], np.float32), "prompt": np.zeros(2, np.int32), "pos": np.array([4, 5])}
        a, b = self.dir / "a.golden", self.dir / "b.golden"
        G.write_golden(a, meta, arrays)
        G.write_golden(b, meta, arrays)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        m, got = G.read_golden(a)
        self.assertEqual(m, meta)
        for k in arrays:
            np.testing.assert_array_equal(got[k], arrays[k])
        with self.assertRaises(G.GoldenError):
            G.read_golden(ORACLE / "batch.q4o")

    def test_the_reference_holds_the_oracles_own_numbers(self):
        meta, arr = G.read_golden(self.ref)
        self.assertEqual(meta["n_vocab"], 640)
        self.assertEqual(int(meta["positions"]), 19)
        self.assertEqual(int(arr["pos"][0]), N_CTX // 2)
        self.assertEqual(int(arr["pos"][-1]), N_CTX - 2)
        lp = G.log_softmax(self.logits[N_CTX // 2:N_CTX - 1])
        for i in range(19):
            np.testing.assert_allclose(arr["logp"][i], np.sort(lp[i])[::-1][:128], rtol=0, atol=1e-5)
            self.assertAlmostEqual(float(np.exp(arr["logp"][i]).sum() + arr["tail"][i]), 1.0, places=6)
        self.assertEqual(meta["ids_sha256"], __import__("hashlib").sha256(
            self.ids.reshape(1, -1).astype("<i4").tobytes()).hexdigest())

    # --- the "_logits_" transport file ----------------------------------------------------------------------------

    def test_the_kld_file_round_trips(self):
        n_ctx, n_vocab, n_chunk, tokens = G.kld_header(self.kld)
        self.assertEqual((n_ctx, n_vocab, n_chunk), (N_CTX, 640, 1))
        np.testing.assert_array_equal(tokens[0], self.ids)
        lp = G.log_softmax(self.logits)
        rows = list(G.iter_kld(self.kld))
        self.assertEqual(len(rows), 19)
        for c, r, got in rows:
            self.assertEqual((c, r), (0, r))
            want = lp[N_CTX // 2 + r].astype(np.float64)
            step = np.float32((want.max() - want.min()) / 65535.0)
            self.assertLessEqual(float(np.abs(got - want).max()), 1.5 * float(step) + 1e-6)
            self.assertAlmostEqual(float(np.exp(got.astype(np.float64)).sum()), 1.0, places=3)

    # --- the scores -----------------------------------------------------------------------------------------------

    def test_a_score_against_the_oracle_rows_is_perfect(self):
        rep = self.dir / "rows.json"
        run(self, ["score", "--golden", str(self.ref), "--rows", str(ORACLE), "--report", str(rep)])
        r = json.loads(rep.read_text())
        self.assertEqual(r["overall"]["positions"], 19)
        self.assertEqual(r["overall"]["top1"], 1.0)
        self.assertLess(r["overall"]["kl"], 1e-7)
        self.assertLess(r["overall"]["kl_max"], 1e-6)
        self.assertEqual(r["candidate"]["unscored"], 0)
        self.assertEqual(r["reference"]["n_vocab"], 640)
        self.assertEqual([p["name"] for p in r["prompts"]], ["batch"])

    def test_a_perturbed_run_scores_worse(self):
        rng = np.random.default_rng(3)
        lp = G.log_softmax(self.logits).astype(np.float64)
        noisy = G.log_softmax(lp + rng.normal(0.0, 0.30, lp.shape))
        out = self.dir / "noisy.kld"
        G.write_kld(out, [[int(i) for i in self.ids]], lambda c, r: noisy[N_CTX // 2 + r])
        rep = self.dir / "noisy.json"
        run(self, ["score", "--golden", str(self.ref), "--cand-kld", str(out), "--label", "noisy",
                   "--report", str(rep)])
        r = json.loads(rep.read_text())
        self.assertEqual(r["candidate"]["label"], "noisy")
        self.assertGreater(r["overall"]["kl"], 1e-3)
        self.assertLessEqual(r["overall"]["top1"], 1.0)
        self.assertGreaterEqual(r["overall"]["kl_p99"], r["overall"]["kl_median"])

    def test_a_partial_run_needs_allow_subset(self):
        # a synthetic reference of two prompts of n_ctx 10 (positions 5..8, four a prompt): a run that covers one
        # prompt leaves four reference positions unscored, which is an error unless --allow-subset says otherwise
        rng = np.random.default_rng(9)
        rows = rng.normal(0.0, 2.0, (8, 64))
        ids, lp, tail = G.reduce_rows(rows, top=16)
        pos = list(range(5, 9))
        chunk = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]
        corpus_ids = np.asarray([chunk, [0] * 10], dtype=np.int32)
        meta = {"format": "qwen4-golden", "version": 2, "top": 16, "n_ctx": 10, "n_vocab": 64, "positions": 4,
                "ids_sha256": __import__("hashlib").sha256(corpus_ids.tobytes()).hexdigest(),
                "prompts": [{"name": "p1", "kind": "a"}, {"name": "p2", "kind": "b"}]}
        arrays = {"ids": ids, "logp": lp, "tail": tail, "prompt": np.repeat([0, 1], 4).astype(np.int32),
                  "pos": np.asarray(pos * 2, np.int32), "corpus_ids": corpus_ids}
        ref = self.dir / "synthetic.golden"
        G.write_golden(ref, meta, arrays)
        cand = self.dir / "one.kld"
        G.write_kld(cand, [chunk], lambda c, r: G.log_softmax(rows[r])[0])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(G.main(["score", "--golden", str(ref), "--cand-kld", str(cand)]), 1)
        self.assertIn("have no row in the run", err.getvalue())
        rep = self.dir / "subset.json"
        run(self, ["score", "--golden", str(ref), "--cand-kld", str(cand), "--allow-subset", "--report", str(rep)])
        r = json.loads(rep.read_text())
        self.assertEqual((r["candidate"]["positions"], r["candidate"]["unscored"]), (4, 4))
        self.assertEqual([p["positions"] for p in r["prompts"]], [4, 0])

    def test_a_run_of_another_length_is_refused(self):
        lp = G.log_softmax(self.logits).astype(np.float64)
        longer = list(self.ids[:N_CTX - 4]) + [1, 2, 3, 4]  # n_ctx 40 but other tokens: still the same geometry
        out = self.dir / "wrong.json"
        G.write_kld(self.dir / "longer.kld", [longer], lambda c, r: lp[N_CTX // 2 + r])
        h = self.dir / "header.golden"
        G.write_golden(h, {"n_ctx": N_CTX + 4, "n_vocab": 640, "top": 4, "positions": 3,
                           "prompts": [{"name": "batch", "kind": "mixed"}]},
                       {"ids": np.zeros((3, 4), np.int32), "logp": np.zeros((3, 4), np.float32),
                        "tail": np.zeros(3, np.float32), "prompt": np.zeros(3, np.int32),
                        "pos": np.asarray([22, 23, 24], np.int32),
                        "corpus_ids": np.zeros((1, N_CTX + 4), np.int32)})
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(G.main(["score", "--golden", str(h), "--cand-kld", str(self.dir / "longer.kld"),
                                     "--report", str(out)]), 1)
        self.assertIn("the reference", err.getvalue())
        self.assertFalse(out.exists())

    def test_a_run_of_other_ids_is_refused(self):
        # the same geometry (n_ctx, vocabulary, chunks) but one token of the stream differs: the rows would line up
        # by position alone and the report would be silently wrong, so score must refuse it
        lp = G.log_softmax(self.logits).astype(np.float64)
        other = [int(i) for i in self.ids]
        other[0] = (other[0] + 1) % 640
        cand = self.dir / "other-ids.kld"
        G.write_kld(cand, [other], lambda c, r: lp[N_CTX // 2 + r])
        rep = self.dir / "other-ids.json"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(G.main(["score", "--golden", str(self.ref), "--cand-kld", str(cand),
                                     "--report", str(rep)]), 1)
        self.assertIn("frozen ids", err.getvalue())
        self.assertFalse(rep.exists())

    def test_make_ref_and_make_kld_refuse_the_oracle_rows_of_other_ids(self):
        # the oracle's own prompt tokens are what the reference's rows describe: a corpus re-tokenized since the rows
        # were made is refused before a golden or a transport file of the wrong stream exists
        ids = [int(i) for i in self.ids]
        ids[3] = (ids[3] + 1) % 640
        art = self.dir / "other-corpus.json"
        art.write_text(json.dumps({"version": 1, "name": "other", "n_ctx": N_CTX,
                                   "prompts": [{"name": "batch", "kind": "mixed", "ids": ids}]}))
        ref, kld = self.dir / "other-ref.golden", self.dir / "other-ref.kld"
        for cmd, out in (("make-ref", ref), ("make-kld", kld)):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(G.main([cmd, "--corpus", str(art), "--rows", str(ORACLE), "--out", str(out)]), 1)
            self.assertIn("frozen ids", err.getvalue())
            self.assertFalse(out.exists())

    # --- the engine -----------------------------------------------------------------------------------------------

    def test_the_engine_scores_near_zero(self):
        if not GGUF or not Path(GGUF).is_file():
            self.skipTest("the tiny GGUF is not there (bench/qwen4moe/q4tiny-full.gguf): engine part skipped")
        if not ENGINE or not Path(ENGINE).is_file():
            self.skipTest("the engine binary is not there: engine part skipped")
        out = self.dir / "engine.kld"
        run(self, ["run", "--engine", str(ENGINE), "--model", str(GGUF), "--ref", str(self.kld), "--out", str(out)])
        rep = self.dir / "engine.json"
        run(self, ["score", "--golden", str(self.ref), "--cand-kld", str(out), "--label", "tiny-full",
                   "--report", str(rep)])
        r = json.loads(rep.read_text())
        self.assertEqual(r["candidate"]["positions"], 19)
        self.assertLess(r["overall"]["kl"], 0.02, "the F32 tiny model should score near zero KL against llama.cpp")
        self.assertGreaterEqual(r["overall"]["top1"], 0.5)


def run(case, argv):
    """golden.py's command line, with its output swallowed unless it fails."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        code = G.main(argv)
    if code != 0:
        case.fail("golden.py %s failed:\n%s" % (" ".join(argv), buf.getvalue()))
    return code


def main():
    global ENGINE, GGUF
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", help="maya-qwen4moe (the last test is skipped without it)")
    ap.add_argument("--gguf", help="q4tiny-full.gguf (the last test is skipped without it)")
    a, rest = ap.parse_known_args()
    ENGINE, GGUF = a.engine, a.gguf
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)


if __name__ == "__main__":
    main()
