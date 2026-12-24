#!/usr/bin/env python3
"""CUDA KVarN replay regressions. Supply --gpus 0,1 to include tensor parallel."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "nemochonk"))
import make_tiny_gguf  # noqa: E402


FORMAT = (4, 3, 128, 16)
N = 16
CASES = [(0, (127, 128, 129)), (2048, (2047, 2048, 2049)), (128, (4607,))]


def prompt(length):
    return [1 + (i * 7 + 3) % 29 for i in range(length)]


def csv(ids):
    return ",".join(map(str, ids))


class Engine:
    def __init__(self, args, directory):
        self.directory = directory
        model = directory / "tiny.gguf"
        make_tiny_gguf.write_tiny_gguf(model, seed=0, pattern="MEM*E*E*EME", mtp=True, kvarn=True)
        self.gpus = args.gpus
        self.base = [args.engine, "--model", str(model), "--backend", "cuda", "--repeatable",
                     "--max-context", "8192", "--prefill-chunk", "256"]

    def options(self, fmt, stream=True, graph=True, tp=False, slots=None):
        cmd = self.base + ["--gpus", self.gpus if tp else self.gpus.split(",")[0]]
        if fmt == "f16":
            cmd += ["--kv", "f16"]
        else:
            k, v, pt, fit = fmt
            cmd += ["--k", f"kvarn{k}", "--v", f"kvarn{v}", "--kv-tail", str(pt),
                    "--kv-kvarn-iters", str(fit)]
        cmd += ["--kv-streaming", "on", "--kv-resident", "256"] if stream else ["--kv-streaming", "off"]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MAYA_NC_SLOT_", "MAYA_Q4_SLOT_"))}
        env.update(MAYA_NC_GRAPH=str(int(graph)), MAYA_NC_TP=str(int(tp)),
                   MAYA_Q4_NO_REUSE="0", MAYA_Q4_SNAPSHOT_EVERY="0")
        if slots:
            env.update(MAYA_NC_SLOT_KEEP="1", MAYA_NC_SLOT_MIN="16", MAYA_NC_SLOT_FILE=str(slots))
        return cmd, env

    def replay(self, ids, fmt=FORMAT, *, stream=False, graph=False, tp=False):
        cmd, env = self.options(fmt, stream, graph, tp)
        path = self.directory / "logits.bin"
        result = subprocess.run(cmd + ["--ids", csv(ids), "--greedy", "--no-stop", "-n", str(N),
                                       "--dump-logits", str(path)], env=env, capture_output=True,
                                text=True, timeout=180)
        assert result.returncode == 0, result.stderr
        if tp:
            assert "tensor-parallel (TP=" in result.stderr, result.stderr
        if stream:
            assert "window=256/8192" in result.stderr, result.stderr
        tokens = next(line[4:] for line in result.stdout.splitlines() if line.startswith("ids "))
        raw = path.read_bytes()
        assert np.frombuffer(raw[:8], "<u4").tolist() == [32, 0]
        logits = np.frombuffer(raw[8:], "<f4").reshape(N, 32)
        assert np.isfinite(logits).all()
        assert csv(logits.argmax(axis=1)) == tokens
        return logits

    @contextmanager
    def serve(self, fmt=FORMAT, *, mtp=False, slots=None):
        cmd, env = self.options(fmt, slots=slots)
        cmd += ["--serve", "--parallel", "1", "--prompt-cache", "8", "--drafting", "mtp" if mtp else "off"]
        with tempfile.TemporaryFile(mode="w+t") as log, subprocess.Popen(
                cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as p:
            try:
                for line in p.stdout:
                    if line.startswith("READY "):
                        break
                else:
                    raise RuntimeError("server exited before READY")
                yield p
                p.communicate("QUIT\n", timeout=30)
                assert p.returncode == 0, p.returncode
            except BaseException:
                if p.poll() is None:
                    p.kill()
                    p.wait()
                log.seek(0)
                print(log.read(), file=sys.stderr)
                raise


def generate(p, ids, expected, reused=0, options=""):
    p.stdin.write(f"GEN {N} temperature=0 no_stop=1 {options} {csv(ids)}\n")
    p.stdin.flush()
    tokens = []
    stats = {}
    for line in p.stdout:
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        elif line.startswith("DP "):
            stats = dict(field.split("=") for field in line.split()[1:])
        elif line.startswith("ERR "):
            raise RuntimeError(line)
        elif line.startswith("DONE "):
            assert int(line.split()[8]) == reused, (reused, line)
            assert tokens == expected.argmax(axis=1).tolist(), (len(ids), tokens, expected.argmax(axis=1))
            return tokens, stats
    raise RuntimeError("server exited during GEN")


def runtime(engine):
    # At PT 128, decoding from 4607 rows crosses the 384-row ring's
    # twelfth wrap. Other prompts exercise sealing and selected attention.
    for pt, lengths in CASES:
        fmt = (4, 3, pt, 16)
        for length in lengths:
            ids = prompt(length)
            reference = engine.replay(ids, fmt)
            for stream, graph in [(False, True), (True, False), (True, True)]:
                actual = engine.replay(ids, fmt, stream=stream, graph=graph)
                np.testing.assert_array_equal(actual.argmax(axis=1), reference.argmax(axis=1))
                np.testing.assert_allclose(actual, reference, atol=1e-4, rtol=0)
            if "," in engine.gpus:
                tp_reference = engine.replay(ids, fmt, tp=True)
                actual = engine.replay(ids, fmt, stream=True, graph=True, tp=True)
                np.testing.assert_array_equal(actual.argmax(axis=1), tp_reference.argmax(axis=1))
                np.testing.assert_allclose(actual, tp_reference, atol=1e-4, rtol=0)
            print(f"PASS pt={pt} prompt={length} graph and streaming replay", flush=True)

    ids = prompt(4607)
    reference = engine.replay(ids)
    with engine.serve(mtp=True) as p:
        _, stats = generate(p, ids, reference, options="spec=8 spec_n_min=7 spec_min_p=0")
        # Seven drafts plus the anchor form an eight-row verify. A single
        # accepted token skips one full round (7 offers) vs all rejections.
        assert stats["ds_kept"] == "1" and stats["ds_offered"] == "70", stats
        assert "7:0/7" in stats["pos"].split(","), stats
    print("PASS MTP partial rejection")


def topology(engine):
    failures = []
    for pt, lengths in CASES:
        for length in lengths:
            ids = prompt(length)
            for fmt in [(4, 3, pt, 16), "f16"]:
                single = engine.replay(ids, fmt)
                tp = engine.replay(ids, fmt, graph=True, tp=True)
                a, b = single.argmax(axis=1), tp.argmax(axis=1)
                mismatch = np.flatnonzero(a != b)
                label = f"prompt={length} fmt={fmt}"
                if not mismatch.size:
                    print(f"PASS {label} cross-topology replay", flush=True)
                    break
                i = mismatch[0]
                print(f"FAIL {label} first={i} maxdiff={np.abs(single[i]-tp[i]).max():.6g} "
                      f"single={csv(a)} tp={csv(b)}", flush=True)
                failures.append(label)
                # Diagnose any KVarN divergence with an unchanged f16 control.
    assert not failures, failures


def state(engine):
    ids = prompt(4607)
    reference = engine.replay(ids)
    branch = ids[:129] + [31, 30, 29]
    branch_ref = engine.replay(branch)
    with engine.serve() as p:
        generate(p, ids, reference, options="marks=129")
        generate(p, branch, branch_ref, reused=129)

    slots = engine.directory / "saved.ncslots"
    continuation = ids + reference.argmax(axis=1).tolist() + [5, 7]
    resumed = engine.replay(continuation)
    other = engine.replay(branch[::-1])
    with engine.serve(slots=slots) as p:
        generate(p, ids, reference)
        generate(p, branch[::-1], other)
        # The last sampled token has yet to be appended.
        generate(p, continuation, resumed, reused=len(ids) + N - 1)
    assert slots.stat().st_size > 0
    restart = continuation + resumed.argmax(axis=1).tolist() + [9]
    for fmt in [FORMAT, (3, 4, 128, 16), (4, 3, 0, 16), (4, 3, 128, 8)]:
        copy = engine.directory / "restart.ncslots"
        shutil.copyfile(slots, copy)
        expected = engine.replay(restart, fmt)
        with engine.serve(fmt, slots=copy) as p:
            generate(p, restart, expected, reused=len(continuation) + N - 1 if fmt == FORMAT else 0)
        print(f"PASS restart fmt={fmt}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--suite", choices=["runtime", "state", "topology", "all"], default="all")
    args = parser.parse_args()
    if args.suite == "topology" and "," not in args.gpus:
        parser.error("topology requires multiple --gpus")
    with tempfile.TemporaryDirectory(prefix="nc-kvarn-runtime-") as tmp:
        engine = Engine(args, Path(tmp))
        if args.suite in ("runtime", "all"):
            runtime(engine)
        if args.suite in ("state", "all"):
            state(engine)
        if args.suite in ("topology", "all") and "," in args.gpus:
            topology(engine)


if __name__ == "__main__":
    main()
