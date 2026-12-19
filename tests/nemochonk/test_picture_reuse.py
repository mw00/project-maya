#!/usr/bin/env python3
"""Cache reuse when a GENI prompt's picture content or layout changes.

Uses the tiny synthetic text/vision models and the CPU backend, so this test does not need a GPU.
The engine plans a restore point at the picture boundary: changing the picture may reuse only the
state before that boundary, while an appended picture after the history may reuse all of it.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
sys.path.insert(0, str(ROOT / "tests" / "nemochonk"))
import make_tiny_gguf  # noqa: E402
from test_vision import write_mmi1, write_tiny_mmproj  # noqa: E402


class Engine:
    def __init__(self, cmd: list[str], multi: bool, env: dict[str, str]):
        self.multi = multi
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, env=env)
        assert self.p.stdin is not None and self.p.stdout is not None
        while True:
            out = self.p.stdout.readline()
            if not out:
                raise RuntimeError("engine exited before READY")
            if out.startswith("READY"):
                break
            if out.startswith("ERR"):
                raise RuntimeError(out.strip())

    def request(self, line: str) -> tuple[int, list[int]]:
        if self.multi:
            line = line.replace(" temperature=0", " rid=1 temperature=0", 1)
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        tokens: list[int] = []
        while True:
            out = self.p.stdout.readline()
            if not out:
                raise RuntimeError("engine exited before DONE")
            if out.startswith("T "):
                tokens.append(int(out.split()[-1]))  # T <tok>, or T <rid> <tok>
            elif out.startswith("ERR "):
                raise RuntimeError(out.strip())
            elif out.startswith("DONE "):
                fields = out.split()
                reused_at = 9 if self.multi else 8  # multi-slot DONE has rid and two zero fields
                return int(fields[reused_at]), tokens

    def request_interrupted(self, line: str, stop_at: int) -> tuple[int, list[int], str]:
        if self.multi:
            line = line.replace(" temperature=0", " rid=1 temperature=0", 1)
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        tokens: list[int] = []
        stopped = False
        while True:
            out = self.p.stdout.readline()
            if not out:
                raise RuntimeError("engine exited before interrupted DONE")
            if out.startswith("PP ") and not stopped:
                fields = out.split()
                absolute = int(fields[2] if self.multi else fields[1])
                if absolute >= stop_at:
                    self.p.stdin.write("STOP 1\n" if self.multi else "STOP\n")
                    self.p.stdin.flush()
                    stopped = True
            elif out.startswith("T "):
                tokens.append(int(out.split()[-1]))
            elif out.startswith("ERR "):
                raise RuntimeError(out.strip())
            elif out.startswith("DONE "):
                fields = out.split()
                reused_at = 9 if self.multi else 8
                finish_at = 6 if self.multi else 5
                return int(fields[reused_at]), tokens, fields[finish_at]

    def close(self) -> None:
        if self.p.poll() is None:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=30)
        if self.p.returncode != 0:
            raise RuntimeError(f"engine exited with {self.p.returncode}")

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(ROOT / "build" / "maya-nemochonk"))
    ap.add_argument("--parallel", type=int, default=1, help="engine conversation slots (use 2 for the parallel path)")
    ap.add_argument("--prefill-chunk", type=int, default=4096)
    args = ap.parse_args()
    multi = args.parallel > 1

    with tempfile.TemporaryDirectory(prefix="nc-picture-reuse-", ignore_cleanup_errors=True) as td:
        d = pathlib.Path(td)
        gguf = d / "tiny.gguf"
        make_tiny_gguf.write_tiny_gguf(gguf, seed=0, mtp=True)
        info = subprocess.check_output([args.engine, "--info", "--model", str(gguf)], text=True)
        match = re.search(r"hidden\s+(\d+)", info)
        assert match, info
        mmproj = d / "mmproj-tiny.gguf"
        write_tiny_mmproj(mmproj, n_out=int(match.group(1)))

        red_path = d / "red.mmi1"
        blue_path = d / "blue.mmi1"
        red = np.full((16, 24, 3), (200, 30, 30), dtype=np.uint8)
        blue = np.full((16, 24, 3), (30, 30, 200), dtype=np.uint8)

        # The tiny vision model uses image breaks: nx=3, ny=2 -> 8 placeholder ids.
        span = [10, 10, 10, 12, 10, 10, 10, 13]

        def text(n: int, offset: int = 0) -> list[int]:
            return [2 + (i + offset) % 6 for i in range(n)]

        def ids_text(ids: list[int]) -> str:
            return ",".join(map(str, ids))

        def gen_line(ids: list[int]) -> str:
            return f"GEN 2 temperature=0 {ids_text(ids)}"

        def geni_line(path: pathlib.Path, ids: list[int]) -> str:
            return f"GENI 2 temperature=0 {path} {ids_text(ids)}"

        base_cmd = [args.engine, "--serve", "--model", str(gguf), "--mmproj", str(mmproj),
                    "--backend", "cpu", "--kv", "f32", "--max-context", "256",
                    "--drafting", "off", "--spec-min-p", "0", "--prefill-chunk", str(args.prefill_chunk)]

        def engine(*, use_multi: bool = multi, keep_file: pathlib.Path | None = None,
                   prompt_cache: int | None = None, prefill_chunk: int | None = None) -> Engine:
            cmd = base_cmd.copy()
            if prefill_chunk is not None:
                cmd[cmd.index("--prefill-chunk") + 1] = str(prefill_chunk)
            if use_multi:
                cmd += ["--parallel", str(args.parallel)]
            if prompt_cache is not None:
                cmd += ["--prompt-cache", str(prompt_cache)]
            env = os.environ.copy()
            env["MAYA_Q4_SLOT_KEEP"] = "1" if keep_file is not None else "0"
            if keep_file is not None:
                env["MAYA_Q4_SLOT_FILE"] = str(keep_file)
                env["MAYA_Q4_SLOT_MIN"] = "1"
                env["MAYA_Q4_SLOT_CAP"] = "4"
                env["MAYA_Q4_SLOT_FILE_MIB"] = "1"
            return Engine(cmd, use_multi, env)

        def check_cold(eng: Engine, line: str) -> tuple[int, list[int]]:
            warm_reused, warm_tokens = eng.request(line)
            cold_reused, cold_tokens = eng.request(line.replace(" temperature=0", " cold=1 temperature=0", 1))
            assert cold_reused == 0, cold_reused
            assert warm_tokens == cold_tokens, (warm_tokens, cold_tokens)
            return warm_reused, warm_tokens

        # Addition, content change, same-picture reuse, and GEN-after-GENI/removal.
        with engine() as eng:
            a = text(12)
            reused, generated = eng.request(gen_line(a))
            assert reused == 0, reused
            h1 = a + generated

            extra = text(6, 1)
            reused, generated = eng.request(gen_line(h1 + extra))
            # The last generated token is pending until the next prompt is read.
            assert reused == len(h1) - 1, (reused, len(h1) - 1, generated, h1)
            h2 = h1 + extra + generated

            prefix = text(4, 2)
            picture_at = len(h2) + len(prefix)
            ids3 = h2 + prefix + span + text(4, 3)
            write_mmi1(red_path, [(picture_at, red)])
            reused, generated = eng.request(geni_line(red_path, ids3))
            assert reused == len(h2) - 1, (reused, len(h2) - 1, picture_at)
            h3 = ids3 + generated

            # Same placeholder ids, different pixels: reuse must stop at the picture boundary.
            write_mmi1(blue_path, [(picture_at, blue)])
            ids4 = h3 + text(4, 4)
            reused, generated = eng.request(geni_line(blue_path, ids4))
            assert reused == picture_at, (reused, picture_at)
            h4 = ids4 + generated

            # The next request resends the same blue picture and may reuse the whole history.
            ids5 = h4 + text(4, 5)
            reused, generated = eng.request(geni_line(blue_path, ids5))
            assert reused == len(h4) - 1, (reused, len(h4) - 1)

            # GEN treats the old picture's placeholder ids as ordinary tokens. It may reuse only
            # before the old picture, and its output must equal a completely cold read.
            reused, _ = check_cold(eng, gen_line(ids5))
            assert reused == picture_at, (reused, picture_at)

        # Prove output equivalence, not just reuse counts, for both a changed picture and an
        # identical resend. Each warm request is immediately followed by a cold read of the same line.
        eq_ids = text(28)
        eq_ids[6:6 + len(span)] = span
        with engine() as eng:
            write_mmi1(red_path, [(6, red)])
            reused, _ = eng.request(geni_line(red_path, eq_ids))
            assert reused == 0, reused
            write_mmi1(blue_path, [(6, blue)])
            changed = eq_ids + text(3, 4)
            reused, _ = check_cold(eng, geni_line(blue_path, changed))
            assert reused == 6, (reused, 6)
            reused, _ = check_cold(eng, geni_line(blue_path, changed))
            assert reused == len(changed) - 1, (reused, len(changed) - 1)

        # Stop in the middle of a picture append. The next changed picture may use the boundary
        # restore point, but no partial red-picture state, and its tokens must match a cold read.
        interrupted_ids = text(48)
        interrupted_ids[4:4 + len(span)] = span
        with engine(prefill_chunk=1) as eng:
            write_mmi1(red_path, [(4, red)])
            interrupted = geni_line(red_path, interrupted_ids).replace("GENI 2", "GENI 1", 1)
            _, _, finish = eng.request_interrupted(interrupted, 6)
            assert "cancel" in finish, finish
            write_mmi1(blue_path, [(4, blue)])
            reused, _ = check_cold(eng, geni_line(blue_path, interrupted_ids))
            assert reused == 4, (reused, 4)

        # Move one picture while keeping every placeholder id in the prompt unchanged. The old
        # span is ordinary text in the second request; the new span carries the picture.
        old_at, new_at = 4, 16
        move_ids = text(new_at + len(span) + 4)
        move_ids[old_at:old_at + len(span)] = span
        move_ids[new_at:new_at + len(span)] = span
        with engine() as eng:
            write_mmi1(red_path, [(old_at, red)])
            reused, _ = eng.request(geni_line(red_path, move_ids))
            assert reused == 0, reused
            write_mmi1(red_path, [(new_at, red)])
            reused, _ = check_cold(eng, geni_line(red_path, move_ids))
            assert reused == old_at, (reused, old_at)

        # A cold read clears the old state. The next request must still get a restore point at the
        # picture boundary, rather than losing partial reuse after that cold read.
        cold_ids = text(32)
        cold_ids[4:4 + len(span)] = span
        with engine() as eng:
            write_mmi1(red_path, [(4, red)])
            reused, _ = eng.request(geni_line(red_path, cold_ids))
            assert reused == 0, reused
            cold_line = geni_line(red_path, cold_ids).replace(" temperature=0", " cold=1 temperature=0", 1)
            reused, _ = eng.request(cold_line)
            assert reused == 0, reused
            write_mmi1(blue_path, [(4, blue)])
            reused, _ = check_cold(eng, geni_line(blue_path, cold_ids))
            assert reused == 4, (reused, 4)

        # Restore to a point between two pictures, then change the second picture. The truncate
        # must retain metadata for the remaining prefix and plan a new boundary at the second picture.
        two_ids = text(40)
        two_ids[4:4 + len(span)] = span
        two_ids[20:20 + len(span)] = span
        two_path = d / "two.mmi1"
        two_changed_path = d / "two-changed.mmi1"
        write_mmi1(two_path, [(4, red), (20, blue)])
        write_mmi1(two_changed_path, [(4, red), (20, red)])
        with engine() as eng:
            first = geni_line(two_path, two_ids).replace(" temperature=0", " temperature=0 marks=16", 1)
            reused, _ = eng.request(first)
            assert reused == 0, reused
            rewritten = two_ids.copy()
            rewritten[18] = 2 + (rewritten[18] - 1) % 6
            second = geni_line(two_path, rewritten).replace(" temperature=0", " temperature=0 marks=16", 1)
            reused, _ = eng.request(second)
            assert reused == 16, (reused, 16)
            third = geni_line(two_changed_path, rewritten).replace(" temperature=0", " temperature=0 marks=16", 1)
            reused, _ = check_cold(eng, third)
            assert reused == 20, (reused, 20)

        # A cold read with multiple pictures must leave boundaries for later pictures as well as
        # the first one; changing only the second picture should still reuse up to that boundary.
        with engine() as eng:
            write_mmi1(two_path, [(4, red), (20, blue)])
            cold_two = geni_line(two_path, two_ids)
            reused, _ = eng.request(cold_two)
            assert reused == 0, reused
            reused, _ = eng.request(cold_two.replace(" temperature=0", " cold=1 temperature=0", 1))
            assert reused == 0, reused
            write_mmi1(two_changed_path, [(4, red), (20, red)])
            reused, _ = check_cold(eng, geni_line(two_changed_path, two_ids))
            assert reused == 20, (reused, 20)

        # The final prompt has the kept red conversation's complete token history but blue pixels.
        # With no restore points the old code would take back that red state and reuse its whole
        # history; the correct result is a cold read. The second start also checks the file-loaded path.
        keep_file = d / f"kept-{args.parallel}.ncslots"
        base = text(4)
        kept_at = len(base)
        tail_a = text(4, 10)
        tail_b = text(4, 20)
        assert tail_a != tail_b
        kept_a = base + span + tail_a
        kept_b = base + span + tail_b
        write_mmi1(red_path, [(kept_at, red)])
        write_mmi1(blue_path, [(kept_at, blue)])
        kept_c_line = ""
        kept_c_tokens: list[int] = []
        with engine(keep_file=keep_file, prompt_cache=0) as eng:
            reused, generated_a = eng.request(geni_line(red_path, kept_a))
            assert reused == 0, reused
            h_a = kept_a + generated_a
            reused, _ = eng.request(geni_line(blue_path, kept_b))
            assert reused == 0, reused
            kept_c = h_a + text(3, 30)
            kept_c_line = geni_line(blue_path, kept_c)
            reused, kept_c_tokens = eng.request(kept_c_line)
            assert reused == 0, (reused, kept_at, len(h_a) - 1)
        assert keep_file.exists(), keep_file

        # All records loaded from Q4CV have unknown picture metadata and are skipped. This is a
        # cold read, so its tokens must match the preceding cold-equivalent request bit for bit.
        with engine(keep_file=keep_file, prompt_cache=0) as eng:
            reused, tokens = eng.request(kept_c_line)
            assert reused == 0, reused
            assert tokens == kept_c_tokens, (tokens, kept_c_tokens)

    print("PICTURE REUSE TEST PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
