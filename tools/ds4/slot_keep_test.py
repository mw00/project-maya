#!/usr/bin/env python3
"""tools/ds4/slot_keep_test.py - the kept conversations (MAYA_DS4_SLOT_KEEP): a prompt that does not continue the
conversation in the model takes the kept one it does continue back, so A, B, A's next turn reads only the new tokens.

    python tools/ds4/slot_keep_test.py --pack /mnt/data/models/.../maya-ds4 [--exe build/maya-ds4] [--gpus 0,2,1]
                                       [--config maya-ds4.json]

The engine gets the environment this test inherits plus, with `--config <maya-ds4.json>`, that config's DeepSeek
settings (`DS4_*` and the `MAYA_DS4_*` names, under the names the engine reads): on a unified-memory APU the pool it
sizes from hipMemGetInfo is not the one a config pins (`DS4_POOL_GB`), and there a QUIT can hang for its 300 s.  The
slot settings this test sets win over the config's - the test decides what it measures.

Nine runs of the engine's `--serve` protocol (greedy, spec=0 so the state's position is the answer's, exactly):
  no-keep  A, B, A's next turn (MAYA_DS4_SLOT_KEEP=0)  the reference: reused 0, and its answer to A builds the turn
                                                       every later run sends, so they all send the same prompt byte
                                                       for byte (then the branch runs' turns, for their answers)
  no-keep  the same again, a second process            two full reads of that one prompt: the engine's own run-to-run
                                                       determinism (a prompt's path is not promised to be identical
                                                       across runs, so this is measured, not assumed)
  in-run   A, B, A's next turn, one process            the third request reports A's full prefix as reused
  cancel   A, a read a STOP ends, A's next turn       the STOP leaves the shared start (the GEN's `shared=`) and
                                                       nothing else in the model - A's next turn takes A's
                                                       conversation back from its slot, not the start alone
  kept     A, B, then QUIT                             the folder keeps both conversations (2 .bin + .meta, under a
                                                       0.05 GB MAYA_DS4_SLOT_GB)
  restart  A's next turn alone, a new process          the same prefix reused, from the folder - into which a
                                                       conversation that lists a piece which is not there was put: the
                                                       start removes it, and no other for the room it claims; at the
                                                       run's end A is written again, and only what is new of it: the
                                                       pieces it shares with the one it continues are not written again
  evict    A, B, C into a folder capped at A+B's bytes three conversations cannot fit: the least recently used (A) is
                                                       gone, B and C stay
  branch   A, B, then two turns that continue A        A1 and A2 (A with one turn, A with another) are in the folder
           differently, then QUIT                      and A is not; what they share of A - the rows of its full 4,096
                                                       tokens - is there once (the pieces their .meta files both list)
  back     D, A1's next turn, A2's next turn, a new    both come back whole from the folder, with A long gone; with one
           process, one conversation in RAM, the       conversation in RAM and the folder full, B is taken for room
           folder capped at its bytes                  while A1's pieces are listed only by the RAM slot that goes on
                                                       from it - they stay, and its write adds only what is new

The prompts are real text - this repo's tokenizer corpus, tokenized through the pack's tokenizer - not random ids:
random ids draw near-tie logits, where two greedy runs print different tokens and nothing can be compared.  spec=0 is
deliberate: with the drafter a request's state can end a few tokens past its last printed one (a draft accepted before
max_new cut it), and the next prompt - which has only the printed answer - would then not be a prefix of it; the slot
would not be taken and the count would say so.  The state itself is the same either way (the drafter's blocks are in
it).

The greedy check: when two full no-keep reads of the same prompt agree, the slot runs must print the reference's
tokens; when they do not, the engine's prompt path is not run-to-run deterministic, and the slot runs are compared
against both reads instead of claiming identity.  The reuse counts are only claimed for a run whose own answer to A
is the reference's (the prompt's answer is the reference's, so another answer is not continued past the common part).

Exit 0: every check passed.  1: a check failed (the reason is printed).  2: the engine did not start or
answer, or the pack's tokenizer is missing.
"""
from __future__ import annotations

import argparse
import json
import os
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import maya_names  # noqa: E402  (tools/) a model config's settings under the names the engine reads

if os.name == "nt":      # PeekNamedPipe, below: select() takes only sockets on Windows (WinError 10093)
    import ctypes
    import ctypes.wintypes
    import msvcrt


def _readable(stream, timeout_s: float) -> bool:
    """Whether a read on `stream` would not block within `timeout_s` (data or end): select() on POSIX, PeekNamedPipe on Windows."""
    if os.name != "nt":
        r, _, _ = select.select([stream], [], [], timeout_s)
        return bool(r)
    end = time.monotonic() + timeout_s
    handle = msvcrt.get_osfhandle(stream.fileno())
    while True:
        avail = ctypes.wintypes.DWORD(0)
        if not ctypes.windll.kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None):
            return True      # (the pipe is closed: the read reports the end)
        if avail.value:
            return True
        left = end - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(0.02, left))


CORPUS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer_corpus.txt")
META_MAGIC = 0x344154454d345344   # "DS4META4" (little endian): a slot's .meta, as src/ds4/ds4_main.cpp writes it
META_MAGIC_3 = 0x334154454d345344   # "DS4META3": the same without the pieces (a slot from before they were)
PIECE_MAGIC = b"MAYAPIEC"           # a piece file: this, the piece's bytes, this again (maya/core/slot_pieces.hpp)
DS4_ENV = ("DS4_", "MAYA_DS4_", "STRATA_DS4_")   # (the engine's own names: it takes an older STRATA_DS4_* as MAYA_DS4_* at start)


def text_tokens(tok, salt: str, n: int) -> list[int]:
    """`n` tokens of real text (through the pack's tokenizer, tools/strata_tokenizer.py): the corpus's passages, each
    numbered under `salt` (so two prompts diverge at their first words), repeated until long enough and cut at `n`."""
    with open(CORPUS, encoding="utf-8", newline="") as f:   # (CRLF kept: the tokenizer's boundaries depend on it)
        text = f.read()
    out: list[int] = []
    i = 0
    while len(out) < n:
        out += tok.encode(f"{salt} {i}.\n{text}\n", parse_special=False)
        i += 1
    return out[:n]


def meta_read(path: str) -> dict | None:
    """A slot's .meta, as the engine writes it: the magic, its identity (length, bytes), the state's size, its tokens,
    its checkpoints (count, positions), its pictures (count, (start, hash) each), its pieces (count; each the hash of
    its bytes and its ranges in the state: count, (offset, bytes) each - DS4META4; a DS4META3 has none), the magic
    again.  -> {"bytes", "tokens", "pics": [(start, hash)], "pieces": [(file name, the piece's bytes, ranges)]};
    None: not one of the engine's .meta files, or damaged."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        m0, il = struct.unpack_from("<QQ", data, 0)
        if m0 not in (META_MAGIC, META_MAGIC_3):
            return None
        size, nt = struct.unpack_from("<QQ", data, 16 + il)
        toks = list(struct.unpack_from("<%di" % nt, data, 32 + il))
        (nc,) = struct.unpack_from("<Q", data, 32 + il + 4 * nt)
        off = 40 + il + 4 * nt + 8 * nc
        (np,) = struct.unpack_from("<Q", data, off)
        pics = [struct.unpack_from("<qQ", data, off + 8 + 16 * k) for k in range(np)]
        off += 8 + 16 * np
        pieces = []
        if m0 == META_MAGIC:
            (nq,) = struct.unpack_from("<Q", data, off)
            off += 8
            for _ in range(nq):
                h, nr = struct.unpack_from("<QQ", data, off)
                b = sum(struct.unpack_from("<%dQ" % (2 * nr), data, off + 16)[1::2])   # (its ranges' bytes)
                pieces.append((f"slot-{h:016x}-{b}.piece", b, nr))
                off += 16 + 16 * nr
        (m1,) = struct.unpack_from("<Q", data, off)
    except (OSError, struct.error):
        return None
    return {"bytes": size, "tokens": toks, "pics": pics, "pieces": pieces} if m1 == m0 else None


def meta_tokens(path: str) -> list[int] | None:
    """A slot's .meta: its tokens (None: not one of the engine's .meta files, or damaged)."""
    m = meta_read(path)
    return m["tokens"] if m else None


def folder_files(path: str) -> dict[str, tuple[int, int, int]]:
    """A folder's conversations as files - every .bin and every piece: {name: (bytes, inode, modification time)}, so
    two of them say what a run in between wrote (a file that is new, or not the file it was)."""
    out = {}
    for fn in os.listdir(path):
        if fn.startswith("slot-") and fn.endswith((".bin", ".piece")):
            st = os.stat(os.path.join(path, fn))
            out[fn] = (st.st_size, st.st_ino, st.st_mtime_ns)
    return out


def folder_bytes(path: str) -> int:
    """What MAYA_DS4_SLOT_GB counts: the folder's .bin files and its pieces, a piece once."""
    return sum(v[0] for v in folder_files(path).values())


def folder_metas(path: str) -> list[dict]:
    """The folder's conversations (meta_read, and "bin": the .bin's name), those whose .bin is there."""
    out = []
    for fn in sorted(os.listdir(path)):
        m = meta_read(os.path.join(path, fn)) if fn.endswith(".meta") else None
        if m is not None and os.path.exists(os.path.join(path, fn[:-5] + ".bin")):
            m["bin"] = fn[:-5] + ".bin"
            out.append(m)
    return out


def plant_claim(path: str, toks: list[int]) -> str:
    """A conversation whose .meta is the engine's own in all but its pieces - this model's identity (taken from a
    .meta of the folder), `toks`, both magics - beside a 10-byte .bin: it lists one piece of 2^60 bytes, which is not
    there.  -> the .meta's name.  Counted by its list it puts the folder far over any MAYA_DS4_SLOT_GB, and the
    least recently used conversations - every other one - would go for room; the start must not keep it."""
    with open(os.path.join(path, next(f for f in sorted(os.listdir(path)) if f.endswith(".meta"))), "rb") as f:
        data = f.read()
    (il,) = struct.unpack_from("<Q", data, 8)
    meta = struct.pack("<QQ", META_MAGIC, il) + data[16:16 + il] + struct.pack("<QQ", 10 + 2**60, len(toks))
    meta += struct.pack("<%di" % len(toks), *toks) + struct.pack("<QQ", 0, 0)   # (no checkpoints, no pictures)
    meta += struct.pack("<QQQ", 1, 0x1234, 1) + struct.pack("<QQ", 10, 2**60) + struct.pack("<Q", META_MAGIC)
    name = "slot-9999999999999-1.meta"
    with open(os.path.join(path, name[:-5] + ".bin"), "wb") as f:
        f.write(b"x" * 10)
    with open(os.path.join(path, name), "wb") as f:
        f.write(meta)
    newest = max(os.stat(os.path.join(path, f)).st_mtime for f in os.listdir(path)) + 60
    os.utime(os.path.join(path, name), (newest, newest))   # (the most recently used: the last the cap would take)
    return name


def pieces_wrong(path: str) -> str:
    """What is wrong with a folder's pieces ("": nothing): every piece a .meta lists is a file of its bytes between
    two magics, the .bin holds the rest of the state, and no other piece file is there."""
    files = folder_files(path)
    listed = set()
    for m in folder_metas(path):
        for name, size, _ in m["pieces"]:
            if files.get(name, (None,))[0] != size + 2 * len(PIECE_MAGIC):
                return f"{m['bin']} lists {name}, which is not there with its {size} bytes"
            if name not in listed:
                with open(os.path.join(path, name), "rb") as f:
                    ends = f.read(8), f.seek(-8, os.SEEK_END) and f.read(8)
                if ends != (PIECE_MAGIC, PIECE_MAGIC):
                    return f"{m['bin']} lists {name}, which has no magic at an end"
            listed.add(name)
        if files[m["bin"]][0] != m["bytes"] - sum(p[1] for p in m["pieces"]):
            return f"{m['bin']} is not the state without its pieces"
    left = [f for f in files if f.endswith(".piece") and f not in listed]
    return f"{len(left)} piece file(s) no conversation lists ({left[0]} ...)" if left else ""


class Engine:
    """One `maya-ds4 --serve` process: its INFO/READY lines, then `GEN` in, `T` / `DONE` out."""

    def __init__(self, exe: str, args: list[str], env: dict):
        self.exe, self.args, self.env = exe, args, env
        self.notes: list[str] = []      # every NOTE line the engine printed (the slots' own lines too)
        self.proc = None
        self.err = None
        self.err_path = ""
        self.buffer = b""
        self.ready = ""

    def start(self, timeout: float) -> None:
        env = dict(os.environ)
        env.update(self.env)
        fd, self.err_path = tempfile.mkstemp(prefix="ds4-slots-err-")
        self.err = os.fdopen(fd, "wb")
        self.proc = subprocess.Popen([self.exe, *self.args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.err, env=env, bufsize=0)
        end = time.monotonic() + timeout
        while True:
            line = self._line(end)
            if line.startswith("READY "):
                self.ready = line
                return
            if line.startswith("NOTE "):
                self.notes.append(line[5:].strip())
            elif line.startswith("ERR "):
                raise RuntimeError("the engine refused to start: " + line)

    def _line(self, end: float) -> str:
        while b"\n" not in self.buffer:
            left = end - time.monotonic()
            if left <= 0:
                raise RuntimeError("the engine did not answer in time")
            if self.proc.poll() is not None:
                raise RuntimeError(f"the engine ended (exit {self.proc.returncode})")
            if not _readable(self.proc.stdout, min(left, 1.0)):
                continue
            chunk = os.read(self.proc.stdout.fileno(), 1 << 16)
            if not chunk:
                raise RuntimeError("the engine's output ended")
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line.decode("utf-8", "replace").strip()

    def request(self, prompt: list[int], max_new: int, spec: int = 0, timeout: float = 3600.0, keys: str = "",
                stop_after_pp: int = 0) -> dict:
        """`keys`: the GEN line's own keys ("shared=2000", "marks=12"); `stop_after_pp`: a STOP after that many PP
        progress lines of the prompt read - the read ends there, as a client's Escape does (DONE ... cancel)."""
        self.proc.stdin.write(f"GEN {max_new} {keys + ' ' if keys else ''}spec={spec} "
                              f"{','.join(str(t) for t in prompt)}\n".encode())
        self.proc.stdin.flush()
        out = {"tokens": [], "reused": None, "prompt": None, "finish": None, "s": 0.0}
        t0 = time.monotonic()
        end = t0 + timeout
        pp = 0
        while True:
            line = self._line(end)
            if stop_after_pp and line.startswith("PP"):
                pp += 1
                if pp == stop_after_pp:
                    self.proc.stdin.write(b"STOP\n")
                    self.proc.stdin.flush()
            elif line.startswith("T "):
                out["tokens"].append(int(line[2:]))
            elif line.startswith("ERR "):
                out["error"] = line[4:]
                out["s"] = time.monotonic() - t0
                return out
            elif line.startswith("DONE "):
                f = line.split()
                out["generated"], out["prompt"], out["finish"] = int(f[1]), int(f[2]), f[5]
                out["reused"] = int(f[8])
                out["s"] = time.monotonic() - t0
                return out
            elif line.startswith("NOTE "):
                self.notes.append(line[5:].strip())

    def quit(self, timeout: float = 300.0) -> None:
        try:
            self.proc.stdin.write(b"QUIT\n")
            self.proc.stdin.flush()
        except OSError:
            pass
        end = time.monotonic() + timeout
        while time.monotonic() < end and self.proc.poll() is None:
            if not _readable(self.proc.stdout, 0.2):
                continue
            chunk = os.read(self.proc.stdout.fileno(), 1 << 16)
            if not chunk:
                break
            self.buffer += chunk
            while b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                line = line.decode("utf-8", "replace").strip()
                if line.startswith("NOTE "):
                    self.notes.append(line[5:].strip())
        try:
            self.proc.wait(timeout=max(1.0, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            self.proc.kill()
            raise RuntimeError("the engine did not end after QUIT")

    def stderr_lines(self) -> list[str]:
        """The engine's stderr once it has ended (run() checks its `ds4 slots:` lines: a slot that failed to be set
        aside, taken back or written is a failure of this test, not a log line)."""
        if not self.err_path:
            return []
        try:
            self.err.close()
        except (OSError, AttributeError):
            pass
        with open(self.err_path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        try:
            os.unlink(self.err_path)
        except OSError:
            pass
        return lines


def config_env(path: str) -> dict[str, str]:
    """A model config's DeepSeek settings, under the names the engine reads: a unified-memory APU's `DS4_POOL_GB` (its
    pool is otherwise sized from hipMemGetInfo), the streaming and the tiers it pins."""
    cfg = maya_names.env_in(json.loads(Path(path).read_text(encoding="utf-8-sig")))   # (a BOM: Notepad)
    return {k: str(v) for k, v in (cfg.get("env") or {}).items() if k.startswith(DS4_ENV)}


def engine_env(settings: dict, keep: bool, slots: str, slot_gb: float | None) -> dict[str, str]:
    """The engine's environment: the config's settings first, this test's slot settings over them (the test decides
    what it measures)."""
    env = dict(settings)
    env.update({"MAYA_DS4_SLOT_KEEP": "1" if keep else "0", "MAYA_DS4_SLOT_DIR": slots})
    if slot_gb is not None:
        env["MAYA_DS4_SLOT_GB"] = str(slot_gb)
    return env


def run(exe: str, gpus: list[int], pack: str, ctx: int, slots: str, keep: bool,
        steps: list[tuple],
        max_new: int, slot_gb: float | None = None, settings: dict | None = None) -> tuple[dict, list[str], float]:
    """One engine process: each step (a name, and a function of the answers so far that gives its prompt) in order; a
    third element is Engine.request's own keywords (`{"keys": "shared=2000"}`).
    `settings`: the config's engine settings (config_env), the slot settings here over them."""
    env = engine_env(settings or {}, keep, slots, slot_gb)
    args = [*(("--gpus", ",".join(str(g) for g in gpus)) if gpus else ()), "--pack", pack, "--max-context", str(ctx),
            "--dspark", "on", "--threads", "on", "--vision", "off", "--expert-profile", "none", "--serve"]
    eng = Engine(exe, args, env)
    t0 = time.monotonic()
    answers: dict[str, dict] = {}
    try:
        eng.start(timeout=1800.0)
        load_s = time.monotonic() - t0
        for step in steps:
            name, make = step[0], step[1]
            prompt = make(answers)
            answers[name] = eng.request(prompt, max_new, **(step[2] if len(step) > 2 else {}))
            if "error" in answers[name]:
                raise RuntimeError(f"{name}: {answers[name]['error']}")
            answers[name]["len"] = len(prompt)
    finally:
        if eng.proc is not None:
            eng.quit()
        err = eng.stderr_lines()
    for line in err:   # (a slot that failed to be set aside, taken back or written: this test's failure, not a log line)
        if line.startswith("ds4 slots:") and "failed" in line:
            raise RuntimeError("the engine: " + line)
    return answers, eng.notes, load_s


def main() -> int:
    ap = argparse.ArgumentParser(description="the kept conversations (MAYA_DS4_SLOT_KEEP): A, B, then A's next turn")
    ap.add_argument("--pack", required=True, help="the model's pack dir (maya-ds4)")
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "build", "maya-ds4"), help="the engine (default: <repo>/build/maya-ds4)")
    ap.add_argument("--gpus", default="", help="the GPUs (default: every visible one, the engine's own split)")
    ap.add_argument("--config", default="", help="a model config (maya-ds4.json): its DS4_/MAYA_DS4_ settings go to the "
                                                "engine - an APU's DS4_POOL_GB, else its pool is sized from hipMemGetInfo "
                                                "and its QUIT can hang for 300 s; the slot settings here win over it")
    ap.add_argument("--ctx", type=int, default=32768, help="--max-context")
    ap.add_argument("--len-a", type=int, default=12000, help="A's prompt (tokens)")
    ap.add_argument("--len-b", type=int, default=9000, help="B's prompt (tokens)")
    ap.add_argument("--len-c", type=int, default=4000, help="C's prompt (tokens, the eviction run; shorter than A, so "
                                                             "B and C fit under A+B's bytes once A is gone)")
    ap.add_argument("--len-turn", type=int, default=64, help="A's next turn's new tokens")
    ap.add_argument("--max-new", type=int, default=24, help="the answers' length (greedy)")
    a_ = ap.parse_args()
    settings = config_env(a_.config) if a_.config else {}

    if not os.path.exists(a_.exe):
        print(f"{a_.exe}: no engine - build it first (cmake --build build --target maya-ds4)", flush=True)
        return 2
    try:
        from strata_tokenizer import Tokenizer   # (tools/strata_tokenizer.py's own: `regex`)
    except ImportError as e:
        print(f"the tokenizer cannot be imported: {e} (pip install regex)", flush=True)
        return 2
    try:
        tok = Tokenizer.from_dir(os.path.join(a_.pack, "tokenizer"))
    except (OSError, ValueError) as e:
        print(f"{os.path.join(a_.pack, 'tokenizer')}: no tokenizer (the prompts are real text): {e}", flush=True)
        return 2
    a = text_tokens(tok, "Conversation A.", a_.len_a)
    b = text_tokens(tok, "Conversation B.", a_.len_b)
    c = text_tokens(tok, "Conversation C.", a_.len_c)
    turn = text_tokens(tok, "The next turn:", a_.len_turn)
    turn2 = text_tokens(tok, "Another turn:", a_.len_turn)     # (the branch: A goes on with this one instead)
    turn3 = text_tokens(tok, "One more turn:", a_.len_turn)    # (and each branch's own next turn)
    d = text_tokens(tok, "Conversation D.", a_.len_b)          # (as long as B: it takes B's room in the folder)
    gpus = [int(g) for g in a_.gpus.split(",") if g.strip()]
    max_new = a_.max_new
    ok = True

    def check(what: str, cond: bool) -> None:
        nonlocal ok
        print(("  ok    " if cond else "  FAIL  ") + what, flush=True)
        ok = ok and cond

    def print_diff(name: str, x: list[int], y: list[int]) -> None:
        d = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
        print(f"        {name}: token {d}: {x[d:d + 4]} vs {y[d:d + 4]}", flush=True)

    tmp = tempfile.mkdtemp(prefix="ds4-slots-")
    dir_inrun = os.path.join(tmp, "in-run")
    dir_kept = os.path.join(tmp, "kept")
    dir_evict = os.path.join(tmp, "evict")
    dir_branch = os.path.join(tmp, "branch")
    try:
        print("no-keep: A, B, A's next turn, one process (MAYA_DS4_SLOT_KEEP=0, the reference)", flush=True)
        # (then the branch runs' prompts, continued in place: what A1's and A2's next turns answer without slots)
        r0, _, _ = run(a_.exe, gpus, a_.pack, a_.ctx, os.path.join(tmp, "off-1"), False,
                       [("A", lambda _: a), ("B", lambda _: b),
                        ("A-turn", lambda ans: a + ans["A"]["tokens"] + turn),
                        ("A1-next", lambda ans: a + ans["A"]["tokens"] + turn + ans["A-turn"]["tokens"] + turn3),
                        ("A2", lambda ans: a + ans["A"]["tokens"] + turn2),
                        ("A2-next", lambda ans: a + ans["A"]["tokens"] + turn2 + ans["A2"]["tokens"] + turn3)],
                       max_new, settings=settings)
        ref, ref_a = r0["A-turn"], r0["A"]["tokens"]
        print(f"        A {len(a)} tok in {r0['A']['s']:.0f} s, B {len(b)} tok in {r0['B']['s']:.0f} s; A's next turn "
              f"{ref['len']} tok in {ref['s']:.0f} s, reused {ref['reused']}", flush=True)
        check(f"no-keep: without slots the turn starts over (reused {ref['reused']})", ref["reused"] == 0)

        print("no-keep: the same prompts once more, a second process (the engine's own run-to-run prompt path)",
              flush=True)
        r0b, _, _ = run(a_.exe, gpus, a_.pack, a_.ctx, os.path.join(tmp, "off-2"), False,
                        [("A", lambda _: a), ("B", lambda _: b), ("A-turn", lambda _: a + ref_a + turn)], max_new,
                        settings=settings)
        ref2 = r0b["A-turn"]
        same_a = r0b["A"]["tokens"] == ref_a
        same_turn = ref2["tokens"] == ref["tokens"]
        print(f"        A's own answer {'matched' if same_a else 'DIFFERED from'} the reference's "
              f"({len(ref_a)} tokens); the next turn's tokens {'matched' if same_turn else 'DIFFERED'}", flush=True)
        if not same_a:
            print_diff("the second read's A answer vs the reference's", r0b["A"]["tokens"], ref_a)
        if not same_turn:
            print_diff("the second read's turn vs the reference's", ref2["tokens"], ref["tokens"])
        deterministic = same_a and same_turn
        if not deterministic:
            print("        the engine's prompt path is not run-to-run deterministic: two full no-keep reads of the "
                  "same prompt differ - the slot runs are compared against both, not claimed identical to one",
                  flush=True)

        def a_answer(name: str, x: dict) -> None:
            print(f"        {name}: A's own answer {'matched' if x['A']['tokens'] == ref_a else 'DIFFERED from'} the "
                  f"reference's ({len(x['A']['tokens'])} tokens)", flush=True)

        def reuse_check(name: str, got: int, ans: list[int]) -> None:
            # (the state the run holds is A and all but the answer's last fed token: the reference's prompt continues
            #  exactly that - when the run's own answer is the reference's)
            if ans == ref_a:
                check(f"{name}: reuses A's full prefix ({got} of {len(a) + len(ref_a) - 1})",
                      got == len(a) + len(ref_a) - 1)
            else:
                print(f"        {name}: its answer to A is not the reference's, so the reference's prompt is not "
                      f"continued by it past the common part - reused {got}, not claimed", flush=True)

        print("in-run: A, B, A's next turn, one process (the slots in RAM)", flush=True)
        r1, _, load1 = run(a_.exe, gpus, a_.pack, a_.ctx, dir_inrun, True,
                           [("A", lambda _: a), ("B", lambda _: b), ("A-turn", lambda _: a + ref_a + turn)], max_new,
                           settings=settings)
        an, third = r1["A"], r1["A-turn"]
        print(f"        load {load1:.0f} s; A {len(a)} tok in {r1['A']['s']:.0f} s, B {len(b)} tok in "
              f"{r1['B']['s']:.0f} s; A's next turn {third['len']} tok in {third['s']:.1f} s, reused {third['reused']}",
              flush=True)
        a_answer("in-run", r1)
        reuse_check("in-run", third["reused"], an["tokens"])
        check(f"in-run: the prompt's length agrees ({third['prompt']} of {third['len']})",
              third["prompt"] == third["len"])

        print("cancel: A, then a read a STOP ends (the model holds only the shared start), then A's next turn",
              flush=True)
        s = text_tokens(tok, "A shared start.", 2000)     # (>= MAYA_DS4_PREFIX_MIN: the engine keeps it)
        a2 = s + text_tokens(tok, "Conversation A.", 6000)
        b2 = s + text_tokens(tok, "Conversation B.", 20000)   # (chunks: the STOP meets the read, not its end)
        dir_cancel = os.path.join(tmp, "cancel")
        rc, notes_c, _ = run(a_.exe, gpus, a_.pack, a_.ctx, dir_cancel, True,
                             [("A", lambda _: a2, {"keys": f"shared={len(s)}"}),
                              ("B", lambda _: b2, {"keys": f"shared={len(s)}", "stop_after_pp": 2}),   # (the first PP: the read's start)
                              ("A-turn", lambda ans: a2 + ans["A"]["tokens"] + turn)], max_new, settings=settings)
        ca, cb, ct = rc["A"], rc["B"], rc["A-turn"]
        print(f"        A {len(a2)} tok in {ca['s']:.0f} s; the stopped read {cb['len']} tok in {cb['s']:.1f} s "
              f"({cb['finish']}); A's next turn {ct['len']} tok in {ct['s']:.1f} s, reused {ct['reused']}", flush=True)
        check("cancel: the read was stopped mid-prompt (DONE ... cancel)", cb["finish"] == "cancel")
        # (DONE's kept position: 0 when the read had no state before it - the shared start must be what it kept)
        check(f"cancel: the stopped read left the shared start alone ({cb['reused']} of {len(s)})",
              cb["reused"] == len(s))
        # (A's state is A and all but its answer's last fed token; a STOP on another prompt leaves only the shared
        #  start in the model - A's next turn must take A's conversation back, not read it again)
        want_c = len(a2) + len(ca["tokens"]) - 1
        check(f"cancel: A's next turn reuses A's full prefix ({ct['reused']} of {want_c})", ct["reused"] == want_c)
        check(f"cancel: the prompt's length agrees ({ct['prompt']} of {ct['len']})", ct["prompt"] == ct["len"])

        print("kept: A, B, then QUIT (both conversations written to the folder)", flush=True)
        rk, _, _ = run(a_.exe, gpus, a_.pack, a_.ctx, dir_kept, True,
                       [("A", lambda _: a), ("B", lambda _: b)], max_new, slot_gb=0.05, settings=settings)
        a_answer("kept", rk)
        bins = [f for f in os.listdir(dir_kept) if f.startswith("slot-") and f.endswith(".bin")]
        metas = [f for f in os.listdir(dir_kept) if f.startswith("slot-") and f.endswith(".meta")]
        check(f"kept: the folder holds A and B ({len(bins)} .bin, {len(metas)} .meta)",
              len(bins) == 2 and len(metas) == 2)
        size = folder_bytes(dir_kept)
        check(f"kept: the folder stays under MAYA_DS4_SLOT_GB=0.05 ({size / 2**20:.1f} MiB)", size <= 0.05 * 2**30)
        check(f"kept: every piece a conversation lists is there, and no other ({pieces_wrong(dir_kept) or 'so'})",
              not pieces_wrong(dir_kept))

        def folder_slots(path: str) -> dict[str, int]:
            """A folder's conversations by the prompt their tokens start with ({name: its bytes in the folder, the
            .bin and its pieces})."""
            out: dict[str, int] = {}
            for m in folder_metas(path):
                for name, prompt in (("A", a), ("B", b), ("C", c)):
                    if m["tokens"][:len(prompt)] == prompt:
                        # (its pieces' files: a checkpoint it holds twice is one file)
                        own = {q[0]: q[1] + 2 * len(PIECE_MAGIC) for q in m["pieces"]}
                        out[name] = os.path.getsize(os.path.join(path, m["bin"])) + sum(own.values())
            return out

        def chunks(m: dict) -> set[str]:
            """A conversation's pieces of rows (a checkpoint is one range of the state, a chunk of rows several)."""
            return {name for name, _, ranges in m["pieces"] if ranges > 1}

        kept_slots = folder_slots(dir_kept)
        check(f"kept: the folder holds A and B ('{', '.join(sorted(kept_slots)) or 'nothing'}')",
              sorted(kept_slots) == ["A", "B"])

        print("restart: A's next turn alone, a new process (the folder's slots)", flush=True)
        files_kept = folder_files(dir_kept)
        meta_a = next((m for m in folder_metas(dir_kept) if m["tokens"][:len(a)] == a), None)
        # (and a conversation that lists a piece of 2^60 bytes which is not there: the start removes it, and it alone)
        claim = plant_claim(dir_kept, c)
        r2, notes2, _ = run(a_.exe, gpus, a_.pack, a_.ctx, dir_kept, True,
                            [("A-turn", lambda _: a + ref_a + turn)], max_new, settings=settings)
        sr = r2["A-turn"]
        kept = [n for n in notes2 if "kept from earlier runs" in n]
        print(f"        {kept[0] if kept else '(no kept line)'}; reused {sr['reused']} in {sr['s']:.1f} s", flush=True)
        reuse_check("restart", sr["reused"], rk["A"]["tokens"])
        check(f"restart: the prompt's length agrees ({sr['prompt']} of {sr['len']})", sr["prompt"] == sr["len"])
        gone = [n for n in notes2 if "kept from earlier runs" in n and "incomplete - removed" in n]
        claim_there = os.path.exists(os.path.join(dir_kept, claim))
        check("restart: a conversation whose listed piece is not there was removed at start, and B stays "
              f"({'said so' if gone else 'not said'}; its .meta is {'there' if claim_there else 'gone'}; the folder "
              f"holds '{', '.join(sorted(folder_slots(dir_kept))) or 'nothing'}')",
              bool(gone) and not claim_there and "B" in folder_slots(dir_kept))
        # the run's end wrote the conversation again, a turn longer, in place of A (superseded): only what is new of
        # it - the rows of A's full 4,096 tokens are the files they were, not written again
        files_now = folder_files(dir_kept)
        meta_a1 = next((m for m in folder_metas(dir_kept) if m["tokens"][:len(a)] == a), None)
        if rk["A"]["tokens"] == ref_a and meta_a and meta_a1 and len(meta_a["tokens"]) >= 4096:
            same = [f for f in chunks(meta_a) & chunks(meta_a1) if files_now.get(f) == files_kept[f]]
            wrote = sum(v[0] for f, v in files_now.items() if files_kept.get(f) != v)
            check(f"restart: A's rows are not written again with its next turn ({len(same)} of its "
                  f"{len(meta_a['tokens']) // 4096} piece(s) of rows are the files they were; the run wrote "
                  f"{wrote / 2**20:.1f} MiB of the conversation's {meta_a1['bytes'] / 2**20:.1f} MiB)",
                  len(same) == len(meta_a["tokens"]) // 4096)
        else:
            print("        restart: the turn did not continue A whole (or A is shorter than 4,096 tokens) - what its "
                  "end wrote is not claimed", flush=True)
        check(f"restart: every piece a conversation lists is there, and no other ({pieces_wrong(dir_kept) or 'so'})",
              not pieces_wrong(dir_kept))

        if sorted(kept_slots) != ["A", "B"]:
            raise RuntimeError("the kept folder does not hold A and B: the eviction check's cap needs their bytes")
        # the folder's A+B bytes: three conversations cannot fit under them, so the third write must take A (its
        # least recently used) away - and B and C fit once it is (C is shorter than A)
        cap_gb = (kept_slots["A"] + kept_slots["B"]) / 2**30
        print(f"evict: A, B, C into a folder capped at A+B's bytes, {cap_gb:.3f} GB (three cannot fit)", flush=True)
        r4, _, _ = run(a_.exe, gpus, a_.pack, a_.ctx, dir_evict, True,
                       [("A", lambda _: a), ("B", lambda _: b), ("C", lambda _: c)], max_new, slot_gb=cap_gb,
                       settings=settings)
        a_answer("evict", r4)
        evict_slots = folder_slots(dir_evict)
        print(f"        the folder holds '{', '.join(sorted(evict_slots)) or 'nothing'}' "
              f"({sum(evict_slots.values()) / 2**20:.1f} MiB of the {cap_gb * 2**30 / 2**20:.1f} MiB cap)", flush=True)
        check("evict: the least recently used (A) is gone", "A" not in evict_slots)
        check("evict: the newest (C) is kept", "C" in evict_slots)
        check("evict: B stays (A's bytes made room for C)", "B" in evict_slots)
        check(f"evict: the folder stays under the cap ({folder_bytes(dir_evict)} of {round(cap_gb * 2**30)} bytes)",
              folder_bytes(dir_evict) <= cap_gb * 2**30)
        check(f"evict: every piece a conversation lists is there, and no other ({pieces_wrong(dir_evict) or 'so'})",
              not pieces_wrong(dir_evict))

        # A, then two turns that continue it differently: A1 (set aside when the second turn leaves it) and A2 (the
        # state at the end) are both written, and A - superseded by A1 - is not.  Each prompt is built from this run's
        # own answers, so it continues this run's state whatever the reference answered.
        print("branch: A, B, then A with one turn and A with another, then QUIT", flush=True)
        r5, _, _ = run(a_.exe, gpus, a_.pack, a_.ctx, dir_branch, True,
                       [("A", lambda _: a), ("B", lambda _: b),
                        ("A1", lambda ans: a + ans["A"]["tokens"] + turn),
                        ("A2", lambda ans: a + ans["A"]["tokens"] + turn2)], max_new, settings=settings)
        a_answer("branch", r5)
        p1, p2 = a + r5["A"]["tokens"] + turn, a + r5["A"]["tokens"] + turn2
        want1 = len(a) + len(r5["A"]["tokens"]) - 1
        print(f"        A1 {r5['A1']['len']} tok in {r5['A1']['s']:.1f} s, reused {r5['A1']['reused']}; A2 "
              f"{r5['A2']['len']} tok in {r5['A2']['s']:.1f} s, reused {r5['A2']['reused']}", flush=True)
        check(f"branch: A1 reuses A's full prefix ({r5['A1']['reused']} of {want1})", r5["A1"]["reused"] == want1)

        def branch_metas(path: str) -> dict[str, dict]:
            """The folder's conversations by what their tokens start with: A1, A2 (A with either turn), B, D."""
            out = {}
            for m in folder_metas(path):
                for name, prompt in (("A1", p1), ("A2", p2), ("B", b), ("D", d)):
                    if m["tokens"][:len(prompt)] == prompt:
                        out[name] = m
            return out

        metas5, files5 = branch_metas(dir_branch), folder_files(dir_branch)
        check(f"branch: the folder holds A1, A2 and B, and A no longer ('{', '.join(sorted(metas5)) or 'nothing'}', "
              f"{len(folder_metas(dir_branch))} conversation(s))",
              sorted(metas5) == ["A1", "A2", "B"] and len(folder_metas(dir_branch)) == 3)
        if sorted(metas5) != ["A1", "A2", "B"]:
            raise RuntimeError("the branch folder does not hold A1, A2 and B: the next run needs them")
        shared = chunks(metas5["A1"]) & chunks(metas5["A2"])
        whole5 = sum(m["bytes"] for m in metas5.values())
        # (A2 went back to a point of A1's state and read on from there: the rows before that point are A1's own, so
        #  their full 4,096s are the same pieces; a 4,096 that ends between that point and where the turns part was
        #  read again by A2, and is the same piece only when its rows came out the same)
        back5 = r5["A2"]["reused"]
        common = next(i for i, (x, y) in enumerate(zip(p1, p2)) if x != y)   # (A and its answer: where the turns part)
        check(f"branch: A1 and A2 list the same pieces of rows up to where A2 went back to, token {back5}: "
              f"{back5 // 4096} or more ({len(shared)}; {common // 4096} at most), each one file",
              back5 >= 4096 and back5 // 4096 <= len(shared) <= common // 4096 and all(f in files5 for f in shared))
        check(f"branch: every piece a conversation lists is there, and no other ({pieces_wrong(dir_branch) or 'so'})",
              not pieces_wrong(dir_branch))
        check(f"branch: the folder is smaller than its conversations ({folder_bytes(dir_branch) / 2**20:.1f} MiB for "
              f"{whole5 / 2**20:.1f} MiB of state)", folder_bytes(dir_branch) < whole5)

        # A new process, one conversation in RAM, the folder capped at what it holds.  D is read, then A1's next turn
        # takes A1 back and A2's next turn takes A2 back: both whole, from the folder, with A long gone.  When A2's
        # turn sets A1's aside, in RAM, that slot supersedes A1's file and D is written: D does not fit (it is more
        # than A1's .bin), and B (the least recently used) goes for room - while only the RAM slot lists A1's pieces.
        # They stay, and the run's end writes A1 and A2 a turn longer without writing A's rows again.
        cap5 = folder_bytes(dir_branch)
        print(f"back: D, A1's next turn, A2's next turn, a new process (MAYA_DS4_SLOT_CAP=1, the folder capped at its "
              f"{cap5 / 2**20:.1f} MiB)", flush=True)
        r6, notes6, _ = run(a_.exe, gpus, a_.pack, a_.ctx, dir_branch, True,
                            [("D", lambda _: d),
                             ("A1-next", lambda _: p1 + r5["A1"]["tokens"] + turn3),
                             ("A2-next", lambda _: p2 + r5["A2"]["tokens"] + turn3)], max_new, slot_gb=cap5 / 2**30,
                            settings={**settings, "MAYA_DS4_SLOT_CAP": "1"})
        n1, n2 = r6["A1-next"], r6["A2-next"]
        print(f"        A1's next turn {n1['len']} tok in {n1['s']:.1f} s, reused {n1['reused']}; A2's {n2['len']} tok "
              f"in {n2['s']:.1f} s, reused {n2['reused']}", flush=True)
        want_n1, want_n2 = len(p1) + len(r5["A1"]["tokens"]) - 1, len(p2) + len(r5["A2"]["tokens"]) - 1
        check(f"back: A1's next turn reuses A1's full prefix ({n1['reused']} of {want_n1})", n1["reused"] == want_n1)
        check(f"back: A2's next turn reuses A2's full prefix ({n2['reused']} of {want_n2})", n2["reused"] == want_n2)
        check(f"back: the prompts' lengths agree ({n1['prompt']} of {n1['len']}, {n2['prompt']} of {n2['len']})",
              n1["prompt"] == n1["len"] and n2["prompt"] == n2["len"])
        metas6, files6 = branch_metas(dir_branch), folder_files(dir_branch)
        check("back: the cap took the least recently used conversation(s) while A1's pieces had no file slot "
              f"({sum('least recently used' in n for n in notes6)} note(s); B is "
              f"{'still there' if 'B' in metas6 else 'gone'})",
              any("least recently used" in n for n in notes6) and "B" not in metas6)
        check(f"back: A1 and A2, a turn longer, are in the folder ('{', '.join(sorted(metas6)) or 'nothing'}')",
              "A1" in metas6 and "A2" in metas6 and all(len(metas6[k]["tokens"]) > len(metas5[k]["tokens"])
                                                        for k in ("A1", "A2") if k in metas6))
        same6 = [f for f in shared if files6.get(f) == files5[f]]
        again6 = [f for f in shared if all(k in metas6 and f in chunks(metas6[k]) for k in ("A1", "A2"))]
        wrote6 = sum(v[0] for f, v in files6.items() if files5.get(f) != v)
        check(f"back: A's rows are not written again ({len(same6)} of {len(shared)} shared piece(s) are the files "
              f"they were, {len(again6)} listed by both again; the run wrote {wrote6 / 2**20:.1f} MiB, D included, "
              f"for {sum(m['bytes'] for m in metas6.values()) / 2**20:.1f} MiB of state)",
              len(same6) == len(shared) and len(again6) == len(shared))
        check(f"back: every piece a conversation lists is there, and no other ({pieces_wrong(dir_branch) or 'so'})",
              not pieces_wrong(dir_branch))
        check(f"back: the folder stays under the cap ({folder_bytes(dir_branch)} of {cap5} bytes)",
              folder_bytes(dir_branch) <= cap5)

        if deterministic:
            check(f"greedy: in-run's {len(ref['tokens'])} tokens are the reference's", third["tokens"] == ref["tokens"])
            check(f"greedy: restart's {len(ref['tokens'])} tokens are the reference's", sr["tokens"] == ref["tokens"])
            if third["tokens"] != ref["tokens"]:
                print_diff("in-run vs the reference", third["tokens"], ref["tokens"])
            if sr["tokens"] != ref["tokens"]:
                print_diff("restart vs the reference", sr["tokens"], ref["tokens"])
            # (a branch's next turn, taken back from the folder's pieces, answers as the same prompt continued in
            #  place without slots does - where this run's earlier answers are the reference's, so it is that prompt)
            for name, got, mine, theirs in (("A1", n1, [r5["A"], r5["A1"]], [r0["A"], r0["A-turn"]]),
                                            ("A2", n2, [r5["A"], r5["A2"]], [r0["A"], r0["A2"]])):
                if all(x["tokens"] == y["tokens"] for x, y in zip(mine, theirs)):
                    check(f"greedy: {name}'s next turn's {len(got['tokens'])} tokens are the reference's",
                          got["tokens"] == r0[name + "-next"]["tokens"])
                    if got["tokens"] != r0[name + "-next"]["tokens"]:
                        print_diff(f"{name}'s next turn vs the reference", got["tokens"], r0[name + "-next"]["tokens"])
                else:
                    print(f"        {name}'s next turn: the branch run's earlier answers are not the reference's, so "
                          "its prompt is not the reference's - not compared", flush=True)
        else:
            for name, x in (("in-run", third), ("restart", sr)):
                match = [what for what, y in (("the reference's", ref), ("the second read's", ref2))
                         if x["tokens"] == y["tokens"]]
                print(f"        {name}: {len(x['tokens'])} tokens, "
                      f"{'the same as ' + ' and '.join(match) if match else 'the same as neither no-keep read'}",
                      flush=True)
                if not match:
                    print_diff(f"{name} vs the reference", x["tokens"], ref["tokens"])
                check(f"greedy: {name}'s tokens are one of the two no-keep reads' ({', '.join(match) or 'neither'})",
                      bool(match))
    except (RuntimeError, OSError) as e:
        print(f"FAIL: {e}", flush=True)
        ok = False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS: the kept conversations read on from their state" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
