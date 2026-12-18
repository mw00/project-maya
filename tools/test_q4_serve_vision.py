"""tools/test_q4_serve_vision.py - pictures through maya-metal-q4 --serve (GENI, docs/qwen4moe/PROTOCOL.md 3.3), on
the tiny pair the vision goldens use: q4tiny-full and tests/qwen4moe/vision/mmproj-q4vis-tiny-f32.gguf.

The prompt is the one of tests/qwen4moe/vision/e2e.q4o (text, the nonsquare picture's 72 image tokens, text), the
picture its nonsquare.rgb in an MMI1 file.  Checked: INFO vision=qwen4moe with the geometry keys; greedy decoding
writes libmtmd's 8 tokens; the same request again reuses all but the last input; the same ids with other pixels go
back to the picture's start; a later turn reuses the picture and writes what a cold read writes; a text GEN with the
same ids does not take the picture's cells; a prompt that ends at its picture; refused requests (no --mmproj, the
picture on other ids, a size off the grid, a missing file); an engine started with an unusable projector says
vision=off.

    python tools/test_q4_serve_vision.py MAYA_METAL_Q4 Q4TINY_FULL_GGUF VISION_DIR [--cpu]
"""
import os
import struct
import subprocess
import sys
import tempfile


def read_q4o(path):
    out = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"Q4O1", path
        (n,) = struct.unpack("<I", f.read(4))
        for _ in range(n):
            (ln,) = struct.unpack("<I", f.read(4))
            name = f.read(ln).decode()
            dt, nd = struct.unpack("<II", f.read(8))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            cnt = 1
            for d in dims:
                cnt *= d
            size = 8 if dt == 2 else 4
            out[name] = list(struct.unpack(f"<{cnt}{'f' if dt == 0 else ('i' if dt == 1 else 'q')}",
                                           f.read(cnt * size)))
    return out


def mmi1(path, pictures):
    """pictures: [(start, width, height, rgb bytes)]"""
    with open(path, "wb") as f:
        f.write(b"MMI1" + struct.pack("<i", len(pictures)))
        for start, w, h, rgb in pictures:
            f.write(struct.pack("<qii", start, w, h) + rgb)


class Engine:
    def __init__(self, exe, gguf, extra):
        self.p = subprocess.Popen([exe, "--serve", "--gguf", gguf, "--max-context", "512", *extra],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                  bufsize=1)
        self.info = {}
        for line in self.p.stdout:
            if line.startswith("INFO "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    self.info[k] = v
            if line.startswith("READY"):
                return
        raise SystemExit("maya-metal-q4 exited before READY")

    def req(self, word, max_new, ids, keys="", pictures=None):
        """(tokens, DONE fields, ERR message or None, NOTE lines)"""
        parts = [word, str(max_new)] + ([keys] if keys else []) + ([pictures] if pictures else [])
        self.p.stdin.write(" ".join(parts + [",".join(map(str, ids))]) + "\n")
        self.p.stdin.flush()
        toks, err, notes, pp = [], None, [], 0
        for line in self.p.stdout:
            if line.startswith("T "):
                assert pp > 0, "a T line before any PP line"
                toks.append(int(line[2:]))
            elif line.startswith("PP "):
                pp += 1
            elif line.startswith("NOTE "):
                notes.append(line[5:].strip())
            elif line.startswith("ERR"):
                err = line[4:].strip()
            elif line.startswith("DONE"):
                done = line.split()
                assert len(done) == 11, done
                return toks, done, err, notes
        raise SystemExit("maya-metal-q4 exited mid-request")

    def quit(self):
        self.p.stdin.write("QUIT\n")
        self.p.stdin.flush()
        assert self.p.wait(timeout=60) == 0, "QUIT did not exit with 0"


def main():
    exe, gguf, vdir = sys.argv[1], sys.argv[2], sys.argv[3]
    extra = ["--cpu"] if "--cpu" in sys.argv[4:] else []
    g = read_q4o(os.path.join(vdir, "e2e.q4o"))
    tok0, tok2, gen = g["tokens0"], g["tokens2"], g["gen_tokens"]
    n_rows = g["image_n_tokens"][0]
    image_pos = g["image_pos"]
    nx = max(image_pos[2 * n_rows:3 * n_rows]) - g["image_pos0"][0] + 1
    ny = max(image_pos[n_rows:2 * n_rows]) - g["image_pos0"][0] + 1
    mmproj = os.path.join(vdir, "mmproj-q4vis-tiny-f32.gguf")
    with open(os.path.join(vdir, "nonsquare.rgb"), "rb") as f:
        rgb = f.read()

    e = Engine(exe, gguf, extra + ["--mmproj", mmproj])
    info = e.info
    assert info.get("vision") == "qwen4moe", info
    factor = int(info["vision_patch"]) * int(info["vision_merge"])
    w, h = nx * factor, ny * factor
    assert len(rgb) == w * h * 3, (len(rgb), w, h)
    pad = int(info["image_token"])
    assert tok0[-1] == int(info["image_start"]) and tok2[0] == int(info["image_end"]), "the template's markers"
    ids = tok0 + [pad] * n_rows + tok2
    start = len(tok0)
    n = len(ids)
    fails = []

    def check(ok, what):
        print(f"{'OK ' if ok else 'BAD'} {what}")
        if not ok:
            fails.append(what)

    with tempfile.TemporaryDirectory() as tmp:
        pic = os.path.join(tmp, "pic.mmi1")
        other = os.path.join(tmp, "other.mmi1")
        mmi1(pic, [(start, w, h, rgb)])
        mmi1(other, [(start, w, h, bytes(255 - b for b in rgb))])

        toks, done, err, notes = e.req("GENI", len(gen), ids, "temperature=0", pic)
        check(err is None and toks == gen, f"greedy after the picture writes libmtmd's tokens {toks} == {gen}")
        check(any("vision tower reads a picture" in x for x in notes), "a NOTE line before the tower runs")
        check(done[8] == "0", f"first request reuses nothing (DONE reused {done[8]})")

        toks2, done, err, notes = e.req("GENI", len(gen), ids, "temperature=0", pic)
        check(toks2 == gen and done[8] == str(n - 1), f"the same request again: reused {done[8]} of {n}")
        check(not any("vision tower reads" in x for x in notes), "the same request runs no tower")

        toks3, done, err, _ = e.req("GENI", len(gen), ids, "temperature=0", other)
        cold3, _, _, _ = e.req("GENI", len(gen), ids, "temperature=0 cold=1", other)
        check(int(done[8]) <= start and toks3 == cold3,
              f"other pixels: reused {done[8]} (at most the {start} ids before the picture), same tokens as cold")
        check(toks3 != gen, "other pixels write other tokens")

        # a later turn: the answer and more text after it
        turn = ids + gen + tok0[:5]
        e.req("GENI", len(gen), ids, "temperature=0", pic)
        toks4, done, err, _ = e.req("GENI", 6, turn, "temperature=0", pic)
        cold4, _, _, _ = e.req("GENI", 6, turn, "temperature=0 cold=1", pic)
        check(err is None and toks4 == cold4 and int(done[8]) > start + n_rows,
              f"a later turn reuses the picture ({done[8]} of {len(turn)}) and writes the cold read's tokens")

        # a text GEN with the same ids: its image tokens are text, not the picture's cells
        e.req("GENI", 4, ids, "temperature=0", pic)
        _, done, err, _ = e.req("GEN", 4, ids, "temperature=0")
        check(err is None and int(done[8]) <= start, f"GEN after GENI reuses {done[8]} (at most {start})")

        # a prompt that ends at its picture: the last input is a row
        tail_ids = tok0 + [pad] * n_rows
        toks5, done, err, _ = e.req("GENI", 4, tail_ids, "temperature=0", pic)
        cold5, _, _, _ = e.req("GENI", 4, tail_ids, "temperature=0 cold=1", pic)
        check(err is None and len(toks5) == 4 and toks5 == cold5, f"a prompt that ends at its picture: {toks5}")

        # refused requests: ERR + DONE ... cancel, and the engine goes on
        bad = os.path.join(tmp, "bad.mmi1")
        mmi1(bad, [(start - 1, w, h, rgb)])
        _, done, err, _ = e.req("GENI", 4, ids, "", bad)
        check(err is not None and "image tokens" in err and done[5] == "cancel", f"picture on other ids: {err}")
        mmi1(bad, [(start, w - 1, h, rgb[: (w - 1) * h * 3])])
        _, done, err, _ = e.req("GENI", 4, ids, "", bad)
        check(err is not None and "multiples" in err, f"a size off the grid: {err}")
        _, done, err, _ = e.req("GENI", 4, ids, "", os.path.join(tmp, "missing.mmi1"))
        check(err is not None and err.startswith("GENI"), f"a missing file: {err}")
        _, done, err, _ = e.req("GENI", 4, ids, "")
        check(err is not None and "pictures' file" in err, f"no file before the ids: {err}")
        toks6, _, err, _ = e.req("GENI", len(gen), ids, "temperature=0", pic)
        check(err is None and toks6 == gen, "after the refusals the picture still writes libmtmd's tokens")
        e.quit()

        t = Engine(exe, gguf, extra)
        check(t.info.get("vision") == "none" and "vision_patch" not in t.info, "no --mmproj: INFO vision=none")
        _, done, err, _ = t.req("GENI", 4, ids, "", pic)
        check(err is not None and "--mmproj" in err and done[5] == "cancel", f"no --mmproj: {err}")
        t.quit()

        o = Engine(exe, gguf, extra + ["--mmproj", os.path.join(vdir, "mmproj-q4vis-deepstack-f32.gguf")])
        check(o.info.get("vision") == "off", f"an unusable projector: INFO vision={o.info.get('vision')}")
        _, done, err, _ = o.req("GENI", 4, ids, "", pic)
        check(err is not None and "--mmproj could not be used" in err, f"an unusable projector: {err}")
        toks7, _, err, _ = o.req("GEN", 4, tok0, "temperature=0")
        check(err is None and len(toks7) == 4, "an unusable projector leaves the text model answering")
        o.quit()

    print("PASSED" if not fails else f"FAILED: {len(fails)} check(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
