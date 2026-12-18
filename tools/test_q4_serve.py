"""tools/test_q4_serve.py - maya-metal-q4 --serve as serve/server.py drives it, on a tiny qwen4exp GGUF:
the start's facts (INFO, READY), the conversation cache (a paused request's follow-up, the same prompt again, a
prompt that leaves the last one at a restore point: each reuses what it can and writes what a cold read writes),
seeded sampling, the thinking budget's hard and soft close, the end ids, LP lines (logprobs=), refused requests,
QUIT.

    python tools/test_q4_serve.py MAYA_METAL_Q4 GGUF [--cpu]
"""
import subprocess
import sys

PROMPT = list(range(1, 41))            # 40 tokens
OTHER = [7, 9, 11, 13, 15, 17, 19, 21]


class Engine:
    def __init__(self, exe: str, gguf: str, extra: list):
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
                self.ready = line.split()[1:]
                return
        raise SystemExit("maya-metal-q4 exited before READY")

    def send(self, line: str):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def gen(self, max_new: int, ids: list, keys: str = "", pause_after: int = 0, refused: bool = False):
        """(tokens, DONE fields); with refused: (the ERR message, DONE fields)"""
        self.send(f"GEN {max_new} {keys} {','.join(map(str, ids))}".replace("  ", " "))
        return self.read(pause_after, refused)

    def read(self, pause_after: int = 0, refused: bool = False):
        toks, err, pp, self.lps, after_t = [], None, 0, [], False
        for line in self.p.stdout:
            was_t, after_t = after_t, line.startswith("T ")
            if line.startswith("T "):
                assert pp > 0, "a T line before any PP line"
                toks.append(int(line[2:]))
                if pause_after and len(toks) == pause_after:
                    self.send("PAUSE")
            elif line.startswith("LP "):
                assert was_t, "an LP line that does not follow a T line"
                self.lps.append(line.split()[1:])
            elif line.startswith("PP "):
                pp += 1
            elif line.startswith("ERR"):
                err = line[4:].strip()
            elif line.startswith("DONE"):
                done = line.split()
                assert len(done) == 11, done
                if refused:
                    assert err is not None and done[5] == "cancel", (err, done)
                    return err, done
                if err is not None:
                    raise SystemExit("ERR " + err)
                assert int(done[1]) == len(toks), (done, len(toks))
                return toks, done
        raise SystemExit("maya-metal-q4 exited mid-request")

    def close(self) -> int:
        self.send("QUIT")
        return self.p.wait(timeout=60)


def main() -> int:
    exe, gguf, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
    e = Engine(exe, gguf, extra)
    assert e.ready[0] == "512" and "stop" in e.ready and "pause" in e.ready, e.ready
    assert e.info.get("engine_kind") == "qwen4moe" and e.info.get("context") == "512", e.info
    assert e.info.get("logit_bias") == "1" and e.info.get("think_soft") == "1", e.info
    assert e.info.get("logprobs") == "20", e.info
    eos = [int(x) for x in e.info["eos"].split(",")]
    assert eos == sorted(set(eos)) and eos, eos
    ban = "logit_bias=" + ",".join(f"{t}:-100" for t in eos)   # so that no request ends early on the tiny model

    ref, done = e.gen(30, PROMPT, ban)
    assert len(ref) == 30 and done[5] == "length" and done[2] == str(len(PROMPT)) and done[8] == "0", done

    # the same prompt again: everything but its last token is taken from the point before it
    again, done = e.gen(30, PROMPT, ban)
    assert int(done[8]) == len(PROMPT) - 1, f"the same prompt again reused {done[8]} of {len(PROMPT) - 1} tokens"
    assert again == ref, "the same prompt again wrote other tokens"

    # PAUSE after 6 tokens: cancel, then the follow-up goes on from the live state and writes the same tokens
    part, done = e.gen(30, PROMPT, ban, pause_after=6)
    assert done[5] == "cancel" and 6 <= len(part) < 30 and ref[:len(part)] == part, (done, part)
    follow = PROMPT + part
    rest, done = e.gen(30 - len(part), follow, ban)
    reuse = int(done[8])
    assert reuse == len(follow) - 1, f"the follow-up reused {reuse} of {len(follow) - 1} tokens"
    assert part + rest == ref, "a paused request's follow-up wrote other tokens"

    # a prompt that leaves the first at token 24, where marks= put a restore point: read from there, and the tokens
    # are those of a cold read (cold=1 reads from token 0)
    # (cold=1: the points are taken while the prompt is read, and a position below what is reused is not read)
    e.gen(4, PROMPT, ban + " marks=24 tail=32 shared=8 cold=1")
    fork = PROMPT[:24] + OTHER
    warm, done = e.gen(20, fork, ban)
    assert int(done[8]) == 24, f"a prompt that leaves the last one at a restore point reused {done[8]} of 24 tokens"
    # ... and one that leaves it between two points goes back to the earlier one (shared=8)
    fork2 = PROMPT[:20] + OTHER
    warm2, done = e.gen(20, fork2, ban)
    assert int(done[8]) == 8, f"a prompt that leaves the last one at token 20 reused {done[8]} tokens, not 8"
    cold, done = e.gen(20, fork, ban + " cold=1")
    assert int(done[8]) == 0 and warm == cold, "a prompt read from a restore point wrote other tokens than a cold read"
    cold2, done = e.gen(20, fork2, ban + " cold=1")
    assert warm2 == cold2, "a prompt read from the shared point wrote other tokens than a cold read"

    # seeded sampling: the same tokens twice, and spec=1 (no drafting here) changes nothing
    a, _ = e.gen(20, PROMPT, ban + " temperature=0.8 top_k=40 seed=7")
    b, _ = e.gen(20, PROMPT, ban + " temperature=0.8 top_k=40 seed=7 spec=1")
    assert a == b, "seeded sampling differs between two requests (or with spec=1)"
    g, _ = e.gen(20, PROMPT, ban + " spec=1 temperature=0")
    assert g == ref[:20], "temperature=0 or spec=1 changed the greedy tokens"

    # the thinking budget: think_end is the token after the budget's last; the soft close puts it after the first
    # stop token past think_soft; think_end_also ends the reasoning without a forced token
    end = next(t for t in range(100, 200) if t not in ref and t not in eos)
    hard, _ = e.gen(12, PROMPT, ban + f" think_budget=4 think_end={end}")
    assert hard[:4] == ref[:4] and hard[4] == end, hard
    soft, _ = e.gen(12, PROMPT, ban + f" think_budget=10 think_end={end} think_soft=2 think_stop={ref[4]}")
    cut = next(i for i, t in enumerate(ref) if i >= 2 and t == ref[4])
    assert soft[:cut + 1] == ref[:cut + 1] and soft[cut + 1] == end, (soft, cut)
    also, _ = e.gen(12, PROMPT, ban + f" think_budget=4 think_end={end} think_end_also={ref[1]}")
    assert also == ref[:12], also

    # the end ids: a request's stop_ids end it with finish stop at that token
    first = next((i for i, t in enumerate(ref) if i >= 3 and t not in ref[:i]), None)
    if first is not None:
        st, done = e.gen(30, PROMPT, ban + f" stop_ids={ref[first]}")
        assert done[5] == "stop" and st == ref[:first + 1], (done, st)

    # logprobs=3, greedy: the same tokens; after every T an LP line for its id whose first alternative is the token
    # with the same figure, the alternatives most likely first, no banned token among them; the probabilities of all
    # 20 alternatives of a row sum to 1 at most; a forced token has its line too; none without logprobs=
    assert not e.lps, "LP lines in a request without logprobs="
    lp, _ = e.gen(12, PROMPT, ban + " logprobs=3 temperature=0")
    assert lp == ref[:12] and len(e.lps) == 12, (lp, len(e.lps))
    for t, f in zip(lp, e.lps):
        alts = [(int(a.split(":")[0]), float(a.split(":")[1])) for a in f[2:]]
        assert int(f[0]) == t and 1 <= len(alts) <= 3 and alts[0] == (t, float(f[1])), f
        assert all(v <= 0 for _, v in alts) and [v for _, v in alts] == sorted((v for _, v in alts), reverse=True), f
        assert not set(i for i, _ in alts) & set(eos), f
        assert all(len(a.split(":")[1].split(".")[1]) == 6 for a in f[2:]), f
    e.gen(4, PROMPT, ban + " logprobs=20 temperature=0")
    import math
    for f in e.lps:
        assert len(f) == 22 and sum(math.exp(float(a.split(":")[1])) for a in f[2:]) <= 1.0001, f
    e.gen(4, PROMPT, ban + " logprobs=0")
    assert all(len(f) == 2 and float(f[1]) <= 0 for f in e.lps) and len(e.lps) == 4, e.lps
    e.gen(8, PROMPT, ban + f" logprobs=2 think_budget=4 think_end={end}")
    assert int(e.lps[4][0]) == end and float(e.lps[4][1]) <= 0 and len(e.lps) == 8, e.lps[4]
    e.gen(4, PROMPT, ban + " logprobs=1 temperature=0.8 top_k=40 seed=7")
    assert len(e.lps) == 4, e.lps

    # refused requests: ERR, then DONE ... cancel; the engine serves on
    for line in (f"GEN 4 temperature=nan {','.join(map(str, PROMPT))}", f"GEN 4 think_end=999999999 1,2,3",
                 "GEN 4 1,2,x", "GEN 0 1,2,3", "GEN 4 bogus 1,2,3", "GENI 4 /tmp/none 1,2,3", "GEN 4 logprobs=21 1,2,3",
                 "GEN 4 logprobs=x 1,2,3"):
        e.send(line)
        err, done = e.read(refused=True)
        assert err, line
    e.send("NOPE")
    assert e.p.stdout.readline().startswith("ERR "), "an unknown command was not refused"
    last, _ = e.gen(30, PROMPT, ban + " unknown_key=1")
    assert last == ref, "the tokens changed after refused requests (or with a key the engine does not know)"

    code = e.close()
    assert code == 0, f"QUIT ended with exit code {code}"
    print(f"test_q4_serve: PASS (same prompt reuse {len(PROMPT) - 1}, pause reuse {reuse}, restore points 24 and 8, "
          f"{len(ref)} greedy and {len(a)} seeded tokens, LP lines with 0 to 20 alternatives, end ids {eos})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
