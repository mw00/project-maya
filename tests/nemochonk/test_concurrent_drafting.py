#!/usr/bin/env python3
"""Concurrent Mistral drafting must verify each slot's proposals and report them to its own client."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
from make_tiny_gguf import write_tiny_gguf  # noqa: E402


def fields(words):
    return dict(word.split("=", 1) for word in words if "=" in word)


@contextmanager
def engine(exe, weights, backend, mode, slots, gpus):
    cmd = [str(exe), "--serve", "--model", str(weights), "--backend", backend,
           "--parallel", str(slots), "--cpu-threads", "2", "--max-context", "192",
           "--kv", "f32", "--drafting", mode, "--spec-min-p", "0"]
    if backend != "cpu":
        cmd += ["--gpus", gpus]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            info = {}
            for line in proc.stdout:
                if line.startswith("INFO "):
                    info.update(fields(line.split()))
                if line.startswith("READY "):
                    assert int(fields(line.split()).get("multi", 1)) == slots, line
                    break
            else:
                raise RuntimeError("Engine exited before READY")
            yield proc, info
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            assert proc.wait(timeout=30) == 0
        finally:
            if proc.poll() is None:
                proc.kill()


def batch(proc, requests, *, single=False, cancel=None, command="STOP {rid}"):
    """Write one burst, then check interleaving, tagging, accounting and teardown."""
    sent = {}
    tokens = {rid: [] for rid in requests}
    counters = {}
    done = {}
    pending = []
    for rid, (ids, limit, options) in requests.items():
        tag = "" if single else f"rid={rid} "
        temp = "" if "temperature=" in options else "temperature=0 "
        pending.append(f"GEN {limit} {tag}{temp}{options} {','.join(map(str, ids))}\n")
    proc.stdin.write("".join(pending))
    proc.stdin.flush()
    for line in proc.stdout:
        words = line.split()
        if not words or words[0] not in {"T", "LP", "DP", "DONE", "ERR"}:
            continue
        assert words[0] != "ERR", line
        rid = next(iter(requests)) if single else int(words.pop(1))
        assert rid in requests and rid not in done, line
        if words[0] == "T":
            tokens[rid].append(int(words[1]))
            if rid == cancel and len(tokens[rid]) == 3:
                proc.stdin.write(command.format(rid=rid) + "\n")
                proc.stdin.flush()
        elif words[0] == "LP":
            sent[rid] = sent.get(rid, 0) + 1
        elif words[0] == "DP":
            assert rid not in counters, line
            counters[rid] = fields(words)
        elif words[0] == "DONE":
            ids, limit, opts = requests[rid]
            assert int(words[1]) == len(tokens[rid]) <= limit and int(words[2]) == len(ids), line
            kept, offered = map(int, words[6:8])
            assert 0 <= kept <= offered and kept <= len(tokens[rid]), line
            stats = counters.get(rid, {})
            assert kept == int(stats.get("kept", 0)) and offered == int(stats.get("offered", 0)), line
            if stats:
                assert kept == int(stats["ds_kept"]) + int(stats["lk_kept"]), stats
                assert offered == int(stats["ds_offered"]) + int(stats["lk_offered"]), stats
            if "logprobs=" in opts:
                assert sent.get(rid, 0) == len(tokens[rid]), (rid, sent)
            if not done and len(requests) > 1 and cancel is None:
                assert all(tokens.values()), "a request finished before its peer emitted a token"
            done[rid] = words[5]
            if len(done) == len(requests):
                return tokens, counters, done
    raise RuntimeError("Engine exited with active requests")


def batch_with_reuse(proc, requests, *, single=False):
    """Run one burst and also return DONE reused counts per request."""
    tokens = {rid: [] for rid in requests}
    reused = {}
    done = {}
    pending = []
    for rid, (ids, limit, options) in requests.items():
        tag = "" if single else f"rid={rid} "
        temp = "" if "temperature=" in options else "temperature=0 "
        pending.append(f"GEN {limit} {tag}{temp}{options} {','.join(map(str, ids))}\n")
    proc.stdin.write("".join(pending))
    proc.stdin.flush()
    for line in proc.stdout:
        words = line.split()
        if not words or words[0] not in {"T", "DONE", "ERR"}:
            continue
        assert words[0] != "ERR", line
        rid = next(iter(requests)) if single else int(words.pop(1))
        if words[0] == "T":
            tokens[rid].append(int(words[1]))
        elif words[0] == "DONE":
            reused[rid] = int(words[8])
            done[rid] = words[5]
            if len(done) == len(requests):
                return tokens, reused, done
    raise RuntimeError("Engine exited with active requests")


def check_after_think(p, info, a, b, *, single=False):
    assert info.get("starts_after") == "1", info
    prefix = "starts=11 think_open=11 think_end=13 think_budget=6 starts_after=14,15,"
    hard = ([7] * 8, 24, prefix + "16;14,15,17 spec=4 spec_mtp=0 suffix_draft=2 logit_bias=7:100,17:50")
    natural = ([6] * 8, 24, prefix + "18 spec=4 spec_min_p=0 logit_bias=13:100")
    expected = {a: [11] + [7] * 6 + [13, 14, 15, 17, 7], b: [11, 13, 14, 15, 18, 13]}
    if single:
        soft = ([7] * 8, 24, prefix + "16 think_soft=2 think_stop=7 logit_bias=7:100")
        tokens, _, _ = batch(p, {a: soft}, single=True)
        assert tokens[a][:8] == [11, 7, 7, 13, 14, 15, 16, 7], tokens
        for rid, req in ((a, hard), (b, natural)):
            tokens, _, _ = batch(p, {rid: req}, single=True)
            assert tokens[rid][:len(expected[rid])] == expected[rid], tokens
    else:
        tokens, _, finish = batch(p, {a: hard, b: natural}, cancel=a)
        assert finish[a] == "cancel" and tokens[b][:6] == expected[b], (finish, tokens)
        tokens, _, _ = batch(p, {a: natural, b: hard})
        assert tokens[a][:6] == expected[b] and tokens[b][:12] == expected[a], tokens


def check_concurrent_drafting(exe, weights, backend, slots=2, gpus="0"):
    # Unequal lengths, non-contiguous request IDs and different sequence content.
    ids = [71 + 17 * i for i in range(slots)]
    a, b = ids[:2]
    opts = "spec=4 spec_n_min=3 spec_min_p=0 suffix_draft=0"
    reqs = {rid: ([1, 25, 19, 17, 24, 6 + i, 27 - i, 14, 24 + i], 32 + i, opts)
            for i, rid in enumerate(ids)}
    with engine(exe, weights, backend, "off", 1, gpus) as (p, info_off):
        assert info_off.get("think_open") == "1", info_off
        check_after_think(p, info_off, a, b, single=True)
        refs = {rid: batch(p, {rid: req}, single=True)[0][rid] for rid, req in reqs.items()}
        assert all(len(refs[rid]) == reqs[rid][1] for rid in ids)
        # Reference outputs for native think_open (hard budget, direct answer, soft close, and long prompt).
        to_hard_req = (reqs[a][0], 20, "starts=11 think_open=11 think_end=13 think_budget=5")
        to_direct_req = (reqs[a][0], 16, "starts=12 think_open=11 think_end=13 think_budget=3")
        to_soft_req = ([7] * 8, 16, "starts=11 think_open=11 think_end=13 think_budget=10 think_soft=3 think_stop=7 logit_bias=7:100")
        long_prompt = [1 + (i % 27) for i in range(96)]
        long_req = (long_prompt, 24, "spec_min_p=0")
        ref_to_hard = batch(p, {a: to_hard_req}, single=True)[0][a]
        ref_to_direct = batch(p, {a: to_direct_req}, single=True)[0][a]
        ref_to_soft = batch(p, {a: to_soft_req}, single=True)[0][a]
        ref_long = batch(p, {a: long_req}, single=True)[0][a]
        assert ref_to_hard[0] == 11 and ref_to_hard[6] == 13, ref_to_hard
        assert ref_to_direct[0] == 12 and 13 not in ref_to_direct[:6], ref_to_direct
        assert ref_to_soft[:5] == [11, 7, 7, 7, 13], ref_to_soft
    with engine(exe, weights, backend, "mtp+lookup", slots, gpus) as (p, info):
        assert info.get("mtp") == "1" and info.get("lookup") == "1" and info.get("think_open") == "1", info
        tokens, stats, finish = batch(p, reqs)
        assert tokens == refs, (tokens, refs)
        for rid in ids:
            assert finish[rid] == "length"
            assert int(stats[rid]["ds_offered"]) > 0 and int(stats[rid]["lk_offered"]) == 0, stats
        # Separate a disabled request from an enabled peer. Reuse IDs and swap order.
        mixed = {b: reqs[b], a: (reqs[a][0], 32, "spec=1 logprobs=2")}
        tokens, stats, _ = batch(p, mixed)
        assert tokens[a] == refs[a] and tokens[b] == refs[b]
        assert int(stats.get(a, {}).get("offered", 0)) == 0, stats
        assert int(stats[b]["ds_offered"]) > 0, stats
        # Force a repetitive answer so suffix lookup has a reliable match. The
        # neighbouring request must retain its own MTP state and counters.
        lookup = ([7] * 8, 24, "spec=4 spec_mtp=0 suffix_draft=2 logit_bias=7:100")
        tokens, stats, _ = batch(p, {a: lookup, b: reqs[b]})
        assert tokens[a] == [7] * 24 and tokens[b] == refs[b]
        assert int(stats[a]["lk_kept"]) > 0 and int(stats[a]["ds_offered"]) == 0, stats
        assert int(stats[b]["ds_offered"]) > 0 and int(stats[b]["lk_offered"]) == 0, stats
        # A forced thinking close inside a verified window must stop this
        # slot at exactly that token. The other slot keeps running.
        limited = ([7] * 8, 24, lookup[2] + " think_end=13 think_budget=5 stop_ids=13 logprobs=2")
        tokens, stats, finish = batch(p, {a: limited, b: reqs[b]})
        assert tokens[a] == [7] * 5 + [13] and finish[a] == "stop", (tokens, finish)
        assert tokens[b] == refs[b] and int(stats[a]["lk_kept"]) > 0
        # Sample with fixed seeds, then reverse admission order. Compare
        # drafted runs with each other since the plain sampler uses a different RNG stream.
        sampled = {rid: (reqs[rid][0], 28, opts + f" temperature=0.7 seed={rid} starts=11,12")
                   for rid in (a, b)}
        first, stats, _ = batch(p, sampled)
        second, _, _ = batch(p, dict(reversed(list(sampled.items()))))
        assert first == second and all(t[:2] == [11, 12] for t in first.values()), (first, second)
        assert all(int(stats[rid]["ds_offered"]) > 0 for rid in sampled)
        # STOP applies to one request only. A reused slot must not see stale
        # cancellation, proposed tokens, logprobs, sampling or lookup history.
        long = (reqs[a][0], 150, opts)
        tokens, _, finish = batch(p, {a: long, b: reqs[b]}, cancel=a)
        assert finish[a] == "cancel" and 3 <= len(tokens[a]) < 150, finish
        assert tokens[b] == refs[b] and finish[b] == "length", finish
        again, _, _ = batch(p, {a: reqs[b], b: reqs[a]})
        assert again[a] == refs[b] and again[b] == refs[a]
        # PAUSE keep leaves the verified prefix usable on a pinned slot.
        pinned = (reqs[a][0], 150, opts + " slot=0")
        tokens, _, finish = batch(p, {a: pinned, b: reqs[b]}, cancel=a, command="PAUSE {rid} keep")
        assert finish[a] == "cancel" and tokens[b] == refs[b]
        prefix = tokens[a]
        if len(prefix) < len(refs[a]):
            resume = (pinned[0] + prefix, len(refs[a]) - len(prefix), pinned[2])
            rest, _, _ = batch(p, {a: resume})
            assert prefix + rest[a] == refs[a]
        # Closing one long thinking stream must not stop the other.
        thinking = ([7] * 8, 150, lookup[2] + " think_end=13 stop_ids=13")
        tokens, _, finish = batch(p, {a: thinking, b: reqs[b]}, cancel=a, command="WRAP {rid}")
        assert finish[a] == "stop" and tokens[a][-1] == 13 and tokens[b] == refs[b]
        # Native think_open budget closing under concurrent drafting matches plain decode exactly,
        # never touches direct answers, honors think_soft, and keeps prefix reuse intact on follow-up.
        to_hard_draft = (to_hard_req[0], to_hard_req[1], opts + " " + to_hard_req[2] + " slot=0")
        tokens, stats, finish = batch(p, {a: to_hard_draft, b: reqs[b]})
        assert tokens[a] == ref_to_hard and tokens[b] == refs[b], (tokens[a], ref_to_hard)
        assert finish[a] == "length" and int(stats[a]["ds_offered"]) > 0, (finish, stats)
        followup_ids = to_hard_req[0] + tokens[a]
        _, reused, _ = batch_with_reuse(p, {a: (followup_ids, 4, opts + " slot=0")})
        assert reused[a] == len(followup_ids) - 1, (reused[a], len(followup_ids))
        to_direct_draft = (to_direct_req[0], to_direct_req[1], opts + " " + to_direct_req[2])
        tokens, _, _ = batch(p, {a: to_direct_draft, b: reqs[b]})
        assert tokens[a] == ref_to_direct and tokens[b] == refs[b]
        to_soft_draft = (to_soft_req[0], to_soft_req[1], "spec=4 spec_mtp=0 suffix_draft=2 " + to_soft_req[2])
        tokens, _, _ = batch(p, {a: to_soft_draft, b: reqs[b]})
        assert tokens[a] == ref_to_soft and tokens[b] == refs[b], (tokens[a], ref_to_soft)
        # Concurrent long-prompt prefill alongside an active adaptive-drafting peer preserves exact parity.
        tokens, stats, _ = batch(p, {a: long_req, b: (reqs[b][0], reqs[b][1], "spec_min_p=0")})
        assert tokens[a] == ref_long and tokens[b] == refs[b], (tokens[a], ref_long)
        assert int(stats[a]["offered"]) > 0 and int(stats[b]["offered"]) > 0, stats
        check_after_think(p, info, a, b)
    with engine(exe, weights, backend, "off", slots, gpus) as (p, info):
        assert info.get("mtp") == "0" and info.get("lookup") == "0", info
        tokens, stats, _ = batch(p, reqs)
        assert tokens == refs and all(int(v["offered"]) == 0 for v in stats.values())
        check_after_think(p, info, a, b)
    print(f"PASS {backend} {slots} slots, MTP, lookup, plain, STOP and reuse", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--backend", default="cpu", choices=["cpu", "cuda", "hip", "sycl"])
    ap.add_argument("--slots", type=int, choices=[2, 4, 8], default=2)
    ap.add_argument("--gpus", default="0", help="Comma-separated visible devices for a GPU backend")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="nc-draft-") as temp:
        model = Path(temp) / "tiny.gguf"
        write_tiny_gguf(model, seed=0, mtp=True)
        check_concurrent_drafting(args.engine, model, args.backend, args.slots, args.gpus)
