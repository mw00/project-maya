#!/usr/bin/env python3
"""spec_calib.py - offline calibration for Maya's draft policy.

Reads either Maya's existing DS4_ROUND_LOG TSV (tag, position, source, made, verified, kept, confidences) or the
MAYA_DS4_SPEC_LOG JSON-lines (tag, pos, source, batch, made, verified, rows, accepted, conf) and reports:
  * rounds / drafts / accepted tokens by source and by batch size,
  * tokens per round under confidence floors (a prefix cut at the first draft below the floor; the accepted-prefix
    assumption matches Maya's verify: a rejected draft ends the round's accepted prefix),
  * a linear fit accepted_tokens ~ a + b * rows for the cost/benefit comparison.
It only prints a recommendation; it never changes engine defaults.

  python3 tools/spec_calib.py rounds.tsv [--jsonl] [--out report.json]
  python3 tools/spec_calib.py --self-test
"""
import json
import sys


def parse_tsv(path):
    rounds = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) < 6:
                continue
            tag, pos, src, made, verified, kept = p[0], int(p[1]), p[2], int(p[3]), int(p[4]), int(p[5])
            conf = []
            if len(p) > 6 and p[6] != "-":
                conf = [float(x) for x in p[6].split(",") if x]
            rounds.append({"tag": tag, "pos": pos, "source": src, "batch": 1, "made": made, "verified": verified,
                           "rows": verified + 1, "accepted": kept, "conf": conf})
    return rounds


def parse_jsonl(path):
    rounds = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rounds.append({"tag": d.get("tag", "-"), "pos": d.get("pos", 0), "source": d.get("source", "dspark"),
                           "batch": int(d.get("batch", 1)), "made": int(d.get("made", 0)),
                           "verified": int(d.get("verified", 0)), "rows": int(d.get("rows", d.get("verified", 0) + 1)),
                           "accepted": int(d.get("accepted", 0)), "conf": [float(x) for x in d.get("conf", [])]})
    return rounds


def summarize(rounds):
    by_src = {}
    by_batch = {}
    for r in rounds:
        for tbl, key in ((by_src, r["source"]), (by_batch, r["batch"])):
            s = tbl.setdefault(key, {"rounds": 0, "made": 0, "verified": 0, "accepted": 0, "rows": 0})
            s["rounds"] += 1
            s["made"] += r["made"]
            s["verified"] += r["verified"]
            s["rows"] += r["rows"]
            s["accepted"] += r["accepted"]
    floors = []
    if rounds:
        for t in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
            kept = 0
            active = 0
            offered = 0
            for r in rounds:
                if r["source"] != "dspark" or not r["conf"]:
                    continue
                above = 0
                for c in r["conf"]:
                    if c >= t:
                        above += 1
                    else:
                        break
                k = min(r["accepted"], above)
                if above > 0:
                    active += 1
                offered += above
                kept += k
            floors.append({"floor": t, "active_rounds": active, "drafts_offered_above": offered,
                           "est_accepted": kept,
                           "est_tokens_per_active_round": round((kept + active) / active, 3) if active else 0.0})
    # least squares accepted = a + b * rows (all rounds)
    n = len(rounds)
    fit = {"a": 0.0, "b": 0.0, "n": n}
    if n >= 2:
        xs = [float(r["rows"]) for r in rounds]
        ys = [float(r["accepted"]) for r in rounds]
        mx, my = sum(xs) / n, sum(ys) / n
        den = sum((x - mx) ** 2 for x in xs)
        if den > 0:
            b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
            fit = {"a": round(my - b * mx, 4), "b": round(b, 4), "n": n}
    return {"rounds": n, "by_source": by_src, "by_batch": by_batch, "floors": floors, "cost_fit": fit}


def self_test():
    rounds = []
    for i in range(10):
        rounds.append({"tag": "t", "pos": i, "source": "dspark", "batch": 1, "made": 4, "verified": 4, "rows": 5,
                       "accepted": 3 if i < 5 else 2, "conf": [0.95, 0.85, 0.70, 0.40]})
    s = summarize(rounds)
    assert s["rounds"] == 10 and s["by_source"]["dspark"]["accepted"] == 25
    assert s["by_batch"][1]["rounds"] == 10
    f = {x["floor"]: x for x in s["floors"]}
    assert f[0.0]["est_accepted"] == 25
    assert f[0.9]["est_accepted"] == 10  # floor .9 only first draft (0.95) counts; min(accepted,1)
    assert f[0.9]["active_rounds"] == 10
    assert s["cost_fit"]["n"] == 10
    print("spec_calib self-test: ALL OK")


def main(argv):
    if "--self-test" in argv:
        self_test()
        return 0
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    path = argv[1]
    as_jsonl = "--jsonl" in argv or path.endswith(".jsonl")
    rounds = parse_jsonl(path) if as_jsonl else parse_tsv(path)
    report = summarize(rounds)
    out = None
    if "--out" in argv:
        out = argv[argv.index("--out") + 1]
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
