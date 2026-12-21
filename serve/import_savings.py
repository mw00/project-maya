"""Combine independent Maya ledgers offline. Run python -m serve.import_savings --help."""
import argparse
import datetime
import json
import math
import os
import tempfile
from pathlib import Path

from . import savings


def timestamp(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid ledger timestamp")
    return value


def counts(values):
    if len(values) != 4 or any(type(n) is not int or n < 0 for n in values):
        raise ValueError("expected four nonnegative integer counters")
    return values


def combine(sources):
    """Only combine distinct profiles. Daily usage can be reset independently of savings."""
    models, prices, days = {}, {}, {}
    starts, usage_starts, seen = [], [], set()
    for path in sources:
        data = json.loads(path.read_text(encoding="utf-8"))
        start = timestamp(data["since"])
        if start in starts:
            raise ValueError(f"{path}: repeated ledger start time, possible duplicate history")
        starts.append(start)
        for key, model in data["models"].items():
            since = timestamp(model["since"])
            if key in models or since in seen:
                raise ValueError(f"{path}: overlapping history for {key}")
            seen.add(since)
            if not isinstance(key, str) or not key or not isinstance(model.get("model"), str) or not model["bands"]:
                raise ValueError(f"{path}: invalid profile {key}")
            for band, row in model["bands"].items():
                if band not in savings.BANDS or row.keys() != savings.zero()[band].keys():
                    raise ValueError(f"{path}: invalid savings counters for {key}")
                counts(row.values())
            models[key] = model
        for name, price in data.get("prices", {}).items():
            if name in prices and prices[name] != price:
                raise ValueError(f"{path}: conflicting custom prices for {name}")
            prices[name] = savings.check_price(name, price)
        if "usage" in data:
            usage = data["usage"]
            usage_starts.append(timestamp(usage["since"]))
            for day, bucket in usage["days"].items():
                if datetime.date.fromisoformat(day).isoformat() != day:
                    raise ValueError(f"{path}: invalid usage date")
                out = days.setdefault(day, {})
                for key, row in bucket.items():
                    if not isinstance(row, list) or counts(row)[1] > row[0]:
                        raise ValueError(f"{path}: invalid usage row")
                    prior = out.setdefault(key, [0, 0, 0, 0])
                    for i, value in enumerate(row):
                        prior[i] += value
    return {"since": min(starts), "models": models, "prices": prices,
            "usage": {"since": min(usage_starts or starts), "days": days}}


def publish(target, sources):
    doc = combine(sources)
    # Publish only a complete file. A concurrent creator wins without being overwritten.
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / savings.FILE
        with staged.open("x", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, allow_nan=False)
            f.write("\n")
        staged.chmod(0o600)
        os.link(staged, target)
    return sum(row["requests"] for m in doc["models"].values() for row in m["bands"].values())


def main():
    parser = argparse.ArgumentParser(description="Import independent ledgers while Maya is stopped. "
                                     "Do not include copies or overlapping backups.")
    parser.add_argument("target", type=Path, help="new ledger in an existing directory")
    parser.add_argument("sources", type=Path, nargs="+", help="existing token-savings.json files")
    args = parser.parse_args()
    try:
        total = publish(args.target, args.sources)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"Preserved {total} requests from {len(args.sources)} ledgers in {args.target}")


if __name__ == "__main__":
    main()
