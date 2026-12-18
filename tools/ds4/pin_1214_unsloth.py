#!/usr/bin/env python3
"""Re-pin unsloth's GGUFs of DeepSeek-V4.1-Flash-1214 in tools/ds4/download_1214.json ("unsloth") from the Hugging Face
Hub: the revision, every file's size and sha256 (LFS oid), "memory_gb" (the files but the n-gram table shard).  Nothing
is downloaded.  A variant whose file names changed (a re-shard) is refused: its table shard must be checked from the
new headers first (MAP.md's method), then the entry rewritten by hand.

    python tools/ds4/pin_1214_unsloth.py [--revision main] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fill_ds1214_pins as F  # noqa: E402

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "download_1214.json"


def repin(manifest: dict, ref: str = "main", token: str | None = None, http_get=F._http_get) -> tuple[dict, list]:
    """The manifest with its "unsloth" block pinned to ref's commit, and the files whose size or sha256 changed."""
    out = json.loads(json.dumps(manifest))
    un = out["unsloth"]
    sha = F.fetch_commit_sha(un["repo"], ref=ref, token=token, http_get=http_get)
    tree = F.fetch_tree(un["repo"], sha, token=token, http_get=http_get)
    changed = []
    for name, q in un["quants"].items():
        now = sorted(p for p in tree if p.startswith(name + "/") and p.endswith(".gguf"))
        if now != sorted(q["files"]):
            raise RuntimeError(f"{name}: its files are not the ones pinned (a re-shard?) - check the new headers, then "
                               f"rewrite the entry: now {now}")
        for rel in q["files"]:
            pin = list(F.resolve_file_pin(un["repo"], sha, rel, tree[rel], token=token, http_get=http_get))
            if pin != q["files"][rel]:
                changed.append(rel)
            q["files"][rel] = pin
        q["memory_gb"] = math.ceil(sum(v[0] for k, v in q["files"].items() if k != q["table"]) / 1e9)
    un["revision"] = sha
    return out, changed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    man = json.loads(a.manifest.read_text(encoding="utf-8"))
    out, changed = repin(man, a.revision, os.environ.get("HF_TOKEN") or None)
    print(f"{out['unsloth']['repo']} @ {out['unsloth']['revision']}: {len(changed)} file(s) changed"
          + "".join(f"\n  {c}" for c in changed))
    if not a.dry_run:
        a.manifest.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {a.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
