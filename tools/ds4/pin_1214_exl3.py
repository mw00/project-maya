#!/usr/bin/env python3
"""Pin (or re-pin) tools/ds4/download-1214-exl3.json from the Hugging Face Hub: Mia-AiLab's EXL3 quant of
DeepSeek-V4.1-Flash-1214 at 2.9 bits (its shards, config, tokenizer and chat template) and the two Engram table
shards it leaves out, from DeepSeek's own base repo.  Nothing of the model is downloaded; only the small files'
sha256 is computed (the LFS files' from the tree API's oids).

    python tools/ds4/pin_1214_exl3.py [--revision main] [--dry-run]

A re-shard (a different set of shard names) is refused: check the new headers first, then rewrite the entry.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fill_ds1214_pins as F  # noqa: E402

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "download-1214-exl3.json"
QUANT_REPO = "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"
ENGRAM_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
# the quant's own files beside its shards: everything the pack (tools/ds4/pack.py) reads - the geometry, the
# tokenizer, the chat template - and the license
SMALL_FILES = ("LICENSE", "chat_template.jinja", "config.json", "model.safetensors.index.json",
               "tokenizer.json", "tokenizer_config.json")
# the Engram tables the quant leaves out (EXL3_SKIP_ENGRAM_COPY): DeepSeek's FP8 shards 47 / 48 of 48
ENGRAM_FILES = ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors")


def pin(manifest: dict, ref: str = "main", token: str | None = None, http_get=F._http_get) -> tuple[dict, list]:
    """The manifest pinned to ref's commits of both repos, and the files whose size or sha256 changed."""
    out = json.loads(json.dumps(manifest))
    changed = []
    q = out
    sha = F.fetch_commit_sha(q["repo"], ref=ref, token=token, http_get=http_get)
    tree = F.fetch_tree(q["repo"], sha, token=token, http_get=http_get)
    shards = sorted(p for p in tree if p.startswith("model-") and p.endswith(".safetensors"))
    if not shards:
        raise RuntimeError(f"{q['repo']}@{sha}: no shards in the tree")
    now = {**{p: None for p in shards}, **{p: None for p in SMALL_FILES}}
    if sorted(now) != sorted(q["files"]):
        raise RuntimeError(f"{q['repo']}: its files are not the ones pinned (a re-shard?) - check the new headers, "
                           f"then rewrite the entry: now {sorted(now)}")
    for rel in sorted(now):
        pin_ = list(F.resolve_file_pin(q["repo"], sha, rel, tree[rel], token=token, http_get=http_get))
        if pin_ != q["files"].get(rel):
            changed.append(rel)
        q["files"][rel] = pin_
    q["revision"] = sha
    eg = out["engram"]
    sha = F.fetch_commit_sha(eg["repo"], ref=eg.get("ref", "main"), token=token, http_get=http_get)
    tree = F.fetch_tree(eg["repo"], sha, token=token, http_get=http_get)
    for rel in ENGRAM_FILES:
        if rel not in tree:
            raise RuntimeError(f"{eg['repo']}@{sha}: {rel} is not in the tree")
        pin_ = list(F.resolve_file_pin(eg["repo"], sha, rel, tree[rel], token=token, http_get=http_get))
        if pin_ != eg["files"].get(rel):
            changed.append(f"engram/{rel}")
        eg["files"][rel] = pin_
    eg["revision"] = sha
    return out, changed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    man = json.loads(a.manifest.read_text(encoding="utf-8"))
    out, changed = pin(man, a.revision, os.environ.get("HF_TOKEN") or None)
    print(f"{out['repo']} @ {out['revision']}: {len(changed)} file(s) changed"
          + "".join(f"\n  {c}" for c in changed))
    if not a.dry_run:
        a.manifest.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {a.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())