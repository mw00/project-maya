#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Extract the NemoChonk Tekken tokenizer and chat template from its GGUF into a Maya tokenizer directory.

The pack is what serve/server.py reads (vocab.json, merges.txt, token_type.json, tokenizer.json, chat_template.jinja).
The Tekken "tekken-num3" pre-tokenizer is implemented by tools/strata_tokenizer.py (shared with the server); the
template's bos_token / eos_token variables are written as the vocabulary's literal <s> / </s> tokens, because the
server's generic template renderer does not pass tokenizer variables.

usage: python3 tools/nemochonk_extract_tokenizer.py <model.gguf> <out_dir>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402


def extract(gguf: pathlib.Path, out: pathlib.Path) -> None:
    md = GGUFFile(gguf).metadata
    out.mkdir(parents=True, exist_ok=True)
    toks = md["tokenizer.ggml.tokens"]
    merges = md["tokenizer.ggml.merges"]
    types = md.get("tokenizer.ggml.token_type") or []
    (out / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(toks)}, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    special = {}
    for key, short in (("bos_token_id", "bos"), ("eos_token_id", "eos"), ("unknown_token_id", "unk"),
                       ("padding_token_id", "pad")):
        k = "tokenizer.ggml." + key
        if k in md:
            special[short] = int(md[k])
    cfg = {
        "model": "gpt2",
        "pre": md.get("tokenizer.ggml.pre", "tekken-num3"),
        "vocab_size": len(toks),
        "n_merges": len(merges),
        "special_ids": special,
        "add_bos_token": bool(md.get("tokenizer.ggml.add_bos_token", True)),
        "add_eos_token": bool(md.get("tokenizer.ggml.add_eos_token", False)),
        "ignore_merges": True,
        "pre_pattern": r"[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])(?:[^a-z]))*(?:(?=[\p{L}\p{M}])(?:[^A-Z]))+"
                       r"|[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])(?:[^a-z]))+(?:(?=[\p{L}\p{M}])(?:[^A-Z]))*"
                       r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*"
                       r"|\s*[\r\n]+|\s+(?!\S)|\s+",
        "pre_pattern_source": ".ref/llama.cpp src/llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3",
    }
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    tpl_md = md.get("tokenizer.chat_template", "")
    tpl_file = pathlib.Path(__file__).resolve().parent / "nemochonk" / "chat_template.jinja"
    if isinstance(tpl_md, str) and "MODEL_SETTINGS" in tpl_md:
        tpl = tpl_md
    elif tpl_file.is_file():
        tpl = tpl_file.read_text(encoding="utf-8")
    else:
        tpl = tpl_md if isinstance(tpl_md, str) else ""
        # ChatTemplate.render passes bos_token / eos_token for NemoChonk templates; only rewrite unknown legacy ones.
        if tpl:
            bos_id, eos_id = special.get("bos"), special.get("eos")
            if bos_id is not None and bos_id < len(toks):
                tpl = tpl.replace("bos_token", "'" + toks[bos_id] + "'")
            if eos_id is not None and eos_id < len(toks):
                tpl = tpl.replace("eos_token", "'" + toks[eos_id] + "'")
    (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    print(f"wrote {out}: {len(toks)} tokens, {len(merges)} merges, special_ids {special}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    a = ap.parse_args()
    extract(a.gguf, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
