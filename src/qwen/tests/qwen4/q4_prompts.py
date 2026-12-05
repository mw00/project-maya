#!/usr/bin/env python3
"""q4_prompts.py - the Qwen4 prompt sets of the exactness lane, tokenised with Qwen4's own chat encoder (encoding_qwen4.py + tiktoken.model of the HF repo).

    python -I -B q4_prompts.py tokenize --hf HFDIR --out tokenized.json [--doc-tokens 4096]
    python -I -B q4_prompts.py selfcheck --hf HFDIR          the HF README's example (high effort) must give the published ids
    python -I -B q4_prompts.py make-image data/pic_448.png    the deterministic picture of the picture prompt

HFDIR holds tiktoken.model, encoding_qwen4.py and tokenizer_config.json of Qwen/Qwen4-35B-A3B (revision 849378c8..., public; Q4-INTAKE vendors them).
Needs python 3.10+ with `tiktoken` (and numpy for make-image); no transformers.

Sets (data/): prompts_short.json = the Ling short set (3 chat, 4 code, 3 json/yaml, 3 tool calls, 3 prose, 1 HTML) + four effort variants (low/high/xhigh);
a 4K document prompt built from the frozen data/doc_corpus.txt (README + docs/MULTI_GPU.md of int-0226) by cutting lines until the rendered prompt is <= --doc-tokens;
a picture prompt: data/pic_448.png (448x448, merge unit 32 px -> 14x14 = 196 image tokens) + "Describe this image." The text encoder renders ONE <|image_pad|>; the processor
(processing_qwen4.replace_image_token) expands it to prod(image_grid_thw) // merge_size^2 = 28*28 // 4 = 196 pads, done here so prompt_ids carries the final count.
Effort: the prompt's "effort" goes to reasoning_effort (off, low, high, xhigh); add_generation_prompt is on, so `off` ends with <think></think> and the others with <think>.
Output: a JSON list of {id, category, effort, prompt_ids, n_prompt_tokens, max_new, image?}; q4_exact.py make-jobs --prompts takes it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import struct
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# the HF README's published ids for apply_chat_template(user "Write a Python function to merge two sorted linked lists. <think>", reasoning_effort=high, preserve_thinking)
README_IDS = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140,
              13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068]


class Shim:
    """TokenizerProtocol of encoding_qwen4.py on top of tiktoken (what tokenization_qwen4.Qwen4Tokenizer does, without transformers)."""

    PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    RESERVED = 276

    def __init__(self, hf: Path):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe
        ranks = load_tiktoken_bpe(str(hf / "tiktoken.model"))
        cfg = json.loads((hf / "tokenizer_config.json").read_text(encoding="utf-8"))
        known = {int(k): v["content"] for k, v in cfg.get("added_tokens_decoder", {}).items()}
        first = len(ranks)
        specials = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + self.RESERVED)}
        self.model = tiktoken.Encoding(name="qwen4", pat_str=self.PAT, mergeable_ranks=ranks, special_tokens=specials)
        if self.model.n_vocab != 248320:
            raise SystemExit(f"unexpected vocabulary size {self.model.n_vocab}")

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        return self.model.encode(text, allowed_special="all") if allow_special else self.model.encode(text, disallowed_special=())

    def decode(self, ids, **kw) -> str:
        return self.model.decode(ids if isinstance(ids, list) else [ids])


def load_encoder(hf: Path):
    spec = importlib.util.spec_from_file_location("encoding_qwen4", hf / "encoding_qwen4.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod
    spec.loader.exec_module(mod)
    return mod.Qwen4ChatEncoder(Shim(hf)), Shim(hf)


def render(enc, messages, tools, effort) -> list[int]:
    return enc.render_tokens(messages, tools or None, add_generation_prompt=True, reasoning_effort=effort, preserve_thinking=True)


def doc_prompt(enc, target: int, effort: str = "off"):
    lines = (DATA / "doc_corpus.txt").read_text(encoding="utf-8").split("\n")
    head = "Below is the documentation of a software project. Read it carefully and then answer the question at the end.\n"
    tail = "\n\n===== END OF DOCUMENTATION =====\nQuestion: In 5 short bullet points, what does this project do and what are its main features?"

    def build(n):
        return head + "\n".join(lines[:n]) + tail

    def ntok(n):
        return len(render(enc, [{"role": "user", "content": build(n)}], None, effort))

    lo, hi = 1, len(lines)
    if ntok(hi) <= target:
        raise SystemExit(f"the frozen corpus has only {ntok(hi)} tokens, need more than {target}")
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ntok(mid) <= target:
            lo = mid
        else:
            hi = mid - 1
    return build(lo), ntok(lo)


def picture_prompt(enc, hf: Path):
    png = DATA / "pic_448.png"
    w = h = 448
    pads = (h // 16) * (w // 16) // 4          # image_grid_thw prod // merge_size^2 (t = 1)
    msgs = [{"role": "user", "content": [{"type": "image", "image": "data/pic_448.png"}, {"type": "text", "text": "Describe this image."}]}]
    ids = render(enc, msgs, None, "off")
    pad_id = enc.tok.model.encode("<|image_pad|>", allowed_special="all")
    assert len(pad_id) == 1
    out, done = [], False
    for t in ids:
        if t == pad_id[0] and not done:
            out.extend([t] * pads)
            done = True
        else:
            out.append(t)
    return out, pads, png.name


def cmd_selfcheck(a) -> int:
    enc, _ = load_encoder(Path(a.hf))
    ids = render(enc, [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}], None, "high")
    ok = ids == README_IDS
    print("README example:", "PASS" if ok else f"FAIL\n got {ids}\n want {README_IDS}")
    return 0 if ok else 1


def cmd_tokenize(a) -> int:
    enc, _ = load_encoder(Path(a.hf))
    out = []
    for p in json.loads((DATA / "prompts_short.json").read_text(encoding="utf-8")):
        ids = render(enc, p["messages"], p["tools"], p["effort"])
        out.append({"id": p["id"], "category": p["category"], "effort": p["effort"], "prompt_ids": ids, "n_prompt_tokens": len(ids), "max_new": p["max_new"]})
    text, n = doc_prompt(enc, a.doc_tokens)
    ids = render(enc, [{"role": "user", "content": text}], None, "off")
    out.append({"id": "long_4k", "category": "long", "effort": "off", "prompt_ids": ids, "n_prompt_tokens": len(ids), "max_new": 128})
    ids, pads, png = picture_prompt(enc, Path(a.hf))
    out.append({"id": "pic_1", "category": "picture", "effort": "off", "prompt_ids": ids, "n_prompt_tokens": len(ids), "max_new": 128, "image": "engine/tests/qwen4/data/" + png,
                "image_pads": pads})
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    for o in out:
        print(f"{o['id']:<14}{o['category']:<9}{o['effort']:<7}{o['n_prompt_tokens']:>6} tokens")
    print(f"{len(out)} prompts -> {a.out}")
    return 0


def png_write(path: Path, rgb) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def cmd_make_image(a) -> int:
    import numpy as np
    n = 448
    y, x = np.mgrid[0:n, 0:n]
    img = np.zeros((n, n, 3), np.uint8)
    img[..., 0] = (40 + 120 * y / n).astype(np.uint8)         # sky-like vertical gradient
    img[..., 1] = (90 + 100 * y / n).astype(np.uint8)
    img[..., 2] = (200 - 80 * y / n).astype(np.uint8)
    img[300:, :] = (60, 140, 60)                                # ground
    img[200:300, 120:260] = (180, 40, 40)                       # red house body
    for i in range(60):                                         # roof triangle
        hw = 6 + i * 64 // 60
        img[140 + i, 190 - hw:190 + hw] = (90, 50, 30)
    img[240:300, 170:210] = (240, 220, 120)                     # door
    r2 = (x - 360) ** 2 + (y - 90) ** 2
    img[r2 < 40 ** 2] = (250, 220, 40)                          # sun
    img[(x - 330) ** 2 + (y - 340) ** 2 < 25 ** 2] = (30, 30, 160)   # blue ball on the grass
    png_write(Path(a.path), img)
    print("wrote", a.path)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("tokenize")
    t.add_argument("--hf", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--doc-tokens", type=int, default=4096)
    s = sp.add_parser("selfcheck")
    s.add_argument("--hf", required=True)
    m = sp.add_parser("make-image")
    m.add_argument("path")
    a = ap.parse_args()
    return {"tokenize": cmd_tokenize, "selfcheck": cmd_selfcheck, "make-image": cmd_make_image}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
