#!/usr/bin/env python3
"""Long-context quality A/B for native RoPE vs opt-in YaRN.

Does NOT start or stop any engine: launch the two A/B configs yourself on their
own ports (default: maya-ling-yarn-ab-native.json / -factor4.json), then run:

    python3 tools/yarn_quality_ab.py compare

Each arm gets the same ~700K-token context with four facts at different depths
and one first-words passage; one greedy answer covers all questions so the long
prefix is prefilled once per arm.  Needle-style recall is kept as a sanity item,
not as the quality verdict.
"""
import json
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import strata_tokenizer as ST

NATIVE = ROOT / "maya-ling-yarn-ab-native.json"
YARN = ROOT / "maya-ling-yarn-ab-factor4.json"
TARGET = 700_000

FILLER = ("The weather in the town was pleasant and the rivers flowed gently toward the sea. "
          "Many people walked through the market buying fruits and bread for their families. ")
FACTS = [
    "MEMO ALPHA: the project code is COBALT-71.",
    "MEMO BETA: the harbor gate number is 4127.",
    "MEMO GAMMA: the meeting room is named willow.",
    "MEMO DELTA: the invoice total is 86420.",
]
FIRST_PARA = "The old lighthouse keeper wrote a narrow log every evening before the storm lights came on. "
QUESTIONS = (
    "\n\nAnswer all four lines, one short answer per line, no explanation:\n"
    "ALPHA code: \nBETA gate: \nGAMMA room: \nDELTA total: \n"
    "FIRST five words of the lighthouse paragraph: \n"
)
EXPECTED = ("COBALT-71", "4127", "willow", "86420", "The old lighthouse keeper wrote")


def build_prompt(tok, target=TARGET):
    block = FILLER * 8
    block_tokens = len(tok.encode(block))
    n = max(1, target // max(1, block_tokens))
    chunks = []
    for i in range(n):
        chunks.append(block)
        for j, fact in enumerate(FACTS):
            if i == int(n * (j + 1) / 6):
                chunks.append("\n" + fact + "\n")
        if i == int(n * 0.78):
            chunks.append("\n" + FIRST_PARA + "\n")
    chunks.append(QUESTIONS)
    return "".join(chunks)


def ask(cfg_path, prompt):
    cfg = json.loads(pathlib.Path(cfg_path).read_text(encoding="utf-8"))
    body = {
        "model": cfg.get("model_name", "ling-3.2-air"),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 96,
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{cfg['port']}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + str(cfg.get("api_key", ""))},
    )
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    text = d["choices"][0]["message"]["content"].strip()
    return {
        "answer": text,
        "prompt_tokens": d.get("usage", {}).get("prompt_tokens", 0),
        "hits": {k: (k in text) for k in EXPECTED},
        "all_hit": all(k in text for k in EXPECTED),
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "compare"
    cfg_native = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else NATIVE
    cfg_yarn = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else YARN
    cfg = json.loads(cfg_native.read_text(encoding="utf-8"))
    tok = ST.Tokenizer.from_dir(cfg["tokenizer"])
    prompt = build_prompt(tok)
    print(f"built prompt: ~{len(prompt)} chars", file=sys.stderr)
    if mode == "native":
        result = ask(cfg_native, prompt)
    elif mode == "yarn":
        result = ask(cfg_yarn, prompt)
    elif mode == "compare":
        result = {"native": ask(cfg_native, prompt), "yarn": ask(cfg_yarn, prompt)}
    else:
        raise SystemExit("usage: yarn_quality_ab.py [native|yarn|compare] [native_cfg] [yarn_cfg]")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
