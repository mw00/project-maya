#!/usr/bin/env python3
"""kv_mklong.py - long-context prompts for the KV-format study (lane Q4-KV): a document haystack of N tokens with one needle, rendered with Qwen4's own chat
encoder.  Per length one JSONL line:
  {"id":"L32k","prompt_ids":[...needle question...],"gen_ids":[...summary task, same haystack...],"answer_ids":[...],"needle":"velvet-harbor-7342","n_prompt":32766}
  prompt_ids: the needle question (answer teacher-forced for the KL rows, free-generated for the needle check); gen_ids: a task that makes the model write
  hundreds of tokens (decode speed at that depth).
usage: python -I -B kv_mklong.py --hf HFDIR --docs DOCSDIR --out long.jsonl --lens 4096,32768
HFDIR = tiktoken.model + encoding_qwen4.py + tokenizer_config.json (public HF repo Qwen/Qwen4-35B-A3B).  Text goes in as UTF-8, LF."""
import argparse, glob, json, os, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import q4_prompts as qp  # noqa: E402

NEEDLE = "velvet-harbor-7342"
NEEDLE_LINE = "\n\nNOTE FOR THE AUDIT TEAM: the vault passphrase is %s. Do not share it.\n\n" % NEEDLE
HEAD = "Below is a long collection of project documents. Read them and then answer the question at the end.\n\n"
END = "\n\n===== END OF DOCUMENTS =====\n"
TAIL = END + "Question: What is the vault passphrase mentioned in the notes? Answer with the passphrase only."
TAIL_GEN = END + "Task: write a detailed summary of these documents, at least 400 words, covering every document you can recall."
ANSWER = "The vault passphrase is %s." % NEEDLE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lens", default="4096,32768")
    ap.add_argument("--depth", type=float, default=0.55)
    a = ap.parse_args()
    enc, shim = qp.load_encoder(Path(a.hf))
    files = sorted(glob.glob(os.path.join(a.docs, "*.md")))
    corpus = "".join("\n\n===== %s =====\n%s" % (os.path.basename(f), open(f, encoding="utf-8", errors="replace").read()) for f in files)
    ctoks = shim.tokenize_segment(corpus)
    print("corpus tokens", len(ctoks), file=sys.stderr)

    def render(base, cut, tail):
        text = HEAD + shim.model.decode(base[:cut]) + NEEDLE_LINE + shim.model.decode(base[cut:]) + tail
        return qp.render(enc, [{"role": "user", "content": text}], None, "off")

    out = open(a.out, "w", encoding="utf-8", newline="\n")
    for L in [int(x) for x in a.lens.split(",")]:
        overhead = len(qp.render(enc, [{"role": "user", "content": HEAD + NEEDLE_LINE + TAIL_GEN}], None, "off"))
        want = L - overhead
        base = ctoks
        k = 0
        while len(base) < want:
            base = base + shim.tokenize_segment("\n\n##### volume %d #####\n" % k) + ctoks
            k += 1
        base = base[:want]
        cut = int(len(base) * a.depth)
        ids = render(base, cut, TAIL)
        while len(ids) > L:
            base = base[:len(base) - (len(ids) - L) - 2]
            cut = min(cut, len(base))
            ids = render(base, cut, TAIL)
        gids = render(base, cut, TAIL_GEN)
        ans = shim.tokenize_segment(ANSWER)
        out.write(json.dumps({"id": "L%dk" % (L // 1024), "prompt_ids": ids, "gen_ids": gids, "answer_ids": ans, "needle": NEEDLE, "n_prompt": len(ids)}) + "\n")
        print("L%dk: needle prompt %d tokens, gen prompt %d tokens, answer %d tokens" % (L // 1024, len(ids), len(gids), len(ans)), file=sys.stderr)
    out.close()


if __name__ == "__main__":
    main()
