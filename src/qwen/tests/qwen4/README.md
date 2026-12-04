# Qwen4-35B-A3B exactness harness (lane Q4-REF)

Two single-file Python tools (numpy only, run with `python -I -B`):

- `q4_drift.py` reproduces the owner's quant-vs-BF16 drift numbers of a `.strata` tier from his golden file (`golden_qwen4_drift_ref.npz`, 36 probes p00..p35).
  This is THE exactness gate for the engine lanes: our decode of a tier must give his top-1 / KL for that tier.
- `q4_exact.py` is the generic Ling-style gate (top-1 %, mean / max KL, greedy identical x of y, NaN, GATE lines) against any reference that holds logits in
  npz / npy / safetensors / json / pt / raw f32 / Ling `.tf.bin`. Use it when a same-quant reference (not BF16) exists, and for the long-prompt and picture runs
  with prompt sets of our own (`q4_exact.py inspect PATH` shows what a file holds).

Both have `selftest` (synthetic data, no model).  The golden itself is not in git (private data, `*.npz` is ignored): `phaseA-tests/qwen4/evals/`.

## What the engine has to produce (q4_drift.py)

Jobs: `python -I -B q4_drift.py make-jobs GOLDEN.npz jobs.jsonl [--probes p00,p01] [--ids-dir DIR]` writes one line per probe
`{"id":"p00","full_ids":[...],"cont_offset":126,"rows":160,"dump_r39":true,"prompt_ids":[...],"cont_ids":[...],"gen":0,"tf":160}`
(and `DIR/p00.ids.txt`, the comma separated `full_ids`, for an `--ids` style command line). `full_ids` is the prompt plus 160 teacher-forced tokens; no tokenizer.

For each probe, teacher-force `full_ids` (ONE prefill pass over all of it, as the BF16 reference did; chunked prefill is fine; if you teacher-force by decode steps say so in the log)
and write into the output directory:

| file | content |
|---|---|
| `<id>.tf.bin` | int32 P, int32 K; int32 ids[P,K]; float32 logits[P,K]; float32 lse[P]. The Ling `--jobs` layout. P = 160 rows = positions `cont_offset .. cont_offset+159` (row j predicts `full_ids[cont_offset+j+1]`). K >= 128, 256 advised; ids descending by logit; `lse` = logsumexp over the FULL padded vocab (248320) of the final logits |
| or `<id>.logits.f32` / `.f16` / `.npy` | the full `[160, 248320]` logits (little endian), exact tail bucket; 159 MB per probe in f32, use for a few probes |
| `<id>.R39.f32` | 8192 float32 = the 4 hyper-connection streams x 2048 after layer 39 at the LAST position of `full_ids` (optional; cosine is informational) |
| `<id>.gen.json` | `{"id":"p00","nan":false}`; a true NaN flag fails GATE-NAN (optional) |

Rows may also be written for every position (P = len(full_ids)) or with a `positions` array; the harness aligns by absolute position and prints the rule it used.

A K-row file cannot give the engine's logit for a BF16 top-128 id that is not in its own top-K: the harness uses the K-th logit (an upper bound, so KL comes out slightly low)
and prints `INFO the engine's top-K covers only ...` when that matters. With K=256 it normally does not; check it on Compact (the biggest drift).

## Run

```
python -I -B q4_drift.py drift --golden GOLDEN.npz --engine OUTDIR --tier compact --owner drift_report_compact_v2.json [--probes p00,p01] [--json out.json]
```

Prints per probe: top-1, owner's top-1, KL, owner's KL, ratio, top-5 (two readings), p>=0.9 flips, R39 cosine; then the all-probe line, KL variants, and GATE lines:
`GATE-DRIFT-TOP1` (+-0.5 points of the owner's tier number), `GATE-DRIFT-KL` (+-10 %), `GATE-DRIFT-PROBES` (per probe close, provisional), `GATE-NAN`, `GATE-COVERAGE`, `GATE-Q4-DRIFT`.
Exit code 0 = pass. Owner tier numbers are built in (Compact 0.89288 / 0.213052, Balanced 0.96788 / 0.026649, Ultra 0.97622 / 0.013379); `--owner` takes his
`drift_report_<tier>_v2.json` (R2 `qwen4-35b-a3b/evals/`) for the per-probe numbers.

## Prompt sets (q4_prompts.py, data/)

Ling's short set (chat, code, JSON/YAML, tool calls, prose, one 1500-token HTML probe) plus low/high/xhigh effort variants, a 4K document prompt (frozen `data/doc_corpus.txt`) and a
picture prompt (`data/pic_448.png`, 196 image tokens), tokenised with Qwen4's own encoder: `python -I -B q4_prompts.py tokenize --hf HFDIR --out tokenized.json` (HFDIR = tiktoken.model,
encoding_qwen4.py, tokenizer_config.json of the HF repo). `selfcheck` reproduces the ids printed in the HF README, and the framing of effort `off` matches the golden's own prompts
(`...<|im_start|>assistant\n<think></think>`). These have no reference logits yet: use them for engine-vs-engine checks (backends, KV precision, long prompt) or, once a same-quant
reference exists, with `q4_exact.py make-jobs --prompts tokenized.json` / `compare`. The picture prompt needs the vision tower and `Qwen4-35B-A3B-Vision.strata`.

## Definitions (inferred, see phaseA-tests/notes-q4-ref.md)

KL(BF16 || engine) over the BF16 top-128 plus one tail bucket; top-1 = argmax equal to the BF16 top-1; flip rate = among the 4659 of 5760 positions where BF16 p(top-1) >= 0.9, the
share where the engine's top-1 differs (this denominator reproduces the owner's 0.03692, 0.00129 and 0.00043 exactly). Variants that cannot be settled without an engine
run (top-5 direction, KL without the tail bucket, renormalised, reverse) are printed next to the headline so a lane can see which one matches the owner.
