# The quant quality gate: one reference, a top-1 and a KL for every quant

Project Maya - qwen4moe. Specification of the model: llama.cpp PR #33626 (commit c1ba741d), MIT.

`tools/qwen4/golden.py` is the tool. This page is the procedure: make the reference once on a machine that holds the
reference GGUF, then score each quant as it is built. The two numbers the picker and the release notes quote are

* **top-1 agreement**: how often the run's most likely token is the reference's most likely token, and
* **KL(reference || run)**: the mean, median, p99 and max over the corpus' positions.

The reference and the report are small (about 6 MB and a few kB); the `_logits_` file that feeds the engine is about
1.8 GB and can be deleted once the run's own `_logits_` files are scored.

## What the reference is

`tools/qwen4/golden_prompts.json` is the fixed corpus: 36 prompts, chat 8, code 6, maths 5, multilingual 5, tool
call 4, long document 4 and reasoning 4. Every prompt is cut to its last **322 token ids** (the prompts are written to
end on the turn the model is to answer), so every prompt has the same length, which is what the `_logits_` layout
needs. Positions **161 to 320** are scored (160 a prompt, 5,760 in all), each against the token that follows it. For
every scored position the reference keeps the 128 most likely ids with their log probabilities (double precision,
computed from the reference GGUF's float32 logits) and the probability mass outside those 128 ids (the tail). The
frozen ids are stored in the reference file too (36 x 322 int32), so the reference does not depend on a tokenizer
afterwards: every run of the gate feeds the same ids, and a run of other ids is refused.

## What you need

* the reference GGUF: `Q8_0` or `UD-Q8_K_XL` of `unsloth/Qwen4-35B-A3B-GGUF`, revision
  `85a51187d937d87d799be9a10fa30732ee31432c` (about 37 GB; keep the file's sha256 next to the reference, it is part of
  its provenance);
* llama.cpp at commit `c1ba741d` built for the CPU, with the PR applied;
* `tools/qwen4/oracle` built against that build: `JOBS=32 tools/qwen4/oracle/build.sh /src/llama.cpp` leaves the
  binary at `build/qwen4-oracle/q4_oracle`. That build turns the example tools off, so build `llama-tokenize` with
  your own llama.cpp build (or tokenize with anything that prints ids);
* python with numpy (`~/q4venv` on the build machines);
* disk, for a 152k vocabulary: 7 GB for the oracle's rows (all 322 positions), 1.8 GB for the reference's `_logits_`
  file, 1.8 GB for each scored run — all scratch, deleted once the reports exist;
* RAM: the Q8_0 file's size, its context, and about 7 GB for the corpus' 5,760 scored rows while `make-ref`
  computes them (each row is kept as 152k log probabilities in double).

Everything below is run from the repository's root. `OUT` is a scratch directory of your choosing; export it once,
every block below reads it:

```bash
export OUT=/scratch/qwen4-gate
mkdir -p "$OUT"
```

## Step 1: freeze the ids (once)

```bash
python tools/qwen4/golden.py prepare \
  --corpus tools/qwen4/golden_prompts.json \
  --tokenize 'llama-tokenize -m /models/qwen4-35b-a3b-q8_0.gguf --ids --stdin' \
  --out $OUT/corpus.json
```

`--tokenize` is any command that reads the prompt's text on stdin and prints token ids on stdout (commas, brackets and
white space are all accepted). `llama-tokenize` is part of a llama.cpp build with tools on; check its `--help` for the
stdin flag on your checkout, and add its parse-special-tokens flag if it has one, so that the chat markers in the chat
and tool prompts become single ids. Whatever you use, run it once and keep `corpus.json`: the ids inside it are what
every later step reads. The command prints each prompt's token count and stops with the list of prompts
that are shorter than 322 tokens; if one is, lengthen its text in `golden_prompts.json` rather than padding it.

`corpus.json` is now the frozen corpus: 36 prompts of exactly 322 ids. Keep it with the reference — it is what
`make-ref` and `make-kld` read.

## Step 2: the reference's rows (once)

One oracle call for all 36 prompts, so the 37 GB file is loaded once (about 3 to 6 minutes of prefill on a 32-thread
machine, plus one load):

```bash
mkdir -p $OUT/rows $OUT/ids
python - <<'EOF'
import json, os
c = json.load(open(os.environ["OUT"] + "/corpus.json"))
with open(os.environ["OUT"] + "/args.txt", "w") as f:
    for p in c["prompts"]:
        path = os.environ["OUT"] + "/ids/" + p["name"] + ".txt"
        open(path, "w").write(" ".join(str(i) for i in p["ids"]))
        f.write("--prompt-ids %s=%s\n" % (p["name"], path))
EOF
xargs -a $OUT/args.txt build/qwen4-oracle/q4_oracle \
  --model /models/qwen4-35b-a3b-q8_0.gguf --out $OUT/rows --n-ctx 322 --threads 32 --greedy 0
```

`--greedy 0` makes the oracle skip its greedy continuation and write the teacher-forced rows only: `OUT/rows/NAME/`
holds `forced_0000.f32` to `forced_0321.f32`, one float32 logit row of the vocabulary each, which is llama.cpp's own
output and nothing of Maya's. `--n-ctx 322` must be at least the corpus' length; a larger one is fine but the corpus'
`n_ctx` is what the reference and the gate use.

## Step 3: the reference golden and the transport file

```bash
python tools/qwen4/golden.py make-ref --corpus $OUT/corpus.json --rows $OUT/rows --out $OUT/qwen4-golden-36.golden
python tools/qwen4/golden.py info   --golden $OUT/qwen4-golden-36.golden
python tools/qwen4/golden.py make-kld --corpus $OUT/corpus.json --rows $OUT/rows --out $OUT/ref.kld
```

`make-ref` prints the mean tail mass. **Read it**: on a 152k vocabulary with 128 ids kept it should be around 1e-5. If
it is above 0.01, the reference is not describing the model (wrong file, or a tiny vocabulary) and the KL will
understate. `make-ref` also prints the file's size (about 6 MB) and `info` prints its sha256; both go into the release
notes, because a KL without the reference it was measured against means nothing.

`ref.kld` is the same rows in the layout `maya-qwen4moe --kld` reads (the `_logits_` layout that llama.cpp's
`--kl-divergence-base` writes): `char[8] "_logits_"`, `i32 n_ctx, n_vocab, n_chunk`, the chunks' tokens, then per row a
float32 scale, a float32 min and one uint16 a vocabulary entry with `log p = min + scale * q`. It is about 1.8 GB for
this corpus (a 152k vocabulary). The rows it holds are quantised to 16 bits, a step of about 4e-4 nats a logit, which
is the noise the engine's own KL then carries; it averages out of a mean over 5,760 positions. The reference golden
is the exact copy: the report's reference side is never quantised.

## Step 4: score a quant

```bash
python tools/qwen4/golden.py run --engine ./maya-qwen4moe --model /models/qwen4-35b-a3b-UD-Q4_K_XL.gguf \
  --ref $OUT/ref.kld --out $OUT/cand.kld --engine-arg --cpu-threads --engine-arg 32

python tools/qwen4/golden.py score --golden $OUT/qwen4-golden-36.golden --cand-kld $OUT/cand.kld \
  --label UD-Q4_K_XL --report $OUT/UD-Q4_K_XL.json
```

`run` is `maya-qwen4moe --model ... --kld ref.kld --kld-save cand.kld` with the arguments you pass through
`--engine-arg` (one argument each: `--engine-arg --backend --engine-arg cuda` for a GPU run), prints the engine's own
summary line, and fails if the engine fails. `score` reads the run's `_logits_` file, and prints a table a prompt, then
the total. The report's fields that matter:

| field | meaning |
| --- | --- |
| `overall.top1` | the fraction of the 5,760 positions where the run's most likely token is the reference's |
| `overall.kl` | mean KL(reference || run) over those positions |
| `overall.kl_median`, `kl_p99`, `kl_max` | where the damage is; a good quant has a mean near zero, a median near zero and a p99 well under the mean's neighbourhood |
| `overall.tail_mass` | the reference's mean tail mass; 1e-5 on the real vocabulary, and the KL's own error bar |
| `candidate.sha256`, `reference.sha256` | the provenance to quote |
| `prompts`, `kinds` | the same numbers per prompt and per kind: a quant that breaks only on code or only on long prompts shows up here and nowhere else |

Publish `top1` as a percentage with two decimals and `kl` with five. Also publish the noise floor: score the
**reference GGUF itself** (`run` and `score` on the Q8_0 file, labelled `Q8_0 reference`) — that run measures our
engine against llama.cpp, and no quant can be closer to the reference than that.

## Step 5: clean up

`cand.kld` and `ref.kld` are about 1.8 GB each and are scratch: the JSON reports are the deliverable, plus the
`.golden` file and its sha256. Delete the `rows` directory (about 7 GB for 36 prompts of 322 positions of a 152k
vocabulary) once the reference exists, unless you plan to make a second reference at another `--top`.

## Rules the numbers obey

* **Every number comes from the same frozen ids.** A reference and a run of different `n_ctx`, vocabulary or chunk
  tokens are refused rather than scored (`score` compares the run's tokens with the ids stored in the reference, and
  `make-ref` and `make-kld` compare the oracle's `prompt_tokens` with the corpus); `--allow-subset` scores the
  positions both hold and must not be used for published numbers.
* **Teacher forcing only.** `--kld` feeds the reference's tokens in, so no sampling and no drafting is involved and
  the numbers do not depend on the run's own greedy path.
* **The run's rows are 16-bit.** `--kld-save` writes each row quantised over its own [min, max] (step about 4e-4
  nats), so a single position's top-1 can be lost where the reference's top two tokens are closer than that step.
  That is a property of the transport, not of the quant: at near-ties report the tie rather than the loss, and never
  compare two quants' top-1 at a difference smaller than the number of positions where the reference's margin is
  under 4e-4.
* **Compare only identical corpora.** A number from another prompt set, another `n_ctx` or another `--top` is a
  different measurement.
* **The engine's own summary is a cross-check, not the number.** `maya-qwen4moe --kld` prints its own mean, median,
  p99, max KL and top-1 from the quantised reference against its double-precision rows. The two agree to about 1e-3
  on the mean; the report from `golden.py` is the one to publish, because it is computed against the exact reference.
