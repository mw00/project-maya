<!-- Spec: docs/maya-core/spec/contract-gates.md -->
# Qwen4-35B-A3B GPU cache measurements

On one RTX 3090, Q8 was fastest. For 768 generated tokens, KVarN4 used 5 MiB less cache
than Q4_0 and decoded 4.2% slower. KVarN6/4 saved 37 MiB against Q8/Q4_0 and decoded
4.0% slower. Both comparisons use a configured FP16 tail of 128. In a follow-up at
that tail, KVarN7/5 reduced mean KL divergence from FP16 by 21.2% against Q8/Q4_0
at 10 MiB less cache offline (64K). With MTP at 32K it used 3 MiB more and decoded
5.6% slower for 768 tokens.

## Setup

Windows, CUDA, GeForce RTX 3090 (24 GiB, SM 86), driver 616.56, 16 CPU threads,
`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` with both shards present.
The candidate was built from the integrated sources corresponding to `d0d2e78a`
(Maya 1.2.32 merge). The pre-commit executable reports `b1b5567c-dirty`
(SHA-256 `c46248c7fec12f61aaf89f1106d9d064b9d80fcc8a16ef5497e62110f554ae4a`).
The upstream control was `83f43b71`. All format comparisons use the candidate.

Tokenize WikiText-2 raw `wiki.test.raw` as UTF-8 with Maya's `Qwen4Tokenizer.from_gguf`,
`parse_special=False, add_special=False`. Take the first four consecutive 65,536-token
chunks. Use the following engine settings, replacing the final cache options per row.

```sh
maya-qwen4moe --model MODEL.gguf --backend cuda --gpus 0 --reserve-gb 0.5 --prefill 2048 \
  --max-context 32768 --serve --drafting mtp --kv kvarn6 --v kvarn4 --kv-tail 128
```

| Label | Cache options | 32K pages | 32K total | 64K pages | 64K total |
| --- | --- | ---: | ---: | ---: | ---: |
| Q8 | `--kv q8` | 385.69 | 432.44 | 701.25 | 786.25 |
| Q4_0 | `--kv q4_0 --kv-tail 128` | 209.69 | 344.44 | 381.25 | 546.25 |
| KVarN4 | `--kv kvarn4 --kv-tail 128` | 204.69 | 339.44 | 371.25 | 536.25 |
| Q8/Q4_0 | `--kv k8v4 --kv-tail 128` | 297.69 | 432.44 | 541.25 | 706.25 |
| KVarN6/4 | `--kv kvarn6 --v kvarn4 --kv-tail 128` | 260.69 | 395.44 | 451.25 | 616.25 |
| FP16 | `--kv f16` | 726.00 | 814.00 | 1320.00 | 1480.00 |

These are calculated MiB for one slot without streaming, with MTP at 32K and without
it at 64K. Pages already include pooled index keys (11.69 / 21.25 MiB for quantized
formats, 22 / 40 for FP16). Totals add raw index keys (46.75 / 85 MiB, or 88 / 160
for FP16) and, where enabled, a 4,096-cell FP16 ring (88 / 80 MiB). The ring accommodates
batched appends. Recurrent state, metadata, snapshots, scratch and weights are excluded.

KVarN uses 16 fitting passes and retains the open group in addition to the configured tail.
Its MTP cache uses Q4_0 for KVarN4 and Q8 for KVarN6/4 and KVarN7/5. The pairs compare
similar storage budgets with different effective precision windows and byte counts.

## Prompt processing and generation

Run four rounds, reversing the order Q4_0, KVarN4, Q8/Q4_0, KVarN6/4, Q8 on alternate
rounds. Start a fresh process per format per round. Send `GEN N spec=2 temperature=0 IDS`
with comma-separated token IDs. Warm up with the last 512 tokens of chunk four and
32 generated tokens. In round `i` (0-3), take 16,384 tokens starting at `i * 16384` in
chunk one. Use the first half for N=128 and the second for N=768. Each prompt has
8,192 fresh tokens. Compare formats within each length since the prompts differ.

PP and TG are total prompt and generated tokens divided by their respective summed
engine times (tokens/s). MTP shows drafts kept/offered across all four rounds.

| Cache | PP, 128 | TG, 128 | MTP, 128 | PP, 768 | TG, 768 | MTP, 768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8 | 4485.82 | 163.65 | 206/219 (94.06%) | 4504.87 | 173.75 | 1394/1431 (97.41%) |
| Q4_0 | 4327.41 | 147.93 | 194/211 (91.94%) | 4387.85 | 154.77 | 1322/1419 (93.16%) |
| KVarN4 | 4416.23 | 138.04 | 193/218 (88.53%) | 4435.42 | 148.24 | 1374/1445 (95.09%) |
| Q8/Q4_0 | 4431.04 | 146.81 | 195/212 (91.98%) | 4452.66 | 154.31 | 1332/1395 (95.48%) |
| KVarN6/4 | 4416.11 | 138.74 | 192/212 (90.57%) | 4436.68 | 148.09 | 1403/1449 (96.83%) |

## Divergence from FP16 KV

Keep the same GGUF weights and common CUDA options through `--prefill 2048`.
For each chunk write a little-endian `<8siii65536i` file containing `_tokens_`, 65536,
248320, 1 and the token IDs. Run offline with `--max-context 65536 --kv f16
--kld-tokens ids.bin --kld-save ref.kld`, then `--max-context 65536 --kld ref.kld`
with each listed quantized pair and tail. Each reference covers 32,767 positions
(131,068 total). The last column spans four separate p99 values.

| Cache | Mean KL divergence | Per-chunk p99 range |
| --- | ---: | ---: |
| Q4_0 | 0.01385150 | 0.129840-0.153279 |
| KVarN4 | 0.01387275 | 0.126828-0.154773 |
| Q8/Q4_0 | 0.01148800 | 0.109546-0.129616 |
| KVarN6/4 | 0.01153075 | 0.107763-0.134951 |

Means average the four reported chunk means. Both KVarN means were slightly higher
than their respective controls. These are distribution comparisons on one corpus.

## Follow-up comparisons

Use the same executable, inputs, FP16 references and measurement procedures above.
Compare cache sizes at the context and MTP setting of each test. For speed, compare
aggregate PP and TG separately at each output length against the paired control
with the same configured tail. The target is at least 90% of control throughput.
The original KVarN4 and KVarN6/4 rows both met it, with slightly higher mean KL.

### Longer FP16 tail

Repeat the four-chunk divergence test with `--kv-tail 1792`. At a maximum append
of 2,048 tokens, both tails fit the same 4,096-cell ring. The calculated byte
counts were unchanged for each format at 32K with MTP, 64K without MTP and 512K
with 32K resident tokens with or without MTP.

| Cache | 64K MiB | Mean KL, tail 128 | Mean KL, tail 1792 | Change | Per-chunk p99 range, tail 1792 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_0 | 546.25 | 0.01385150 | 0.01120050 | −19.1% | 0.110586-0.119244 |
| KVarN4 | 536.25 | 0.01387275 | 0.01129450 | −18.6% | 0.109330-0.122654 |
| Q8/Q4_0 | 706.25 | 0.01148800 | 0.01012875 | −11.8% | 0.098695-0.118577 |
| KVarN6/4 | 616.25 | 0.01153075 | 0.00992575 | −13.9% | 0.098434-0.113762 |

At tail 1792, KVarN6/4 used 90 MiB less than Q8/Q4_0 and reduced mean KL by 2.0%,
with a lower mean in all four chunks. Its p99 was higher in one chunk. KVarN4 saved
10 MiB against Q4_0 at 0.8% higher mean KL. The tail change itself had a larger
effect on mean KL than either format substitution at this tail.

### KVarN7/5 at tail 128

Run `--kv kvarn7 --v kvarn5 --kv-tail 128` against a fresh Q8/Q4_0 control.
Across 131,068 positions, KVarN7/5 had lower means and p99s in every chunk,
but higher maxima in all four. The 21.2% reduction in mean KL at slightly lower
64K memory does not imply smaller worst-case errors or better downstream accuracy.

| Cache | 64K MiB | Mean KL | Per-chunk p99 range | Largest KL |
| --- | ---: | ---: | ---: | ---: |
| Q8/Q4_0 | 706.25 | 0.01148800 | 0.109546-0.129616 | 3.152929 |
| KVarN7/5 | 696.25 | 0.00905050 | 0.088264-0.106948 | 3.413470 |

The memory comparison changes with MTP because the draft uses Q8 for both keys
and values for KVarN7/5, versus Q8/Q4_0 for the control. At 32K, pages increased
from 297.69 to 300.69 MiB. At 512K with 32K resident tokens, calculated totals
including the resident cache went from 5356.25 to 5346.72 MiB without MTP and
from 5891.88 to 6018.35 MiB with MTP. These totals include backing pages and
are not measurements of GPU usage or throughput at 512K.

### Paired speed runs at 32K with MTP

Repeat the four rounds for each pair, starting with Q8/Q4_0 and reversing order
on alternate rounds. The tail 1792 speed run covered only Q8/Q4_0 and KVarN6/4.

| Tail | Cache | MiB | PP, 128 | TG, 128 | MTP, 128 | PP, 768 | TG, 768 | MTP, 768 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | Q8/Q4_0 | 432.44 | 4432.96 | 143.78 | 195/212 (91.98%) | 4449.09 | 152.66 | 1332/1395 (95.48%) |
| 128 | KVarN7/5 | 435.44 | 4407.50 | 134.52 | 199/221 (90.05%) | 4423.80 | 144.13 | 1371/1443 (95.01%) |
| 1792 | Q8/Q4_0 | 432.44 | 4416.95 | 146.13 | 194/222 (87.39%) | 4430.44 | 152.05 | 1286/1362 (94.42%) |
| 1792 | KVarN6/4 | 395.44 | 4396.21 | 136.33 | 193/219 (88.13%) | 4409.46 | 147.54 | 1340/1405 (95.37%) |

Both pairs met the 10% target in aggregate. PP was within 1% at both lengths.
For 128 and 768 tokens respectively, TG fell 6.4% and 5.6% for KVarN7/5,
and 6.7% and 3.0% for KVarN6/4. Across four rounds and two lengths, TG fell
below 90% of control in 2 of 8 comparisons for KVarN7/5 and 1 of 8 for KVarN6/4.
Only KVarN6/4 at tail 1792 combined lower mean KL with smaller calculated caches
in both tested speed and divergence configurations among these two pairs.

## Separate integration checks

- **Maya benchmark.** `maya.py --config maya-qwen4.json --bench --compare UPSTREAM
  --bench-rounds 2 --bench-wait 1`, Q8, 32K, MTP. Greedy tokens matched across builds
  and rounds. Upstream → candidate medians in tokens/s were 4615 → 4590 (2K PP),
  4478 → 4474 (8K PP) and 183.3 → 180.0 (six 256-token answers, −1.8%).
  Both accepted 76% of drafts. This checks the existing Q8 path only.
- **Agent workload.** Two repetitions each of upstream Q8, candidate Q8 and candidate
  KVarN6/4 with MTP, `--parallel 2 --max-context 12288`. Use `tools/agent_bench.py run`
  with `--seed 13538 --clients 2 --duration 18 --sys-tokens 512 --checks-per-hour 0
  --burst-clients 0 --warmup 0 --poll 2 --timeout 45 --drain 45 --ban 248044,248046`.
  Each run completed two requests with zero errors and 12.89 output tokens/s.
  This short workload cannot establish sustained throughput or latency percentiles.
- **Two RTX 3090s.** With KVarN6/4, `--gpus 0,1 --max-context 16384 --repeatable
  --drafting mtp+lookup --spec-min-p 0`, two parallel slots matched serial greedy
  output for both 16-token answers (4,352- and 504-token prompts), with and without
  `--kv-resident 4096`. A separate Nsight Systems run with two 32-token prompts
  recorded 217.62 ms of simultaneous kernel activity between the fourth and last
  logits transfers to the host (633.81 and 475.69 ms active on the two GPUs).
  Nsight dropped six incomplete CUPTI events. This shows overlap in the captured
  interval only and does not establish a speedup.
