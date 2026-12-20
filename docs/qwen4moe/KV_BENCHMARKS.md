# Qwen4-35B-A3B GPU cache measurements

On one RTX 3090, Q8 was fastest. For 768 generated tokens, KVarN4 used 5 MiB less cache
than Q4_0 and decoded 4.2% slower. KVarN6/4 saved 37 MiB against Q8/Q4_0 and decoded
4.0% slower. Both comparisons use a configured FP16 tail of 128. The divergence results
below give no evidence of a consistent quality advantage.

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
Its MTP cache uses Q4_0 for KVarN4 and Q8 for KVarN6/4. The pairs compare similar storage
budgets with different effective precision windows and byte counts. Only these two
KVarN configurations were measured here.

## Prompt processing and generation

Run four rounds, reversing the order Q4_0, KVarN4, Q8/Q4_0, KVarN6/4, Q8 on alternate
rounds. Start a fresh process per format per round. Send `GEN N spec=2 temperature=0 IDS`
with comma-separated token IDs. Warm up with the last 512 tokens of chunk four and
32 generated tokens. In round `i` (0–3), take 16,384 tokens starting at `i * 16384` in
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
| Q4_0 | 0.01385150 | 0.129840–0.153279 |
| KVarN4 | 0.01387275 | 0.126828–0.154773 |
| Q8/Q4_0 | 0.01148800 | 0.109546–0.129616 |
| KVarN6/4 | 0.01153075 | 0.107763–0.134951 |

Means average the four reported chunk means. Both KVarN means were slightly higher
than their respective controls. These are distribution comparisons on one corpus.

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
