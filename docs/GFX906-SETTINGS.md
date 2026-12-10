# gfx906 / MI50 settings ledger

Every switch this fork sets for AMD MI50, with the number it was measured at and the work item that
measured it — **including the ones that were measured and rejected**, because those are what stops the
next person from trying them again.

Rule behind the whole file (02.12.): *a gain that is proven at the pillar becomes the default, not an
opt-in.* So this is not a menu — it is `start-maya.sh`, and the script carries the same value and the
same number in a comment next to each line.

**How a number is read.** `AR` = the autoregressive anchor: no drafter, one prompt, 200 new tokens,
`temperature=0`, four runs discarded, six measured, the figure taken from the engine's own
`predicted_per_token_ms` and never from wall clock or tokens/s. The AR anchor reproduces to **0.08 %**
run to run. `production` = the same request with the DFlash2 drafter — that path is **not**
deterministic (80 identical requests produced 62 different answers, 17.28 % spread across the answer
texts), so a production A/B is only valid when both arms produced the same `text_md5`. A SYNTH number
is a microbench and never a decision.

---

## 1. What `start-maya.sh` sets, and what it bought

| Setting | Value | Measured | Gate | Work item |
|---|---|---|---|---|
| `GPU` | `[0, 1, 2]` | three cards, layer split 15/15/15 (see `SPLIT`) | — | A435 |
| `SPLIT` | `15,30` → 15/15/15 | five placements measured; every shift away from 15/15/15 costs AR **+0.085…+0.413 %** and prefill +0.70/+1.33 % — the wall just moves to the next card | AR | A435, A114 |
| `CTX` / `KV` | 262144 / `int8` | capacity, not a speed lever on this box | — | start value |
| `PREFILL` | `2048` (not 4096) | equal-length chunks fill the three-stage pipeline: prefill 8,218 tok 31.05 → **29.46 s (−5.1 %)**, 32,818 tok 108.29 → **97.69 s (−9.8 %)**, 12,933 tok −10.9 %; AR decode unchanged (32.562 → 32.374 ms) | AR, prefill wall | A108 |
| `MAYA_GLM_PREFILL_MIN_CHUNKS` | `4,1024` | between 3k and 6k prompt tokens the planner splits into 4 × 1088 instead of 3 × 1408: 4k 18.03 → **17.63 s (−2.3 %)**, 3k **−4.7 %**, 5k **−3.3 %**; outside 3k…6k a no-op | mean KL **3.4e-3** (gate 2e-2), top-1 98.44 % | A324 |
| `MAYA_RAMDISK` | `1` | pack from the RAM disk instead of NVMe: load 85.8 → **33.4 s**, AR unchanged (32.27 ms) | AR | A115 |
| `MAYA_GLM_RAM_GB` | `25` | pins the host-RAM tier: deterministic over 3/3 starts, full slot coverage (13,265). Without it the tier wanders by ×1.7 and the engine starts reading from disk | 3/3 starts | A063 |
| `MAYA_GLM_CPU_SHARED` | `1` | one shared CPU pool instead of two: 0.511 → **0.287 ms/expert**, 49.06 → **36.57 ms/token (−25.5 %)** | not measured (time only) | d177 |
| `MAYA_GLM_CPU_LANE` | `16` | 14 threads +30.0 %, 18 +1.7 %, 20 +3.3 %; re-measured 8 = +0.35 %, 32 = +0.17 % (both worse or noise) | AR, 6 rounds × 6 arms | d187, A229 |
| `MAYA_GLM_DEFER_CPU` | `2` | the CPU lane runs in the shadow of the attention: 35.21/34.89 → **33.54 ms (−4.7 %)**; 0 costs +1.05 %, 1 costs +2.03 % (6/6 rounds each) | KL 2.99e-4 (floor 2.05e-4) | d183, A229 |
| `MAYA_GLM_CPU_CONCURRENT` | `1` | 0 measured at −0.02 % = inside the noise, so the engine default stays | AR | A229 |
| `MAYA_GLM_HEADWISE_P2` | `1` | 32.660 against 33.433 ms = **−2.31 % AR** | bit-exact | A060 |
| `MAYA_GLM_KDA_PREP_A` | `1` | 33.036 ms = **−1.19 % AR**; both together 32.184 ms = −3.73 % | bit-exact | A060 |
| `MAYA_GLD_MV_LDS_ACT` | `1` | Q6_K GEMV with the activation in LDS (variant C): −37 % per kernel; **missing from the start chain once cost +11.9 % decode** | bit-exact | d208/d212, d223 |
| `MAYA_GLMD_PF_ATTN`, `PF_PV` | `fdot2` | −18 % attention each against the f32 path (prefill) | — | d186/d189 |
| `MAYA_GLM_TP_HEAD` | `1` | output head (Q6_K, 520 MB) split over the cards: **835.0 → 353.9 µs** per token (−57.6 %) in the engine; pillar probe is inside the fetch noise. Only active on the tensor-parallel path | text bit-exact | A340 |
| `MAYA_GLM_GU_SPLIT` | `1` | `moe_gate_up` without the dead `ei == k` branch: 128 VGPR / 44 B priv / 13 spills → 61 / 0 / 0, two blocks per CU; **27.920 → 27.056 ms/token (−3.10 %)**, 10/10 | bit-exact | A322 |
| `MAYA_GLM_MV_ROWS_FORM` | `1` | two rows per warp in the four-column draft GEMV (`<T,4,2>`): draft 7.317 → **6.443 ms/round (−11.9 %)**, token −1.13 ms (−1.5 %), acceptance unchanged; 118/127 → 83/84 VGPR | text 18/18 byte-identical | A565 |
| `SPEC` | `4` | draft window of four tokens | see below | A386, A359 |
| `SPEC_MIN_P` | `0.5` | with `SPEC=4` and `DFLASH_MIN=1`: **19.73 against 20.18 ms/token (−2.24 %)**, second run −2.10 %, 6/6 interleaved rounds, same text hash. 0.75 **without** a window cap was measured earlier as the better value because there the drafter drafted the whole block and the cut threw it away | production, same `text_md5` | A386, A226 |
| `MAYA_GLM_DFLASH_MIN` | `1` | the cut trims only the tail, never the head: at least one draft is kept, so no round pays 13.3 ms of draft for nothing (32 % of the rounds did) | text bit-exact | A386, A517 |
| `DFLASH` | the model's draft block, on | **19.72 ms/token = 50.7 tok/s** on the production path against 32.2 ms/token AR | production | A387 |
| `EXPERT_PROFILE` | empty by default | a route profile from real traffic: AR 31.749 → **31.547 ms (−0.64 %)**, VRAM hit 98.04 → 98.37 %, load 27.4 → 26.6 s. The file is machine-specific — build it yourself with `tools/make_profile.py --glm --reorder` | AR, 3 rounds × 3 arms | A107 |

The AR anchor is one command away, by design: `DFLASH= ./start-maya.sh` starts without the drafter and
without MTP. It is the reproducible reference (0.08 %) and the arm every kernel change is judged at.

### Why `SPEC_MIN_P` is 0.5 and not 0.75

`SPEC=4` caps the window at four tokens, so `p_min`/`p_cum` are out of work and the whole block is
paid. `MAYA_GLM_DFLASH_T` (the fixed-window switch) stays **empty** on purpose: it owns the window and
makes `SPEC_MIN_P` ineffective, and `T=2` is worse than the cut (23.1 against 21.7 ms). The measured
window curve is flat from T=3 to T=6 (40.6 → 41.6 ms, +0.02 rows per row) while the draft grows
8.4 → 13.7 ms (+1.8 ms per draft) and tokens/round saturate at 2.3–2.5. Never pin below 3 (A359).

---

## 2. Measured and rejected — do not set these

| Setting / idea | Measured | Why it stays off | Work item |
|---|---|---|---|
| `MAYA_GLM_MLA_DOT2` | KL **3.8e-2** (gate 2e-2) | the dot2 form of the MLA path is not accurate enough here | A050/A055 |
| Batched (non-pipelined) verify window, whole `WIN_*` family | **+72.0 %** (39.877 against 23.181 ms/token, 2 rounds, 8 starts) | pipelined is the measured optimum; `WIN_STAGGER/WIN_ONCE/WIN_BATCH/WIN_ALLCPU/WIN_CPU/WIN_THREADS` hang off the batched window and are dead with it | A136 |
| `PROMOTE_SWAP=1 PROMOTE=64` | **+2.66 %** (28.592 → 29.243 ms), 6 starts per arm | it drives both budgets, so the extra went into refills (7.16 → 7.83 fetches/token); the demotion swap it targets never runs (bg_down = 0 in 6/6 starts) | A274 |
| `PROMOTE_FILL=96` | **−4.55 %** (−1.36 ms/token) | the whole win is the fetch counter (8.55 → 7.14) and the placement that comes with it: KL 3.1e-1 (gate 2e-2). Time gain real, quality gate failed | A272 |
| `MAYA_GLM_RAM_RESIDENT=1` | bit-identical (md5 9809bf89 both), 36.79 against 37.10 ms | inside the block spread and +672 pinned slots per card for nothing | A311 |
| Asymmetric split (13/16/16, 11/17/17, 17/17/11, …) | +1.00 / +2.50 / +3.49 / +2.55 %; one arm −0.177 % under one tier and +0.90 % under the other | every shift lowers the VRAM slot count and raises fetches/token, 5–7× larger than the PCIe difference per fetch | A114 |
| `MAYA_GLM_WIN_DSA_PREP_BATCH`, `WIN_DSA_SELALL_WIN` | **−0.16 %** with a 7.5 % order effect | 270 launches fewer per window buy nothing: the window hangs on mv/waits, not on submission | A455 |
| `MAYA_GLM_PREFILL_MIN_CHUNKS` for prompts < 3k | +0.1 … +9.3 % | below 3k tokens the floor is ≥ the plan, so the switch cannot act (443 tokens are indivisible at a 256-token floor) | A297 |
| `MAYA_IQ_MV_NS` (ds4 engine) | +0.39 / +0.14 % at the pillar; the kernel default was switched off again | `ds4_iq.cu` is not linked into the GLM engine `maya` (which runs `glmf::mv_kernel_t`) — a −20.6 % kernel in the wrong engine | A424 |
| `MAYA_GLM_MV_ROWS_FORM=2` | the measured loser of A565 | it builds a form table at runtime; the flat form (`1`) is what bought the 1.5 % | A565 |
| Fusing the draft path's launches | launches 100 → 54 per round, draft **−2.71 %**, pillar +1.28 % (wrong sign) | the draft path is not launch bound — 50 launches are 0.33 ms of 13.1 ms | A139 |
| More rows per block in the down kernel (`NR=2`) | 118.94 → 122.30/123.49 µs (−3.2/−3.6 %) | buys a 4th wave (77 → 64 VGPR), pays +33 % instructions per row | A317 |
| LDS staging of the weights; 16-byte aligned loads; several blocks in flight | each slower, measured, reverted | the quantised matvec here is issue/latency-bound, not load-width-bound | cheat sheet |
| EXL3 weights on gfx906 | ns/weight **2.50** against the 0.63 gate; −7.4 % on the dot product | not competitive on this card, and the quality at equal bit rate is the same (KL 0.0323 IQ4_K_M against 0.0807 EXL3, top-1 89.2 % against 83.1 %) — the bit-rate advantage disappears | A217, A215, A216 |

### Not a switch — source changes that are in the binary

Some of the gains on this card are not environment variables and cannot be turned on from the start
script. They are listed so nobody looks for a flag:

- `router_shexp_mv` fusion (A171): one grid instead of two, AR 32.165 → 31.666 ms (−1.55 %), bit-exact.
- `hc3` Sinkhorn with DPP/ds-swizzle (A167): hc_attn −6.1 %, hc_ffn −6.7 %, AR −0.686 %, bit-exact.
- `moe_wait` + `moe_fetch` as one launch (A160): −0.074 %, bit-exact.
- One dispatch per TP collective (A333): TP3 AR −0.59 %, bit-exact.
- Refill off under tensor parallel (A369): TP3 AR 26.873 → 21.667 ms (−19.4 %), logits bit-identical.
  It is a source default (`bg_n = tp_on() ? 0 : 8`), not an env value, because the same switch costs
  **+9.7 %** on the layer-split path.

---

## 3. Candidates that are NOT in the start script

Measured in a microbench or in one arm only, not yet at the pillar — they must not become a default:

| Candidate | Status | Work item |
|---|---|---|
| Prefill MMQ A2 | −23 % waits, bit-exact in SYNTH; waits for the engine A/B | A086 |
| `MLA-block` rewritten (144.5 → 59.7 µs per layer) | 2.4× in the kernel, **0.0 % end to end**: that phase window is host-timed and the GPU idles > 2 ms per token there | A128/A206 |
| `WIN_COMMIT_WAIT`, `WIN_LANES` | not part of the batched window, still open | A136 |
| `MALLOC_ARENA_MAX=2` | +6.5 % in a foreign measurement, not reproduced here | A106 |
| `mv_kernel_t` with `MAYA_IQ_MV_NS` semantics | the −20.6 % kernel in the *right* engine; unmeasured | A452 |

---

## 4. Reproducing the two anchors

```sh
# AR anchor - no drafter, no MTP. 32.2 ms/token, spread 0.08 %.
DFLASH= MAYA_GLM_NO_MTP=1 ./start-maya.sh

# production anchor - DFlash2 drafter. 19.72 ms/token = 50.7 tok/s on 200 tokens of prose.
./start-maya.sh
```

Both are read from the engine's own timing (`predicted_ms / predicted_n`), one request at a time,
200 new tokens, `temperature=0`, four requests discarded first. Do not compare across layouts: the
tensor-parallel path (all cards hold all 45 layers) and the layer-split path (15 layers per card) are
different machines for this purpose, and a number without its layout is not a number.

### Re-measured after this file was written (2026-12-10)

The start script above was measured against both anchors on the same box, same binary (md5 `e2e04039`),
layer split 15/30/45, engine started by *this* script alone - the config it generates is argument-for-
argument identical to the one the box was running before, and the process environment differs only by
switches that were already part of the production set (gate `GUELTIG`, all defaults present):

| Arm | six measurements (ms/token) | median | rate | span |
|---|---|---|---|---|
| AR (`DFLASH= MAYA_GLM_NO_MTP=1`) | 29.4575 · 29.4545 · 29.432 · 29.4605 · 29.4815 · 29.459 | **29.458** | 33.9 tok/s | 0.17 % |
| production (DFlash2) | 20.193 · 18.886 · 20.047 · 19.089 · 19.163 · 19.955 | **19.559** | 51.1 tok/s | 6.68 % (text trajectory, not the clock) |

The AR spread is the 0.08 % reference class; the production spread is the answer-text trajectory this
build has at `temperature=0` (six requests, six different answer texts), which is why the production
number is a median over six and never a single run.

