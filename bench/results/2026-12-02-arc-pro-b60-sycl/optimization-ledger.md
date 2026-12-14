# The optimization ledger: every attempt, its measurement, its decision

The SYCL port of Project Maya's engine for the Intel Arc Pro B60, from Maya's tree (1d0f8c59) to main at 5ca032d3, the
engine's last change: 55 commits, the documentation of it in one more. This ledger lists what was tried for speed or for steadiness, what each measured before and
after, the check that ran with it, and whether it was kept. The rows measured on the landed tree itself follow at the
end, as the day's queue produces them.

The standard for a kept change is a win beyond run-to-run noise over at least three interleaved runs. For a change
made for steadiness the measure is a count over starts (a stall in so many of so many), which is what a stall is.

The machine: 2 x Intel Arc Pro B60 24 GB (one on PCIe 3.0 x4, one on x8), 1 x Xeon E5-2680 v4 (14 cores), 62 GB of RAM;
oneAPI 2026.2 (DPC++ 2026.2.1), compute runtime 26.40.40196, Arch Linux, kernel 7.3.6. The model in every row unless
said otherwise: GLM-5.3-Flash Maya-XS, `maya.py --bench` (three greedy 256-token answers, prompts of 2K and 8K tokens).

## Kept

### 1. The batched prompt path: the prompt's expert products on the card's matrix units

Commits a744916c, 327ac798, 8441f720, b5f8b3cb, 337f35bf (2026-11-30 to 12-01).

- The change: the port had none of llama.cpp's MMQ prompt kernels, so `--prefill auto` came to nothing and every
  prompt was read token by token. `sycl/native/mmq.cpp` is the SYCL twin of Maya's `maya_mmq` for the packs' types
  (IQ1_S and IQ2_XXS first, then IQ2_S and IQ3_XXS: two GLM layers were missing), on the matrix units (MulMatXmx), with
  the prompt attention's two strided products made one GEMM a head (oneMKL refuses the interleaved strides), and the
  INT8 latent's scale taken after the bias (the batched prompt had attended to numbers near 1151).
- The product itself (a744916c): the GLM gate/up shape of 8 experts of 256 rows, 16.5 ms on the matrix units against
  29 ms for the SIMD twin left rolled - 2,078 GMAC/s against 350.
- The prompt, one B60 on PCIe x4, the bench tool's own rows:

  | run | tree | prompt 2K (tokens/s) | prompt 8K (tokens/s) | decode (tokens/s) |
  |---|---|---|---|---|
  | token by token, 2026-12-02 06:17 | aa193dba | 8 (7 to 9) | 10 (10 to 10) | 6.1 (6.0 to 6.9) |
  | in batches, 2026-12-02 05:15 | aa193dba | 52 (49 to 54) | 87 (82 to 87) | 5.9 (5.2 to 6.7) |
  | in batches, 2026-12-01 13:18 (an earlier tree, b5f8b3cb; a 16 GB tier) | b5f8b3cb | 53 (50 to 53) | 89 (84 to 91) | 2.6 (2.5 to 3.1) |

  The 8K rate of 87 tokens/s is the figure the README's method measures. The decode is the same with either path
  (5.9 against 6.1, inside their spreads).
- Interleaved runs on the landed engine: the pair of 2026-12-02 above is one. Two more pairs on main's own build are
  the last step of the day's queue (a token-by-token bench takes an hour: three 8K prompts at ten tokens a second);
  they are appended below when measured.
- The regression check: `mmq_parity` passes just in time and ahead of time on the B60 (192 products of both kinds on
  the GLM and the DeepSeek shapes against the host with Maya's screen: worst relative L2 0.0114; 270 same-bits
  checks between the two products). The known-answer patterns beside the token-by-token path of the same build: the
  rule held in three of six runs and not in three, each time on a pattern whose first token this model holds weakly
  (the batched-path goal's record, C004). The teacher-forced agreement between the two paths: the day's queue
  (appended below).
- Decision: kept. It is the port's largest change of speed: 6.5 times at 2K, 8.7 times at 8K.

### 2. The decode layers launch directly (the graphs off)

Commit cc8d3b62 (2026-12-01).

- The change: the port had taken Maya's CUDA default for `MAYA_GLM_KDA_GRAPH` (a decode layer replays as a captured
  graph). After a prompt read in batches the decode stood. The default is now off on the port, as on Maya's HIP build.
- Measured on one B60 (tree 80ff5698), the same 8,662-token prompt and three answer tokens:

  | setting | a token |
  |---|---|
  | graphs on (the default until then) | 16.4 s |
  | the recurrent layers' graphs alone | 50.5 s |
  | every graph off | 126.77 ms |

  The cause: a replayed layer is one card execution with the wait kernel inside it; the processor lane's page faults
  into the driver's execution lock each wait for the whole layer.
- Not interleaved: a stall against 127 ms needs no repeats to tell.
- The regression check: the rebuild said "glm KDA graphs: off, direct launches" and the known patterns held as before.
- Decision: kept (the graphs' default on the port is off).

### 3. The RAM tier's headroom, 16 GB

Commit 417575ad (2026-12-01).

- The change: the engine sizes its expert tier from the RAM available at its start less
  `MAYA_GLM_RAM_HEADROOM_GB` (6 GB by default). Maya's HIP setup writes 16; the SYCL setup wrote nothing.
- Measured on the setup's own configuration after a quiet start:

  | headroom | tier | the 8,662-token prompt | the answer |
  |---|---|---|---|
  | 6 GB | 50.20 GB | 182.7 s | 2 tokens in 621 s, cancelled |
  | 16 GB | 40.42 GB | 120.2 s | 190 ms a token |
  | 10 GB | 46.35 GB | 128.9 s | a stalled start |

  With the 50.2 GB tier the host took 3,918 major faults a second while the engine stood, and 3.3 GB were on swap.
- Not interleaved: one start each; the 6 GB start is a stall, not a rate.
- The regression check: the setup's own tests (tools/test_maya_sycl.py).
- Decision: kept as the SYCL setup's written value. Its price on this machine: 1,319 of the model's 12,096 experts
  stay on disk and cost a decode token a quarter of its time (row 16 measures the other side: with one card the setup
  writes 8 since d8cadd89).

### 4. The RAM tier's memory is held

Commit 225896fa (2026-12-01).

- The change: a host allocation of the runtime belongs to the `xe` driver's shrinker, which backs it up under
  reclaim; the tier is now the pages of a memory file held by the kernel's exporter and imported into the runtime.
- For steadiness: after the graphs were off, two of nine starts still stood at 3.7 to 8.5 s a token (the other seven
  at 176 to 237 ms), the tier's pages having been taken away while the engine ran.
- Measured: the processor alone 66 to 67 GB/s, 52 while the card reads, 65 to 67 after; the card 6.43 to 6.49 s an
  8 GB round against the object's 6.44 to 6.71. In the engine (an 8.7k-token prompt, the headroom 16 GB): the prompt
  115 to 122 s (72 to 75 tokens/s) and the decode 172 to 216 ms a token, as on the runtime's memory - no change of
  speed, by design. Under a provoker started as the prompt ended, in four runs: the engine made 800 tokens in 95.7 s
  (118.7 ms a token) with its held files at 40.18 GiB, none of them moved by a sample; no reset in the kernel's log.
- The regression check: tests/held_memory.cpp in the port's suite (label `sycl_glm`); the known patterns.
- Decision: kept. It is what makes a batched prompt survivable on this driver.

### 5. Two B60s by the layer split

Commit aa193dba (2026-12-02).

- The change: a stream of one card had waited for an event of another card's context, and the driver reset the
  second card's engine at the first hop of every two-card prompt. Every such wait now goes through
  `maya::gpuport::stream_wait_event`.
- Measured with the fixed engine (a 256-token prompt, 8 greedy tokens, the engine driven directly):

  | cards | with the drafter on, 89 % of the routed experts in VRAM (two cards) | token by token |
  |---|---|---|
  | two | 8.05 tokens/s | 12.62 tokens/s |
  | one | 5.51 tokens/s (the drafter off, the experts fetched from disk) | 7.49 tokens/s |

  The server: the batched path reads a 525-token prompt at 54.9 tokens/s and decodes at 12.0 tokens/s on two cards.
  The known patterns: 13 of 15 on two cards, as on one.
- Interleaved runs on main's own build: the day's queue (the rows "two B60s" and "the x8 card alone" below).
- The regression check: the agreement of the two-card run with the one-card run (G006 C001: the next token the same
  at 100 % of 599 positions); the known patterns under their rule.
- Decision: kept. Decode follows the card's residency: two cards hold 89 % of the routed experts in VRAM, where
  one card's VRAM hit rate is 47 to 59 % of the routes.

### 6. A polled read of host memory is fenced, and every wait is bounded

Commits e55a94fb, 4af1c98a, 646c9afe (2026-11-26 to 11-27).

- The change: a plain `volatile` load is not a reliable poll between work-groups on these cards (measured: a
  barrier's poll hung in 6 of 6 staggered runs on one card); the port's polls are atomic loads and every wait ends
  by a bound instead of spinning forever. The never-completing submission of the fast HC path was found (a
  co-residency the card does not provide) and the spins are bounded by reads.
- For steadiness: the first run of the real pack stood on its first token, and the bound ends every wait. It did
  not end every stall: starts still stood on 2026-11-27 (about a third of them that day), and the causes found since
  are rows 2 to 4.
- Decision: kept.

### 7. The setup leaves 2048 MiB free on each Intel card

Commits 2373bc51 (1536 MiB), a852f36b (2048 MiB) (2026-11-27 to 11-29).

- The change: with 1536 MiB the engine left 1.2 GiB free by its own report once loaded, 60 MiB under the GiB the plan
  promises; on `xe` an allocation past VRAM does not fail, the driver evicts and the card can wedge.
- Decision: kept, for steadiness. About 100 of roughly 2,950 expert slots fewer.

### 13. The FP16/BLAS prompt path by default

Commit 36cfd509 (2026-12-02).

- The change: Maya dequantizes to FP16, once, an expert that `MAYA_GLM_PREFILL_BLAS` rows of a chunk route to, and
  gives its two products to BLAS (oneMKL on this port); the lighter experts stay on MMQ. Maya's default is 128 rows
  on a device of compute capability 7.0 and MMQ only elsewhere, which is what the twin of the prompt path got for the
  B60. The rule `BLAS_DEFAULT` makes 128 rows the port's default when the setting is unset.
- Measured on the development build, one row each beside its row without:

  | | decode (tokens/s) | prompt 2K (tokens/s) | prompt 8K (tokens/s) |
  |---|---|---|---|
  | one B60 (PCIe x8), MMQ: `bench-single-x8-auto`, main a556715d | 6.7 (6.5 to 8.0) | 90 (85 to 90) | 120 (119 to 120) |
  | the same card, FP16/BLAS: `bench-single-x8-blas128` | 6.4 (6.0 to 7.4) | 94 (91 to 96) | 158 (151 to 160) |
  | one B60 (PCIe x4), MMQ: three rows on earlier trees | 5.9 to 6.1 | 50 to 53 | 79 to 87 |
  | the same card, FP16/BLAS: `bench-single-x4-blas128` | 5.5 (5.0 to 6.2) | 58 (52 to 59) | 110 (106 to 111) |
  | two B60s with an MI50 beside each, one chunk: MMQ (three runs) | 30.3 to 33.4 | 90 to 92 | 105 to 116 |
  | the same, FP16/BLAS: `bench-two-helper-dev-blas128` | 29.3 (28.7 to 30.7) | 97 (92 to 98) | 143 (141 to 144) |

  The prompt of 8K tokens reads 32 % faster on the x8 card and 26 to 39 % on the x4 card; with the helpers the x8
  card's part of such a prompt takes 21 s instead of 33, and the x4 card's part little less: its copies are the limit
  there. The decode is the same: each answer's token time is the MMQ rows' (162 to 201 ms against 143 to 191 on the x4
  card), the path's scratch costs 2 to 7 of about 2,860 expert slots in video memory and 81 in the RAM tier, and 1.7 GB
  of video memory stay free on one card.
- Correctness, teacher-forced on the x8 card with the processor lane off (G007 a1/blas-agreement, four prompts of 127
  positions): against the token-by-token path the FP16/BLAS path has the same next token as it on 75 to 92 % of the
  positions (mean KL 0.255) and the MMQ path on 76 to 93 % (0.213); the two beside each other 86.0 % (0.220); the
  token-by-token path beside itself, on a second run: 100 % (0). The loss on the true next token over the 508
  positions: the FP16/BLAS path 0.045 +- 0.036 nats above the MMQ path and 0.053 +- 0.052 above the token-by-token
  path, the MMQ path 0.007 +- 0.044 above it - spread over the positions, none hit by anything discrete
  (`blas-agreement/per-position.txt`). That is the distance of one prompt path from another on this model, whose
  latent states are requantized between layers; the path itself is Maya's function, line for line.
- The regression check: the known-answer patterns through the server with the path on - 13 of 15 with nothing lost
  on one B60 on PCIe x8 (`G006 a1/patterns-blas-single-x8`), 12 of 15 on two B60s with an MI50 beside each, losing
  `change-word-problem` (4.90 for 2.90) as the MMQ path did in its three runs there and nothing else
  (`G006 a1/patterns-blas-two-helper`).
- Interleaved runs on main's own build: three pairs on one B60 on PCIe x8 (the row "the x8 card" in the landed
  section), one pair on the x4 card, and with row 12 three pairs in each arrangement of two cards.
- Decision: kept as the port's default.

### 16. The RAM tier's headroom at 8 GB with one card

Commit d8cadd89 (2026-12-02).

- The change: the setup writes `MAYA_GLM_RAM_HEADROOM_GB=8` with one card - 16 before (row 3) - and 16 stays with
  two or more cards.
- Measured, three interleaved pairs on one B60 (the x4 card) with the bench method: the first pair on main
  a556715d (row 3's own rows), the second and the third on main 36cfd509's build with the two prompt settings off by
  their settings, so that the headroom is the one change against the first:

  | pair | 16 GB: decode, disk reads a token | 8 GB: decode, disk reads a token |
  |---|---|---|
  | 1 | 5.9 tokens/s, 9.4 | 8.3 tokens/s, 0.7 |
  | 2 | 5.5 tokens/s, 10.5 | 8.5 tokens/s, 0.3 to 0.8 |
  | 3 | 6.0 tokens/s, 6.8 to 10.3 | 8.2 tokens/s, 0.2 to 0.8 |

  Every run at 8 decoded faster than every run at 16: 8.2 to 8.5 against 5.5 to 6.0 tokens/s (the means 8.3 against
  5.8, 43 % more). The tier is 39.7 GB pinned at 16 (7,840 slots) and 47.9 GB at 8 (9,440: every expert the card
  lacks). The prompts are the same inside this card's spread (medians 50 to 60 tokens/s at 2K and 79 to 93 at 8K,
  either headroom). A start takes longer at 8: in the second pair the load 74 s against 63 and the warm-up 61 against
  42.
- The profile of a token at 8 (`G007 a1/profile-decode-hd8-fast-CUDA0.txt`, 80 tokens, 103.0 ms of stream time): the
  wait for the processor lane 47.9 ms (46.5 %), the fetch of the RAM tier's experts over the bus 12.8 ms (12.4 %
  - 43.0 ms at 16, where the disk tier's waits were part of it), the card's other layers 42.4 ms (the attention 7.3,
  the recurrent layers' two products 9.7, the experts' products on the card 9.7, the rest 15.7).
- What it costs, measured (`G007 a1/bench/headroom-memory-samples.txt`): with the 8 GB engine up, 6.1 to 7.8 GiB of RAM
  were available to the system (43 samples through the third pair's row, usually 7 to 7.8) and nothing was swapped
  in; 14.5 to 15.4 GiB at 16. A user who runs heavier programs beside the engine sets the setting higher; the row of
  the setting says so. Maya's own HIP setup writes 8 in one measured case of its own.
- The regression check: no stalled start and no thrash in the three starts at 8 (the 6 GB start of row 3 thrashed;
  one start at 10 GB stalled that day, before the fixes of rows 2 and 4). The known-answer patterns at the new
  default are in the final runs of the last goal.
- Decision: kept: the setup writes 8 with one card and 16 with more.

## Not kept, or kept as opt-in

### 8. The decode graphs as the port's default

The port's first default, taken from the CUDA build. Reverted by row 2: 16.4 s a token against 127 ms.

### 9. The engine's 6 GB headroom

Replaced by 16 GB (row 3) on this desktop: a stall against a rate.

### 10. An AMD card as the expert helper of one B60

Commits 54773fec, a556715d (2026-12-02).

- The change: the helper link (`MAYA_GLM_EXPERT_HELPER=link`) made to work beside a SYCL lead (the link's tier as
  held memory the helper program inherits).
- Measured on this PC (one B60 on PCIe x4, one MI50; the three settings the link takes here): the link works - the
  helper computes 392 experts a token in 23 ms, the processor lane idle - and the decode is slower: 1.8 tokens/s
  against 5.9 to 6.1 without the helper (60 to 93 disk reads and 190 to 410 ms of a token), because the tier that
  fits an MI50 (about 26 GiB of the 40 GB) leaves a quarter of the experts the B60 lacks on disk.
- The check beside it: the engine with the helper against the same engine without it, teacher-forced: mean KL 0.223
  (0.155 to 0.292 by prompt), the same next token at 83 to 91 % of the positions - the distance between two builds
  of the model, as the port is from Maya's HIP build. The known-pattern rule does not hold with the helper as
  written (10 of 15; three weakly-held first tokens). A helper program that ends is not started again by the
  engine; since the server's rule (row 11) the server ends that lead after the request in flight and starts it,
  with new helper programs, for the next one.
- Decision: not a speed-up on this PC; kept as opt-in and off by default, as in Maya's own builds.

### 11. Two B60s with an MI50 beside each

Commit c89add37 (2026-12-02).

- The change: Maya's loader stopped the helper link at a layer split ("GLM expert helper link: one trunk GPU only")
  and its helper program took its GPU from one setting that every started program inherits. Two rules of the port
  lift both on its twins: the loader lets a split through with the link, and the n-th link standing in the process
  hands its program MAYA_GLM_HELPER_DEVICE plus its number. serve/glm_link.py names the helper cards
  (HIP_VISIBLE_DEVICES in the lead's order, the configuration's helper GPU first) and says why when there are fewer
  AMD GPUs than trunk cards. The server ends a lead whose helper program ended, after the request in flight, and the
  next request starts it, with new helper programs (Maya's engine alone left every later request failing).
- Measured, three interleaved pairs in one session on the build that carries the two rules (a556715d plus them),
  maya.py --bench, the tool's own rows (G006 a1/bench/bench-two-{auto,helper}-dev-r{1,2,3}.txt):

  | | run 1 | run 2 | run 3 |
  |---|---|---|---|
  | two B60s: decode (tokens/s) | 15.6 | 15.4 | 17.0 |
  | with an MI50 beside each: decode | 30.3 | 33.4 | 31.3 |
  | two B60s: prompt 2K / 8K (tokens/s) | 79 / 110 | 81 / 105 | 80 / 109 |
  | with an MI50 beside each: prompt 2K / 8K | 90 / 105 | 91 / 109 | 92 / 116 |
  | a decode token | 65 ms (38 in the processor lane) | 64 ms (38) | 60 ms (38) |
  | with an MI50 beside each | 33 ms (0) | 31 ms (0) | 32 ms (0) |

  Decode doubles: every run with the helpers is above every run without (30.3 to 33.4 against 15.4 to 17.0). The
  processor lane's 38 ms of a 60 to 65 ms token are gone; the two helpers' calls cost 8 to 10 ms on top of what the
  cards do themselves. The 2K prompt gains a seventh (each run with the helpers above each run without: 90 to 92
  against 79 to 81); the 8K prompt is unchanged (105 to 116 against 105 to 110). No disk reads in any run.
- The check beside it: the known-pattern rule 12 of 15 in three of three runs (G006 a1/patterns-two-helper-dev,
  -r2, -r3): the three lost with one helper pass here, and change-word-problem is lost every time (4.90 for 2.90,
  an arithmetic word problem whose first token the model holds weakly here); the two the reference itself fails fail
  the same way. The server's start line says its answers can be worded slightly differently. The engine with the
  helpers against
  the same two cards without them, teacher-forced on four prompts of 127 positions with the processor lane off
  (G006 a1/two-helper-agreement/helper-agreement.json): a mean KL of 0.167 (0.116 to 0.267 by prompt), the same
  next token at 87.8 % of the positions, the loss on the true next token the same within its error on all four; the
  engine beside itself: 0 and 100 %. That is the distance of one helper, and of the port from the HIP build. The
  kill test under the server's rule, SIGKILL to a helper while it computed, through the server (G006
  a1/two-helper-kill-first-rule, -last-rule, one-helper-kill-rule): three runs - each helper of the two in turn, and
  the one helper of one B60; in every run the request of the kill failed with the helper's line, /health answered
  within a second, the next request was answered by the restarted engine in 79 to 87 s, none of the old processes
  was left, and the kernel's log had no reset.
- Decision: kept as opt-in and off by default, as the helper of one B60 is (its answers differ in the last bits). On
  this PC it is the arrangement to use for decode: 31 against 16 tokens/s.

### 12. A prompt on a layer split is cut into four chunks by default: kept for a day, reverted

Commit f0615686 (2026-12-02); reverted by 5ca032d3 (2026-12-03).

- The change: Maya's rule for a split (`MAYA_GLM_PREFILL_MIN_CHUNKS`, unset by default) cuts every prompt-path call
  into n chunks at least, so that the parts pipeline a read that would fit in one chunk. The port made 4 its default
  on a layer split (the rule `MIN_CHUNKS_DEFAULT` on the twin of the prompt path). On one card nothing changed: a
  prompt of 2K or of 8K tokens stays one chunk.
- What it gave with the experts of a prompt on MMQ, the state before row 13 (the development build, one row each
  setting beside the three rows without of the same session, G006 a1/trials):
- Measured on the development build, one row each setting beside the three rows without of the same session
  (G006 a1/trials; the rows without: `bench-two-auto-dev-r1` to `r3` and `bench-two-helper-dev-r1` to `r3`):

  | | decode (tokens/s) | prompt 2K (tokens/s) | prompt 8K (tokens/s) |
  |---|---|---|---|
  | two B60s, one chunk (three runs) | 15.4 to 17.0 | 79 to 81 | 105 to 110 |
  | two B60s, four chunks | 14.2 (14.2 to 15.9) | 82 (78 to 85) | 117 (112 to 118) |
  | two B60s with an MI50 beside each, one chunk (three runs) | 30.3 to 33.4 | 90 to 92 | 105 to 116 |
  | the same, two chunks | 32.9 (30.2 to 33.6) | 92 (91 to 95) | 126 (123 to 133) |
  | the same, four chunks | 33.1 (29.7 to 33.8) | 93 (90 to 94) | 134 (129 to 134) |

  With an MI50 beside each card the prompt of 8K tokens reads 16 to 28 % faster and the decode is the same; without a
  helper 6 to 11 % at 8K, and the decode of that one row at the low end of what two cards give from run to run (a
  token outside the processor lane swings 23 to 46 ms between runs there). A prompt of 2K tokens gains 1 to 4 %.

- What it gives beside row 13, on main's own build of d8cadd89 with the setting in the configuration (G006
  a1/bench: the series `bench-two-auto-ch-on-r*` against `bench-two-auto-ch-off-r*` and `bench-two-auto-on-r*`
  against `bench-two-auto-off-r*`, three interleaved pairs each, 2026-12-02 23:40 to 00:20 UTC; then the decision rows
  `bench-two-auto-c1-r*`, `bench-two-auto-c2-r*`, `bench-two-helper-c1-r1`, `bench-two-helper-c2-r1` of the seventh
  chain, 00:20 to 01:12 UTC, the runtime confined to four CPUs; then `bench-landed-two-auto-r1` and
  `bench-landed-two-helper-r1` on the engine relinked from 5ca032d3, 01:33 to 01:46 UTC, with no setting in the
  configuration):

  | BLAS on every row | runs | decode (tokens/s) | prompt 2K (tokens/s) | prompt 8K (tokens/s) |
  |---|---|---|---|---|
  | two B60s, one chunk | 6 | 14.6 to 16.0 | 85 to 87 | 127 to 137 |
  | two B60s, two chunks | 2 | 16.2 to 16.3 | 84 | 126 to 127 |
  | two B60s, four chunks | 6 | 14.0 to 16.5 | 81 to 86 | 119 to 124 |
  | two B60s with an MI50 beside each, one chunk | 2 | 32.1 to 33.5 | 98 | 141 to 147 |
  | the same, two chunks | 1 | 31.7 | 96 | 141 |
  | the same, four chunks | 3 | 32.0 to 32.7 | 93 to 94 | 135 to 137 |

  Beside BLAS four chunks cost 8 to 9 % of the prompt of 8K tokens on two B60s and 3 to 4 % with the helpers, and
  the decode is within its spread; two chunks give nothing over one. The reason: a chunk of 2048 rows sends fewer
  experts over the BLAS threshold of 128 rows and more through MMQ, and in the profile of an 8K prompt the x4 card's
  time in the experts' products grows from 30 s with one chunk to 41 s with four.
- The regression check: the fixups' tests pass with the rule and its test gone (`sycl/tools/fixups_test.py`, 125
  tests); the rows of the landed tree run on the engine relinked from 5ca032d3.
- Decision: reverted. The port keeps Maya's default, one chunk; row 13 is the port's one default of the prompt
  path, and the setting is the user's.

### 14. The prompt's processor lane off

`MAYA_GLM_PREFILL_CPU=0` on two B60s with an MI50 beside each, the prompt in one chunk (one row,
`G006 a1/trials/bench-two-helper-dev-cpu0`): decode 30.1 (27.7 to 30.2) tokens/s, the prompt 79 (79 to 87) at 2K and 101
(100 to 108) at 8K, against 90 to 92 and 105 to 116 with the lane on. The lane takes the RAM tier's light experts of a
layer while the cards copy the rest; off, the cards wait for every copy. Not kept; the row of the setting in
SETTINGS.md keeps Maya's default.

### 15. The attention's sub-batch at 2048 and at 4096

`MAYA_GLM_PREFILL_SUB` on one B60 on PCIe x8 (one row each, `G006 a1/trials/bench-single-x8-sub2048` and
`-sub4096`): the prompt 88 (83 to 90) and 86 (84 to 87) tokens/s at 2K, 120 (118 to 120) and 119 (119 to 120) at 8K,
the decode 6.4 and 6.6 tokens/s, against 90 at 2K and 120 at 8K with the port's default (the engine's own rule: 256,
doubled while it fits). No gain either way. Not kept.

### 17. The verify window token by token

`MAYA_GLM_WIN_BATCH=0` and `MAYA_GLM_WIN_MULTI=0`, tried because the three weak first tokens of the one-card runs
looked like decisions of a verify window: one pair in each arrangement on main's own build (`G006 a1/bench/bench-{single-x4,
two-auto,two-helper}-win-{off,on}-r1.txt`), then the known-answer patterns through the server with the window token by
token (`G006 a1/patterns-{single-x4,two-auto,two-helper}-win`). On one B60 the setting reaches nothing - the setup keeps
the drafter off on one card - and the pair is the same row twice (8.7 against 8.5 tokens/s, 60 and 107 against 62 and
107 at the prompts). On two B60s the decode is the same (14.5 against 14.5) for the same answers (the same drafts
accepted), and the patterns held as they held with the batched window (13 of 15, nothing lost). With an MI50 beside
each the decode is the same (28.9 against 29.4) and the patterns lost `change-word-problem`, as in every run with
the helpers, the window batched or not. Nothing to gain in speed, nothing in answers. Not kept: the port keeps
Maya's default.

Two readings of these rows that the series corrected. The two two-card rows with the window batched and token by
token decoded at 14.5 tokens/s (69 ms a token) where the series' rows of the same configuration on the same build take
61 to 63 ms for the very same answers: everything the engine counts is equal to two decimals (the VRAM hit rates, the
fetches, the lane's experts and its time), and only the card-only part of a token differs, 30 against 22 ms. The
engine repeats itself; the cards' speed did not, in two starts between 20:25 and 20:40 UTC. The x4 card composites
this PC's desktop (`kded6`, `plasmashell`, `Xwayland` hold its render node), and the sampler of the cards' clock
(`/tmp/g007-clocks.py` over `/tmp/g007-cards-clock.log`, from 20:41 UTC on) shows both cards at 2400 MHz in every
decode phase it saw, 55 to 63 degrees, 73 to 78 W: no card ran below its clock in the rows it covered.

### 18. The split balanced for prompts: `MAYA_GLM_SPLIT=17`

No change of code. Measured 2026-12-03, 00:50 to 01:10 UTC, on main's own build of d8cadd89, one run each (G006
a1/bench: `bench-two-auto-s17c1-r1`, `bench-two-auto-s17c2-r1`, the runtime confined to four CPUs).

- The change: the engine's automatic split is `[0, 24)` on the first card and `[24, 45)` on the second, and on this
  PC the first card is the one on PCIe x4; it is priced for the decode. `MAYA_GLM_SPLIT=17` gives the x4 card
  `[0, 17)` and the x8 card `[17, 45)`, so that the slow bus carries the experts of seven layers less of a prompt.

  | two B60s, BLAS on | decode (tokens/s) | prompt 2K (tokens/s) | prompt 8K (tokens/s) |
  |---|---|---|---|
  | the automatic split, one chunk (six runs) | 14.6 to 16.0 | 85 to 87 | 127 to 137 |
  | `MAYA_GLM_SPLIT=17`, one chunk | 12.9 | 119 | 168 |
  | `MAYA_GLM_SPLIT=17`, two chunks | 12.8 | 98 | 171 |

- The regression check: none needed for a setting that is not the port's default; the startup log names the split.
- Decision: not the default. A prompt of 8K tokens reads 23 to 35 % faster and the decode 12 to 20 % slower (12.8 to
  12.9 against 14.6 to 16.0 tokens/s), and the decode is the target. It stays a measured option, named in
  docs/INTEL_ARC.md, for work whose prompts matter more than the length of the answers.

## Measured on the landed tree

The series on main's own build of d8cadd89 (the engine of 36cfd509; nothing of C++ changed until 5ca032d3, which only
puts a default back), 2026-12-02 22:20 to 00:20 UTC: every setting in the configuration, the runtime unpinned, three
runs a row interleaved over one session (G006 a1/bench: `bench-single-x{4,8}-{off,on}-r*`, `bench-two-auto-{off,on}-r*`,
`bench-two-auto-ch-{off,on}-r*`, `bench-two-helper-{off,on}-r*`). OFF is both prompt settings at 0; ON is the defaults
that landed, BLAS at 128 rows with one chunk (`-ch-`: two B60s) or with four (`two-auto-on`, `two-helper-on`: as
f0615686 had it before row 12's revert).

| configuration, three runs each | decode (tokens/s) | prompt 2K (tokens/s) | prompt 8K (tokens/s) | runs, decode in their order |
|---|---|---|---|---|
| one B60, PCIe x4: OFF, then ON (one run each) | 9.0, then 9.2 | 58, then 62 | 87, then 100 | |
| one B60, PCIe x8: OFF | 9.1 to 9.2 | 90 to 92 | 124 | 9.1, 9.1, 9.2 |
| one B60, PCIe x8: ON | 9.2 to 9.3 | 89 to 99 | 127 to 147 | 9.3, 9.2, 9.3 |
| two B60s: OFF | 15.5 to 16.6 | 81 to 82 | 108 to 110 | 16.3, 16.6, 15.5 |
| two B60s: ON, one chunk (BLAS) | 14.6 to 15.3 | 86 to 87 | 134 to 137 | 14.6, 15.0, 15.3 |
| two B60s: ON, four chunks | 14.2 to 16.4 | 81 to 86 | 119 to 124 | 16.4, 14.2, 16.4 |
| two B60s with an MI50 beside each: OFF | 32.0 to 33.2 | 91 to 92 | 109 to 114 | 32.8, 33.2, 32.8 |
| the same: ON, four chunks | 32.0 to 32.7 | 93 to 94 | 135 to 137 | 32.0, 32.6, 32.7 |

The two rows on the engine relinked from 5ca032d3, the defaults and nothing else in the configuration (2026-12-03
01:33 to 01:46 UTC, `bench-landed-two-auto-r1` and `bench-landed-two-helper-r1`): two B60s decode at 15.8 tokens/s
(15.6 to 16.9) and read the prompts of 2K and 8K tokens at 85 (82 to 89) and 136 (131 to 136) tokens/s; with an MI50
beside each 32.1 tokens/s (30.9 to 34.4), 98 (92 to 100) and 147 (140 to 147). The start names the FP16 path as the
port's default and no chunk line; every prompt is one chunk.

Nothing is read from the disk in a steady decode in any of them: 0.0 reads a token on two cards, 0.2 to 1.3 on one
(the engine's own count over the three answers of a run).

The decode on two B60s by the profile (G007 a1/profile-landed-decode-two-auto-*, 2026-12-03 01:56 to 04:52 UTC; with
profiling 87 to 93 ms a token against 62 to 65 without):

| start | first card: stream, lane wait, fetch, kernels | second card: stream, its first mark in the full-attention layers, fetch, kernels | lane |
|---|---|---|---|
| on, on2, on3 (three starts) | 44.6 to 47.9 / 20.1 to 21.2 / 0.8 / 23.5 to 25.4 | 41.3 to 43.8 / 9.2 to 11.2 / 7.4 / 22.0 | 42 to 44 ms |
| off | 46.8 / 20.6 / 0.5 / 25.5 | 41.5 / 10.0 / 6.5 / 22.0 | 42.1 ms |
| two-helper | 25.0 / 1.4 / 0.1 / 23.3 | 36.6 / 14.5 / 0.1 / 21.1 | 3.1 ms |
| the cards in the other order (swapped) | 84.7 / 0 / 59.7 / 24.8 | 104.6 / 65.8 / 16.0 / 22.8 | no lane |
| the split at 17 (s17) | 26.1 / 0 / 8.6 / 17.4 | 70.6 / 8.2 / 32.7 / 29.7 | no lane |

- The second card's first mark in its full-attention layers (dsa_proj_mv) carries a wait of 9 to 11 ms a token on every
  start, 14.5 with the helpers; the same kernels take 0.2 to 0.4 ms on the first card and 0.4 on one card alone. It
  follows the card and not the number of those layers: 8.2 ms with seven layers more on the second part (s17), 65.8
  with the PCIe x4 card as the second part (swapped). So it is the second card waiting on work of the first, not its
  own kernels; what it waits for is not identified. With helpers it is about a fifth of the token: the largest single
  loss known in the two-card decode, and the first thing to look at for the target of 45 tokens/s.
- The engine prices the split for the pipelined window ("a token 41.4 ms predicted", its own line at the start); the
  token measured is 62 to 65 ms. The parts overlap by a small part of their time only: with the MTP drafter a token's
  chain is the first part, the second, the draft, the first part of the draft, and so on.
- The hop on the port is clean by the code read: maya::gpuport::stream_wait_event makes the calling thread wait for
  the other card's event (sycl_queue.hpp, the fix of aa193dba), and in the pipelined window that thread is the part's
  own crew thread before fast_layers, so no wait falls inside the second card's marks.
- Two starts came up without a processor lane (swapped, s17: "lane set up" lines absent; the host's memory 24 GB/s at
  the start against 58 to 66 elsewhere; each began seconds after another engine had released its memory). Every expert
  the cards lack was then fetched over the buses: 206 and 126 ms a token, 4.9 and 7.9 tokens/s. All 37 two-card bench
  rows set the lane up. Seen, not explained; worth a start of its own.

What the series shows beside the rows:

- The decode does not move with either prompt setting: every ON row is inside the spread of its OFF row. The prompt
  does: on the x4 card 87 to 100 tokens/s at 8K, on the x8 card 124 to 127 to 147, on two B60s 108 to 110 to 127 to
  137, with the helpers 109 to 114 to 141.
- The spread from run to run is not noise of the card. The cards hold 2400 MHz through every sampled decode phase (55
  to 63 degrees, 71 to 101 W; `G007 a1/cards-clock.log`), and the engine's main thread always shares a core with a lane
  thread in the fast and in the slow rows alike (`G007 a1/engine-threads.log`): the idea that a slow row is a row whose
  main thread lost its core is not confirmed. What differs between a fast and a slow two-card start is the card-only
  part of a token, 22 ms in some and 26 to 42 ms in others for the same answers, and that is not explained.
- The runtime of this session (the agent's own process) is a neighbour on the same cores: for the rows it is confined
  to four CPUs, and a row's commands inherit that. The sampler sessions and the relink are the only work beside the
  rows, and none during the series.

Not done, with its reason: the port's suite of card tests (`ctest`, label `sycl_glm`, and the rest) was not rebuilt on
main. Its test binaries link for over an hour each on this PC (the AOT fat binaries) and the last such build on main
was interrupted; the suite is not among the final goal's criteria - it was run and recorded on the tree of the goal
that wrote it (the parity and engine tests, G002 and G004), and `mmq_parity` was run again on the B60 for row 1. The
tests that run from source (the fixups, the setup, the server, the tools) are run on main in the final gate.

## The merge of main (2026-12-03)

Maya's main of 4c85ea5b (450 commits after the port's base, 1d0f8c59) was merged into the port (7010f993) and the
migrated sources regenerated against it (96fb9a4c). What changed for the port: nineteen units whose source main
changed have new twins; main added three device headers for a one-pass prompt indexer (sm_80 cards: compiled to
nothing where it needs cp.async or mma, and its gate closed on the port, a card reporting compute capability 6.1) and
`ds4_peer_vmm.hpp` (every lookup fails here, and `api()` is not ok); the headers under `sycl/include/maya` are copies
where the tool's text now differs from Maya's and links where it does not (124 links, none pointing elsewhere). The
rules the repair tool learned are in 96fb9a4c's message. (The engine's build string says 543b7d85 in the logs of the
rows below: the same tree, before that commit's message gained its attribution line and it was made again.)

Checked on that tree: the full AOT build; `ctest -L sycl_glm`, 11 of 11 on each B60 alone and the hand-over with both
cards named; Maya's serve and tools suites fail the same three tests as on main (1238 and 1494 tests); the CPU
configure and the HIP kernel library for gfx906 build; the port's procedure replayed from a clean checkout gives these
files (a second run of the rules changes nothing). The 23-check QA of both engines through Maya's server: 21 of 23
each - the two that fail expect the base's behaviour, which main changed since (`--backend`'s list without main's
`intel`; an empty `messages` list accepted, where main now answers 400 and its own test requires that).

Main's own Intel backend (`--backend intel`) came with the merge: GLM-5.3-Flash Maya-XS on one card as an experiment,
and by its own notes 391 tokens/s on an 8K prompt on an Arc B580 with oneMKL installed - another machine, but ahead of
every row here. It has kernels of its own for the prompt (`src/platform/sycl_glm_prompt_f16.cpp`,
`sycl_glm_prompt_attn.cpp`, `sycl_glm_prompt_q8.cpp`), where the port runs its twin of the MMQ kernels at 2.1 TMAC/s.
That is the lead for the prompt's speed: the port's kernels hold the rows above, not the card.

The rows, once each, 15:02 to 15:23 UTC, the final configurations, the agent's process idle; beside them the frozen
tree's rows before the merge (96ee8263, one start each):

| configuration | decode (tokens/s) | prompt 2K (tokens/s) | prompt 8K (tokens/s) | the frozen tree, one start: decode, 2K, 8K |
|---|---|---|---|---|
| one B60, PCIe x4 | 8.3 (7.9 to 9.1) | 61 | 107 | 9.0, 58, 97 |
| one B60, PCIe x8 | 11.7 (11.0 to 13.3) | 99 | 145 | 9.2, 89, 142 |
| two B60s, a layer split | 17.1 (17.0 to 17.3) | 87 | 135 | 16.6, 86, 130 |
| two B60s, an MI50 beside each | 29.6 (27.9 to 34.5) | 97 | 146 | 33.4, 97, 141 |

Against the frozen tree's rows the prompts are faster or level in all four and the decodes are up on the x8 card and
on two cards, down on the x4 card and with the helpers. Against the README's ranges ("Against the targets") two decodes
are above every figure of their configuration and two below it, the prompts within the ranges or at their top but the
helper row's 2K. One start each, and the spread between starts is the one named above, 22 ms on the cards in some
starts and 26 to 42 ms in others, which is not explained.

## Two steps on the prompt's speed after the merge (2026-12-03)

On the tree of de029ea2. One start each; the rows are in the README's section of the same name.

### 19. The dequantizer to FP16 in a fast shape: kept as the default

- The change (`sycl/native/mmq.cpp`): the FP16 expert path's dequantizer converts a group's three magnitudes once and
  picks each value's half by its two bits, writing the eight halves as two 64-bit words (ToF16Fast, for IQ1_S, IQ2_XXS
  and IQ2_S); `MAYA_SYCL_MMQ_F16=0` asks for the earlier shape for every type.
- The check: `mmq_parity` holds the weights it dequantizes to ggml's decode rounded to half, in both shapes.
- The rows, one B60 on PCIe x8: the defaults 144 to 153 tokens/s at 8K (92 to 100 at 2K); the processor lane off and
  every routed expert on FP16 and BLAS 180 to 196 (105 to 129). Inside what one start to the next shows on this port:
  kept for the row, not proven beyond it.

### 20. The prompt's attention on the card's matrix units: kept as opt-in (`MAYA_SYCL_ATTN_XMX=1`)

- The change (`sycl/native/prompt_attn.cpp`, a rule of the tool putting its door before the twin's plain F32 launch):
  the batched prompt path's attention over a token's selected cells on the matrix units - 32 heads of a token a
  work-group, steps of 32 cells, the scores made transposed by sixteen sub-groups and reduced, the context each
  work-item's sixteen floats carried across the steps.
- The checks: `prompt_attn_parity` (a plain F32 kernel of the twin's arithmetic, both record shapes: the worst head
  9.4e-04 and 1.4e-03); the known-answer patterns with it on against the same engine with it off, 12 of 15, none lost
  from the reference.
- The rows: on PCIe x8 196 to 365 tokens/s at 8K (130 to 153 at 2K), on PCIe x4 133 to 224 (65 to 76), under
  `MAYA_GLM_PREFILL_CPU=0` and `MAYA_GLM_PREFILL_BLAS=1`. The prompt path's own profile: the attention 24.9 s of
  44.0 s of stream time before, 4.1 s of 22.5 s after.
- Not the default until the kernel's agreement with the HIP reference is run.

### 21. Two B60s by a layer split with the attention kernel: measured, not a step

- The rows, the settings of item 20 on both sides, one start each: 8K prompts 126 tokens/s with the kernel off and 325
  with it on (2K: 110 and 119); decode 16.4 and 14.8. Both prompt rows are below the x8 card alone (365 and 153).
- Why, by the engine's chunk lines: the split's parts run one after the other (an 8K prompt 15.1 s on the x4 card's
  layers, then 9.4 s on the x8 card's, 0.63 against 0.45 s a layer), and the split prestages no experts (`MAYA_GLM_PRESTAGE`
  is 0 on a multi-GPU GLM-5.3-Flash split): 3023 experts staged and none prestaged on the x4 card's part, whose bus
  takes 7.1 s of the 15.1 s.
- Open: the decode read 14.8 tokens/s with the kernel on against 16.4 with it off, in one start each. The kernel
  takes a batch of any size, and the two-card setup drafts; which of the two kernels is the faster at a decode step's
  small batch is to be measured before a least batch size goes to the door.

### 22. The prompt's expert copies beside the kernels, on the card's copy-only queue: kept as opt-in (`MAYA_SYCL_COPY_LANE=1`)

- The rows, the settings of item 20 on both sides, one start each: 8K prompts 365 tokens/s with the lane off and 513
  with it on on the x8 card (2K: 153 and 204); the x4 card 224 and 297 (2K: 76 and 87); two B60s by the layer split
  325 and 345 (2K: 119 and 150); decode 11.6 and 11.5, 9.8 and 10.2, 14.8 and 15.7.
- The change: `sycl/include/maya/sycl_copy_lane.hpp`, a command list of the driver's copy-only queue group in the SYCL
  context, takes the prompt's expert copies (`FastState::copy_lane()`); two faults of the port are mended with it, as
  rules of the rule tool: the layer's end read the prestaging's time through `get_profiling_info`, which waits for the
  event, and so stood there for every copy; and the copy stream was left waiting for the lane, a gate on the card's one
  compute queue (`sycl/README.md`, 2026-12-04).
- Why it was not more, by the prompt path's own bench and the engine's trace: with the lane alone an 8K prompt went
  22.3 to 20.9 s; with the two mended 16.2 s, a warm MoE layer 288 ms against 402.
- The check: `copy_lane_test` and `elapsed_ms_test` on each B60; the known-answer patterns with the lane on against
  the same engine with it off, 12 of 15, none lost from the reference, the same three wrong answers; on two B60s by a
  layer split 13 of 15, none lost.
- Open: the first prompt of a process cost 4.9 to 6.9 s over a warm one in three starts that day (and 3.5 s in one with
  the lane off) and 0.1 to 0.9 s in the others: all of it before the copy lane's first mark (the chunk's lead, 6.0 to
  8.1 s against 1.1 to 2.3) and in the process's first-time work before the chunk (a 31 s request against 17). In the
  trace of one such start the first MoE layer's prestaging landed 4.5 s after the plan (15 to 45 ms in every other
  layer), the prompt thread generating code meanwhile; the disk tier's wait was under 50 ms there, and what makes that
  first prestaging slow in some starts is not found. What
  bounds the prompt now: the 11 sparse-attention layers' attention (503 ms from a layer's start to its plan against 117 in
  the 30 linear-attention ones; the two names are righted in item 24), the expert kernels' fixed cost a call (0.30 ms,
  266 calls a layer), and on the x4 card its bus (27.1 s an
  8K prompt against 15.6 on the x8). The lane names a driver queue through Level Zero and was measured on two B60s of
  one PC.
- The disk tier: a prompt reads 2.0 to 2.8 GB of its experts from the host's disk tier, and the prompt thread waits in
  a staged group for the reader thread to land them: under 0.1 s in two prompts in thirteen of twenty starts that day,
  0.4 to 2.5 s in six and 4.7 s in one (20.8 s instead of 16.1 s on the x8 card), with the lane on or off alike. The
  chunk line's `disk wait` says it; until this entry its field was never fed and read 0.

### 23. The FP16 expert call: the activation written as FP16 rows once, one launch fewer of seven (2026-12-05)

- The change: an expert that a chunk routes by `MAYA_GLM_PREFILL_BLAS` rows or more went through FP16 and oneMKL in
  seven launches, the activation written in place as F32 rows at twice n_ff and packed to FP16 in a call of its own. The
  port's `swiglu_rows_h16` writes the FP16 rows where the packing call stood, in the down loop: six launches. The rule is
  `EXPERT_H16` in `sycl/tools/fixups.d/src/core/glm_prefill.dp.py`, the twin is regenerated with it, and
  `sycl/tools/fixups_test.py` holds it (143 tests).
- The bits: a bench of the call on the x8 B60 (`mb_expert7.cpp`, 288 experts a timing) finds the down product the same
  at 128, 256, 512 and 1024 rows (none of 0.5 to 4 million values differ).
- The size: small. 4 us less a call at 128 rows, 8 at 256, 22 at 512, 41 at 1024, of 0.33 to 1.02 ms; two 8K prompts on
  the x8 card, the setting set: the second 16129 ms of chunk against 16141 before, 533 tokens/s, the same within what
  one start shows. The call's fixed cost lies elsewhere: with the four heavy kernels at 0.25 ms, 0.11 of a call's 0.36
  are still three small passes and five boundaries.
- The route's row threshold, measured the night before at five settings (32, 64, 128, 256 and 640 rows, one start each;
  the second 8K prompt's chunk wall): 16393, 17106, 16141, 22895 and 27882 ms; the expert stages of two prompts
  (prestaged, staged, resident) at 128 rows 6631, 4551 and 1616 ms, at 256 rows 13684, 8680 and 4612. The default of 128
  (maya's for a 7.0 device) is the best of the five for the kernels as they are; experts of 128 to 255 rows cost 6.7 s
  a prompt more on the integer route, which is about 8 us a row.
- The check: `copy_lane_test` and `elapsed_ms_test` on each B60; the label `sycl_glm` 14 of 14 on each; the known-answer
  patterns against the engine built before the change (the integration base's build): on the x8 card 12 of 15, none
  lost from the reference; on two B60s by a layer split 13 of 15, none lost. That older engine itself fails the
  change-word problem besides the counting patterns; this one answers it right on one card and on two.

### 24. What pins a linear-attention layer, and the steps measured against it (2026-12-05)

- The layers, named right: GLM-5.3-Flash has 11 sparse-attention layers (every fourth from 3 to 43), at 503 ms from a
  layer's start to its plan with the attention kernel on (`dsa_attn` 369 of them), 30 linear-attention (the recurrent)
  ones at 106 to 117 ms, and 3 dense. Item 22 and two other places of this record called the 503 ms layers the
  recurrent ones.
- The pin, from the engine's trace (the x8 card, the second of two 8K prompts): a linear-attention layer ends 275 ms
  after its start whatever its attention costs. Its prestaging is up to 160 experts of 5.44 MB, 870 MB, copied in one
  loop once the layer before's staged copies are done: 146 ms at the link's 6.9 GB/s (PCIe 3.0 at eight lanes). The
  attention part hides all but the last 20 to 46 ms of it, and the expert kernels that read the last prestaged experts
  end the layer. A faster attention moves the plan earlier and the wait longer. In the 11 sparse-attention layers the
  copies are hidden whole, and a faster attention counts there.
- Maya's BF16 route for the prompt (`MAYA_GLM_PREFILL_BF16_TC=1`, maya's own setting, compiled on the port and until
  now never run on a card): the small products of the projections and the sparse layers' index products go to the matrix
  units instead of weights widened to F32 and an FP32 product. The same engine, two 8K prompts each, the recurrence on
  both sides, the second prompt: 15747 against 16091 ms, 550 against 538 tokens/s; in the two prompts' table `kda_proj`
  3117 against 3516 ms, `dsa_proj` 962 against 1414, `dsa_qabs` 185 against 400. The gain is whole in the 11
  sparse-attention layers (625 against 653 ms each) and lost to the pin in the 30 others (275 either way). The
  known-answer patterns with the route on against the same engine with it off: 12 of 15, none lost, the same three
  counting patterns wrong on both sides; 13 answers alike in what they say, two worded differently and both right, as
  maya's document warns the route can.
- The prestage count is not the lever. `MAYA_GLM_PRESTAGE=64` (the buffer 397 MB) takes the wait away (the plan's
  windows 53 against 599 ms in two prompts) and costs far more: the experts not prestaged go through the staged path
  after the plan (7171 against 3341 staged experts a prompt, `moe_staged` 10350 against 4444 ms), and the second
  prompt is 17084 against 16002 ms. Maya's adaptive count (`MAYA_GLM_PRESTAGE_ADAPT=1`) does not fit here either: it
  lowers a layer's count only when that layer staged nothing over the bus, and every layer stages 43 to 99. (160 is
  also the twin's cap, `kPreSlots`.)
- The staging ring's depth is the lever. Maya's ring holds three groups of four staged experts, and a group's slot is
  free only after its kernels, which on this stack stand behind the prestaged experts' kernels: the copy lane ran out
  of slots ten milliseconds after each plan, and the bus stood idle for the 79 ms those kernels take. The port's ring
  holds 24 groups, 96 experts: a whole layer's staged experts (43 to 99) in flight at the plan, their copies in that
  window (the rule `RING_DEPTH`; the largest depth that keeps maya's landing ring whole, 96 slots at its ceiling).
  Measured on the x8 card with the BF16 route and the recurrence on, two 8K prompts, the second: three groups 15747
  ms (550 tokens/s), eight 15233 (569), 25 (the depth first tried) 14567 (595); a linear-attention layer 274.9,
  262.1 and 240.3 ms, the last prestaged expert landing 38, 38 and 15 ms after its plan; a sparse-attention layer
  624.6, 612.9 and 611.9. The buffer, borrowed from the expert pool while a prompt runs: 74, 199 and 621 MB; the
  prestage keeps its 160 experts; the resident experts fall from 1599 to 1517. By the bench's method, with the depth
  of 24: the ring alone beside the attention kernel and the copy lane, against the ring of three - on the x8 card
  11.7 / 236 / 546 against 11.5 / 204 / 513 (decode; 2K; 8K, tokens/s; the three 8K prompts of a row at 14704 to
  14748 ms), on the x4 card 10.1 / 92 / 321 against 10.2 / 87 / 297 (25044 to 25242 ms).
- The chunked recurrence, kept as opt-in (`MAYA_SYCL_KDA_CHUNK=1`, `sycl/native/kda_chunk.cpp` behind the twin
  kernel's door): the recurrence a chunk of 8 tokens at a time, three barriers a chunk against the twin's token at a
  time with three a token; the kernel 4.9 ms on 2048 tokens against the twin's whole call's 16.5; held to the
  recurrence in double on the host at 16 lengths on each card (`kda_chunk_parity`, the largest error 1.1e-07). In
  the engine the phase `kda_rec` 1361 against 1005 ms a prompt. With the ring of three it gave the prompt nothing
  (16066 against 16002 ms, the same engine): the pin held every such layer at 275 ms. With the ring 25 groups deep,
  the recurrence off against on, two 8K prompts, the second: 15443 against 14567 ms (561 against 595 tokens/s), a
  linear-attention layer 251.3 against 240.3. The known-answer patterns with the kernel on against the same engine
  with it off: 12 of 15, none lost; 13 answers word for word the same, the two generated-code answers worded
  differently and longer, both right. With the ring of 24 and maya's BF16 route on too, this tree's gate: the second
  8K prompt 16679 ms in a bad start (the first 20.7 s; a 1.3 s wait for the disk tier in the second's first MoE
  layer), every other layer as with the ring of 25, a linear-attention layer 241.1 ms.
- What the tree reads by the bench's method (decode; 2K; 8K, tokens/s; `maya.py --bench`, three 8K prompts a card),
  beside the attention kernel and the copy lane:

  | | x8 card | x4 card |
  |---|---|---|
  | the ring of three (the request before this item) | 11.5 / 204 / 513 | 10.2 / 87 / 297 |
  | and the ring of 24, the port's default | 11.7 / 236 / 546 | 10.1 / 92 / 321 |
  | and the recurrence alone (`MAYA_SYCL_KDA_CHUNK=1`) | 11.7 / 237 / 555 | - |
  | and maya's BF16 route alone (`MAYA_GLM_PREFILL_BF16_TC=1`) | 11.6 / 237 / 558 | - |
  | and both | 11.8 / 227 / 561 | 9.9 / 93 / 327 |

  The recurrence gives 1.6 % on an 8K prompt and maya's BF16 route 2.2 %, neither at a 2K prompt's cost (236 to
  237); on the x4 card both give 1.9 % (321 against 327). The two settings alone were measured on the x8 card, each
  in a clean row; the route's second clean row read 11.5 / 237 / 562, and its first is the stalled row below.
- The stalls, by one rule - a prompt more than 2 % over the quickest of its row at that length - over the bench's
  rows on the x8 card: 6 of 24 prompts with the BF16 route on took 0.5 to 3.2 s longer than the quickest of their
  row, and 0 of 18 without it. The stalled rows: the first of the route alone (11.6 / 214 / 469: its 2K prompts
  8385, 8949 and 11595 ms, its 8K prompts 14314, 15866 and 17490) and the row with both on (16301 and 8905 ms in one
  prompt of each length). The route's call has nothing in it that waits (the weights are narrowed to FP16 into the
  state's scratch and one library product follows); what stalls is not found. Starts without the route stall at
  times too (the first prompt of some starts).
- The x4 card traced with the ring of 24 (2026-12-05, two 8K prompts, the second warm: 25.7 s): a linear-attention
  layer 553.6 ms - 133.5 to its plan, the last prestaged expert landing 244 ms after the plan (104 of 160 still to
  land at it), the staged copies ending plan+420 and the layer at plan+421; a sparse-attention layer 750.5 ms (537
  to its plan, its prestaging landed, its staged copies and the layer at plan+214). The run's first prompt took
  68.6 s: the slow first prompt of some starts, at its worst yet.
- The lane's own rate, measured apart (`sycl/tests/lane_rate.cpp`; the machine idle; 160 copies of 5.44 MB from
  host memory, one card at a time): 6.98 GB/s on the x8 card, 0.78 ms a copy, and 2.18 GB/s on the x4 card, 2.49 ms
  a copy - the same rate for a sixteenth of an expert, so no cost a copy: the link itself. Its root port is PCIe 3.0
  at four lanes; the x8 card's is sixteen, narrowed to eight by a Broadcom PEX 8747. The trace agrees: in a
  linear-attention layer the remaining prestaged and then the staged experts land back to back at 2.4 ms an
  expert, with no gap between. The warm prompt copies 6560 prestaged and 2910 staged experts over the link (542
  of its 3452 staged experts came from VRAM slots): 9470 copies, about 48 GB, 23.6 s at that rate, in a prompt of
  25.5 s. On the x4 card the prompt is its bytes over the link, which is busy nine tenths of it; a 2K prompt costs
  nearly the same there (21.9 s) because it routes nearly the same experts. The link idles about 2 s of the prompt (the
  1.24 s lead and the sparse-attention layers' slack), which no schedule can take whole: the floor is about 23 to
  24 s with the VRAM the pool has while a prompt runs (about 36 of each layer's 256 experts resident), 360 to 375
  tokens/s, 3.7 to 3.9 times the first row. A gigabyte given to the pool while a prompt runs is about 180 experts
  more resident, a gigabyte less to copy, 0.46 s.
- Not understood: the same trace with maya's BF16 route and the recurrence on ran on the x4 card at 82.3 s and
  65.0 s a prompt, a sparse-attention layer 870 ms to its plan, where the bench reads 24.7 s for the same settings
  without the trace. Not run again.
- What remains on this prompt, named and not done. (1) The x4 card: 327 against the 390 of four times its 97 tokens/s.
  Its link, PCIe 3.0 at four lanes (3.8 GB/s by its lanes; 2.18 measured), carries about 48 GB for an 8K prompt:
  that, not its schedule, holds the card (the two bullets above). A prestage buffer in two halves would let the next layer's
  copies run in the sparse-attention layers' slack, 1.2 s at most, and its second buffer would cost a gigabyte of
  VRAM: about 180 experts fewer resident, a gigabyte more to copy (0.46 s). On the x8 card it would take the last
  15 ms of the pin in the 30 linear-attention layers (about 0.45 s, 3 %). Named, not done. What would move the x4
  card: a slot with more lanes, or three gigabytes or more of VRAM for the pool while a prompt runs.
  (2) The first prompt of some starts: 20.7 s against 14.7 s in this tree's gate, 6.6 s
  of it before the first layer, and a 1.3 s wait for the disk tier in the second prompt's first MoE layer; not
  explained. (3) The host's wait at `dpct::sync_barrier` in the stream hand-over. (4) The prestage count measured
  again with the deep ring: with the ring of three it was not the lever.

## The merge of main (2026-12-05)

Maya's main of 2026-12-03 as of v1.1.94 (cacbe736, 66 commits after 4c85ea5b) was merged into the port (d73f019f) and
the migrated sources regenerated against it (f6b6c4a6). What changed for the port: nine twins have a source main
changed - the six GLM files of the pipelined window's provisional routes (7cb3a7b2), generate.cpp (the role stop, the
checkpoints of prompts with pictures), DeepSeek's kernels and main - and no rule had to learn main's new code, which
is in the calls the rules already read. The clean regeneration, the first since the copy lane and the ring were
written, found two faults of 2026-12-04: three anchors of the copy lane's rule in the finished form of a stream wait,
which only pass 28 writes, after a unit's rules run; and the copy lane's members in the state header, written into
the twin by hand, which the regeneration took out and the build named. Both are the rules' now (f6b6c4a6), with a test
that reads every rule file for an anchor in that form and one that reads the tree's two twins for what one calls and
the other declares; `sycl/README.md` says what a second run of the rules proves and what only a clean regeneration
proves.

### 25. The two-card decode after the merge: five starts, 15.4 to 17.8, and none of it the provisional routes

- The gate read 15.5 (14.5 to 18.1) tokens/s on the merged engine on two B60s with drafting, and 17.8 (16.9 to 17.9)
  on a row it named "the engine from before the merge". That row was the merged engine again: the gate's bench
  function points every config at the build directory's engine, and the config meant for the old engine went through
  it - the file was rewritten with the new engine's path in the second the first row ended. So the merged engine has
  five starts that day and the engine of the day before none: 15.5, 17.8, 16.9 (16.8 to 17.7), 15.7 (15.0 to 16.2)
  and 15.4 (15.3 to 16.2). The prompts of the first four are level (164 to 165 tokens/s at 2K, 391 to 401 at 8K);
  the fifth start is slow as a whole (153 and 375). What one start to the next shows on this PC is 2.4 tokens/s of
  the two-card decode, wider than any difference between the engines seen that day. The engine of the day before read
  15.7 on 2026-12-04 and 17.1 in the first merge's row.
- The provisional routes are not in play in these rows at all. Maya's pipelined window (`win_pipe_begin`), where
  v1.1.94 holds them (`MAYA_GLM_WIN_PROV`), runs only under `MAYA_GLM_SPEC_WIN=1`, or unset on a split of three or
  more Volta cards (`Glm5Model::spec_win_mode`); the two-card bench takes `decode_spec`, the two-group speculative
  decode, whose verify window never enters it. The setting could not have moved a row of the day. For an afternoon
  one of those rows against another was read as its cost (1.2 to 1.4 tokens/s), and a default of the port's own was
  committed on that reading, the routes off (11d0c59f). Both are withdrawn: the commit is out of the branch, and the
  port keeps Maya's default and its row in `docs/SETTINGS.md`. What found it: the proof of that default on the cards
  printed none of its lines and read 15.4, and the binary, asked in its machine code, was right - the path was not
  taken.
- A row's engine is a fact of the process that ran it, not of its config. The x4 pair of the same afternoon stands:
  its script wrote its two configs itself, the engine of the day before against the merged one (8.7 (8.6 to 9.3);
  93; 326 and 9.4 (8.4 to 9.8); 93; 321, with the gate's 8.4 (8.3 to 9.1); 93; 325 a third start of the merged
  engine): the 10.1 of the gate of the tree before the merge is the spread between starts, not the merge. On two
  cards the engine of the day before was run against the merged one afterwards: item 26.

### The gate of the merged tree (f6b6c4a6, 12:07 to 13:26 UTC)

- The whole build of both engines ahead of time (the first in this build directory for DeepSeek's); the pipeline's
  three selftests; the port's three own tests on each card, 16 of 16 lengths each; the label's 15 on each card; the
  hand-over with both cards named; DeepSeek's three tests on each card.
- Two prompts with every setting on through the server: status 200 in 18.4 s and 15.1 s, 488 and 593 tokens/s in the
  engine's clock.
- The known-answer patterns against the engine from before the merge (`engine-84518c2f`, the gate's binary of
  ee4b18bf, started as the second server from a config that named it): 12 of 15 against 12 with the port's settings on
  the x8 card, 12 against 12 with everything on, 13 against 13 with everything on two B60s; none lost in any of the
  three, the same counting patterns wrong on both engines, and 14, 14 and 13 of the fifteen answers word for word
  the same. The others differ in wording only and both engines pass them.
- Maya's serve and tools suites: 1260 and 1503 tests, failing the three tests main itself fails on this PC. The QA of
  both engines through the server: 21 of 23 each, the two that fail expecting the base's behaviour, which main changed
  (four backends in the help; an empty list of messages accepted).
- The rows, once each unless said, under the port's settings of the prompt (decode; 2K; 8K, tokens/s):

  | configuration | the merged tree | the engine of the day before |
  |---|---|---|
  | one B60, PCIe x8 | 11.6 (11.0 to 12.5); 236; 547 | 11.7; 236; 546 (the gate of that tree, the night before) |
  | one B60, PCIe x4 | 8.4 (8.3 to 9.1); 93; 325, and 9.4 (8.4 to 9.8); 93; 321 | 8.7 (8.6 to 9.3); 93; 326 (paired, the same afternoon) |
  | two B60s, drafting | 15.5 (14.5 to 18.1); 165; 392, and 17.8 (16.9 to 17.9); 164; 391 | 15.7 (2026-12-04); 17.1 (2026-12-03) |
  | two B60s, an MI50 beside each | 33.8 (31.1 to 34.8); 167; 404 | 29.6; 97; 146 (2026-12-03, other settings) |

- Noted for the build: on this toolchain a unit's compile makes its host object in seconds (the compiler cache
  serves an unchanged one at once), and the link of an executable is where every kernel is compiled ahead of time:
  about eighteen minutes for the GLM engine's and half an hour for DeepSeek's. So a commit costs the second engine's
  link again (its build id, `cmake/build_id.cmake`, is a header its main unit includes), and a change to any GLM
  unit costs the first engine's. A link that outlives the call which started it is lost; a link of this port goes
  through a watch with no deadline, and the engine a series measures is copied beside its outputs.

## The second merge of main: v1.2.0 (2026-12-05)

Main moved again while the first merge was being recorded: v1.2.0 (f82df99d, released at 13:38 UTC), 138 commits,
Qwen4-35B-A3B on an engine of its own. None of the 186 sources the port twins changed, so no twin moved, and the GLM
engine's binary is the one the first merge's gate built and measured (its sha cc2e4d2aff66: the build had no work
pending for it). What the port took: `maya.py` where the two lines of development meet, at four places (the build
folders and Maya's Qwen4 executable; the two compile functions and the list of engine targets; the cards the bench
names; the help of `--backend`), both sides kept; the changelog's two entries in their order; and two lines of the
port's own, because its configure reads its source lists out of Maya's root build file: the new file of the Qwen4
engine is named with the reason the port skips it, and the option under which Maya's file returns before any of the
port's sources is added (`MAYA_QWEN4MOE_ONLY`) is answered as not holding.

Maya's new release keeps an inventory of every setting, flag and code branch of the tree (`tools/qwen4/parity_inventory.py`,
`docs/qwen4moe/PARITY.md`), with a test that holds it current. On the merged tree the port's twelve switches and its
one test on a model family had no row, and one test of main's failed. Two rows, in the map's own style: the switches
not applicable, as every engine's own are; the model check open, since whether maya-qwen4moe comes to the port is its
owner's to decide. The inventory is regenerated with Maya's tool.

Maya's Python suites on the merged tree and on main's own, run beside: `serve` 1571 tests against 1565 and `tools`
1793 against 1771, the same three failures on both trees, the ones main itself has. The port's tool suites: 147, 10
and 14.

The gate of this tree (16:04 to 16:48 UTC), each step of the first merge's gate again: the build of the test
programs, the pipeline's three selftests, the port's three own tests at all sixteen lengths on each B60, DeepSeek's
three tests on each card, the label's fifteen on each card and the hand-over with both cards named; two prompts with
every setting on through the server, both answered with status 200 (in 21.6 and 20.7 s). The known-answer patterns
against the engine from before the first merge, as at that gate: 12 of 15 against 12 on the x8 card with the port's
settings, 12 against 12 with everything on, and 13 of 15 against 12 on two B60s, none lost in any of the three. On
two B60s the two engines do not fail the same patterns: the counting ones are wrong on both, and the old engine
fails `code-top3-words` besides, which this engine answers as the pattern asks. The answers are word for word the
same on the two engines in fifteen, fifteen and fourteen of the fifteen (the one different is `code-top3-words`).
The server's QA of both engines, 23 checks each: 21 pass; the two that fail are the same two as at the first gate
(`cli-help`, `adv-empty-messages`: checks of this record's own, whose expectations `main` changed).

### 26. The two-card decode, paired: the engine from before the merges against the merged one

- By the bench record's method for a comparison, three starts a side, interleaved old and new in one session (15:38
  to 15:58 UTC), the port's settings of the prompt on both, each start's engine read from the process that ran it. The
  old engine is the gate's binary of the tree before the first merge, ee4b18bf (`engine-84518c2f`); the merged
  engine is the binary both merges' trees share (decode; the three answers of 256 tokens; prompts at 2K and 8K,
  tokens/s):

  | | its start | its answers | 2K | 8K |
  |---|---|---|---|---|
  | the engine from before the merges | 1 | 15.5 (15.3 to 16.5) | 151 | 380 |
  | | 3 | 15.2 (14.5 to 16.4) | 160 | 377 |
  | | 5 | 17.3 (17.2 to 17.3) | 163 | 399 |
  | the merged engine | 2 | 17.1 (17.0 to 17.6) | 164 | 400 |
  | | 4 | 16.7 (15.8 to 16.9) | 163 | 398 |
  | | 6 | 17.2 (17.1 to 18.1) | 163 | 392 |

  A start: 16.0 tokens/s on the old engine against 17.0 on the merged one. The old engine's three starts spread over
  2.1 tokens/s, two of them with an answer at 14.5 to 15.3; the merged engine's over 0.5, its slowest answer 15.8.
  The prompts: 158 and 385 a start on the old engine (151 to 163 and 377 to 399), 163 and 397 on the merged one (163
  to 164 and 392 to 400).
- So the merges cost the two-card decode nothing that three starts a side can see, and the merged engine read the
  higher and the steadier of the two. What it does not say: that the merged engine is a token a second the faster.
  The old engine's third start lies in the merged engine's range, and one start of the merged engine (item 25) read
  15.4. What makes a start slow on two cards - the first prompt of some starts, an answer at 14.5 - is the question
  item 25 left open, and it belongs to both engines.
- The afternoon's wrong readings, kept for the method: a row's engine is read from the process that ran it; a
  difference between two single starts is not a cause; and the setting that was blamed acts only in a window this
  decode never enters.

## Several conversations at once (2026-12-05)

### 27. `--parallel` on the port: the scheduler was there, the setup refused it; measured through the server

- What changed: nothing in the engine. `--parallel N` is Maya's several-conversation scheduler, the twin of
  `generate.cpp`'s multi path (`MAYA_GLM_SEQS`): N sequence states, a batched step on one GPU through maya's migrated
  row kernels (`multi_rows`, `glm_rows.dp.cpp`), the processor lane included. Neither engine loads a drafter's block
  on one card (`INFO ... mtp=0` in their first lines, taken at the engines' own surface: `READY 32768 stop pause`,
  and with `--parallel 2` `READY 32768 stop pause multi=2`). The setup's check of the PC refused the flag, and two
  documents said so (docs/INTEL_ARC.md's limits, CHANGELOG.md's "Not yet"). 17cdfc37 takes the refusal away and keeps
  the flag in the config as the CUDA and HIP setups do. The engine is the one the gate of 16:48 UTC measured
  (cc2e4d2aff66); every number below is its own.
- The decode, on the x8 B60 through the server, the engine of `--parallel 4` (the README's table: 256 tokens a
  conversation, the same prompt, two rounds a row): one conversation 13.5 and 17.3 tokens/s; two 17.5 and 19.5 in
  all (9.8 and 8.7, then 9.8 and 9.7); four 19.1 and 21.6 in all (4.8 to 5.4 each). The engine without the flag,
  the same prompt, by the server's lines: 14.0 and 17.0. So with two answering a conversation keeps 56 to 69% of its
  speed and with four 31 to 37%, and the card gives 17.5 to 19.5 tokens/s in all to two and 19.1 to 21.6 to four:
  the experts a token reads are the same work over the link whether one conversation or four ask for them, and four
  conversations do not ask for four times the experts.
- What a state costs (the engines' lines at their starts, context 32768; three engines, of one, two and four
  states): 7.21 GB in use before the expert pool on the first, 7.96 on the second, 9.15 on the third; the pool
  14.70, 13.95 and 12.76 GB (2897, 2749 and 2513 slots); 2031 to 2034 MiB free with everything loaded on each, the
  reserve. By the engines' own count the states are 0.49 GB for the first, 0.79 GB in all for two and 2.07 GB for
  four. About 0.3 to 0.5 GB a conversation.
- Isolation and the edges: four and six concurrent requests on `--parallel 2` and four on `--parallel 4` answer
  right (391, 899, 156 and 437; six of six), the engine's process the same before and after and `GET /v1/models`
  200; a stream left after its first chunks does not disturb the conversation beside it; Maya's own check
  (`tools/ds4/concurrent_check.py`, four clients, two rounds, two turns): "8 of 8 ok, 0 leaked another client's
  code, 0 missed their own, 0 failed".
- Answers, the lane on: of six prompts that ask for text, three (the first primes, a word count, 45 * 47) were
  answered identically in four runs - the one-conversation engine, the same engine in a second run
  (`MAYA_GLM_NO_MTP=1`, which changes nothing on one card: `mtp=0` either way, the memory plan the same, 7.21 GB
  before the pool and 2897 slots), the several-conversation engine with each prompt alone, and the six in pairs on
  it - and three (a Python function, why the sky is blue, three translations) by no two alike. Every request greedy.
  That is the behaviour docs/SETTINGS.md names ("Repeatable answers"): with the lane on an expert of the RAM tier is
  computed on the processor or fetched over the link by where it sits, and the two round differently; the
  several-conversation engine's pool is the smaller by what the states take, and which experts sit where moves with
  what has run before. The first token of the Python answer is a near-tie of this model's (a code fence against
  `def`), and it went both ways.
- Answers, the lane off (`MAYA_GLM_CPU_LANE=0`; runs p1-nolane and p2-nolane, the same engine and prompts): the
  one-conversation engine, the several-conversation engine with each prompt alone and the six in pairs on it answered
  all six alike (6 of 6 in both comparisons), so a step of several conversations moves no answer by itself. The lane's
  split was the same line in every lane-on start (its times from the calibration file, not timed), so the split is
  not what moved them. The price is the lane's share of the decode: by the one-conversation engine's `glm stat`
  lines on the three long answers 11.45, 11.35 and 11.87 tokens/s with the lane on against 5.54, 5.22 and 6.15 with
  it off (148.84 against 22.43 fetches over the link a token on the first).
- A prompt beside conversations: a prompt being read stops the others until it is read (4045 tokens in 10.2 s,
  11,593 in 19.0 s on the x8 card), and its answer is the same beside two conversations as alone.
  `MAYA_GLM_PREFILL_INTERLEAVE` in its exact form changes nothing on the port: its pieces are whole chunks of the
  uncut read, and the port reads a prompt in one chunk whatever its length. In its cut form every piece is a call
  of its own, and a call of the prompt path moves about 22 GB of experts over the link whatever it reads: 11,593
  tokens took 27.2 s in two pieces of at most 8192 (the others' longest pause 17.7 s against 19.6 s) and 171.2 s
  in 46 pieces of 256 (11.6 s, the others decoding at about half their speed). To cut a prompt's pause on this port
  is work on the prompt path's cost a call, not a setting.
- DeepSeek (the tree's own `maya-ds4`, 78a7b102, on the x4 B60, `--parallel 2`): four concurrent requests answer
  right; the same prompt of 256 tokens, one conversation 7.85 tokens/s, two 13.44 in all (8.27 and 6.72); Maya's
  isolation check (two clients, two rounds, two turns): "4 of 4 ok, 0 leaked another client's code, 0 missed their
  own, 0 failed". The engine sizes the second conversation itself: "2 conversations at once, each its own rings and
  KV (0.07 GB more VRAM for the other 1, from the experts' room)".
- Two B60s by a layer split (`--gpus 0,1`, `--parallel 2`): four concurrent requests answer right; the same prompt:
  one conversation 14.5 and 19.1 tokens/s, two 17.1 and 22.4 in all (8.67 and 9.68, then 11.40 and 11.24). "The
  pipelined decode: a token costs the slower part": a token of each conversation through the two cards one behind
  the other, so two share what the pair gives (17.1 and 22.4 against 14.5 and 19.1 for one). Each state 0.25 to
  0.26 GB on a card. The rows of several conversations through a split (`MAYA_GLM_SPLIT_ROWS`) were not measured.
- Three wrong readings of mine, kept for the method: a streamed chunk is not a token (the server sends several in a
  chunk; the first rows said 129 "tokens" where the engine wrote 256), so a stream that ends at the length limit is
  counted as the limit; "the six prompts answered identically with one conversation at a time" was the wrong test to
  set with the lane on, since three of the six are weakly held by this model and two runs of the one engine differ on
  them as well - the isolation check and the arithmetic answer what "working" means there, and the lane off gives
  answers that do not move; and two sentences of a first text said that a request alone keeps the drafter's path and
  had the drafter explain the differences, where both engines' own INFO lines say mtp=0 on one card: no
  drafter takes part in any of these runs, and the differences are the lane's (above).
- Left as it is, on purpose: the setup's list of contexts does not change with `--parallel` for GLM-5.3-Flash
  Maya-XS - 8K, 32K recommended, 64K, 128K; the setup's own run with `--parallel 2` printed that list - since the
  list that narrows with the number of conversations (`g53_contexts`; by maya's functions on one 24 GB card up to
  64K for one conversation, 32K for two, 8K for four) is the rule for the GLM-5.3 (744B) quants and this model takes
  the ordinary one (`g53_choice` is false for it, as your files and as the download). The engine sizes the states
  out of its pool itself; no context above 32768 with several conversations was measured; `--context` is taken as
  given. (A first text here gave the 744B rule's lists as this model's: wrong, replaced by the run's.) The
  several-conversation engine prints no `glm stat` line, so the processor lane's share of a batched step is not
  read from its log.

## A model too big for the cards: Maya-M beside the helpers (2026-12-05)

### 28. Today's strategy measured: the start ends at the first helper, and what a change would cost

- The ask, in the user's words: "If the model fully fits into VRAM (main + helper), like for the one you just started
  for me (where we just needed 30GB on the helpers), we don't need a second copy of the weights in pinned host memory,
  which would give us more memory for a bigger context window. Also, i guess with the current allocation strategy, a
  bigger model would not fit into total memory, since we still waste the memory for weights that are already on the
  helpers. I think we should test this with `glm-maya-m` which is just a tiny bit too big for our VRAM." What follows
  is measured, not changed: the host tier is what prompts are read from, so every way forward is a change to Maya's
  own engine, which is the user's decision. None of it is in this branch.
- The model: GLM-5.3-Flash-Maya-M-IQ2_S, three files of 47.68, 47.82 and 20.50 GB (116.0 GB) in
  `/home/admin/models/Maya-M`, each with the SHA-256 `maya.py` lists (the installer's own check); the pack by the
  installer's own `pack_step`.
- **With the helpers the start ends.** `"mixed_gpus": true`, two B60s with an MI50 beside each. The engine plans
  its tiers and warms them: expert pools 15.85 GB (1961 slots) and 16.25 GB (1975 slots); the experts no pool holds
  37.5 GB (4328) and 38.8 GB (4410), warmed in 90 s and 86 s (417.5 and 453.2 MB/s); the host tier 19.67 GB (2438
  slots) and 20.61 GB (2513 slots) pinned, which is what fits beside the 16 GB headroom - so about 36.0 GB of those
  experts stay for the disk. Then the first helper: `glm helper link: started ... over 19.67 GB of shared RAM tier, on
  helper GPU 0`, `maya-glm-helper: GPU 0 (AMD Instinct MI60 / MI50) mapped 19.67 GB of the lead's RAM tier in 0.1 s`,
  `glm helper link: a discrete helper GPU - its experts go to its VRAM, prompts stream as before`, `maya-glm-helper:
  an expert outside the shared RAM tier`, and the server's "the engine exited before it was ready".
- **Why, in the source.** `fast_helper_setup` (`src/core/glm_fast_path.cu` 2630-2666) ranks every expert of the part
  that no pool holds, hottest first - for a linked helper whether or not the host tier holds it (the filter at 2649
  is the integrated helper's) - and inserts them while the helper has VRAM; one the tier does not hold it reads into
  its stage (2663) and hands that pointer on (2664). The helper program's insert takes an expert only from the mapped
  host tier (`src/program/glm_helper_server.cpp` 395-399: `mine(c->host, ...)`, else "an expert outside the shared
  RAM tier"), where its replace also takes the call's stage (401-406). So a linked helper holds no more of its part's
  experts than the host tier holds, and Maya-M is the first model here with more experts outside the pools (37.5 and
  38.8 GB) than that tier holds (19.67 and 20.61 GB).
- **The same on XS: everything fits, and in memory twice.** The run of 2026-12-05: pools 16.71 GB (3317 slots) and
  17.08 GB (3334 slots); host tier 16.97 GB (3388 slots) and 18.66 GB (3650 slots), 35.6 GB pinned; `glm helper:
  CUDA99 owns 2794 complementary experts in 13.99 GiB of VRAM ... for part 0's layers [0, 24)` and `3068 ... 15.67
  GiB ... part 1`. By the rule above each of those 5862 experts also lies in the host tier: 29.66 GiB of the MI50s'
  VRAM hold a second copy of what is about 30 GB of the pinned host memory (5862 of the tier's 7038 slots). Neither
  MI50 was filled (13.99 and 15.67 GiB of 32 GB): on XS the helper's VRAM is not what limits.
- **Maya-M on the two B60s alone: it starts, and it is slow.** Pools as above; host tier 19.55 GB (2423 slots) and
  20.49 GB (2498 slots); 4313 and 4395 experts warmed in 88 s and 84 s; 2038 and 2033 MiB of VRAM free with
  everything loaded; 15 GB of memory available after the start (62 GB in the machine). Through the server, the
  figures of its own request lines: a 30-token prompt read in 18.0 s, then 400 tokens at 3.2 tokens/s; a prompt of
  1458 tokens read in 265.1 s (5.5 tokens/s), then 43 tokens at 2.3 tokens/s; a new prompt of 1456 tokens, with
  nothing else running, read in 224.5 s (6.5 tokens/s), then 16 tokens at 2.0 tokens/s; the first prompt again from
  the prefix cache in 0.3 s. The expert cache's hit rate was 50 to 67 % on these requests. The longer prompts of the
  probe (5677 and about 17000 tokens) were not read to the end: at that speed they take about 17 and 50 minutes. (A
  cancelled request shows the server's nominal `prefill_tok_s` of 525.9 for the 5677-token prompt: it was cancelled
  10.8 s into the reading, so that figure is not a speed.) Why a 1456-token prompt takes four minutes was not
  traced.
- **What the context window costs.** The engine's own line at every start here: `state/KV (32768 ctx) 0.25` GB of
  VRAM, about 8 KiB a token. On these cards the context's memory is VRAM, not host memory: dropping the second copy
  frees about 30 GB of RAM on XS, and none of that is the context's.
- **The ways forward** (the numbers are the lines above; none of them made here):
  1. *The helper's insert takes the call's stage*, as its replace does (the lead already reads the expert there).
     Two places in Maya's sources. A helper then holds the hottest experts of its part while it has VRAM, whether
     or not the host tier holds them, and Maya-M would start. How much an MI50 then holds is not measured (on XS
     neither was filled). The host tier stays as today: 40.3 GB pinned for Maya-M, 35.6 GB for XS.
  2. *1, and the host tier holds only what no GPU holds.* On XS the tier would have 1176 slots instead of 7038:
     about 30 GB of RAM freed. But prompts are read from the host tier ("prefill unchanged" in the helper's line;
     the prompt exchange is the integrated helper's: `src/core/remote_experts.cpp` 1128, 1550), so an expert a
     helper holds would have to reach a prompt from the disk (what Maya-M alone shows: 5.5 to 6.5 tokens/s), over
     PCIe from the helper's VRAM (a call that does not exist yet), or by being computed on the helper. The largest
     of the three.
  3. *As today, with a host tier that holds every expert the pools lack.* Maya-M needs 76.3 GB of pinned memory
     for it, and the machine has 62 GB.

### 29. The host tier holds only what no GPU holds: the helper planned first, and four prompt sources (2026-12-06)

Asked on 2026-12-06, after item 28: whether the host tier needs a second copy of the experts the helpers hold, and
for "a config option with 4 options (SSD, RAM, P2P (copy from helper via pcie) and helper (computed on the helper)),
this way a user can tweak it for their own system". Made in the branch `glm-helper-tier-prompt-source` of the
prefill worktree, in three commits (the link and its helper program, the engine, the server) and this record.

What item 28 left open, in its own numbers: each MI50 took exactly the experts its lead's pool lacks (2794 and 3068
on XS, 14.0 and 15.7 GiB of cards that hold 30.8), and the tier (16.97 + 18.66 GB, 7038 slots) kept a second copy of
those 5862 experts and about 1,200 empty slots. Two defects beside it, found while reading: the lead made the 1 GiB
prompt exchange at every start with a discrete helper and nothing read it (the helper program refused it: "the
prompt exchange needs an open integrated helper"); and the port's lead never could use the exchange at all, because
its runtime registers no existing memory and the opening then zeroed its capacity.

What changes. The setting is `MAYA_GLM_HELPER_PROMPT` = `ram` | `ssd` | `p2p` | `helper` (the server's
`helper_prompt`; a bad value refuses the start).

- `ram`, or nothing: the first behaviour. The link opens over the pinned tier and the helper takes its part's
  experts no pool holds, from the lead's copies. Unchanged, except that a discrete helper no longer has an exchange,
  and that an expert of the helper with no slot in the tier goes to it through the link's stage instead of ending
  the start - which is what lets Maya-M start in `ram`.
- `ssd`, `p2p`, `helper`: `fast_helper_plan` (glm_fast_path.cu) opens the link with no tier to map and asks the
  card for its VRAM before `fast_setup` sizes the tier; the helper takes each layer's next-ranked experts after the
  pool's, round-robin over the layers as the tier was filled, until that VRAM is used. The warm streams them in
  through the staging as the pool's experts are, and the tier is sized for what neither holds. A prompt takes such
  an expert from the pack (`ssd`), out of the helper's VRAM through the link's stage (`p2p`: one expert a call, the
  pack's bytes if a fetch fails), or sends the chunk's rows to the helper over the exchange, by key (`helper`: a
  chunk of at most 32K tokens, the exchange's 1 GiB made in this mode alone). Decode is the same in the four: the
  helper computes its own experts. At a boundary a swap hands the tier slot of the expert going to the helper to the
  one leaving it. The three refuse an EXL3 pack (its experts are read by other calls than these paths make), an
  expert larger than the link's 64 MiB stage (every insert of a planned helper travels through it) and a helper
  program built before the change - each with a line that says which.
- The link (remote_experts.cpp, glm_helper_server.cpp): an insert takes the call's stage as a replacement does; a
  helper program answers whether it takes an expert by key (kCapOwn) and serves a fetch (kFetch); the lead sends an
  insert's and a replacement's bytes through the stage whenever the helper maps no tier (`link_tier_` - found by
  the code review before any run: a swap would have handed the helper a tier address it cannot read); the exchange
  is made in two steps, its pages only where they are read; the port's lead brings the helper's sum over in a copy
  (`pf_out_rows`). The review's second find before any run, in the same family: hlp_finish asked that copy for E
  times the exchange's bytes.
- The helper's self-check (`MAYA_GLM_HELPER_CHECK`, off by default; no run of item 28 set it) failed the first
  start here, in `ram`, at its strict limit: "layer 21's 4 experts on CUDA99 differ from CUDA0's own sum (rel_L2
  0.000118, limit 1e-5)" - the layers before it within 1e-5. It compares a sum by the helper's kernels with one by the
  lead's "with the same kernels", which two cards of one maker keep and an MI50 on HIP beside the port's B60 do not.
  Two changes, the default untouched: the limit is `MAYA_GLM_HELPER_CHECK_TOL` (1e-5 as before), and the byte half -
  which looked at the RAM tier alone, so compared nothing for a helper keeping a copy of its own - has such a helper
  send the sampled expert back over the link and compares those bytes exactly. The runs below set the limit at 1e-2
  (the prompt call's at its own default), far under a wrong byte, key or weight (a large factor), and quote the worst
  the check saw.

- **Measured: XS with an MI50 beside each B60, 2026-12-06, through the server** (a 32K context, two slots;
  the helper's self-check on, its limit 1e-2). The figures are the engine's own lines (`a1/facts-table-xs.txt`,
  `chunk-lines-xs.txt` of the goal's record):

  | `helper_prompt` | tier pinned | memory after the start | decode, 512 tokens | 2K prompt | 8K prompt | needles | known answers |
  |---|---|---|---|---|---|---|---|
  | `ram` | 16.96 + 18.66 = 35.62 GB (3386 + 3650 slots) | 17.29 GB | 28.0 tokens/s | 13 s | 20 s | both | 13 of 15 |
  | `ssd` | 2.98 + 2.99 = 5.97 GB (594 + 582) | 47.45 GB | 24.4 | 27 s | 29 s | both | 13 of 15 |
  | `p2p` | 5.97 GB | 47.60 GB | 27.9 | 13 s | 20 s | both | 13 of 15 |
  | `helper` | 5.97 GB | 45.4 GB | 26.5 | 7 s | 22 s | both | 13 of 15 (12 in a first start) |

  (Measured with the tiers warmed in identifier order - the defect that item 30 opens its landing with; item 30's
  table has these four modes on the fixed engine.)

  Each helper was asked first and took the experts it took before the change - 2792 and 3068, 13.98 and 15.67 GiB
  of the 31.32 GiB its card has (2796 and 14.00 GiB in `helper`'s second start: four more that fitted). The tier of
  the three modes is the room a prompt needs when it borrows the pool's tail and for disk reads - about 27 slots a
  MoE layer, empty after the warm - so 29.7 GB of pinned memory is given
  back. The self-check: every sampled copy sent back over the link (84 and 88 experts) equal to the pack's bytes; the
  sums within 1.18e-4 and 9.56e-5 of the lead's own - the same values in `ram`, where the tier's bytes were compared.
- A 2K prompt (2037 tokens), the engine's chunk line on each lead - wall, and of it a wait on the disk: `ram` 7.9 s
  and 3.9 s (13.9 and 15.1 GB streamed from the tier); `ssd` 13.0 and 13.0 s (10.0 and 9.6 s of it waited on the
  disk); `p2p` 8.5 and 4.0 s (1.2 s waited at most); `helper` 3.2 and 2.8 s - the lead streams 1.2 GB only, its
  helper's experts' rows being computed there. The 8K prompt (8156 tokens): `ram` 12.5 and 6.9 s, `ssd` 14.0 and
  13.7, `p2p` 12.3 and 7.0, `helper` 11.3 and 9.7 - there the helper's compute is the wide lead's limit. Over the
  whole run (13,042 prompt tokens a lead): stream time on the narrow lead 78.8 s in `ram`, 125.3 in `ssd`, 82.1 in
  `p2p`, 27.1 in `helper`; on the wide one 33.8, 118.6, 35.0, 22.6 s.
- Decode is the same work in the four modes - the helpers computed 18,353 and 22,234 routes in `ram` and 18,505 and
  22,283 in `ssd` over a run - and its rate spreads with the start: one story gave `p2p` 27.9 tokens/s in one start
  and 23.5 in another, `ram` 28.0 and 28.5, `ssd` 24.4 and 26.8, `helper` 26.7, 26.5 and 24.1. On a generation whose
  wording the prompt fixes (1500 tokens counted) the four gave 34.7, 34.4, 30.2 and 29.9 tokens/s; over the fifteen
  identical prompts of the known-answer set 23.7, 23.6, 22.6, 25.4. A probe does not separate the modes: thirteen of
  them run from 23.5 to 34.7 tokens/s, against 25.3 to 26.5 in the record of the goal before (XS with the helpers)
  and 30.9 to 34.4 in this ledger's "Measured on the landed tree" (an MI50 beside each B60).
- The answers: `ssd` and `p2p` lose none of `ram`'s verdicts and word 12 of its 13 passes the same. `helper`, in
  two starts, lost one and then none - the remainder of 2027 divided by 7 in the first: 4 in the three others, 2
  there; right in the second, worded "2027 / 7 = 289 remainder 4" - and worded 9 and 10 of the 13 passes the same.
  Long texts are no guide in this engine (`ssd` and `p2p`, which compute what `ram` computes, part from its story
  after 177 characters in one pass and 36 in another; `helper` after 174 and 31). What is `helper`'s own is that
  prompt's distribution in the probe's start: sampled 20 times at temperature 1, 4 came 7 and 8 times in the other
  modes and not once in `helper` (3 six times, 5 four, 6 two).
- Why, measured by a third half of the self-check, made for this: where the link has the exchange the same
  experts go through the prompt call, a row each, and the rows summed are held to the lead's kernels and to the
  helper's own decode call. On this pair the call is 1.55e-2 (the first part's worst, layer 14) and 4.7e-3 (the
  second's) from the lead's kernels, and from the helper's own decode call by the same amounts: so it maps the
  experts, the rows and the weights right (a wrong one is off by a large factor), and the helper's prompt products
  are less exact than its decode products for this pack's types. That is the integrated helper's prompt call as well
  - the same code in the helper program - a property of those products and not of this change, and it is what moves
  the weak prompt in `helper`. The call has a limit of its own, `MAYA_GLM_HELPER_CHECK_PROMPT_TOL` (0.1, where a
  fault shows), and the check's line names both gaps.

- **Measured: Maya-M with the same helpers, 2026-12-06, through the server** (the same context and slots; no
  known-answer set - none of item 28's ran on it in a useful time; `a1/facts-table-maya-m.txt`):

  | `helper_prompt` | tier pinned | memory after the start | decode, 256 tokens | 2K prompt | 8K prompt | needles |
  |---|---|---|---|---|---|---|
  | `ram` | 19.70 + 20.63 = 40.33 GB (2441 + 2515 slots) | 15.23 GB | 17.1 tokens/s | 139 s | not run | found |
  | `ssd` | 2.79 + 5.80 = 8.59 GB (343 + 702) | 47.29 GB | 17.0 | 127 s | 522 s | both |
  | `p2p` | 8.59 GB (343 + 702) | 47.10 GB | 17.2 | 125 s | 509 s | both |
  | `helper` | 8.59 GB (344 + 702) | 44.94 GB | 15.1 | 128 s | 505 s | both |

  The prompt cells are the server's walls; the engine's own lines say the same (139.8 s; 126.6 and 521.5; 125.4 and
  508.7; 127.7 and 505.4). The 2 GB less left after the start in `helper` are its prompt exchange (1 GiB) and the
  pages the check read of it.
- It starts in every mode, `ram` included, where item 28's start ended at the first helper. In `ram` that is this
  change's doing too: the helper holds 3878 and 3895 experts where the tiers have 2441 and 2515 slots, and of the 80
  sampled on each part 19 were outside the tier and went to the helper through the stage - before, such an expert
  ended the start ("an expert outside the shared RAM tier"). In the three modes each MI50 takes 3882 and 3817
  experts, 31.31 GiB of the 31.32 GiB its card has, and the tier is the room a prompt needs (343 and 702 slots): every
  expert of the model is in a pool, on a helper or in the tier - a pool and its helper cover a whole part (1960 +
  3882 experts against the 5376 of part 0, 1975 + 3817 against the 5632 of part 1) - and 31.7 GB less is pinned
  than in `ram`. The warm streams 52.4 and 55.8 GB in 129 and 128 s (37.5 and 38.9 GB in 90 and 85 s in `ram`): the
  helpers' experts go through the staging as the pool's do.
- And in `ram` some of its experts are still read from the disk at a route. The engine prints "disk misses stream
  to the GPU behind their reads" once a process, at the first such read (`glm_fast_path.cu`, the service loop):
  the line is in both `ram` runs' logs (the main pass's and the probe pass's, each at its first request) and in none
  of the six runs of the other modes. There the helpers take 3878 and 3895 of the 4330 and 4412 experts no main pool
  slot holds, and the tier's 4956 slots cannot hold a copy of those and the rest: up to 452 and 517 experts stay
  on the disk. The second copy was what did not fit.
- The setting does not change a prompt's time on this model. Its experts are of types the port's prompt path does
  not cover - "glm prefill: CUDA0 has no prompt path (not covered: blk.3 experts (types 22/21) ...) - token by
  token" - so every mode reads a prompt a token at a time, at about the decode's pace: 2038 tokens in 125 to 139 s, 8157 in 505 to 522 s. Decode: the table's one request a mode (a story, the first of its start) gave 17.1, 17.0, 17.2 and
  15.1 tokens/s, and the 15.1 did not repeat - a second start of each mode (`a1/probe-table-maya-m.txt`) decoded a
  counting text at 24.7 to 25.6 tokens/s in the three modes and at 20.0 in `ram`, and a story after it at 17.9 to
  18.2 against 12.5: `ram` is the mode that reads experts from the disk on this model. Beside the 2.0 to 3.7
  tokens/s of the two B60s alone (the record of the goal before, `maya-m/server-alone.log`: 400 tokens at 3.2, 43
  at 2.3, 16 at 3.7 and 16 at 2.0; its expert cache hit 50.0 to 66.5 %, so a third to a half of the routes came
  from the disk), the helpers hold what the pools lack. In `ram`
  the 8K prompt was not run: at that pace it is eight minutes of reads.
- The self-check: the decode call within 2.44e-4 and 8.65e-08 of the lead's in `ram`, 3.86e-05 and 8.59e-08 in the
  three others, and every copy sent back over the link (19 + 19 in `ram`, 84 + 88 in the others) equal to the
  pack's bytes. The prompt call in `helper`: 0.29 % (the first part's 21 layers) and 0.59 % (the second's 22) from
  the lead's kernels and from the helper's own decode call, by the same amounts - smaller gaps than XS's 1.55 % and
  0.47 %, with this pack's types.

**The default is `ram` still.** The three modes are measured on one machine, with two cards of one maker as leads
and two of another as helpers; the first flow is the one every run before this change made. For this machine, by the
lines above: `p2p` where the memory is wanted - `ram`'s verdicts and `ram`'s prompt times on XS, 30 GB given back,
and on Maya-M nothing read from the disk, where `ram` still reads some experts at a route, with 31.7 GB given
back; `helper` where a short prompt matters more than
a weakly held answer, knowing what the helper program's prompt products are; `ssd` only where the pack is faster
than this machine's.

**What it costs and what is left open.**

- The tier of the planned modes keeps a room for borrowing and disk reads - about 27 slots a MoE layer on XS (5.97 GB,
  empty after the warm), 343 and 702 slots on Maya-M.
- A swap whose incoming expert has no tier slot (a pool-tail expert: 19 to 43 swaps a start on XS) leaves the
  outgoing expert to the pack when it is next routed; in `ram` every expert had its tier copy. The tier's free slots
  could take it; that bookkeeping (a slot's state, key, tick and two tables) was not traced here.
- `p2p`'s bytes go the helper's VRAM, the one 64 MiB stage and the landing ring - a round trip for each batch of the
  reader (two experts by default). On this machine, where the narrow lead is the limit, that is as fast as `ram`; on a
  lead with a wider link it would be the limit itself.
- The context window: its own memory is VRAM on these cards (the engine's line at a start: state and KV of a
  32K context, 0.25 GB a card). What the three modes give back is host memory; a larger context needs it only
  through the experts its
  state pushes out of the pools, which go to the helpers and to the tier - and in `ram` each of those on a helper
  cost its copy in the tier as well. The 30 GB are not 30 GB of context.
- The helper program's prompt products, now named in the code: its prompt call is the MMQ product
  (`maya::prefill::mmq`: the activation rows rounded to q8_1, the products on int8 tensor cores -
  `GlmExpertHelper::pf_type_bits` gives a discrete AMD card that one product), and its decode call is another
  kernel; XS's 1.55 % is that rounding. A more exact prompt product on that card does not exist in the helper
  program; not made here.
- A model whose experts the port's prompt path does not cover (Maya-M) gains no prompt speed - its prompts are
  read token by token in every mode - but the memory, and that nothing is read from the disk: the measured gain
  there is a start that holds the whole model and a decode and prompts that wait for no pack.

### 30. An expert that leaves a helper is kept in RAM; Maya-M's prompts read in batches; `main` at v1.2.2 merged in (2026-12-06)

Asked on 2026-12-06, after item 29: "allow swapping back to RAM, so that if an expert is needed in the future it will
not have to be read from disk, and can instead be copied back to RAM from VRAM"; "add batch prompt processing for
maya-m's expert types"; "merge master and update the PR". Made in the branch `glm-swap-to-ram-and-iq2-xs-prompts` of
the prefill worktree: the merge first, a commit for each step, and this record. The branch's name carries a wrong
reading of the engine's line (types 22 and 21), corrected before any code: they are IQ2_S and IQ3_S.

**`main` at v1.2.2 (`2d09df1a`) merged in first (dd930f69).** 108 files; of the 72 under the engine's sources every
one is Maya's Qwen4 engine's (`src/qwen4moe/`, `cmake/qwen4moe.cmake`), none of the 186 the port twins, so no twin
moves. By hand: `CHANGELOG.md`, this branch's Unreleased entry above v1.2.2's; `python3 tools/qwen4/parity_inventory.py
--write` regenerated `docs/qwen4moe/PARITY.md` for the rows `main` added (117 rows, 1739 items), and its `--check` is
clean. Maya's suites on the merged tree before either step: dashboard 66, glm_link 12, server 184 (the one failure
the untouched tree's: `ReaderProcess.test_a_crash_says_its_last_words`), telemetry 40, models 74, mixed_gpus 8.

**Step 1 (878c08bd): an expert a swap gives up is kept in the RAM tier when the incoming one has no slot there.** At
a boundary `fast_helper_adapt` swaps a cold expert of a discrete linked helper for a hot one. Where the incoming
expert had a tier slot, the outgoing expert's bytes were fetched from the helper into the stage and copied into
that slot (item 29). Where it had none, the outgoing expert was replaced on the helper and nothing kept a copy.
Now that swap takes the first free slot of the layer's tier, copies the fetched bytes into it before the stage is
read into for the incoming expert, and gives it what a holding slot has (key, tick, state, `ram_of`, the device's
entry); with no free slot it is as it was. The helper's line at the stop counts both kinds.

- **The swap it is written for is rare.** With the known-answer set in a start: `p2p` 14 + 50 swaps and `helper` 18 +
  30 on XS, and on Maya-M 103 + 85 (`ram`), 457 + 340 (`ssd`), 457 + 340 (`p2p`), 458 + 332 (`helper`): in every
  lead 0 outgoing experts kept by the new path and 0 left to the pack - each swap was a hand-over. Why:
  `GlmExpertHelper::swaps` takes as a candidate an expert of the layer that neither the pool nor the helper holds
  and that was routed at least twice; a tier slot's tick moves when it is used, so an expert that stays hot keeps
  its slot and the hottest candidates are in the tier at the boundary. The limit of item 29's day stood beside the
  words "19 to 43 swaps a start" and read as if those swaps left an expert to the pack: none of the 2,684 swaps of
  the six starts without the switch did, and the limit is gone from the document.
- **Run on every swap by a switch.** `MAYA_GLM_HELPER_KEEP_TEST=1` (debug, off by default) makes each chosen swap's
  incoming expert give its tier slot up before the loop, so every swap takes the new path. With it and
  `MAYA_GLM_TIER_VERIFY=1`, `p2p` on XS with the known-answer set: 21 + 49 swaps, 21 + 49 outgoing experts kept in
  RAM, 0 left to the pack; the device's tables read back after 1088 and 832 boundaries - stale RAM entries 0,
  experts in two VRAM slots 0, entry-host splits 0, routes through a stale entry 0; the helper's check 1.18e-4 and
  9.56e-5; 13 of the 15 known answers (count-words, count-fruits), none lost from item 29's `p2p` run, 11 of the 13
  word for word its; the 2K prompt in 12.3 s and the 8K prompt in 19.7 s, as without the switch.
- The first XS run of the day was slow on the narrow card (`helper`: the 2K prompt 9611 ms on CUDA0 against 3247 in
  item 29's run, 2765 against 2760 on CUDA1; the kernel profile the same to a tenth of a percent; decode 3 to 17
  tokens/s against 20 to 30). card0, the x4 card, has the screen's display on it, and during that run dozens of
  lines a minute were printed into the agent's terminal. Back to back with one line a minute, three requests each:
  the new engine 6409 ms (CUDA0 3545, CUDA1 2756) at 2K, 21520 (11523, 9636) at 8K, 28.0 tokens/s; the saved
  engine 6109 (3228, 2786), 21544 (11523, 9660), 28.6. The engines are level in `helper`; the figures of the first
  run are the screen's. Every timed run after it had a line a minute.

**Step 2: the port's MMQ kernel decodes IQ3_S, and Maya-M's prompts read in batches.** Maya-M
(GLM-5.3-Flash-Maya-M-IQ2_S) has its gate and up matrices in IQ2_S and its down matrices in IQ3_S; `sycl/native/mmq.cpp`
read IQ1_S, IQ2_XXS, IQ2_S and IQ3_XXS, and with no FP16 fallback on the port one uncovered type kept Maya-M's whole
prompt on the token path ("glm prefill: CUDA0 has no prompt path (not covered: blk.3 experts (types 22/21)) - token
by token"). IQ3S is beside the other types now through the interface both product kernels are written against: a
sub-block of 32 weights as eight codes (four weights each, the ninth bit of a code in the block's `qh`), a sign bit a
weight, one four-bit scale. `mmq_parity` takes IQ3_S among its 480 products against ggml's own CPU dequantizer and a
double product: both kernels the same bits, each row 0.53 % from the double product (IQ2_S's figure: the q8
rounding). `mmq_parity --bench` on a B60, 8 experts of 256 rows: 1762 GMAC/s for the GLM down product of 4096 by
2048 in IQ3_S (the SIMD product 164), beside 1833 for IQ3_XXS and 1497 for IQ2_S on the gate/up shape in the same
run.

- **Measured: Maya-M beside the helpers, prompts in batches (2026-12-06, through the server, three requests a mode).**
  No "has no prompt path" line in any start. The rows are the fixed engine's (the evening, the tiers in the expert
  profile's order - the landing below tells of the defect); under the table, the first measurement of that afternoon,
  taken with the tiers in identifier order:

  | `helper_prompt` | 35 tokens | 2K prompt | 8K prompt | decode, 256 tokens | needles | memory after the start | the morning, token by token: 2K / 8K |
  |---|---|---|---|---|---|---|---|
  | `ram` | 22 s | 40 s (51 tok/s) | 44 s (185 tok/s) | 13.5 tokens/s | both | 14.2 GB | 139 s / not run |
  | `ssd` | 27 s | 74 s (28 tok/s) | 75 s (109 tok/s) | 18.5 | both | 39.2 GB | 126 s / 521 s |
  | `p2p` | 10 s | 24 s (85 tok/s) | 33 s (247 tok/s) | 19.1 | both | 39.1 GB | 125 s / 509 s |
  | `helper` | 3 s | 9 s (226 tok/s) | 28 s (291 tok/s) | 18.0 | both | 36.6 GB | 128 s / 505 s |

  As first measured: `ram` 35.6 s, 42 s (49 tok/s), 46 s (184 tok/s), 10.9 tokens/s, 17.0 GB; `ssd` 28.0 s,
  74 s, 75 s, 16.0; `p2p` 9.9 s, 24 s (88 tok/s), 32 s (254 tok/s), 17.6; `helper` 2.3 s, 8 s (251 tok/s),
  27 s (301 tok/s), 17.3.

- **What bounds a batched prompt on Maya-M: the experts it stages, not its tokens.** A prompt of any length routes
  nearly every expert. On CUDA0, the 2K prompt: 31.72 GB over the bus in `ram` (17.51 out of the tier - the
  helper-owned experts, which the token path had the helper compute in place - and 14.21 from the disk), 31.74 in
  `ssd` (28.58 from the pack) and in `p2p` (the same count: the line's bucket counts the link's stage), 3.15 in
  `helper` (the helper computes its own experts' rows there). The 8K prompt: 34.45, 34.39, 34.39 and 3.92 GB (the
  first measurement: 31.73, 31.78, 31.78 and 3.11; 34.51, 34.33, 34.33 and 4.08). So the long prompts are 3 to 19
  times faster than token by token, and the 35 tokens the token path read in 3 s take 22 s in `ram` (the engine's
  default), 27 s in `ssd` and 10 s in `p2p`; in `helper` 3 s (36, 28, 10 and 2.3 s before the fix). On XS, whose
  experts are smaller and fewer outside the pools, the same first prompt of 34 tokens took 9 s in `ram`, 9 in `ssd`,
  5 in `p2p` and 2 in `helper` (6, 9 and 2 s in a second start of the first, second and fourth) against about 4 token
  by token.
  The token path reads a prompt again under `--prefill 0`. A choice by a prompt's length, in the engine, is not made
  here: it is a decision of Maya's for every build.
- The `ram` start's one decode read 13.5 tokens/s against 18.0 to 19.1 in the other three (one request in each, the
  first of its start; before the fix 10.9 against 16.0 to 17.6, and the morning's token path 17.1 and 15.1 to 17.2).
  The helper's check passes in each start (9.55e-5 and 3.75e-4 in `ram`; 9.72e-5 and 1.16e-5 in the others).
- The answers on Maya-M (`a1/patterns-maya-m.log` and `a1/patterns-maya-m-2.log` of the goal's record, both before
  the fix; `sycl/tests/known_patterns.py`, `p2p` on both sides): the engine from before this goal, token by token, passes 12 of the 15 and fails
  remainder-2027-by-7, change-word-problem and count-fruits; this one, in batches, passes 11 of 15 in two starts, the
  same eleven word for word the reference's. Lost in both: count-primes-10-to-30, "11" against "11, 13, 17, 19, 23,
  29". On XS the same pattern passes token by token and fails in most batched starts - one of the three counting
  patterns the kernel-on path fails - and on Maya-M the same, now that its prompts take that path. On the fixed engine
  a third comparison (`a1/patterns-maya-m-fix.log`, 20:38 UTC) gave the same: 11 of 15, the reference 12, the eleven
  word for word, count-primes-10-to-30 lost; the port's slowest answer 25.5 s.

- **Measured again: XS beside the helpers, on the fixed engine** (the evening; three starts of `ram` and `ssd`, five
  of `p2p`, two of `helper`; `a1/facts-table-xs-fix.txt`, `-fix2.txt`, `-fix3.txt`, `-fix4.txt` and
  `-interleave.txt`; item 29's table is the day before's, on the engine before the kept expert):

  | `helper_prompt` | tier pinned | memory after the start | decode, 512 tokens | 2K prompt | 8K prompt | needles | known answers |
  |---|---|---|---|---|---|---|---|
  | `ram` | 35.63 GB (7038 slots) | 17.7 to 18.0 GB | 20.9, 24.9 and 27.8 tokens/s | 13 s (12 in the first start) | 20 s (22 in a third) | both | 12 of 15 |
  | `ssd` | 5.97 GB (1176 slots) | 47.7 to 47.9 GB | 23.2 and 27.3 | 27 s | 29 s (30) | both | 12 of 15 |
  | `p2p` | 5.97 GB | 47.5 to 47.8 GB | 23.8 to 27.4 | 13 s | 20 s | both | 12 of 15 in five starts |
  | `helper` | 5.97 GB | 45.6 to 45.8 GB | 26.4 and 26.0 | 7 s | 24 s (25) | both | 12 of 15 in two starts |

  The day before's rows (item 29; the same warm order as the fix): `ram` 28.0 tokens/s, 13 s, 20 s, 13 of 15; `ssd`
  24.4, 27 s, 29 s, 13 of 15; `p2p` 27.9, 13 s, 20 s, 13 of 15; `helper` 26.5, 7 s, 22 s, 13 of 15 (12 in a first
  start). On the narrow lead a 2K prompt's chunk: 7.8 s in `ram`, 12.9 in `ssd`, 8.0 in `p2p` and 3.3 in `helper`
  (7.9, 13.0, 8.5 and 3.2). The helpers hold 2794 and 3068 experts, 13.99 and 15.67 GiB (2792 and 3068, 13.98 and
  15.67). The prompts and the decodes are level with the day before's rows.

  The known answers, counted by a script over every start's `answers.json` (twenty starts with the patterns):
  `count-words` ("14") and `count-fruits` ("6") fail on this batched path in all twenty. `count-primes-10-to-30`
  passes or fails by engine: the day before's engine (cc2e4d2aff66) 4 of 4 (`ram`, `ssd`, `p2p`, `helper`); the
  engine from before this goal (e01513e39479, the identifier order) 4 of 4 this evening; this tree before the fix
  (the identifier order) 2 of 3 (its `p2p` of the afternoon "11"; `helper` and p2p-keep-test "6"); the fixed engine
  (af8580f1dd40) 2 of 9, `helper` twice "6" and "5" or "11" in five starts of `p2p` and one each of `ram` and
  `ssd`. In `helper` the fixed engine loses `remainder-2027-by-7` in both starts ("1"; it passes in the other
  eighteen): the pattern this model holds weakly in `helper` (item 29: sampled twenty times at temperature 1, 4 came
  7 and 8 times in the other modes and not once in `helper`).

  The alternating run (`a1/xs-interleave.sh`, 20:49 to 21:19 UTC: D F F D D F F D, `p2p` with the patterns, D =
  engine-before-g011, F = the fixed engine): D 13 of 15 in four starts (24.1, 27.6, 23.8, 27.7 tokens/s; 13 s at
  2K; 20, 20, 22, 20 s at 8K), F 12 of 15 in four (23.8, 27.3, 27.1, 27.3; 13 s; 20 s) - two orders of the seventy
  if the engines were alike. So this line's engine and the engine from before it do not agree on one weakly held
  answer in `p2p` on XS. The two binaries differ by the merge of main, the two steps and the fix, and which of them
  moves that token is not told apart here; this tree before the fix failed it in its one start in this mode. A road
  from the warm order to a decode's numbers is measured: with the order wrong the processor lane took 103 of a
  token's experts against 66, in 52.7 against 36.7 ms (`a1/bench-abba-new-4.engine.log` against
  `a1/bench-abba2-new-4.engine.log`), and the host's products are not the GPU kernel's. In the runs with helpers the
  engine prints no such counter (the bench alone prints `glm stat`).

**The landing (on 967baa55, 2026-12-06 - the fix of the warm order with `main` at v1.2.4 merged in; the gates on eee96e06 and on 83e018f4 before it were superseded).**

- Maya's Python suites on this tree beside `main`'s own at v1.2.2 (a throwaway checkout of 2d09df1a): `serve` 1612
  tests and `tools` 1800 fail exactly the three `main`'s own fail (1568 and 1777 tests):
  `serve.test_telemetry.ReaderProcess.test_a_crash_says_its_last_words`,
  `test_maya_hip.HipSetupTests.test_first_run_without_backend_picks_hip_on_an_amd_only_pc` and
  `test_setup_hy4.Fit.test_the_step`. Run again on the merged tree beside `main`'s own at v1.2.4 (`a1/pysuites2-status.log`):
  the same three, the same counts (1612 and 1800 against 1568 and 1777), none on this tree alone. DeepSeek's engine was
  linked apart for the first gate's tree (16:17 to 16:46,
  exit 0); the gates since link every executable themselves, DeepSeek's engine included.
- **A defect of the last goal, found behind the two-card decode and fixed (the line's fourteenth commit).** The
  first series of this landing decoded at 13.8 to 15.8 tokens/s for both of its engines, under the 15.2 to 17.3 of
  2026-12-05. The saved engine of that day (G001's `engine-f6b6c4a6/maya`, the first merge's binary) run beside this
  tree's in a balanced order - new, saved, saved, new - read 15.7 and 15.4 tokens/s against 16.4 and 16.6, the prompts
  level, the drafts' acceptance alike. The engines' own lines told it: a VRAM hit rate of 71.05 against 81.29 % on the
  first decode after the warm-up prompt, then 73.3, 75.7, 74.7 against 75.4, 78.2, 74.6 %, and the warm-up prompt
  staging 3036 experts against 2966 - as many experts in VRAM, not the same ones. The cause: `fast_warm_order()`
  (glm_fast_path.cu; de9c908b moved the warm's order into it) lost the two lines that put the expert profile's pairs
  first, and with `--expert-profile` the pack's prior file is not read either. Every start with a profile - the
  setup's shipped one included - warmed its tiers in identifier order from that commit to the fix, and every table
  measured in between (item 29's included) was measured so. The fix: the two lines back, and the engine says at its
  warm-up which order its tiers filled in (`glm fast: CUDA0 the tiers fill in the expert profile's order`);
  `sycl/tests/cold_starts.py` reads it and fails a start whose engine loaded a profile and filled them in any other
  order. With the fix, the same balanced order: 16.9 and 17.0 against 16.0 and 17.0 tokens/s, and the counters from
  token to token those of the engine from before the defect, counter for counter (81.29 % on that first decode, then
  75.43, 78.19, 74.64 %; the same RAM fetches, promotions and processor-lane experts at each answer). The tables of
  this item are the fixed engine's; under each stand the rows it replaces - Maya-M's measured with the defect, XS's
  the day before's, on the engine before the kept expert.
- **The paired series** (XS on two B60s without helpers, Maya's bench, three starts a side interleaved, each start's
  engine read from the process that ran it; decode / 2K / 8K, tokens/s): the engine from before this line's two steps
  (the last goal's gated binary e01513e39479, the defect in it) against the fixed engine (af8580f1dd40), old, new,
  old, new, old, new - before 14.7 (14.6 to 16.7) / 156 / 381, 15.4 (15.1 to 15.9) / 161 / 394, 15.5 (15.0 to 16.8) /
  160 / 387; new 15.9 (15.2 to 16.7) / 156 / 387, 17.4 (15.9 to 17.5) / 157 / 396, 17.1 (16.2 to 17.9) / 157 / 385.
  The fixed engine above in all three pairs (8, 13 and 10 %), the prompts level; the medians 15.4 / 160 / 387 against
  17.1 / 157 / 387. As first run that afternoon, before the fix and the defect in both engines (eb7ae8e81555 the new
  one): before 15.6 / 162 / 397, 14.7 / 150 / 365, 13.8 / 148 / 363; new 15.8 / 154 / 385, 13.9 / 145 / 358,
  13.9 / 148 / 363 - two engines alike under the same defect, in a session that fell from start to start for both. It
  was that series, both under the 15.2 to 17.3 of 2026-12-05, that sent the search after the cause.
- **The gate on 83e018f4, superseded by the one on this tree below** (21:19 to 22:00 UTC; exit 0; `a1/gate-status.83e018f4.log`, the first gate's kept as `gate-status.first.log`):
  the build of every executable, DeepSeek's engine included, exit 0 at 21:48:49 in 10 steps - and the GLM engine after
  it `af8580f1dd40`, the binary the day's measurements used, byte for byte (DeepSeek's `261fcb7267d8`); the pipeline's
  selftests 3 of 3; the port's three tests (`copy_lane_test`, `elapsed_ms_test`, `kda_chunk_parity`) and DeepSeek's
  three on each B60, 3 of 3 each, the three's sixteen lengths right on both; the label `sycl_glm` 15 of 15 on each
  B60, `mmq_parity` with IQ3_S among them; the hand-over with both cards named; two 8K prompts with every setting on
  answered with status 200 in 41.5 s and 30.7 s - and once more, after the QA had read the pack again, in 16.8 s and
  15.2 s (`a1/gate-all-x8-again`; the engine's lines: 543 and 588 tokens/s, level with the first gate's 442 and 589).
  The slow pair is told by the engine's own lines: the second prompt held the card 14.8 s against 14.6 s at the first
  gate and waited as long again for its experts - the pack was no longer in the page cache after the evening's Maya-M
  loads. The first request of a start is another extra that comes and goes: 41 s for a 15-token prompt in two starts
  of the fixed engine that evening, 26 s of it before the chunk's first kernel (`a1/gate-all-x8/engine.log`,
  `a1/gate-patterns-only-x8/sycl.server.log`); in six fresh starts with the two engines alternating
  (`a1/first-request-status.log`) it took 4.5, 4.4 and 4.4 s on the engine from before this line and 3.8, 4.2 and 3.8 s
  on the fixed one, the warm ones 0.3 to 0.8 s: level, and 100 ms less on the card with the fix (3135 to 3169 against
  3232 to 3301 ms). The known-answer patterns against the engine from before this line, each as a server under the same settings,
  run into clean directories after the gate (22:04 to 22:22 UTC; `a1/gate-again-status.log`, `a1/gate-wordwise.py` on
  `gate-patterns-*`): with the port's settings on the x8 card 12 of 15 against 12, with everything on the x8 card 12
  of 15 against 12, with everything on two B60s 13 of 15 against 13; none lost in any of the three, the same counting
  patterns wrong on both engines; the answers word for word the same in 12, 10 and 11 of the fifteen, the others
  generated programs worded differently with both passing. The gate's own three comparisons had started no engine:
  `known_patterns.py` found the first gate's answer files in its directories and resumed from them - three
  comparisons that start two engines each, stamped a second apart; the script clears the directories now, and the
  first gate's are kept as `gate-patterns-*.first-gate`. The QA of both engines through the server: 21 of 23 for GLM
  and 21 of 23 for DeepSeek, the two that fail being the same two as at the earlier gates - checks of this branch's own,
  written before `main` changed the behaviour they expect (`cli-help`: the `--backend` list, which gained `intel`;
  `adv-empty-messages`: an empty `messages` list, which the server now refuses with 400).
- **`main` at v1.2.4 merged in after the fix (967baa55, the line's fifteenth commit).** The landing stopped at its guard
  on main: origin's had moved to 5baf9f1a (v1.2.4) from the 2d09df1a (v1.2.2) the line had merged. Main's v1.2.3 and
  v1.2.4 - speed for Qwen4-35B-A3B on maya-qwen4moe, 28 commits - are 41 files under `src/qwen4moe`, with `VERSION`,
  `CHANGELOG.md` and `tools/qwen4/gpu_compile_check.sh`; none of them among the sources the port twins (99 named by its
  122 twins and 7 more in its migration script), so no twin moves. The changelog's entry was resolved by hand above
  v1.2.4's and v1.2.3's; Maya's parity inventory is clean on the merged tree without rewriting (117 rows, 1739 items).
  `ninja -n` on it lists a configure step and twelve links, so the gate was run again on this tree - and its build's GLM
  engine came out `af8580f1dd40`, the gated engine of 83e018f4 byte for byte (`a1/engine-83e018f4/maya`, `cmp`): the
  engine every table of this item ran on. DeepSeek's engine links to another hash with each commit (its build id).
- **The gate on this tree** (22:38 to 23:36 UTC; exit 0; `a1/gate-status.log`): the build of every executable,
  DeepSeek's engine included, exit 0 at 23:08:16 in 13 steps, 0 errors, and the GLM engine after it `af8580f1dd40` -
  the binary the day's measurements used, byte for byte (DeepSeek's `d36086cbef6d`); the pipeline's selftests 3 of 3;
  the port's three tests and DeepSeek's three on each B60, 3 of 3 each, the three's sixteen lengths right on both; the
  label `sycl_glm` 15 of 15 on each B60 (23:11:21 and 23:12:48); the hand-over with both cards named; two 8K prompts
  with every setting on, status 200 in 15.8 s and 15.1 s - the first gate's were 20.4 and 15.2 s, and the superseded
  gate's 41.5 and 30.7 s with the pack out of the page cache. The known-answer patterns against the engine from before
  this line, each as a server under the same settings, both engines started in each (no side resumed from old files;
  six minutes a comparison; `a1/gate-wordwise.py` on `gate-patterns-*`): with the port's settings on the x8 card 12 of
  15 against 12, with everything on the x8 card 12 of 15 against 12, with everything on two B60s 13 of 15 against 13;
  none lost in any of the three, the same counting patterns wrong on both engines; the answers word for word the same
  in 11, 11 and 11 of the fifteen, the others generated programs worded differently with both passing. The QA of both
  engines through the server: 21 of 23 for GLM and 21 of 23 for DeepSeek, the two that fail being the same two as at
  the earlier gates (`cli-help`, `adv-empty-messages`: checks of this branch's own, whose expectations `main`
  changed).

### 31. The dense products are Q6_K; the one-column Q6_K mat-vec read in coalesced loads (2026-12-07)

Asked on 2026-12-07, after item 30: "i feel like the decode performance with 4 gpus and basically all experts in vram (0.1
promotions/token) should give better speed then what it currently does. Maybe the MI50 kernels need more optimization
like castagna-veloce?"; then "you can stop the server. Then please debug why the dense products are slow and fix it."
Made in the branch `glm-swap-to-ram-and-iq2-xs-prompts` of the prefill worktree: `sycl/native/mv_q6.cpp`,
`sycl/include/maya/sycl_mv_q6.hpp`, `sycl/tests/mv_q6_parity.cpp`, the library `maya_sycl_mv` and its rule in the tool,
uncommitted.

**What the dense marks are.** A decode position on Maya-M on two B60s (the layers split at 24, two MI50 helpers in
link mode, `--parallel 2`), the engine's own profile, the kernel off: the first card 27.9 ms of stream time a
position, the second 34.7; the mat-vec marks (the projections and outputs of the linear-attention and the attention
layers, the dense FFN, the router and the shared experts) 14.5 ms on the first and 21.1 on the second, 57% of the two
cards' 62.6. 11.0 of those are not what they look like (the paragraph on the second card's `dsa_proj_mv` below). The
weights are **Q6_K**: 210 bytes a block of 256, 0.82 a weight - 2.81 GB read by the first card's mat-vecs a position
and 2.46 GB by the second's, besides the draft block's and the two heads of 508 MB each.

**The cause.** The twin's `mv_kernel_t<14>` (the one-column Q6_K job; the engine's dense jobs are all of type 14 - at
the door's entry, under the debugger: the projections 4096 to 8192, the outputs, the dense FFN, the attention
projections, the shared experts, the head 4096 to 154880) has a lane read its own slice of every block: four bytes of the
low nibbles and four of the high bits as two 16-bit loads each, two scale bytes, a half, and for each of the slice's two
terms four activation bytes and a half. Every load of the row is 32 addresses 4 to 64 bytes apart: nine sectors for 210
bytes. The head's 508 MB read at 226 GB/s (2303 us) and the three projections of 8192 rows x 4096 (82.5 MB) at 362 us a
layer on the second card. The card reads 508 GB/s at the pins and a coalesced row of real bytes at about 430.

**A wrong reading cost most of the day, and is the reason the first kernel was not this one.** The ninth field of a
line of the pack's `index.txt` was read as the tensors' type: `8`. It is not a type code. On that a Q8_0 kernel was
written, checked bit for bit against the twin's `mv_kernel_t<8>` on 252 shapes and timed at 1.16 to 1.41x it; the
engine built with it measured the same with its setting on and off (475 against 484 us a `kda_proj_mv` layer), its
door declining all 400 batches the debugger saw. The model's shards say Q6_K for `blk.44.attn_output.weight` and
`blk.44.ffn_gate_shexp.weight`, and the engine's own line (3.53 GB of dense weights on the first card) is a Q6_K
total. The Q8_0 kernel is out of the tree: nothing Maya-M runs reaches it.

**The kernel** (`sycl/native/mv_q6.cpp`, a row a warp, the door `mv_q6()` in `sycl_mv_q6.hpp` asked by the twin's `mv`
before its own kernel, `MAYA_SYCL_MV_Q6=0` keeps the twin's). The lane keeps the twin's slice of every block (its 8
weights, ascending) and the sums in the twin's order, so the output is the twin's bit for bit. The slice's fields are
loaded where they lie: the low nibbles a lane an aligned word (the 32 lanes cover the block's 128 bytes once), the high
bits a word two lanes share, the scales and the block's scale bytes inside the block's last sector. A block is 210 bytes,
so every other block of a row starts two bytes past a word boundary; there the lane loads the aligned word holding the
top of its field and takes the bottom from a neighbour's by one shift of the sub-group (a 32-bit load off its alignment
is not an option on this card). Three findings made the rate:
- the signed values as the twin's form for the cards without dp4a makes them, `(q + 0x60) ^ 0x80` a byte: the same
  integers as the per-byte saturating subtract of 32, two operations in place of the helper's conversions. The helper kept
  the kernel at 1.26x the twin's; this form 1.65x;
- the twin's `sumf += d8 * (...)` is one statement, and the port's flags let the compiler fuse it: the kernel writes the
  fused multiply-add itself there, and keeps the block's product and the row's sum separate, as the twin's are. Separate
  operations in that term differed in the low bits of a third of the rows;
- two blocks an iteration (a block at a word boundary, then one two bytes past it): 1.65 to 1.67x. An 8-byte load for the
  two scales was 0.4x (two bytes off its alignment every other block); two 16-bit loads in place of the word and the
  shift 1.49x.

**Measured beside the twin's kernel in one process** (random blocks with the blocks' layout, one Arc Pro B60, the port's
own source against the twin's kernel copied beside it): the head, 154880 rows x 4096 (508 MB), 2303 against 1376 us (226
against 378 GB/s), 1.67x; 4096 x 12288 (the dense FFN), 234 against 130, 1.80x; 1536 x 16384 (the attention's second
projection), 208 against 116, 1.79x.
**In the engine** (Maya-M on two B60s with an MI50 beside each, the layers split at 24, `--parallel 2`, the engine's own
profile, 420 tokens of a list of integers, two runs each interleaved, the setting off and on; the two runs agree to a
hundredth of a millisecond): the dense marks a position on the first card 14.5 against 10.5 ms, on the second 11.7 against
8.5 besides the draft block's mark (the next paragraph): 7.2 ms of kernel time less a token, 27% of the dense products'.
A layer on the first card: the linear-attention projections 434 against 299 us, their output 157 against 128, the
attention's output 240 against 173, its first projection 107 against 75, the dense layers' gate and up 349 against 233,
their down 183 against 129; the router and the shared experts' mat-vec 79 against 61 us. The card's stream a position:
27.9 against 24.0 ms on the first card, 34.7 against 33.7 on the second. The parity program, each card alone, the same
three projections in one batch: 368 against 247 us on the first card, 508 against 331 on the second (1.49 and 1.53x), the
head 2365 against 1457 and 2440 against 1469 (1.62 and 1.66x). In the engine both kernels run about a fifth slower than
in that program on the same shapes; by the trace the port's kernel itself takes 235 us on that batch in the engine (352
GB/s), and the mark's 249 us also holds the twin's kernel for the three small BF16 jobs of the same batch.
**Unprofiled, three runs each interleaved, the same engine:** 39.64 against 35.43 ms a token by the engine's clock (the
runs 39.61 to 39.69 and 35.41 to 35.60), 25.2 against 28.2 tokens/s; 417 of 418 drafts accepted in every run. The stream
gained 7.2 ms of kernel time and the token 4.2 ms: the two cards run one behind the other and the second one idles 2.2 ms
longer.

**The second card's `dsa_proj_mv` is not a stall of the projections, and it is not all the projections'.** The mark was
read as a wait of 2.3 ms before each of that card's five attention layers (10.4 of its 38.9 ms a position). Three
readings were tried and measured away on the engine from before, each profiled: the drafter's staging copy to the host
(its staging in card memory, `MAYA_GLM_DFLASH_GPU_STAGE=1`: the mark 12.1 ms a token, as before); the draft queued from a
thread of its own (`MAYA_GLM_DFLASH_AHEAD=0`: 11.4); drafting off (`MAYA_GLM_NO_SPEC=1`), which leaves the fast path
altogether - the host reads the experts from RAM, 303.5 ms a token against 56.8 - and so compares nothing. The trace under
l0shim, read at the card's clock (52.08 ns a tick; read as nanoseconds it is 52 times too fast), shows the round on that
card: **one** trunk position (21 layers and its vocabulary head), then the draft block's step, a whole attention layer with
its own experts and its own pass through the whole head. The draft block (the NextN block, layer 45) sits on the tail card,
is an attention layer, and its step calls the trunk's `fast_dsa`, which sets the same mark. So of the mark's 11.0 ms a
position the trunk's five layers are 0.35, and the rest is the block's mark: it begins where the position's last mark ended
and carries what runs on the stream up to the block's projections - the position's head (2.26 ms in the twin's kernel by the
trace), the argmax, the block's embedding, its input kernel and its projection, about 2.7 ms of work - and the stream's idle
while the host is behind. A profiled round is 42% longer than one without the profile (56.8 against 39.8 ms a token), and
the difference lands here: about 8 of the 10.7 ms the block's mark shows a round. Nothing waits in a kernel there. The
depth is one draft a round by the engine's own account (418 drafts, 417 accepted, on this prompt), one token a trunk
position (404 to 406 positions for 420), and a faster decode on this setup is a round with less in it (two whole heads a
round on the tail card; the tail's layers wait for the first card's hop; the profile's stream time covers about three
fifths of a profiled round), not a shorter mark. The block's two heads and its projections are Q6_K too: the kernel takes
them with the trunk's. With the kernel on the trunk's work in that mark fell with the rest and the mark grew: 9.4 against
11.6 ms a position, 2.2 ms more idle while the host is behind, so the second card's stream gains 1.0 ms a position where
its kernel time fell by 3.2.
**Verified.**
- `mv_q6_parity`, each card alone, on the tree's build: 280 shapes of one job and three batches of three bit for bit the
  twin's kernel's, the output buffer moved, the door's word held (a job of 384 inputs and a Q8_0-typed job declined with
  `done` untouched and the others of their batch taken; the setting at 0: nothing taken; a skip flag of 1: nothing launched,
  the job marked done); passed with 0 failures on both cards. The program's first run died in its last check - a flag of
  mine allocated on the device and read on the host by the door - after its 280 shapes had passed without a printed line;
  fixed, the program built again in 789 s, the engine untouched.
- Teacher-forced, the engine, 600 positions of a passage: the logits with the kernel off, on, off and on - 0 bits and 0
  argmaxes different in every run, KL 0; the kernel's line in the engine's log in the two on runs only.
- The known-answer patterns against the engine from before the goal: 11 of 15 on both, the same 11, the same text in all
  11, none lost, none gained (the four both fail are the reference's own: remainder-2027-by-7, change-word-problem,
  count-primes-10-to-30, count-fruits).
- The tool: its pass over every twin changes 0 files; its 171 tests pass. A whole build of `build-sycl-aot` from the
  changed header: exit 0, 0 errors, 1811 s - the engine, DeepSeek's engine and every test program relinked.
- The port's card tests: green on each card - the pipeline's three selftests, `mv_q6_parity` alone again (0 failures; the
  three projections 1.47 and 1.55x the twin's kernel, the head 1.62 and 1.58x), the port's label of 16 tests 16 of 16,
  DeepSeek's three of 3.

**Not done.**
- Half of the dense marks' stream time is not there to take, and the target of the day's work was read off two wrong
  numbers (Q8_0, 508 GB/s): the marks went from 35.6 to 30.6 ms a token, 14%. What is left in them with the kernel on:
  19.0 ms of kernel time a token, 5.27 GB of weights at about 277 GB/s on average. The kernel's duration in the engine
  (the trace of the final engine): about 13 us a launch and 372 GB/s - 82.6 MB in 235 us, the head's 508 MB in 1379 us.
- The kernel reads at 378 GB/s against the 420 to 445 of a plain coalesced stream, and the rest of that gap is not to be
  had from its schedule (the bench, the head's shape, one process each): the same loads with the arithmetic taken out
  read at 381 to 385; issuing both blocks' loads before either is computed made it slower (1519 us, and 1548 with four
  blocks, against 1375), and a copy that only carries those extra paths ran at 1499. All bit for bit the twin's. A block
  is 210 bytes, seven sectors; at the stream's rate less the sector overhead that is about where the kernel stands.
- What a round holds on the tail card, the card that sets the pace (the same trace): about 24 ms of kernel time - the
  port's dense kernel 11.0 ms, the twin's for the small BF16 jobs 0.5, the card's own experts 7.0, a spin-wait for the
  host 1.7, the attention about 3 - in a token of 35.4 ms: about 11 ms a round is no kernel's work, the spin-wait kernels
  for the host and the helper (`moe_cpu_wait` and the like: about 4.5 ms a position by the profile) and the gaps between
  launches. The engine's own counter is no guide: an unprofiled run of the final engine with the engine's fdinfo sampled
  four times a second (`busy.py`) reads one card's compute engine 100% busy and the other's 92 to 96% through the decode,
  the first of them with kernel work for under half of each token. The dense products are 11.0 of those 24 ms; the rest
  of the token is not theirs.
- The pipelined draft is what keeps the two cards busy at once (the head card runs position q+2 on the draft token while
  the tail finishes q+1), so one token a trunk position is its design. Its price on the tail card is the draft block's
  step: a whole attention layer and a second pass through the whole head (508 MB, 1.39 ms a round). Maya's `fast_mtp`
  drafts over a draft vocabulary (the head's rows for 64% of it, fewer by `MAYA_GLM_MTP_DRAFT_VOCAB=<K>`) on three or
  more parts and on one GPU; on a two-part split the pipelined decode asks for nothing and the draft reads the whole
  head. Not changed here: the engine's rule, not a kernel's.
- The first card's `kda_proj_mv` moved between 314 and 495 us a layer from run to run with the same kernel (the card's
  clock): comparisons are within one run.

### 32. The experts a token reads from its own card: the signs read from tables, every warp of the down kernel at work (2026-12-07)

Asked on 2026-12-07, after item 31, through the question tool: "Next step: The card's own experts". The goal took the
lead card's own expert marks for about 7 ms of 24 ms of kernel time a token (29%), read at about 70 GB/s, and asked for
the cause, a kernel in the port, the marks cut by a third and a decode measurably faster - and, before any kernel, that
figure confirmed on the engine's own jobs. Made in the branch `glm-swap-to-ram-and-iq2-xs-prompts` of the prefill
worktree: `sycl/native/moe_experts.cpp`, `sycl/include/maya/sycl_moe.hpp`, `sycl/include/maya/sycl_q6_row.hpp` (the Q6_K
row dot, moved out of `mv_q6.cpp`, which now reads it too), `sycl/tests/moe_parity.cpp`, the library `maya_sycl_moe`, and
the doors' rule in the tool, uncommitted.

**The premise, corrected.** See "The premise as it stood" below: the marks were 6.47 ms of 24.0 on the first card
and 5.86 of 35.2 on the second, which sets the pace.

**What the jobs are.** Under the debugger at the two launchers' doors (3000 calls): `moe_gate_up` with IQ2_S rows
(type 22) 1467 times and `moe_down` with IQ3_XXS rows (18) 1187 times and IQ3_S (21) 280 times, all 4096 inputs and 2048
h values, the plan eight slots long (four for the draft block's experts), `down_off` 5373952. About three of the eight
slots hold an expert. The gate/up launch also carries the shared expert's down rows (Q6_K, 2048 x 4096): the twin
computes them in an extra row of work-groups while the routed experts' run. Thirty-three calls of each launcher are of
other types (11 and 12, the draft block's experts): the door leaves them to the twin.

**The cause.** The twin's dots. Timed alone with the engine's shapes (the twin's kernels copied beside the port's and
launched plainly, one Arc Pro B60, 2026-12-07): at three resident experts of eight the gate/up kernel 154 us and the
down kernel 144, 86 GB/s for the two where the card reads 420. The same kernels with their sign arithmetic taken out
and nothing else: 79 and 81 us; with the codebook lookups taken out instead: no change (154 to 243 and 144 to 222 by the
card's clock, as the twin's own). So the signs are the cause: dpct gives every byte of a codebook value its sign through
a byte-wise compare and a byte-wise subtract, several instructions for every four weights, and the kernels are bound by
them. The down kernel loses more on top: the twin gives a warp one expert slot, so with three of eight slots resident
five of its eight warps stand at the barrier.

**The kernel.** `native/moe_experts.cpp`, two kernels behind two doors (`sycl_moe.hpp`) that the twin's two launchers
ask right after their first statement (a `replaced()` rule in the tool; `python3 sycl/tools/fixups.py` puts it into the
twin, a second run changes nothing, the tool's 171 unit tests pass). A lane keeps the twin's slice - a 32-weight part of
each of its rows, the parts ascending - and adds in the twin's order, so the sums are the twin's. The signs are read,
not computed: IQ2_S's and IQ3_S's sign byte names both of its masks in a 256-entry table of local memory (one read for
eight weights), IQ3_XXS's sign nibble is folded into a 16 KB table the work-group builds from ggml's own (a code byte and
a nibble are 12 bits), so its dots read nothing for the signs. The down kernel's warp takes four output rows for every
expert of the plan in turn instead of standing for a slot that holds nothing. The shared expert's down rows are read as
the port's Q6_K kernel reads a row. What such a kernel's time follows is the count of its reads from local memory: with
the weights' reads the same throughout, 16 reads a lane-iteration's four rows came to 79 us at three experts, 32 to 121,
48 to 145 - so a dot makes two reads a code byte, and the first form (a pattern table, then a signed table: three reads)
was given up for it. Two ways measured and given up: a branch for the blocks that start two bytes past a word boundary
(both paths run with half the lanes: the kernels half as fast), and the mask table in device memory (slower than the
twin's kernels).

**Beside the twin's kernels on one B60.** The twin's kernels copied beside the port's and launched plainly, the same
weights and the same x, each pair run back to back (the card's clock moves between pairs), launch included - about 37 us
a launch in this bench:
at three experts with the shared expert fused (the engine's case), two passes, the twin's then the port's in each:

| one B60, us, launch included (about 37) | gate and up | down | the two |
|---|---|---|---|
| three experts, fused, pass 1 | 224.0 → 141.0 | 153.8 → 69.0 | 377.7 → 210.0 |
| three experts, fused, pass 2 | 233.6 → 119.9 | 143.4 → 69.5 | 377.1 → 189.4 |
| eight experts, fused (two passes) | 385.2 → 255.0, 385.0 → 257.4 | 194.4 → 177.3, 194.6 → 177.6 | 579.6 → 432.3, 579.6 → 435.0 |
| three experts, no shared expert | 185.5 → 121.4, 192.1 → 114.3 | 163.1 → 80.2, 168.8 → 75.5 | 348.6 → 201.6, 360.8 → 189.8 |
| eight experts, no shared expert | 489.8 → 305.1, 424.8 → 285.6 | 194.0 → 178.2, 194.1 → 181.9 | 683.8 → 483.3, 618.9 → 467.5 |
| three experts, IQ3_S down, fused | 220.9 → 140.5, 191.4 → 121.8 | 160.9 → 63.4, 161.9 → 64.8 | 381.9 → 204.0, 353.2 → 186.6 |
| two experts, fused | 176.4 → 104.0, 148.2 → 88.3 | 149.1 → 64.0, 124.0 → 54.6 | 325.4 → 167.9, 272.2 → 142.9 |

All seven sets bit for bit the twin's. The parity test's own timing (the twin's launcher, not a copy; each after a
second of its own launches; both cards): at three experts fused, gate and up 167.4 against 100.5 us (99.5 on the second
card) and down 138.0 against 49.9 (50.7); at eight, 358.8 against 235.8 and 177.6 against 159.3; IQ3_S down at three
experts 156.2 against 44.1.

**A bench that compared nothing.** The bench's first four runs said "BITS identical" in every set while the kernel had
two defects: a sign table wrong for every sign byte, and the codebook read at half its entry stride (a pointer to 32-bit
words stepped as if its entries were not eight bytes). The bench passed the clamp the limit 0, so every h block came out
zero and the down kernel's input with it; it wrote each block's scale a row's stride apart, so most scales were random
bytes and the outputs NaN, which compares equal. With the limit at 7 every gate and up row's sum still clamped to the
same value, which shows a sum's sign and nothing of its size. The comparison passed only once the sums sat inside the
clamp, and it showed 21,000 of 51,200 bytes differing the moment it could. The bench now refuses a dump that is all
zero, all NaN or clamped, and slices the twin by its text (a line more at the top of the twin had moved every slice by
line number).

**In the engine: the profile.** Maya-M on two B60s with an MI50 beside each, the layers split at 24, `--parallel 2`,
the engine's own profile (`MAYA_GLM_PROF=16`), 420 generated tokens, the engine from before this item (`7837c8bc12e6`)
against the new one (`c57ea12543dc`), two runs each interleaved; the medians (the two runs of an arm differ by about
0.1%):

| ms a token | first card, before | first card, after | second card, before | second card, after |
|---|---|---|---|---|
| `moe_gate_up` | 3.37 (160 us a layer) | 2.09 (100 us) | 3.01 (143 us) | 1.95 (93 us) |
| `moe_down` | 3.10 (148 us a layer) | 1.28 (61 us) | 2.85 (136 us) | 1.07 (51 us) |
| the two marks | 6.47 | 3.37 (-47.9%) | 5.86 | 3.01 (-48.6%) |
| `moe_cpu_wait` | 2.46 | 4.24 (+1.79) | 3.46 | 5.53 (+2.07) |
| the stream's time | 24.02 | 22.60 (-1.42) | 35.19 | 34.78 (-0.41) |

**The premise as it stood.** In the engine from before, the lead card's own expert marks are 6.47 ms of 24.0 ms of
stream time a token (27%), 308 us a layer over 21 layers - the goal's "about 7 of 24 ms" was close for the first card
and wrong about the card that matters: the second card's own marks are 5.86 of its 35.2 ms (17%), and that card's round
sets the pace (its `dsa_proj_mv` mark, 13 ms, is where it waits for the first card's layers, not projections' time:
item 31).

**Where the saved time went.** The marks lost 3.10 ms a token on the first card and 2.84 on the second, and the wait
for the host's experts (`moe_cpu_wait`) grew by 1.79 and 2.07: a card that finishes its own experts of a layer sooner
waits longer in the same layer for the host's part of it (the marks' order is gate and up, down, then that wait). So in
the profile the second card's stream time loses only 0.41 ms, and the first card's 1.42; the decode, unprofiled, loses
the first card's 1.42. With these kernels at 3.4 and 3.0 ms a token, most of what they freed a card spends waiting for
the host: the next lever for the decode is the host's experts, not these kernels.

**In the engine: the decode, unprofiled.** Three runs each interleaved, the engine's own clock: 35.43 against
34.00 ms a token (35.43, 35.57, 35.30 against 34.00, 34.04, 33.83) and 28.20 against 29.40 tokens/s (28.2, 28.1, 28.3
against 29.4, 29.4, 29.6) - 1.20 tokens/s more, 4.3%, no run of the new engine as slow as the fastest run of the old,
the gap about ten times either arm's spread. (The profiled runs of the same two engines came out 22.40 against 22.80
tokens/s: the profile costs about a fifth, and the token's gain is to be read unprofiled.) The 1.42 ms a token the
decode lost is the first card's stream time in the profile.

**Verified.**
- `moe_parity` on each B60 with nothing else running: 0 failures on both (`fda1ddf95855`). Its 246 cases: IQ2_S gate and
  up, then IQ3_XXS or IQ3_S down; 1 to 8 experts of a plan of 8 slots in a random order; 256 to 8192 inputs and 256 to
  8192 h values; the shared expert fused into the gate/up launch (Q6_K rows) and absent; a CPU part and none; the clamp
  at 7 and at 15; the blocks' scale large (a gate or up row's sum about 180: every h value clamps) and small (about 1).
  The h blocks, the outputs and the shared expert's rows are the twin's bit for bit through the twin's own launchers.
  The doors' word: with `MAYA_SYCL_MOE=0` neither answers true nor writes; by type and size (a call of 384 inputs, a
  Q8_0 shared expert: refused and left whole); a skip flag honoured (nothing written). Its rates are above.
- The bench on one B60: seven sets bit for bit, a comparison seen to fail first (above).
- The tool: `python3 sycl/tools/fixups.py` changes one twin (the two doors and the header); a second run, 0 files; its
  171 unit tests pass.
- The engine, built from the tree with the rule applied (`c57ea12543dc`): the profile and the decode above, each
  against the engine from before (`7837c8bc12e6`).
- Teacher-forced, 600 positions of a passage, the logits dumped and compared word for word (`kl_ab.py`): the engine
  after's are the engine before's bit for bit (`other_bits=0`, `kl=0.0`) in both of its runs that started, and the
  engine before repeated itself exactly in two runs.
- The known-answer patterns (Maya-M's 15, the configuration of item 30, against the answers the engine from
  before gave): the new engine passes 11 of 15, the engine from before 11 of 15, the same eleven with the same text in
  all eleven; none lost, none gained.
- The port's tests on each B60, nothing else running: the pipeline's selftests 3 of 3; the port's label (`sycl_glm`)
  17 of 17 on each card, `moe_parity` among them; DeepSeek's tests 3 of 3 on each card.

**Not done.**
- The gate/up kernel is bound by its reads from local memory at two a code byte; less needs another decomposition of
  the dot, not another table. At eight resident experts the down kernel is 1.1 times the twin's: its work is then a
  stream, and the twin's reads it at 133 GB/s already.
- The 33 calls in 3000 of other expert types (11 and 12, the draft block's) stay with the twin: the door is written for
  IQ2_S, IQ3_XXS and IQ3_S.
- The decode's next limit is the host's experts: with the kernels at 3.4 and 3.0 ms a token the cards wait for the host
  4.2 and 5.5 ms a token (`moe_cpu_wait` in the profile after), and the second card's `dsa_proj_mv` mark (13 ms) is
  where it waits for the first card's layers (item 31). Neither is a kernel's.
- One start of the new engine in nine today lost card 0 in the engine's own upload of the warmed expert tables
  (`UR_RESULT_ERROR_DEVICE_LOST`, 90 s into the load, before the port's kernel's first call: the fourth
  teacher-forced run). It is the only device lost in any recorded engine run of this session's evidence; the
  driver took a coredump of it that only root can read. The arm was run once more against the reference logits kept
  from the engine before: bit for bit (`kl-again.out`), no fault in the kernel log.
- The first set after an idle stretch and the card's clock: comparisons are within a run, as before.
- All of it is uncommitted, in the worktree, as asked.

## The HIP engines built from this branch and run on the MI50s (2026-12-08)

**Why.** Since the helper's link went in, nine of the engine's own sources change on this branch (798 lines against `main`,
none of them device code), and none had been compiled into a CUDA or HIP engine: the port's intercept build and the HIP
build of the helper program alone had seen them. The person chose this as the first work after the merge of v1.2.7.

**What ran.** `maya.py`'s own HIP configure (`compile_engine_hip`: `build-hip/`, Release, `MAYA_ENABLE_HIP=ON`,
`CMAKE_HIP_ARCHITECTURES=gfx906`, ROCm's `clang++`, ggml from the llama.cpp source the setup pins), from `bbabe345`, and
then everything the configure defines. The default target, which is what `maya.py` builds: 525 steps, exit 0, no error.
The configure defines 110 executables; 109 were built that afternoon, 91 by the default target and 18 more by name (the
tests and benches it marks `EXCLUDE_FROM_ALL`). The hundred and tenth did not link, and its cause is fixed in this
branch: `ds4_attention_layout_bench`, `main`'s own (its line is `main`'s, `c896e534`), has a HIP target that lists
`src/ds4/ds4_kernels.cu`, which calls `ar_host_sum` under HIP, and did not list `src/ds4/ds4_host_ar.cpp`, where the
function is - as its sibling `ds4_peer_allreduce_test` does. With that one path added, in the evening, on the tree as it
stood with the decode step of item 33 in it: the default target once more, 147 steps, exit 0, no error, 2,844 s (the
version the build file defines changed with the commit, so most objects were made again); then every executable of the
configure built by name in one command, exit 0, five relinks; and a dry run of that command afterwards holds no compile
and no link. So 110 of 110, from one tree. The decode step's source compiles under HIP in that pass.
Of the build's 7,899 warning lines two are on lines this branch added, both an unchecked `cudaFree` in a cleanup path
(`remote_experts.cpp`): left as they are.

**Measured.** GLM's HIP engine built here (`build-hip/maya`, `b3b7ee9a6c52`) against the HIP engine linked on 2026-11-27
from a tree before any of the helper work, on the first MI50, the configuration of 2026-12-02's reference runs (prompts
read in batches, the processor lane off), one after the other through this tree's server:
- Without a helper: 13 of the 15 known answers on both, the same two failed on both (`count-words`, `count-fruits`),
  none lost, and the fifteen answer texts identical.
- With the helper program beside it on the second MI50, asked of the engine itself (`MAYA_GLM_EXPERT_HELPER=link`,
  `MAYA_GLM_HELPER_EXE`; Maya's server starts a HIP config's two-GPU mode with the CUDA engine as the lead): 13 of 15
  again, none lost, fourteen of the texts the same and the fifteenth another passing program. The helper took 6,219
  experts into 31.32 GiB of its VRAM and computed 92,293 experts in 20,306 routes. With the lead's RAM tier at its
  default size the lead ended at its start: its mapped allocation for the host side's answer buffer returned "out of
  memory" with 40.66 GB pinned in shared memory beside 67 GB of the model just read, on a machine of 62 GB; with the
  tier at 26.62 GB it ran.
- In the evening, the binaries as the whole build left them after the fix (`build-hip/maya` `2494d5b225b6` and
  `maya-glm-helper` `e0722e248a13`, relinked with the decode step's source in them), the same two runs against the
  reference's answers kept from the afternoon: without a helper 13 of 15, none lost, the fifteen texts identical (66 s
  for the fifteen); with the helper program beside it 13 of 15, none lost, fourteen of the texts the same and the
  fifteenth another passing program (115 s).

**Not done.** No CUDA engine (no toolkit and no card here) and no Metal build; no HIP build for another target (upstream's
own compile-only jobs build the Qwen4 engine for RDNA targets, and the lines this branch adds are host code). The other
engines were built and not run. In a configure with the tests on, `main`'s own `tests/qwen4moe/gpu/test_backend.cpp`
does not compile (`::getpid` without `<unistd.h>`): not fixed, and outside the configure `maya.py` makes, which sets the
tests off.

## The decode's host side (2026-12-08)

### 33. A two-card decode's round is bound by one host thread: the lead's speculative pass handed to its card from a thread of its own (2026-12-08); kept as opt-in (`MAYA_GLM_SPEC_ENQUEUE_PAR=1`)

**Why.** The person's choice after the HIP build, 2026-12-08: "then carry on with the decodes host side". With the kernels of
items 31 and 32 on, Maya-M on two B60s with an MI50 beside each decodes a token in 34.0 ms (29.4 tokens/s), and item 32
named what was left: the host's experts and the second card's round.

**Where a token waits for the host.** The engine's own phase profile of a speculative step (`MAYA_GLM_SPEC_PROF=1`, the
kernel profile off; one run of 420 tokens through the server, `--parallel 2`, the split at 24), ms a step: the tail's
token waited for 2.72 | the draft 2.57 | the redo 0.27 | **the tail's pass enqueued 16.57** | **the lead's speculative
pass enqueued 10.29** | the token emitted 0.00 - 32.42 of a token of 32.75. So one host thread spends 26.9 ms of a 32.75 ms
token handing the launches of two passes to two cards, one after the other: 0.63 ms a layer on the tail's side, 0.34 on
the lead's. By the device's own events a pass is 22.97 ms on the lead card and 20.28 on the tail's (each from its first
record to its last, a wait for the other card or for the host included), and the lead's card stands idle 9.69 ms between
passes. The thread is at work, not waiting: its state read running in 97 of 100 samples while it decoded (`perf` cannot
attach to the engine on this machine - `perf_event_paranoid` is 2 and the engine is the server's child - so its threads'
states were read from `/proc` instead). From the code (`decode_spec`, `src/core/glm_fast_path.cu`, the branch for a split
of two parts): each round the host takes the tail's token, waits for the draft (the draft block and the whole head, on the
tail's card), enqueues the tail's next pass (`spec_tail`: a sync of the tail's stream, a wait on the lead's hop event, its
layers, the head, the argmax), then saves the lead's recurrent state and enqueues the lead's next speculative pass
(`spec_head`: a sync of the lead's stream, its layers, the hop to the tail's card). No pass can start a layer earlier: a
layer's experts are computed by the helper from a plan the host writes when it enqueues the layer (`fast_moe_experts`),
and the port launches the layers directly (the graphs are off since 12-01, entry 2). The two passes are nearly equal on
the device, so moving the split gains nothing.

**The step.** `MAYA_GLM_SPEC_ENQUEUE_PAR=1`, off by default, a split of two parts only: the lead's next speculative pass -
the state backup, the speculative flag and `spec_head` - is enqueued from a thread of its own while the main thread
enqueues the tail's pass, and joined before anything is reported; what that thread throws is thrown again on the main
thread. Nothing is computed elsewhere: the tail's pass reads the lead's hop slot of the position before (the slots are by
position parity, the two of a round different), the lead's enqueue records the other slot, and the backup and the flag
are the lead's own. The lead's enqueue opens with a wait for the lead's own previous pass; with the setting on that
wait is the thread's, beside the tail's enqueue, where before it was the main thread's after it. The skip flag the heavy
kernels read under `MAYA_GLM_SPEC_CANCEL` is one per thread in Maya's source and in the port, as the pipelined window's
enqueue threads need. **The ceiling, written before the build:** the smaller enqueue, 10.29 ms of 32.75 (31 %), if nothing
else moved; the round then tends to the longer of the two chains, the tail's and the lead's: 24 to 28 ms by arithmetic,
36 to 42 tokens/s.

**Measured.** The engine `67b18405afd7` (built from the tree with the change; the one before it `c57ea12543dc`),
Maya-M on two B60s with an MI50 beside each, `--parallel 2`, the split at 24, the kernels of items 31 and 32 on in
both arms, one engine and the setting the only difference, 420 tokens of a list of integers through the server, the
engine's own clock, three interleaved runs a side (off, on, off, on, off, on), 16:13 to 16:29 UTC, each run placed by
its engine log's clock and every one between the end of the agent's turn (16:04:00 UTC) and its next cell (18:36:12
UTC), nothing of the agent's beside them:

| ms a token | run 1 | run 2 | run 3 | the median | tokens/s |
|---|---|---|---|---|---|
| the setting off | 33.084 | 32.862 | 32.730 | 32.862 | 30.4 |
| the setting on | 27.241 | 27.263 | 27.812 | 27.263 | 36.7 |

Every run with the setting on is below every run with it off, by at least 4.9 ms; the median 5.60 ms less (17.0 %),
a fifth more tokens a second. The arms' spreads are 0.35 and 0.57 ms; the quiet band of one binary in this
configuration was 33.87 to 34.18 the same morning (the gate of the merge of v1.2.7). The ceiling written before the
build was 24 to 28 ms: 27.26 measured.

**The round with the setting on** (`MAYA_GLM_SPEC_PROF=1`, 28.42 ms a token profiled): the host waits 9.91 ms for the
tail's token (2.72 before) | the draft 2.57 | the redo 0.27 | the tail's pass enqueued 13.62 (16.57 before) | the
lead's, joined, 1.71 (10.29 before). So the host's own work in a round fell from 29.7 to 18.2 ms, and what it got back
it waits: the round is bound by the tail card's chain now. The lead's card: 24.89 ms of device time a pass with
3.42 ms idle before it (22.97 and 9.69 before); its enqueue opens with a 2.06 ms wait for its own previous pass, which
the thread reaches 9.4 ms earlier in the round than the main thread did.

**Verified.**
- The fifteen known-answer patterns on the two cards with the setting off and on, one engine: 11 of 15 both ways in
  the comparison of the card work, none lost, the same four failed on both, and the fifteen answer texts identical
  (`G015 a0/host-side/patterns2-judge.out`). The same comparison as the tree's own test, `sycl/tests/enqueue_par.py`,
  on the same engine at 19:41 to 19:48 UTC: exit 0, 12 of 15 both ways - a counting pattern that fails in one engine
  run and passes in another, the same on both arms of each - and the texts identical again.
- The seven 420-token answers of the profile and the bench: one text (one digest), 417 of 418 drafts accepted in
  each.
- The teacher-forced logits were not compared, on purpose: the dump drives the plain single-position forward and
  never enters the two-card loop, so it reads the same whichever thread hands a pass over.
- The twin made by the translator, never by hand: `migrate.sh` over the one source, the twin alone changed, its diff
  against the committed one the translation of the change; the repair tool over the whole tree, 0 files changed; the
  pipeline's selftests 3 of 3.
- `sycl/tests/enqueue_par_test.py`, 8 tests; the map's 30 (`tools/test_qwen4_parity.py`); `parity_inventory.py
  --check` clean, the setting in the row `sycl-port-internals` (1746 items).
- Not run for this step: the port's label on each card and the rest of the gate. No kernel changed; the gate runs on
  the next merge.

**Not done.**
- Off by default, and measured on the port only: on a CUDA build a launch costs microseconds, so the step has
  nothing to hand over there, and it was not tried.
- What bounds the round now: the tail card's chain - its pass behind the lead's hop and the draft, the host waiting
  9.9 ms of 28 for its token - and the handing itself is still dear: 13.6 ms for the tail's pass, 9.1 for the lead's.
  Either the handing gets cheaper (launches batched where no wait for the host stands between them) or the tail's
  chain gets shorter; neither is designed.
- A thread is started and joined every round (about 420 times in a 420-token answer); its cost is inside the 1.71 ms
  the join measures.
- With the setting on: one prompt (a list of integers) and the fifteen patterns. Nothing longer, and no two
  conversations at once.

## `main` at v1.2.8 merged in; the gate of the merged tree; the graphics compiler's code (2026-12-08 and 2026-12-09)

**Why.** v1.2.8 landed while the day's work ran, and the person chose to merge it after the decode step ("they will
probably add more commits till your work is done, no value in merging early"). The artifacts of this section are in the
goal's folder, `G016-the-trunk-merged-into-the-branch/a0` (below: `a0/`).

**The merge (`9f80c71e`).** `main` at `78a56599`, 25 commits and 50 files past the common base `b416f306`: 39 of the
files Qwen4's own sources under `src/qwen4moe/`, 6 its tests, 2 its docs, its build file, `VERSION` (1.2.7 to 1.2.8)
and `CHANGELOG.md`. None of the 50 is a source the port twins or shadows (`a0/trunk-files.txt`,
`a0/twins-check.out`), so no twin was regenerated and the translator was not run; the rules over the whole tree
change nothing on the merged tree (`a0/tree-checks.status`). The changelog was resolved by hand, the port's section
above v1.2.8's, each side checked against its parent line for line (`a0/what-both-sides-changed.md`). The parity
inventory is clean on the merged tree as it stands (117 rows, 1746 items; `a0/parity-check-1.out`), so
`docs/qwen4moe/PARITY.md` was not rewritten.

**The checks of the tree** (`a0/pysuite-*-status.log`, `a0/pysuite-failures.txt`, `a0/tree-checks.status`).
Maya's Python suites beside `main`'s own on its tree, each a plain checkout: on the merged tree `serve` ran 1622
tests and `tools` 1882; on `main` at v1.2.8 itself 1574 and 1789. The same three fail on both trees, name for name
(`serve.test_telemetry.ReaderProcess.test_a_crash_says_its_last_words`,
`tools.test_maya_hip.HipSetupTests.test_first_run_without_backend_picks_hip_on_an_amd_only_pc`,
`tools.test_setup_hy4.Fit.test_the_step`), so none of them is this branch's. The pipeline's three selftests 3 of 3,
the port's script tests 150 in six modules, the parity map's tests 30.

**The build** (21:50 to 22:21 UTC; exit 0; `a0/build-all.status`). Configured again in the cached build directory
(CMake errors 0), then nine steps: the build identifier's header, one object (`src/ds4/ds4_main.cpp.o`, with the
version) and seven links - the executables that link `libmaya_sycl_engine.a`, which the decode step's twin changed at
15:43 UTC, and had not been linked since: `maya-ds4`, `ds4_gguf_test`, `ds4_multi_attn_test`, `ds4_route_count_test`,
`glm_model_test`, `glmd_ref_parity` and `glmd_width_gpu_test`. GLM's engine came out `67b18405afd7`, the binary from
before the merge byte for byte (`cmp`). DeepSeek's is `c33cfd7e4d33` (was `e69a690d36a0`).

**The gate on this tree** (22:27 to 23:02 UTC for the steps on the cards, 00:00 to 00:16 UTC on 2026-12-09 for the
decode; `a0/gate/gate-status.log`, `cardtests-status.log`, `ab-quiet-status.log`):

- DeepSeek's three tests on each B60: 2 of 3. `ds4_route_count` and `ds4_multi_attn_test` pass; `ds4_gguf_test`
  fails one check - its cause is below.
- The pipeline's selftests 3 of 3; `moe_parity` alone on each B60 passed (k 3 of 8 with IQ3_XXS down: gate and up
  167.5 us in the twin's kernels against 99.1 us in the port's on `level_zero:1`, 167.8 against 100.8 on
  `level_zero:0`; down 136.9 against 48.4 and 138.4 against 49.9); the port's label 17 of 17 on each B60; the stream
  hand-over with both cards named.
- The QA of both engines through Maya's server and command line: 21 of 23 for GLM and 21 of 23 for DeepSeek. The
  two that fail are the same two as at every gate, `cli-help` and `adv-empty-messages`.
- **Maya-M's fifteen known-answer patterns**, the engine kept from before the merge against the merged tree's - one
  binary, each a fresh start in one configuration (two B60s, the MI50 helpers in `p2p`, `--parallel 2`, through the
  server): 12 of 15 against 12 of 15, both pass the same twelve and the twelve answer texts are alike; none lost,
  none gained (`a0/gate/patterns.log`).
- **DeepSeek's nineteen**, the engine kept from before the merge (`e69a690d36a0`, the engine the morning's merge
  built) against the merged tree's, each a fresh start: the merged tree's engine passes 18 of 19, and its nineteen
  answer texts are the morning's merged engine's word for word - `tickets-word-problem` wrong, with its usual
  "58.75". The engine kept aside passed 19 in this start, where it failed `tickets-word-problem` in the morning's,
  so the harness counts that pattern as lost from the reference and says FAIL (`a0/gate/patterns-ds4.log`). It is
  the reference's own change between two of its starts, not the merged engine's: two of its nineteen texts differ
  from its run of the morning, `tickets-word-problem` and `code-second-largest` (the four answer files compared
  text by text, `a0/gate/patterns-ds4-compared.txt`).
- **The decode** (three interleaved runs a side, 420 tokens, both kernels on in both arms, Maya-M beside an MI50
  helper on each B60, `helper`, `--parallel 2`): the off arm's engine is the one kept from before the merge and the
  on arm's the merged tree's - one binary, `67b18405afd7`, so this is the run-to-run band. Off 37.208, 32.822,
  32.391 ms a token (median 32.822, 30.5 tokens/s); on 32.872, 32.438, 32.463 (median 32.463, 30.8 tokens/s). The
  six answers are one text (`d61bbf665248adb5`, the text of the afternoon's seven runs), 417 of 418 drafts accepted
  in each. The first run of all is the slow one, 37.2 ms a token with a prompt of 4.98 s against 2.72 s in the
  other five; the same engine with the setting off gave 33.084, 32.862, 32.730 in the afternoon. Each run is placed
  by its engine log's clock (`a0/gate/ab-quiet-placed.txt`): 00:03:02 to 00:03:23, 00:05:47 to 00:06:03, 00:08:31
  to 00:08:48, 00:11:07 to 00:11:24, 00:13:49 to 00:14:05 and 00:16:27 to 00:16:44 UTC. The session's transcript
  has no entry between 00:00:44 and 00:16:46 UTC (`a0/gate/turn-ended-evidence.txt`): the agent's turn was ended
  during every timed run.

**The failing check.** `ds4_gguf_test`'s "kv pack: WMMA partial tiles / empty rows" (T = 16 with 16, 32 and 64
heads: the port's matrix-core attention kernel, `sparse_attn_wmma_kernel`, the twin's form of Maya's, on tiles that
are not full and tokens with no rows; every sixteenth head's query zero, a tiny one and a large one; a head with a
sink of +1e6 and one with a sink of -1e6) asks that every output be finite. On the binaries built before 10:44 UTC
on 2026-12-08 it holds (2026-11-30, three logs of the DeepSeek goal; the gate of that morning, three runs). On the
binary linked at 22:08 UTC it does not: 10 of 36 checks over twelve runs are not finite, every one in the head whose
sink is -1e6 (heads 4, 20 and 52) and in no other (`a0/wmma/SUMMARY.txt`).

**What causes it: the graphics compiler the system took at 10:44 UTC on 2026-12-08.** The system's update that
morning moved `intel-graphics-compiler` 2.42.6 to 2.43.9, `intel-compute-runtime` 26.40.40196.8 to 26.44.40734.8
and `linux` 7.3.6 to 7.3.7 (`/var/log/pacman.log`), and the machine was started again at 11:48 UTC. The code for the
card is made at each link by that compiler, in a process of its own for each kernel's code (1,888 for this test).
The merge changed no source of the kernel, and neither did the branch since the morning's gate; what changed is the
compiler that made its code.

- A binary linked on 2026-12-03 (`1c0a24eed4d4`) and tonight's, alternating three times each on one card under the
  new runtime and kernel: the old one passes 3 of 3 runs, tonight's fails 1 of 3 (`a0/wmma/wmma-runs.log`). The
  runtime and the kernel alone do not do it.
- Tonight's object (`ds4_gguf_test.dp.cpp.o`, `995023ff5c9a`) linked twice more by the link command ninja holds for
  the test, into the goal's folder and not into the build directory (`a0/wmma/link-twice.sh`,
  `a0/wmma/link-status.log`). With the system's compiler the result is tonight's binary again, byte for byte
  (`321919d5f302`: a link repeats), 168,953,120 bytes, its device image 145,615,120. With the libraries of the
  cached package of 2.42.6 put first in the library path of that one link - nothing installed: the package unpacked
  under `a0/wmma/igc-old/`, and the loader's own record names that library in all 1,888 kernel compiles - the
  result is `6a5867fd4dcd`, 150,725,920 bytes, its device image 127,385,536: 18.2 MB less, from the same objects.
- The two alternating six times each on one card: the old compiler's binary passes 6 of 6 runs, 18 checks of 18
  finite; the system's fails 4 of 6 runs, 5 checks of 18 not finite (`a0/wmma/runs-igc.log`, `a0/wmma/runs-igc/`).

So the new compiler's code for this kernel gives a value that is not finite, in most runs, in the head whose sink is
-1e6. Whether the compiler compiles the kernel otherwise than it should, or whether the kernel has a weak spot - a
read before a write, a row the tile pads - that the old compiler's order of work hid, is not told apart here: that
needs the kernel read against the two codes, and was not done.

**The rest of the label on the new compiler's code** (00:27 to 00:44 UTC on 2026-12-09;
`a0/gate/label-new-status.log`). At the gate the label passed on binaries linked before the update, fourteen of its
seventeen programs; a build made today links them with the new compiler. The fourteen were kept aside
(`a0/gate/label-old-code/`), taken out of the build directory and linked again by ninja with the system's compiler
(exit 0 in 783 s; the four large ones each 483,328 bytes smaller than with the old - the size moves both ways).
With all seventeen programs of the label on the new compiler's code: 17 of 17 on each B60 (`mmq_parity` 62 s,
`moe_parity` and `mv_q6_parity` included), and the hand-over with both cards named. The engine was not touched.

**What else carries the new compiler's code.** GLM's engine since its link at 16:01 UTC on 2026-12-08: the engine
the decode step was measured with, and which passed here the QA, its own fifteen patterns and the decode. DeepSeek's
engine since tonight: the kernel above is its prompt path from eight queries on (`kAttnScratchT` is 7), eighteen of
the nineteen patterns have prompts that long, and the nineteen texts are the morning's, word for word. The HIP build
is not concerned: its compiler is ROCm's `clang++` for gfx906.

**Open, for the person to decide.** On this machine as it is, a build of this branch from scratch puts the new
compiler's code into every program. Everything measured on that code passes but one: `ds4_gguf_test`'s check of
empty rows, which fails in most runs; the gate of this merge has that one line red. The compiler cannot be put back
from this line (no system-wide installs); the package of 2.42.6 is still in the cache
(`/var/cache/pacman/pkg/intel-graphics-compiler-1:2.42.6-1.1-x86_64_v3.pkg.tar.zst`), and the test passes when it is
linked with that package's libraries. Not measured: a prompt of DeepSeek's on this kernel beyond the nineteen
patterns.

## The clean build, the attention kernels' barrier, and the streaming path's lost card (2026-12-09)

**Why.** The person read the section above and wrote: "i think it's rather unlikely that a compiler update broke it.
clean build and then debug why it's broken"; of what that found, "fix the issues". The artifacts are in the goal's
folder, `G017-clean-build-and-the-wmma-check/a0` (below `a0/`; the follow-up's under `a0/fix/`). This section corrects
the one above: the cause of the failing check is not the compiler's code but a barrier the tree lacks.

**The clean build** (09:51 to 10:24 UTC; `a0/clean-build.status`). `build-sycl-clean/`, from nothing: exit 0 in
2023 s, 307 steps, 0 errors. Its `ds4_gguf_test` is `321919d5f302`, byte for byte the binary `build-sycl-aot` held.
Twenty runs of it, ten on each card: 14 end with a failed case, 21 of 60 checks are not finite, every one in a head
whose sink is -1e6 (`a0/runs-clean-before.log`, read by `a0/read-runs.py`). So the build directory was never the
matter, and the section above stops short of the cause: the compiler update did not break the kernel; its code made a
race visible that the source always had.

**The cause: a barrier missing in Maya's kernel.** The check "kv pack: WMMA partial tiles / empty rows" asks for the
matrix-core path on T = 16 with 16, 32 and 64 heads, with token 0 given no window and no selected rows. On the B60
that request comes to `sparse_attn_packed_kernel<1, true>` - not to `sparse_attn_wmma_kernel`, which is HIP-only and
never runs on this card (`a0/README.md`, section 3). In `src/ds4/ds4_kernels.cu` the kernel stores the running maximum
and the denominator into shared memory, has two barriers for each tile of its loop, and reads both values back in
every thread in its last lines. A token with no rows never enters the loop: nothing separates thread 0's two stores
from the loads of the other 255 threads. That is a data race in the CUDA source, in the HIP build and in the twin
alike. With a sink of -1e6 the denominator is exactly what was read, and a thread that reads the fresh 0 with a
maximum left in that shared memory by an earlier block computes 0/0. The plain kernel and Ampere's matrix-core kernel
each have their first barrier three lines after the same two stores.

**Shown by a probe** (`a0/exp/make-dbg.py`, a copy of the test built against the unfixed library). It lists by token
and head where the values that are not finite sit. Ten runs, alternating cards: 9 end with a failed case; all 13
position lines name token 0 - the one token with no rows - and a head whose sink is -1e6; every count is a multiple of
64 (`a0/regression.status`).

**The first fix.** One line, `src/ds4/ds4_kernels.cu` 2216, `__syncthreads();` after the two stores; the twin is the
translator's (`a0/migrate.sh`). Twenty runs of the rebuilt test, ten on each card: 0 of 20 end with a failed case, 60
of 60 checks finite (`a0/runs-clean-after.log`). The kernel cannot hang at the new barrier: no thread leaves it before.

**A second defect, of the port's making: a read-back race in the tests.** The same test failed once more in the
regression run, in its router check ("router rows, 300 tokens vs a launch a token: 19968 of 115200 logits differ")
while the attention check was finite. The check runs its kernels on a queue the test made and reads the two outputs
back on the device's own queue, a different one; nothing orders the second after the first. In CUDA the original was
right (a synchronous copy on the default stream waits for every ordinary stream). A reproducer shows it on each card:
a read-back on the device's queue "returned after 3 ms" with "4096 the old zeros", the same on the kernel's own queue
after about ten seconds with all 4096 of the kernel's (`a0/exp/race/`). The port's rules knew the fault - pass 5b of
`sycl/tools/fixups.py` drains the device's queues before every default-queue copy - but reached the parity programs
under `src/kernels` only. Now it reaches every test twin under `sycl/tests` that makes a queue of its own: 65 drains
in four twins (32, 11, 9 and 13), three tests in `sycl/tools/fixups_test.py`, 150 tests passing (`a0/twin-tests.diff`).

**With both fixes** (13:44 to 13:54 UTC; `a0/final-runs.status`): on each card DeepSeek's three tests pass 3 of 3 and
the layer graph test prints PASS; the gguf test ten times on each card, 0 of 20 end with a failed case. In all the
test ran 44 times with the barrier: before the second fix 1 of 22 runs failed (the router check), after it 0 of 22.

**HIP's kernel has the same gap, closed in the follow-up.** `sparse_attn_wmma_kernel` stores the same two values in
its first lines and reads both in its last; its first barrier was inside its loop. The kernel's `sync()` now stands
before the loop (`src/ds4/ds4_kernels.cu` 2472), with the translator's twin (`a0/fix/migrate-hip.sh`). No card of
this machine runs it, so the proof is of the code: the device code of the file built as HIP for gfx1100 from the file
at `a6771379` and from the working tree's, no error in either, and the barrier executions one launch of each kernel
stands for, counted through its call sites - `sparse_attn_wmma_kernel<4, 8>` 4 to 5, `<1, 0>` and `<1, 8>` 20 to 24,
the packed kernel's eight versions 24 to 28 (`a0/fix/hip-syntax.out`). Set against HEAD by tokens, with whitespace,
comments and the hashes after kernel names ignored, the twin's difference is the two barriers and one host function
(`allreduce_dma`), which now takes the device's in-order queue from a local reference to the same queue.

**The port's own test and the engine's own sources, read.** `sycl/tests/glm_dsa/glmd_width_gpu_test.cpp` has the
shape the rule closes in the twins and not the fault: every read-back there stands after a wait on the kernel's own
queue. It is changed by nothing. In `sycl/src` are 257 copies and 42 sets on the default queue, every one waited on
the spot and none on a caller's stream; a wait orders a copy with its own queue, not with the device's others, and
none of the 257 drains those first. Whether any of them reads what a kernel on another stream writes is a question
for each one's context; none was changed on a guess.

**The engine on its streaming decode path: the card lost three times, and thirteen times not.** The first fix's
regression on DeepSeek's nineteen patterns (`sycl/tests/known_patterns.py`) stood still at the 23rd token of a
generation. Two more runs of that path did the same in the hour that followed, one of them with the engine that has
no fix in it, and every run on the old path passed (18 of 19, the reference's own one): it is not the barrier's. The
driver's three timeouts on `0000:13:00.0` are at 11:47:41, 12:16:45 and 12:49:16 UTC - "Timedout job" on the blitter
(`a0/README.md`, section 7; `a0/fix/kernel-lines-of-the-faults.txt`). The engine goes by the `lane` line under the key
of its build time in its timing file (`lane-times.txt` in the model's folder, or the file `DS4_LANE_CAL` names); under
a key that says nothing, as every new build's does, its own timing at its first start gives the verdict.

The follow-up weighed what might bring it out, each by the same nineteen patterns with the path on
(`a0/fix/README.md`, section 1):

- the driver's patience, measured: a kernel waiting on a host flag with a copy queued behind it comes back from waits
  of 1 to 70 s and names no timed-out job (`a0/fix/timeout/`). So the job that timed out had been pending for more
  than seventy seconds - since its engine's first minutes. Where each run stood still is where the clock ran out, not
  where the fault began.
- the stream lane's plan (`a0/fix/plans.py`, `a0/fix/plans.txt`): of the sixteen runs of the path in the kept logs,
  the three that stood still streamed no more than the thirteen that passed - their largest plans 11, 14 and 13 experts
  a token against 5 to 18, an expert 1.3 to 2.3 ms against 1.2 to 5.4. The plan is not the trigger.
- the failing engine's own objects, linked with the old compiler's libraries (`a0/fix/old-igc/maya-ds4`,
  `28c590b6abb2`): 19 of 19, once;
- the binary that failed, `c33cfd7e4d33`, nine times: five with the debugger's one-call library preloaded, two
  without it, two with it on a cold model (117 GB of the model's cached pages dropped first) - all passed. The first of
  the nine came before the engine above was linked;
- the engine from before the merge (`e69a690d36a0`), once: 18 of 19;
- the engine of the fixed tree (`f1aca38a95a5`), twice on the path by runs of the evening (below).

Thirteen passes since 14:45 UTC, against three losses in the hour before. So it is not the compiler's code alone, not
the library, not a cold model, and not the merge (which changed nothing under `src/ds4`). What it is, is not known:
which copy the driver timed out, and why it never finished. Not weighed: what else the machine did in that hour - all
three came within the hour after a run of the agent's with a 54 GB peak on a 65 GB machine, the first as a rebuild was
ending. A watcher stands ready to write every thread's stack at the next stall (`a0/fix/gdb-run.sh`); no stall has come
under it. After the first of the passing runs above I wrote that the compiler's new code was the cause; the next run
undid it.

**A file of the person's, changed through a run of the agent's.** The first two failing runs had a configuration that
left `DS4_LANE_CAL` unset, so their engine wrote its timing and `lane on` into the person's own `lane-times.txt` in the
model's folder (last written 12:16:44 UTC), under the key of its build time, `0.1.27 Dec  9 2026 11:40:08`. Every
line of that file is keyed by the engine's build time - `__DATE__ __TIME__` as `ds4_model` was compiled
(`src/ds4/ds4_model.cu`, 16768) - so an engine built since carries another key and reads none of those lines: under a
key no file says anything it times its lanes at its first start and goes by its own verdict, and with `DS4_LANE_CAL`
unset it writes that verdict into the person's file. The key of `build-sycl-aot`'s engine (`Dec 8 2026 03:08:15`)
still reads `lane off`. The file was left as it is.

**The build of the fixed tree and its tests** (20:50 to 21:37 UTC; `a0/fix/rebuild-fix.status`,
`a0/fix/final-fix.status`). `build-sycl-clean` brought up to date with the HIP barrier's twin: eight steps, build exit 0
in 1960 s, errors 0; the gguf test `bc9ca0ba5795`, DeepSeek's engine `f1aca38a95a5`, the GLM engine `67b18405afd7`
unchanged; the port's rules over the whole tree changed nothing, the pipeline's selftests 3 of 3. On each B60:
DeepSeek's three tests 3 of 3, `glm_layer_graph_test` PASS, `glmd_width_gpu_test` 40 of 40, and `ds4_gguf_test` ten
times - 0 of 20 runs with a failed case, the attention check finite in 60 of 60.

**The engine of the fixed tree through the nineteen patterns** (21:37 to 21:57 UTC; `a0/fix/final-patterns.status`,
`a0/fix/final-oldpath.status`, `a0/lane-repeat-1.status`): three fresh starts of `f1aca38a95a5`, 18 of 19 each, the reference's own one failing.
Twice on the streaming path - by its own first-start verdict (a `lane off` under another build's key is nothing to an
engine: a run that a script's label calls the old path's) and beside the watcher, with no stall - and once on the old
path, with `lane off` under its own key. That makes thirteen passes on the streaming path since 14:45 UTC against the
three losses of the morning.

**The records corrected.** The description of #1519: two lines of 316 - the kernel's name, the cause, and "neither
barrier is on this branch yet" (`a0/fix/pr-1519-body-before.md`, `-after.md`). The memory notes are corrected. The
message of `a6771379` is history: this section corrects it.

**Open, for the person to decide.**

1. Commit and push: the eight files this section describes, and this entry, as three commits (the messages are
   `a0/fix/msg-barriers.txt`, `msg-tests-drain.txt`, `msg-record.txt`). The person gave their word for both on the
   evening of 2026-12-09: "commit and push".
2. Upstream: the gap is in Maya's own kernels, `sparse_attn_packed_kernel` and HIP's `sparse_attn_wmma_kernel`, for
   CUDA and HIP too.
3. The streaming decode path. Its lost card has no cause yet: three losses in the morning, thirteen passes since, on
   one binary and on three others. Every new build takes its own verdict at its first start, and writes it into the
   person's timing file when no other is named. Until the fault is understood the path is better kept off for real use -
   `lane off` under the engine's own key in `lane-times.txt`, or `DS4_LANE_CAL` naming such a file - the person's call.
   The watcher for the next stall is `a0/fix/gdb-run.sh`.
4. #1519 reads `CONFLICTING` against `main`: the next work on it begins with a merge.

The claims of this section and of `a0/fix/README.md` are read back from the files by `a0/fix/audit.py`
(`a0/fix/audit.txt`).

## `main` at v1.2.9 merged in; the gate of the merged tree; the Intel build's patch table (2026-12-09 and 2026-12-10)

**Why.** The section before this ended with "#1519 reads `CONFLICTING` against `main`: the next work on it begins with a
merge." On 2026-12-09 the person asked where the performance work stands and what to do next, and agreed to a plan
that put the merge first ("sounds like a solid plan. Please do that."); the merge's commits and push are on that word,
the performance steps that follow are not. The artifacts of this section are in the goal's folder,
`G018-main-at-v1-2-9-merged/a0` (below: `a0/`).

**The merge (`a650a2d3`).** `main` at `07d488cd`, 10 commits and 17 files past the common base `78a56599`: the release
v1.2.9 (a hotfix for Intel Arc installs and updates, and a build of Qwen4-35B-A3B with CUDA 12.0), three commits of
the Intel build's source pass and its test, four of Qwen4-35B-A3B, three of the CI. None of the 17 is a source the
port twins or shadows (`a0/trunk-files.txt`, `a0/twins-check.out`), so no twin was regenerated and the translator was
not run; the rules over the whole tree change nothing on the merged tree (`a0/tree-checks.status`). The changelog was
resolved by a script, line for line - the port's section (lines 7-27) above v1.2.9's (lines 29-36), `## v1.2.8` at
line 37 - and each of those equalities read again by a script over the three files (`a0/what-both-sides-changed.md`).
The parity inventory is clean on the merged tree as it stands (117 rows, 1746 items; `a0/parity-check-1.out`).

**What `main`'s new test found, and the commit after the merge (`7c1bccf4`).** Of `main`'s ten commits, three are of
the Intel build's source pass (`tools/intel_src_pass.py`: a table of the source lines it patches, by number): one
names a line another commit had moved, one adds a tools test that runs every call of the pass on the tree's sources,
one lets the pass find a line by its text where the table names every line that holds it. Where a text is on one
line of its file the number is a hint; where it is on several, the number must be the line. This branch had moved
four such lines - `32c218f2` (the two-thread handing) added an `#include` at line 66 of `src/core/glm_fast_path.cu`,
so every line below it is one lower, and the branch's commits in `fast_setup` and in the prompt path moved two more
- and the test failed on the merged tree. The four numbers were mapped from `main`'s file to this branch's by the two
files' matching blocks, the two lines equal in each case (`a0/intel-src-pass/`), and mended in `7c1bccf4`, in the
form Maya's own history keeps for it (`92aa32bb`: the commit that moved the line named). With them the pass runs
clean on both of the configure's calls, and the test passes (5 of 5).

**The checks of the tree** (`a0/pysuite-*-status.log`, `a0/pysuite-failures.txt`, `a0/tree-checks.status`).
Maya's Python suites beside `main`'s own on its tree, each a plain checkout: on the merged tree `serve` ran 1622
tests and `tools` 1888; on `main` at v1.2.9 itself 1574 and 1795. The same three fail on both trees, name for name
(`serve.test_telemetry.ReaderProcess.test_a_crash_says_its_last_words`,
`tools.test_maya_hip.HipSetupTests.test_first_run_without_backend_picks_hip_on_an_amd_only_pc`,
`tools.test_setup_hy4.Fit.test_the_step`). One failed on the merged tree and not on `main`'s:
`tools.test_intel_src_pass.IntelSrcPass.test_every_configure_invocation_runs_clean_on_the_tree`, the one above; it
passes since `7c1bccf4`. The pipeline's three selftests 3 of 3, the port's script tests 150 in six modules, the
parity map's tests 31.

**The build** (23:07 to 23:40 UTC; exit 0 in 1979 s; `a0/build-all.status`). Configured again in the cached build
directory (CMake errors 0), then sixteen steps, the last the link of `maya-ds4`. GLM's engine came out
`67b18405afd7`, the binary from before the merge byte for byte (`cmp`). DeepSeek's is `e94ecd6ec728` (was
`c33cfd7e4d33`): the version, 1.2.8 to 1.2.9, is compiled into it.

**The gate on this tree** (23:40 to 00:16 UTC for the steps on the cards, 01:13 to 01:30 UTC on 2026-12-10 for the
decode; `a0/gate/gate-status.log`, `cardtests-status.log`, `ab-quiet-status.log`):

- DeepSeek's three tests on each B60: 3 of 3 - `ds4_gguf_test` among them, which failed one check at the last gate
  and passes with the barrier of `31c23408`.
- The pipeline's selftests 3 of 3; `moe_parity` alone on each B60 passed (k 3 of 8 with IQ3_XXS down: gate and up
  159.1 us in the twin's kernels against 96.7 us in the port's on `level_zero:1`, 157.7 against 96.7 on
  `level_zero:0`; down 131.2 against 43.9 and 129.5 against 43.3); the port's label 17 of 17 on each B60; the stream
  hand-over with both cards named.
- The QA of both engines through Maya's server and command line: 21 of 23 for GLM and 21 of 23 for DeepSeek. The
  two that fail are the same two as at every gate, `cli-help` and `adv-empty-messages`.
- **Maya-M's fifteen known-answer patterns**, the engine kept from before the merge against the merged tree's - one
  binary, `67b18405afd7`, each a fresh start in one configuration (two B60s, the MI50 helpers in `p2p`,
  `--parallel 2`, through the server): 11 of 15 against 11 of 15, both pass the same eleven and the eleven answer
  texts are alike; none lost, none gained (`a0/gate/patterns.log`). The four that fail on both are
  `remainder-2027-by-7`, `change-word-problem`, `count-primes-10-to-30` and `count-fruits`. The gate of v1.2.8 read
  12 of 15 on this same binary with three of those failing: `count-primes-10-to-30` passed then (it answers 6) and
  answers 11 on both engines tonight. It is the model's variation between two evenings, not the merge's: GLM's
  engine is the binary of that gate.
- **DeepSeek's nineteen**, the engine kept from before the merge (`c33cfd7e4d33`) against the merged tree's
  (`e94ecd6ec728`), each a fresh start: the merged tree's engine passes 18 of 19, none lost; `tickets-word-problem`
  is wrong on both (`a0/gate/patterns-ds4.log`).
- **The decode** (three interleaved runs a side, 420 tokens, both kernels on in both arms, Maya-M beside an MI50
  helper on each B60, `helper`, `--parallel 2`): the off arm's engine is the one kept from before the merge and the
  on arm's the merged tree's - one binary, `67b18405afd7`, so this is the run-to-run band. Off 36.683, 32.149,
  34.055 ms a token, on 32.641, 32.425, 32.961 (medians 34.055 and 32.641; the median of the six 32.80: 30.5
  tokens/s); one answer in the six runs, 417 of 418 drafts accepted in each. The first run of the series decodes
  the slowest, 36.683 ms a token, and the first two take the slowest prompts (4.2 and 6.9 s against 2.7 to 2.9), as
  at the gate before. Placed by the engine logs' clocks the runs were timed from 01:16:34 to 01:30:19 UTC
  (`a0/gate/ab-quiet-placed.txt`); what of the agent's was active meanwhile is written as it happened
  (`a0/gate/turn-ended-evidence.txt`: the turn that started the unit ended at 01:14:40, and two short turns of the
  goal's loop read small files in the loads between runs, none in a timed interval).

What is left:

1. The two-card prompt path, the next part of the plan. Reading it before the first measurement moved the plan: the
   layer split is chosen for the decode (a token costs the slower of two parts that work on consecutive tokens), and
   for a prompt the two parts run one after the other. In the last recorded bench the part on the card at PCIe x4
   took 12.97 s of an 8K prompt's 20.66 s with its copy lane closed by the mixer for 6 s and idle for 2.3 s - the
   prestage ring has no slots on a split. The first measurements are settings, and their model is written before
   they run (`G019-two-cards-as-fast-as-one/a0/MODEL.md`, `MODEL-2.md`).
2. `MAYA_GLM_SPEC_ENQUEUE_PAR` the default, once its agreement is shown on this tree's engine (entry 33).
3. The streaming decode path's lost card: no cause yet (the section before this one).
4. Nothing of this merge is left to the person. The performance steps wait for their word before any commit.

The claims of this section are read back from the files by `a0/audit.py` (`a0/audit.txt`).

## Two B60s on a prompt and in the decode: the ring in two buffers, the handing measured as a default and left opt-in, and the limit measured (2026-12-10)

**Why.** The list above named what was left: the two-card prompt path, `MAYA_GLM_SPEC_ENQUEUE_PAR` the default once its agreement
was shown, and the word on committing. On 2026-12-09 the person agreed to a plan that put both behind the merge ("sounds like a
solid plan. Please do that."); the merge's commits and push are on that word. The performance steps had a word of their own on
2026-12-10 ("great commit it then", said to a recommendation to commit the ring in two buffers and not the handing's default):
entry 34 is committed, and entry 35 was built and measured as the default, taken out of the tree, and is not. The artifacts are in
the goal's folder, `G019-two-cards-as-fast-as-one/a0` (below `a0/`); its record is `a0/README.md`, whose first section, "What was
found", is the summary, and every bench row of the night is in one table, `a0/prestage-two-buffers/all-rows.md`, written from
the bench's files by `rows-table.py`.

**What was reached** (`maya.py --bench`, GLM-5.3-Flash Maya-XS, the handing on unless said, one healthy start a cell):

| | decode, tokens/s | 2K | 8K |
| --- | ---: | ---: | ---: |
| as the set-up configures two cards today (24 / 21, no ring, the handing off) | 17.4 to 17.5 | 166 to 170 | 404 to 411 |
| 14 layers on the x4 card first, `MAYA_GLM_PRESTAGE=32` | 17.1 | 267 | 521 |
| 19 layers on the x4 card first, `MAYA_GLM_PRESTAGE=320` | 20.9 | 218 to 220 | 483 to 495 |
| the one x8 card | 12.6 to 12.8 | 236 to 242 | 546 to 548 |

The plan asked for 8K at 550 and 2K at 230 tokens/s. **2K passes (267) and 8K does not**: 527 is the highest 8K of the
two-card rows in fifty-five starts, 521 in the row that also reads 267. At 2K two cards now read 10 to 13 percent faster than
the one x8 card, at 8K 5 percent behind it. Against today's cut the 19 / 26 row is better on all three numbers (a fifth more
decode, 28 to 33 percent more at 2K, 18 to 23 percent more at 8K); whether the set-up gives two cards that cut and that ring is
the person's to decide - a change to the set-up's rule, not this section's.

### 34. The prestage ring in two buffers (`MAYA_GLM_PRESTAGE_BUFS`) (2026-12-10)

With one buffer a layer's prestage copies wait until the layer before has read it, so they hide behind that one layer's
attention alone; with two, each of half the ring's slots, they wait for the layer before that and run beside a whole layer. At the
ring of 320 on both sides, one engine, healthy starts a pair: the x4 card first at 19 / 26 - 2K 184 -> 218 to 220 tokens/s, 8K
466 -> 483 to 495; the x8 card first at 27 / 18 - 2K 164 -> 190 to 193, 8K 435 -> 461 to 468; the decode unmoved. The known-answer
patterns of GLM on the two B60s: the engine with two buffers gives the same answer text as the engine from before the change in
15 of 15 (12 pass, the same three failing in both). Two at a ring of 256 slots or more, `1` as it was. Sources:
`src/core/glm_prefill.cu` and its twin, one rule of the fixups pass and its test; the row in `docs/SETTINGS.md` and the
changelog. Committed on 2026-12-10 on the person's word, in one commit of eight paths on `c58d6b5d` with its rule and test, its
row, the changelog's bullet and the inventory's row: the commit that carries this section.

### 35. The handing of entry 33 as the default: built, measured, taken back out (2026-12-10)

The condition entry 33 named - its agreement on this tree's engine - was shown for GLM-5.3-Flash on the two B60s, on an engine
built with the handing on when the variable is out of its environment (`c86a85634e4b`, the build exit 0 in 1891 s; the Intel build's
source pass clean over the tree): 15 of 15 answer texts identical with the setting at `0` and with that engine's default, 13 passed
either way, none lost. By the bench, every healthy start: 16.6 to 18.3 -> 20.2 to 20.9 tokens/s at 24 / 21, 17.7 to 17.9 -> 19.3 to
20.3 with the x8 card first at 27, and 20.5 -> 20.9 at 19 / 26 - nothing to speak of, since the cut that decodes best does not need
it.

**The default is not in the tree.** Its switch is Maya's engine's, in `src/core/glm_fast_path.cu` under no conditional of the
preprocessor, so a default there would have been the CUDA and HIP builds' too, and it was never run on either; at 19 / 26 with the
ring of 320 it is worth 0.4 tokens/s (20.5 against 20.9, inside what two starts of one arrangement differ); and `docs/INTEL_ARC.md`
still says "off by default". On the person's word the default was taken back out on 2026-12-10: the source, its twin and
`sycl/tests/enqueue_par.py` are `c58d6b5d`'s again, and the row in `docs/SETTINGS.md` and the changelog's bullet say off by
default. Entry 33's "kept as opt-in" stands. What was built is kept as the diffs of that moment
(`a0/commit-the-two-buffers/fastpath.diff` and `docs.diff`). Where a default of the port's own is wanted in the shared source, the
way is a rule in the twin, as `RING_DEPTH` makes the staging ring 24 groups (`sycl/tools/fixups.d/src/core/glm_prefill.dp.py`).

**The limit, measured.** A prompt's two parts run one after the other, and the fast card's layers cost it the same however few it
holds: 312 to 329 ms at 8K with 27 to 43 of them on the x8 card as the first part, 325 to 333 on the one card. Every layer moved to
the x4 card is time added: the best sums of the two parts are 14.82 to 14.91 s (the x8 card first with 35 to 39 layers) against
the one card's 14.62 to 14.70. The engine's own way of overlapping the cards, the chunk pipeline, loses more (331 and 275 against
404 tokens/s at 8K). By the bench's clock a two-card row carries 0.55 to 0.89 s outside the parts in 41 of its 42 healthy rows (the median 0.73;
one 1.09), the one card 0.30 to 0.32. What
a layer is (the engine's per-layer trace of a 16,742-token prompt, `a0/trace/`, recomputed by `trace-table.py`): in the 19 / 26
arrangement's parts 57 percent attention and router and 40 percent MoE, on the one card 65 and 30; the attention is the same on
both cards (in the second chunk a DSA layer takes 555 to 582 ms before its routing is known, a KDA layer 107 to 116). The x4 card's extra is its link: with
14 layers its pool holds every expert and its layers cost 289 ms; with 17 to 24 it stages through a link that drops packets, at
358 to 536 ms a layer. The x8 card's layer ends when its staging lane's last copy lands, 132 to 141 ms after the routing. No lever
in the ring beyond 320 (its buffers are borrowed out of the expert pool while the prompt runs), the mixer's sub-batch set by hand, a
loan set by hand, or the chunk pipeline.

**The decode's round, measured** (the engine's own profile, `MAYA_GLM_PROF=16`, `a0/decode/profiles.json`). In the 19 / 26
arrangement 62.58 of 63.88 ms a position are the two cards' stream time one after the other; 23.78 of it are waits for experts
outside VRAM (15.53 for the CPU lane, 8.25 for fetches). A layer costs 1.43 ms on the x4 card's 19 layers and 1.37 on the x8
card's 26 - and 1.37 on the one card's 45 - so the split lifts the host's bound (107.29 ms a position on one card for 61.73 of
stream time) and shortens nothing. 45 tokens/s is a round of 22 ms with 38 ms of kernels in it: out of reach for this decode on
these cards.

**The machine.** The x4 card sits behind a root port whose counters read 2,210,900 bad TLPs at 05:00 UTC since boot (the x8
card's: one); two starts of the night were halved while counting the same work, and such a row is repeated before anything is
read from it. The x4 card drives the display; both cards ran at 2400 MHz.

**What is in the tree, and what is left.**

1. Committed on 2026-12-10 on the person's word: the ring in two buffers (entry 34), one commit of eight paths on `c58d6b5d` -
   its source and twin, the rule of the fixups pass and its test, its row in `docs/SETTINGS.md`, the changelog's bullet, the
   inventory's row and this section. Not committed, and out of the tree: the handing as the default (entry 35). The commit is not
   pushed: the word was "commit".
2. The push of the merge is done (2026-12-10 08:30:57 UTC, by `git push` over ssh to the fork, a fast-forward of
   `sycl-arc-pro-b60` from `ea5ac5fb` to `c58d6b5d`): #1519 reads `MERGEABLE` at that head and its description names
   v1.2.9; on `mw00/project-maya` two workflows started by the request wait at `action_required`, for a maintainer's
   approval. The night before, the move was refused to the API's credential - the `gh` login's token, which has no
   `workflow` scope; git over https on this machine uses that token too, the ssh key none.
3. The set-up's cut and ring for two cards on this machine: the person's call (above).
4. What could beat one card on a prompt, by the measurements: the DSA attention (555 to 582 ms a DSA layer, the largest single
   item, the same on both cards); a ring size a card; and expert-parallel layers - both cards computing one layer's experts
   together - since a layer split adds time for every layer it moves.
5. Not this section's, seen while it ran: `glm slots: setting the conversation aside failed (cannot write .../slots/...bin.tmp)`
   is printed by every bench start; the x4 card's link errors are the kernel's, not the engine's; the streaming decode path's
   lost card is still without a cause.

The claims of this section are read back from the files by `a0/audit.py` (`a0/audit.txt`).

## Several requests on the two-B60 split with an MI50 beside each card: the step was there, the helper's one call a layer, each part's layers from a thread of its own (2026-12-10 to 2026-12-11)

**Why.** On 2026-12-10 the person asked for the bench of Maya-M with the MI50s in the full helper mode, at 2K and 8K
prompts and one to four requests; on what it showed, "from what i understand parallel requests are expected to make
prefill slower, but should speed up the total decode throughput, especially when nearly the entire model is in vram.
can you please look into that insane speed dropoff for decode with parallel requests"; then "i see, well, let's add
a batched decode then for there are multiple requests in parallel"; then "if things are waiting on the helpers, why
not batch them too? not even 30t/s at ~3TB/s combined memory bandwidth and almost all experts in vram seams WAY to
low. Please continue on improving the performance"; then "do that"; then "yes, please commit and update my config.
then continue on making decode with multiple parallel requests faster". The artifacts are in the folders of the goals
`G020` to `G025`, each under `a0/` (`G020-maya-m-two-helpers-four-requests`, `G021-batched-decode-for-maya-m`,
`G022-helper-group-call-and-decode-costs`, `G023-helper-and-the-pools-adaptation`,
`G024-faster-parallel-decode`, `G025-commit-merge-main-update-pr`).

**What was reached** (Maya-M, two B60s under a layer split, an MI50 beside each, `helper_prompt: helper`, through
the server; tokens/s over all requests, as `G024`'s record's table lists them):

| requests | 2026-12-10, none of the settings | the helper's one call a layer (`MAYA_GLM_ROWS_MULTI=1`) | each part's layers from a thread of its own (`MAYA_GLM_ROWS_ENQUEUE_PAR=1`, `MAYA_GLM_EVEN_GROUPS=2`) |
| --- | ---: | ---: | ---: |
| after 2K prompts: 1 | 20.2 | 19.7 | 21.0 |
| 2 | 24.9 | 25.0 | 31.8 |
| 3 | 27.0 | 27.5 | 33.5 |
| 4 | 28.7 | 29.6 | 38.1 |
| after 8K prompts: 1 | 21.5 | - | 21.1 |
| 2 | 24.9 | - | 29.6 |
| 3 | 26.4 | - | 33.6 |
| 4 | 27.7 | - | 36.2 |

The first column is the server's run of 2026-12-10 with none of the five settings, the middle `G023`'s (2K prompts only;
`MAYA_GLM_PROMOTE=8`, the default), the last `G024`'s with the six settings of entry 38. On the engine's own bench
(512-token prompts, 256 new tokens): two requests 30.7 to 42.5 tok/s, three 34.7 to 45.9, four 35.8 to 48.6.

### 36. The step was there: `MAYA_GLM_SPLIT_ROWS` measured with the helpers (2026-12-10)

My answer to the question before this one - that Maya-M's engine had no batched step for several conversations - was
false. `include/maya/core/glm_arch.hpp` names the two architectures, and Maya-M on this machine (`GLM-5.3-Flash-Maya-M-IQ2_S`,
`blk.0.hc_attn_*` tensors, the phases `kda_*` and `mla_*` under the profiler) is `Glm5Next`, for which
`src/core/glm_rows.cu` has the row kernels of the many-stream residual, switched on by `MAYA_GLM_SPLIT_ROWS=k`: I had
taken the `glm-dsa B...` tags of the engine's comments, which are work-item labels, for this model's architecture.
Every figure with the path "split-rows" in `G021` is the engine's own step with the setting on.

| sequences | the pipelined decode | one group of all the rows | two even groups (`MAYA_GLM_EVEN_GROUPS=1`) | the even groups against the pipelined decode |
| --- | ---: | ---: | ---: | ---: |
| 2 | 31.7 | 24.3 | 33.3 | +5.0 % |
| 3 | 33.8 | 27.3 | 34.7 | +2.7 % |
| 4 | 32.7 | 26.7 | 34.1 | +4.3 % |

The engine's bench, four requests, the helpers in the full mode: `base4` (no setting) 30.5; `rows4`
(`SPLIT_ROWS=4`, `LINK_MULTI=1`) 27.0 and 27.1 without `LINK_MULTI`; `rows2` (`SPLIT_ROWS=2`) 33.9; `rows2-fb` 34.2;
`base-1985` (no setting, `RESERVE_MB=2071`) 32.7. Two requests: `rows1` 31.6, `base2` 32.9, `rows2one` 24.0; three:
`rows3` 26.1, `base3` 32.5. One group of all the rows is slower than the pipelined decode with the helpers; two even
groups are faster by 3 to 5 percent.

### 37. The helper takes a batched group's rows in one call a MoE layer (`MAYA_GLM_ROWS_MULTI`, 2026-12-11)

- **What it is.** One condition in the route thread: `win_helper_multi` opens the engine's existing hold for a verify
  window's tokens to a batched group's rows. It needs `MAYA_GLM_GROUP_EXPERTS=1`, and `MAYA_GLM_HELPER_WIN=1` on a
  discrete helper. No new buffer.
- **It changes no bit.** The helper's own check found every row of 40,000 equal to the single-row call, bit for bit;
  the engine's five bench sequences are token for token the same with the call off and on.
- **What it gives.** About 3 percent on its own at four requests (two groups of two rows): 35.1 against 34.0 tok/s,
  the two MI50s' total time for the same experts down 6.7 and 11.5 percent; with `MAYA_GLM_HELPER_WARM` (automatic for
  these calls) 35.7, their time down 13 percent. Three requests 34.7 against 33.1. A single request is unchanged
  (22.0 to 22.3): one row has nothing to batch.
- **The helper program the server ran dated from December 6** and is slower than one built from the tree: 0.37 and
  0.41 ms a call against 0.33 and 0.35; 31.7 against 34.0 tok/s at four requests. On the rebuilt program the batched
  sequence 0 equals its solo run on 256 of 256 tokens (3 of 256 on the old one): the two answer differently and are
  not to be mixed in a comparison.
- **`G023`: the reported regression did not exist.** The rebuilt program with `MAYA_GLM_PROMOTE` (default 8) was
  reported to run the server at about half speed. The two programs (`maya-glm-helper.2026-12-06`, `bb300e62cb69c54c…`,
  and `.2026-12-11`, `a3b30f5bf6a699e4…`) share the compiler and the linker (`AMD clang 24.0.0git`, `GCC 16.2.1`,
  `AMD LLD 24.0.0`), a bit-for-bit identical `.hip_fatbin`, and 86 of 87 functions instruction for instruction; the
  one that differs, `GlmExpertHelper::open`, differs only in the two-line `MAYA_GLM_HELPER_WIN` opt-in, which takes the
  same branch when it is unset. What slowed `G022`'s runs: `CUDA0` (the B60 with the display on it, PCI
  `0000:03:00.0`) intermittently ran 2 to 5 times slower even on helper-free dense prefill layers - its `lead` from
  252 ms to 936 to 1,250, `mixer windows` from 2,600 to 4,450 to 10,449 ms, 2K prefill wall 3.8 to 12.5 s - while
  `CUDA1` stayed at 3.05 to 3.38 s on every prompt; the journals of the kernel and of the user hold no `xe` line in
  that window. No C++ source was changed and neither binary was rebuilt.

### 38. Each part's layers are handed to its card from a thread of its own (`MAYA_GLM_ROWS_ENQUEUE_PAR`, 2026-12-11)

- **What it is.** The host hands one part's layers of a batched step from a thread of its own while the other part's
  layers are handed on the step's thread; off by default, as the rows are. `MAYA_GLM_EVEN_GROUPS=2` makes three
  requests two groups of one and two rows.
- **What it gives.** The engine's bench: two requests 30.7 to 42.5 tok/s, three 34.7 to 45.9, four 35.8 to 48.6.
  Through the server: 21.0 / 31.8 / 33.5 / 38.1 after 2K prompts and 21.1 / 29.6 / 33.6 / 36.2 after 8K (one to four
  requests) against 20.2 / 24.9 / 27.0 / 28.7 and 21.5 / 24.9 / 26.4 / 27.7 the day before: two requests 28 percent
  faster after 2K prompts, four 33 percent faster. 80 answers and 0 errors in the runs of `G024`.
- **The person's configuration** (`local-test-maya-m/config.json`) holds the six settings since 2026-12-11
  (`SPLIT_ROWS=4 EVEN_GROUPS=2 GROUP_EXPERTS=1 ROWS_MULTI=1 HELPER_WIN=1 ROWS_ENQUEUE_PAR=1`), `--parallel 2`
  untouched; the backups `config.json.2026-12-07.bak` and `.2026-12-11.bak` beside it.
- **Committed** as `13171fc8` on the person's word of 2026-12-12 ("Sounds good, please commit it, merge master and
  update the PR"), one commit of 23 files: the engine's own sources of the step (`src/core/glm_rows.cu` among
  them) and the MI50 helper's kernel choice (`src/kernels/cuda/glm_fast.cu`, its HIP part), their twins, the port's
  kernels for a batched group's routed experts (`MAYA_SYCL_MOE`, on by default: `sycl/native/moe_experts.cpp`,
  `sycl/tests/moe_parity.cpp`), the documents and the Intel build's table. The helper's one call a layer was
  committed the day before, as `934f49d8`.

## `main` at v1.2.13 merged in; the regeneration's four rules; the gate of the merged tree (2026-12-12)

**Why.** The person's word of 2026-12-12, 01:30 UTC: "Sounds good, please commit it, merge master and update the
PR." - on `G024`'s record, whose twenty-three files were uncommitted, and on the recommendation to commit them, merge
`main` and update mw00/project-maya#1519. "master" is `main`. The artifacts are in `G025-commit-merge-main-update-pr/a0/`
(below: `a0`), whose `README.md` is the record.

**What was reached** (in the order of the commits):

| commit | what |
| --- | --- |
| `13171fc8` | `G024`'s work, 23 files in one commit (entry 38) |
| `ebcb34aa` | `Merge origin/main (b7707968, 2026-12-12, v1.2.13) into the SYCL port`: 441 commits of `main`'s (59 merges), 337 files, none under `sycl/` |
| `4f9323b9` | the twins regenerated: fourteen of the port's units, four rules that had to learn `main`'s new code, Volta's stub and two CPU files in the port's build |

- **The merge's eight textual conflicts**, each resolved by reading both sides (`a0/resolve*.py`): the changelog (both
  sides, the port's Unreleased above `main`'s v1.2.13), `docs/SETTINGS.md` (main's longer `MAYA_GLM_PRESTAGE` row and
  the branch's `MAYA_GLM_PRESTAGE_BUFS` row), `docs/qwen4moe/PARITY.md` (the generated page, rewritten by
  `parity_inventory.py --write` and clean under `--check`: 117 rows, 1795 items), `maya.py`, `serve/server.py`,
  `serve/telemetry.py` (three hunks), `serve/web/monitor.js` (five hunks; `node --check` exit 0),
  `tools/intel_src_pass.py` (`main`'s tables carried to the merged files: `glm_fast.cu`'s KEEP_AMD lines
  8113/8153/8235/8274/8286 to 8115/8155/8237/8276/8288, 28 LINE_PATCH hints by text; the pass clean, its tests 5 of 5).
- **`main`'s changes reach 17 of the port's 186 units** between v1.2.9 (`07d488cd`) and v1.2.13 (`b7707968`): three are
  host units the tool leaves as they are, fourteen had their twins regenerated; beside them came the twin of a header,
  ten header shadows (two new) and seven links to new files of `main`'s: 32 paths in all. The translator ran over the
  whole unit list of the configure, twice (186 units, then
  187 with the Volta stub); after the same eight twins that come out in another form each time were put back (their
  files unchanged by `main`: `ds4_pcie.dp.hpp`, `ds4_peer_vmm.hpp`, `ds4_rhelper.inc`, `glm_batch.dp.cpp`,
  `glmd_mixer.dp.cpp` and three tests' twins), the second run's diff against the first's was nil.
- **Four rules had to learn `main`'s new code.** Two stopped the run, by their stale checks:
  1. `ds4_pdl.dp.hpp.py`: the launch's argument pack came out twenty times unexpanded where the rule knew eighteen; the
     count is the tool's, and any count is taken to the pack now.
  2. `glm_fast.dp.py`: `main`'s fix of a freeze (1447) launches `hc_rows`' batch by the kernel's pointer through
     `cudaLaunchCooperativeKernel`. The batch leaves the twin in either form; the tool's wrapper of the rows kernel (the
     same 2304 bytes as a kernel's argument) leaves with it; the twin answers `coop = 1`, as it chose hc's modes before.

  Two let code through that did not build, and the builds named them:
  3. `glm_prefill.dp.py`: maya's path for Volta (`MAYA_GLM_MLA_V100`) gives the attention's two products by
     `cublasGemmStridedBatchedEx` with other arguments; no card of the port takes the path, and each call is BLAS's
     not-supported status there.
  4. `fixups.py`'s pass 4q and `ds4_iq.dp.py`: `main` passes 36 kernels that are a template's specialization to ds4's
     `pdl_launch`, and three to a generic lambda, and the tool typed each by `decltype` of the callee - a function
     template, or the call's own arguments, an `int`. The wrapper's specialization goes as it is; a kernel kept in a
     `constexpr` name for a persistent grid is an ordinary pointer, and its block count a plain function's.

  Ten tests joined the rules' (160 pass). The rules over the whole tree change nothing, twice.
- **Measured for the second rule** (`a0/hc-coop/`): on this runtime a launch with `use_root_sync` of a grid the card
  cannot hold resident is not refused - 1 to 4096 groups of 512 work-items, each accepted at the submit and run to its
  end. So maya's new fallback on a refused cooperative launch never opens on the port, and what keeps `hc2` and `hc3`
  off a grid that is not resident is the count `hc_mode` makes before the launch, as it was (`sycl/README.md`).
- **The port's build takes three files of `main`'s in**: `src/kernels/cuda/glm_v100_stub.cpp` (its kernels for Volta
  answer false through it, as in every build of maya's that is not sm_70), and in the CPU reference library
  `iq_avx1.cpp` and `iq1v_rows.cpp`, with the flags the root build gives them.
- **Maya's Python suites beside `main`'s own tree** (`a0/pysuite-*`): `serve` 1,607 tests on `main`'s tree and 1,655 on
  the merged one, `tools` 1,874 and 1,967; one test fails on each tree, the same one on both -
  `test_a_crash_says_its_last_words` and `test_first_run_without_backend_picks_hip_on_an_amd_only_pc` - both `main`'s own.
- **The tree's checks** on `4f9323b9` (`a0/tree-checks.status`): the rules over the whole tree `0 file(s) changed`;
  the pipeline's three selftests 3 of 3; the port's script tests 150; the parity map's 31.
- **The build** (`a0/build-all.status`, 04:25 to 04:57 UTC): every executable of `build-sycl-aot`, 59 steps, 0 errors.
  The engines `43951d8711b7` (GLM) and `9404762a9b62` (DeepSeek); before the merge `3e9696f5a208` and `7a33b385484e`.
- **The gate** (`a0/gate/gate-status.log`, 04:57 to 05:29 UTC, on `4f9323b9`): DeepSeek's three tests 3 of 3 (first,
  then on each B60); the pipeline's selftests 3 of 3; `moe_parity` passed on each B60 (the port's kernels 1.24 to
  3.68 times the twin's on the 28 pairs it times); the port's label (`ctest -L sycl_glm`) 17 of 17 on each B60; the
  stream hand-over with both cards named 1 of 1; the QA of both engines through the server 21 of 23 each, `cli-help`
  and `adv-empty-messages` failing - the same two as in the gate of v1.2.9.
- **The known-answer patterns**: Maya-M's fifteen, 11 of 15 against the reference's 11 of 15 - the same eleven, the
  texts alike in all eleven, none lost, none gained (the reference's four failures are its own:
  `remainder-2027-by-7`, `change-word-problem`, `count-primes-10-to-30`, `count-fruits`); DeepSeek's nineteen,
  18 of 19, none lost. For Maya-M this was read twice, and the first reading was not the comparison the gate is
  designed for. At the gate the reference's answers were a file: those the engine `67b18405afd7` gave at the gate of
  v1.2.9, taken over with the gate's scripts (byte for byte but for the goal folder's name in one path), so no
  reference engine was started while the status line named the engine from before the merge as "the one from
  before". That engine (`3e9696f5a208`) was run on the fifteen afterwards, 06:10 to 06:15 UTC, against the merged
  engine's answers on file: 11 of 15 against 11 of 15, the same eleven, the texts alike in all eleven, none lost,
  none gained. So the merged engine answers as the engine from before the merge, and as the engine of 2026-12-08.
  DeepSeek's reference is the engine from before the merge, started in the gate.
- **The decode, the run-to-run band** (`a0/gate/ab-quiet-status.log`, 05:30 to 05:47 UTC; both arms with
  `MAYA_SYCL_MOE=1`, 420 tokens, the engine's own clock): the engine from before the merge 32.571, 32.644 and 32.759
  ms a token; the merged one 32.705, 32.692 and 33.071; drafts 417 of 418 in each; one answer in the six runs. The
  prompt of the third run on the merged engine took 4,331 ms against 2,740 to 2,768 in the other five.

**Open.**

1. The cooperative launch's refusal, on which maya's fix of the freeze 1447 relies, does not exist on this runtime:
   measured above. A grid of `hc2` or `hc3` the card cannot hold resident would spin as before the merge; the count
   `hc_mode` makes first is the port's only guard.
2. Seen in `G023` and not this section's: the B60 with the display on it (`card0`) ran 2 to 5 times slower on some
   prompts, prefill and all, and normally again on the next.
3. The QA's two checks (`cli-help`, `adv-empty-messages`) fail on the server of `main` too, since before this merge;
   they are the QA script's of 2026-11, not the engines'.
4. On `mw00/project-maya` the workflows a pull request from the fork starts wait at `action_required`, for a
   maintainer's approval.

The claims of this section are read back from the files by `a0/audit.py` (`a0/audit.txt`).

---

### 39. Served-request profile, batched-step row switches, coalesced multi-row Q6_K (`mv_q6_nt<2..8>`), and on-device `skip` fix (2026-12-12)

- **Served lone request vs engine harness (G026, `323a15fa`, engine `43951d8711b7`, no engine change):** timed 9 prompt kinds x 2 rounds (`plain` and `prof` with `MAYA_GLM_SPEC_PROF=1`). A lone served request is bound by one host thread handing launches to both cards (`enqueue tail` 18.1 to 22.7 ms + `enqueue head` 11.5 to 15.7 ms = 72 to 87% of the step). Short integer list (`list`, 33.28 ms/tok) vs 2K prose (`instr@2k`, 49.63; `text@2k`, 51.76): context adds ~6 ms (`list` 34.23 -> `list@2k` 40.36 in `prof`, mostly `wait tail` +3.10 ms); prose adds ~10 ms (`list@2k` 40.36 -> `instr@2k` 50.18: wrong-draft `redo` +6.74 ms with 68.1 to 76.6% prose acceptance vs 100.0% on integers, plus host enqueue +4.28 ms; pool misses ruled out because prose hits the VRAM pool more often, 41.3 to 43.8% vs 33.4 to 34.5%).
- **Existing two-thread lone handing (`MAYA_GLM_SPEC_ENQUEUE_PAR=1`, `specpar`):** cut 12.0 to 16.3% across all 9 lone kinds (`list` 33.28 -> 27.85, `text` 41.58 -> 35.71, `instr@2k` 49.63 -> 43.11, `text@2k` 51.76 -> 43.90, `instr@8k` 52.96 -> 45.56 ms/tok; 4488 positions, 84.1% accepted). Limited to 5.0 to 7.9 ms saved instead of all 11.5 to 15.7 ms by 46% two-thread launch contention in Intel's Level-Zero V2 adapter (`launch.cpp`, 20,000 empty launches: default V2 4.35 us/launch on 1 thread vs 6.28 / 6.45 us on 2 threads, wall 7.64 us).
- **Four batched-step row switches + `UR_L0_V2_FORCE_BATCHED=1` (G026):** under `MAYA_GLM_EVEN_GROUPS=2`, 2 requests run two 1-row groups (`n=1`), so `ROWS_ATTN`, `ROWS_BATCH`, and `ROWS_SMALL`'s grouped-MoE hook do not execute at 2 requests. At 4 requests (two 2-row groups, baseline synthetic 48.7 / 48.9, real 2K x 2 mean 31.80, 2K x 4 mean 36.72): `MAYA_GLM_ROWS_ATTN=1` synthetic 46.1 (-5.5%), real 37.12 (flat); `MAYA_GLM_SKIP_EMPTY=1` synthetic 48.5, real 36.90 (flat); `MAYA_GLM_ROWS_BATCH=1` regressed 40.2% synthetic (29.2) and 20.7% real 2K x 4 (29.11) because `hc_rows` is disabled on SYCL leaving only slow `kda_layers`; `MAYA_GLM_ROWS_SMALL=1` alone gates out its DSA batching (`small = attn && rows_small_on()`) and only flips `win_group_par_kernel` (synthetic 49.0 flat, real 2K x 4 38.35 +4.4%). `UR_L0_V2_FORCE_BATCHED=1` cut empty launches 24 to 30% (3.30 / 5.34 us) but regressed real Maya everywhere (`2048 x 2` 25.95 -18.4%, `2048 x 4` 29.10 -20.8%, lone `specpar` +29.4 to +41.1% slower per token) and hit `UR_RESULT_ERROR_DEVICE_LOST` on shutdown. Leave all five off.
- **Root cause of weak 2 -> 4 request scaling and `MAYA_GLM_SPEC_CANCEL=1` crash (G026 -> G027, commit `167fba66`):** `mv()` (1 row) called coalesced `sycl/native/mv_q6.cpp` (up to 378 GB/s, hit by 2 requests as two 1-row groups), whereas `mv_nt_launch<NT>` (`nt >= 2`, hit by 4 requests as two 2-row groups) had no `mv_q6` hook and fell back to uncoalesced `mv_kernel_t_nt<14, NT>` (163 to 199 GB/s, re-reading and re-unpacking each 210-byte Q6_K block `NT` times). Meanwhile `sycl/native/mv_q6.cpp:107` read `const int skip_now = skip ? *skip : 0;` on the host CPU even though `skip` is device USM (`F->spec_skip_d`), causing 4/4 `SIGSEGV` crashes under `MAYA_GLM_SPEC_CANCEL=1`.
- **Change (`167fba66`):** added `term_nt<Odd, NT>` and `lane_sum_nt<NT>` (`sycl/include/maya/sycl_q6_row.hpp`) and `kernel_nt<NT>` / `mv_q6_nt()` (`nt = 2..8`, `sycl/native/mv_q6.cpp`, `sycl/include/maya/sycl_mv_q6.hpp`, gated by `MAYA_SYCL_MV_Q6`), wired into `mv_nt_launch<NT>` via `sycl/tools/fixups.d/src/kernels/cuda/glm_fast.dp.py`; moved `skip` into `Batch` and checked `if (b.skip != nullptr && *b.skip) return;` on-device inside `kernel()`; extended `sycl/tests/mv_q6_parity.cpp` for `nt = 1..8` and device USM `skip`.
- **Measured (G027, rebuilt `maya` `6c21ee2c5d38` vs backed-up `43951d8711b7`, two B60s + two MI50 helpers):**
  - `mv_q6_parity` passed (0 failures) on both `level_zero:0` and `level_zero:1`: `nt=2` projections `427 -> 250 us` (331 GB/s, **1.71x**), head `2610 -> 1502 us` (346 GB/s, **1.74x**); `nt=4` **1.53 to 1.57x**. Standalone `bench_mv_q6_nt` (480 cases + device `skip=0/1`, 0 failures on both cards): `dsa out` `nt=2` **1.85 to 1.88x**.
  - Interleaved synthetic `MAYA_GLM_MULTI_BENCH=4,512,256,32`: `48.4` / `47.6` (mean **48.00 tok/s**, 12.0/seq) -> **`58.5` / `58.4` (mean `58.45 tok/s`, 14.6/seq, +21.8%)**, 100% token-identical across all 5 streams (`[258, 258, 258, 258, 257]`).
  - Paired real-prompt server bench (`2048:2, 2048:4, 8192:2, 8192:4`, 2 rounds each): `2048 x 4` **`37.35 -> 41.92 tok/s` (+12.2%)**, `8192 x 4` **`35.23 -> 44.10 tok/s` (+25.2%)**; 2-request cells (1-row groups) stayed `31.77 -> 31.95` and `31.93 -> 30.29`.
  - `MAYA_GLM_SPEC_CANCEL=1` + `MAYA_GLM_SPEC_ENQUEUE_PAR=1` (`speccancel-fixed`): `exit 0` across all 19 requests (warm-up + 18 measured) in 516 s, **0 SIGSEGVs**, `4361` speculative positions (`84.9%` accepted; cancel confirmed active in log; saves ~1 to 4% on long prose over `specpar` alone because lone decode is host-enqueue-bound).

### Merge of `main` at v1.2.14 (`7feea0ab`, 2026-12-12)

- **Merge (`77df8ad0`) and twin regeneration (`91089c1d`):** 78 commits (1 merge), 125 files; 9 conflicts resolved (`CHANGELOG.md`, `docs/INTEL_ARC.md`, `docs/qwen4moe/PARITY.md` regenerated clean at 117 rows / 1809 items, `include/maya/core/remote_experts.hpp`, `src/core/glm_fast_path.cu`, `src/core/glm_prefill.cu`, `src/core/remote_experts.cpp` composing upstream's pre-spawn prompt registration with `xchg_create`/`xchg_map` and the SYCL copy-staging fallback, `src/kernels/cuda/glm_fast.cu` keeping `glm_hip_down::moe_down_multi` ahead of `gfx906` IQ3_XXS, and `tools/intel_src_pass.py` updated to pass 5/5). Full-list 187-unit regeneration (`migrate.sh`) updated 13 changed units + 10 new headers; five fixups rules updated (`glm_fast_path.dp.py`, `glm_fast_state.hpp.py`, `glm_model.dp.py`, `glm_batch.dp.py`, `ds4_model.dp.py` routing CUDA-only `MAYA_DS4_GRAPHS` to upstream's HIP no-op stubs) plus pass-21 template-call matching in `fixups.py`; second `fixups.py` pass `0 file(s) changed`.
- **Merged-tree gate (`91089c1d`):**
  - Rebuilt `build-gfx906/maya-glm-helper` (`0443ba6d4d02`, exit 0, 237 s) and all 7 SYCL AOT targets (`maya` `df683cf022eb`, `maya-ds4` `2e2a6c9b732d`, `mv_q6_parity`, `moe_parity`, `ds4_gguf_test`, `ds4_route_count_test`, `ds4_multi_attn_test`, exit 0, 1,797 s).
  - **10/10 GPU checks passed** across both Arc Pro B60 cards (`mv_q6_parity` 0 failures, `moe_parity` 0 failures, `ds4_gguf_test` ALL OK, `ds4_route_count_test` 12/12, `ds4_multi_attn_test` ok on both `level_zero:0` and `level_zero:1`).
  - **215/215 Python tests OK** (`sycl/tools/{fixups,migrate,sources}_test.py` 188, `tools/test_maya_sycl.py` 22, `tools/test_intel_src_pass.py` 5) and `parity_inventory.py --check` clean.
  - End-to-end `MAYA_GLM_MULTI_BENCH=4,512,256,32` on merged `maya` (`df683cf022eb`) + rebuilt `maya-glm-helper` (`0443ba6d4d02`): `exit 0` in 195 s, `multi_q6_log=1`, **`59.7 tok/s` total (`14.9`/seq)**, `256 of 256` match, clean teardown.

### 40. gfx906 kernels for the helper's token call, the draft vocabulary on two GPUs; the verify windows, the KDA graphs and the helper's adapt measured and left out (2026-12-12 to 2026-12-13)

- **Record:** `G029-four-decode-levers/a0/README.md` under the evidence root; `a0/audit.py` reads its claims back from the files, 248 of 248. The base `811ee5b8`: engine `df683cf022eb`, helper `0443ba6d4d02`; the delivered build: engine `9b254303c69d`, helper `a4d37e7d6ebd`.
- **Lever 1, `MAYA_GLM_MULTI_MTP` 1, 2 and 3 - not kept.** A request's own decode rate, the median over the kept rounds of the server bench (its aggregate falls when one answer ends early: the base's two measured 8192 x 4 rounds, 36.11 and 38.28 tok/s, held answers of 69 and 122 tokens among 256s), at 2048 x 1 / 2 / 4 and 8192 x 2 / 4: `0` 22.60, 13.73, 6.88, 11.43, 4.75; `1` 24.40, 12.80, 6.32, 10.30, 4.28; `2` with `MAYA_GLM_SPLIT_ROWS=6` 23.45, 11.77, 5.80, 10.65, 4.33; `3` with `MAYA_GLM_SPLIT_ROWS=8` 23.25, 11.47, 5.85, 9.32, 4.08 tok/s - 7 to 18% slower at two and four requests although 76.7 to 82.6% of the drafts are accepted: a conversation's window of 2 to 4 rows fills a group of 4 rows with two conversations where the plain step holds four, and the windowed step takes 1.9 to 2.0 of the plain step's time; `SPLIT_ROWS` 6 and 8 (477 and 668 MB of scratch against 286) do not win it back. The expert pool's slots 1958 / 1961 -> 1892 / 1881 at `3`.
- **Lever 2, gfx906 kernels for the helper's token call - kept, no setting.** `src/kernels/cuda/glm_hip_down.cu`: `moe_gate_up_iq2s_lds8_kernel` (IQ2_S gate/up, 8 warps a block, the codebook grid in shared memory) and `moe_down_hip_rpw2_kernel` for IQ3_S down, gfx906 only (`MAYA_HIP_EXPERTS_LEGACY=1` turns every tuned path off); `GlmExpertHelper::start` tries `glm_hip_down::moe_gate_up_token` (IQ2_S on gfx906 only) and `glm_hip_down::moe_down` before the generic kernels. A call 10 to 29% shorter (IQ2_S gate/up 90.7 / 105.2 / 134.9 -> 77.3 / 86.4 / 114.1 us for 5 / 6 / 8 experts; IQ3_S down 49.3 / 57.7 / 75.2 -> 44.6 / 52.5 / 67.6; IQ3_XXS down 42.8 -> 42.2). Bit-identical on every fixture: the prototype (0 of 11,520, 16,384 and 65,536 bytes), `hip_expert_kernel_bench --window --parity-only` on both MI50s (4 fixtures x 48 cases), a program over the helper's own dispatch (`parity_prod.cpp`: 144 comparisons, 0 differ a card), the pack's checksum `-179346.446503878`, the engine's self-check (max rel_L2 9.72e-05 and 1.16e-05 on 84 and 88 experts, the same with both helper programs), the engine's bench's token files. **End to end: the engine's bench (`MAYA_GLM_MULTI_BENCH=4,512,256,32`) at four requests 57.83 -> 60.90 tok/s, the means of three starts each (+5.3%); the kernels alone 61.45 (+6.3%); the delivered build 62.0 and 61.7.** On real prompts through the server nothing to see over the noise: starts of one configuration are up to 7% apart.
- **Lever 3, `MAYA_GLM_SPEC_DRAFT_VOCAB=1` - kept, opt-in; in the user's config.** On a split of two GPUs the draft block's head passed the whole vocabulary (154,880 rows, 496 MB) because `mtp_draft_setup` and `fast_mtp` in `src/core/glm_fast_path.cu` gathered the draft vocabulary only for `n_parts_ > 2`; the setting lifts that gate: 98,741 rows, 316 of 496 MB. Three pairs of starts, one conversation: the draft step 2.87 -> 2.38 and 2.78 -> 2.30 ms, 2.84 / 2.78 / 2.89 / 2.79 -> 2.35 / 2.29 / 2.38 / 2.31 ms, 3.16 / 2.78 / 2.83 / 2.82 -> 2.37 / 2.31 / 2.37 / 2.32 ms - 0.46 to 0.51 ms less on every ask but one cold first; a token 0.38 to 0.86 ms shorter in two of the pairs (1.1 to 3.1%) and 1.40 to 5.78 ms in the third, whose whole-head start was the slower one to begin with (a first reading of 5 to 6% was that pair's). The drafts accepted the same (250, 188, 251 and 187 of 254), the helper's traffic the same, every answer word for word the whole head's. At four requests nothing to see (0.5%).
- **Lever 4, the host's launches - measured, not kept.** A graph is cheap on the B60: 3.7 us a direct launch against 0.70 us a node in a graph of 360, submitted in 3.5 us. `MAYA_GLM_KDA_GRAPH=1` halves the handing (`enqueue tail` 14.25 -> 7.41 ms a step; `enqueue layers` 9.15 -> 2.92 ms a call) and moves no token (27.24 -> 27.22 and 34.00 -> 34.11 ms; 92,775 replays in a server run without an invalidation): the tail card's chain bounds the round. A graph of the batched rows step (62.3 -> 61.3 tok/s) and an asynchronous hop to the next card (61.3 -> 60.9) were reverted. Five timers of a boundary under `MAYA_GLM_SPEC_PROF` (`glm bnd prof CUDA<n>`) found the helper's adapt at 2.8 to 4.1 ms a boundary on the tail card; a switch to run it at every N-th boundary (0, 4, 16, 64) moved a lone conversation within 2% of its mean and cost 5.3% at four requests (56.9 and 60.0 against 61.6 and 61.9 tok/s in one session): removed, the timers kept, and a mutex around `graph_mgr`'s maps in `sycl/include/dpct/graph.hpp`.
- **The delivered build** (`G029-four-decode-levers/a0/final4/`): the full-list regeneration (1,424 s), the HIP build (139 s), the SYCL build (1,103 s), the ten gates, the Python suites (5 and 164 tests), the server bench on real prompts (a request 25.40 / 14.10 / 7.12 / 23.65 / 11.25 / 4.78 tok/s).

### Merge of `main` at v1.2.15 (`18d61f45`) and v1.2.16 (`58ad9406`), and `ds4` `glmf_hook` fix (2026-12-13)

- **G029 commit (`b9fb057e`), v1.2.15 merge (`7887da35`), twin regeneration (`a47316c7`), `ds4` `glmf_hook` fix (`745c0f74`), and v1.2.16 merge (`7a242f97`):**
  - Merged `origin/main` at v1.2.15 (`18d61f45`, 32 commits, 107 files); resolved 6 conflicts (`CHANGELOG.md` keeping Unreleased above v1.2.15, `docs/qwen4moe/PARITY.md` regenerated clean at 117 rows / 1,813 items, `maya.py` keeping `--backend sycl` + main's experimental HIP list, `src/core/glm_fast_path.cu` keeping `peer_sync()` ahead of `MAYA_GLM_HELPER_KEEP_TEST`, `src/core/glm_prefill.cu` applying #1688's `pready_ok` guard to `S->ev_pready[pre_b]`, and `tools/intel_src_pass.py` carrying main's tables with 5 `KEEP_AMD` + 16 `LINE_PATCH` shifted line hints, passing 5/5).
  - Full-list 187-unit regeneration (`migrate.sh`, 1,220 s) updated the 9 changed units + 3 migrated headers + 2 new header symlinks (`glm_ampere_safety.hpp`, `ds4_iq_dn_pair.hpp`); updated `fixups.d/src/core/glm_prefill.dp.py` (`COPY_LANE` for #1688's `pready_ok` guard) with unit test; whole-tree second `fixups.py` pass `0 file(s) changed` (191 s).
  - **v1.2.14 `ds4` regression caught by known-answer patterns and fixed (`745c0f74`):** both pre-merge v1.2.14 (`2e2a6c9b732d`) and pre-fix v1.2.15 (`52dcab840478`) `maya-ds4` hit a deterministic `class=ccs` `0x0` null-pointer fault (`UR_RESULT_ERROR_DEVICE_LOST`) at token 9 of pattern 7 even with `MAYA_DS4_STREAM=0`. Root cause: `glmf_hook` (`sycl/src/ds4/ds4_kernels.dp.cpp:114`, added in v1.2.14) erased `const void *kernel` to `void (*k)()` for `graphs::note` and passed `k` to `dpct::kernel_launcher::launch(k, ..., vp, ...)`, which matched `template <typename FuncT>` (`p_num = 0`) instead of `launch(const void *, ...)` (`kernel_function_ptr_map` lookup) and called `moe_win_group_*_kernel_wrapper(const MoeWin w)` with zero arguments. Audited all other `kernel_launcher::launch` sites in `sycl/` (sole affected site); added a rule in `sycl/tools/fixups.d/src/ds4/ds4_kernels.dp.py` passing `kernel` (`const void *`) plus unit test `test_ds4_glmf_hook_passes_const_void_pointer`; second `fixups.py` pass `0 file(s) changed`.
  - Folded `origin/main` at v1.2.16 (`58ad9406`, 3 commits, 8 files: `src/qwen4moe/` + `VERSION`, `CHANGELOG.md`, `docs/{SETTINGS,qwen4moe/PARITY,qwen4moe/SWITCHES}.md`, `tools/qwen4/parity_map.json`; 0 twinned/GLM/DS4 paths changed); `CHANGELOG.md` resolved and `PARITY.md` regenerated clean (117 rows, 1,814 items).
- **Merged-tree gate (`G030-commit-merge-v1-2-15-update-pr/a0/`):**
  - Rebuilt `build-gfx906/maya-glm-helper` (`8c8ef4964362`, exit 0, 143 s), `build-sycl-aot/maya` (`f87cf707c6c8`, exit 0, 1,972 s), and fixed `build-sycl-aot/maya-ds4` (`fb69c8546ef2`, exit 0, 1,786 s) plus every `ctest -L sycl_glm`, `ds4_*`, and v1.2.15 CPU test target.
  - **v1.2.15 CPU & SYCL selftests:** `ds4_iq_dn_pair_test` PASS (2,000 bit-exact trials), `glm_ampere_safety_test` PASS, `sycl_{fixups,migrate,sources}_selftest` 3/3 PASS.
  - **Both Arc Pro B60s (`level_zero:0`, `level_zero:1`, and `0,1`):** `ctest -L sycl_glm` **17/17 PASS** on card 0 and **17/17 PASS** on card 1; `ctest -R '^ds4_'` **3/3 PASS** on card 0 and **3/3 PASS** on card 1 (re-verified after `745c0f74`); `stream_wait_event_test` on `0,1` **1/1 PASS**.
  - **Both Instinct MI50s (`HIP_VISIBLE_DEVICES=0`, `1`):** `hip_expert_kernel_bench --parity-only` PASS (`bit_identical=yes`) and `--window --parity-only` PASS (`48 cases, 0 differ`) on both cards; G029 `parity_prod` (rebuilt against merged `build-gfx906` libs) **`144 comparisons, 0 differ: PASS`** on both cards.
  - **Python suites:** port suites **247/247 OK** (31.8 s on `7a242f97`) and `parity_inventory.py --check` clean (117 rows, 1,814 items). Maya's full suites beside `origin/main` (`18d61f45`): `serve` 1,655 vs 1,607 and `tools` 1,994 vs 1,901, matching the exact same single pre-existing failure each (`serve.test_telemetry.ReaderProcess.test_a_crash_says_its_last_words`, `test_maya_hip.HipSetupTests.test_first_run_without_backend_picks_hip_on_an_amd_only_pc`).
  - **Known-answer patterns (fresh runs of both engines):**
    - GLM (`maya` `f87cf707c6c8` + helper `8c8ef4964362` vs pre-merge `9b254303c69d` + `a4d37e7d6ebd`): **PASS, 11 of 15 vs 11 of 15, 11/11 passing answers text-identical**, 0 lost from reference.
    - DeepSeek (`maya-ds4` `fb69c8546ef2` vs pre-v1.2.14 `G025/engine-before-merge/maya-ds4` on the default streaming path): **PASS, 18 of 19 vs 18 of 19, 18/18 passing answers text-identical**, 0 lost from reference, slowest answer 42.7 s.
  - **G029 A/Bs hold on the merged binaries (`maya` `f87cf707c6c8`, `helper` `8c8ef4964362`):**
    - Lever 2 (`MAYA_GLM_MULTI_BENCH=4,512,256,32`, 2 interleaved reps): `MAYA_HIP_EXPERTS_LEGACY=1` `60.0` / `59.6` (mean **59.80 tok/s**, 15.0/14.9 per seq) -> tuned gfx906 kernels **`63.3` / `62.7` (mean `63.00 tok/s`, 15.8/15.7 per seq, +5.35%)**; all 4 runs 100% token-identical (`256 of 256`, `multi_q6_log=1`).
    - Lever 3 (`MAYA_GLM_SPEC_DRAFT_VOCAB=0` vs `1`, lone served decode with `MAYA_GLM_SPEC_PROF=1`, 2 interleaved reps): all 16 responses (256 tokens each) 100% text-identical; draft step `2.87/2.80/2.87/2.80` -> **`2.34/2.31/2.39/2.31` (−0.50 ms/step)** in pair 1 and `2.84/2.78/2.82/2.80` -> **`2.39/2.32/2.39/2.33` (−0.45 ms/step)** in pair 2; pair 1 end-to-end `35.93/28.39/41.08/33.06` -> **`37.39/29.46/42.57/33.81 tok/s`** (+2.3 to +4.1%), pair 2 `36.17/29.19/42.06/33.16` -> `36.23/29.20/42.02/33.23 tok/s`.

### 41. IQ4_XS and Q5_K in the port's MMQ: Maya-L's prompts read in batches on the two B60s (2026-12-13)

- **Record:** `G031-maya-l-arc-mi50-bench/a0/README.md` under the evidence root; `a0/audit.py` reads its claims back from the files, 123 of 123. The base `6ddd347f`: engine `f87cf707c6c8`, helper `8c8ef4964362`; the delivered build: engine 74d0f108efd6 (commit `19fc6be5`), the helper unchanged.
- **The model.** GLM-5.3-Flash Maya-L, IQ3_S: four shards, 156.32 GB, checked against the HuggingFace API's live LFS oids (`maya.py`'s pinned table names an earlier upload's). 46 blocks and one NextN draft block; the MoE trunk is layers 3 to 44, 42 x 288 = 12,096 experts, 144,124,674,048 bytes. Hidden size 4096 and an expert's feed-forward 2048, Maya-M's geometry, but an expert is 11,665,408 or 12,976,128 bytes, 2.2 times Maya-M's. Gate and up IQ3_S on every layer; down IQ4_XS on 34 layers (7 to 40) and Q5_K on 8 (3 to 6 and 41 to 44).
- **What was missing.** The batched prompt path asks `mmq::supported(t)` for a layer's two types (`expert_mmq`, `glm_prefill.cu`); the port's MMQ had five, so every Maya-L prompt stayed on the token path (`glm prefill: CUDA0 has no prompt path (not covered: blk.3 experts (types 21/13) ...) - token by token`, `prefill_batched=0`): 76 to 151 ms a token served.
- **The two types (`sycl/native/mmq.cpp`, `19fc6be5`).** `IQ4XS` on `Scaled<1>`: one scale a sub-block, `d * (ls - 32)`; a sub-block's 16 codes hold its first 16 weights in their low nibbles and its last 16 in the high ones (`kvalues_iq4nl`). `Q5K`, a trait of its own: a weight `d * sc * q - dmin * mn`, the minimum through the offset slot IQ1_S uses for its delta, `scales` and the two `term`s written as IQ1_S's, so both product kernels run one function and give the same bits. The shape of the decode is worth six times in the SIMD kernel: a code at a time left `MulMatQ<Q5K>` at 49 to 77 GMAC/s and had the backend recompile that one kernel; a word's four codes folded to their five bits at once give 283 GMAC/s and take the matrix kernel from 11.2 to 8.2 ms. `mmq_parity`: 672 products over 7 types, both kernels the same bits, 234,388 q8 blocks bit for bit, on both cards and twice. `mmq_parity --bench`, 8 experts x 256 rows, the matrix units of card 0 / card 1: IQ4_XS 9.12 / 9.30 ms (1883 / 1847 GMAC/s), Q5_K 8.23 / 8.24 ms (2087 / 2084), Maya-L's gate/up 4096 x 4096 in IQ3_S 20.41 / 20.67 ms (1684 / 1662).
- **Where it lands (`MAYA_GLM_RAM_HEADROOM_GB=8`, `helper`).** A B60's expert pool 1,429 and 1,431 slots (15.77 and 16.10 GB), 24 % of its part's 6,048 experts (Maya-M 32 %); an MI50 2,822 and 2,787 experts; the pinned RAM tier 1,934 and 2,250 slots, which holds every expert no card holds. With the prompt path on: pools 1,423 and 1,426, the RAM tier 1,939 to 1,969 and 2,016 to 2,047 slots - the path borrows 3,138 MB of the pool while a prompt runs and keeps 1,188 MB of host memory for its landing ring - and about 150 of CUDA1's experts outside every tier, read from disk when routed. At 16 GB 250 experts are outside every tier and four synthetic requests decode at 9.9 tok/s against 25.6 at 8: Maya-L wants 8.
- **Prompts, through the server, warm (the token path / the batched path):** 525 tokens 55.0 s, 10 tok/s / 13.6 s, 39 tok/s; 2,061 tokens 196.6 s, 10 / 18.4 s, 112 tok/s; 8,205 tokens not read / 37.7 s, 218 tok/s. A round: 512 x 1 71.7 -> 34.9 s, 2048 x 4 745.8 -> 115.8 s. Where it goes: a chunk stages 20 to 22 GB on each B60 whatever its length (a 524-token prompt moves 18.51 GB against a 2K prompt's 20.17), the first card's PCIe 3.0 x4 lane takes 12.9 s of the 2K prompt's 13.6 on CUDA0 and the second card's layers wait for them; `glm prefill prof` puts `moe_staged` at 72.5 % of CUDA0's stream time. Maya-M for comparison: 2K in 8.5 s (244 tok/s), 8K in 23.1 s (357 tok/s), 3.44 GB for a 2,060-token chunk on CUDA0.
- **Decode, 256 new tokens (the token path / the batched path):** the engine's synthetic bench 16.1 / 16.3 tok/s alone and 25.6 / 30.0 at four requests; through the server at 2048 x 1 / 2 / 4, all requests together, 15.3 / 11.0, not run / 16.8, 23.9 / 21.0 tok/s; at 8192 x 1 / 2 on the batched path 8.9 / 14.4 tok/s. Maya-M: 25.41 / 32.00 / 40.83 and 23.67 / 31.37. Five prompts asked alone: 9.2 to 24.2 tok/s against 10.3 to 23.8, the sanity question right on both engines (2812).
- **An answer starts slowly after a batched prompt.** Its first 36 tokens at 2.8 tok/s, 8.2 to the 77th, then the token path's rate (12.7 against 13.3 tok/s); over 256 tokens the batched path is 8.5 to 28.5 % behind in every server cell. Averaged over those tokens it fetches 2.73 against 0.44 experts a token over PCIe from the RAM tier, reads 0.55 against none from disk (8.4 ms), and promotes 3.27 against 0.46 into the pool, with the VRAM hit the same (38.5 against 39.5 %); CUDA0's device time 79.2 against 48.6 ms a token. My reading, not a measurement: the pool the prompt path borrowed is filled again while the first tokens are decoded. Not tried: a prompt path that hands the pool back full or does not borrow from it; a RAM tier that keeps the 150 experts now outside it.
- **Answers.** Open-ended prompts do not repeat under greedy decoding on this setup, on either engine: eight documentation fragments asked alone twice gave 1 identical pair of 8 on the batched path's engine, on the token path's 1 of 4; four asked at once against alone 0 of 16. Every answer coherent; the sanity question and "list the integers 1 to 120" stable on both.
- **Not measured:** what the tuned decode kernels would give on Maya-L's types (`sycl/native/moe_experts.cpp` takes gate/up in IQ2_S and down in IQ3_XXS and IQ3_S only); Maya-M with the slow start of an answer looked for.
- **The gate of `19fc6be5` (`G032-commit-mmq-maya-l-update-pr/a0/`, 2026-12-14).** The default target of `build-sycl-aot` built in 1,832 s at 02:00:34 UTC (63 steps, 34 executables relinked, `maya-ds4` `46cdd5bdbcf8` among them); `maya` `74d0f108efd6` needed no relink: the committed `sycl/native/mmq.cpp` is the file it was built from on 2026-12-13 (the same sha, `9e80254bb20c06f3`; it embeds no build id), and a dry run has no work for it, for `mmq_parity`, `moe_parity` and `mv_q6_parity`. Both B60s: `ctest -L sycl_glm` 17/17 on card 0 and 17/17 on card 1, `ctest -R '^ds4_'` 3/3 and 3/3, `stream_wait_event_test` on both cards 1/1; `ds4_iq_dn_pair_test` (2,000 bit-exact trials), `glm_ampere_safety_test` and the three `sycl_*_selftest` pass. Both MI50s (the v1.2.16 gate's helper `8c8ef4964362`: no HIP source changed): `hip_expert_kernel_bench --parity-only` (`bit_identical=yes`) and `--window --parity-only` (48 cases, 0 differ) pass on each, `parity_prod` 144 comparisons, 0 differ on each. The port's Python suites 247/247, `parity_inventory.py --check` clean. The fifteen known-answer patterns on Maya-M (`p2p` on both sides, both engines started inside the run, 02:19:51 UTC): the engine `74d0f108efd6` against `f87cf707c6c8` of `6ddd347f` - **11 of 15 against 11 of 15, 11 of 11 passing answers text-identical**, none lost. Maya-L through the server with the committed build (`helper`, 8 GB of headroom, one start of 253 s): the batched path set up on both cards; a prose prompt of 43 tokens read in batches (20.8 s, the first batched prompt of its start) and its 256 tokens at 11.9 tok/s; "What is 38 * 74?" (29 tokens, token by token as a split reads every prompt under 32) answered 2812 (77 new tokens at 10.7 tok/s). Not run at this gate: Maya's full `serve` and `tools` suites (no Python file and no merge of `main` since the v1.2.16 gate) and the nineteen DeepSeek known-answer patterns (no `ds4` source changed, and `maya-ds4` `46cdd5bdbcf8` links no MMQ code: 0 `maya_sycl_mmq` symbols).
