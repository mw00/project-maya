# GLM-5.3-Flash Maya-XS on Arc Pro B60 cards with Maya's SYCL backend: one B60 reads an 8K prompt at 100 to 107 tokens/s on PCIe x4 (127 to 147 on x8) and decodes at 8.5 to 9.3 tokens/s; two B60s decode at 14.6 to 16.0 tokens/s, 33 with an MI50 beside each

2026-12-02. Host: one Xeon E5-2680 v4 (14 cores / 28 threads), 62.7 GiB of RAM, two Intel Arc Pro B60 (24 GB; PCIe
3.0 x4 at 03:00.0 and PCIe 3.0 x8 at 13:00.0 - the processor has PCIe 3.0 alone), two AMD Radeon Instinct MI50
(32 GB each), Linux 7.3.6 with the `xe` driver, KDE. GLM-5.3-Flash Maya-XS-IQ1_S (`--glm-pack`: 57.3 GB of routed
experts, 12,096 of them), engine v1.1.80 from the source of main at d8cadd89 and at 5ca032d3 (the two differ by a
default that the rows set themselves), built ahead of time for bmg-g21 with oneAPI 2026.2.1. Everything here was
measured with `maya.py --bench` (three greedy answers of 256 tokens, prompts of 2048 and 8192 tokens, each row after a
warm-up start), one GPU job at a time.

Run config: the settings the setup writes - `--max-context 32768 --prefill auto --kv int8 --expert-cache auto`,
`MAYA_GLM_RESERVE_MB=2048` (2.0 GB of VRAM free on every card in every row), `MAYA_GLM_RAM_HEADROOM_GB=8` with one
card and 16 with two; the helpers through `--mixed-gpus on` (`MAYA_GLM_EXPERT_HELPER=link`, `MAYA_GLM_HELPER_REG_GB=0`,
set by the server for a SYCL lead). The layer split over two cards is the engine's own: `[0, 24)` on the first card,
`[24, 45)` on the second.

## Against the targets

The targets this port was measured against: a prompt read at 400 tokens/s on one B60, a decode of 20 tokens/s on one
B60 and of 45 tokens/s on two. Every figure is the range over the row's runs.

| configuration | runs | decode (tokens/s) | against 20, or 45 | prompt of 2K tokens (tokens/s) | prompt of 8K tokens (tokens/s) | against 400 | reads from the disk (a token) |
|---|---|---|---|---|---|---|---|
| one B60, PCIe x4 - the card the setup takes | 3 | 8.5 to 9.2 | missed: 43 to 46 % of 20 | 60 to 62 | 100 to 107 | missed: 25 to 27 % | 0.2 to 0.8 |
| one B60, PCIe x8 | 3 | 9.2 to 9.3 | missed: 46 to 47 % of 20 | 89 to 99 | 127 to 147 | missed: 32 to 37 % | 0.5 to 1.3 |
| two B60s, a layer split | 6 | 14.6 to 16.0 | missed: 32 to 36 % of 45 | 85 to 87 | 127 to 137 | - | 0.0 |
| two B60s, an MI50 beside each (opt-in) | 2 | 32 to 34 | missed: 71 to 74 % of 45 | 98 | 141 to 147 | - | 0.0 |

None of the three is reached. [docs/INTEL_ARC.md](../../../docs/INTEL_ARC.md), "Measured against the targets", names
the limit of each by measurement.

## The rows that decided the port's defaults

Every attempt with its measurement and its decision is in the optimization ledger beside this page. The four that
moved a default:

| what was moved | where measured | before | after | decision |
|---|---|---|---|---|
| the RAM tier's headroom, 16 GB (Maya's) to 8 GB | one B60, PCIe x4 | 5.5 to 6.0 tokens/s, a token read from the disk a tenth of the time | 8.2 to 8.5 tokens/s, a thirtieth | kept: d8cadd89 |
| the experts of a prompt that 128 rows route to, through FP16 and BLAS | one B60, PCIe x4 | 58 and 87 tokens/s (prompts of 2K and 8K tokens) | 62 and 100 | kept: 36cfd509 |
| the same | one B60, PCIe x8 | 90 to 92 and 124 | 89 to 99 and 127 to 147 | |
| a prompt on a layer split cut into four chunks | two B60s, BLAS on both sides | one chunk: 127 to 137 tokens/s at 8K | four chunks: 119 to 124 | reverted: 5ca032d3 |
| the layer split at 17 instead of the engine's 24 (`MAYA_GLM_SPLIT=17`) | two B60s, BLAS | 14.6 to 16.0 tokens/s; 127 to 137 at 8K | 12.8 to 12.9 tokens/s; 168 to 171 | not the default: the prompt 23 to 35 % faster, the decode 12 to 20 % slower |

## An MI50 beside each B60

| configuration | decode | prompt, 2K tokens | prompt, 8K tokens | disk reads a token |
|---|---|---|---|---|
| two B60s, no helper | 14.6 to 16.0 tokens/s | 85 to 87 tokens/s | 127 to 137 tokens/s | 0 |
| **two B60s, an MI50 beside each** | **32 to 34 tokens/s** | 98 | 141 to 147 | 0 |
| one B60 (PCIe x4), no helper - before the prompt defaults and the 8 GB headroom | 5.9 tokens/s | 53 | 79 to 87 | 8.5 |
| one B60 (PCIe x4) + one MI50 - the same settings | 3.1 tokens/s | 53 | 87 | 54 |
| one B60 (PCIe x8), no helper - before them | 6.7 tokens/s | 90 | 120 | 9 |
| one B60 (PCIe x8) + one MI50 - the same settings | 3.1 tokens/s | 83 | 113 | 51 |

With an MI50 beside each of two B60s the processor lane has nothing to compute (0 ms of a token in every row) and a
token is 29 to 32 ms instead of 59 to 68; the helpers' tier is the lead's RAM tier mapped over PCIe, so nothing is read from
the disk. One B60 with one MI50 is slower than the B60 alone on this PC: a B60 holds 14.1 GiB of the experts and an
MI50 30.8, 45.8 against the model's 57.3 GB, and the rest is read from the disk - 51 to 54 reads and 230 to 242 ms of
a token.

## Answers beside Maya's HIP build on an MI50

A versioned set of fifteen known-answer patterns with programmatic checks (`sycl/tests/known_patterns.py`), run
against Maya's own HIP build on the same weights; the rule is that no answer the reference gets right is lost.

| configuration | starts | the rule held | what came out otherwise |
|---|---|---|---|
| one B60, the prompt read token by token | every start of the record | every | - |
| one B60, the prompt read in batches | 10 | 4 | one or two of three patterns whose first token this model holds weakly (`remainder-2027-by-7`, `count-primes-10-to-30`, `change-word-problem`) |
| two B60s, the prompt read in batches | 6 | 3 | `change-word-problem` three times |
| two B60s with an MI50 beside each | 8 | 0 | `change-word-problem` in every start, with the verify window batched or token by token |
| one B60 with one MI50 | 1 | 0 | three first-token near-ties |

The helpers compute the experts they own in the HIP build's numerics, which is how they come as close to that build as
it comes to itself; a first token that the model holds weakly follows where the experts sit.

## On main of 2026-12-02: the merge of 2026-12-03

Maya's main of 4c85ea5b (450 commits after the port's base) was merged into the port (7010f993) and the migrated
sources regenerated against it (96fb9a4c): nineteen units whose source main changed, three device headers main added
(the prompt's indexer in one pass, for sm_80 cards: compiled to nothing where it needs cp.async or mma, and its gate
closed on the port, a card reporting compute capability 6.1), and `ds4_peer_vmm.hpp` (no virtual memory management on
this backend: every lookup fails, and `api()` is not ok). On that tree, 2026-12-03: the full AOT build; `ctest -L
sycl_glm`, 11 of 11 on each B60 alone and the hand-over with both cards named; Maya's serve and tools suites fail the
same three tests as on main; the CPU configure and the HIP kernel library for gfx906 build; the port's procedure
replayed from a clean checkout gives the same files.

The four rows once each, 15:02 to 15:23 UTC, the configurations of the final table, the agent's process idle; beside
them the frozen tree's rows before the merge (96ee8263, one start each) and this record's ranges over the runs of each
configuration:

| configuration | decode (tokens/s) | prompt, 2K tokens | prompt, 8K tokens | the frozen tree, one start: decode, 2K, 8K | this record's ranges: decode, 2K, 8K |
|---|---|---|---|---|---|
| one B60, PCIe x4 | 8.3 (7.9 to 9.1) | 61 | 107 | 9.0, 58, 97 | 8.5 to 9.2, 60 to 62, 100 to 107 |
| one B60, PCIe x8 | 11.7 (11.0 to 13.3) | 99 | 145 | 9.2, 89, 142 | 9.2 to 9.3, 89 to 99, 127 to 147 |
| two B60s, a layer split | 17.1 (17.0 to 17.3) | 87 | 135 | 16.6, 86, 130 | 14.6 to 16.0, 85 to 87, 127 to 137 |
| two B60s, an MI50 beside each | 29.6 (27.9 to 34.5) | 97 | 146 | 33.4, 97, 141 | 32 to 34, 98, 141 to 147 |

Against the frozen tree's rows the prompts are faster or level in all four (of 8K tokens: 107, 145, 135 and 146
against 97, 142, 130 and 141), and the decodes are up on the x8 card and on two cards, down on the x4 card and with
the helpers. Against the record's ranges two decodes are above every figure of their configuration (the x8 card's and
the two cards') and two below it (the x4 card's and the helper row's); the prompts sit within the ranges or at their
top in every row but one, the helper row's 2K (97 against 98). What differs between a fast and a slow start is not
explained above, so one start each says nothing about the merge's own part in it.
The known-answer patterns in two starts on that tree: twelve of fifteen each, as in most starts before - one B60 (x8):
`count-primes-10-to-30` "11"; two B60s: `remainder-2027-by-7` "1" - and the other fourteen answers the engine of the
rows above gave, pattern for pattern.

## After the merge (2026-12-03): two steps on the prompt's speed

On the tree of the merge (de029ea2), the same day, 17:04 to 20:57 UTC. One start each.

| step | one B60, PCIe x8: decode, 2K, 8K | one B60, PCIe x4: decode, 2K, 8K | the setting |
|---|---|---|---|
| the merged tree, its defaults | 11.7, 92, 144 | 8.3, 61, 107 | - |
| the dequantizer to FP16 in a fast shape | 11.0, 100, 153 | - | - |
| the same, the processor lane off, every routed expert on FP16 and BLAS | 10.8, 129, 196 | 8.7, 65, 133 | `MAYA_GLM_PREFILL_CPU=0`, `MAYA_GLM_PREFILL_BLAS=1` |
| and the prompt's attention on the card's matrix units | 11.6, 153, 365 | 9.8, 76, 224 | and `MAYA_SYCL_ATTN_XMX=1` (opt-in) |

- **The dequantizer to FP16 in a fast shape** (`sycl/native/mmq.cpp`, ToF16Fast): the FP16 expert path dequantizes each
  heavily routed expert's weights once; the group's three magnitudes are now converted once and picked by each value's
  bits, the eight halves written as two 64-bit words. The same bits as before: `mmq_parity` holds the dequantized
  weights to ggml's decode rounded to half, in both shapes. Kept as the default. Its own part in the rows (144 to 153
  and 180 to 196 tokens/s at 8K) is inside what one start to the next shows on this port.
- **The prompt's attention on the card's matrix units** (`sycl/native/prompt_attn.cpp`, opt-in): the prompt path's own
  profile (`MAYA_GLM_PREFILL_PROF`) puts the attention at 24.9 s of 44.0 s of an 8K prompt's stream time on the x8
  card; with the kernel 4.1 s of 22.5 s. On the same input the kernel is six times the twin's plain F32 kernel (48
  against 298 ms for 512 tokens x 2048 cells on one B60). `prompt_attn_parity` holds it to a plain F32 kernel of the
  twin's arithmetic; the known-answer patterns with it on against the same engine with it off: 12 of 15, none lost from
  the reference. Kept as opt-in until its agreement with the HIP reference is run. With it the experts' phases are 57 %
  of an 8K prompt on the x8 card, and on the x4 card the bus is (34.5 s of a 36 s chunk is the copy lane).
- The x4 card draws this PC's screen: its reference row's three 8K prompts spread over 56 to 62 s; the x8 card's over
  0.1 s.

The same day, two B60s by a layer split (layers 0 to 23 on the PCIe x4 card, 24 to 44 on the PCIe x8), the settings
of the last row, one start each:

| | decode | 2K | 8K | the setting |
|---|---|---|---|---|
| two B60s, the layers split, the attention kernel off | 16.4 (8.6 to 16.5) | 110 | 126 | - |
| two B60s, the layers split, the attention kernel on | 14.8 (14.5 to 15.4) | 119 | 325 | and `MAYA_SYCL_ATTN_XMX=1` (opt-in) |

- **The split's two parts run one after the other.** An 8K prompt takes 15.1 s on the x4 card's 24 layers and then 9.4 s
  on the x8 card's 21: 0.63 s a layer against 0.45. With the kernel on an 8K prompt is 2.6 times faster on two cards,
  and both rows are below the x8 card alone (365 and 153): every layer on the x4 card is paid in series, and more.
- **A split prestages no experts** (`MAYA_GLM_PRESTAGE` is 160 on one GPU and 0 on a multi-GPU GLM-5.3-Flash split).
  On the x4 card's part of an 8K prompt: 3023 experts staged, 2995 resident, none prestaged; 7.1 s of its 15.1 s is
  its bus carrying 15 GB at 2.1 GB/s.
- The bench's two-card setup drafts with MTP (85 to 86 % of drafts accepted); the one-card rows above have no
  drafting, so the decode cells are not like for like. Decode read 14.5 to 15.4 tokens/s with the kernel on against
  16.4 to 16.5 with it off, in one start each: not yet separated. The kernel takes a batch of any size from one token
  up; whether it is the slower one at the small batches a decode step with drafting gives is not yet measured.

## A third step on the prompt's speed (2026-12-04): the expert copies beside the kernels, opt-in

Every SYCL queue of a card on this stack (oneAPI 2026.2, the `xe` driver, an Arc Pro B60) runs its commands one after
another, and a stream left waiting holds the card's one queue: nothing submitted after the wait runs, on any stream,
until it is over. So the port's compute stream and copy stream gave none of the overlap the CUDA streams do, and an 8K
prompt on the x8 card was a third copying: 160 prestaged experts and 43 to 99 staged ones a layer, 5.44 MB each at
6.9 GB/s. The driver gives a B60 a second queue group, copy-only; the copy lane (`sycl/include/maya/sycl_copy_lane.hpp`,
`MAYA_SYCL_COPY_LANE=1`) is a command list of it in the SYCL context. The settings of the last row above on both sides,
one start each (decode; prompts of 2K and 8K tokens, tokens/s):

| step | one B60, PCIe x8 | one B60, PCIe x4 |
|---|---|---|
| the attention on the matrix units, the copies on the copy stream | 11.6, 153, 365 | 9.8, 76, 224 |
| and the expert copies on the card's copy engine | 11.5, 204, **513** | 10.2, 87, **297** |

| | decode | 2K | 8K | the setting |
|---|---|---|---|---|
| two B60s, the layers split, the attention kernel and the copy lane on | 15.7 (15.1 to 16.2) | 150 | 345 | and `MAYA_SYCL_COPY_LANE=1` (opt-in) |

- **The lane alone made 6 %.** By the prompt path's own bench on the x8 card (two 8K prompts each): 22.3 to 23.0 s with
  the copies on the copy stream, 20.9 s with the lane as it first was. Two faults of the port held the rest. The layer's
  end read the prestaging's time through `get_profiling_info`, which returns when the event has (`cudaEventElapsedTime`,
  where the read came from, does not wait): right behind the call that issues the next layer's prestaging, it stood
  there for every copy, 126 ms a layer, and then failed, the port's streams having no profiling. And the copy stream was
  left waiting for the lane after every few copies, a gate the next layer's attention stood behind (a bench of its own: a
  short kernel on a second queue began 63.6 ms after the long one ended, when the waiting queue passed the lane's mark;
  0.0 ms without the wait). The reader reads only events that have completed (`elapsed_ms()`), and the compute stream
  waits for the lane's mark at the batches that read the prestaged experts.
- **With both mended:** 16.2 s an 8K prompt on the x8 card by the same bench, the three of the bench's start at 15.61,
  15.64 and 15.61 s; a warm MoE layer 288 ms against 402 by the engine's trace, with 16 of the 160 prestaged copies
  still in flight at the plan (none before) and the layer's end 172 ms after its plan against 290.
- **The answers:** the known-answer patterns with the lane on against the same engine with it off, in one start: 12 of
  15, none lost from the reference, the same twelve and the same three wrong answers on both sides.
- **What bounds an 8K prompt then** (the engine's own per-stage profile and trace, 41 MoE layers): the expert kernels,
  130 ms a layer, of which 0.30 ms a call before the first row (266 calls a layer); the 11 sparse-attention layers'
  attention, 503 ms from a layer's start to its plan against 117 in the 30 linear-attention ones; and about 10 ms a
  layer the compute stream waited for the last prestaged copies, until the staging ring of the next section. The x4
  card is the slower one for its bus: its three 8K prompts
  take 27.1 s against 15.6 s on the x8 card, for the same bytes.
- **Open:** the first prompt of a process cost 4.9 to 6.9 s more than a warm one in three starts that day (and 3.5 s in
  one with the lane off) and 0.1 to 0.9 s in the others: all of it before the copy lane's first mark (the chunk's lead,
  6.0 to 8.1 s against 1.1 to 2.3) and in the process's first-time work before the chunk (a 31 s request against 17).
  In the trace of one such start the first MoE layer's prestaging landed 4.5 s after the plan (15 to 45 ms in every
  other layer), the prompt thread generating code meanwhile; the disk tier's wait was under 50 ms there, and what
  makes that first prestaging slow in some starts is not found. The lane was measured on two B60s of one PC and is
  opt-in.
- **The disk tier:** a prompt reads 2.0 to 2.8 GB of its experts from the host's disk tier, and the prompt thread waits
  in a staged group for the reader thread to land them. In thirteen of twenty starts that day the wait was under 0.1 s in
  two prompts, in six 0.4 to 2.5 s and in one 4.7 s (20.8 s instead of 16.1 s on the x8 card), with the lane on or off
  alike. The engine's chunk line says it under `disk wait` (that field was never fed and read 0 until 2026-12-04).
- **This PC's x4 link:** while the cards transfer, the kernel logs PCIe correctable errors on the x4 card's path (bad
  TLPs and data-link timeouts on the root port `00:01.0` and the switch below it), about seven thousand lines an hour
  and hundreds more a burst that its rate limit suppresses. They are recovered by the link; the x4 row is as measured
  with them.
- **The expert call, one launch fewer (2026-12-05):** an expert routed by 128 rows or more went through FP16 and oneMKL
  in seven launches, the activation written in place as F32 rows and packed to FP16 in a call of its own; the port's
  `swiglu_rows_h16` writes the FP16 rows where the packing call stood (the rule `EXPERT_H16`), six launches. The down
  product's bits are the same (a bench of the call: none of 0.5 to 4 million values differ at 128 to 1024 rows), and the
  cut is small: 4 to 8 us a call at 128 to 256 rows of 0.33 to 0.37 ms, an 8K prompt's wall the same within what one
  start shows (16129 against 16141 ms on the x8 card, 533 tokens/s). The route's row threshold, measured the night
  before at 32, 64, 128, 256 and 640 rows (one start each, the second 8K prompt's chunk wall: 16393, 17106, 16141,
  22895 and 27882 ms): the default of 128 is the best of the five for the kernels as they are.

## A fourth step on the prompt's speed (2026-12-05): the staging ring, with maya's BF16 route and the recurrence opt-in

- **The layers, named right:** the 503 ms layers of the section above are the 11 sparse-attention ones (every fourth
  from 3 to 43); the 30 linear-attention (recurrent) ones take 106 to 117 ms to their plan.
- **The pin:** a linear-attention layer ended 275 ms after its start whatever its attention cost. Its prestaging (up
  to 160 experts, 870 MB, 146 ms on PCIe 3.0 at eight lanes) was copied once the layer before's staged copies were
  done and landed 20 to 46 ms after its plan; the expert kernels that read the last prestaged experts ended the
  layer. A chunked recurrence kernel that took 10 ms out of every such layer's attention (116.5 to 106.0 ms) moved
  the prompt's wall by 16066 to 16002 ms.
- **The staging ring** (the port's default; the rule `RING_DEPTH` of the prefill twin): maya's ring holds three
  groups of four staged experts, a group's slot free only after its kernels, which on this stack stand behind the
  prestaged experts' kernels (79 ms after each plan, the bus idle). The copy lane ran out of slots ten milliseconds
  after every plan. The port's holds 24 groups, 96 experts: a layer's staged experts all in flight at the plan, their
  copies in that window; the largest depth that keeps maya's landing ring whole. The buffer is borrowed from the
  expert pool while a prompt runs: 596 MB against 74, and 82 fewer resident experts on a 24 GB card. Measured on
  the x8 card with maya's BF16 route and the recurrence on (two 8K prompts, the second): three groups 15747 ms (550
  tokens/s), eight 15233 (569), 25 (the depth first tried) 14567 (595); a linear-attention layer 274.9, 262.1 and
  240.3 ms, the last prestaged expert 38, 38 and 15 ms after its plan.
- **Maya's BF16 route** (`MAYA_GLM_PREFILL_BF16_TC=1`, maya's own setting, compiled on the port and never run on a
  card before; opt-in as maya has it): the projections' small products and the sparse layers' index products on the
  matrix units. With the ring of three the second 8K prompt went 16091 to 15747 ms (538 to 550 tokens/s), the gain
  whole in the 11 sparse-attention layers (653 to 625 ms each). The known-answer patterns against the same engine
  with the route off: 12 of 15, none lost; 13 answers alike and two worded differently, both right.
- **The chunked recurrence** (`MAYA_SYCL_KDA_CHUNK=1`, the port's own kernel `sycl/native/kda_chunk.cpp` behind the twin
  kernel's door; opt-in): the recurrence a chunk of 8 tokens at a time, three barriers a chunk against the twin's token at
  a time with three a token; the kernel 4.9 ms on 2048 tokens against the twin's whole call's 16.5, exact to 1.1e-07
  against the recurrence in double on the host at 16 lengths on each card. With the ring of three it gave the prompt
  nothing (16066 against 16002 ms): the pin held every such layer at 275 ms. With the ring 25 groups deep, the recurrence
  off against on: the second 8K prompt 15443 against 14567 ms (561 against 595 tokens/s), a linear-attention layer
  251.3 against 240.3 ms. The known-answer patterns against the same engine with the kernel off: 12 of 15, none lost; 13
  answers alike, the two generated-code answers worded differently and longer, both right.
- **By the bench's method** (`maya.py --bench`, three 8K prompts a card): the ring alone beside the attention kernel
  and the copy lane: on the x8 card 11.7 / 236 / 546 against 11.5 / 204 / 513 (decode; 2K; 8K, tokens/s), its three
  8K prompts at 14704 to 14748 ms; on the x4 card 10.1 / 92 / 321 against 10.2 / 87 / 297, at 25044 to 25242 ms.
- **Each opt-in setting alone on the x8 card, beside the ring** (a clean row each): the recurrence 11.7 / 237 / 555 (its
  three 8K prompts at 14421 to 14472 ms), maya's BF16 route 11.6 / 237 / 558 and 11.5 / 237 / 562 in two rows (14276 to
  14334 and 14300 to 14304 ms). Both together: on the x8 card 11.8 / 227 / 561 (two of its three 8K prompts at 14070 and
  14090 ms, the third at 16301), on the x4 card 9.9 / 93 / 327 (24670 to 24810 ms), against 10.1 / 92 / 321 with the ring
  alone. Neither costs a 2K prompt.
- **The stalls.** A first row of the BF16 route alone read 11.6 / 214 / 469: its 2K prompts 8385, 8949 and 11595 ms, its
  8K prompts 14314, 15866 and 17490, four of the six over their row's quickest. By one rule over the bench's rows on this
  card - a prompt more than 2 % over the quickest of its row at that length - 6 of 24 prompts with the route on stalled so
  (by 0.5 to 3.2 s) and 0 of 18 without it; the ring alone read 11.7 / 236 / 546 twice. A start stalls at times without
  the route too (the first prompt of some starts).

## On main of 2026-12-03 (v1.1.94): the merge of 2026-12-05

Maya's main as of v1.1.94 (cacbe736) is merged in (d73f019f) and the port's migrated sources regenerated against it
(f6b6c4a6). On that tree, by the method below, with the port's settings of the prompt (`MAYA_GLM_PREFILL_CPU=0`,
`MAYA_GLM_PREFILL_BLAS=1`, `MAYA_SYCL_ATTN_XMX=1`, `MAYA_SYCL_COPY_LANE=1`) and the engine of the day before beside
it under the same settings (decode; 2K; 8K, tokens/s; one start each unless said):

| configuration | the merged tree | the engine of the day before |
|---|---|---|
| one B60, PCIe x8 | 11.6 (11.0 to 12.5) / 236 / 547 | 11.7 / 236 / 546 (its gate's row, the night before) |
| one B60, PCIe x4 | 8.4 (8.3 to 9.1) / 93 / 325, and 9.4 (8.4 to 9.8) / 93 / 321 | 8.7 (8.6 to 9.3) / 93 / 326 |
| two B60s, a layer split, MTP drafting | 15.4 to 17.8 over five starts | 15.2 to 17.3 over three paired starts (the next section); 15.7 (2026-12-04); 17.1 (2026-12-03) |
| two B60s, an MI50 beside each (opt-in) | 33.8 (31.1 to 34.8) / 167 / 404 | 29.6 / 97 / 146 (2026-12-03, other settings) |

- **The prompts.** Level with the engine of the day before on both cards and on two cards (164 to 165 at 2K and 391 to
  401 at 8K in four of the five starts); the helper row is the ring's.
- **The two-card decode.** Five starts of the merged engine: 15.5 (14.5 to 18.1), 17.8 (16.9 to 17.9), 16.9 (16.8 to
  17.7), 15.7 (15.0 to 16.2), and 15.4 (15.3 to 16.2, a start slow in its prompts too: 153 and 375). The second of these
  was run as "the engine from before the merge" and was the merged engine again (the gate's bench function points
  every config at the build directory's engine), and the third with a setting (`MAYA_GLM_WIN_PROV=0`) that acts only
  in the pipelined window, which the two-card decode does not enter. Neither is a comparison; the comparison of the
  two engines on two cards is in the next section.

## On main at v1.2.0: the second merge of 2026-12-05

Main reached v1.2.0 (f82df99d) while the section above was being written: 138 commits, Qwen4-35B-A3B on an engine of
its own. None of the 186 sources the port twins changed, so no twin moved, and the GLM engine's binary is the one the
gate of the first merge built and measured. What the port took from that main is in the ledger's section of the same
name.

The gate of this tree ran from 16:04 to 16:48 UTC and is clean: every test of the first merge's gate at the same
counts, two prompts with every setting on answered with status 200, the known-answer patterns against the engine
from before the merges 12 of 15 against 12 on the x8 card twice and 13 of 15 against 12 on two B60s with none lost
(on two B60s the old engine fails `code-top3-words`, which this one answers as the pattern asks), and the server's
QA of both engines at 21 of 23 checks each.

The two-card decode with drafting, paired by the method below: three starts a side, interleaved in one session
(15:38 to 15:58 UTC), the port's settings of the prompt on both sides, each start's engine read from the process that
ran it. "Before" is the engine of the tree before the first merge (ee4b18bf, the gate's binary of that day);
"merged" is the binary of both merges' trees (decode; 2K; 8K, tokens/s):

| | its first start | its second start | its third start | a start |
|---|---|---|---|---|
| before | 15.5 (15.3 to 16.5) / 151 / 380 | 15.2 (14.5 to 16.4) / 160 / 377 | 17.3 (17.2 to 17.3) / 163 / 399 | 16.0 / 158 / 385 |
| merged | 17.1 (17.0 to 17.6) / 164 / 400 | 16.7 (15.8 to 16.9) / 163 / 398 | 17.2 (17.1 to 18.1) / 163 / 392 | 17.0 / 163 / 397 |

- **The decode.** The merged engine's three starts lie within 0.5 tokens/s of each other, the old engine's over 2.1,
  two of them with an answer at 14.5 to 15.3. The merges cost the two-card decode nothing that three starts a side
  can see. That the merged engine is a token a second the faster, three starts a side do not say: the old engine's
  third start lies in the merged engine's range, and one start of the merged engine read 15.4 among the five above.
- **The prompts.** 163 and 397 a start on the merged engine against 158 and 385 on the old one, and steadier: 163 to
  164 and 392 to 400 against 151 to 163 and 377 to 399.

## Several conversations at once (2026-12-05): `--parallel 2` and `4` on one B60

`--parallel N` on the port's engine is Maya's several-conversation scheduler, twinned with the rest of
`generate.cpp` and unchanged since the first build; what refused the flag was the setup's check of the PC (taken
away in 17cdfc37). Measured through Maya's server on the B60 on PCIe x8 with the engine of 6d3de330 (cc2e4d2aff66),
GLM-5.3-Flash Maya-XS-IQ1_S, the port's settings for a prompt on, a context of 32768 tokens: each conversation asks
for 256 tokens of one prompt ("Write the numbers from 1 to 2000, one number on each line", answered to the length
limit every time), two rounds a row on one engine start, the rate from the first token to the last of the slowest
conversation, the tokens counted as the 256 the limit allows (a streamed chunk carries several).

| the engine | conversations answering | tokens/s in all | tokens/s a conversation |
|---|---|---|---|
| `--parallel 4` | 1 | 13.5 and 17.3 | 13.5 and 17.3 |
| `--parallel 4` | 2 | 17.5 and 19.5 | 9.8 and 8.7, then 9.8 and 9.7 |
| `--parallel 4` | 4 | 19.1 and 21.6 | 4.8, 5.4, 4.8 and 5.1, then 5.4 each |
| no flag | 1 | 14.0 and 17.0 (the server's own lines, the same prompt) | the same |

- **What a conversation costs.** Its state's room, taken from the expert pool (`--expert-cache auto`): on the x8
  B60, by the engines' own lines at their starts (p1-baseline, p2-abc, p4-measure), 7.21 GB in use before the pool
  on the engine of one state, 7.96 on the engine of `--parallel 2` and 9.15 on that of `--parallel 4`; the pool
  14.70, 13.95 and 12.76 GB (2897, 2749 and 2513 slots); 2031 to 2034 MiB free with everything loaded on each; the
  states 0.49 GB for the first, 0.79 GB in all for two, 2.07 GB for four. About 0.3 to 0.5 GB a conversation at
  32768 tokens.
- **Checked.** Four and six concurrent requests on `--parallel 2` and four on `--parallel 4` answer right (391,
  899, 156 and 437; six of six; the engine's process the same before and after; `GET /v1/models` 200); a stream
  left after its first chunks does not disturb the conversation beside it; Maya's own isolation check over the
  server (`tools/ds4/concurrent_check.py`, four clients, two rounds, two turns, seed 996576277): "8 of 8 ok, 0 leaked
  another client's code, 0 missed their own, 0 failed", exit 0 in 122 s. The engines' own `READY` lines, each engine
  started by hand with the server's own command and environment (`serve.server`'s `child_env`, `vision_plan` and
  `engine_args`): `READY 32768 stop pause` without the flag, `... multi=2` with `--parallel 2`, `... multi=4` with
  `--parallel 4`, and DeepSeek's `READY 65536 stop multi=2`. (The server reads that line from the engine's stdout
  and keeps it to itself: it prints "N conversations at once (--parallel)", and no log holds the line.)
- **Answers**, the processor lane on. Of six prompts that ask for text, three (the first primes, a word count,
  45 * 47) were answered identically in four runs - the one-conversation engine, the same engine in a second run
  (`MAYA_GLM_NO_MTP=1`, which changes nothing on one card: both engines' lines say `mtp=0`), the
  several-conversation engine with each prompt alone, and the six in pairs on it - and three (a Python function, why
  the sky is blue, three translations) by no two alike. Every request greedy (`temperature` 0). That is the
  behaviour Maya's other builds show too
  ([docs/SETTINGS.md](../../../docs/SETTINGS.md), "Repeatable answers"): with the lane on an expert of the RAM tier
  is computed on the processor or fetched over the link to the card by where it sits, and the two round differently;
  the several-conversation engine's pool is the smaller (2749 slots against 2897), and which experts sit where moves
  with what has run before. No conversation saw another's.
- **Answers**, the processor lane off (`MAYA_GLM_CPU_LANE=0` in the server's environment; runs p1-nolane and
  p2-nolane, the same engine and prompts): the one-conversation engine, the several-conversation engine with each
  prompt alone (`--parallel 2`), and the six in pairs on it answered all six alike (6 of 6 in both comparisons),
  where the lane-on runs agree on three. The price is the lane's share of the decode: by the one-conversation
  engine's `glm stat` lines on the three long answers 11.45, 11.35 and 11.87 tokens/s with the lane on against
  5.54, 5.22 and 6.15 with it off (148.84 against 22.43 expert fetches over the link a token on the first).
- **A prompt being read stops the other conversations** until it is read: a prompt of 4045 tokens for 10.2 s beside
  two conversations, one of 11,593 for 19.0 s; the long prompt's answer is the same beside them as alone.
  `MAYA_GLM_PREFILL_INTERLEAVE`: in its default form nothing changes on the port (a piece is a whole chunk of the
  uncut read, and the uncut read is one chunk: "1 chunk of 11648 tokens"); with `,cut` every piece is a call of
  its own, and every call of the port's prompt path moves about 22 GB of experts over the link whatever it reads.
  The prompt of 11,593 tokens (the engine's lines): 19.0 s read whole with the others' longest pause 19.6 s; in
  two pieces of at most 8192, 27.2 s and pauses of 17.7 s; in 46 pieces of 256, 171.2 s, pauses of 11.6 s, and the
  others decoding at about half their speed the while.

- **DeepSeek** (the x4 B60, the tree's own `maya-ds4`, `--parallel 2`): four concurrent requests answer right (391,
  "29 * 31 = 899.", Paris, Pacific Ocean); Maya's isolation check (two clients, two rounds, two turns, seed
  399725087): "4 of 4 ok, 0 leaked another client's code, 0 missed their own, 0 failed", exit 0 in 169 s; the same
  prompt of 256 tokens: one conversation 7.85 tokens/s, two 13.4 in all (8.3 and 6.7). The engine: "ds4: --parallel 2:
  2 conversations at once, each its own rings and KV (0.07 GB more VRAM for the other 1, from the experts' room)".

- **Two B60s** by a layer split (`--gpus 0,1`, `--parallel 2`): four concurrent requests answer right (391 in 4.9 s,
  899 in 8.7, 156 in 8.6, 437 in 4.9); the same prompt: one conversation 14.5 and 19.1 tokens/s, two 17.1 and 22.4
  in all (8.7 and 9.7, then 11.4 and 11.2). The engine: "the pipelined decode: a token costs the slower part" - a
  token of each conversation through the two cards one behind the other (`MAYA_GLM_SPLIT_ROWS` off, as by default;
  its rows were not measured); "2 sequence states: the first for 32768 tokens (0.26 GB), 1 more for 32768 (0.43 GB
  in all, with every sequence's snapshot)" on the first card, 0.25 and 0.40 GB on the second.

## On `main` at v1.2.2: the merge of 2026-12-06, an expert kept in RAM, and Maya-M's prompts in batches

`main` as of v1.2.2 (`2d09df1a`) is merged in (dd930f69): none of the 186 sources the port twins changed - the 72
engine sources `main` changed are Maya's Qwen4 engine's - so no twin moves. On this tree besides, in the branch's
own commits: the helpers in the Monitor (2026-12-05), the four prompt sources (`helper_prompt`; the ledger's item
29), an expert that leaves a helper kept in RAM, and IQ3_S in the port's MMQ kernel, which lets Maya-M read its
prompts in batches (item 30).

**Maya-M beside the helpers, prompts in batches (2026-12-06, through the server, three requests a mode; the engine's
own lines).** Until that day the port's prompt path did not cover Maya-M's down matrices' type, and every prompt was
read a token at a time:

| `helper_prompt` | 35 tokens | 2K prompt | 8K prompt | decode, 256 tokens | needles | that morning, token by token: 2K / 8K |
|---|---|---|---|---|---|---|
| `ram` | 22 s | 40 s (51 tok/s) | 44 s (185 tok/s) | 13.5 tokens/s | both | 139 s / not run |
| `ssd` | 27 s | 74 s (28 tok/s) | 75 s (109 tok/s) | 18.5 tokens/s | both | 126 s / 521 s |
| `p2p` | 10 s | 24 s (85 tok/s) | 33 s (247 tok/s) | 19.1 tokens/s | both | 125 s / 509 s |
| `helper` | 3 s | 9 s (226 tok/s) | 28 s (291 tok/s) | 18.0 tokens/s | both | 128 s / 505 s |

(The fixed engine's rows, measured in the evening with the tiers in the expert profile's order; as first
measured that afternoon, with the tiers in identifier order: `ram` 35.6 s, 42 s, 46 s, 10.9 tokens/s; `ssd` 28.0 s,
74 s, 75 s, 16.0; `p2p` 9.9 s, 24 s, 32 s, 17.6; `helper` 2.3 s, 8 s, 27 s, 17.3.)

A batched prompt on this model is bound by the experts it stages - 31 to 35 GB over the bus on a card for a prompt
of 2K or 8K tokens alike in `ram`, `ssd` and `p2p`, 3 to 4 GB in `helper` - so its long prompts are 3 to 19 times
faster than token by token and its short ones are slower in three of the four sources (35 tokens: 3 s token by token).
Before the fix, the answers, the engine from before against this one on Maya-M's fifteen known-answer patterns (`p2p`; the other read
token by token): 11 of 15 in two starts, word for word the other's eleven; `count-primes-10-to-30` lost in both ("11"
against the six primes - on XS too this pattern passes token by token and fails in most batched starts); the other
passes 12 and fails three of its own (a remainder, a word problem and a fruit count); on the fixed engine a third
comparison gave the same eleven word for word and the same pattern lost (`a1/patterns-maya-m-fix.log`).

**The landing of this line (on 967baa55, 2026-12-06, `main` at v1.2.4 merged in; the ledger's item 30 has each line).** Maya's Python suites on this tree
fail exactly the three tests `main`'s own fail (at v1.2.2, and at v1.2.4 on the merged tree). The paired series on two B60s without helpers (`maya.py --bench`,
three starts a side interleaved, the engine from before this line against this tree's, the fix of the warm order in the
latter), decode / 2K / 8K tokens a second: before 14.7 / 156 / 381, 15.4 / 161 / 394 and 15.5 / 160 / 387; now
15.9 / 156 / 387, 17.4 / 157 / 396 and 17.1 / 157 / 385 - above in all three pairs, by 8, 13 and 10 per cent; the
medians 15.4 / 160 / 387 against 17.1 / 157 / 387. (The afternoon's series, both engines under the defect, is kept in the
ledger.) The cause is in the request and the ledger: since the previous goal's first commit every start with an expert
profile warmed its tiers in identifier order; with the two lines back the engine's counters are the day before's,
counter for counter, and it says at its warm-up which order it filled them in. `main` at v1.2.4 (`5baf9f1a`) was merged in
after the fix - 41 files of Qwen4's engine, the version and the changelog, none of the port's twinned sources - and the
gate ran again on that tree, its build giving the same GLM engine byte for byte.
**The gate on this tree** (22:38 to 23:36 UTC, exit 0): the build of every executable, DeepSeek's engine included, with the same
GLM engine byte for byte as the fix's tree; the pipeline's selftests, the port's three tests and DeepSeek's three on
each card, the label `sycl_glm` on each card, the hand-over with both cards named and two 8K prompts with every
setting on (answered in 15.8 and 15.1 s) all pass. The known-answer patterns against the engine from before this line,
both engines started in each: 12 of 15 against 12 with the port's settings on the x8 card, 12 against 12 with
everything on it, 13 against 13 on two B60s - none lost, the answers word for word the same in 11, 11 and 11 of the
fifteen. The QA of both engines through the server: 21 of 23 for GLM and 21 of 23 for DeepSeek, the two
that fail being the same two as at the earlier gates (checks of this branch's own that `main`'s changes to the `--backend`
list and to an empty `messages` list left behind). (The gate on the tree before the second merge, 21:19 to 22:00 UTC,
had passed everything else and left its three comparisons on the first gate's answer files - it started no engine for
them, to no line's saying so; the script clears the directories now, and the three were run again into clean ones with
the same verdict. The ledger has both.)

## How it was measured

- One GPU job at a time; three runs a row, interleaved in one session where a setting is compared with another, the
  first run of a build after a warm-up start. The agent's own process was confined to four CPUs for the rows.
- The x4 card draws this PC's screen, and a timed run is only as fast as the desktop is idle: with dozens of lines a
  minute printed into the agent's terminal, a `helper` start's lead on that card took 9.6 s for a 2K prompt against
  3.2 s, the other lead unchanged and the kernel profile the same (the ledger's item 30). A timed run gets one short
  line of output a minute.
- The cards hold 2400 MHz in every sampled decode phase (55 to 63 degrees, 71 to 101 W): a slow row is not a throttled
  one.
- What differs between a fast and a slow two-card start is not explained: for the same answers the part of a token
  spent on the cards alone is 22 ms in some starts and 26 to 42 ms in others.
- In the second card's full-attention layers a wait of 9 to 14 ms a token sits in the first mark (66 ms with the
  PCIe x4 card as the second part, 8.2 with seven layers more there): the second card waiting on work of the first.
  It is the largest single loss known in the two-card decode.
- Two of the nine profiled starts of the two-B60 configuration came up without a processor lane (the host's memory
  measured 24 GB/s at the start against 58 to 66 at the others): a token then cost 126 and 206 ms, every missing
  expert fetched over the buses. None of the 37 bench rows did.
