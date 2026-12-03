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

## How it was measured

- One GPU job at a time; three runs a row, interleaved in one session where a setting is compared with another, the
  first run of a build after a warm-up start. The agent's own process was confined to four CPUs for the rows.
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
