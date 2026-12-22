<!-- Project Maya - qwen4moe -->

# qwen4moe: every switch and its default

maya-qwen4moe needs no switch to be set: every default below is chosen from what the PC reports (each GPU's memory,
compute units and capability, the CPU's instruction sets, the RAM) and from the model file (FITQ or GGUF). The switches
are for a user who wants another trade-off, and for measurements and tests.

**How to set one.** As an environment variable of the process that starts Maya (`MAYA_Q4_GPU_EXPERT_SWAP=off
./maya.sh`), or in the `env` entries of the model's config, which the server passes to the engine. They are read once,
when the engine starts. A value outside a switch's range is either an error at the start (the switches marked
"number") or the default, as each row says. None of them changes `--repeatable`: the exact path stays exact.

Which defaults apply is printed on the engine's start line (`maya-qwen4moe: backend ...`): the scaling state
(`scale auto:on` / `scale auto:off`), the tensor-core checks of a FITQ model (`fitq-imma:`, `dense8-imma:`,
`hmma1688:` with `on`, `off` or `fallback`), where the routed experts are and how they are placed, and what is lent to
them.

## Pictures

| Switch | Values (default first) | What it does |
|---|---|---|
| `MAYA_Q4_VISION_GPU` | `off`, `on` | `on`: with the CUDA or HIP backend, the vision tower's patch embedding, blocks and merger run on the first selected GPU, with VRAM taken only while a picture is read (the CPU tower reads a picture the GPU cannot: a weight type it lacks, or too little free VRAM). The rows differ from the CPU tower's by float rounding, so answers about pictures can change; hence off by default. `--repeatable` and an explicit backend other than CUDA or HIP keep the CPU tower. The engine option `--vision-gpu on\|off` overrides it. Applies to `--serve` and `--encode-image` |
| `MAYA_Q4_VISION_GEMM` | `auto`, `fp22`, `canonical` | With the GPU tower: `auto` uses FP22 where supported on CUDA, and canonical on HIP. `fp22` opts in on HIP WMMA hardware; `canonical` forces the canonical GEMM. |

Serving-only controls: `MAYA_Q4_VISION_GPU_REQUIRED=1` rejects GPU fallback (does not enable GPU vision); `MAYA_Q4_VISION_KEEP_FREE_MIB=64..65536` explicitly overrides the transient reserve, including spending part of the text planner's reserve. See [SETTINGS.md](../SETTINGS.md#qwen4-35b-a3b).

Engine option: `--reserve-gb G` (default 0: 512 MiB) also sizes the picture buffers. G GiB stay free, at least 64 MiB; the attention tile budget halves from 128 MiB down to 4 MiB as needed, and if the buffers still do not fit, the CPU reads the picture.

## Memory: where the experts and the cache go

These act when the model does not fit in VRAM whole. They apply to FITQ and to the GGUF quants alike, unless a row says
otherwise. Placement by use is explained in plain words in [docs/QWEN4.md](../QWEN4.md), "Experts placed by use".

| Switch | Values (default first) | What it does |
|---|---|---|
| `MAYA_Q4_GPU_EXPERT_SWAP` | `auto` (= on), `on`, `off` / `0` | Placement by use: the most used routed experts are kept in VRAM and swapped with RAM-held ones as use shifts; the counts are kept as an expert profile for the next start. `off`: the experts are placed by position at the start and not moved, and no profile is read or written (the start line says "placement by use is switched off"). Never under `--repeatable`. Same answers either way |
| `MAYA_Q4_GPU_EXPERT_LEND` | `auto`, `on`, `off` / `0` | Lends VRAM that is idle most of the time to the experts: the prompt chunks' scratch while tokens are written, and the KV cache pages the context has not reached yet. Taken back before it is needed. `auto` is on for FITQ and off for the GGUF quants (with them the idle memory is small and no gain was measured); `on` asks for it with a GGUF quant too. Needs placement by use. With it on, a FITQ model also picks its prompt chunk from the card's sizes (unless `--prefill-chunk` or `MAYA_Q4_GPU_UBATCH` sets one). The start line says "idle prompt scratch and unused attention cache lent to experts" |
| `MAYA_Q4_GPU_KV_RAM` | unset (automatic), `0`, `1` | Where the KV cache pages live. Automatic: below a 64K context always in VRAM; from 64K they go to RAM only when the weights that must be on the card do not fit beside them, or when the experts they would push out of VRAM would cost more bus traffic a token than reading the pages from RAM (and RAM has room). Otherwise the card keeps its pages and gives up a few experts instead. `1`: always in RAM (pinned, read in place by the GPU). `0`: never. Another value stops the start with a message. The start line says "KV pages in RAM: ..." when they are there |
| `MAYA_Q4_GPU_RAM_EXPERTS` | `auto`, `cpu`, `gpu` | FITQ only: the routed experts held in RAM are either read by the GPU over the bus or computed by the CPU with the same arithmetic (the same bits). `auto` measures both once on this PC, keeps the faster side in the calibration file and says it on the start line; `cpu` and `gpu` force a side. Another value is taken as `auto`, with a note. Not used under `--repeatable`, with `MAYA_Q4_GPU_FITQ_FAST=0`, or when no expert is in RAM |
| `MAYA_Q4_GPU_VRAM_MIB` | unset (what the card has free, less the reserve), a number, or a comma-separated list, one a card | Caps the VRAM the engine takes, in MiB (number: 1 and up). Leaves room for other programs, or shows how the model runs on a smaller card. The start line says "capped by MAYA_Q4_GPU_VRAM_MIB" |
| `MAYA_Q4_PLE_PREFAULT` | `auto`, `on` / `1`, `off` / `0` | GPU backend: reads the PLE table (the per-layer n-gram rows, about 10 GB in the FITQ 4.0 file) into the page cache on a background thread at the start. Without it, after a reboot or once other files pushed the table out of memory, every token waits on the drive for most of its rows until the table has been read by use (measured on a 7900 XTX: 71 tok/s for the first 1,200 tokens instead of 138). `auto` does it when the table is at most a quarter of the RAM; `on` always, `off` never. Costs a few seconds of drive reading beside the load. Not used with a PLE row cache. Same answers either way |
| `MAYA_Q4_GPU_VERIFY_TOP` | on (default), `off` / `0` | GPU backend: a sampled request with a `top_k` of 1 to 32 and no bias, penalties or LP row has each checked row's top `top_k` found on the card, and only those come back to the host instead of the whole row (about 1 MB a row at a 248K vocabulary). A row with a NaN or an infinity, a head split over cards, or a step of more than 16 rows comes back whole as before. `off`: always the whole rows. Same answers either way (the same draws for a seed) |
| `MAYA_Q4_EXPERT_PROFILE` | unset, a file | Reads this expert profile for the first placement instead of the one kept beside the calibration file. When this or the next switch is set, the profile beside the calibration file is neither read nor written |
| `MAYA_Q4_EXPERT_PROFILE_OUT` | unset, a file | Writes the counts to this file instead |
| `MAYA_Q4_GPU_EXPERTS_VRAM` | unset, `0`..`100` (number) | For measurements: at most this percent of the routed experts' room in VRAM, even when more would fit |
| `MAYA_Q4_GPU_EXPERTS_RAM` | unset, `0`..`100` (number) | For measurements: at most this percent of the experts outside VRAM held in RAM; the rest are read from the drive when picked |
| `MAYA_Q4_GPU_EXPERT_TABLES` | `0`, `1` (number) | For tests: every routed expert tensor gets the table that lets its experts move, also where none has to |

## GPU arithmetic: which kernels run

| Switch | Values (default first) | What it does |
|---|---|---|
| `MAYA_Q4_GPU_SCALE` | `auto`, `on` / `1`, any other value = `off` | Launch sizes of prompt reading, decoding and attention from the GPU's compute units (SMs, CUs or Xe-cores). `auto` acts only on a GPU of more than 80 units; on 80 or fewer nothing changes. `off` keeps the fixed sizes on every GPU; `on` sizes from the units on any GPU. Every GPU backend (CUDA, HIP, SYCL). The start line ends the GPU's description with `scale auto:on` or `scale auto:off` (`scale off` / `scale on` when set) |
| `MAYA_Q4_GPU_FITQ_FAST` | `1`, `0` | FITQ: `0` runs the FITQ weights' products in the canonical 32-bit float arithmetic instead of the 8-bit integer fast path. It is not the exact path: the 8-bit dense layers (`MAYA_Q4_GPU_DENSE8`) and the rebuilt kernels (`MAYA_Q4_GPU_KERNELS2`) stay on, and the RAM-held experts are then always read by the GPU. Only `--repeatable` makes every part exact |
| `MAYA_Q4_GPU_KERNELS2` | `auto`, `on` / `1`, `off` / `0` | Rebuilt, faster versions of the kernels FITQ shares with the GGUF quants (16-bit products in prompt reading and decoding, the hyper-connection mix, attention, the drafter's vocabulary). Their rounding can differ in the last bits from the canonical kernels. `auto` is on for FITQ, off for the GGUF quants; `on` uses them for GGUF too. Never under `--repeatable` |
| `MAYA_Q4_GPU_DENSE8` | `auto`, `on` / `1`, `off` / `0` | The 16-bit (BF16) dense matrices converted to 8-bit, in groups of 128, at load: about half their VRAM, faster products, slightly different arithmetic. `auto` is on for FITQ, off for the GGUF quants. Never under `--repeatable` |
| `MAYA_Q4_GPU_DRAFT_VOCAB` | `auto`, `off` / `0`, a number | MTP drafting: the drafter scores only as much of the vocabulary as the recent text needs and widens when a token falls outside; `off` scores all of it, a number fixes the size (rounded up to 128). Only with `MAYA_Q4_GPU_KERNELS2` on. Same answers: every draft is checked by the model |
| `MAYA_Q4_GPU_MOE_WIDE` | `1`, `0` | GGUF, NVIDIA and AMD: the fast decode kernels for the wider expert quants (IQ4_XS, IQ4_NL, Q5_K, Q6_K, Q8_0); `0` turns them off. Never under `--repeatable` |
| `MAYA_Q4_FITQ_IMMA` | `auto`, `on` / `1`, `off` / `0` | NVIDIA compute capability 8.0 and newer: FITQ's 8-bit products on the integer tensor cores, with the same bits as the 8-bit path without them. Each GPU runs a short self-check at the first FITQ load and falls back to that path when the check fails or the card is older; `on` also reports such a fall-back, `off` never uses them |
| `MAYA_Q4_FITQ_REPACK` | `1`, `0` | CUDA: arrange eligible FITQ weights in tensor-core tile order during upload when every device passes the IMMA check. Experts keep their file layout if any are outside VRAM. Set `0` to keep the file layout for all weights. The model on disk is unchanged. |
| `MAYA_Q4_GPU_BP_HEAD` | `1`, `0` | On supported single GPUs, split an eligible FITQ 8-bit output head into high and low bits at load. Greedy decoding can skip the low bits for rows that cannot win. Set `0` to keep the original layout. |
| `MAYA_Q4_GPU_MTP_Q4` | `1`, `0` | On a single CUDA GPU, convert an external Q8_0 drafter's separate output head to Q4_0 at load. Its hidden layers stay Q8_0. On supported HIP devices this can also convert the drafter's dense layers. Set `0` to keep the original weights. The main model verifies every draft. |
| `MAYA_Q4_DENSE8_IMMA` | unset (as `MAYA_Q4_FITQ_IMMA`), `auto`, `on`, `off` | The same for the 8-bit dense layers (`MAYA_Q4_GPU_DENSE8`) |
| `MAYA_Q4_SM75_TC` | `auto`, `on` / `1`, `off` / `0` | NVIDIA compute capability 7.5 (RTX 20, Quadro RTX, T4): the tensor-core kernels of this generation for the chunked DeltaNet prompt step and the attention scores, behind a self-check at the first FITQ load that compares them with the general path. They run when the check passes; on a failure the general path runs and the start line says `hmma1688:fallback`. `on` also reports when the card or the build cannot run them; `off` never uses them. A GGUF model keeps the general path. See [FITQ.md](FITQ.md), "RTX 20 class cards" |

## CPU

The CPU kernels are chosen by the CPU's instruction sets, with no switch: see [FITQ.md](FITQ.md), "On the CPU".

| Switch | Values (default first) | What it does |
|---|---|---|
| `MAYA_Q4_CPU_LANE` | `auto`, `generic`, `avx2`, `avx512`, `off` | The kernel set: `auto` takes the best the CPU, the OS and the build run (AVX-512, then AVX2, then generic). A named one the CPU cannot run gives the best one below it, with a note; another value is ignored, with a note. `off`: the plain 32-bit float reference path (for tests). Details: [CPU_LANE.md](CPU_LANE.md) |
| `MAYA_Q4_NUMA` | unset (= `nodes`), `nodes`, `cores`, `interleave`, `off` | On a PC with two or more NUMA nodes: how threads and memory are placed. Nothing is pinned on a single-node PC |
| `MAYA_Q4_REF_LANE` | unset, `1` / `on` | For tests: the reference engine also runs through the kernel set |
| `MAYA_Q4_CPU_PROF` | unset, any value | For measurements: a time profile of the CPU operations |

## Conversations, restore points, drafting, watchdog

Described with the protocol they belong to: [PROTOCOL.md](PROTOCOL.md), 1.2 and 7.2 to 7.3.

| Switch | Default | What it does |
|---|---|---|
| `MAYA_Q4_SNAPSHOTS` | `8` (0..64) | Restore points kept (`--prompt-cache N` wins) |
| `MAYA_Q4_SNAPSHOT_MIB` | what one sequence holds at the full context | The MiB they may hold together; `0` keeps none |
| `MAYA_Q4_SNAPSHOT_EVERY` | `4096` | One every N tokens of a long prompt; `0`: only at its end |
| `MAYA_Q4_SNAPSHOT_WRITTEN` | `1024` | One every N written tokens; `0`: none |
| `MAYA_Q4_SLOT_KEEP` | `0` | `1`: every conversation is kept (kept conversations) |
| `MAYA_Q4_SLOT_CAP` | `4` (0..64) | Kept besides the live one |
| `MAYA_Q4_SLOT_MIN` | `1024` | The shortest kept, in tokens |
| `MAYA_Q4_SLOT_MIB` | `0` (no limit) | The RAM they hold |
| `MAYA_Q4_SLOT_FILE` | `<model file>.q4slots` | Where they are kept at the end |
| `MAYA_Q4_SLOT_FILE_MIB` | `16384` | That file's cap |
| `MAYA_Q4_WATCHDOG_S` | `1800` | Seconds a request may write nothing; `0`: off |
| `MAYA_Q4_DRAFT_IDS` | written by the server | The requests `--drafting auto` measures on |
| `MAYA_Q4_NO_REUSE` | `0` | `1`: every prompt is read from the start (cold measurements) |

## For measurements and tests only

These exist to compare two paths (an A/B) or to prove a path in a test. They are not needed in use, and their defaults
are what the engine runs.

| Switch | What it does |
|---|---|
| `MAYA_Q4_GPU_N_SM_OVERRIDE` | A positive number taken as the GPU's compute-unit count, so the large-GPU paths can be tested on a smaller card |
| `MAYA_Q4_GPU_FAST` | The decode fast paths as a bit mask; `0`: none |
| `MAYA_Q4_GPU_PREFILL` | The batched prompt steps: `1` forces them on, `0` off (default: on with the fast paths) |
| `MAYA_Q4_GPU_GRAPHS` | `0`: no CUDA / HIP graphs (they are used where every GPU supports them) |
| `MAYA_Q4_GPU_UBATCH` | The prompt chunk, 1 to 4096 tokens (default: from the card's memory; for a FITQ model whose experts are placed by use the engine picks the largest of 512, 1024 and 2048 that fits, keeps the pick in the calibration file and uses it again at later starts, and the start line names it) |
| `MAYA_Q4_GPU_WINDOW` | The drafting check window (at most 16) |
| `MAYA_Q4_GPU_PIPE_MB` | Several GPUs: the prompt pipeline's hop size |
| `MAYA_Q4_GPU_PEER` | Several GPUs (CUDA / HIP): `0` or `off` forces host-staged cross-GPU copies instead of peer-to-peer copies (default: probes each GPU pair with a 1 MiB round-trip copy after enabling peer access and falls back to host staging when the fabric reads zeros) |
| `MAYA_Q4_GPU_GEMM` | `canon`, `f16`, `mma` or `gemv`: one prompt product body for every matrix |
| `MAYA_Q4_GPU_GEMMTC` | `0`: no tensor-core prompt products |
| `MAYA_Q4_GPU_TC_MIN_T`, `MAYA_Q4_GPU_PFTC_MIN_T`, `MAYA_Q4_FITQ_TC_MIN_T`, `MAYA_Q4_GPU_FITQ_MMA_MIN_T` | From how many tokens a prompt product takes the matrix units (default: from the GPU's capabilities) |
| `MAYA_Q4_GPU_FASTPREC`, `MAYA_Q4_GPU_FASTP2` | The precision of the decode fast path's activations, overall or by class |
| `MAYA_Q4_GPU_MULTI`, `MAYA_Q4_GPU_DECMM`, `MAYA_Q4_GPU_GDNX`, `MAYA_Q4_GPU_GDNFAST`, `MAYA_Q4_GPU_HCFAST`, `MAYA_Q4_GPU_ATTNFAST` | `0` turns off one fused or fast kernel family (default on) |
| `MAYA_Q4_RES16` | CUDA prompt fast path: `2` / `fp16` (default) or `1` / `bf16` stores the prefill residual in 16-bit; `0` keeps FP32 (ignored under `--repeatable`) |
| `MAYA_Q4_POOL_SPIN_US` | Opt-in microseconds (`0..1000000`, default `0`) the CPU thread pool spins before sleeping between jobs |
| `MAYA_Q4_GPU_CSX`, `MAYA_Q4_GPU_GEMMW`, `MAYA_Q4_GPU_HC16`, `MAYA_Q4_GPU_PF` | AMD: `0` (or `f16` for `PF`) keeps the older body of one prompt kernel |
| `MAYA_Q4_GPU_EXPERT_LEND_CHECK` | `1`: after every step, compares each expert staged in lent VRAM with its RAM copy and stops on a difference |
| `MAYA_Q4_GPU_RAM_EXPERTS_STATS` | `1`: what the RAM-held experts cost, and the share of expert picks served from VRAM, at the end; `2`: also as the model runs |
| `MAYA_Q4_GPU_KERNELS2_STATS` | Intel: how often the rebuilt kernels ran, at the end |
