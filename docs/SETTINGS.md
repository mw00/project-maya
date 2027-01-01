# Tuning and settings

Everything on this page is optional: the engine sizes itself for the PC it runs on. Back to the
[README](../README.md).

On Linux ROCm, see [device allowlisting](ROCM-DEVICE-ALLOWLIST.md) for running Maya on selected physical GPUs.

The settings below are environment variables named `MAYA_*`: set them before a start, or keep them in the config
with `./maya.sh --setup --env MAYA_NAME=value`.

The switches that turn something off - `MAYA_GLM_NO_SPEC` (no drafting on a split: token by token), `MAYA_GLM_NO_MTP`
(the NextN draft block not loaded) and `MAYA_GLM_NO_PREFILL` (prompts read token by token) - are on with `1`, and off
when unset or set to `0`, `false`, `off`, `no` or nothing. (Before v1.1.56 any value turned them on, `0` included.)

Responses API cache, background queue, event/reader limits and owner quotas are
server settings under `MAYA_GLM_RESPONSES_*`, with defaults and units in
[Responses settings](RESPONSES.md#settings-and-metrics). They can be set in the same
config `env` block; response storage and background work remain request opt-ins.

The engine sizes itself: it splits the layers across the GPUs it is given (up to 16; with more than two, each GPU
takes layers in proportion to its free VRAM), fills each GPU's free VRAM with experts, sizes its RAM tier from the
free RAM, and measures the CPU against the PCIe link at start to decide how many RAM experts the CPU computes itself.

**Tuning for your PC** (`./maya.sh --calibrate`, also offered at the end of the setup): that start-up guess times one
expert each way; the tuning measures the real output speed instead, in one engine run (about 10-15 minutes, most of
it loading the model), with a few splits of the RAM-tier experts between the CPU and the PCIe link and with fewer CPU
threads - more threads than the memory can feed only wait, and on a hybrid CPU the efficiency cores can hold the rest
up - and, on one GPU whose CPUs show no SMT siblings, with more (up to the CPUs less two, while each count beats the
best so far: a VM's vCPUs have no SMT siblings, so the engine takes two thirds of them, and a 16-vCPU guest decoded
fastest with 14) - and, when part of the model is read from the SSD, with smaller disk reads (the best size depends on the drive and
its driver). Every measurement answers prompts it has not answered before, as a chat's text is new to the expert tiers (the
same few answers over and over left VRAM holding exactly their experts, and the speed it reported was one no chat
reached), and the engine saves no learned expert profile (`--expert-profile-save`) and works on a copy of a usage
file (`MAYA_GLM_USAGE`), so the tuning's answers do not change what the
next start loads first. A setting is kept when it is more than 3% faster than the engine's own choice. The result
goes into the config's `"env"` (`MAYA_GLM_PCIE_SHARE`, `MAYA_GLM_CPU_LANE`, `MAYA_GLM_READ_CHUNKS`) and into
`~/.config/project-maya/calibration.json` for this PC, model and context, so setting up again keeps it. Stop a
running server first: the tuning needs the GPU(s).

**The CPUs the engine runs on.** The CPU lane's threads share the engine's CPUs with the thread that issues every
decode step and with the expert tiers' service threads (one a GPU), which are busy most of the time while experts sit in
RAM; the lane's idle workers also spin for a while after each batch. The default thread count leaves a third of the
cores to them only when the engine may use every CPU of a PC whose cores have no SMT siblings. Confined to fewer CPUs
(`taskset`, a container's cpuset), the lane takes a thread for every core it may use, and a decode step then waits for
a time slice as well as for its experts. So give the engine all the CPUs you can, on a hybrid CPU the efficiency cores
as well as the performance cores, or, where it has to stay confined, set `MAYA_GLM_CPU_LANE` (`MAYA_GLM_CPU_LANE<n>`)
lower so a few of its cores stay free. The start log says how many threads each GPU's lane has and what an expert
costs there (`glm fast: CUDA0 CPU lane: 8 threads, an expert ... ms on the CPU vs ... ms over PCIe`).

These settings change what the engine chooses (put them in the config with `--env`, or into its `"env"` block):

| Setting | Default | |
| --- | --- | --- |
| `MAYA_GLM_EXPERT_HELPER` | unset (off) | Experimental native-GGUF expert helper: the visible GPU index (`1`, not a Boolean). GPU 0 keeps the trunk and MTP; the helper owns a complementary expert cache, with heat-coordinated replacement and GPU quantization/reduction. Alone: `MAYA_GLM_SPLIT=0`, without `--layer-split`. Beside a layer split (`MAYA_GLM_SPLIT=auto` or boundaries): the helper's device is left out of the split and each part owns its own share of the helper over its own layers - two cards and a Ryzen AI Max APU as the unified-memory helper; `MAYA_GLM_DEVS` may name the split's devices (never the helper's). Unset this variable to disable. UMA helpers alias the pinned RAM tier; discrete helpers use their VRAM. See [AMD helper setup and scope](AMD_MAYA.md#experimental-expert-helper) |
| `MAYA_GLM_EXPERT_HELPER=link`, `MAYA_GLM_HELPER_EXE`, `MAYA_GLM_HELPER_DEVICE` | unset (off) | Experimental, Linux: the expert helper as a program of its own, so the two GPUs may be of different makers (an NVIDIA card leads in a CUDA build; an AMD APU helps with `maya-glm-helper` of a HIP build, named by `MAYA_GLM_HELPER_EXE`; `MAYA_GLM_HELPER_DEVICE` its GPU, default 0). The lead keeps its RAM tier in shared memory, which the helper maps and registers with its own GPU, so it reads the experts it owns in place; requests and answers pass through one shared block. One trunk GPU (`MAYA_GLM_SPLIT=0`), native GGUF experts. Prompts are unchanged (the lead streams its non-VRAM experts). Answers differ from one GPU alone in the last bits |
| `MAYA_GLM_HELPER_PROMPT` | `ram` | A **discrete** linked helper (`MAYA_GLM_EXPERT_HELPER=link` on a card of its own): where a prompt takes the experts it owns. `ram`: as before - the prompt stages each into the lead's GPU, from the RAM tier's copy or from the pack. `helper`: a prompt chunk's MoE layer hands the helper the chunk's rows for the experts it owns (up to `MAYA_GLM_LINK_PF_TOKENS` chunk tokens, 32768; a longer chunk stages as before) and adds their weighted sum - each expert named by its key and computed from the copy in the helper's VRAM, by a `maya-glm-helper` built with it; only the rows cross the link. The prompt exchange's pages are made for a discrete helper in this mode only (1 GiB at the default size); on a runtime that registers no existing memory for its GPU (SYCL) the rows cross in copies. `MAYA_GLM_LINK_PROMPT=0` asks for none. The helper needs a prompt product for the layer's expert types; a layer without one stages as before. An integrated helper ignores the setting |
| `MAYA_GLM_HELPER_STAGED` | unset (off) | `1`, a **discrete** linked helper with `MAYA_GLM_HELPER_PROMPT=helper`: the RAM-tier experts a prompt would stage onto the lead's GPU are computed by the helper instead, while the call's rows (its tokens by the experts a token routes) fit two of the helper's windows (`MAYA_GLM_LINK_PF_WIN`, 8192 rows: 2048 tokens at 8 experts a token); a longer prompt stages as before. The call names each by its address in the shared tier; the helper reads the expert's bytes from its own mapping of the tier into a slot of its VRAM - a slot a stream, each matrix right before its product - and nothing of the expert crosses the lead's bus. An MI50 reads 12.9 GB/s of such pages (6.4 each when two pull at once) where the lead's staging runs at 2.1 to 6.0 GB/s. On two B60s split by layers with an MI50 helper program a part (the head with main v1.2.48 merged and the engine's default), a Maya-L 2K prompt read 233 tokens/s (214 to 233; after the first, 8.3 to 8.8 s against 15.8 to 16.6 s) with the setting on against 121 with it off (119 to 126; the engines of the held-back head, started the same day: 124, 122 to 128), the first prompt of a fresh start 19.8 s against 18.3 s and 25.4 s; 8K prompts 265 tokens/s with it on (264 to 279) against 291 (285 to 291) and 290 (288 to 293) with it off. With main v1.2.43 merged the same bench read 225 (215 to 232) against 124 and 125 for a 2K prompt, with v1.2.42, 227 (216 to 231) against 125 and 126, with v1.2.41, 217 (147 to 233) against 127 and 115, and with v1.2.37, 190 (163 to 231) against 126. The decode after the prompts was the slower with it on: 6.9 (6.3 to 7.0) tokens/s with it on against 7.9 (7.2 to 8.8) and 7.8 (7.2 to 7.9) with it off on the same day, 8.9 (7.9 to 9.2) against 8.0 (6.6 to 8.1) and 7.9 (7.1 to 8.0) on the tree with v1.2.43 merged, 7.0 (6.5 to 9.3) against 8.2 (7.0 to 8.3) and 8.2 (6.9 to 9.1) on the tree with v1.2.42 merged, 6.9 (5.3 to 7.1) against 7.7 (7.1 to 8.9) and 7.9 (7.0 to 8.2) on the tree with v1.2.41 merged, and 8.2 against 8.9 on the tree with v1.2.37 merged (the chain of 2026-12-22 read 8.8 with it on against 8.6 and 8.6 with it off). The answers do not all hold with it on: `count-words` of the known-answer patterns came out wrong in seventeen of eighteen runs with the setting on and right in every run with it off, which is why it is off by default. With it off the decode read 8.9 (8.0 to 9.0) tokens/s on 2026-12-23 and 7.7 and 7.9 on 2026-12-25, the day on which the engines of the tree with v1.2.37 merged read 5.9 (5.0 to 8.5) on the same bench: on each of that day's three starts the RAM tier's pieces were left mostly in small pages (at most 324 of 1208 and 30 of 2259 extents of 2 MiB whole on a start), where the 23rd's start held 1200 of 1219 and 919 of 2259. On 2026-12-26 the tree with v1.2.42 merged read 8.2 (7.0 to 8.3) tokens/s with it off, and the engines of the tree with v1.2.41 merged, started after it on the same bench, 8.2 (6.9 to 9.1), the RAM tier's pieces left in small pages on both starts (9 of 1213 and 1 of 2265 extents of 2 MiB whole after the write on the first and 0 of 1213 and 0 of 2265 on the second), as on the 25th: the small pages are not what made that day's figures lower. On 2026-12-27 the tree with v1.2.43 merged read 8.0 (6.6 to 8.1) tokens/s with it off, and the engines of the tree with v1.2.42 merged, started after it on the same bench, 7.9 (7.1 to 8.0), the RAM tier's pieces left in small pages on both starts (0 of 1213 and 0 of 2265 extents of 2 MiB whole after the write on the first and 0 of 1213 and 2 of 2265 on the second), as on the 26th: the small pages are not what made the 25th's figures lower. On 2026-12-30 the head with main v1.2.48 merged and the engine's default read 7.9 (7.2 to 8.8) tokens/s with it off, and the engines of the held-back head, started the same day, 7.8 (7.2 to 7.9), the RAM tier's pieces left in small pages on both starts (36 of 1213 and 6 of 2265 extents of 2 MiB whole after the write on the first and 0 of 1224 and 11 of 2265 on the second), as on the 26th and the 27th: the small pages are not what made the 25th's figures lower. `MAYA_GLM_HELPER_REG_DISCRETE=1` beside it registered the tier blocks and made the second card's 2K halves erratic (8.0 to 17.0 s): not recommended. The helper makes its slots at open, before its expert cache is sized, and answers whether it holds them; a helper without them, or another word of `MAYA_GLM_HELPER_PROMPT`, stops the start with a line. A build for NVIDIA ignores the setting |
| `MAYA_GLM_PF_STREAMS` | unset (`1`) | A HIP build's prompt call (a linked AMD helper's with `MAYA_GLM_HELPER_PROMPT=helper`, or the in-process helper's): how many streams a window's expert products are spread over, `1` to `4`. An AMD card's product of 9 rows or more is 32 blocks, and one stream runs a window's products one after another while the card's other compute units wait; over four streams a 2047-token call on an MI50 took 81 ms against 116 in a bench of the same launches (the same sums: each product writes its own rows). `1`: as before. A build for NVIDIA ignores the setting |
| `MAYA_GLM_PF_DOT` | unset (off) | A HIP build for gfx906 (the MI50 helpers): a prompt call's expert products of IQ2_S, IQ3_S and IQ3_XXS by the card's own dot instruction, a window's experts in one launch a product with its tile list in the kernel's parameters, against MMQ's launches of 9 to 32 blocks an expert (`MAYA_GLM_PF_STREAMS` has no part in them). On an MI50 a 2047-token call of Maya-M took 57 ms against 116 for MMQ's launches on one stream and 81 over four, the same sums within 0.02. A window with an expert read from the RAM tier keeps MMQ's launches, as does a window the product refuses. Other cards and NVIDIA builds ignore the setting |
| `MAYA_GLM_LINK_PF_ROWS16` | unset (off) | `1`: the expert helper link's prompt exchange (`MAYA_GLM_HELPER_PROMPT=helper`) in 16-bit rows - a chunk's rows go to the helper as fp16, and its sum comes back as fp16, which the lead adds through its fp16 add. A call's two copies are half the bytes: on the B60 that sits on a Gen3 x4 port they were 66 MB a layer at 2048 tokens, about 37 ms. The helper widens the rows once for its quantizer and holds the sum in floats in its VRAM until the call ends: its window's scratch grows from 310 MB to 438 MB at 8192 rows and the sum takes 134 MB more; its expert cache gives up that difference from its headroom, so a card that held every expert may hold a few fewer. The sums carry fp16's rounding. The lead asks for the form and the helper program answers whether it has it: a helper without it keeps 32-bit rows. A helper opened for EXL3 experts (`MAYA_GLM_HELPER_EXL3`) has no 16-bit rows, and a build for NVIDIA has no link |
| `MAYA_GLM_LINK_SPLIT` | unset (off) | `1`: the expert helper link (`MAYA_GLM_EXPERT_HELPER=link`) beside a layer split of several Intel GPUs (`--backend intel`, `--layer-split auto`; docs/INTEL_ARC.md) - maya's loader stops at "one trunk GPU only" there. On, each card's part of the engine starts a helper program of its own on an AMD GPU of its own (`HIP_VISIBLE_DEVICES`, a card a helper). A GLM config on an Intel build with `"mixed_gpus": true` sets it (serve/glm_link.py) |
| `MAYA_GLM_HELPER_DMABUF` | on (Linux, an AMD `maya-glm-helper`) | how an AMD helper maps the lead's shared RAM tier: on, its pages are wrapped in dma-bufs (`/dev/udmabuf`, pieces of the module's size limit, 64 MB by default) and imported at one GPU address range - pinned buffers the AMD driver does not track, so the kernel's memory compaction no longer stops the helper's queues (a registered 137 GB tier was stopped for seconds to minutes while the driver re-validated it: the GLM-5.3 744B link-mode freezes). The same pages and bytes: answers are unchanged. A `maya-glm-helper: a N GB RAM-tier block imported as K GPU buffers` line says so; without access to `/dev/udmabuf` (or any step failing) the block is registered as before (`... registered instead`). `0`: registered (in `MAYA_GLM_HELPER_REG_GB` pieces), as before |
| `MAYA_GLM_HELPER_REG_DISCRETE` | off (Linux, an AMD `maya-glm-helper` on a **discrete** card) | link mode with a discrete AMD helper GPU (a Radeon card beside the NVIDIA lead, not an APU's graphics): the helper keeps its experts in its own VRAM and only copies them from the lead's shared RAM tier, so by default it maps that tier without registering it with the GPU. `1` registers each block whole, as an integrated helper's fallback does: no faster here, and a page the kernel moves (compaction) then stops the helper's queues until the driver has re-validated the whole block - measured 16-53 s pauses inside an answer with a 61 GB block on a Radeon AI PRO R9700. An A/B switch; leave it off. |
| `MAYA_GLM_HELPER_EXL3` | unset (off) | `1`: an EXL3 pack's experts may use `MAYA_GLM_EXPERT_HELPER` too (opt-in; without it an EXL3 pack refuses the helper, as before). The helper owns experts of the mul1 (`cb 2`) layers only, those the CPU lane's EXL3 kernel takes; the other layers' (and the MTP layer's) stay with the trunk's PCIe fetch, one `glm helper: layer N's EXL3 experts stay off` line each. It runs the same decode kernels as the trunk on its own GPU (`MAYA_GLM_EXL3_DECODE<n>`); a Pascal helper (sm_61/62: GTX 10, P4000, P40) takes `legacy-f32` unless `MAYA_GLM_EXL3_DECODE<n>` or `MAYA_GLM_EXL3_DECODE` names its kernels (a `glm helper: CUDA<n> (sm_61) decodes its EXL3 experts with ...` line). `MAYA_GLM_HELPER_CHECK` checks it against the part's GPU |
| `MAYA_GLM_HELPER_OVERLAP` | unset (off) | `1`: in a decode route with experts for both the expert helper (`MAYA_GLM_EXPERT_HELPER`) and the CPU lane, the helper's call is queued first and the CPU lane computes its experts while the helper's GPU works, instead of after it; then the host waits for the helper and adds the two parts as before - the same bits (one add per value of the same two numbers). Off: the helper's call finishes before the CPU lane starts, as before. At the end a `glm helper overlap:` line gives the routes that had both, the CPU lane's time beside the helper, the time then spent waiting for it and (with `MAYA_GLM_PROF`) the time saved; `glm helper prof` adds the time between a split call's two halves |
| `MAYA_GLM_HELPER_COVER` | unset (off) | `1`, a discrete expert helper (`MAYA_GLM_EXPERT_HELPER`): among the experts without a pool slot the helper takes first those the RAM tier does not hold, then the rest by use, as before. A model whose experts neither the pools nor the RAM tier can hold whole has the tier and the helper rank the same most-used experts otherwise, and the least-used of the rest are read from the drive for every token that routes them (GLM-5.3-Flash Maya-M on two Arc Pro B60 with two MI50 helpers and 62 GB of RAM: 0.48 reads a token, 25 of a token's 89 ms). On, each expert is held by a pool, the RAM tier or a helper wherever their room together holds them all, and it stays so while the engine runs: the RAM tier gives up only a copy the helper holds too (the victim of a demotion or of a prompt's parking, and the slots kept free for the drive's reads), an expert that finds no other slot stays in its pool, and the helper swaps an expert out only while a pool or the tier holds it too. The start's `maya (Intel): the model is held:` line counts what is at the helper's and what no tier holds |
| `MAYA_GLM_HELPER_CHECK` | unset (off) | A load-time self-check of the expert helper, on a sample: of every MoE layer it serves, up to N (1-8) of its experts - their bytes against the pack's (the RAM tier's slot, and the copy a discrete helper keeps in its VRAM, sent back over the link), then their weighted sum on a fixed input by the helper and by the part's own GPU with the same kernels. A differing byte or a sum beyond 1e-5 relative (`MAYA_GLM_HELPER_CHECK_TOL`: a helper of another maker's kernels is not the same kernels) fails the start; where the link has the prompt exchange (`MAYA_GLM_HELPER_PROMPT=helper`) the same experts go through its call too, a row each, and the rows summed are held to the same two references at `MAYA_GLM_HELPER_CHECK_PROMPT_TOL` (0.1: the prompt products are not the decode call's). The same rows are set too against the lead's own prompt products of the same experts (`glmpf::f16_expert_row`, src/core/glm_prefill.cu: the FP16 products the prompt path takes for a matrix MMQ does not cover), and each layer's line and the part's summary carry them against the lead's decode sum: on this route the lead's own prompt products read 0.90 to 1.04% from its decode sum for every sampled layer of Maya-M and Maya-L; the helper's prompt sum 0.21 to 0.36% for Maya-M and 0.21 to 0.33% for Maya-L's 34 IQ4_XS-down layers (three to four times nearer than the lead's own), and 0.66 to 2.09% for Maya-L's eight Q5_K-down layers (3 to 6 and 41 to 44: farther than the lead's own on five of them). A layer split checks each part's helper once all of them are open. One `glm helper check:` line per part, counting its MoE layers, those holding helper experts and those checked (or saying NO helper / NO expert) |
| `MAYA_GLM_HELPER_ZEROCOPY` | on for an integrated helper | An integrated (unified-memory) expert helper reads each call's input and plan from, and writes its result into, one mapped pinned block - four copies fewer a call; `0` makes the copies (a discrete helper always copies). With `MAYA_GLM_PROF` set, each helper prints a `glm helper prof` line at the end: its calls, experts a call, host time (enqueue, wait, the result's copy), each stage's GPU time and the bandwidth its kernels read the experts at; beside a linked helper (`MAYA_GLM_EXPERT_HELPER=link`) a `glm helper link sec` line for each second in which a helper program was called: its calls of that second, the post's block and the wait, a call |
| `MAYA_GLM_LINK_MULTI`, `MAYA_GLM_HELPER_WIN`, `MAYA_GLM_HELPER_WIN_CHECK` | auto, on, unset (off) | A linked expert helper (`MAYA_GLM_EXPERT_HELPER=link`) on an integrated AMD GPU, native GGUF experts: a verify window's layer goes to the helper in one call for all its tokens instead of one call a token - each token with its own plan on the same kernels, so the answers are the same bit for bit, and an expert several of the window's tokens route is read from RAM once. `MAYA_GLM_LINK_MULTI=auto`: both ways are timed on the machine during the first windows (a layer's first route to its last answer, each window shape for itself) and the faster one stays, said in one log line a shape; `1` / `0` force one call a layer / a call a token. `MAYA_GLM_HELPER_WIN=0` (read by the helper program): the helper offers no window call, the lead then sends a call a token as before. `MAYA_GLM_HELPER_WIN_CHECK=1` (helper program, for tests): every token of every window call is computed once more by its own call and compared bit for bit; a difference fails the call. With `MAYA_GLM_PROF`, the `glm helper prof` lines count the window calls apart, and a `glm helper link prof` line gives each way's time from a layer's first route to its last route and from there to its last answer. |
| `MAYA_GLM_HELPER_WARM` | auto | A linked expert helper on an integrated AMD GPU: while a verify window's calls keep arriving, the helper runs one tiny counting kernel on a side stream so the GPU does not drop its clocks in the gaps between the calls (it idles about half of a paired window). `auto` times the window calls with it off and on (four phases of 512 calls) and keeps it only when they are at least 2 % faster; it stops 20 ms after the last window call. `1` / `0` force it on / off. It changes no result. It keeps the integrated GPU at its working clock while answers are generated, so that GPU draws more power then. |
| `MAYA_GLM_WIN_ONCE` | unset (off) | AMD builds, IQ2_XXS / IQ3_XXS / IQ2_S experts, verify windows of 2 to 4 tokens: an expert that several tokens of the window routed is unpacked once for all of them instead of once per token - the same bits per token. `1` turns it on (a linked helper's window call, and an AMD GPU's own windows), `auto` lets a linked helper time both ways per window size and keep the faster. Off by default: on a Radeon 8065S it is slower unless most of a window's experts are shared. |
| `MAYA_GLM_WIN_WAIT_ROWS` | on with a linked expert helper, else off | A verify window's lane answers are added by one launch with a block a token instead of one launch a token (the same add per value). An answer is 16 KB of host-mapped memory that the lead's kernel reads over its link; on a slow link (a card behind USB4: about 40 us an answer) the tokens' reads then overlap. `1` / `0` force it with any lane / off. |
| `MAYA_GLM_RAM_HEADROOM_GB` | 6 | RAM left free for the system when the RAM tier is sized (Apple Silicon: unified memory left free beside maya-metal's expert pool, from what is free when it starts); it also takes one more GPU's prompt buffers, pinned after the measurement - a split of three or more GPUs sets the others' aside on top, and each later GPU measures again and leaves at least half of it free. The pinned tier can't be swapped out, so a Linux desktop whose kernel starts swapping with more free (several displays, a busy session) wants more: a 128 GB desktop with three GPUs and three displays stayed responsive at 16, and swapped at 12 (#77) |
| `MAYA_GLM_RAM_GB` | from free RAM | a fixed RAM-tier size in GB |
| `MAYA_GLM_PIN_ROOM_MB` | 512 (Windows with a discrete AMD card: a tenth of the pinning cap) | where Windows caps the pinned memory, what the RAM tier leaves pinnable above it (rounded up to 256 MB) |
| `MAYA_GLM_PIN_MEASURE_FIRST` | Windows with one discrete AMD card: on, else off | the pinning cap is measured before the expert pool fills the card, and the RAM tier (a set `MAYA_GLM_RAM_GB` too) is sized under it with the room above kept: on such a card, pinning up to Windows' refusal with the VRAM nearly full left the device unusable and the start failed with "the warmed expert tables did not upload". `0` searches for the cap after the pool, as before; `1` measures first on every one-GPU host |
| `MAYA_GLM_POOL_CHECK_WAIT_MS` | 10000 | Linux with AMD GPUs (HIP) only: after the expert pool's check (`--expert-cache auto`) frees what it wrote, the start waits up to this many ms for that VRAM to read as free again before it sizes the pool - on some cards the free figure read right after the frees still counted them as in use, and the pool came out with 0 slots a layer and the start failed with "no room for the expert pool" (#899). It reads the free VRAM every 5 ms until it is back within 256 MiB of the figure before the check. When it had to wait, the log says `glm fast: CUDA<n> the expert pool's check: its <x> GB came back as free VRAM <ms> ms after it was freed`, or, when the time ran out first, a `WARNING ... still read as in use` line with how much (`MAYA_GLM_POOL_CHECK=0` skips the check); a start that did not have to wait prints neither. `0` = no wait (one read, as before). NVIDIA and Windows builds do not wait |
| `MAYA_GLM_COMPLETE_POOL` | on | where the GPU's expert budget holds every expert, the 3 spares a layer and the prompt path's borrowed slots (the Ryzen AI Max APUs' memory on Windows - a Radeon 8065S holds Maya-S with ~60 GB to spare), each layer keeps exactly that many: the start loads every expert, a prompt borrows only the slots beyond them (none moved out, none read from the SSD again), the decode never misses and the CPU lane has nothing to take (8065S, Maya-S: decode +2.6-4%, +7% after an 8K-token prompt, the same answers; NVIDIA since v1.1.35, where a split held every expert and the capped pool lent residents to every long prompt: a 4x A100 split's decode 2.5x, #474). `0` = off (the capped pool, for A/B). Where the budget cannot hold every expert nothing changes. Linux APUs keep their unified-memory policy |
| `MAYA_GLM_RESIDENT_SKIP` | AMD: on | while every expert is in VRAM, the decode leaves out each route's wait and fetch launches, which would find nothing to do (two a layer and token); `0` = launch them anyway; `1` = on for NVIDIA too |
| `MAYA_GLM_FLUSH`, `MAYA_GLM_PREFILL_FLUSH` | off, off | Windows + AMD only, experimental: the HIP runtime holds queued kernels until the host waits; `n` = the decode submits its first layer as soon as it is queued and then every n layers, `1` = the prompt path each sub-batch and each layer's experts (`cudaStreamQuery`, which does not wait). On a Radeon 8065S every 4 layers was ~4% slower than without; prompts no faster |
| `MAYA_GLM_RAM_RESIDENT` | off | `1` (or `--glm-ram-resident`): the RAM tier holds every expert not in VRAM and nothing is evicted to disk. The start fails if it cannot. For PCs whose RAM holds everything off-card (a 4090 D with 128 GB: decode 1.9x as fast with `PROMOTE_MIN=6`). `MAYA_GLM_RAM_SLACK` is extra slots per MoE layer (default 16) |
| `MAYA_GLM_RAM_BALANCED` | off | opt-in, single GPU with `RAM_RESIDENT=1`: reserve every expert class's mandatory capacity (including prefill lending and promotion spares) before distributing optional slack. On Windows/NVIDIA, cap the plan by the matching adapter's DXGI non-local budget, less current usage, staging/update buffers and the existing 512 MiB upload guard. `RAM_SLACK` is best-effort in this mode. Driver pinning must still succeed; insufficient mandatory capacity fails startup, never falls back to disk. Does not bypass driver page-locking limits. Non-resident and staging-only tiers retain their existing policy; multi-GPU resident use is rejected |
| `MAYA_GLM_SPLIT` | `auto`: a split search on 2-4 GPUs (and on more under DFlash2's pipelined window), by free VRAM with more | the first layer of each later GPU (`24`, or `7,12,17,22,27,32,37,41` for nine); `0` = one GPU. The config's `"layer_split"` sets the same. `auto` prices every placement before loading: each card's room for experts after its layers' weights and state, the share of each layer's routes the experts it then holds take (your usage counts; without them a built-in coverage curve, 1 - (1 - f)^3 of the routes for a share f of a layer's experts, ^1.4 for an EXL3 pack - `MAYA_SPLIT_COVER_B` sets the exponent; EXL3-4.05bpw under DFlash2 over an RTX 3090 and eight 5060 Ti: the 3090 takes 9 layers instead of 7, 63.8 / 32.6 / 64.4 -> 79.8 / 40.4 / 81.9 tok/s), each layer's reads over the card's memory bandwidth and each miss over the host's RAM speed - and takes the fastest one every card can start (on a two-GPU split that drafts with the model's MTP block the two cards work on consecutive tokens, so the token costs the slower card: RTX 3090 + 5060 Ti drafting with a NextN block, 24 -> 26, the cards 25.3 / 32.2 -> 28.1 / 29.8 ms a token, decode +3-5%). Under DFlash2's pipelined window (three GPUs or more) the slowest card paces every draft: the search runs on any number of GPUs (from five, a DP over the layers for each cap on the slowest card), each layer also costs a fixed 0.4 ms (`MAYA_GLM_SPLIT_LAYER_MS`) and a miss is priced at the shared CPU pool's speed, half the host's (Maya-L over an RTX 3090 and eight 5060 Ti: the 3090 takes 8 layers instead of the 10 its VRAM share gave it, 57.1 / 58.9 -> 61.6 / 63.1 tok/s). `MAYA_GLM_SPLIT_LOG=1` prints every placement's prediction |
| `MAYA_GLM_TP` | auto on 3+ Volta (`sm_70`) GPUs when drafting is off and the model fits in VRAM; off otherwise | tensor parallel over `N` (`2`-`8`) homogeneous GPUs for GLM-5.3-Flash native GGUF packs (every GPU holds a head and FFN slice of every layer, with Volta P2P all-reduce, CUDA graphs, sharded LM head and DMA ring batched prefill). Unset: activates automatically only when drafting is off (no DFlash2 and `MAYA_GLM_NO_MTP=1`, `MAYA_GLM_NO_SPEC=1`, or a pack without a NextN block), no explicit layer split or expert helper is set, all selected GPUs (3 or more) are homogeneous Volta `sm_70` with P2P, and the model fits in VRAM. With drafting on (MTP or DFlash2) and on every non-Volta GPU (RTX `sm_75+`, AMD, Intel) the layer split stays unchanged. `1` or `0` turns tensor parallel off; `N` (`>= 2`, e.g. `3`) forces TP=`N` over the first `N` GPUs of `MAYA_GLM_DEVS` (else `0..N-1`). Answers may differ slightly from one GPU due to summation order (within the KLD quality rule) and stay identical run to run |
| `MAYA_GLM_TP_SLICE_READ` | off | tensor parallel's warm-up reads take each member's own byte ranges from the shards instead of staging every member's whole expert and compacting the slice out of it: gate and up read as their rows `[f0, f0 + ff)` (contiguous in the tensor), the down projection still reads its whole source rows and `tp_down_extract` cuts them in place (a per-row column read is seek- and 4K-alignment-hostile at the shard, especially through `O_DIRECT`). The bytes that land in VRAM are `tp_compact`'s bit for bit (`glm_tp_slice_test`, no GPU needed); a four-member cold start reads about half the model's bytes from disk instead of four times them, and the file-order sort keys follow the reads (they strode experts by the slice size under TP before, which scrambled the warm-up's seek order). `2` (Linux) takes the down off `O_DIRECT` too: every member streams the identical whole span in the same file order, so the page cache serves all four after the first touch, and each span is evicted (`POSIX_FADV_DONTNEED`) when the last member finishes the batch that read it - the disk fetches the down projection once instead of four times while the cache never grows on a host whose RAM is mostly the pinned tiers; the bytes in VRAM are `1`'s bit for bit |
| `MAYA_GLM_PARALLEL_LOAD` | on | a split's GPUs load at once, a thread each: they plan their RAM tiers one after another in GPU order (each gets the tier a load one by one gives it), then pin and warm them at the same time (4 x Tesla T4, Maya-L from a cold page cache: start to the first token 142 -> 96 s). `0` = one GPU after another |
| `MAYA_GLM_CPU_LANE` | one thread per physical core (one GPU, or one pool shared by a split of 3+ GPUs: at most one NUMA node's; two GPUs: half each; cores without SMT: two thirds of them) | CPU threads for RAM-tier experts; `0` = off (the tuning sets it) |
| `MAYA_GLM_CPU_LANE_MAX` | unset | a CPU-lane pool of this many threads (at most 64) with the count above active and the rest asleep, so a request's `cpu_threads` can try more than the engine started with (the engine's INFO line says the pool's size as `cpu_threads_max`) - the tuning's own engine runs with it set to the PC's CPUs on one GPU without SMT siblings. No effect at or below the count above, on a pool a split of 3+ GPUs shares, or on DFlash2's two CPU lanes |
| `MAYA_GLM_ROW_HALVES` | off | `1`, a host with two NUMA nodes: each RAM-tier slot keeps its layout ([gate \| up \| down], whole for the device) but the low half of each matrix's rows sits on the first node and the high half on the second (4 KB pages, `mbind` preferred - a full node spills to the other), and the CPU lane's jobs go in a queue a node, each thread taking its own node's rows first: no expert byte crosses the socket link. The rows and their arithmetic are the shared queue's, so the answers are the same bit for bit. 2x Xeon E5-2690 v4 + 3x V100 + RTX 3060, Maya-S v2, one conversation: 42.5 -> ~46 tok/s; four conversations at 128K: part of the 80-84 tok/s in `bench/results/2026-11-02-4gpu-4x128k` |
| `MAYA_GLM_LANE_CPUS<n>` | unset | with a pool of its own for CUDA&lt;n&gt; (`MAYA_GLM_CPU_LANE<n>`): that pool's CPUs exactly (`0,1,2,28,...`), e.g. cores of both sockets so that `MAYA_GLM_ROW_HALVES` still reads node-local rows. (Four pools of 12 on both sockets measured 13 tok/s a conversation against 20+ for one shared pool of 48 - the shared pool stays the default) |
| `MAYA_GLM_POOL_CPUS`, `MAYA_GLM_SVC_CPUS<n>` | unset | the shared CPU-lane pool's workers one to a CPU, in the listed order; CUDA&lt;n&gt;'s service thread (its routes' last worker) on the listed CPUs. Diagnostics - no gain measured on the 2-socket Xeon |
| `MAYA_GLM_LANE_PROF` | off | `1`: the CPU lane prints its per-stage times (activation quantize, gate/up, down, sum) and experts per call every 4096 calls |
| `MAYA_GLM_PF_CE` | off | with `MAYA_GLM_PREFETCH_N`: the next layer's predicted experts are copied by the service thread with `cudaMemcpyAsync` on a high-priority stream (the copy engines) instead of the side stream's copy kernel, the layer waiting on a flag. On 3x V100 + RTX 3060 it took the prefetch from 33-38 to 42-44 tok/s, still below no prefetch (~46) - the PCIe wait outweighs the hits it adds. An RX 7900 XT on Windows (EXL3 3.05 bpw, `PREFETCH_N=2`): 0-2% faster than without it in two sets of runs (the copies were once never submitted there and the decode stopped at once) |
| `MAYA_GLM_CPU_LANE<n>` | the setting above | the same for CUDA`<n>` alone (`MAYA_GLM_CPU_LANE0=6`, `MAYA_GLM_CPU_LANE1=2`): two cards on links of different speed want different counts - the slower the link, the more CPU threads help. RTX 4070 Ti SUPER on PCIe 3.0 x4 + RTX 5070 Ti on 4.0 x16, split 17: 6 / 2 threads beat the default 4 / 4 |
| `MAYA_GLM_CPU_PIN` | Linux: on with two GPUs on a host with two NUMA nodes or more. Windows: never | a split whose GPUs have a pool each (two GPUs, or `MAYA_GLM_CPU_SHARED=0`): every GPU's CPU lane on CPUs of its own, a thread a physical core of them (the SMT siblings stay free) - a whole NUMA node while there are enough (its GPU's node when the GPUs hang off different ones), else an even share of a node's physical cores - so one card's idle workers never spin on the cores the other's are using (2 x Xeon Gold 6152, RTX 3090 + 5060 Ti: decode 15.4 -> 19.8 tok/s); on one NUMA node it stays off - there the parts' pools sharing every core were faster (two V100s on one 14-core Xeon: 25.8 tok/s unpinned, 24.7 pinned). `1` = pinned on any Linux host, `0` = unpinned. The one pool three or more GPUs share (v1.1.77), Linux with two NUMA nodes or more: pinned too - a thread a physical core, the same count on every node, the service threads on the cores left free - because left to the OS its threads landed packed on one node on most starts and spread on others, each with its own lane timing, answers and speed (2 x Xeon Gold 6138, three V100s: 0.23 or 0.13 ms an expert). The first timing on a PC also times the pool packed on the GPU's node and keeps that only where it is clearly faster (10%); the choice is saved with the timing (`MAYA_GLM_CPU_CAL`, a line ending in `node`). `0` = left to the OS, as before v1.1.77; `1` = one GPU's pool the same way too (off by default, and never with a drafter's two verify lanes). On one NUMA node nothing is pinned. Linux only: on Windows the engine pins nothing whatever this says |
| `MAYA_GLM_CPU_SHARED` | on with 3+ GPUs | a split of three or more GPUs runs its cards one after another, so one CPU pool serves them all in turn, sized as one GPU's; `0` = a pool per GPU with the cores divided between them (A/B), `1` = one pool for two GPUs too. A card given its own count (`MAYA_GLM_CPU_LANE<n>`) keeps a pool of its own |
| `MAYA_GLM_CPU_CONCURRENT` | on | the pool a split shares: several GPUs' routes on it at once, a later GPU's jobs first (under DFlash2's pipelined window each GPU holds an earlier token than the one before it); `0` = one route at a time, the others waiting for it whole (A/B). The same answers either way |
| `MAYA_GLM_SAME_ANSWERS` | on | GLM: the same greedy answers on every start (v1.1.75). Choices that followed how fast something ran at that moment are made from fixed inputs: the CPU lane's timing is taken once on this PC and kept (`MAYA_GLM_CPU_CAL`) with no live re-plan, tier moves go live a fixed number of boundaries after they start (`MAYA_GLM_FIXED_MOVES` 4), a prompt's CPU / PCIe expert split plans from the kept timing, the pipelined window runs the tier boundary on its fresh windows only, prompts take the stable products (`MAYA_GLM_PREFILL_STABLE`) and drafting keeps one length: the setup's speed calibration (or the first start) times lengths 2, 3 and 4 on this PC once and keeps the fastest as `MAYA_GLM_MTP_FIXED` in the config (2 until then, `MAYA_GLM_MTP_START`; your own `MAYA_GLM_MTP_FIXED` or `MAYA_GLM_MTP_ADAPT=1` override; `--speed-calibration` measures again). The answers can differ from a run without drafting, and from another PC's length. `0` = the earlier timing-led choices. |
| `MAYA_GLM_CPU_CAL` | the server sets `data/glm-cpu-cal.txt` (v1.1.75) | a file (e.g. `~/.config/project-maya/cpu-cal.txt`): the CPU lane's timing at start (an expert on the CPU, one over PCIe; ~1.7 s a GPU) is kept there, a line a GPU, and later starts read it - after an update too (v1.1.77: the line belongs to the PC - its CPU, the pack, card, slot and thread count - not to the engine build, so an update no longer times again and the answers stay; a line an earlier version saved is taken over as it is). Another CPU, pack, card, slot or thread count times again. `maya --speed-calibration` (or `MAYA_GLM_CPU_CAL_REDO=1` for one start) times again and replaces a saved value only when the new one is more than 25% faster - within 25%, or slower (other work on the PC only adds time), the saved timing and the answers stay; `MAYA_GLM_CPU_CAL_REDO=2` takes the new timing as it is. With `MAYA_GLM_SAME_ANSWERS=0` (and outside link mode) a line that decode finds more than 15% off five times in a row is still dropped, and the next start times again |
| `MAYA_GLM_LANE_STEPS` | on in repeatable mode (link mode) | the expert splits between the CPU lane and PCIe (the prompts' staged split and prestage, the decode's lane plan) plan with the CPU-lane timing in powers of two (an expert on the CPU, one over PCIe: e.g. 0.1072 or 0.1112 ms both plan as 0.125 ms, 3.12 ms as 4 ms), so two builds or installs of the same model on the same GPUs, whose own timing differs by a few percent, give the same answers. The log's `glm fast: CUDA0 repeatable answers: lane timing in steps` line shows both. A step's edges lie a factor 1.41 from its value: only a timing within a few percent of an edge can still land either side. `MAYA_GLM_CPU_CAL` keeps the measured values. `0`: the measured values, as before (a rebuild may then change link-mode answers in the last bits). Only repeatable mode; other modes are unchanged |
| `MAYA_GLM_KDA_GRAPH` | on (NVIDIA) | GLM-5.3-Flash's decode layers replay as CUDA graphs: the recurrent (KDA) layers whole, the DSA layers' feed-forward side too while `MAYA_GLM_DSA_FFN_GRAPH` is on; the DSA attention stays direct. The same kernels with the same arguments - the same logits bit for bit - with fewer launches. `0` = direct launches, `1` = on. Unset: on in NVIDIA builds (off while `MAYA_GLM_DEFER_CPU` is set, which needs direct launches), off in AMD builds. A capture that fails falls back to direct launches for the rest of the engine's life (stderr: `glm KDA graphs: capture failed`). The spec gate (`MAYA_GLM_SPEC_CANCEL`), profiling, dumps, prefetch, lookahead, the DFlash2 drafter's capture layers and a request's `graphs=0` launch directly; a request's `promote_min` / `miss_skip_*` get graphs of their own. v1.1.72 checks: `tests/glm_pack_graph_test` on GLM-5.3-Flash Maya-S v2 and a Tesla V100 - 192 full-vocabulary logit rows identical bit for bit; the same greedy tokens on and off with `MAYA_GLM_REPEATABLE=1`; decode +1% on one V100 that computes most RAM-tier experts on the CPU (the launches are a small share there; #795 measured +8-9% on 3x V100 + RTX 3060); no change on a Ryzen AI Max, whose one-GPU MTP decode runs its windows without them. Before v1.1.72 it was off unless set; see [scope and checks](GLM-KDA-GRAPHS.md) |
| `MAYA_GLM_KDA_WY` | `0` (off) | NVIDIA `sm_80+` prompts: opt-in chunked WY (`C=32`, `D=128`) Tensor Core KDA prefill recurrence reusing dead `B.proj[0..2]` (`0 B` extra VRAM); `0` = exact upstream scalar FP32 (`kda_rec_split`); `1` = TF32 `prep` + dynamic block-scaled FP16 `state` (`~2.2x` faster `kda_rec`, `~3e-4` real-layer rel L2, `T >= 32`, `0` NaNs across adversarial and boundary tests). Changing reduction order shifts tie-break greedy tokens on long sequences while preserving distribution (`MAYA_GLM_KL_DUMP` KL below stock CPU-lane variance) |
| `MAYA_GLM_DSA_FFN_GRAPH` | on | while the KDA graphs run (`MAYA_GLM_KDA_GRAPH`, on by default on NVIDIA since v1.1.72): a DSA (non-recurrent) layer's feed-forward side of a decode token replays as a CUDA graph instead of a direct launch - captured once per plan/buffer key, replayed per token (fewer launches). `0` keeps those FFNs direct. The same bypasses apply. Introduced in v1.1.52 (#795), whose notes called it the default; until v1.1.72 it ran only with `MAYA_GLM_KDA_GRAPH=1` |
| `MAYA_GLM_HC_COOP_GRAPH` | on (CUDA), off (HIP) | whether `hc2`/`hc3` may use `cudaLaunchCooperativeKernel` while a stream is being captured into a KDA decode graph. `0` on CUDA routes graph capture through the barrier-free `hc_kernel` while keeping `MAYA_GLM_KDA_GRAPH=1` and cooperative `hc2`/`hc3` outside capture (diagnostic opt-out for #1688). HIP always stays off during capture. |
| `MAYA_GLM_CPU_SPLIT` | about 48 pieces in all | decode: each CPU-lane thread's share of a token's RAM-tier experts is cut into this many pieces (1-64), claimed in turn, so one thread held up by the disk readers doesn't hold up the token. Few threads take several pieces each (6 threads: 8 - one V100, Maya-S: 17.1 tok/s against 14.3 with one); 40 or more take one each, which streams the memory best |
| `MAYA_GLM_PCIE_SHARE` | measured at start | the share of a token's RAM-tier experts copied over PCIe and run on the GPU instead of on the CPU: `0` = the CPU takes every one, `1` = none (the tuning sets it; `MAYA_GLM_CPU_PLAN` = the split per expert count, digits for 0..8) |
| `MAYA_GLM_CPU_RETIME` | on | the split the start-up timing chose (neither of the two above set) is timed again in decode: over the first windows of 2,000 CPU-lane experts (at most eight; the first only warms up), when the lane's own cost an expert there is more than 15% from the one the split was planned with the same way in two windows in a row, the split is planned again from their mean, at most three times, with one `CPU lane timed again in decode` line each. A start on a busy CPU (one timed 0.611 ms an expert against the usual ~0.24) no longer keeps its split for the engine's life. `0` = off |
| `MAYA_GLM_P2P` | unset (off) | `1`: across a multi-GPU layer split, the token states go GPU to GPU directly over PCIe instead of through host memory - on any pair the driver reports peer access for (NVIDIA or AMD); a pair without it keeps the host copy. The same bytes, so the same answers. Consumer AMD cards' peer access over PCIe can be unreliable: leave it off if a split misbehaves with it. |
| `MAYA_GLM_DUAL_PREFILL` | off | `1`, two GPUs that reach each other's memory (NVLink): a prompt of one chunk runs the split's halves one after the other, so the waiting GPU and its PCIe link sit idle. With this on, the waiting GPU stages every second expert of the working half's staging groups: host to its own (idle) staging buffer over its own link, then peer to peer over NVLink. A group then arrives through both links. Longer prompts (several chunks) are pipelined across the GPUs and stage as before. The answers stay the same unless the prompt's CPU share plan, which learns from the copy times, gives the CPU different experts (`MAYA_GLM_SCORE_PREFILL=1`, 3000-token context: KL 0.000000). Maya-M on 2x RTX 3090 (x8 each + NVLink), Ryzen 3950X, 128 GB: prompt 1K 283 -> 362 tokens/s (+28 %), 4K 622 -> 772 (+24 %), 16K 1034 -> 1142 (+10 %), 64K unchanged. Over PCIe-only peer access the copy would cross the working GPU's link anyway, so expect no gain there. The start checks that peer copies arrive intact (a 4 MB pattern each way): a machine whose GPUs report peer access but deliver wrong bytes keeps it off and says so |
| `MAYA_GLM_PREFILL_CALC` | off | `1`, two GPUs without peer access (no NVLink; with it `MAYA_GLM_DUAL_PREFILL` is the one): while one GPU runs its half of a one-chunk prompt, the waiting GPU **computes** a share of each MoE layer's RAM-tier experts - their weights over its own PCIe link from the working GPU's pinned RAM tier, the chunk's inputs and routes over the host to it, the weighted sum of its rows back - so both links stream. The share is learned per GPU from both lanes' times (`MAYA_GLM_PREFILL_CALC_SHARE=0..0.9` fixes it); the GPU with fewer multiprocessors takes the lightest experts. Supports both EXL3 and native GGUF MMQ experts; longer prompts (several chunks) are pipelined and stage as before. Optional `MAYA_GLM_CALC_PRESTAGE=<n>` caps per-layer prestage count while `calc` is active (`0` disables prestage so `calc` gets the full RAM-tier set). No VRAM beyond the prompt path's loan (the waiting GPU's buffers are carved from its own idle prompt buffers); a chunk's sum (T x n_embd floats) of pinned RAM more per GPU. Not bit-exact on EXL3 - the share's rows are summed apart and added, and cuBLAS may pick other kernels on the other GPU (`MAYA_GLM_SCORE_PREFILL=1`, 2048-token context, CPU lane off: KL 0.0126, the size of any re-blocking); on native GGUF MMQ `MAYA_GLM_PREFILL_CALC_CHECK=1` verified `rel L2 0.000e+00` across every layer. turboderp's sc_3.10bpw on RTX 3090 + RTX 3060 (PCIe 4.0 x8 each), Ryzen 9 5900X, most experts in RAM: prompt 512 tokens 98 -> 144 tokens/s (+48 %), 1K 155 -> 229 (+48 %), 2K 244 -> 349 (+43 %), 4K 352 -> 468 (+33 %), 7K 445 -> 557 (+25 %). `MAYA_GLM_PREFILL_CALC_CHECK=1` (debug, slow) computes the share again on the working GPU and prints how far the two sums differ, layer by layer |
| `MAYA_GLM_PREFETCH_N` | 0 | `1` or `2` (more is read as 2; the engine log says the settings at start): each layer copies up to this many of the next layer's predicted experts (its router on this layer's input) that are not in VRAM into that layer's spares while it computes. `MAYA_GLM_PREFETCH_AT`: when the copy starts - `route` (the default: at once, beside this layer's own PCIe fetch and CPU lane), `fetch` (after this layer's fetch) or `cpu` (after its CPU lane); `MAYA_GLM_PREFETCH_BLOCKS`: the copy's blocks (default half the SMs); `MAYA_GLM_PREFETCH_RANK`: copy only the prediction's first n ranks (its first guesses are right almost always, its 5th-8th mostly not). Maya-M on an RTX 3090 + 3060 with `RAM_RESIDENT=1`, decode at 21K: off 19.64, `N=1` 17.0, `N=1 AT=fetch BLOCKS=4` 19.75, `+ RANK=2` 20.22 tokens/s (VRAM hits 64 -> 69 %); Maya-L there (bigger experts, a busier link): no gain |
| `MAYA_GLM_ROUTE_RANK` | on | a micro-optimization of the decode's route kernel: its top-k picks by rank, every thread at once, instead of one warp's k serial rounds (the same experts in the same order, ties to the lower id). A V100: the route kernel 40 -> 35 us, decode 0.15-0.33% faster. `0` = the serial rounds (A/B). Used when the experts are a multiple of 32 and at most 320 (GLM's 256) |
| `MAYA_GLM_ROUTE_FAST` | on | a micro-optimization of the decode's route kernel, in the order it reads and writes: the route error flag from a device copy (the host-mapped one was a PCIe round trip at every route's start), the CPU lane's request input out at the start, the plan's global reads (route counts, helper flags, spares, the predicted experts' entries) loaded in parallel into shared memory, the request's head a thread a field, and the weights' sum and the CPU lane's picks on a warp instead of one thread. The same plan and request. A V100: the route kernel ~35 -> ~29 us (-12 % and -8 % more), decode 0.1-0.4 % faster deterministic. `0` = the old order (A/B). Experts per token at most 8 |
| `MAYA_GLM_ROUTE_PROF` | off | measurement: `1` times the decode route kernel's phases in cycles (block 0, from its start) and the plan's own phases, averaged over the routes and printed at exit |
| `MAYA_GLM_NUMA` | on with 2+ NUMA nodes | `0` = allocate the RAM tier without spreading it page by page over the sockets' memory |
| `MAYA_GLM_READ_CHUNKS` | 8 | the experts read from the SSD while it answers (and a prompt's): each part of one in this many pieces at once, 1-16. The best size depends on the drive, its driver and the CPU - 8 on a Linux NVMe, 4 on a Windows laptop's Intel RST RAID (decode +15%) - and the tuning measures 4 and 2 against 8 when part of the model lives on the SSD |
| `MAYA_GLM_STREAM_FETCH` | on | an expert the decode reads from the SSD goes to the GPU piece by piece as its `MAYA_GLM_READ_CHUNKS` pieces land, instead of after the whole read - the copy hides behind the read; the same answers. GGUF packs, up to 10 pieces a part. A V100, Maya-S24 with an 8 GB RAM tier on a 32 GB PC (~59 disk reads a token): decode +2-34% (6 of 6 pairs, ~+22% on average); every expert in RAM: unchanged. `0` = after the whole read (before v1.1.39) |
| `MAYA_GLM_PREFILL_W16_CACHE` | off | `1`: prompts (single- or multi-GPU, EXL3 and native GGUF quantized dense projections, multi-sub-batch chunks) widen the prompt FP16 weight scratch `w16` up to `4 * d_inner * n_embd` elements when doing so keeps the same chunk size and prestage count, reconstructing/dequantizing each layer's KDA / DSA / shared-expert dense weights once per chunk instead of once per sub-batch; temporarily borrows extra bytes from the expert pool's tail during prompts, which can shift resident experts and change answers |
| `MAYA_GLM_PREFILL_CHUNK` | unset | `--prefill N` from the environment (the older setting; it wins over the config's `--prefill`) |
| `MAYA_PREFILL_LEND_PCT`, `MAYA_GLM_PREFILL_MB` | 90 or 85, unset | `--prefill auto`: the share of each card's expert-pool slots a prompt may borrow for its buffers: 90 when at least 90% of the experts' bytes are held pinned (in VRAM or the RAM tier), else 85 - or a fixed budget in MB |
| `MAYA_PREFILL_FAST_DEQUANT` | 0 | Prompts: `1` = IQ2_XXS / IQ2_S experts dequantized to FP16 for the FP16 expert path (`MAYA_GLM_PREFILL_BLAS`) by Maya's own kernel - meant to be bit-identical to ggml's, about twice its speed on a CMP 170HX. Off by default until its same-answers check is done on every card family. `0` = ggml's. NVIDIA only. |
| `MAYA_GLM_LEND_PARK_LRU` | 1 | when a prompt borrows the pool's tail, an expert leaving VRAM is moved over a RAM-tier expert of a lower use count - and, at `1`, on equal counts over the one used less recently (the counts age, so most are equal). A V100, Maya-S24, 512 tokens after a fresh 24K prompt: disk reads 520-578 -> 309-337, decode +2-5%. `0` = a strictly lower count only (before v1.1.21). `MAYA_GLM_TIER_DIAG=1` counts the disk reads by cause (`MAYA_GLM_TIER_DIAG_EVERY`: every N boundaries, 64) |
| `MAYA_GLM_PREFILL_STABLE` | on (v1.1.75, with `MAYA_GLM_SAME_ANSWERS`) | GLM prompts (`0` turns it off): a prompt's numbers no longer depend on which experts the expert cache holds at that moment - every expert product is computed the same way whether the expert is in VRAM or copied in (off, the same prompt read again after other requests can give a different greedy answer). It costs about 2-5% prompt speed; useful for reproducible prompt reads (A/B checks). With the CPU lane on, answers can still vary through the decode either way. Off = the launches of v1.1.57 (split expert products on NVIDIA, separate kernels for lightly used VRAM experts) |
| `MAYA_GLM_PREFILL_BLAS` | 128 on sm_70, else 0 | GLM prompts: a quantized expert routed by at least this many rows of a chunk is dequantized to FP16 once and multiplied by BLAS on the FP16 tensor cores; lighter experts stay on MMQ. `0` = MMQ only. On HIP the default stays 0 (measured on Volta); with this setting on, the HIP weight scratch is sized for one expert's gate + up in FP16 plus a row |
| `MAYA_GLM_PROMPT_DSA` | 1 where it fits (per card) | GLM prompts: the DSA indexer's scores and selection for a sub-batch in one pass (`src/kernels/cuda/glm_prompt_dsa.cuh`): 16 tokens a block on the FP16 tensor cores, keys through `cp.async`, the same scores bit for bit and the same cells as `dsa_score` + `dsa_select`; the group maxima pre-filter the select. Its share of a long prompt grows with the prompt. It runs on sm_80 and newer: the sm_80 / sm_90 / sm_100 data-centre parts (A100, CMP 170HX, H100, B200) with 117,760 bytes of shared memory a block, RTX 30 / 40 / 50 cards (99 KB a block) with a 16-pool dot tile in 84,992 bytes (the same scores and cells); older cards (V100, Turing) and a mixed rig's other cards keep the pair. `0` = the pair. CUDA only. |
| `MAYA_GLM_PROMPT_DSA_CHECK` | unset | `n`: the first n prompt indexer calls also run `dsa_score` + `dsa_select` on the same inputs and print how many tokens got identical cells - a same-answers check on a new card. |
| `MAYA_GLM_PROMPT_DSA_HALF` | on | `0` disables the 16-pool 84,992 B shared-memory prompt DSA score kernel on sm_80+ cards with 99 KB opt-in shared memory (RTX 30 / 40 / 50), falling back to `dsa_score` + `dsa_select` there while keeping the 32-pool 117,760 B kernel on 164 KB data-centre cards (diagnostic opt-out for #1688). CUDA only. |
| `MAYA_GLM_PREFILL_TAIL_SKIP` | on | single-device prompts without a loaded NextN/MTP block: skip the last layer's attention output projection and FFN after updating all its caches; `0` restores the full computation. Splits and `GLM_CB_DIR` seam dumps keep the full path |
| `MAYA_GLM_PREFILL_WINDOW` | the chunk's tokens | prompts: the expert output rows kept on the GPU at once - each expert set's rows are added into the layer's output as the window fills, instead of every routed row waiting for one combine (~40 KB a token instead of ~185, so a chunk holds ~2x the tokens); `0` = every row (the old layout) |
| `MAYA_GLM_PREFILL_FUSED` | on for gfx1151, gfx1100 and RDNA4 (gfx1200 / gfx1201) | HIP with MMQ built: fused int8 WMMA gate/up, clipped SwiGLU and down for GLM routed experts (4096/2048 geometry and covered IQ types). `0` retains MMQ and its scratch layout. Strix Halo measured +13.2/+7.5/+4.8% prompt speed at 4K/8K/16K on the v1.0.16-based prototype; with the wmma2 attention on a Radeon 8065S (Windows, Maya-S), 3K / 8K-token prompts 233 / 253 -> 271 / 278 tokens/s. 4x RX 7900 XT (gfx1100, Maya-S24, ROCm 10): +5-13% at 1.3K-16K-token prompts. Other AMD architectures retain MMQ. |
| `MAYA_PF_WMMA` | off | NVIDIA Volta (sm_70; other cards keep MMQ): the prompt path's routed-expert GEMMs run as a grouped WMMA kernel - weights dequantized to FP16 in shared memory, FP16 tensor-core tiles with FP32 accumulators - instead of MMQ's dp4a on the CUDA cores; decode is unchanged. The launcher checks each shape and falls back to MMQ whole-path from the first one it cannot run, so a device or format outside the covered set (the native packs' IQ3_XXS / IQ3_S / IQ2_S gate-up and IQ4_NL / Q2_0 down products, K a whole 256 values) costs nothing. Maya-M on 2x Tesla V100-32GB: prompt 2.6K tokens 8.18 -> 7.30 s (+11.6%), 7.8K 12.63 -> 11.90 s (+5.8%), 20K 26.14 -> 24.3 s (+7%); decode unchanged (~50 ms/token either way). The outputs differ from MMQ's within FP16 weight rounding and FP32 accumulation order (checked against a double reference over the same FP16 weights by the `pf_wmma_parity` test, max error <= 2e-5 of the matrix's max magnitude) |
| `MAYA_GLM_USAGE` | off | a file to keep your expert usage in between starts (written after every request; the warm-up then loads your experts ahead of the expert profile's). Off, a start goes by the expert profile alone (below); a pack's old `expert_usage.txt` is no longer read unless this names it |
| `MAYA_GLM_SLOTS` | 4 | conversations kept aside on the SSD, so switching back to one doesn't re-read its prompt; `0` = off |
| `MAYA_GLM_NO_REUSE` | off | `1` (or `on` / `true` / `yes`): disables snapshot reuse, conversation slots, checkpoints and the prompt cache so every prompt is read from token 0 (cold prefill measurements); `0`, `off`, `false`, `no`, empty, or unset keep reuse enabled |
| `MAYA_GLM_PREFIX_CUT` | `1` (on with the slots) | with the slots on and no checkpoints (`--parallel` above 1 without `MAYA_GLM_MULTI_CKPTS`, or `MAYA_GLM_CKPTS=0`): a prompt read from token 0 also ends a call at the end of its system prompt (the first user turn, at least `MAYA_GLM_SLOT_MIN` tokens, 512 past where the read starts) and keeps the state there in a slot of its own - another conversation with the same system prompt and tools (a new conversation of the same client, another request of the same kind) restores it and reads only the rest, as the one-conversation path does through its checkpoints. Once per system prompt; such a slot goes only as the least recently used, after a restart with `MAYA_GLM_SLOT_KEEP` too. A restored read gives the same tokens as a read from token 0 with the cut; the cut itself moves a chunk boundary of that read, so a greedy answer can differ from a read without it (as `--prefill N` can). `0` = off (no cut) |
| `MAYA_GLM_SNAP_GEN` | `0` | `1`: where the snapshot (the state the next turn continues from) stands: before the prompt's generation prompt (its trailing `<|assistant|>`, then `<think>` or `<think></think>`) instead of before its last token. The next prompt of the conversation then continues it whatever came of the answer: the answer itself as before, nothing (an answer the client cancelled and sends again with a new message after it, without the cancelled answer), or the same prompt again (it reads 2-3 tokens). Before, a cancelled answer's next prompt left the snapshot at its `<|assistant|>` and, once another conversation had taken the model, read its whole prompt again. Opt-in: the prompt's last 2-4 tokens then go through the token path instead of the batched one, so a greedy answer can differ from one with the default. `0` = before the last token |
| `MAYA_GLM_KEEP_CANCELLED` | `1` | a prompt read the client cancelled (it went away, or gave up waiting) keeps what it read: the longest checkpoint of that prompt the read reached becomes the snapshot, so the same prompt sent again reads only the rest, and a conversation that runs in between sets it aside in a slot. With one conversation the cancel is also seen between two calls of the read (a call of one chunk never asked for it, so the read went on to its end). Text prompts only (checkpoints are). `0` = the state is dropped and the next prompt reads from token 0, as before |
| `MAYA_GLM_CKPTS`, `MAYA_GLM_CKPT_EVERY` | 4, 16384 | checkpoints of the conversation in the model at earlier positions than the one the next turn continues from, in RAM (~150 MB each for GLM-5.3-Flash): at the end of the system prompt (the first user turn), at the start of the prompt's last turn, and every `_EVERY` freshly read prompt tokens (`0` = none of these), where at least 512 fresh tokens lie before. A prompt that leaves the conversation earlier - an edited or replaced last message, another chat with the same system prompt and tools, a client that rewrote an older turn - restores the longest checkpoint it starts with and reads only the rest, where it read everything from token 0 (`glm checkpoints` in the engine log). At most `MAYA_GLM_CKPTS` (up to 16; `0` = off), the least recently used replaced; one conversation at a time (with `--parallel` only with `MAYA_GLM_MULTI_CKPTS`, below), text prompts only. Measured 2026-10-15 (Maya-L split, 8192-token chunks, a 100,535-token fresh read): `_EVERY` is also how many pieces the read is cut into, and every piece pays a fixed ~14.6 s fill beside ~6.5 s a chunk, so fewer pieces is straight wall time - 16384 cut that read into 5 pieces (49152 + 16384x3 + 2230) read in 148.8 s, 32768 into four (32768x3 + tail) in 134.9 s (-9.3%), `0` into one of 13 chunks in 93.2 s (**-37.4%**) |
| `MAYA_GLM_MULTI_CKPTS` | `0` (off) | `--parallel` above 1: `1` keeps the conversation checkpoints above for each conversation at once (#711) - in its own context, with its sequence state, so a request that leaves its conversation before the snapshot's position (an edited or regenerated last message, a cancelled answer sent again without it, a client that rewrote or trimmed an older turn) restores the longest checkpoint it starts with and reads only the rest, where it read from the system prompt's slot (`MAYA_GLM_PREFIX_CUT`) or from token 0. A request goes to the idle context whose snapshot or checkpoint it extends furthest, else the least recently used one, as before. Each context keeps up to `MAYA_GLM_CKPTS` (fewer when the contexts are many: 32 in all, ~150 MB of RAM each for GLM-5.3-Flash - 2.4 GB for four conversations at the default 4); the periodic ones (`MAYA_GLM_CKPT_EVERY`) stay off here unless that is set, since each one ends a prompt-path call while the others wait to decode. The system prompt's slot is still kept (another context restores it). Text prompts only |
| `MAYA_GLM_SLOT_MIN`, `MAYA_GLM_SLOT_GB`, `MAYA_GLM_SLOT_DIR` | 1024, 16, `<pack>/slots` | the shortest conversation kept aside (tokens, down to 1), their total size on disk (GB), and the folder |
| `MAYA_GLM_SLOT_KEEP`, `MAYA_GLM_SLOT_DAYS` | off, 7 | `1`: the kept conversations outlive the engine - the folder is not emptied at start (a slot is kept when its `.meta` names this model, engine version and pack, else removed), the conversation in the model is kept when the engine ends, and a slot unused for `MAYA_GLM_SLOT_DAYS` days is removed. With a supervisor that stops the model when it idles (llama-swap), the next request after a restart reads only its new tokens (a 4K-token conversation back in 0.2 s instead of re-read) |
| `MAYA_GLM_SEQS`, `MAYA_GLM_SEQ_CTX` | 1, the context | the first is `--parallel` (above): n conversations at once, n sequence states - the first for the whole context, the others for `MAYA_GLM_SEQ_CTX` tokens. On a split a token of each goes through the GPUs one behind the other, so every GPU works on a different conversation (4x RTX 4090, Maya-S24: 110 tok/s alone, 132 in all for two, 225 for four); each extra state takes its size from the expert pool (three at 64K: 3.5 GB) |
| `MAYA_GLM_SPLIT_ROWS` | `0` (off) | Multi-GPU decode only: `1`–`8` batches up to this many concurrent requests on each part. Each group shares dense weight reads while sequence-specific attention and routed experts remain per-request; groups pipeline across the split. Each part allocates row activations before sizing its expert pool (about 8 MiB per GPU). Unset or `0` preserves the existing pipeline. On four RTX 4000 Ada GPUs with Maya-M and eight requests, `2` measured 94.5 tok/s aggregate (+27% over the 74.42 tok/s legacy median); larger groups were slower. Single-request decode and prefill stayed within ±5% in the matched check. |
| `MAYA_GLM_EVEN_GROUPS` | `0` (off) | With `MAYA_GLM_SPLIT_ROWS` = k: `1` cuts the running requests into max(2, ceil(n / k)) groups of near-equal size (k at most) instead of filling groups of k in turn, so k or fewer requests no longer make one group that leaves every GPU but one idle (with k = 4: two groups of 2 at four requests, two of 4 at eight). The groups are sized from all running requests, so a group that comes back from the split is not cut again. The multi bench's split-rows path uses the same groups |
| `MAYA_GLM_SKIP_EMPTY` | `0` (off) | Batched decode steps (`--parallel`: one GPU, or a split with `MAYA_GLM_SPLIT_ROWS`): `1` leaves out each row's disk-miss wait, PCIe fetch and CPU-lane wait in a layer whose every expert is in VRAM (as of the last tier update), and elsewhere runs the wait and the fetch as one launch. It changes which launches run, not their arithmetic. The single-request token path is unchanged (`MAYA_GLM_RESIDENT_SKIP` is its whole-model version) |
| `MAYA_GLM_GROUP_EXPERTS` | `0` (off) | Batched decode steps: `1` routes every row of a step's group first and runs each distinct routed expert once for all the rows that chose it (the verify window's batched MoE), with one merged CPU-lane request per group on the part's own CPU pool, instead of each row's whole MoE in turn. Each row's output is meant to be the per-row kernels' bit for bit (`glm_moe_rows_test` checks the kernels). Takes 8 scratch expert slots per extra row of a group (k - 1 rows on a split, `--parallel` - 1 on one GPU) and the verify window's buffers from VRAM before the expert pool is sized |
| `MAYA_GLM_ROWS_BATCH` | `0` (off) | Batched decode steps (`--parallel`: one GPU, or a split with `MAYA_GLM_SPLIT_ROWS`): `1` launches the rows' residual mixing (hc, the grid-barrier kernel: each row's blocks in one grid while they all fit resident, else one launch a row) and KDA prep + recurrence once for all the rows instead of once a row. Each row has its own scratch and runs the same device functions as the per-row kernels (`glm_rows_kernels_test` compares the kernels bitwise on random inputs); fewer launches mean a faster batched step. Short-context requests have given the same greedy tokens as without it, but a long-context request's greedy answer can differ - compare on your own prompts before relying on exactness |
| `MAYA_GLM_ROWS_ATTN` | `0` (off) | Batched decode steps: `1` runs a DSA layer's attention for all the rows of a step in one launch (each row over its own conversation's cache, resident or KV-streamed) instead of one launch a row: one row's split attention fills only 64 thread blocks, so a launch a row leaves much of a large card idle, and those launches can be a large share of a batched step's GPU time. The query and output projections of all the rows go in one launch too (the verify window's batched MLA), and so do the rows' indexer selections (one 1,024-thread block a row instead of a launch a row). Each row's output is the per-row path's bit for bit on compute capability 8.0+, and its v70 arithmetic to rounding (rel L2 < 1e-4) on Volta (`glm_rows_attn_test`: 2-16 rows, mixed contexts, resident and streamed caches, FP16 and INT8 latents; the selections cell for cell). Needs the tensor-core attention (NVIDIA compute capability 7.0+, kv_lora 512; elsewhere the rows run one by one); a `MAYA_GLM_MULTI_MTP` window's rows of one conversation on a KV-streamed layer resolve their cells in one call (each row's own resolve could evict a block the row before it reads). Takes per row its q, context and selection buffers the launch's partials and each row's indexer scores (~30 MB a GPU at 16 rows and a 512K context) from VRAM before the expert pool |
| `MAYA_GLM_ROWS_SMALL` | `0` (off) | Batched decode steps: `1` launches more of the per-row small kernels once for all the rows. With `MAYA_GLM_ROWS_ATTN` on, these are the DSA indexer's scores (each row's blocks on its own grid row) and the KV-streaming resolves (each conversation's own map, one block each, then one copy launch). Everywhere a group's routed experts are grouped (`MAYA_GLM_GROUP_EXPERTS`), the grouping runs with a thread an entry instead of one thread for all 128 entries. Each row's results are the per-row kernels' value for value (`glm_rows_attn_test`) |
| `MAYA_GLM_MULTI_MTP` | `0` (off) | With `--parallel` and batched steps (`MAYA_GLM_SPLIT_ROWS` on a split, or one GPU), the NextN (MTP) block loaded (no `MAYA_GLM_NO_MTP`): `1`-`7` drafts per request and step. Each running request's step carries a verify window - the token it feeds and up to that many drafts the NextN block made for the positions after it - as consecutive rows of its group; the head picks a token for every row, the rows up to the first draft that differs from what was written are kept, and where a draft missed the recurrent (KDA) states go back to a copy taken before the window and the kept rows are replayed. The NextN block then writes its cache for the kept rows and drafts the next window from the last kept row. The kept tokens are meant to be the ones the batched step without drafts writes for the same samples, with the same other settings (`MAYA_GLM_ROWS_BATCH` and the rest) in both: a draft is kept only where it equals the model's pick at its position, and after a miss the recurrent states are those of a step that never saw the rejected drafts. Which experts a step computes in VRAM or on the CPU lane follows the expert tiers' timing, which can differ between two runs, so a long greedy answer can still come out different - compare greedy answers on your own prompts before relying on exactness. A request alone still takes the speculative decode (`MAYA_GLM_MULTI_SPEC=0`: the windows then). Takes per request and GPU a copy of its recurrent states and its window's KDA inputs, and wider row buffers, before the expert pool; the NextN block's experts sit on the last GPU. The drafts run as batched rows of the NextN block, its weights read once for all requests (`MAYA_GLM_MULTI_MTP_DRAFT_ROWS=0`: each request's draft steps through the single-token block in turn) |
| `MAYA_GLM_MULTI_MTP_ROWS` | 16 | With `MAYA_GLM_MULTI_MTP`: a group's rows at most (8-16); the longest windows give up drafts first when a group's windows do not fit. With `MAYA_GLM_GROUP_EXPERTS`, rows past `MAYA_GLM_SPLIT_ROWS` group their experts only while every expert is in VRAM (else one row at a time) |
| `MAYA_GLM_MULTI_MTP_MAX` | 4 | With `MAYA_GLM_MULTI_MTP`: the windows only while this many requests or fewer run (more: the batched steps without drafts, which keep every GPU busy already - a window's extra rows then cost about what they save); `0` = always |
| `MAYA_GLM_MULTI_MTP_VOCAB` | on | With `MAYA_GLM_MULTI_MTP`: the drafts' head runs over the draft vocabulary (the one-GPU MTP decode's); `0` = the whole head |
| `MAYA_GLM_PREFILL_INTERLEAVE` | unset (off) | `--parallel`: `<tokens>[,<rounds>[,cut]]` reads a new prompt in pieces of about `<tokens>` (256 at least) while other requests are running, and between two pieces each running request decodes `<rounds>` (1) more tokens, so a long prompt no longer stops every other conversation for its whole read. By default a piece is a whole number of the chunks the uncut read takes, and each call is cut in exactly those, so the chunk boundaries are the uncut read's; `,cut` takes pieces of exactly `<tokens>` in chunks of their own (shorter stalls; the chunk sizes change the prompt's numerics, as `--prefill N` does). Not bit-exact either way: each piece lends and returns the expert pool's tail, and the decode steps between pieces fetch and promote experts, so which experts a chunk finds in VRAM, staged or on the CPU lane can differ from the uncut read, and with it the order the experts' outputs are summed in. Every piece fills and drains a split's pipeline, and where experts stream from RAM the decoders re-fetch between pieces what each piece's loan set aside, so the read takes longer. A STOP or PAUSE for the request being read ends its read alone. Prompts with images are read whole. With nothing else running the prompt is read in one call, as before (`MAYA_GLM_PREFILL_INTERLEAVE_ALWAYS=1`, a test, cuts it anyway) |
| `MAYA_GLM_PREFILL_GAPS` | unset (off) | A split with `MAYA_GLM_SPLIT_ROWS`: `<percent>[,<max gap ms>]` lets the running requests decode while a new prompt is read - at the read's chunk boundaries (every part idle, the pipeline and the uncut read's chunk boundaries kept, the expert pool's tail still lent) and once before the read - for about `<percent>`% of the time (1-90; a gap is percent / (100 - percent) of the stage before it, one decode round at least, `<max gap ms>` (4000) at most). With every expert in VRAM the read takes about that share longer, and a running request waits about one pipeline stage instead of the whole read. A round is one token for every running request whatever the budget, so where experts stream from RAM or disk a round inside the loan can take longer than the stage; a gap that overruns `<max gap ms>` ends the gaps of that read (one stderr line says so). Text prompts only; not with `MAYA_GLM_PREFILL_CALC` or the dual-link prompt; one GPU or no split rows: off (one stderr line). Inside a gap no expert-tier update runs; a request paused there keeps its state, taken once the read is over. Not bit-exact: a gap's decode can move experts into the card's spare slots, so a later chunk can find other experts resident, staged or on the CPU lane than the uncut read and sum their outputs in another order - greedy answers of long-context requests can differ from the setting off. Takes precedence over `MAYA_GLM_PREFILL_INTERLEAVE`. A gap at a chunk boundary runs once the budget earned since the last gap is half a decode round (the last gap's) or more - else that stage adds to the next boundary's - so short chunks (`MAYA_GLM_PREFILL_MIN_CHUNKS`) keep about the share (`MAYA_GLM_PREFILL_GAP_CREDIT=0`: a gap at every boundary, a round at least each) |
| `MAYA_GLM_PREFILL_MIN_CHUNKS` | unset (off) | A split: `<n>[,<min tokens>]` cuts every prompt-path call into `<n>` chunks at least (1-8), none shorter than `<min tokens>` (512; 256 at least), so the parts pipeline a read that fits in one chunk. Such a read - most of a long tool-using conversation's: a turn on a restored conversation, the rest after a restored system prompt - otherwise runs on one GPU after the other, each idle half the time; in `<n>` chunks each part works `n / (n + parts - 1)` of it (two GPUs: 2 chunks 67%, 3 75%, 4 80%), against a fixed cost per chunk (every MoE layer's routes go to the host for its plan, every expert's weights are read once a chunk) and fewer rows per GEMM. Longer reads keep as many chunks as the largest chunk needs if that is more. Choosing `<n>`: EXL3 experts with at most `MAYA_GLM_EXL3_MMA_ROWS` (64) rows in a chunk go through the tensor-core kernels, whose cost grows with the rows, while busier ones are reconstructed to FP16 once a chunk - so chunks of up to ~2K tokens cost about the same per token whatever their size, and cutting a read of 1-4K tokens into them is nearly free, while cutting a long one into chunks under ~2K trades the reconstruction's fixed cost for the kernels' higher one per row: `4` (512 tokens at least) is a good start; more chunks than that, or chunks under 512 tokens, add fixed costs (and decode gaps) for little. With `MAYA_GLM_PREFILL_GAPS` a cut read has a decode gap at each boundary that is due (see there). The read is no longer one chunk, so `MAYA_GLM_PREFILL_CALC` (one-chunk prompts only) never applies to a cut call. Not bit-exact: the chunk length changes the prompt's arithmetic, as `--prefill N` does (the mixer's sub-batches, the experts' row groups, the order partial sums are added in) - greedy answers can differ from the setting off. One GPU: no effect |
| `MAYA_GLM_MULTI_ROOM`, `MAYA_GLM_MULTI_BOUNDARY`, `MAYA_GLM_MULTI_SPEC` | 16384, 32, on | with `MAYA_GLM_SEQS`: the room a conversation state must leave after a prompt (a longer prompt waits for the first, large state; max tokens are cut to the state), how many tokens a conversation decodes between two updates of the expert tiers, and whether a request alone uses the speculative decode |
| `MAYA_GLM_PROMOTE` | 8 | when the CPU computes every RAM-tier expert (it beats the PCIe link), experts moved between VRAM and RAM in the background per token, so VRAM follows what you use; `0` = off |
| `MAYA_GLM_PROMOTE_MIN` | 0 | a fetched expert is kept in VRAM only when its aged route count is at least this. `0` or `1` is the old rule (keep it whenever a spare is free). A flat route table promotes one-off experts and then evicts them; `6` stopped that churn on one 4090 D with 128 GB of RAM; with little RAM it costs (2x V100, 30 GB: 29.6 -> 28.3 tokens/s) |
| `MAYA_GLM_PROMOTE_FILL` | 24 | while VRAM has free expert slots (after a prompt gives back what it borrowed), up to this many of the hottest RAM-tier experts are copied into them per token (several per layer) instead of `MAYA_GLM_PROMOTE`; `0` = the same pace as the moves. The refill runs whatever the CPU lane's plan (the moves between VRAM and RAM only with the all-CPU plan): on nine GPUs whose 5060 Tis send one of 7-8 RAM-tier experts over PCIe, ~13% of VRAM used to stay empty after a long prompt |
| `MAYA_GLM_VRAM_EVICT` | `lru` with one conversation, `least` with several | a layer's spare is refilled by evicting its least recently used expert; `least` (or `0`) evicts its least-used by the aged counts instead, recency breaking ties (the rule until this became the default). With several conversations at once (`--parallel`) the default stays `least`: they take turns, and the recency let the latest one's experts push out what all of them use. It matters as much as experts are promoted (fetched over PCIe rather than computed by the CPU lane): Maya-S over 3x Tesla V100 16 GB (62 GB of RAM, an NVMe tier, one conversation at 128K), interleaved `--bench` runs, decode 24.8 -> 26.1 tok/s; Maya-L on an RTX 3090 + 3060 with a RAM tier and an NVMe tier, decode at 21K +2.6% (VRAM hits 54.5 -> 55.9 %); Maya-M there with `MAYA_GLM_CPU_PLAN=012234567` (one PCIe fetch a route at most) unchanged |
| `MAYA_GLM_MV_RDNA` | AMD: on for the Ryzen AI Max APUs (gfx115x) and RDNA4 (gfx12) | the decode's dense GEMVs (the Q6_K and BF16 projections) in one RDNA3 kernel that keeps two blocks' loads in flight, bit for bit the original kernels' (Radeon 8065S, Maya-S: decode +3.1%); `1` = on any gfx11 or gfx12 (an RX 7900: not measured yet), `0` = off. The engine logs once per GPU which ran (`glm mv: CUDA<n> dense GEMVs on the RDNA3 kernel / original kernels`). NVIDIA: no effect |
| `MAYA_GLM_MTP_GGUF` | the model's own | two GPUs or more: a GGUF holding the MTP draft block to draft with - for a model published without one, or a more precise block than its own; `MAYA_GLM_NO_MTP=1` = no drafting |
| `MAYA_GLM_MTP_KEEP` | 2 | two GPUs or more: the draft block computes the experts it is missing from VRAM only among its route's n best-scored ones (CPU lane / PCIe as for any route) and skips the rest - a draft only has to be a good guess, but a rejected one costs the first GPU a redo. `2` drafts better than skipping all and was never slower (2x V100: 82-83% accepted against 76-81%; RTX 3090 + 3060: 19.5 -> 20.6 tok/s); `0` = skip every missing expert, `MAYA_GLM_MTP_MISS=1` = fetch them all |
| `MAYA_GLM_MTP_DECODE` | on for the Ryzen AI Max APUs (Strix / Gorgon Halo, gfx115x) | one GPU: faster answers where the GPU holds the whole model (a Radeon 8065S, Maya-S: 256-token answers +44-50% to short prompts, +26-27% after 3-8K-token prompts), every token is still the model's own pick. `0` = off; `1` = on for one GPU elsewhere (usually slower where experts stream from RAM). Not with `--parallel` or a DFlash2 drafter. Apple Silicon (maya-metal): on when every expert fits in memory, off when they stream from the SSD ([docs/METAL.md](METAL.md)) |
| `MAYA_GLM_TRUNK_KEEP`, `MAYA_GLM_TRUNK_KEEP_MAP` | unset (8) | **changes the answers** - for a RAM-bound split that would rather be faster: the model's own layers leave out the experts they are missing from VRAM from route rank n on, as the draft block does; `_MAP` = one digit per layer (`8` = every expert). The lowest-ranked experts carry the least weight and are the coldest; GLM-5.3's early layers notice a left-out expert far more than its late ones (keep 5 in one band of layers at a time, Maya-M, KL to the full model on held-out text: layers 3-7 0.040, 23-29 0.012, 30-44 0.002-0.003). RTX 3090 + 3060, decode at 21K: Maya-M 20.0 -> 24.6 tok/s with `_MAP=8888888888888888888888855555554444444444444448` (keep 5 on layers 23-29, 4 on 30-44) and split 28, KL 0.018 (code 0.017), where a uniform `TRUNK_KEEP=7` gives 21.8 at 0.032; Maya-L +25% with the same map and split 27, KL 0.017. The verify windows (DFlash2, the batched window) leave out the same experts as the token path |
| `MAYA_GLM_DISK_SKIP_W`, `MAYA_GLM_DISK_SKIP_FROM` | off (0, 8) | **an approximation, for experts that do not fit in VRAM + RAM**: a routed expert in neither VRAM nor the RAM tier is left out of the token instead of read from the SSD when its share of the route's weights is below `MAYA_GLM_DISK_SKIP_W`, or its rank (0-7, the route's order: score + bias) is at least `MAYA_GLM_DISK_SKIP_FROM`. The weight rule leaves out what matters least: a 3090 with 60 GB of RAM and 74 GB of experts on a PCIe 4 NVMe, `--bench` decode 13.3 -> 21.6 tokens/s at `_W=0.12`; KL against the full computation (CPU lane off, 575 tokens): `_W=0.12` 0.12, `_W=0.14` 0.15, `_FROM=6` 0.08, `_FROM=4` 0.11 (Maya-S is 0.43 from FP8; the CPU lane's own arithmetic moves the output by ~0.06). The engine log's `glm skip` line counts the experts left out. Lookahead (`MAYA_GLM_AHEAD`) then reads only the ranks a route would wait for |
| `MAYA_GLM_MISS_SKIP_W`, `MAYA_GLM_MISS_SKIP_FROM` | off (0, 0) | **changes the answers** - for a RAM-bound decode: a routed expert that is NOT IN VRAM and carries less than this share of the route's weights is left out (no PCIe fetch, no CPU-lane work), on layers from `_FROM` on - `TRUNK_KEEP`'s idea by weight instead of rank, so a token routed to one or two strong experts drops more of its light misses than one spread evenly. GLM-5.3's early layers notice it far more than its late ones: keep `_FROM` at about 23 (on every layer, 0.04 already gave KL 0.041 for ~1% speed). RTX 3090 alone, Ryzen 7 9700X, DDR5-3600, `_FROM=23`, full suite (chat / agent tok/s, KL to the untrimmed model on 1,746 tokens): Maya-S24 `TRUNK_KEEP_MAP` stage 4 (`...5555555444...`) 27.4 / 27.3, KL 0.027; 0.12: 29.3 / 27.7, KL 0.037; 0.14: 30.1 / 29.0, KL 0.052; 0.16: 30.9 / 29.6, KL 0.075 (`TRUNK_KEEP_MAP` at the same KL: 29.7 / 28.8). Maya-M stage 4 19.9 / 18.1, KL 0.038; 0.12: 21.3 / 19.5, KL 0.047; 0.14: 21.8 / 21.0, KL 0.060. A request may set its own for a sweep without a restart: `"strata_tune": {"miss_skip_w": 0.14, "miss_skip_from": 23}` (0: off for it) |
| `MAYA_GLM_RESIDENT_TOPK`, `MAYA_GLM_RESIDENT_SKIP_W` | off (0, 0) | **changes the answers - Turbo**: for a model that fits in VRAM, where the miss skips above have nothing to leave out. A decoded token computes only its `_TOPK` heaviest routed experts (by route weight; the top-1 always runs), and/or drops every routed expert whose share of the route's weights is below `_SKIP_W`, **wherever the expert lives** (VRAM too): a dropped expert is a null plan entry - no fetch, no CPU-lane work, no weight - and the kept weights are renormalised when the model's are (GLM's are). Decode and verify windows only; prefill and the MTP layer stay exact. AMD Strix Halo (Windows, all experts in VRAM), Maya-M-Derisked with MTP, greedy, a three.js page: 33.2 tok/s (Turbo's other settings) -> 34.6 (`_TOPK=6`), 37.0 (5), 38.8 (4), 30.2 (3: the page had a duplicate import and the drafts missed more); `_SKIP_W=0.10` 36.9, `0.20` garbage. Turbo uses `_TOPK=4` |
| `MAYA_GLM_ROUTE_AFFINITY` | off (0) | **changes the answers** - Turbo's value on GLM-5.3 (744B): 0.2. Added to the selection score of a routed expert VRAM holds (its weight stays its own probability), so more of a token's experts are ones already in VRAM and fewer are read from RAM or the SSD. Decode only. GLM-5.3 Maya-XS, greedy: 0.2 decodes 22-25% faster, KL 0.20 against the exact route; 0.05 7-11% faster, KL 0.15; 0.5 and up drift into echoing the prompt |
| `MAYA_GLM_DEFER_CPU` | `0` (off) | **changes the answers** - for a decode that waits on the CPU lane: a MoE layer's CPU-lane experts are added to the residual after the NEXT layer's mixer instead of before that layer's read, so the CPU's work overlaps the next layer's attention (that attention misses them; a part's last layer always waits). `1` = on the first part of a split only (one GPU: on); `2` = on every part of a split - each part has its own CPU lane and its last layer is never deferred, so nothing deferred crosses to the next GPU. (Before `2`, any non-zero value meant the first part only.) 2x RTX 4060 Ti (PCIe 3.0 x8), GLM-5.3-Flash UD-IQ3_XXS, `--bench` decode (2 starts each): 13.0 unset, 13.4-13.7 `1`, 14.0 `2`; KL to the unset run on 999 teacher-forced tokens 0.034 (`1`) / 0.038 (`2`), no unset-against-unset run on this pack (with a re-biased router and another expert profile: 21.1 unset, 22.2-22.3 `1`, 23.7-24.0 `2`, 2 starts each; KL there to the unset run 0.108 (`1`) / 0.120 (`2`), unset against unset 0.037) |
| `MAYA_GLM_SPEC_HEAD` | half the GPUs | more than two GPUs: how many of the split's first GPUs form the head group of the speculative decode - the head group runs the draft's position while the rest finish the current token, as the two halves of a two-GPU split do (4x Tesla T4, Maya-S: decode 14.1 -> 21.0 tok/s against no drafting); `MAYA_GLM_NO_SPEC=1` = token by token |
| `MAYA_GLM_SPEC_WIN` | three Volta GPUs or more | GLM-5.3-Flash on a split: `1` = the MTP block's drafts go through the pipelined verify window, every GPU of the split on a different token at once; `2` = the batched window (the whole window a GPU at a time); `0` = the two-group speculative decode (`MAYA_GLM_SPEC_HEAD`). Unset: `1` on a split of three GPUs or more that are all Volta (compute capability 7.0: Tesla V100, Titan V, Quadro GV100 - #235), `0` on every other split and on AMD |
| `MAYA_GLM_SPEC_CANCEL` | off | two GPUs (a head group of one GPU): `1` = when the tail's token shows that the draft was wrong, the head's speculative pass for it stops at its next layer (its heavy kernels do nothing, its routes go out empty) and the redo starts at once, while the tail drafts - instead of after the rest of a pass already known to be thrown away. The tokens are the same (greedy, CPU lane and layer map off: three requests identical to the token, 166 cancels in one of them). RTX 3090 + 3060, Maya-M: 5.4-6.5 ms of the first GPU's time saved per rejected draft (greedy, identical text: decode +0.9 to +2.6 %); at 21K with sampling it stayed within the run-to-run noise there (+0.6-1.2 %) - it pays more where the first GPU paces more clearly and more drafts are rejected. With `MAYA_GLM_SPEC_SAMPLE=1` the two add up: +5.3 % together on that box (the first GPU's average pass 31.6 -> 30.4 ms) |
| `MAYA_GLM_SPEC_SAMPLE` | off | two GPUs or more (the pipelined decode), sampled requests: `1` = speculative sampling - the draft block's draft is DRAWN from its own distribution q (the request's sampler chain on its logits, a Philox stream of its own) and the token is the draft with probability min(1, p/q), else a draw from max(0, p - q): the tokens keep the plain draw's distribution exactly, and a draft stands sum(min(p, q)) of the time instead of p(the draft block's top token). A fixed seed still repeats its answer - not the answer it gives without this. Greedy requests (and penalties, which this path does not take) are unchanged. RTX 3090 + 3060, Maya-M, 21K, default sampling: drafts kept 68.6 -> 74.7 %, decode +1.6-2.7 % alone, +5.3 % with `MAYA_GLM_SPEC_CANCEL=1` (24.30 -> 25.57 tok/s) |
| `MAYA_GLM_SPEC_FOLLOW` | off | speed A/B (`--spec-follow PATH`): a file of token ids (as `--tokens-file` takes them) - every request decodes that continuation instead of its own picks and ends with it, and the drafting decodes (the two-GPU draft decode, the one-GPU MTP block, DFlash2) keep exactly the drafts that match it: two builds or settings then process the same text with the same windows, drafts and routes, where a near-tie flip would otherwise change the text and with it the draft acceptance and the speed. The log's `glm follow:` line counts the tokens where the model's own pick differed (a check of the numbers: a placement change flips a few near-ties). One conversation at a time (not with `MAYA_GLM_SEQS`). A text from another model, or from the same model with other settings, favours the drafts that made it: compare a change on the same model and its own text |
| `MAYA_GLM_SPEC_FOLLOW_SAVE` | off | `--spec-follow-save PATH`: each request's decoded token ids are written to that file - the continuation `MAYA_GLM_SPEC_FOLLOW` reads |
| `MAYA_GLM_STALL_S` | 20 | a split's drafting decode: when one step runs longer than this many seconds, a `glm stall:` line on stderr says where each GPU of the split is (the device's waits for the host that gave up, the service thread's routes and what it is doing); again every minute while it stays stuck; `0` = no line. Only a report - the answers and the speed do not change, and nothing is stopped (stopping a hung engine is `MAYA_WATCHDOG_S` and the server's `MAYA_ENGINE_STALL_S`) |
| `MAYA_GLM_DRAIN_WAIT` | off | an expert moved from VRAM to the RAM tier at the last token is read, until its copy lands, from the VRAM slot it is leaving (the same bytes, no wait). `1` = wait for its copy and read the RAM copy, as up to v1.1.70 (A/B only: on Windows that wait stalled two-GPU drafting ~30 s a step, #860) |
| `MAYA_GLM_WIN_SUBMIT` | on (Windows) | Windows only: the moves between VRAM and RAM queued at each token are handed to the GPU at once instead of when their copies are next checked (Windows holds queued GPU work back until the program waits on it or asks); `0` = off (A/B) |
| `MAYA_GLM_SERVICE_IDLE_MS` | 200 | the engine's tier threads (one per GPU) spin while a decode routes experts and sleep after this long without one, so an idle engine uses ~1% of a core instead of one core per GPU; `0` = spin always |
| `MAYA_GLM_SERVICE_DEEP_S` | 60 | after this many seconds without a request the tier threads sleep on a gate (`MAYA_GLM_SERVICE_DEEP_MS`, 100, at a time) instead of waking 500 times a second; the next request's line wakes them at once, so the first token waits for nothing. `0` = never |
| `MAYA_GLM_SERVICE_NAP_US` | 100 (Windows: 1000) | how long the tier threads sleep between looks for work once `MAYA_GLM_SERVICE_IDLE_MS` has passed, in microseconds (1 to 10000). A larger value lowers the CPU use of an engine that is waiting; the first token after a pause can wait up to one such sleep. Not a number = the default; a value outside the range is brought to its nearest end |
| `MAYA_GLM_SERVICE_SLEEP_MS` | 2 | the longer sleep the tier threads move to after 10 times `MAYA_GLM_SERVICE_IDLE_MS` without work, in milliseconds (1 to 1000). A larger value lowers idle CPU use further, at up to that much extra wait before the first token after a pause. Same rules for wrong values as `MAYA_GLM_SERVICE_NAP_US` |
| `MAYA_DS4_CPU_PREPARE_ROWS` | off | `1`: at DeepSeek GGUF load, before CPU-lane tuning, run the existing guarded one-token and multi-token row selection/parity checks for each distinct gate/up or down format with experts outside VRAM. IQ1_S also prepares its native multi-token fallback, since the one-GPU plan can later disable its own rows. This moves first-use checks to startup; it keeps the same numerical checks and fallback decisions. Unset or any value other than exactly `1` keeps lazy checks. `DS4_CPU_PREPARE_ROWS` is an alias (the `MAYA_` spelling wins). Adds startup work; no steady-state speedup is claimed. Builds with `MAYA_NATIVE_EXPERTS=OFF` keep a no-op stub. |
| `MAYA_DS4_SERVICE_IDLE_MS` | 200 | DeepSeek's CPU-lane thread: the same stages as `MAYA_GLM_SERVICE_IDLE_MS` (spin through a decode, then sleeps of 0.1 ms, 2 ms), where it used to wake every 20 µs for ever; `0` = the old behaviour |
| `MAYA_DS4_SERVICE_DEEP_S` | 60 | DeepSeek's CPU-lane thread after this many seconds without a request: it sleeps on the gate (`MAYA_DS4_SERVICE_DEEP_MS`, 100, at a time) until the next request's line; `0` = never |
| `MAYA_DS4_SERVICE_NAP_US` | 100 | DeepSeek's CPU-lane thread: the short sleep between looks for work once `MAYA_DS4_SERVICE_IDLE_MS` has passed, in microseconds (1 to 10000) - the same meaning and rules as `MAYA_GLM_SERVICE_NAP_US` |
| `MAYA_DS4_SERVICE_SLEEP_MS` | 2 | DeepSeek's CPU-lane thread: the longer sleep after 10 times `MAYA_DS4_SERVICE_IDLE_MS` without work, in milliseconds (1 to 1000) - the same meaning and rules as `MAYA_GLM_SERVICE_SLEEP_MS` |
| `MAYA_GLM_PREFILL_CPU` | on | prompts: the least routed RAM-tier experts are computed on the CPU while the GPU loads the rest over PCIe, the split balanced each layer so both finish together; `0` = off. `MAYA_GLM_PREFILL_CPU_ROW_MS` fixes the CPU cost of a row it plans with (default: 0.05 ms, learned from there when the answers need not repeat). `MAYA_GLM_PREFILL_CPU_ROW_TIMED=1` (opt-in; it changes the plan and so the greedy answers) times a row once with the CPU lane at start-up, keeps it with the lane's timing in `MAYA_GLM_CPU_CAL` and starts from it instead - for CPUs far from 0.05 ms a row, such as AVX-only ones |
| `MAYA_GLM_PREFILL_CPU_GATE` | 2 | prompts: the CPU lane takes a share only when the start-up timing's PCIe copy of an expert is more than this many times its CPU time (`glm fast: ... an expert X ms on the CPU vs Y ms over PCIe`); the plan still balances both lanes per layer, so `0` lets it split whenever the CPU helps. One RTX 5070 12 GB (PCIe 4.0 x16) beside an EPYC 7302 (0.252 vs 0.357 ms, so the default gives the CPU nothing), Maya-S24: 2K / 8K-token prompts 309 / 323 -> 404 / 428 tokens/s at `0`, decode unchanged (16.6 / 17.1) |
| `MAYA_GLM_PREFILL_CPU_MIN_T` | `0` | prompts: minimum chunk token count `T` for the prompt CPU lane (`MAYA_GLM_PREFILL_CPU`) to take a share; `0` = no minimum (default). Useful when fast PCIe links outrun CPU offload on single-chunk prompts (e.g. `12000` keeps CPU offload off for <=7K prompts while keeping it active on 15K-20K pipelined chunks) |
| `MAYA_GLM_PRESTAGE_PROP` | `0` (off) | `1`: scale down the prompt prestage buffer proportionally on single-GPU runs with `cpu_lane` active when a chunk `T` is smaller than `min(S->T, 12288)` (down to a floor of 24), preventing oversized prestage bursts from idling the CPU lane on short chunks; can shift resident/CPU split and greedy tokens |
| `MAYA_GLM_PREFILL_CPU_BASE` | `2.0` | prompts: multiplier on `cpu_c_ms` for each expert's fixed startup cost when balancing the CPU lane against PCIe copies (for example `1.0` with `MAYA_GLM_PREFILL_CPU_ROW_MS=0.016` on EXL3 K4 Xeon w7-3465X; changing the balance can shift greedy tokens) |
| `MAYA_GLM_PRESTAGE` | 160 on one GPU (and multi-GPU GLM-DSA splits when `MAYA_GLM_PREFILL_STREAM` is on); 0 on multi-GPU GLM-5.3-Flash splits | prompts: experts copied to the GPU while a layer's attention runs (the PCIe link is idle then), into a buffer of this many experts borrowed temporarily from the expert pool's tail (trimmed automatically down to 16 or 0 if the pool cannot lend it) - the next layer's most routed RAM-tier ones; `0` = off. On multi-GPU GLM-5.3-Flash splits where a meaningful share of experts lives in RAM, an explicit small buffer (for example `32`) can make long cold prompts read faster while the experts kept in VRAM for decode stay as they are: a contributor's run on four 24 GB cards showed the gain growing with the prompt's length and decode unchanged. It borrows a few hundred MB a GPU during prompts. Where a split holds only about half of each layer's experts in VRAM, the full `160` pays at every prompt length: 2x Tesla P40 (Maya-S24, ~52% of the experts in VRAM, PCIe 3.0 x8, 250 W), `--bench` medians of 3 alternated runs each, prompts 2K 125 -> 165 and 8K 188 -> 213 tok/s, decode within 2% (64: less gain; 256: no more). It borrows ~1.1 GB a GPU during prompts, and the first answer after a prompt decodes a few percent slower while the pool refills. `MAYA_GLM_PRESTAGE_ADAPT=1` (experimental, not yet measured) learns each layer's count from how long its attention takes |
| `MAYA_GLM_DISK_READERS` | off (0) | prompts: this many reader threads read the disk-only experts, each with one expert in flight (its three parts read whole) and each handed on as soon as it and those before it landed, instead of one reader reading `MAYA_GLM_DISK_QD` at a time in small pieces and handing the batch on when all of it landed. An NVMe whose random reads want large requests gains most: a DRAM-less Kingston NV3 (74 GB of experts, a 3090 with 60 GB of RAM), `--bench` with `8`: a 2K prompt +50%, an 8K one +25%; same output (KL against the old reader 0.019, within its own run-to-run 0.018). An NVMe with its own DRAM can lose instead (a Samsung PM981a beside 2x V100: prompts 15% slower with `8`), so measure yours |
| `MAYA_GLM_PREFILL_TRACE` | off | `1`: per layer of every prompt chunk, the attention time and when the prestage copies, the copy lane and the CPU lane ended (debug) |
| `MAYA_GLM_PREFILL_STAGES` | on | prompts: where a chunk's wall went, one line a part a chunk - the copy lane's span (the copies, the ring waits for a group's staging slot the compute stream is still reading, the gaps inside a layer's groups, the windows between two layers' groups where a lane that is going to idle, idles: the mixer and the host's plan) with its lead and tail beside it (lead + lane + tail = the chunk's wall), the bytes and experts each lane moved (with the pcie GB/s over the copy time), and the layer lane's max/min; plus one line a prompt with what each part's chunks walled and what the hand-overs between them cost (`glm prefill: 6500 tokens in 4802 ms (0.74 ms/token, 1353 tok/s), 1 chunk of 6500 | CUDA0 4523 ms, ...`). The `copies` also carry the CPU lane's uploads (same stream). It costs nothing measurable: the syncs it adds wait on copies the compute stream has already waited on (the last MoE layer prestages no next one). `0` = off |
| `MAYA_GLM_PREFILL_KEEP` | 13 (route + spares + 2) | prompts: the slots a layer of the expert pool keeps while the pool lends the prompt path its tail, so the chunk's buffers are sized by `(slots a layer - this) x the part's stride sum`. Lowering it lends more and buys a bigger chunk (`--prefill`) at the resident cache's expense - the tail still serves decode between prompts, but a layer's permanent slots shrink by the same amount. The floor is route + spares (11 here): the pool's own sizing needs that much left (`need = route + spares + lent`), so a smaller number is clamped up, not obeyed. Measured on the Maya-L four-way split (a 9-MoE-layer 5060 part, 32 slots a layer, 110 MB a slot column): the chunk's borrow is 830 MB + 0.119 MB a token + 96 weight scratch + 134-149 staging, so 6500 tokens borrow 1863 MB of the 2097 MB it can lend (19 slots) and 8192 needs 2319 - measured: at 11 with `MAYA_GLM_RESERVE_MB=400` (35 slots) the bind reaches 8192 and no further (`--prefill 16384` halves once and prints `chunks of 8192`); 16384 needs 3292 MB, which a 5060 holding three dense layers does not have to lend |
| `MAYA_GLM_MMQ_RESERVE_MB` | off (0) | prompts: VRAM kept out of the expert pool for the prompt path's MMQ scratch (llama.cpp's stream-k fixup tiles), subtracted by both the pool's sizing (`fast_setup`) and the chunk this part is sized for (`prefill_setup`); 0 is right with the slab, which carries the scratch in the prompt path's own loan (16 MB, a bound), so a value above 0 only takes room from the experts |
| `MAYA_GLM_WARM_PROMPT` | off (0) | `--serve`: one synthetic prompt of this many tokens (at least 32) through the whole part chain before READY, so a session's first request does not pay what only a first prompt pays (issue #8: the first prompt of every session read 95-133 ms/token against 23-44 warm - every kernel's first launch, the prompt path's own allocations, the tiers' first reads). It costs about one chunk of the smallest part's size (a few seconds to ~15 s on a four-way split of a big model, beside the tiers' own warm-up at a start), the ids are spread over the vocabulary, and the state is zeroed right after (`glm fast: the prompt path is warm (64 tokens in ...)`), so no conversation sees it. `0` or unset = off |
| `MAYA_GLM_SGEMM_TF32` | `0` (off) | `1` (CUDA): run prefill `sgemm_bf16` fallback projections through TF32 tensor cores (`CUBLAS_COMPUTE_32F_FAST_TF32`); independent of `MAYA_GLM_PREFILL_BF16_TC` (can change greedy answers) |
| `MAYA_GLM_PREFILL_BF16_TC` | `0` (off) | `1` (CUDA): run prefill BF16 gates, mixer projections, and batched MLA `k_b`/`v_b` GEMMs on BF16/FP16 tensor cores (`CUDA_R_16BF` / `CUDA_R_16F` with `CUBLAS_COMPUTE_32F`) without full BF16->F32 weight widening (can change greedy answers) |
| `MAYA_GLM_KQ` | on | prompts' CPU experts: the multi-token AVX-512 Q3_K/Q2_K kernel (about 2x ggml's from 8 tokens an expert); `0` = ggml's dots only |
| `MAYA_GLM_CPU_MT` | on | CPU experts that several tokens share (a DFlash2 window's merged CPU pass, a prompt's CPU experts): each weight row decoded once for up to 8 tokens - IQ2_XXS/XS/S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K, on AVX2 or AVX-512 - with results bit-identical to ggml's one-pair dots (checked against them at the first use; a format that does not match keeps ggml's). Maya-L on a Xeon 6152, 40 threads, an expert shared by 2 / 4 / 8 tokens: 455 -> 333 / 889 -> 434 / 1794 -> 864 us. IQ2_XXS and IQ3_XXS rows build their signs in registers (one core, 2-8 tokens: 23-34% faster than the table lookups). One token: `MAYA_GLM_CPU_1T`; `0` = ggml's dots only |
| `MAYA_GLM_CPU_1T` | on | a decode step's CPU experts with IQ3_S or IQ3_XXS weights (Maya-L's gate/up), one token each: ggml-cpu's AVX2 dot with a cheaper decode - IQ3_XXS's signs built in registers, IQ3_S's grid indices in scalar registers - bit-identical to it (checked against it at the first use). Maya-L on a Xeon 6152, one expert's gate/up + down for one token, 1 / 12 / 40 threads: 3677 -> 3274 / 370 -> 333 / 250 -> 247 us - the fewer cores the CPU lane has, the more it gains. IQ2_XXS (Maya-S / Maya-S24's gate/up) on a CPU with AVX-512 VBMI and BMI2 (Zen 4 and later, Ice Lake and later): the grid as 2-bit codes in registers (every grid byte is 0x08 / 0x19 / 0x2b) and the signs built by pdep, bit-identical too - a Ryzen 7 9700X with an RTX 3090, Maya-S24, 8 threads: an expert 0.220 -> 0.175-0.196 ms, decode +6-8%. `0` = ggml's dot, `MAYA_NO_IQ512=1` = the AVX-2 tier only |
| `MAYA_IQ2XXS_1T` | off | `1`: a decode step's IQ2_XXS CPU experts (Maya-S's gate/up), one token each, on an AVX2 dot with ggml's lanes and float steps (bit-identical, checked at the first use) whose grid rows and sign vectors come from broadcast loads and blends instead of `set_epi64x` inserts. 1.05x ggml's on one Xeon E5-2690 v4 core, no faster in the 4-GPU decode with every core and SMT sibling busy - off by default |
| `MAYA_GLM_PREFILL_SUB` | NVIDIA: up to 4096; AMD: 256 | prompts: the sub-batch the attention layers, the dense FFN and the shared expert run in (16-8192). Unset on NVIDIA, the attention layers' and the dense FFN's is 256 doubled while it fits in memory the chunk's MoE buffers already take (fewer, larger GEMMs, each weight dequantized once a sub-batch) and the shared expert's stays 256; `256` = the old sub-batches |
| `MAYA_GLM_KV_INT8` | on (1) since v1.1.55 | (also `--kv int8` in the config's `"args"`; `0` or `--kv fp16`: FP16, the default before): the attention's latent cache in INT8 - 512 codes and one FP16 scale per 32 values, 544 bytes a token and layer instead of 1024. One V100, 128K context: state 1.78 -> 1.13 GB, 84 more expert slots; no measurable quality change (KL against FP16 within FP16's own run-to-run spread); prompts read within about 2% of FP16's speed (two V100s, 8K-32K) |
| `--kv-streaming on\|off`, `--kv-resident N` | on (the setup's configs), 32768 | KV streaming: the setup writes `"--kv-streaming", "on"` into every config's `"args"` - `off` there turns it off, `--kv-resident N` beside it sets the window (`MAYA_GLM_KV_RESIDENT` the same from the environment), and a setup again keeps what you set: each attention layer's latent cache lives in pinned RAM and N of its positions (at least 20480) in VRAM, so the VRAM the rest took holds experts. After the indexer picks a token's 2,048 positions, the blocks of 4 it names that are not in VRAM are copied in over PCIe (a clock sweep picks what leaves); prompts read a layer's whole cache from a staging copy, filled over PCIe while the layers before it compute (`MAYA_GLM_KV_PREFETCH=0`: on the compute stream, before the layer). A context of N positions or fewer is not streamed; with several conversations at once (`--parallel`) each keeps its own host copy. It pays off where the cache is large beside the cards: long contexts and several conversations on 1-3 GPUs (Maya-L with the DFlash2 drafter, an RTX 3090 and RTX 5060 Tis, 183 GB of RAM). At 512K on the 3090 the cache would take 6.4 GB of VRAM: with streaming 1,176 expert slots instead of 714, and prompts 4-9x faster (100K tokens 836 against 92 tok/s - without it the pool lends the prompt path only 768-token chunks), decode +5%. 1M on the 3090 starts only with streaming (a 900K-token prompt at 489 tok/s). Three GPUs at 1M decode 16% faster; two GPUs at 1M read prompts 26% faster with `--prefill 32768` (without streaming the split falls back to 16K chunks); four conversations at 128K (`--parallel 4`) on two GPUs decode 37% faster together. At 128K with one conversation it changes little (the 3090: expert slots 1,218 -> 1,302, decode within run-to-run noise; prompts as fast as before - 100K tokens 856 / 858 tok/s, without the prefetch 809). Decoding gives the same tokens as without it; a prompt's tokens can differ slightly, as with any change in which experts fit in VRAM |
| `MAYA_GLM_DSA_SCORE` | on | prompts: the sparse attention's indexer scores as a register-tiled FP32 GEMM (a 3090, 4096 tokens at position 10K: 78.8 -> 5.6 ms); `0` = the warp-per-pool kernel |
| `MAYA_GLM_DSA_ALL` | on | decode: while a context of at most the indexer's top-k positions (2048) leaves every pool in the selection, the sparse attention takes them all in position order without scoring them - the indexer's query GEMV, its scores and the selection left out (~40 us a DSA layer); every decode path the same, so the tokens match between them. `0` = scored and selected as at any length |
| `MAYA_GLM_MLA_MMA` | on (NVIDIA sm_80+) | decode: the sparse attention's latent scores and context on the tensor cores (FP16 parts with F32 sums, the products at F32's precision), a block running over up to 16 chunks of 32 cells; a verify window's tokens in a few launches. ~4x faster than the F32 chunks at 512-2048 cells (RTX 5060 Ti 49 -> 11 us a token and DSA layer at 512). `0` = the F32 chunks |
| `MAYA_GLM_MLA_V70` | on (NVIDIA sm_70 / sm_72) | decode on Volta (V100): the sparse attention on the tensor cores - the prompts' one-pass kernel (mma.m8n8k4, `MAYA_GLM_PREFILL_ATTN`) over one token's cells in splits of whole 32-cell tiles (about a block a multiprocessor), the splits' partials merged after. A V100: the attention 192 + 43 -> 49 + 6 us a layer; decode 3-7 % faster. FP16 query and weights with F32 sums, so not bit for bit the F32 kernel's (KL against it 0.009 at 8K, 0.013 at 24K). `0` = the F32 split kernel; `MAYA_GLM_MLA_V70_SPLITS` sets the splits a head group takes |
| `MAYA_GLM_INTEL_ATTN_XMX` | off | Intel Arc GPUs, prompts: the sparse attention's latent scores and context on the matrix units (FP16 query and weights with F32 sums), a work-group to 32 heads of a token walking its cells in steps of 32; 48 ns a cell (2048 tokens x 2048 cells: 191 ms), and on a 2K prompt in the engine 0.56 s in 22 launches against the F32 form's 2.29 s (`MAYA_GLM_INTEL_ATTN`). An Arc Pro B60, GLM Maya-XS, with oneMKL: one card on PCIe x8 reads a 2K prompt 139 -> 158 tok/s and an 8K prompt 243 -> 370; one on PCIe x4 73 -> 78 and 174 -> 229. FP16 operands, so not bit for bit the F32 form's: the context within a relative L2 of 2e-3 of it (1.3e-4 measured on a 2K prompt), the worst head within 2e-2. `check`: runs both and prints the two figures. `0` or unset = the F32 form |
| `MAYA_GLM_INTEL_COPY_RECORDS` | on | Intel Arc GPUs: a timed event recorded on the GLM prompt's copy stream (the chunk's stage marks, the prestage's start and end) does not stop the thread until the stream has reached it; a watcher notes the host's clock for each within a millisecond of the card passing it, so the stage line and the prestage controller read as before. Each stop drained the card, five times a layer. An Arc Pro B60, GLM Maya-XS, with oneMKL and the attention on the matrix units: one card on PCIe x8 reads a 2K prompt 158 -> 174 tok/s and an 8K prompt 370 -> 442; one on PCIe x4 78 -> 80 and 229 -> 280. `0`: the thread stops for every record, as on the other routes |
| `MAYA_GLM_INTEL_PLAIN_RAM` | on (Windows); on Linux only where the pages cannot be held | Intel Arc GPUs: the RAM tier in ordinary memory and the host fetching from it for the card (a queue copy takes its source from any memory), so that Windows' budget for the adapter's pinned memory does not size the tier. `0`: the engine's pinned tier. A copy out of ordinary memory goes through a holding buffer first, and the card's fetch is the slower for it: an Arc Pro B60, GLM Maya-XS, with oneMKL and the attention on the matrix units, one card on PCIe x8 reads a 2K prompt 177 -> 182 tok/s and an 8K prompt 443 -> 469, and decodes at 9.9 -> 11.0 tokens/s; one on PCIe x4 80 -> 78 and 280 -> 273, decoding 7.2 -> 7.3. So on Linux the tier is the pinned one wherever `MAYA_GLM_INTEL_HELD` can hold its pages, and this ordinary one everywhere else. `0` alone is not enough there: the runtime's pinned pages are the card's driver's to back up, and one start of five waited on them (a warm-up prompt of 2047 tokens 42.5 s against 11.8, a prompt of 8000 tokens 65.8 s against 17.0, then normal). `1`: the ordinary tier, whatever else is set |
| `MAYA_GLM_INTEL_HELD` | on (Linux, a pinned tier) | Intel Arc GPUs, Linux: the RAM tier's pinned memory is made of the pages of a memory file, held by the kernel's exporter (`/dev/udmabuf`) and imported by the runtime as host memory, then mapped over the runtime's mapping in huge pages: the card's driver cannot back those pages up, and the processor lane and the card's fetch kernel read one address. An Arc Pro B60, GLM Maya-XS, with oneMKL and the attention on the matrix units, against the runtime's own memory: five starts after prompts of 8000 tokens all as usual (every prompt in 17.7 s, the answers 9.8 to 10.7 tokens/s, no gap between two tokens past 174 ms; the runtime's own stalled one start of five for a minute and a half), and the experts warmed in 59 to 61 s against 79; the benches are `MAYA_GLM_INTEL_PLAIN_RAM`'s row. Needs the exporter open to the account (a desktop session has it by its seat; a service needs a group that owns the device, or a udev rule); where any of it is missing the allocation is the runtime's own, as before, and the engine says so once at its start. A held tier is pinned in pieces of at most 16 GiB (2 GiB under the card's largest allocation). `tests/sycl_held_memory.cpp`. `0`: the runtime's own memory |
| `MAYA_GLM_INTEL_WHOLE` | unset | Intel Arc GPUs, Linux, a held RAM tier: `1` holds the tier to the host's free blocks of 2 MiB less 2 GiB whatever the model, so that every piece is whole pages; unset, the tier is the whole of the blocks where the experts outside the VRAM pools fit in it with what the helper programs' cards hold free, at what the experts need where that lies between, and the budget where they fill it - what is taken past the blocks is small pages, the tail the kernel's compactor takes. A tier held to the blocks whatever the model costs the model whose experts do not all fit under it: GLM Maya-L on two B60s with two MI50 helpers, its budget of 45.88 GB held to 36.59, read 843 routed experts from the disk 4.3 to 6.8 times a token and decoded at 2.6 tokens/s against 8.4; sized by what it must hold (43.01 of 46.11 GB) it decodes at 8.6 with a tail of 255 extents. `MAYA_GLM_RAM_GB` sets the budget past the blocks, as on any other platform |
| `MAYA_GLM_INTEL_KERNEL_WAITS` | off | Intel Arc GPUs, a decoded token: the waits for the host's answers are the kernels' own again, as on CUDA. A kernel's poll of host memory goes to memory through the compiler's uncached read - a volatile read is answered from the card's cache: in `tests/sycl_host_doorbell.cpp` it saw the host's store in 0 to 19 runs of 20 where the uncached read saw it in 20 of 20, on two Arc Pro B60s - each wait is bounded in reads (2,000,000: about 3 s there, under the xe driver's 5 s, since a kernel's clock reads 0 on this route), and no gate stands in front of a wait kernel, so the launching thread runs ahead. The tier is then the engine's pinned one and the fetch is the fetch kernel's. An Arc Pro B60 on PCIe x8, GLM Maya-XS, the tier held, nine answers each way: 12.19 against 11.92 tokens/s, higher in six of the nine pairs; the benches 11.2 against 11.0 tokens/s, with a 2K prompt 172 against 182 tok/s and an 8K prompt 458 against 469; the card's stream time of a token 71 against 78 ms, of which 14 ms waiting for the host against 28. A thread's gates are what serialize the work of two cards, so the setting stays for that; on one card it is not the faster way. Not for the streamed fetch (`MAYA_GLM_STREAM_FETCH=1`) nor the batched rows' wait: their waits keep no bound in reads. `1`: on; `0` or unset: the host's gates, as before |
| `MAYA_GLM_INTEL_MV_Q4K` | off | Intel Arc GPUs, a decoded token: mv()'s one-column Q4_K product (the dense products of GLM Maya-XS: the attention's projections and output, the dense gate and up, the dense down) in the vector API (`sycl::ext::intel::esimd`) on the card's own byte product - a thread a row, its 32 lanes the warp's virtual lanes, the activation's rearrangements made by a small kernel ahead of each product; bit for bit mv()'s own kernel's. An Arc Pro B60 alone, launches back to back, rows x inputs in us, mv()'s -> this: 2048 x 4096 26.0 -> 14.9; 512 x 4096 7.7 -> 6.9; 1536 x 4096 23.1 -> 13.8; 16384 x 1536 71.5 -> 38.9; 4096 x 16384 182.5 -> 128.9; 4096 x 2048 25.9 -> 14.5. `1`: on; `0` or unset: mv()'s kernel. A batch with a job of several columns, or rows of an odd number of weight blocks, stays with mv()'s kernel. `tests/sycl_mv_q4k_parity.cpp` compares the two bit for bit. |
| `MAYA_GLM_INTEL_MV_Q6K` | off | Intel Arc GPUs, a decoded token: mv()'s one-column Q6_K product (the dense products of GLM Maya-M: the linear-attention projections and their output, the dense gate and up, the dense down, the head) in the vector API (`sycl::ext::intel::esimd`) on the card's own dp4a - a thread a row, its 32 lanes the warp's virtual lanes, the activation's rearrangement made by a small kernel in front, once for the jobs of a batch that read one input; bit for bit mv()'s own kernel's. An Arc Pro B60, the weights read from memory as a token reads them, rows x inputs in us, mv()'s -> this: 8192 x 4096 106.1 -> 83.6; 4096 x 8192 113.1 -> 92.4; 16384 x 1536 90.9 -> 65.7; 4096 x 16384 220.6 -> 174.9; 12288 x 4096 153.5 -> 116.0; 4096 x 12288 167.0 -> 130.3; 154880 x 4096 1844.6 -> 1262.7. Two B60s split by layers with an MI50 helper program a part and the helpers' prompt exchange on, one engine with the door off and on, GLM Maya-M: decode 18.9 -> 20.2 tokens/s (the medians of three answers: 18.6 to 19.0 against 20.2 to 20.6); 2K prompts 282 against 282 and 8K 331 against 331 tokens/s; the known-answer patterns 11 of 15 with it on, none lost. GLM Maya-L on the same engine: decode 8.6 -> 7.3 tokens/s (7.7 to 9.0 against 7.1 to 7.3), its prompts unchanged (2K 111 against 121, 8K 249 against 247), the door's launch counts the same as Maya-M's (18816 products and 10864 rearrangements in a start of 112 decoded tokens, MAYA_SYCL_PROF=1) - the loss not explained: leave it unset for Maya-L. `1`: on; `0` or unset: mv()'s kernel. A batch with a job of several columns, or rows of an odd number of weight blocks, or a job under 10 MB of weights (there the gain is the size of the rearrangement's launch: 2048 x 4096 33.0 -> 31.0, 512 x 4096 12.4 -> 18.0), stays with mv()'s kernel. `tests/sycl_mv_q6k_parity.cpp` compares the two bit for bit. |
| `MAYA_DS4_INTEL_MV_Q6K` | on | Intel Arc GPUs, a decoded token on DeepSeek at Maya-XS: iq::mv()'s one-column Q6_K product (the attention's `wq_a`, `wq_b`, the eight `wo_a` slices, `wo_b` and `wkv`, the indexer's `wq_b`) in the vector API (`sycl::ext::intel::esimd`) on the card's own dp4a - a thread a row, its 32 lanes the warp's virtual lanes; the weights are read where they lie, a block in one 256-byte frame, and the activation's quantized bytes and scales as they are (no rearrangement, no second launch); the jobs of a call in one launch, eight at most; bit for bit the launcher's own kernels', whichever of their forms ran (`tests/ds4_gguf_test.cu`, `test_mv_q6k_door`). An Arc Pro B60, back to back behind other work and the weights cold in memory, rows x inputs in us, the launcher's -> this: 32768 x 1280 240.3 -> 125.0; 5120 x 8192 156.2 -> 86.7; 1024 x 4096, eight jobs in one call 137.2 -> 103.3; 4096 x 1280 36.0 -> 17.4; 1280 x 5120 29.3 -> 15.6; 512 x 5120 15.2 -> 11.9. `0`: the launcher's own kernels |
| `MAYA_GLM_INTEL_HC_WIDE` | off | Intel Arc GPUs, a decoded token: hc()'s hyper-connections (the gates and the Sinkhorn, the mixed stream, its norm and its q8_1) in three wide launches instead of the kernel whose tail is one block's: the first launch is that kernel's own first part, the other two its tail spread over eight blocks and thirty-two, every sum the same bits. An Arc Pro B60, launches back to back, n_embd 4096: hc_kernel 36.4 us a launch, the three launches 12.7. Two B60s split by layers with an MI50 helper program a part, GLM Maya-XS, 13 layers on the x4 card first and the ring of 320: decode 21.2 -> 22.7 tokens/s, the prompts unchanged; with `MAYA_GLM_INTEL_MV_Q4K` on as well, 25.1. `1`: on; `0` or unset: hc_kernel. A width that is not a multiple of 256 up to 4096 stays with hc_kernel. `tests/sycl_hc_wide_parity.cpp` compares the two bit for bit. |
| `MAYA_GLM_INTEL_DEVICES` | off | Intel Arc GPUs: the cards offered to the engine, by the runtime's own index (`ONEAPI_DEVICE_SELECTOR`'s numbering), as CUDA devices 0, 1, .. - `<i>` or `<i>,<j>` - in the one context, each with its default stream and each thread's own current device (`cudaSetDevice`), so that the engine's layer split can be asked for on Intel; the engine's own lines say what it makes of them. Nothing set: the one GPU the runtime picks, as before. Where two cards cannot reach each other's memory (two Arc Pro B60s, one behind a PCIe switch and one on the processor's own port: the kernel's driver answers that they share no upstream bridge) a copy between them goes through pinned host memory, each leg on the stream of the card whose memory it moves and the calling thread waiting (64 MiB out of the card on PCIe x4: 2.1 GB/s, its link's rate), and a stream of one card never polls an event another recorded - the thread waits for it. `tests/sycl_two_devices.cpp` reads what crosses on a machine. The split itself is not measured on Intel yet: the setting is for the engine's own reports until it is. |
| `MAYA_GLM_MV_P100`, `MAYA_GLM_MV_P100_R` | on (compute capability 6.0 only) | decode on a Tesla P100 (GP100): the one-column Q6_K GEMVs - Maya-M's dense weights - read each row's blocks as aligned words handed to the lanes by warp shuffles, 2 rows a warp below 4096 rows in a launch, else 4, with the same sums bit for bit (four GP100 dies, Maya-M: decode +23%). `0` = the generic kernel; `MAYA_GLM_MV_P100_R` `2` or `4` forces the rows a warp |
| `MAYA_GLM_MTP_HEAD_SPLIT`, `MAYA_GLM_MTP_HEAD_SPLIT_CHECK` | off | the NextN DRAFTER's head sweep split onto the pick helper (`MAYA_GLM_HEAD_SPLIT`'s helper, required): the draft vocabulary's tail [c0, 98304) is a subset of the helper's hi half - nothing is uploaded - so the helper sweeps its ~21k rows (67 MB) on its own stream while the last part sweeps [0, c0) and its slice lands back in the same logits row; the one argmax over it is the unsplit sweep's pick BIT FOR BIT (the same weight rows, the same q8_1 bits, the same kernel; a tie across the boundary meets the one argmax's own rule). Peer copies between peered parts, a pinned hop otherwise - the chain never touches the host (the window pick's host join does not ride here). Measured beside the serving engine: the sweep 480 -> ~385 us a step (the split point is forced by which side holds which rows: 77440/20864, so the helper's 108 us hides fully under the last part's 377; the map's balanced-split hope of ~250 does not exist without moving rows), ~0.26 ms a round of 3 steps. Falls back to the unsplit sweep silently on any miss (no helper, a tail under c0, no staging). `MAYA_GLM_MTP_HEAD_SPLIT_CHECK=1` (debug, a stop a step): both paths a step, the picks compared and counted in the log. `glm_mv_nt_test --bench-draft` prints the sweep's shares |
| `MAYA_GLM_GU_STAGE` | on (compute capability 6.0 only) | decode on a Tesla P100 (GP100): the routed experts' gate/up kernel stages the layer's input in shared memory once a block (IQ2_S gate/up, 8 experts on a GP100 die: 274 -> 256 us), the same sums; `0` = it reads the input from global memory |
| `MAYA_GLM_PREFILL_ATTN` | tensor cores | prompts' sparse attention kernel: on Ampere and newer an mma.sync kernel with 32 heads a block (a 3090, 26.6K-token prompt: 832 -> 966 tok/s), or `mma64` (opt-in on sm_80+: 64 heads a block with 16-cell register prefetch in 94 KB dynamic shared memory); on Volta a one-pass kernel on mma.m8n8k4 (a V100, 27K-token prompt: 840 -> 917 tok/s), `tc2` = Volta's previous two-pass kernel; `wmma` = the 91 KB shared-memory kernel, `tcreg` = the register kernel Turing runs, `f32` = the FP32 kernel. AMD CDNA3/4 (gfx942 / gfx950): the FP32 kernel by default; `mfma` opts into a matrix-core (MFMA) kernel, the wave64 twin of `wmma2` (its contributor measured prompts about +28% at 25K tokens on an MI350P; FP16 products with F32 sums, so not bit for bit the FP32 kernel's; untested on gfx942 and not run by the maintainers, so off by default). AMD RDNA: `wmma2`, the default on gfx12 (R9700 / RX 9070: prompts +8-10%) and Strix Halo (gfx1151: prompts +4%), or `f16q`, the default on the other gfx11. `MAYA_GLM_PREFILL_ATTN_CHECK=1` compares the chosen kernel with the FP32 one (debug) |
| `MAYA_GLM_EXL3_MMA_ROWS` | 64 | EXL3 packs' prompts: an expert routed at most this many of a chunk's tokens runs in tensor-core kernels that decode its trellis as they go (RTX 30 and newer; V100, T4 and RTX 20 through `MAYA_EXL3_WMMA`); a busier one is decoded to FP16 once and multiplied by cuBLAS. `0` = cuBLAS for every expert |
| `MAYA_EXL3_WMMA` | on (NVIDIA sm_7x: V100, T4, RTX 20) | EXL3 packs' prompts on GPUs before the RTX 30: the light experts (`MAYA_GLM_EXL3_MMA_ROWS`) on the tensor cores - the matrix-core prompt kernel (as on RDNA 3) on wmma's 16x16x16 FP16 product with F32 sums, each weight tile decoded once for 16 rows. Before, every expert was decoded to FP16 for cuBLAS, however few its rows. A V100, EXL3-2.05bpw: prompt 2K / 8K / 27K +12 / +9 / +3 %, KL against BF16 unchanged (0.252 / 0.253). `0` = cuBLAS for every expert, as before |
| `MAYA_GLM_EXL3_MMA_ROWS_SHORT` | unset (off) | `<rows>[,<max chunk tokens>]`: in a prompt chunk of up to `<max chunk tokens>` (4096) an EXL3 expert routed up to `<rows>` of the chunk's tokens goes through the tensor-core kernels instead of being reconstructed to FP16 for cuBLAS; longer chunks keep `MAYA_GLM_EXL3_MMA_ROWS`. In a short chunk (a short read, or a read cut into short chunks) the experts have tens to a few hundred rows each and the FP16 reconstruction, a fixed cost per expert and chunk, is most of the chunk's expert time; in a long chunk the FP16 product is cheaper. `192` is a good start. Not bit-exact: the two paths add in another order, so greedy answers can differ from the setting off. Prompts only; decode is unchanged |
| `MAYA_GLM_EXL3_DECODE` | by GPU | EXL3 packs' decode kernels: RTX 30 and newer decode each tile on the tensor cores (`new`); NVIDIA GPUs before them (V100, T4, RTX 20) keep v1.1.8's kernels (`legacy`), which decode about 10% faster there than the new ones on the CUDA cores, with v1.1.8's output. `legacy` or `new` picks one on any GPU (A/B); prompts take the same path either way. `legacy-f32` (opt-in, for Pascal: GTX 10, P4000, P40) runs v1.1.8's kernels with the weights decoded in FP32 instead of FP16, which Pascal runs at 1/64 of its FP32 rate; the output bits are the same (every trellis state of every codebook checked). A P4000, 6 routed experts at 4096 -> 2048 -> 4096: 3.85 -> 0.69 ms at EXL3 1-bit mul1, 3.91 -> 0.76 ms at 1.5-bit, 3.9 -> 1.0-1.1 ms with the 3inst / mcg codebooks. Its kernels are built for Pascal (sm_6x) only: V100, T4, RTX 20 and newer run `legacy` under it, the same bits (an `exl3: CUDA<n> decodes with v1.1.8's kernels (legacy-f32 is built for sm_6x only; the same bits)` line). `MAYA_GLM_EXL3_DECODE<n>` (`n` the GPU's CUDA index as the engine sees it, as `MAYA_GLM_CPU_LANE<n>`) picks for that GPU alone, over `MAYA_GLM_EXL3_DECODE`: `MAYA_GLM_EXL3_DECODE2=legacy-f32` puts a Pascal card on legacy-f32 while the others keep their default. With neither set, an EXL3 expert helper on Pascal (`MAYA_GLM_HELPER_EXL3`) takes `legacy-f32`; every other GPU is chosen as before |
| `MAYA_EXL3_GU_SPLIT` | on | EXL3 packs' decode on the `legacy` kernels (V100, T4, RTX 20): a routed expert's gate and up in blocks of their own, the second of a pair taking both through the swiglu - instead of one block per expert and 128 outputs through both in turn (a token's experts gave a V100's 80 multiprocessors ~80 blocks). The same bits. A V100, EXL3-2.05bpw: the kernel 180 -> 124 us, decode 1.2-2.8 % faster. `0` = one block for both (A/B) |
| `MAYA_EXL3_WIN_TOK` | off | `1`: on CUDA, EXL3 verify-window expert kernels (`RunWin` / `RunWinDown`) specialize tile count to `2` when `T <= 2` and `4` when `T <= 4` (matching HIP's `win_tok`) instead of always launching `Tokens=8`; same per-token MMA arithmetic and reduction order. |
| `MAYA_GLM_EXL3_ROT` | 1 | EXL3 packs' prompts, an expert through cuBLAS (A/B): its rows take the input and output rotations and its weight is only decoded to FP16 (`x W = H(H(x * suh) W') * svh`, as in decode); `0` = the weight rotated and scaled to FP16 instead (two 128-point transforms of every weight: an 8K prompt on 9 GPUs 5-7% slower) |
| `MAYA_GLM_MMQ_GLU` | on (NVIDIA, RTX 20 and newer) | prompts: the experts' SwiGLU applied in the MMQ gate/up product's write-back (`third_party/ggml/mmq-fused-swiglu.patch` on the pinned MMQ): it writes a chunk's T x n_ff values instead of T x 2 n_ff that a separate kernel reads back - the same values bit for bit where the plain product sums each output in one block, as at a chunk's size (`glm_mmq_glu_test`). Maya-L's shape, one layer of an 8K chunk: RTX 5060 Ti 43.5 -> 36.0 ms, RTX 3090 26.3 -> 25.4 ms; an RTX 3090 alone reads prompts as fast as before (they wait on the CPU and PCIe there). `0` = the separate kernel. A ggml checkout the patch does not apply to (`-DMAYA_GGML_DIR`) builds without it |
| `MAYA_GLM_DROP_CACHE` | on with 2+ NUMA nodes | before the RAM tier is pinned, the model files' clean page cache is dropped (the engine reads experts with O_DIRECT): a cached GGUF filling one node made the interleaved tier land 78% on the other, and the CPU lane read one socket's memory; `0` = keep it |
| `MAYA_GLM_PROFILE_WEIGHT` | 1 | with `MAYA_GLM_USAGE`: the weight of the pack's routing profile (`expert_counts.txt`) against your usage file in the start-up order of the expert tiers; `0` = your usage only |
| `MAYA_GLM_LOOP_THINK`, `MAYA_GLM_LOOP_ANSWER` | 256, 1024 | the loop guard: when the last this-many generated tokens are one pattern of at most 32 tokens repeated exactly (a quantized model can fall into `0 0 0 ...` until `max_tokens`), thinking is closed at once, and in the answer the model's current tool-call argument (or else the turn) is closed so an agent goes on; a second loop in the same answer ends it. `0` = off |
| `MAYA_GLM_WIN_PIPE` | three GPUs or more | DFlash2 on a split: `1` = the pipelined verify window (the GPUs on consecutive tokens at once), `0` = the batched one (the whole window a GPU at a time). Two GPUs take the batched one, three or more the pipelined one |
| `MAYA_GLM_WIN_THREADS`, `MAYA_GLM_WIN_SKIP` | on | the pipelined window (A/B): `0` = one host thread issuing every GPU's work (nine GPUs: 3-5 ms a token, longer than any GPU's share) / the tokens after a wrong draft run their work anyway |
| `MAYA_GLM_KDA_BAK_PARALLEL` | off | a window round's recurrent-state backup (34 layers' S + conv history, ~150 MB, taken before the round's first in-place KDA write so a rejected round can replay onto it) on a side stream ordered after everything the compute stream has queued and joined back before the round's kernels - it overlaps the previous round's late tokens instead of serializing at the round head (A/B). The states the backup sees, and every reader after it, are exactly the on-stream copy's; `0` or unset: the copy on the compute stream, as before |
| `MAYA_GLM_WIN_PROV` | on | the pipelined window (A/B): the routes of its tokens after the first leave no trace in the expert tiers until the window is committed (a cancelled token's spare claims undone, a kept one's counts added then), so whether a token past a wrong draft ran or skipped never changes the expert placement - the same answers from start to start on a split. `0` = their tier moves count at once, as before |
| `MAYA_GLM_HEAD_SPLIT`, `MAYA_GLM_HEAD_SPLIT_CHECK` | on (EXL3 packs with DFlash2 on 3+ GPUs), off | the pipelined window's pick reads the output head's first half of the vocabulary on the last GPU and the second half on a helper GPU (the one of the fewest layers between the first and the last, which keeps its own copy: ~240 MB of its expert pool) at once, then joins them - the whole row's pick; `MAYA_GLM_HEAD_SPLIT=0` = the whole head on the last GPU. A native (GGUF/i-quant) head splits the same way (its whole quantized vocab rows, the helper's copy straight out of the shard) but only with `MAYA_GLM_HEAD_SPLIT` set - EXL3's default-on stays EXL3's. `MAYA_GLM_HEAD_SPLIT_CHECK=1` (debug, slower, greedy): the whole row as well, the picks compared - the count of picks and of differing ones in the engine log at exit |
| `MAYA_GLM_DUMP_LOGITS` | unset | (a test) `<file>`: the fast path appends every logit row a token is picked from - the sampled picks and the greedy argmax sites, in call order - to the file: int32 `n_vocab`, int32 0, then the rows as float32. For comparing two builds bit for bit, as `maya-ds4`'s `--dump-logits`. The rows are read back before each pick, so it is slow; with a split head set `MAYA_GLM_HEAD_SPLIT=0` so that every row passes one place |
| `MAYA_GLM_DFLASH_HEAD_SPLIT` | on (with the head split) | a DFlash2 draft's head reads the same halves at once - the vocabulary's first half on the last GPU, the second on the helper, each taking its own slices' top-k candidates (the helper idles while the drafter runs); ~0.5 ms off each round's drafting. `0` = the whole head on the last GPU |
| `MAYA_GLM_DFLASH_AHEAD` | on (pipelined window) | the next round's context injection and draft are queued from a thread of their own as soon as the round's last pick is in, beside the commit and the next anchor's begin (their ~1.3 ms of launches were behind those, the drafter's GPU idle meanwhile). `0` = at the top of the next round |
| `MAYA_GLM_DFLASH_INJ_OVERLAP` | on | the drafter's context injection (the kept positions' K / V into its ring, ~0.5 ms on an RTX 5060 Ti) on a stream of its own beside the next draft: the draft's first layer runs meanwhile, each layer's attention waiting only for that layer's rows. `0` = before the draft, on its stream |
| `MAYA_GLM_WIN_COMMIT_WAIT` | off | `1` = a pipelined window's commit waits until every GPU's restore and replay is queued before the next anchor is begun (by default each GPU's next begin queues behind its own commit, and the state is waited for before anything else reads it) |
| `MAYA_GLM_WIN_REPLAY` | on | a DFlash window's commit replays the kept tokens onto the recurrent states' backup through all of a GPU's KDA layers at once (two launches a token), then copies the backup to the live states - and the next pipelined window skips its backup. `0` = the live states restored, then replayed layer by layer |
| `MAYA_GLM_WIN_KDA_FUSED` | off | `1` = verify windows (`n_tok = 2..8`, `head_dim = 128`, `d_conv <= 5`) run fused multi-token KDA prep and register-resident recurrence (`kda_win`: loads/stores the recurrent `S` state once per window instead of per token) |
| `MAYA_GLM_WIN_LANES`, `MAYA_GLM_WIN_CPU`, `MAYA_GLM_WIN_STAGGER`, `MAYA_GLM_WIN_ALLCPU` | 2, on, on, on | the batched window (one GPU, or two): its CPU lane on two pools - one GPU: a second pool on the other NUMA node (`2`: both unpinned, `1`: pinned to a node each, `0`: one pool); two GPUs: each GPU's window layer also on the other GPU's pool - with each layer's distinct experts read once and split between the two (`MAYA_GLM_WIN_CPU=0`: a token a pool); the window's tokens in two groups whose layer halves interleave, so the CPU answers one group while the GPU runs the other's attention (`MAYA_GLM_WIN_STAGGER=1`, the default except on a Tesla V100. `0`: all of them a layer at a time - one pass - which reads each dense weight once a layer instead of twice; with every expert in VRAM, or in VRAM and on a linked helper GPU, the answers are the same as with `1`, with experts in the RAM tier or on disk they can differ from `1`'s, so it is your choice there. `auto`, the default on a Tesla V100: while every expert is in VRAM or on the linked helper GPU, the first 12 windows of each kind are timed and the faster one stays - one pass decodes faster next to a helper GPU; in any window where an expert is in the RAM tier or on disk nothing is timed and the two groups run, exactly as with `1`. So `auto` gives the answers of `1` on every machine, and the timing never changes an answer); and every RAM-tier expert of a window to the CPU (`MAYA_GLM_WIN_ALLCPU=0`: the calibrated CPU / PCIe plan). One single token keeps one pool |
| `MAYA_GLM_CPU_PIN_1S` | off | Linux 1-socket hosts (`n_parts == 1`): `1` = pins the CPU lane worker pool 1-to-1 onto physical cores first followed by SMT siblings to avoid worker migration across scheduling domains |
| `MAYA_GLM_X3_OVERSUB` | 0 | `1..4`: oversubscription factor for column-run partitioning and pre-prep job ordering in `x3_jobs` when batch worker count leaves columns under-split (`0` = default integer floor division) |
| `MAYA_GLM_WIN_CPU_MERGE` | off | `1` = on single-socket hosts with DFlash2 (no `win_lane[0..1]`), allocates `cpu_win` and routes verify-window CPU experts through `win_cpu_merged` on `F->cpu_pool` so shared experts across the window's tokens are read from RAM once instead of once per token (exact same per-expert CPU math) |
| `MAYA_GLM_WIN_ALLCPU_MAX_T` | 0 (off) | `<T>`: sends every RAM-tier expert to the CPU for verify windows with at most `T` tokens even when `MAYA_GLM_WIN_ALLCPU=0` (keeps `MAYA_GLM_PCIE_SHARE` for larger windows; `0` = off; when enabled with `> 0`, changes the CPU/PCIe split for windows `<= T`, which can shift floating-point tie-breaks) |
| `MAYA_GLM_WIN_STAGGER_MIN_T` | 2 | minimum verify-window token count `T` required to run the two-group interleaved stagger (`MAYA_GLM_WIN_STAGGER`; values below `2` are clamped to `2`) |
| `MAYA_GLM_WIN_BATCH` | NVIDIA: on, AMD: off | the batched window's routed experts: each distinct expert once for all of the window's tokens (`1`), or each token's experts on the token path's kernels (`0`; AMD's default - its token-path expert kernels are tuned for the Ryzen AI Max APUs, and the window's tokens then also run a layer at a time). The same tokens either way |
| `MAYA_GLM_WIN_SCRATCH_16` | off | `1` = expands the verify-window GPU expert scratch pool from 8 to 16 slots (8 per staggered group instead of 4) so unpromoted misses in larger windows overwrite fewer earlier fetched slots; takes 8 more expert scratch slots from the GPU expert pool and can change VRAM placement and answers |
| `MAYA_GLM_WIN_FETCH_BATCH` | off | verified `--glm-ram-resident` verify windows (warm check passed): `1` routes all tokens in the window first and copies all missing experts in one `moe_fetch_win` launch instead of per-token `moe_wait` + `moe_fetch`. Can change VRAM spare/scratch placement and floating-point tie-breaks |
| `MAYA_GLM_WIN_FETCH_OVERLAP`, `MAYA_GLM_WIN_FETCH_SMS` | off, 24 | EXL3 verified `--glm-ram-resident` verify windows (`part == 0`, implies `MAYA_GLM_WIN_FETCH_BATCH`): `1` splits `exl3::win_experts` into two passes so already-resident VRAM experts run on the main stream while `moe_fetch_win` pulls fetched experts concurrently on a priority side stream capped at `MAYA_GLM_WIN_FETCH_SMS` blocks (`0` = all SMs). Can change expert placement and answers via `FETCH_BATCH` |
| `MAYA_GLM_WIN_FUSE_COMBINE` | on | fused EXL3 `win_cpu_merged` windows (`own` lane, >=2 tokens): appends the per-token weighted combine and sequence publish as tail jobs inside `x3_jobs_tail` using cache-line-padded per-token completion counters instead of running a separate post-barrier combine loop; `0` = separate combine loop after `x3_jobs` |
| `MAYA_GLM_MV_BF16_W1` | on | CUDA small-row BF16 projections (`n_in % 8 == 0`, total rows below one row per SM): selects 1-row-per-block BF16 GEMV kernels (1 warp/row for single-column, 2 columns/warp for multi-column); `0` = default BF16 GEMV |
| `MAYA_GLM_FETCH_SMS` | 0 (all SMs) | non-zero: caps `moe_fetch` CUDA block count to reduce L2/DRAM pressure while host-to-device PCIe expert copies run (`0` = one block per SM) |
| `MAYA_GLM_WIN_DSA_PREP_BATCH` | on | non-streamed batched DSA verify windows (`T > 1`, `idx_key <= 128`, `kpool <= 16`): batches per-token `dsa_prep` work across the window into one `dsa_prep_win` launch; `0` = per-token `dsa_prep` launches |
| `MAYA_GLM_MV_EXACT_COLS`, `MAYA_GLM_WIN_HC_ROWS` | NVIDIA compute capability 7.0 (Tesla V100): on; other NVIDIA cards: off; AMD: not available | a window of 3 or 5 tokens: its dense GEMVs on kernels compiled for exactly that many columns (no padding column computed; bit for bit the same sums), and a window's hyper-connections in one launch for all its tokens instead of one a token (each token's arithmetic unchanged; only when the window runs in one pass - the two staggered groups keep one launch a token). `1` turns either on on any NVIDIA card (not measured there), `0` off |
| `MAYA_GLM_WIN_MULTI` | on | with `MAYA_GLM_WIN_BATCH` off (AMD): the window's tokens' routed experts in one launch for all of them (each token's arithmetic as on its own; an expert two tokens route is read from memory once - a Radeon 8065S's answers +10%); `0` = one token after another. The same tokens either way |
| `MAYA_EXL3_MV12_OPT` | on for CUDA `sm_120`+ (RTX 50 series), off below | EXL3 K2=12 (`6 bpw`, `cb=2`) `mv_kernel`: rolling slice prefetch and higher occupancy (`mv_kernel_k12_v2`, up to 16 or 32 activations per unit when scratch permits; preserves exact slice/split reduction order). `1` = on for every `sm_80+` card, `0` = generic `mv_kernel<12, 2>` everywhere |
| `MAYA_EXL3_K6_KCOOP` | off | CUDA `sm_80+` `K2=6` (3 bpw) EXL3 MoE decode: `1` (or `2` for split-K=2) enables 4-warp K-cooperative kernels with pre-rotated down input and zero-atomic epilogue/combine (~1 ULP 4-warp reduction-order diff vs single-warp `win`; `rel 4.05e-05` vs CPU ref) |
| `MAYA_EXL3_MV8_ZB` | off | CUDA `sm_80+` `K2=8` (4 bpw) single-activation EXL3 GEMV: `1` enables separate `mv_reduce_kernel` reduction with zero per-block `__threadfence`/atomics (bit-exact) |
| `MAYA_EXL3_TC_COMPACT` | on | CUDA `sm_80+` EXL3 MoE prefill when `SetArgs::h_bounds` is provided: `0` disables compact `TileRing` tile worklist |
| `MAYA_EXL3_TC_F16_ACC` | off | CUDA `sm_80+` compact EXL3 TC MoE prefill: `1` uses FP16 tensor-core accumulation (`mma.sync.m16n8k16.f16`; can change last bits) |
| `MAYA_EXL3_TC_GU_MAX_BM`, `MAYA_EXL3_TC_DOWN_MAX_BM`, `MAYA_EXL3_TC_BM` | 32, 128, auto | CUDA `sm_80+` compact EXL3 TC prefill M-tile ceiling overrides (`16`/`32`/`64`/`96`/`128`) |
| `MAYA_EXL3_TC_GU_BM64_F16` | on | CUDA `sm_80+` compact EXL3 TC gate+up with `MAYA_EXL3_TC_F16_ACC=1`: `0` keeps FP32 accumulation at `BM=64` |
| `MAYA_EXL3_GU_X16` | on | CUDA `sm_80+` compact EXL3 TC gate+up when `SetArgs::x16` is provided: `0` gathers from FP32 `x` instead of FP16 `x16` |
| `MAYA_GLM_GU22_TUNED` | off | AMD RDNA3 / Strix Halo (gfx1100, gfx1151), 4096 x 2048 experts: `1` = IQ2_S gate/up (Maya-M's) on the tuned expert kernel IQ2_XXS already uses (packed sign expansion, grid in LDS), on the token path and the window's multi-token launch, for the GPUs' own experts and an expert helper's alike. The expert bench (`hip_expert_kernel_bench --sweep --exact --fixture 22,18`) found it bit-identical to the original kernel on both and 1.34-1.43x faster on an RX 7900 XTX (device memory), 1.12x on the Radeon 8060S reading pinned host memory, at 4-8 experts a call; opt-in until measured end to end. Either way the engine logs once per GPU and call path which kernel IQ2_S gate/up ran (`glm experts: CUDA<n> IQ2_S gate/up on the tuned RDNA / original kernel (token path / multi-token launch)`) |
| `MAYA_GLM_DSA_SCORE2` | off (the original kernel) | GLM decode's tokens (the single-token path and a window's tokens), the sparse-attention indexer's scores over the visible pools (32 heads x 128 only): a take-two kernel by its label `[r\|s][l\|x][1\|2]b[2\|4\|8\|16]` - the query in registers or LDS, the warp reduction across the lanes (`l`: the RDNA3 DPP butterfly, the same additions in the same order) or through the shuffles, one or two pools a warp at a time, 2 to 16 blocks a multiprocessor (e.g. `rl2b4`). Each pool's arithmetic is the original's, so the scores and the selection are bit for bit the same (`glm_attn_bench --sweep` checks all 32 labels on synthetic inputs); it changes only how the work is laid out (the original refills 16 KB of query into LDS for every 8 pools). A value that is no label stops the process. The engine logs once per GPU which ran (`glm dsa scores: CUDA<n> on the original kernels / on the take-two kernels <label>`) |
| `MAYA_GLM_DSA_SELECT_MB` | off | the indexer's SELECTION (13.8% of a deep decode's GPU time: `dsa_select_kernel`'s radix select from ONE block, its 5-6 passes over the whole score row at single-SM latency) over 32 resident blocks in one launch - a phase a radix pass, separated by generation barriers (bounded spin: a grid that cannot all be resident gives up and each block runs the whole one-block select itself, so it can never hang). The cells are the one-block kernel's BIT FOR BIT (`glm_rows_attn_test --select-mb`: a tie-heavy shapes sweep at 1k..62k pools, ties and +-0.0 at the cut). Measured beside a serving engine: 62k pools 172 -> 45 us a launch (the arm's own floor there is the co-tenant; the saving is ~127 us). Below 4096 pools, a top above 1024 or a grid that cannot all be resident: the one block, as before; the rows path stays one block a row. `--select-bench`: the two arms' times |
| `MAYA_GLM_DSA_SCORE_TC` | off | the DECODE's indexer scores (the single token, each verify-window row, each rows-path row: 27.7% of a deep decode's GPU time at 126K, `dsa_score_kernel` re-staging 16 KB of query per 8 pools) through the prompt path's FP16 tensor-core scorer (`dsa_score_tc_kernel`, taken with one token: 64 pools a block against the whole 32 x 128 query, the pooled keys read once). Volta sm_70+; any miss falls back to the FP32 kernels. The FP16 operands round, so near-tied pools may flip in the select - `glm_rows_attn_test --score-tc` holds the scores within rel L2 3e-3 of the F32 ones (worst measured 7.7e-4). `MAYA_GLM_DSA_SCORE` picks the scorer's kernel as on the prompt path |
| `MAYA_GLM_DSA_INDEXER` | 1 on sm_80+ (per card) | GLM decode (one token, or a DFlash / MTP window's tokens): the DSA indexer's scores and top pools in one call over all the card's SMs (`src/kernels/cuda/glm_dsa_indexer.cuh`), the same cells as `dsa_score` + `dsa_select`; past 12,288 pools (~49K tokens) it bounds the scores on the FP16 tensor cores and rescores only the pools that can still be chosen. Decode slows far less with depth. `0` = the pair. CUDA only; several conversations at once, and a mixed rig's older cards, keep the pair. |
| `MAYA_GLM_MLA_ATTN2` | off (the original kernels) | GLM decode's token path (a prompt's windows keep the original kernels), MLA's split attention over the selected latents (on AMD, and anywhere the tensor-core attention does not run): a take-two kernel by its label `h<16\|32\|64>[l\|x][v\|e][c\|o]` - heads a block (16 stages every 32-cell chunk four times over 64 heads, 64 once), the warp reductions across the lanes or through the shuffles, the chunk's FP16 latent rows staged 16 bytes a lane or an element at a time, the merge taking each chunk's exp factor once a block (`c`) or the original merge (e.g. `h64lvc`). Every head's arithmetic, the chunking and the merge order are the original's, so the context is bit for bit the same (`glm_attn_bench --sweep` checks all 24 labels on synthetic inputs, FP16 latents). A value that is no label stops the process. The engine logs once per GPU which ran (`glm mla split attention: CUDA<n> on the original kernels / on the take-two kernels <label>`) |
| `MAYA_GLM_WIN_X3`, `MAYA_GLM_WIN_X3_POOLS` | on, 2 | EXL3 packs, the batched window (A/B): `MAYA_GLM_WIN_X3=0` = each token's routed experts on the GPU one token after another instead of each distinct expert once for all its tokens (the same bits either way); `MAYA_GLM_WIN_X3_POOLS=1` = a merged window layer's CPU experts on the first pool alone instead of split over both (with one GPU both unpinned pools share the same cores; EXL3-4.05bpw with DFlash2 on one RTX 3090: the same speed either way) |
| `MAYA_GLM_DFLASH_STATS`, `MAYA_GLM_DFLASH_PROF` | off | DFlash2: a line a round to that file (drafts checked and kept, the draft's and the window's ms, the round's CPU-lane experts and VRAM misses, the drafts' confidences) / `1` = each request's round timing in the engine log |
| `MAYA_GLM_DFLASH_TL` | off | DFlash2's pipelined window: a line a round to that file - ms from the round's first token's start: the drafts ready and pushed, the host's begin steps, each pick as it comes out of the last GPU, then a `c` line with the commit done |
| `MAYA_GLM_DFLASH_PRIO` | on | the drafter's stream at the device's highest priority, so a draft is not held behind the last GPU's queued work (9 GPUs, EXL3-4.05bpw: a draft 6.4 -> 5.7 ms); `0` = the default priority |
| `MAYA_GLM_DFLASH_FUSED` | on | fuses DFlash2 RMSNorm+Q8_1, Q/K head norm+RoPE, V transpose+KV inject, and attention split reduction into fewer kernel launches; `0` = separate launches |
| `MAYA_GLM_DFLASH_GRAPH` | on | CUDA only: captures DFlash2 `draft_start` into a three-part CUDA graph (prefix, per-layer attention/FFN, and tail) keyed by draft length, head type, and MMA selection; `0` = stream-launch capture off |
| `MAYA_GLM_DFLASH_GPU_STAGE` | off | `1`: allocates DFlash2's trunk-feature staging ring (`m.stage`, ~167 MB for 2,048 positions) in GPU VRAM with `cudaMemcpyDeviceToDevice` instead of pinned host RAM (`cudaMemcpyDeviceToHost` / `cudaMemcpyHostToDevice`), eliminating host round-trips on single-GPU setups (`spec=1` / no-draft rounds recover plain decode rate). |
| `MAYA_GLM_TIMING`, `MAYA_GLM_POOL_STATS` | off | `1` = timing and cache statistics in the engine log |
| `MAYA_GLM_ROUTE_LOG` | off | `<prefix>`: every decode route as a line in `<prefix>.<GPU>` - the layer, its experts, which were fetched, missed or computed on the CPU, then after a `\|` the 16 near misses (the next ranks by the same score) - for cache studies: `tools/glm_tier_replay.py` replays a log through a model of the VRAM tier's rules and alternatives |
| `MAYA_GLM_SCORE_PREFILL` | off | with `MAYA_GLM_SCORE=<c>` (score `--tokens` after the first c): `1` reads those c tokens through the prompt path instead of one by one, so a long context is scored in minutes (debug: comparing KV-cache formats at long context) |
| `MAYA_GLM_MULTI_BENCH` | off | `<n>,<prompt>,<tokens>` (with `MAYA_GLM_SEQS` >= n, `--glm-pack`, no `--serve`): n prompts, then that many greedy tokens each - sequence 0 alone through the token path, then all n through the pipelined decode; positive `MAYA_GLM_SPLIT_ROWS` groups up to k sequences per part and reports `split-rows`; prints both rates and how many of sequence 0's tokens agree (all of them with `MAYA_GLM_CPU_LANE=0`). `MAYA_GLM_MULTI_DUMP=<file>` also writes every sequence's tokens there, a line each (then the lone run's), to compare two builds or settings token for token |
| `MAYA_GLM_MULTI_HOST_SNAP` | `0` (off) | `1`: allocate per-sequence preemption snapshots (`snap_` and `snap_pool_`) in host pinned RAM (`cudaHostAllocDefault` with `cudaMemcpyDefault`) instead of device VRAM under `--parallel N`, reclaiming VRAM for additional expert slots (uses PCIe during context swaps instead of device-to-device copies) |
| `MAYA_GLM_THINK_RESERVE` | 1024 | the server: the token reserve for the final answer when a request's output limit is tiny. The config's `"thinking_budget"` (32768) is lowered by a request's `max_tokens` (or the context left) only when that limit is 1024 tokens or fewer (a side request such as a title): then a quarter is kept for the answer, with this preferred floor, capped at half the limit so reasoning still has room; the forced `</think>` token also counts toward the limit. A larger `max_tokens` is the cap on the whole output and leaves the thinking budget as it is (a chat client's 4096 no longer closes the thinking at ~3K tokens; a thinking that reaches the limit ends with `finish_reason` "length"); the reserve can also be supplied as `MAYA_GLM_THINK_RESERVE` in the run config's `env` |
| `MAYA_GLM_ANSWER_RESERVE` | off | opt-in (`1`/`true`/`on`/`yes`) for the server (also accepted in the run config's `env`): preserves adaptive answer capacity when a request sets a constrained `max_tokens` above `1024` (e.g., `1536`, `2048`, `4096`, `8192`). Sets a nominal reserve of `min(max(max_tokens * 2 // 5, 512), 2048)` tokens for the soft-close target (`THINK_GRACE` may consume up to half of that reserve, capped at `512` tokens, before the hard close if no sentence or line end occurs), while leaving explicit smaller `"thinking_budget"` values, `thinking_budget=0`, and large/unbounded `max_tokens` untouched. Off by default to preserve existing interactive chat behavior |
| `MAYA_GLM_ROLE_STOP` | off | opt-in (`1`/`true`/`on`/`yes`) for GLM, read by the engine and the server (also accepted in the run config's `env`): an answer also ends on a generated special `<\|assistant\|>` (`154828`) or `<\|system\|>` (`154826`) token, besides `<\|endoftext\|>`, `<\|user\|>` and `<\|observation\|>`. Without it such a token can follow a finished answer and start a second reasoning cycle (a repeated or altered answer, more tokens). Matched by token id only: the same text written as plain characters (code, JSON, prose) never stops an answer. `--eos-ids` still overrides the engine's stop set. Off by default: it changes where some answers end |
| `MAYA_ENGINE_STALL_S` | 90 | the server: an engine silent this long that also used no CPU, disk or GPU in that time is stuck - it is ended, the request gets an error and the next request starts it again (a silent engine that is working is never ended); `0` = off |
| `MAYA_WATCHDOG_S` | 180 | the engine: a request that finishes no prompt layer and no token for this long has hung, even with a thread spinning (#40). The engine writes where it stopped to its log (on Windows also `maya-stall-<pid>.dmp`, every thread's stack: attach both to an issue) and ends; the request gets an error and the next request starts it again. `0` = off |
| `MAYA_DS4_WATCHDOG_S` | 600 | DeepSeek's engine (`maya-ds4 --serve`): a request whose prompt, tokens and steps between stop moving for this long has hung (#539, #494: a tensor-parallel group with one GPU spinning and the other idle). The engine writes where the main thread and each GPU's thread of a prompt were (`maya ds4 serve: where it stopped: ...`) and ends; the request gets an error and the next one starts it again. `0` = off. Not this setting's, and always on: a request that leaves a GPU holding layers in a fault (an illegal address, a failed launch - every later call on that GPU fails) or the prompt path's room not handed back ends the engine the same way once that request's error is out (`maya ds4 serve: a GPU's state is unknown after this request`, exit 3), and the next request - even one already waiting - starts a fresh one; before, it stayed up and refused every later request until a restart by hand |
| `MAYA_HTTP_BACKLOG`, `MAYA_MAX_BODY_MIB` | 256, 256 | the server: connections that may wait to be accepted, and the largest request body in MiB (a larger one gets a 413 before it is read) |
| `MAYA_ENGINE_QUIT_S` | 50 | the server: how long the engine gets to end (and keep its conversation, with `MAYA_GLM_SLOT_KEEP`) after a stop - SIGTERM and SIGHUP are handled like Ctrl+C, a second one is ignored (a second Ctrl+C ends the server at once); a supervisor's own grace (llama-swap's `unloadTimeout`) should exceed it |
| `MAYA_ENGINE_WRAP_S` | 40 | the server: on a stop, a request in progress is wrapped up instead of dropped - its thinking is closed at once and it answers for up to this long (then it is cut), so the client gets an answer and the turn ends; requests still queued are refused. Keep it plus the engine's end inside the supervisor's grace (llama-swap's `unloadTimeout`); `0` = cut at once |
| `MAYA_FAIR_SLICE_S` | 0 (off) | the server: an answer that has been decoding this many seconds while another request waits gives the engine to it and continues afterwards, from where it was (the engine keeps its state with what it wrote: one token is read again). Concurrent chats and an agent's side requests no longer wait for a whole answer (4x RTX 4090, a short question during a 3000-token answer: first token after 34 s -> 13-17 s at 15-20). Each switch sets a conversation aside on disk (0.1-1 s up to 100K tokens on a SATA SSD array), so a slow disk wants a longer slice |
| `MAYA_START_TIMEOUT_S` | 1200 | the server: how long a starting engine may take to report `READY` before it is killed - a start that hangs (a wedged GPU driver, a disk gone) would otherwise block the READY read and hold the FIFO seat, every later request queued behind it; the request gets "the engine exited before it was ready", and the next one starts it again |
| `MAYA_LATE_CLOSE` | on | the server, GLM: after the thinking budget closed the thinking, the model's own second `</think>` in the answer (outside code, before any tool call) ends the thinking there - the tag is dropped, and a whole (non-streamed) Chat Completions reply moves the text before it to `reasoning_content`; a stream already sent it. `0` = off (the tag stays in the answer's text). See #1286. |
| `MAYA_LOOP_GUARD`, `MAYA_LOOP_P_MAX` | on, 4096 | [The loop guard](#the-loop-guard) catches exact repetitions on every model. Set `MAYA_LOOP_GUARD=0` or `"loop_guard": false` in the config to turn it off. `MAYA_LOOP_P_MAX` sets the longest block to check (8 through 65536 tokens, default 4096 on missing or invalid input). Set it to 2048 for the previous limit. Larger limits cost more CPU time and memory per request. |
| `MAYA_LOOP_GUARD_COLLAPSE_MAX` | 32000 | the server: how many characters of conversation (content, reasoning and tool calls, roughly tokens x 3.5) the loop guard may still rewrite history in. Above it the prompt is left whole - a collapse changes the prompt's prefix, so the engine's snapshot and checkpoints no longer match and the whole conversation is read again (a 126K-token prompt: 16 chunks, about 2 minutes). The generation-side protections (`stops_short`, `keep_going`, the repetition penalty) still apply there. `0` = no limit, the behaviour before this setting. See #702. |
| `MAYA_LOOP_GUARD_MEMO` | off (0) | (server) default off, 2026-11-21. `1`: the loop guard's scans of the whole conversation on every request (`tool_blocked`, `echoes`, `tool_repeat`, `collapse`, `said_before`: 34 ms at 1,700 messages, measured on the CPU) keep what they work out of one message's own text - a call's arguments and a tool result in one form, the pieces of the model's reasoning and text - by that text; everything that looks across messages (counts, runs, the window since the user's last message) is still worked out every request, so the results are the same for every conversation, edited, cut or interleaved (5 ms at 1,700 messages). Three memos of at most ~32 M characters each (two generations; what the current requests use stays). The collapse limit is also checked as the characters are counted, not after counting them all |
| `MAYA_PAR_MAX` | off | the server, every model: the most conversations at once it asks of the engine - a config's `--parallel` above it starts as this many, and the requests beyond it wait in the server's queue (for a card the model already fills, where one more conversation leaves the prompt path no room). Off (or `0`): `--parallel` as the config says |
| `MAYA_MODEL_MANAGEMENT` | on | the server: llama.cpp's model management endpoints `POST /models/load`, `POST /models/unload` and `GET /models/sse`, for API clients and commands (load the model, free its GPU memory, watch its state). They need the API key when one is set. `0` = off (as `"model_management": false` in the config); off, they answer 404 |
| `MAYA_IDLE_UNLOAD_S` | 0 (off) | the server: seconds without a request before the engine unloads (freeing GPU memory and pinned RAM; the next request loads it again). Used as the default fallback when `--idle-unload` and the run config's `"idle_unload_s"` are unset, so the setting carries across dashboard model switches (`os.execv`) and newly installed models |
| `MAYA_WEB_UI` | on | the server: Maya's web page (`/`, `/web/*`, `/fonts/*`). `0` = off (as `"web_ui": false` in the config): an API-only server - those paths answer 404 as any unknown one, while `/v1/*`, `/v1/messages`, Maya's model API and `/health` answer as before; the page's data routes (`/settings`, `/metrics`, `/mcp`, `/api/*`, `/status`) need the API key when one is set, page or no page. A setup again keeps the config's `"web_ui"` |
| `MAYA_NO_OPEN` | off | the launcher (`maya.py`): `1` / `true` / `yes` / `on` (in the environment, the config's `"env"` block, or `"MAYA_NO_OPEN"` in the config) stops the launcher from passing `--open`, so no browser tab is opened when the server becomes ready, while the web dashboard stays served as normal. Environment wins over config |
| `MAYA_VIDEO_MAX_FRAMES` | 240 | the server (GLM): the most frames a video may give (read at 4 a second, so 240 = a minute); a longer video is refused before it is decoded, with its length in the message. Every frame takes an image's share of the context. Videos need ffmpeg and ffprobe installed |

**The expert profile** (`data/expert-profile-glm.bin`). At start the engine fills VRAM with the experts a profile ranks
first. That profile ranks every (layer, expert) pair, and its order also decides how many VRAM slots each layer
gets - except the MTP draft layer on a split, which runs on every drafted token and so keeps at least an equal share
of its card's slots. Setup passes the shipped one, `data/expert-profile-glm.bin`, to every model (`--expert-profile` in the config's
`"args"`; a config written before it gets it at its next start, so an update needs no setup). It comes from the
router's routing, so it serves every quant of GLM-5.3-Flash: a routing trace of Maya-L with the MTP draft block
running, over 66 requests (code, math with thinking, chat, eight languages, tool calls, long documents). Maya-L on an
RTX 3090 + 8x RTX 5060 Ti, a fresh start: decode 40.7 tok/s on average against 35.4 without a profile, 96% of the
routes served from VRAM at first against 89%. Nothing is learned across starts unless you ask for it: while it runs,
the engine still moves the experts you use into VRAM, but the next start begins from the profile again. These engine
arguments go in the config's `"args"`; a setup again keeps them:

| Argument | What it does |
| --- | --- |
| `--expert-profile FILE` | start from this profile instead of the shipped one |
| `--expert-profile-save FILE` | save what the expert tiers learned as a profile: the experts in VRAM, then the routing counted, then the profile it started from. Written on exit and every `--expert-profile-save-every MIN` minutes between requests (default 10; `0` = on exit only). Point `--expert-profile` at it to start from there (a file of your own, not the shipped one: a setup again keeps it) |
| `--dump-routing FILE` | write every route (prompt and answer) as a routing trace, `tools/make_profile.py`'s input |

To build a profile for your own use: start the model once with `--dump-routing /tmp/trace.bin`, send it requests
typical of your use (code, docs, chat, languages), stop it, then run
`python tools/make_profile.py --glm --no-base /tmp/trace.bin --out my-profile.bin`. The tool also reads the engine's
text records - a usage file (`MAYA_GLM_USAGE`), a pack's `expert_counts.txt` - and `--equal` weighs several inputs
the same. Without any profile, the engine reads a pack's own `expert_counts.txt` / `expert_prior.txt`
(`tools/glm_expert_prior.py`), else fills in expert order.

**Prompt chunks** (`--prefill`). The engine reads a prompt in chunks, and every expert a chunk routes to is
copied into VRAM once per chunk, so larger chunks read long prompts faster; a chunk's buffers are borrowed from the
expert pool while the prompt runs. The setup writes `--prefill auto` into the config's `"args"` (a setup again keeps
what you changed there):

| Argument | What it does |
| --- | --- |
| `--prefill auto` | the largest chunk, in steps of 256 tokens, whose buffers each card's expert pool can lend - at most 90% of its slots (85% when under 90% of the experts' bytes are in VRAM or the pinned RAM tier), always keeping a route's experts and the spares - up to 32768 tokens on one GPU and 8192 on a split - each the faster there (one V100, 26K-token prompts: 559 tok/s at 32768, 367 at 8192; two V100s: 709 at 8192, 551 at 32768). On a split every card reads the same chunks, so the smallest card's sets it, and the log names a card that holds it below the first card's |
| `--prefill N` | chunks of N tokens (`32768`, say), halved until each card's pool can lend them - only a route's experts and the spares must stay; `0` = token by token. On a split with 96 GB of RAM or more the setup points to `32768` |

If the initial Auto chunk would leave too few expert slots in the measured pool, Maya trims the prestage buffer and
tries a smaller chunk before falling back to one token at a time. For a fast GLM engine, `GET /metrics` reports
`engine.prefill_batched` as `1` when all parts can read prompts in batches or `0` for the token path.

One card streams nearly every expert over PCIe for each chunk, so fewer, larger chunks pay off on long prompts. On a
split, a prompt that fits one chunk runs the cards one after the other, while two or more keep both busy.

## The expert pool's size

What each GPU's VRAM holds besides the model's dense weights, its context state and the drafter goes to experts (the
expert pool), less a reserve for the driver, the sampler and what is allocated later (the verify windows' graphs,
captured on first use). The setup writes `--expert-cache auto` into the config's `"args"`; a number of your own
there, and the reserves below, go there too, and a setup again keeps them (`MAYA_GLM_EXPERT_CACHE`,
`MAYA_GLM_RESERVE_MB` and `MAYA_GLM_RESERVE_LATER_MB` set the same from the environment; the config's args win):

| Argument | What it does |
| --- | --- |
| `--expert-cache auto` | the default: the pool takes the free VRAM less the reserve. Once that budget is written, the free VRAM is read again: under Windows an allocation counts only once it is touched, the free figure read before it can be about a gigabyte too high, and a card filled past it pages GPU memory to system RAM instead of failing (decode several times slower; a request can stall for good). Short of the reserve, the pool gives back the difference and is checked again; an allocation the driver refuses (Windows also charges VRAM to the commit, RAM + page file) ends it at what the driver gave. Not checked: an APU (Ryzen AI Max: its GPU memory is the system's), and a budget well beyond all the pool can take (every expert with the spares and a prompt's room - it cannot fill the card). `MAYA_GLM_POOL_CHECK=0` skips the check |
| `--expert-cache N` | your own size: the first GPU's pool holds at most N experts (N of its largest expert slots); a split's later GPUs stay on `auto`. It is not checked once written: a card it fills too far is only reported at start |
| `--vram-reserve-mib N` | the VRAM left free beside the pool: 700 MiB by default (1024 on a Ryzen AI Max APU under Linux). On a small card where that would leave the pool less than a route's experts and the spares in every layer, `auto` lowers it as far as 300 MiB and says so; a number set here is kept. The setup takes it too (`--vram-reserve-mib N`) |
| `--vram-reserve-later-mib N` | the same on a split's later GPUs (default: `--vram-reserve-mib`'s) - a card that drives no display needs less |
| `MAYA_VRAM_LATE_MB=N` | every engine (GLM, DeepSeek, MiniMax, Hy4-Flash): since v1.1.73 a start measures what the engine allocates after its memory plan (some hundred MiB: workspaces, graphs, a request's buffers) and keeps that much free **beside** a reserve set by hand, so the reserve itself stays free while it runs. The start says so in one line (`keeps N MiB free beside the M MiB reserve`); the figure is kept per GPU and setting in the model folder's `vram-late.txt`, is never more than 1024 MiB, and never keeps a model from loading. `MAYA_VRAM_LATE_MB=0` turns it off (the reserve is taken off the free VRAM once, as before v1.1.73), `MAYA_VRAM_LATE_MB=N` sets it by hand. With no reserve set nothing extra is kept, unless the default reserve would be used up completely (an 8 GB card). On an AMD GPU the setup writes a reserve by itself (3072 MiB, 1024 on a Linux APU) and marks it as its own in the config (`MAYA_VRAM_RESERVE_SETUP_MB`): that one counts as the default, so nothing extra is kept beside it either; a reserve you set yourself (`--vram-reserve-mib`) gets the measured extra on top. On the Intel (SYCL) build of DeepSeek a discrete card keeps 1536 MiB free from the first plan, beside whatever was measured: the card makes room for a request by moving buffers out to host memory where little is free, and the pages it moved read as free, so the measure between requests cannot see it; `MAYA_DS4_LATE_MB=0` turns that off as well |

**A card with no room for a pool (GLM, one GPU).** The smallest pool holds one route's experts (8) in every layer.
Where the VRAM left after the dense weights and the context state is less than that - GLM-5.3-Flash on an 8 GB card
that also drives the desktop - the engine no longer stops with "no room for the expert pool": it starts without a
pool and says so in the log (`glm fast: CUDA0: no room for an expert pool (...): starting WITHOUT one`). No expert
stays in VRAM then; for every token each routed expert is computed on the CPU from RAM (the CPU lane) or copied to
the GPU for that token, split as the lane measures it, and one that RAM does not hold is read from the SSD. The
answers are the model's as on any other start; decode is several times slower than with a pool, prompts are read
token by token at the decode's speed (the batched prompt path needs pool room), and MTP drafting is off on that
start - the log says both. It needs RAM for the experts to be of use: with less RAM than the experts' size the SSD
serves the rest, slower again. Nothing changes on a card whose pool holds a route. It does not apply (the start
stops as before, and the message says which) with the model split over several GPUs, with a DFlash drafter, with
`--parallel` above 1, on an APU, and for now with EXL3 files and with GLM-5.3 (744B); `MAYA_GLM_NO_POOL=0` keeps the old stop everywhere.

At start the engine log says how much VRAM each GPU has free with everything loaded (`maya serve: CUDA0: ... MiB of
VRAM free with everything loaded`). Under 256 MiB (512 on a split's later GPUs) it adds `LOW` and the reserve that would
leave room - except on an integrated GPU (an APU), where what is allocated after the expert
pool (one-GPU drafting's buffers) goes on into its shared GPU memory, the same RAM: there it says so and nothing needs
to change. The engine only says so: raise `--vram-reserve-mib` (`--vram-reserve-later-mib`), lower `--max-context`, or
close other programs that use the GPU. A drafter's verify windows allocate on first use, after the start: an RTX 3090
with DFlash2 at 32K had 431 MiB free at start and 77 MiB after the first request - fine on Linux, where a full card
fails an allocation instead of paging, but on Windows a reason to raise the reserve.

## Repeatable answers

A greedy request (`temperature` 0) returns the same tokens after a restart only if every expert is computed by the same
path each time. With the CPU lane on it is not: a RAM-tier expert goes to the lane or over PCIe to the GPU depending on
where it sits, and the two paths round differently - the GPU's kernels quantise the activations in blocks of 32 values,
ggml-cpu's dot (the lane) in blocks of 256, and an expert's output differs by about 2% (relative L2, median of 150 lane
calls over 42 layers of Maya-S, against a double-precision reference the lane is 1.7% off and the GPU 1.1%). The router's
top-8 amplifies that: once the lane computes one expert that the GPU did before, within a few tokens a quarter or more of the layers
pick a different set of 8 experts, and the greedy tokens part within some tens of tokens. What changes which
experts the lane computes from one start to the next:

| What | Why it differs | What fixes it |
| --- | --- | --- |
| the VRAM pool | `--expert-cache auto` takes the free VRAM less the reserve, so a few hundred MiB used by another program is some hundred experts fewer (the start's `tiers warm: N experts` and `only ... MiB free once the expert pool ... GB less` lines; 9,453-9,488 experts in five starts of one PC) | `--expert-cache N` in the config's `"args"` (they win over `MAYA_GLM_EXPERT_CACHE`), N a little under what `auto` gave |
| the lane's split | timed at start: where an expert costs about the same on the CPU and over PCIe (0.137 and 0.141 ms), starts land on neighbouring splits (`... 3 3 3` and `... 3 3 4`) | `MAYA_GLM_PCIE_SHARE` or `MAYA_GLM_CPU_PLAN` |
| the split timed again | `MAYA_GLM_CPU_RETIME` plans it again from decode's own timing | `MAYA_GLM_CPU_RETIME=0` |
| background moves between the tiers | they go live when their copies finish | `MAYA_GLM_PROMOTE=0` |
| the RAM tier | sized from the free RAM unless `MAYA_GLM_RAM_GB` is set | set it |

With those fixed (RTX 5090, Maya-S-v2-IQ2_XXS, a 42 GB RAM tier, `--expert-cache 3250`, `MAYA_GLM_PROMOTE=0`,
`MAYA_GLM_CPU_RETIME=0`, `MAYA_GLM_CPU_PLAN=001122333`; six prompts of 256 tokens, greedy, five engine starts) all
70 pairs of token streams were identical, also with 300 MiB less VRAM free at the start (105 of 105 pairs against the
first five starts) - decode 18.31 tok/s against 18.26 with the defaults (medians of five). With the same 300 MiB taken and
`--expert-cache auto`, none of 105 pairs matched. With the defaults, 17 of 70 pairs of starts matched.

`MAYA_GLM_CPU_LANE=0` takes the question away: every expert is computed by the GPU's kernels wherever it sits, so the
tokens are the same after every restart and with any RAM tier (identical for 26 and 42 GB here), at 4% (26 GB) to 10%
(42 GB) lower decode speed. Neither way makes two different settings agree: a different pool, RAM tier or split gives
different, equally valid tokens, and so does another build or driver. Measured on one PC; DFlash2, MTP, several GPUs, Linux
and AMD were not tried.

Drafting itself does not change the tokens: with a drafter loaded, decoding with it (DFlash2, the MTP block) and
without it (`"strata_tune": {"spec": 1}`) gave the same logits bit for bit - a verify window's rows are what the token
path computes (one V100, Maya-L, `MAYA_GLM_CPU_LANE=0` and the tiers' moves off, 48 tokens with 8-10 DFlash2 and 46
MTP verify rows; with penalties too). Loading a drafter does change them: it takes VRAM, so other experts sit in VRAM,
and the prompt path computes a layer's experts in sets by where they sit - the resident ones in one product, the staged
ones in groups, the rows summed as each set comes in - which rounds otherwise. With and without DFlash2 loaded the
tokens parted after 17 of 48. With the CPU lane off, the decode does not depend on where the experts sit: with the
prompt read token by token (`MAYA_GLM_NO_PREFILL=1`, far slower prompts) both gave the same logits. So on a rig where
the experts do not all fit in VRAM, answers with a drafter can differ from answers without one.

## DeepSeek: CPU-lane jobs

`MAYA_DS4_LANE_JOBS` (or `DS4_LANE_JOBS`) is off by default. Set it to a positive number to target that many jobs per
CPU-lane thread on the IQ and mixed IQ/MXFP4 expert paths. Small calls then use fewer rows per job, down to 8 rows for
IQ and 32 for MXFP4. With it unset or `0`, jobs retain the stock 64 rows. The parity path is unchanged.

`MAYA_DS4_LANE_WAVE` (or `DS4_LANE_WAVE`) is off by default. Set it to `1` (when `MAYA_DS4_LANE_JOBS` is unset or `0`)
to pick wave-balanced row-block sizes for small GGUF CPU-lane calls (`1-2` experts per layer, across IQ, MXFP4, and
mixed IQ/MXFP4) while keeping stock 64-row jobs for `3+` experts. Outputs are bit-for-bit identical; the parity path is unchanged.

## DeepSeek: an expert's bits wherever it sits

DeepSeek's CPU lane does not give the bits the same expert gives in VRAM, so with any routed expert off VRAM a greedy
answer follows where the experts sit: the placement, the expert cache's moves between requests, the expert profile's
updates between starts. One conversation does not repeat itself, and `--parallel N --multi-check` fails (#644). Five
things differ:

- the lane sums a row's blocks ggml's way, not in the order of the device kernels' lanes;
- the SwiGLU's `exp` is the CPU's on the lane and CUDA's `expf` (the SFU's `ex2.approx`, which no CPU reproduces) on
  the device;
- the lane's part enters the expert sum as one weighted vector after the VRAM experts';
- the chunked prompt pass sums a layer's experts set by set in the order the placement makes them (the VRAM slots, then
  the streamed experts as they land), and gives only the VRAM experts the busy experts' FP16 GEMMs;
- the prompt goes through the chunked pass or windows of 16 by a timing prediction, and the two round differently
  (`MAYA_DS4_PROMPT_PICK` below).

`MAYA_DS4_LANE_PARITY=1` (opt-in) makes an expert's part the same bits on either lane, in the same place of the sum:

- **The CPU lane in the device's arithmetic** (`src/ds4/ds4_lane_parity.cpp`; IQ2_XXS, IQ2_S, IQ3_XXS and IQ3_S
  experts, Maya-S's types, and MXFP4 experts, the GGUF packs'): the activation rounded as the device's Q8_K (MXFP4: as
  its own per-32 rounding), each row's 32-value sub-blocks dealt to the token kernels' lanes (32 a gate / up row, 16 a
  down row; MXFP4: 32 for both) and summed in their order, the lanes added in the kernels' tree. The integer dots run in
  AVX2 where the CPU has it (exact either way), checked against the scalar form at the first use.
- **A tensor-parallel group's members each their own FF band of the expert**, as the device cuts it (gate / up rows
  `[ff0, ff0 + ffn)`, the down's blocks of that range in each row): the lane answers a part a member, each member adds
  its own before the group's all-reduce, so `--tp 2` keeps the bits too - even with unequal FFN shares.
- **The SwiGLU's `exp` in plain IEEE operations on both sides** (`src/ds4/ds4_par_exp.h`): fma, multiply, add and an
  exact power-of-two scale, within 1 ulp of e^x for x >= -87.
- **Each CPU-lane pick its own part of the sum:** the lane writes each pick's output (`Resp::pmask` says which), and the
  device adds it in that pick's place, as it adds the expert from VRAM.
- **The chunked pass's expert sum exact and in no order** (64-bit fixed point, 2^-32 units, one rounding at the end of
  the layer), and the busy experts' FP16 GEMMs for the streamed experts too.
- **The prompt's path by its length** (`MAYA_DS4_PROMPT_PICK=length`, unless it is set otherwise).

Measured on 2x RTX PRO 6000 (layer split), Maya-S, greedy, against v1.1.45:

| | v1.1.45 | `MAYA_DS4_LANE_PARITY=1` |
| --- | --- | --- |
| one conversation, three passes in one start, at 0 / ~400 / ~790 experts on the CPU lane (`--reserve-mib` 3072 / 6144 / 8192) | the passes with experts on the lane differ from each other and from the one with none | all nine: the prompt's last logits and 48 tokens byte for byte the same (the cache moved 140 and 257 experts) |
| `--parallel 2 --multi-check`, DSpark on | 45 of 79 rows bit for bit (16 experts on the lane), 0 of 47 (362) | 94 of 94 (50), 94 of 94 (430) |
| a 3,000-token prompt through the chunked pass, at the three placements and with `--expert-profile none` | differs between placements, and between two starts with every expert in VRAM (the profile's update moves experts between slots) | the same in every start |
| perplexity, 8 x 1,024 tokens of this file | 16.841 with every expert in VRAM, 16.949 with 722 on the lane | 16.829 at both (each sequence's the same) |

With the setting off (the default) the engine is as before: the same logits as v1.1.45 bit for bit (with every
expert in VRAM; with 299 on the lane and `--no-expert-cache`; through the chunked pass with `--expert-profile none`).
With it on, the bits change even with every expert in VRAM (the portable `exp`, the exact sums): on the synthetic prompt
above, logits up to 3.3 apart from v1.1.45's with the same top token; perplexity as in the table.

Its cost: decode with every expert in VRAM unchanged (384 tokens of an essay, DSpark and prompt lookup off: 80.2 / 80.8
tok/s on v1.1.45, 80.7 / 80.6 with the setting; with DSpark 98.6 / 101.9). With 720-790 experts on the lane and the PCIe
lane off on both, 72.2 / 74.2 tok/s against 78.3 / 77.6: the parity rows take 1.4-1.6x ggml's time an IQ2_XXS expert and
2.3-2.8x an IQ2_S one (`build/ds4_par_bench`, one thread), and the exact sums' buffer takes `chunk` x dim x 8 bytes of
VRAM a GPU (335 MB at 8192 tokens: ~30 experts a GPU fewer). A 3,000-token prompt through the chunked pass 1.15 s
against 1.10 with every expert in VRAM, 1.45-1.50 against 1.40-1.46 with 720-790 on the lane. `build/ds4_gguf_test --parity`
checks the rows and the `exp` against the device's kernels bit for bit (no model needed).

Not covered yet (their answers still follow the placement): other expert formats on the CPU lane (EXL3, IQ1_S / IQ1_M,
IQ4_XS, IQ4_NL), mixed layers, the helper GPU (`MAYA_DS4_HELPER`), the host-routed path (`DS4_SYNC=1`), and AMD builds
(the rows follow the CUDA kernels; there the setting is ignored). The chunk's size comes from the free VRAM at the load,
so a prompt longer than a chunk can still differ between two configurations (not between two starts of one).

MXFP4 (a GGUF pack's experts, 32 values a block) and the tensor-parallel groups measured on 2x RTX PRO 6000,
DeepSeek-V4.1-Flash UD-Q8_K_XL (all experts MXFP4), greedy, `3,360`-token prompt, `--expert-profile none
DS4_RING_MB=64`, logits compared row by row:

| Path | `--reserve-mib` 3072 vs 8192 (6,138 vs 6,709 experts on the CPU lane) |
| --- | --- |
| the chunked pass (`--window 4096`) | 0 of 6,720 logit rows differ, max \|dlogit\| 0 |
| windows of 16 (`--window 16`) | 0 of 3,361, max 0, same top-1 |
| decode (`--window 1`, 200-token prompt) | 0 of 201, max 0 |
| `--tp 2` with unequal FFN shares (`DS4_TP_SHARES=19,17`: 1,216 / 1,088 values a member, 6,626 vs 7,167 on the lane) | 0 of 3,361 and 0 of 201 |

Its cost there: the lane's MXFP4 down takes 1.3-1.5x the whole row's time an expert when a group's two FF bands are
summed instead of one row (`build/ds4_par_bench`), and a `--tp 2` run's window prefill 59.2 tok/s against 71.2 without
the parity rows (decode 23.4 against 24.1). `build/ds4_gguf_test --mx-lane` checks an MXFP4 expert's rows and both
members' bands against the device's kernels bit for bit.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_LANE_PARITY` | off | `1`: as above (with `DS4_IQ_Q8K` on, the default); also turns on `MAYA_DS4_LAST_WINDOW` unless set to `0` |
| `MAYA_DS4_LAST_WINDOW` | off | `1` (or `DS4_LAST_WINDOW=1`): evaluates a cold prompt's last token in its own 1-token decode window after checkpoint 1, matching prefix-reused runs bit for bit (`reasoning_content` included) instead of mixing chunked FP16 prefill with 1-token decode; auto-on under `--repeatable` or `MAYA_DS4_LANE_PARITY=1` (`0` forces off) |
| `--repeatable` (CLI flag) | off | deterministic solo and concurrent parity across all GPUs and quant types: turns on `MAYA_DS4_LAST_WINDOW`, pins expert placement (`--no-expert-cache`, no PCIe lane split), and keeps `expert-profile.bin` read-only |
| `MAYA_DS4_LANE_PARITY_SCALAR` | off | `1` (tests): the CPU lane's parity rows in their scalar form - the same bits, slower |
| `DS4_LANE_PARITY_DEBUG` | off | set (debugging): the log names the first two layers that do not take the parity path, and why |
| `DS4_DUMP_ACC` | off | `<file>` (debugging): every layer's output written to the file, a record a pass `[layer, T, dim]` then T x dim floats - to see where two placements' hidden states part. Large; never for normal use |

`MAYA_DS4_LANE_PARITY` takes precedence over the `DS4_LANE_PARITY` alias. A set value of `0` disables parity even if a lower-priority alias is `1`.

## Repetition penalties

A request's `repeat_penalty` (or `repetition_penalty`), `frequency_penalty` and `presence_penalty` work as in
llama.cpp, over the last `repeat_last_n` (or `penalty_last_n`) tokens - 64 when the request names no window, 0 for no
penalties at all, -1 for the whole context; at most 4096 tokens are counted, so -1 means the last 4096 on a longer
context - counted over the prompt's end and then what the answer has written so far. A token among them has its logit
divided by the repeat penalty (multiplied when the logit is negative), lowered by `frequency_penalty` for each time it
occurs there and by `presence_penalty` once. A run config's `sampling` block can set them for every request.

GLM applies them on every decode path: greedy requests too (`temperature` 0 picks the best token after the
penalties; the loop guard only catches a stretch repeated word for word, a penalty also pushes back on an answer that
keeps rewording itself), with drafting (MTP, DFlash2: each pick of a verify window counts the tokens before it, the
drafts among them, so a draft is kept only where it is the penalized pick - drafting does not change what is
penalized) and with several requests at once. DeepSeek-V4.1 applies them the same way, its DSpark drafts' verify
included (a sampled request's drafts are then kept by the speculative-sampling rule over the penalized distribution). A
repeat penalty of 1 and frequency and presence penalties of 0 are off: such a request decodes exactly as one without
them.

## Writing to max_tokens (`ignore_eos`)

A chat completion with `"ignore_eos": true` (vLLM's and llama.cpp's field) runs to its `max_tokens`: each token that
ends an answer (the end of a turn, and the markers a model would start the next turn with) gets a logit bias of -100,
as in llama.cpp, so the model goes on with what it would write next instead of stopping - for speed benchmarks at a
fixed answer length. It needs `max_tokens`, and an engine that applies token biases - GLM's and DeepSeek's (which take
a request's own `logit_bias` as well); MiniMax's does not, so there it is refused.

## When the engine stops an answer

An answer ends with `finish_reason` "length" (Anthropic: `stop_reason` "max_tokens"; Responses: status "incomplete"
with reason "max_output_tokens") only when it reached its token limit or the context. When the engine stops an
answer itself because of an error - a GPU's fault, a failed decode step, numbers gone non-finite - the request ends
with that API's own error instead, never with a finish reason a client would take for the limit:

| API | Streamed | Not streamed |
|---|---|---|
| OpenAI chat completions | the text already sent stands; then a `data: {"error": {"type": "server_error", ...}}` chunk and `data: [DONE]` (no `finish_reason` chunk) | HTTP 422, `{"error": {"type": "engine_error", "code": "engine_error", "message": ..., "partial_text": ...}}` |
| Anthropic messages | the text already sent stands; then `event: error` (`api_error`), no `message_delta` with a `stop_reason` | HTTP 422, `{"type": "error", "error": {"type": "engine_error", "message": ..., "partial_text": ...}}` |
| Responses | `response.failed` with `error.code` "server_error" | HTTP 422, the response with status "failed", `error.code` "engine_error" and `error.partial_text` |
| Maya's model API (`/api/chat`, `/api/generate`) | a last line `{"error": ...}`, no `done: true` line | HTTP 422 with `{"error": ..., "error_type": "engine_error", "partial_text": ...}` |

The documented finish reasons have no "error" value (OpenAI's are stop / length / tool_calls / content_filter /
function_call, Anthropic's end_turn / max_tokens / stop_sequence / tool_use / pause_turn / refusal), so a new one
would be read as a normal end by some clients; the error forms above are the ones every client handles (the OpenAI and
Anthropic SDKs raise an error on them). A request that is not streamed gets 422, not a 5xx: the SDKs send a 5xx,
408, 409 or 429 again by themselves, which would run the same long answer once more without the client seeing the
error. Its error carries what the answer had written before it: `partial_text` (and `partial_reasoning` - Maya's
model API: `partial_thinking` - when it was still thinking), less the last few tokens the loop guard still held
back. The message says how many tokens the answer had and why it stopped: after a GPU's fault on DeepSeek, the call
that failed and the position in the context (what the engine prints on the console as it ends); otherwise that the
reason is in the engine's log. After a GPU's fault the engine ends, and the next request starts a fresh one.

## The thinking level and the thinking budget

Two config settings shape the thinking, and only one of them counts tokens:

| Setting | What it is |
|---|---|
| `"thinking_budget"` | the cap on the thinking, in tokens (32768 by default; 8192 for GLM-5.3-Flash Maya-XS; 0 = none). Past it the server closes the thinking at the next sentence or line end and the answer starts. Settings > Chat defaults > Thinking budget changes it without a restart. Inkling 2 Mini: the same cap on its reasoning segment, closed by the engine into its text segment or a tool call (docs/INKLING2.md). GLM-5.3 (744B): a request that asks for Max itself gets up to 65536, as far as its room keeps 32768 for the answer, while the budget is the default (none set, or 32768); another value, or any value saved on the dashboard, applies at every level |
| `"reasoning_effort"` | the thinking level a request gets when it names none: a word (`none`, `auto`, `low`, `medium`, `high`, `xhigh`, `max`). DeepSeek-V4.1 also takes a number from 1 to 100 (`42` or `"42"`), its own effort level: it is written into the prompt as a hint to the model, not a token cap |

A `reasoning_effort` the model does not take (a number above 100 for DeepSeek, any number for the other models) stops
the start before the model loads, with a message that points to `thinking_budget`.

## Token log-probabilities (`logprobs`, DeepSeek)

A chat completion with `"logprobs": true` (and `"top_logprobs"`: 0 to 20 alternatives, 0 when absent) gets OpenAI's
`choices[0].logprobs`: for each token of the answer its `token`, `logprob`, `bytes` and `top_logprobs` (the most likely
tokens of its position, most likely first) - in `logprobs.content`, and for the reasoning's tokens in
`logprobs.reasoning_content` (as the `reasoning_content` text beside `content`). Streamed, each text chunk carries its
own tokens' entries. The Responses API asks with `include: ["message.output_text.logprobs"]` (or a `top_logprobs`) and
returns them in the message's `output_text` part and its deltas; the reasoning item has none.

The numbers are the model's softmax over its logits after the request's repetition penalties, at temperature 1 and
before `top_k` / `top_p` / `min_p` - OpenAI's convention, the same whatever the request's temperature (a sampled token
can be one the list does not show). A token the model gives no chance has -9999 (JSON has no -inf). Each token's own
row is used: with DSpark drafts, an accepted draft's and the token after them each come from their own row of the
verify window, so the numbers are those of a step without drafts, up to the rounding of a window's arithmetic. Tool
calls, the end-of-thinking token and the end of turn have no entries.

Only the DeepSeek engine (maya-ds4) reports them (`GEN ... logprobs=<n>`: an `LP [<rid>] <id> <logprob> <id>:<logprob>
...` line after each token's `T` line; its start says `INFO logprobs=20`). A request without them decodes exactly as
before - no device work, no extra wait; one that asks costs a kernel over the token's logit row (the window's rows with
drafts) and a small copy a step. Another engine (GLM, MiniMax) answers a request that asks with a 400.
`MAYA_DS4_LOGPROBS_CHECK=1` (tests, off by default; `DS4_LOGPROBS_CHECK` too) also computes each row on the host from its
logits and logs every row that differs by more than 1e-4, and a count every 256 rows.

## The loop guard

A quantized model, greedy above all, can fall into a loop: the same sentence, number sequence or block of code again
and again until `max_tokens`. The server watches every answer for one, in the thinking and in the answer, on every
model (GLM, DeepSeek, MiniMax) - beside the GLM engine's own check for short patterns (`MAYA_GLM_LOOP_THINK`,
`MAYA_GLM_LOOP_ANSWER`).

- **What counts as a loop:** the end of what was written is one block of 8 to `MAYA_LOOP_P_MAX` tokens (4096 by default) repeated exactly, back to back
  (4 times for a block under 32 tokens, 3 times for a longer one), over 96 tokens at least. In the thinking it takes
  more: 5 and 4 times, over 192 tokens at least (reasoning that drafts a plan again is not a loop). A table's rows,
  an array, a name used over and over or code lines alike are not exact copies of one block back to back, so they go
  on untouched. The check costs a few microseconds a token.
- **The first loop** (the first and second in the thinking): the repeats not sent yet are dropped and the model goes
  on from there with a mild repetition penalty (1.15 over twice the block length, bounded to 128-4096 tokens) for
  the next 2 x the block's length + 128 tokens. A penalty during thinking ends at the latest when the thinking
  ends, even if the model closes it early. The answer starts with the request's own sampling.
- **A third loop in the thinking:** the thinking is closed (the model's own end-of-thinking token) and it answers,
  with the request's own sampling. The guard still checks the answer for loops.
- **A second loop in the answer, or a fourth in all:** the answer ends there (`finish_reason` "stop"). When no answer
  text was written yet (a model without an end-of-thinking token, looping while it reasons), the answer says so in
  one line instead of ending empty.
- **Streaming:** the stream is at most 64 tokens behind the model. Tokens that repeat what came before them are held
  back only for that short tail; a block the model copies from earlier in its output (a draft written again, a
  restated plan) streams on as it is written. What was sent stays; a loop's repeats past the tail are cut from what
  follows.
- **Nothing changes without a loop:** the same engine calls with the same sampling, the same tokens.
- **Across turns (agents):** an agent can loop with every answer short and fine - the same tool call, the same result,
  the same call again. When a request ends with tool results and its last call (name, arguments and result all the
  same) is the 3rd of its kind among the last 12 calls since the user's last message, a short message follows that
  result, marked as the server's: the call gave nothing new, so use what is there, try a different approach or answer.
  Only that prompt changes; the model goes on. A command run again after an edit gives another result, so it does not
  count. The note is worded differently at the 3rd, 4th and 5th run; the last one says a block comes next. A call
  made again after those three notes is **blocked**: it never reaches the client, the server answers it in the prompt
  ("not run") with a firmer note and the model goes on in the same answer, its thinking started for it a step away from
  the call (worded differently each time). It is never stopped: if it writes the blocked call again, the same happens,
  a little hotter (temperature +0.15 a time from the 2nd, at most 1.5), until it does something else. A user's bare
  "continue" / "proceed" / "ok" does not start the count over, and the model is told at once which calls stay blocked.
  Within a row of the same call, a result that differs only in numbers or garbled bytes counts as the same (not for a
  wait with `sleep`). Blocks count in `/metrics`
  `loop_guard.tool_blocked` and `maya:loop_guard_tool_blocked_total`.
- **A conversation that repeats itself:** once one piece of the model's own text turns up in 3 of its messages (or
  one call with the same result has run 3 times), the prompt leaves out what the model already wrote: a sentence of
  its reasoning or a paragraph of its answer text that it wrote before, and a tool round whose calls and results all
  repeat earlier ones with nothing new said. The model then reads what it found once, not dozens of copies of the
  same thoughts to go on from (GLM-5.3 had one sentence 543 times in an 88K prompt). Only the prompt changes, and each
  message depends only on the ones before it, so the next request's prompt starts the same and the cache holds.
  Counted in `loop_guard.collapsed` and `maya:loop_guard_collapsed_total`.
- **An answer that ends the turn with nothing new:** in a conversation that repeats itself a model can end its turn
  with its own words about the loop ("OK - the loop guard is right. Break out: use what I have") or with what it
  already said - and the agent stops there while the work is not done. Such an answer goes on: a short user message,
  marked as the server's, follows it ("do not stop here, the task is not done: take the next concrete step") and the
  model continues in the same answer. An answer with anything new in it - a finding, an answer to the user, one line
  of it - ends the turn as always, however short it is, and so does any answer after 3 such notes in one answer. An
  answer to the user is never kept going: when the request ends with a user message, not a tool result, the model is
  answering the user, and a sentence said again across user turns is the user asking the same kind of thing again,
  not a loop (#921). The reasoning is not re-opened: it was closed before the answer went out, so the model goes on
  in the answer's own channel (a client sees the answer continue, not its thinking rewritten, with a paragraph break
  before the continuation). Counted in `loop_guard.kept_going` and `maya:loop_guard_kept_going_total`.
- **A turn-end marker inside the thinking:** a model that quotes these markers, or writes about them, wrote them in its
  thinking - and there the server ended the turn (or the engine itself, at its EOS token): the thinking was cut off
  and the answer never came. Inside the thinking such a marker is the model's text, not the turn's end: the server
  skips the marker's token and the thinking goes on; at the engine's own end-of-sequence token it goes on from the
  quote with a short note as the server's (at most twice), and the thinking continues in its own channel. In the
  answer a marker other than the engine's own EOS token, written as text - quoted in inline code or a code fence, or
  inside a tool call's arguments - is text too; a marker spelled out of ordinary pieces in the answer's prose still
  ends it, and so does the engine's EOS token there (a call cut off by it is incomplete, not failed).

The server window gets a line for each loop broken (`[maya] loop guard: a 19-token block 5 times in the answer at
token 1,763: repeats dropped, a short repetition penalty`); the dashboard's Monitor marks that request (Loop guard,
on hover what it did) and counts the loops since the start, as do `/metrics` (`loop_guard`) and
`/metrics/prometheus` (`maya:loop_guard_*_total`; the notes across turns: `[maya] loop guard: `bash` 3 times with the
same arguments and result: a note after it`, `maya:loop_guard_tool_repeats_total`).

Off for the server: `MAYA_LOOP_GUARD=0`, or `"loop_guard": false` in the run config. A request can choose for itself
with `"loop_guard": false` (or `true`) beside its sampling fields (Chat Completions, Anthropic Messages).

## Several requests at once

This is a setting of **GLM-5.3-Flash**, **DeepSeek-V4.1-Flash** ([DeepSeek's below](#deepseek-v41-flash-several-requests-at-once)),
**MiniMax-M3.1-Flash**, **Inkling 2 Mini** and **Hy4-Flash** (not of Inkling 2 Small, which answers one request at a time). A saved conversation slot reuses earlier state; it does not decode requests at the same time.

**Inkling 2 Mini:** `maya-ik2 --parallel N` (the setup and `./maya.sh --parallel 4` write it into the config) runs
where every expert stays in VRAM on one GPU: the context is shared out between the N conversations (at least 4,096
positions each), drafting and the session cache are off while N is above 1, and each conversation gets the tokens
it would get alone. It starts as many conversations as the VRAM left beside the model holds (an RTX 3090 at 256K: 7),
with a NOTE where that is fewer than N. Elsewhere (the offload path, two GPUs, a streamed cache) the engine answers
one at a time, with a NOTE ([docs/INKLING2.md](INKLING2.md), section 8).

**MiniMax-M3.1-Flash:** `maya-mm3 --parallel N` (the setup and `START-MAYA.bat --parallel 4` write it into the config)
gives every conversation its own KV cache, always in VRAM: KV streaming and the DSpark drafter are off while N is above
1 (the engine says so with a NOTE; the config keeps both settings for the day N is 1 again), and `--tp` runs the layer
split. The cache takes about 61 KB a position with INT8, so N conversations of a context need N x 61 KB x context of
VRAM: the setup recommends the context at which they take a third of the GPUs' memory (4 conversations: 128K on three
32 GB cards), and the engine shortens a context that does not fit beside the model, with a NOTE.

**Hy4-Flash:** `maya-hy4 --parallel N` (the dashboard's Models page: Answers at once; the setup and
`./maya.sh --parallel N` write it into the config) runs N conversations in one engine over the same decode loop.
Each conversation keeps its own caches (N contexts of KV rows, indexer pools and state rings planned at the start,
which leaves the routed experts less VRAM) and its own answer state; the scheduler decodes one step of each
conversation in turn. N=1 is the original engine (the same output bytes). With N above 1: `--tp` is not used (auto
takes the layer split; `--tp` above 1 is refused), `--gpu-fetch`, `--snap-every`, `--kv-spill` (`on`, or `auto` where
the start would enable spill) and `HY4_KV_GROW` are refused (the Models page refuses to save them with N above 1),
the prompt pipeline (`HY4_PP`) is off and a prompt keeps no session aside (`MAYA_HY4_SLOT_KEEP` is off, with a
NOTE); the helper split with its host-backed helper (`HY4_SPLIT_HELPER=1`, `HY4_HS_HOST=1`, the static prompt
stage; `HY4_HS_*`), the DFly2 drafter, the prompt's copy drafts (`--lookup`), KV streaming and the vision tower
work per conversation.

`--parallel N` (1-8, default 1). `./maya.sh --parallel 4` (Windows:
`START-MAYA.bat --parallel 4`) keeps it in the config's `"args"` (the dashboard's Models page: Answers at once). Maya
then answers up to N requests at the same time, and the ones after them wait their turn. The dashboard shows how many
answers are being written, and `/v1/status` reports N as its concurrency.
- **One GPU:** a token of each request goes through the model together (GLM, DeepSeek, MiniMax and Qwen4; Hy4-Flash
  decodes each conversation a step in turn, its paragraph above). Every dense weight (the attention
  projections, the shared experts, the dense FFN layers and the output head) is read once for all of them, while the
  attention and the routed experts run per request. Each request gets exactly the tokens it would get alone (greedy,
  CPU lane off: checked with 2 and 4 at once). Real chat questions on a V100 32 GB that streams most of Maya-S's
  experts from RAM: 21.2 tok/s in all for two at once against 15.0 one after another (x1.41), x1.35 for four. Each
  conversation brings its own experts, so on a card that holds only part of them they share its VRAM; the more of the
  model VRAM holds, the less they compete. With every expert in GPU memory (a Strix Halo with Maya-S): x1.67 for two at
  once and x2.02 for four.
- **Two GPUs or more:** by default, each card works on a different request, one behind the other. With `MAYA_GLM_SPLIT_ROWS`, each part instead batches groups of requests, with several groups pipelined across the split.
- **A request alone:** with split rows enabled on the tested four-GPU Maya-M setup, decode and prefill stayed within ±5% of the legacy path. Where speculative decode is supported, the existing single-request speculative branch takes precedence.

At four requests on the same host, `k=1` was within run-to-run noise of legacy, while `k=2` and `k=4` reduced throughput. These short prompts did not fill the configured 256K contexts, so this measures decode throughput rather than full-context capacity.

Each extra request keeps its own context state in VRAM (the attention caches, the recurrent states and a snapshot),
taken from the expert pool at the start, so a larger N leaves fewer experts in VRAM; the log's `glm multi:` line gives
the size. With N above 1 the engine decodes without a [DFlash2 drafter](#drafting-with-dflash2) (the log says so).

### DeepSeek-V4.1-Flash: several requests at once

`maya-ds4 --parallel N` holds N conversations, each with its own state: its window rings, its compressed KV and index
keys, its checkpoints. That is about 1.1 KB a position on each GPU for each of them, a whole context's worth each,
taken from the experts' VRAM at the start (the log's `ds4: --parallel` line gives the size). The setup's recommended
context shares the memory beside the model among the N conversations.
- **A request alone** decodes as with one conversation: the DSpark drafter and the prompt lookup as configured.
- **Two or more:** their rounds go through the model together. Each request's DSpark drafter guesses its next tokens
  (its share of a 16-row window: up to 7 drafts for two at once, 3 for four), and every request's token and drafts
  are verified in one step; a request whose drafts are rejected undoes only its own rows. A round with no drafts
  (the drafter's confidence too low, or `--dspark off`) is a token of each. With `MAYA_DS4_DRAFT_COST=1` (opt-in on non-HIP;
  default-on on HIP when all experts are GPU-resident; the
  [row](#deepseek-long-prompts-read-without-the-second-halfs-work) beside `MAYA_DS4_DSPARK_CUM`'s) the windows are
  sized together by what the step's rows cost. The dense weights, the router and the
  experts the requests share are read once for all of them, and each request's attention reads its own
  conversation's caches.
  Each request gets exactly the tokens it would get alone with plain steps: greedy, with the experts where the load put
  them and the PCIe lane off, its logits are bit for bit its own (checked with 2 and 4 at once: `maya-ds4 --parallel 4
  --multi-check --ids ...`). The CPU lane's and the PCIe lane's rounding can change the last bits, as it already can
  between two runs of one request ([`MAYA_DS4_LANE_PARITY=1`](#deepseek-an-experts-bits-wherever-it-sits) takes that
  away for Maya-S's expert types).
- **A new request** takes the idle conversation its prompt continues. If none fits, it takes an empty one, else the
  least recently used, which first goes to a [kept conversation](#deepseek-conversations-kept-an-agents-parent-and-workers-on-one-model)
  with `MAYA_DS4_SLOT_KEEP=1`. Its pictures are read by the engine between two of the others' tokens: the vision tower
  borrows its room and gives it back before the prompt.
- **Prompts are read a piece at a time.** The prompts being read take turns, a piece each - a chunk per pipeline stage,
  so a split's GPUs all stay busy - and every running request writes a token between two pieces. A long prompt no
  longer stops the others' answers for its whole read, and a prompt that fits in one piece goes ahead of the longer
  reads, so a short question does not wait behind them. Each piece is a whole number of the uncut read's chunks, and
  every answer is the one it gets alone (the same checks as above, with pieces). A prompt with pictures is read whole.
  A prompt read alone - no other prompt being read, no answer running - goes in one run, the pipeline full, until a
  request comes: the run then ends at the next chunk every stage reaches and the pieces start. A long prompt's skip
  (`DS4_YOCO`) counts its kept rows from the prompt's end, not each piece's, so a piece before them reads only the
  layers up to the skip, as in the read whole. `MAYA_DS4_READ_PIECE=<n>` makes a piece n chunks a stage (1), and
  `MAYA_DS4_READ_ROUNDS=<n>` lets the running answers write n tokens each between two pieces (1), and
  `MAYA_DS4_READ_SHARE=<percent>` instead lets them write for that share of the time, their tokens' against the last
  piece's (a prompt that fits in one piece still goes after one token). A share helps a short answer beside a long
  read (on 3 GPUs, 20: a 24-token answer beside a 101K read done in 15-30 s, not 56 s) but delays the next long
  reads, so it is off: in `tools/ds4/agent_bench.py` it made a turn's first token later.
  `MAYA_DS4_READ_SLOTS=<n>` bounds how many of the prompts being read take turns a piece at a time when several long
  ones came at once. The round robin is fair, but fair over many long prompts is every one's first token behind them
  all: 8 x 128K documents read a piece each finish together at the whole read's end, none earlier. At most the oldest
  `<n>` of them share the turn, the rest wait whole in the order they came until one of them is read to its end,
  stopped or ended; with `1` the oldest reads alone, the rest of its prompt in one run, as a lone request's read. A
  prompt that fits in one piece is never made to wait, and the answers' rounds between the pieces are unchanged
  (`_ROUNDS`/`_SHARE` above are the turn's time; `_SLOTS` is its width). `0`, the default: every reading prompt a
  piece a cycle, as before. `MAYA_DS4_READ_PROF=1` prints a line a read turn (the request, how much of it is read,
  the turn's ms, the turn's shape). On 8x L40S (8 documents of ~128K tokens poured at once, each then decoding), `1`
  against the default: the first token p50 238.8 s against 357.3 (-33%), p90 -14%, the earliest user's 55.8 s
  against 212.6 (-74%), the whole run 2679 against 2456 tok/s (+9%), the first document alone at its full lone
  reading speed; `2` gave the earliest users back most of the wait and was left out.
  `MAYA_DS4_READ_ORDER=arrival` reads each prompt in the order it came, the others waiting (as v1.1.34 did); with an answer running, the prompt is read in pieces and the answer writes between them, so it never stalls for a whole read. On 3 GPUs
  (2x RTX 5090 + RTX 3090, GSQ IQ2_XXS, about half the experts in RAM), `tools/ds4/agent_bench.py` - 4 agents x 8
  turns, 4-12K-token first prompts, tool results of 150-2,000 tokens with one in ten of 5-20K: a turn's first token
  5.23 s on the mean and 13.5 s at p95, against 6.14 and 29.1 s whole; a turn done and the wall the same (20.0 s,
  190.5 s). Pieces of one chunk were slower (7.13 s, the wall 212 s): each piece fills the pipeline again.
- **Several GPUs:** the layer split and the tensor-parallel groups take the batched step as they take one token; each
  step's new compressed rows go to the other groups' GPUs in one hand-off.
- **Pipelined decode on a layer split** (`MAYA_DS4_PIPE=1`, opt-in): a layer split's GPUs otherwise take a step in
  turn - the first GPU's layers, then the next one's - so each waits about half of every step. With the setting, from
  `MAYA_DS4_PIPE_MIN` requests at once (4) the running requests' plain rounds go as two groups in flight: a round
  submits the requests ready for their next token as one group, then waits for the other group's step and picks its
  tokens, so one group's later layers run on the later GPU while the other's earlier layers run on the first. Each
  group's host buffers (embeddings, Engram rows, the split's hand-off, the compressed rows sent to the other GPU, the
  head's logits) are its own; everything in flight is finished before the model is used any other way (a prompt
  piece, a new request, a round with drafts). Below the minimum the drafter's windows fill a step and the rounds go
  as above. It needs a split (`--tp` with layer groups, `DS4_SPLIT`) whose layers with experts on the CPU lane are all
  on one GPU (the CPU lane answers requests in order; none is best), and is not used while a request asks for
  `logprobs` or a `logit_bias` (`ignore_eos`). The same tokens: greedy, 6, 7 and 8 requests at once gave the answers
  they get with the setting off. 2x RTX PRO 6000 Blackwell 96 GB (PCIe 4.0), Maya-S, `--max-context 1048576`,
  `DS4_SPLIT=19,21`, 8 clients streaming, the setting off against on: `--parallel 6` (every expert in VRAM) 226 against
  304 tok/s in all, the GPUs 46% / 53% busy against 78% / 98%; `--parallel 7` (28 experts on the CPU lane, all on the
  second GPU) 227 against 327. `--parallel 8 --prefill-chunk 4096` keeps every expert in VRAM (8192 put 83 on the CPU
  lane of both GPUs): 366 tok/s in all for 8 at once, one request 127.9 (not pipelined). 2 at once with
  `MAYA_DS4_PIPE_MIN=2`: 151 against 170 with the drafter, so the minimum is 4.

  | Setting | Default | |
  | --- | --- | --- |
  | `MAYA_DS4_PIPE` | off (0) | `1`: pipelined decode on a layer split, as above; the log says `pipelined decode (MAYA_DS4_PIPE)` when it first runs |
  | `MAYA_DS4_PIPE_MIN` | 4 | the requests running at once from which the rounds are pipelined (2 or more) |
- **What it gains:** real questions through the server, against the same questions one after another (each alone,
  with the DSpark drafter): x1.57 tokens a second in all for two at once and x1.26 for four on a V100 32 GB with most
  of Maya-XS's experts in RAM. Each conversation brings its own experts, so where VRAM holds only part of them they
  compete for it; the more of the model VRAM holds, the more it gains. On a Strix Halo (Radeon 8065S) with Maya-XS,
  against plain steps one after another: x1.58 for two and x2.21 for four; there the drafter alone is about as fast as
  two at once (x1.10 for two against one at a time with it), measured before the steps of several requests carried
  drafts.
- **The drafter in the steps of several:** each request's rounds keep the drafts the model agrees with, as alone. One
  RTX 3090 + eight RTX 5060 Ti (`--tp 8`, EXL3 3.5 bpw, two thirds of the experts in RAM), two requests at once,
  greedy, just started: two short stories 37.3 + 44.5 tok/s each (32.1 + 34.7 without drafts), two pieces of code
  46.3 + 50.1 tok/s; warmer, 46.7 + 53.6 and 62.9 + 62.8. `--multi-check`, 2 x 200 tokens of code, every draft
  verified: 79.3 tok/s in all together with the drafter, against 56.4 without drafts and 73.0 for the two one after
  another, each alone with the drafter. The drafts of two or three requests are made in one drafter pass (their
  blocks' rows through the DSpark blocks together: 79.3 against 72.4 with a pass each); where the experts are mostly
  in RAM, each verified row costs the CPU lane its experts, so a round of two windows takes longer than one of one.
  One RTX 3090 + two RTX 5060 Ti (`--tp 2`, 207 GB of experts read in place from the files), 2 x 160 tokens: 25.2
  tok/s in all in one drafter pass, 19.4 with a pass each, 19.8 without drafts, 19.5 one after another alone with
  the drafter; through the server two requests at once ran at 14-19 tok/s each, about what each gets alone.
- **Agents** (several tool-using conversations, long prompts): a turn's first token comes sooner - the requests no
  longer wait in line for a whole answer, nor for a whole prompt read.
- **Checking that conversations stay apart:** `python tools/ds4/concurrent_check.py --clients 4 --turns 2` against the
  running server (`--url`, default `http://127.0.0.1:8080/v1`) sends that many conversations at once, each hiding a
  code of its own after a text they all share, and asks for it back (`--turns 2`: in a second turn). An answer naming
  another conversation's code is a leak (exit 1); one that misses its own is counted, and fails only with `--strict`.
  `--rounds N` repeats with new codes, `--stream` reads streamed answers.

#### A step's attention in one launch

In a step of several requests each layer runs every request's attention on its own: its window ring read into a
window buffer, its new KV rows finished and written to the ring, the compressor, the indexer, the sparse attention and
the output's rotation - several launches a request a layer. `MAYA_DS4_MULTI_ATTN` (on) gives each request's window buffer
a block of one shared buffer and runs the ring reads, the KV rows' finish, the ring writes, the sparse attention, its
output's rotation and q's rotation once for all the step's rows: one token each, verify windows of up to 7 rows, the
drafter's blocks. The compressor and the indexer still run a request at a time, and a verify window of 8 rows or more
keeps its own attention launch. Each row is computed by the same kernels with the same arithmetic - only which launch
computes it changes - so its logits are meant to be the same bits. It takes ~11 MB a GPU (the shared buffer and the
decoded selections of 16 rows) from the experts' room, and nothing without `--parallel`. `build/ds4_multi_attn_test`
(built by name) compares the two ways' launches on random caches bit for bit. An RTX 3090 + eight RTX 5060 Ti (`--tp 8`,
EXL3 3.5 bpw, `--parallel 2 --multi-check`, the expert cache off): the same logits bit for bit, and 2 x 200 tokens at
43.9 -> 49.3 tok/s in all without drafts, 52.0 -> 56.3 with them; through the server, two requests at once were
within the run-to-run spread.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_MULTI_ATTN` | on (1) | with `--parallel` above 1, a step's attention for all its requests' rows in one launch a step instead of one a request (the same bits); `0`: one a request, as before |
| `MAYA_DS4_TRUNK_HOST_TIMING` | off (0) | `1`: with `--parallel`, the host's time in each step of two or more requests together, without a profiler: every 50 steps one stderr line `ds4: trunk host timing n=50 pre_ms=.. launch_ms=.. sync_ms=.. tick_ms=.. gap_ms=.. rows=..` - the plan and the step's setup, the layers' launches, the wait for the GPU, the expert cache's tick, the time from the previous step's end to this one's start (the drafter, the sampler and the rest of the host; it counts an idle server's wait for a request too, so read it under load), and the mean rows a step. Nothing else changes |

#### Pieces, restore points and the parts check

A prompt read in pieces stops at each [restore point](#deepseek-restore-points-inside-a-prompt-opt-in-until-measured) it asks for, as a prompt read whole
does: a piece ends there, and tells the engine only of the prompt up to that point, so the state kept there is the one
a read up to it leaves. Between two points a long prompt's skip still counts from the next point, not from each piece.

`maya-ds4 --parts-check --ids ...` (tests; with `--parallel 2` another conversation read and stepped between the parts)
reads a prompt in one run and again in parts of one chunk of that run's own plan, and compares the two bit for bit,
with both reads' waits for Engram rows; the other conversation's tokens against its own alone are informational. In
that check, where the GPUs lend the prompt's buffers their expert slots (a GGUF's experts read in place), the room stays
lent from one part to the next (`DS4_PROMPT_KEEP_LEND=0`: handed back after every part), and a part's first chunk's
Engram rows are read while the part before it runs (`DS4_PROMPT_EG_AHEAD=0`: when the part starts). The server does
not read prompts this way: its pieces are the scheduler's above.

`DS4_ENGRAM_THREADS` sets how many threads read a prompt's Engram rows. Rows that are not in the page cache come from
the SSD, and the threads are its queue: on Linux the default is twice the hardware threads, at least 16 and at most 64
(a 16-thread host read real-text prompts about 21 % faster with 32 threads than with 8); on Windows 64. Rows already
in RAM need few threads, so it matters most for Engram tables on an SSD.

A prompt of one chunk (up to `--prefill-chunk` tokens: every short follow-up read) waits for all its Engram rows - both
tables, about 35 rows a token past the row cache - before its first layer runs. `DS4_EG_LATE=1` starts the layers at
once: the reader puts each table's rows out as soon as they are read, the first Engram layer's table first, and each
Engram layer waits for its own. The layers before an Engram layer run while its rows are read, and the second table's
rows arrive behind the layers in between. The same rows go in, so the answers are bit for bit the same; it pays where
the rows come from the SSD. Off (the default): unchanged.


## Drafting with DFlash2

`./maya.sh --setup --draft dflash2` downloads the drafter (0.7 GB,
[on Hugging Face](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF); its license is CC BY-NC-ND 4.0:
non-commercial use only) and passes it as `--dflash GGUF` in the config's `"args"`; NVIDIA GPUs and one AMD Ryzen AI
Max APU, one request at a time (`--parallel 1`). The setup offers it on RTX 30 / A100 and newer (sm_80): on Tesla V100s
it decoded slower than the MTP block, on one GPU and on two. On AMD it offers it on one Ryzen AI Max APU (Strix / Gorgon
Halo, gfx1151) - other AMD GPUs, and an APU beside a discrete card, keep the MTP block (not measured there). How much it gains also depends on the PC - where most experts come from RAM, checking
the drafts can cost more than they save (an RTX 3090 + 3060 with Maya-M, #127) - so the setup measures it there
([the speed calibration](#the-speed-calibration)).

A DFlash2 drafter made for GLM-5.3-Flash - a small block drafter that reads
the model's hidden states at five of its layers and drafts up to 7 tokens in one pass, with the model's own embedding
and head - takes the place of the MTP block: with it the engine does not load the MTP block. Each round it drafts a
block, one verify window checks the drafts, and the longest right prefix is kept with the model's own next token - the
same tokens as decoding one at a time.

On three GPUs or more the window is a pipeline: the GPUs work on consecutive tokens of the window at once (one host
thread a GPU issues the work), the drafter drafts while the window's first token is already running, each token's pick
is read as it leaves the last GPU, and the tokens after a wrong draft skip their work (their experts are not fetched or
computed on the CPU either) while the next round starts behind them. The slowest GPU paces every draft, so the split
search balances the GPUs' time there, not only their VRAM (`MAYA_GLM_SPLIT`, above).

On one GPU, and on two, the window is a batched pass instead, built for a decode whose CPU lane sets the pace: its
tokens in two groups whose layers interleave (the CPU answers one group's experts while the GPU runs the other's
attention), each layer's experts read once for the tokens that share them and split between two CPU pools - a second
one on the other socket with one GPU, the other GPU's pool with two - and the window's RAM-tier experts all on the
CPU. Two GPUs check at least one draft a round and up to four while the product of their confidences stays at 0.9
(there a window of two costs only ~1.25 lone tokens); one GPU checks the drafts above confidence 0.95, and none below
it (~1.55 lone tokens).

| Argument | What it does |
| --- | --- |
| `--dflash GGUF` | the drafter (`MAYA_GLM_DFLASH` the same); it sits on the GPU with the model's head |
| `--spec T` | a round's window at most T tokens: the token and up to T - 1 drafts (default: the drafter's block, 8; four drafts on two GPUs) |
| `--spec-min-p P` | the drafts stop at the first whose selector confidence is below P (default 0.5 on three GPUs or more, where a wrong draft costs little; 0.95 on one GPU; on two GPUs the product of the confidences instead, below) |

A request can set its own window and cut (for tuning, without a restart): `"strata_tune": {"spec": 6,
"spec_min_p": 0.5}` (and `"spec_n_min"`: drafts kept whatever their confidence, `"spec_cum"`: a cut on the product of
the confidences - two GPUs default to 1 and 0.9; `MAYA_GLM_DFLASH_MIN` / `_CUM` set them for every request);
`"spec": 1` decodes without drafting.

Maya-L, greedy answers to five prompts - explanation, code, a list, a short story, a question about a
20,000-character document - in tokens/s, each pair measured back to back. Nine GPUs (an RTX 3090 and eight RTX 5060
Ti, the CPU lane on):

| | explanation | code | list | story | document | all |
| --- | --- | --- | --- | --- | --- | --- |
| the MTP block (two runs) | 43.7 | 44.7 | 46.1 | 38.3 | 42.0 | 42.6 |
| DFlash2 (three runs) | 60.1 | 76.2 | 90.8 | 48.0 | 51.8 | **61.4 (+44%)** |

One RTX 3090 (the MTP block is not loaded on one GPU: plain decode), and the 3090 with one 5060 Ti:

| | explanation | code | list | story | document | all |
| --- | --- | --- | --- | --- | --- | --- |
| 3090, plain decode (two runs) | 16.4 | 15.7 | 15.6 | 16.4 | 14.0 | 15.8 |
| 3090, DFlash2 (two runs) | 19.4 | 20.6 | 20.2 | 17.1 | 16.4 | **18.8 (+19%)** |
| 3090 + 5060 Ti, the MTP block (three runs) | 20.9 | 21.3 | 21.9 | 16.7 | 19.4 | 19.7 |
| 3090 + 5060 Ti, DFlash2 (three runs) | 23.2 | 24.2 | 25.8 | 19.4 | 19.2 | **22.1 (+12%)** |

One Radeon 8060S (a Ryzen AI MAX+ 395, 108 GB of its memory for the GPU, every expert of unsloth's UD-IQ2_XXS in it;
there the MTP block drafts on one GPU, `MAYA_GLM_MTP_DECODE`), `./maya.sh --bench` (greedy, up to 256 tokens):

| | code | explanation | HTML | all |
| --- | --- | --- | --- | --- |
| the MTP block (three runs) | 27.6 | 25.3 | 29.3 | 27.4 |
| DFlash2 (three runs) | 30.5 | 26.5 | 32.5 | **29.8 (+9%)** |

Prompts are read at the same speed with either (153-162 tok/s at 2K and 8K tokens). The speed calibration there
(sampled, after an 8,192-token document): 21.9 against 23.0 tok/s (+5%, at the 5% it needs: run to run it can keep
either), 87% and 91% of the drafts accepted. With the
prompt read token by token (`MAYA_GLM_NO_PREFILL=1`), decoding with and without DFlash2 (`"spec": 1`) gave the same
text on three prompts of 384 tokens, twice each; with the prompt path on, two reads of one prompt can part already
(it borrows the pool's slots), with or without a drafter. `glm_dflash_test` passes there (0 of 7 picks differ, the
hidden states' cosine 0.9947 or more).

### The speed calibration

When the setup drafts with DFlash2 - and once, at the first start after an update, for a config that already drafts
with it - Maya measures it on your PC against the MTP block (one GPU: against decoding without drafting - on a Ryzen
AI Max APU that is the MTP block's one-GPU decode, `MAYA_GLM_MTP_DECODE`) and keeps
the faster. It loads the model twice, the same config without and with `--dflash`. Each time it reads a long document
(about 8,000 tokens, the depth of a real conversation) and answers once to warm up - not counted - then answers fresh
questions about it, sampled as the dashboard samples (the same questions and seeds both times), until about 1,500
tokens are written. The sustained speed - all those tokens over all the time spent writing them - decides: DFlash2
stays only when it is more than 5% faster. It takes 5-20 minutes and shows each step as it goes. The result is kept in
the config (`installer.speed_calibration`); `./maya.sh --speed-calibration` measures again (new GPUs, more RAM).
DeepSeek-V4.1's and MiniMax-M3.1's DSpark drafter gets the same check against decoding without drafting (10-30
minutes), on the three kinds of text Maya writes: fixed chat requests (at the config's thinking level), code and tool
calls (a file written through a tool; thinking off, so the tokens measured are the code), about 380 tokens of each
with a fixed seed per request. Drafting can double code and tool calls and still slow plain chat, so each kind counts
alike: the combined speed is the same number of tokens of each kind over the time they take, and the drafter stays
only when that is more than 5% faster. The config keeps each kind's speeds beside the result.

You can also choose yourself and skip the measuring: the setup asks first (m = measure, y = draft with the drafter,
n = no drafting), or pass `--drafting on` / `--drafting off` (`--drafting measure` measures; with `--yes` the setup
measures). Your choice is kept in the config like a measured result, so a start does not measure by itself.
`--no-speed-calibration` is the same as `--drafting on`.

The measurement wants the GPUs to itself. A measurement Maya starts on its own (the setup's, or once at a start) is
skipped on a GPU with more than 1 GiB of memory in use, and runs at a later start. One you ask for by name -
`--speed-calibration`, `--drafting measure`, `--calibrate` - also runs when what is in use can be a display's and the
desktop's (at most 1.5 GiB a GPU), with a warning that says how much: a GPU that drives a display holds some memory
itself, and it used to be read as another model still loaded (#794). It still refuses when another Maya model is
loaded on those GPUs (a Maya engine in the GPU's process list) or more memory is in use: stop that first.

## DeepSeek: small-prompt path selection

DeepSeek can read a small prompt through the streamed GPU flow or through repeated 16-token windows. It measures
transfer and CPU rates at load, then updates its predictions from completed reads. Flow timing corrections stay within
the size class that produced them: 2-31, 32-127, 128-511, or 512 and more tokens. An unmeasured class uses the initial
calibration, so a slow tiny warm-up does not inflate a larger prompt's flow estimate. Windows remain available when
predicted faster; reads of at least 2,048 new tokens use flow when that path is available.

The same holds for how widely a prompt's tokens spread over the experts VRAM does not hold, which sets how many bytes
each path is predicted to move: it is learned per size class from reads under 2,048 tokens, and an unmeasured class
takes the nearest measured one's. A long first prompt therefore no longer changes the estimate for the short turns
after it. Both sets of numbers are kept in `lane-times.txt` beside the model's pack, so the next start begins from what
this PC measured (delete the file to measure again; `DS4_LANE_CAL=none` keeps nothing). Experts in RAM copies that the
flow sends to the GPU from where they lie (`DS4_FLOW_COPY_DMA=1`, or pinned RAM slots) are predicted at the DMA's
measured speed, not at the speed of the copy into staging they skip.

This learning is automatic. `./maya.sh --calibrate` separately tunes GPU grouping and CPU threads under the config's
memory policy. The Models page's **Experts VRAM does not hold** choice remains unchanged: **Auto** copies them when
they fit, **From the files** leaves them file-backed, and **In RAM** copies as many as the budget permits.
`DS4_PATH_PICK=0` is a diagnostic override that selects flow and skips the startup path calibration. It is not needed
to enable size-local feedback, and it is not a universal tuning recommendation.

## DeepSeek: the PCIe lane

While answering, a token's routed experts that VRAM does not hold were all computed on the CPU (the CPU lane). Now,
as for GLM, some of them can go to the GPU instead: read into pinned memory, copied into a few staging slots on the
GPU and computed there, while the CPU computes the rest - so both finish together. How many is decided for every token
from this PC's own measured times: the CPU's time for an expert of the layer's format, the time to read and copy one
to the GPU, the GPU's own time, and whether the experts are in RAM or must come from the SSD. A PC with a strong GPU
link and a weaker CPU streams more; a fast CPU with a slow link streams little or nothing (its GPUs then keep their
slots for experts). Each GPU streams its own layers' experts over its own link; an integrated GPU (Strix Halo) reads
them from pinned memory where they lie when that measured faster. The times are measured at the first start and kept
in `lane-times.txt` beside the model's pack; later starts check them in a few milliseconds, and decode times both lanes
again under load. Both lanes share the PC's memory, SSD and cores, so while answering the first tokens it also checks
that streaming really is faster here, taking turns with the CPU lane alone (separately for tokens whose experts are all
in RAM and tokens that read some from the SSD); where it is 3% slower or more, it stops streaming and the times file
keeps that verdict - a tie keeps streaming (#697). It applies while answering, not while reading the prompt. That check times each layer's
lanes; a second one (v1.1.25, #329) times whole tokens - runs of 8 with streaming allowed and without - because the
streamed experts' trips through the host memory can slow the rest of a token, which no layer's own timing sees; where
whole tokens are 3% slower or more with it, streaming stops (kept for the next start too); a tie keeps it.

With one discrete NVIDIA GPU, on Linux or Windows (a single GPU, no helper GPU - where this path was measured; AMD
and several GPUs keep v1.1.27's path unless the settings below are set to 1, and the start's log says which path
it took; on Windows the copies are pinned by need, see `MAYA_DS4_PIN_BY_NEED`), and only where experts actually stream from RAM (v1.1.30, #496: the start's timing finds that streaming beats
the CPU lane for some number of a token's experts; where the CPU lane is as fast - a large GPU beside many cores - the
path ends after the timing, and from the next start on it is off from the beginning, its VRAM left to experts, while
`lane-times.txt` keeps that verdict; delete the file to measure again; `DS4_STREAM_WIN=0 DS4_LAND=0 DS4_STREAM_ZC=0`
keep v1.1.27's path anyway): where the CPU lane's experts are copied into RAM (`--mmap-experts auto` when they all fit, or `off`) on one
NUMA node, the copies are pinned and mapped, and the GPU pulls a streamed expert straight from
its copy: it is no longer read into the pinned staging first, so it crosses the RAM once instead of three times and
takes none of the CPU's cores. With DSpark, most of the answer is decoded in verify windows of several tokens; their
experts stream too (up to 16 a layer), not only a single token's. A streamed expert then stays in VRAM: it lands in
one of the layer's recent slots (32 a layer, taken from the profile's coldest VRAM experts) and serves the next
windows. The stream lane's time is measured on the GPU itself. On an RTX 3090 + Ryzen 5 5600X with Maya-XS:
`--bench` decode 12.9 -> 27.8 tokens/s; after a 128K / 256K prompt 14.0 -> 23.2 / 15.9 -> 26.1; prompts unchanged.
On Windows 11, RTX 3090 + Ryzen 7 5800X + 128 GB with Maya-XS and `--mmap-experts off` (on 128 GB the auto copy's
margin leaves the experts in the files): `--bench` decode 14.4 -> 20.7 tokens/s with this path (9.1 with the
experts left in the files); all 101 GB of copies pinned in 3.3 s.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_STREAM` | on (1) | `0`: every expert VRAM does not hold on the CPU, as before |
| `DS4_STREAM_TOKEN_AB` | on (1) | `0`: the per-layer check alone decides, as in v1.1.24 |
| `DS4_STREAM_TIE` | by the GPUs: one GPU `keep`, a layer split `off` | when decode's checks measure the lane within 3% of the CPU lane alone: `keep` streams on, `off` turns the lane off and the times file keeps it for the next start (#956). If decode got slower after an update on a layer split, `MAYA_DS4_STREAM=0` is the quick test |
| `DS4_STREAM_ZC` | on with one NVIDIA GPU (Linux or Windows) where experts stream | `0`: copied experts pass the pinned staging, as before (the GPU does not pull them in place) |
| `DS4_STREAM_ZC_ALL` | off (0) | with `DS4_STREAM_ZC=1` and the baseline PCIe lane allowed: after an expert copy is actually pinned, an ordinary one-token route whose picks all have pinned, device-readable copies streams every non-VRAM pick instead of using the measured split. It never overrides a persisted device `lane=off` or changes pre-placement allocation; without usable ZC it is inert. Uncovered routes, the CPU-only/fallback A/B arms, and DSpark verify-window eligibility stay as before; the experimental device-lane decision is not persisted |
| `DS4_STREAM_ZC_NOWAIT` | off (0) | with `DS4_STREAM_ZC_ALL` active: an ordinary one-token layer whose every possible non-VRAM expert has a pinned copy skips the empty CPU response and its wait. Partial layer coverage, the whole-step CPU A/B arm, forced routes, helpers, tensor-parallel/drafter layers, skip policies, and DSpark windows keep the original behavior; without active ZC-all this setting is inert |
| `DS4_STREAM_WIN` | on with one NVIDIA GPU (Linux or Windows) where experts stream | `0`: verify windows do not stream (a single token's experts only, as before) |
| `DS4_STREAM_SLOTS` | 16 | a verify window's streamed experts at most, a layer (1-16) |
| `DS4_LAND` | on with one NVIDIA GPU (Linux or Windows) where experts stream | `0`: a streamed expert does not stay in VRAM, and a GGUF gets no recent slots |
| `DS4_STREAM_ONE_WARM` | on (1) | where the RAM copies hold at least half of the CPU lane's experts, the one-GPU path (`DS4_STREAM_WIN`, `DS4_LAND`, `DS4_STREAM_ZC`) stays on only if the PCIe lane's timing streams some experts that are all in RAM; else it ends after the timing and the next start places the experts without the recent slots (`lane-times.txt` in the pack keeps it; delete it to measure again). `0`: a split of experts read from the disk keeps the path too, as in v1.1.57 (#920) |
| `DS4_RECENT` | 32 (a GGUF: with `DS4_LAND`) | the recent slots a layer (VRAM slots taken from the profile's coldest experts) |
| `MAYA_DS4_RECENT_FIT` | off (0) | `1`: a layer whose VRAM slots cannot hold the whole `DS4_RECENT` set beside one profile expert and the cache's spare (it gets no recent slots at all otherwise - on the 2.25bpw EXL3 DeepSeek pack with its profile, the 2.5-bit layers keep 18-34 slots, so ten of them have none) keeps as many recent slots as leave one of each; `2`: also the placement gives each layer its recent set, one profile expert and the spare first, then the slots past them by the profile experts they add (where that does not fit: as `1`). Each profile expert that leaves VRAM for a recent slot keeps a copy in RAM: the start's `DS4_RECENT_FIT` line says how many and about how many GB (2.7 / 3.5 GB on that pack). Only which side computes an expert changes, so the answers can differ in the last bits. Not on an EXL3 lender's layers (`DS4_EXL3_LEND`) or the drafter's |
| `MAYA_DS4_PIN_BY_NEED` | off (0); on for Windows' one-GPU path | where the system cannot lock every expert copied into RAM for the GPU (Windows locks about half the RAM): `1` pins them a layer at a time, the layers whose copies the routing profile uses most first, until a pin fails or `MAYA_DS4_PIN_GB` is reached; the GPU pulls those in place, the rest go through the staging. Without it a pin that fails leaves every copy to the staging (an RTX 3090, Maya-XS, 101 GB of copies held to 50 GB pinned: decode 16.3 -> 20.3 tokens/s; all of them pinned: 29.0). A GPU that does not address registered memory at its host address (Windows' WDDM) takes its mapped address, with one GPU |
| `MAYA_DS4_PIN_GB` | 0 (no cap) | with `MAYA_DS4_PIN_BY_NEED`: pin at most this many GB of the copies |

The engine's decode summary (`streamed to the GPU: N`) and the `pcie=` key of its STAT lines (experts a token
streamed) show it at work; the start's log prints each format's times and how many of a token's experts it streams.

With several GPUs, where the CPU lane's experts are copied into RAM (two NUMA parts) and prompts run in chunks, the
copies are pinned at load as well, and the prompt path copies a GGUF's expert to the GPU straight from them: no pass
through the CPU's staging first, which only gathers a tensor-parallel member's columns of the down. The load says
`the copied experts pinned (N GB in S s)`; where the pin fails it says so, and the prompt path stages them as before.
On an RTX 3090 + 8 RTX 5060 Ti (`--tp 8`, orcarouter's Mix-256G, 125 GB pinned in 50-110 s) a 16K prompt 406 -> 595
tokens/s.

| Setting | Default | |
| --- | --- | --- |
| `DS4_COPY_PIN` | on (off on Windows with multiple NVIDIA GPUs) | `0`: the copies are not pinned; the prompt path stages every expert through the CPU, as before. `1`: forces pinning on everywhere, including Windows with multiple NVIDIA GPUs (#918, #1774) |
| `MAYA_DS4_PIN_LAST` | on with NVIDIA on Windows, else off | `1`: the copies are pinned at the end of the load, after the engine's own pinned buffers (prompt staging, the CPU lane's rings), and only while `MAYA_DS4_PIN_ROOM_GB` more can still be locked - else they stay unpinned and the prompt path stages them, as when the pin fails. Windows caps what one process may lock; pinning 131.8 GB of copies on a 160 GB PC left too little for the staging and the start failed (#589). `0`: pinned as the experts are copied, as on Linux |
| `MAYA_DS4_PIN_ROOM_GB` | 1 | with `MAYA_DS4_PIN_LAST` and Windows `DS4_STORE_PIN=1`: the room left lockable for what the engine pins later (held by a single sentinel during store preload) |
| `DS4_COPY_FAIR` | on (with RAM copies) | `0`: the copy budget takes the experts in one global most-routed order, as before. On: each layer's most-routed experts interleave round-robin, so the budget covers every layer once before it deepens any - a token crosses every layer, and a colder layer with no copied expert at all disk-reads on each of its picks (measured on 2x RTX 3080 + 96 GB RAM, a 155 GB GGUF with 61% of the CPU-lane experts copied: long generations about 3x faster with the fair interleave than over the global order). |

## DeepSeek: long prompts read without the second half's work

DeepSeek-V4.1-Flash's layers 20-39 see the earlier tokens of a prompt only through what layer 20 keeps of them (its
compressed KV and index keys), and each of them looks back one window of 128 tokens. So for the answer and for what the
decode keeps, those layers need their full work only on the last ~2,700 tokens of a prompt: before that, layer 20
computes just what the later layers read, and layers 21-39 do nothing. The answers are the same (up to the order the
experts' outputs are added in), long prompts are read faster, and the experts are read as before. DeepSeek's own
serving goes further and runs layers 20-39 on the last 128 tokens only, which shifts the answers a little; `2` does
that. It applies to prompts of ~3,700 new tokens or more, on one GPU (several GPUs read prompts as before).

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_PROMPT_SKIP` | on (1) | `0`: every layer on every token of a prompt, as before; `2`: DeepSeek's own (the last 128 tokens only) |
| `"fast_prefill"` (config), `--fast-prefill on\|off` | off | (the dashboard's Models page: Fast prompt reading) the skip as a per-layer cone (`DS4_YOCO_CONE=1` in the engine's environment): each layer past the skip's first leaves out the rows the layers after it cannot reach, and it starts at any prompt length. The same sums, but a kernel's choice goes by its row count, so the bits - and an answer - can shift slightly: opt-in. On a Ryzen AI Max APU (Radeon 8065S), DeepSeek Maya-XS prompt reading with it on vs off: about +14% at 2K, +12% at 8K, +3% at 32K |
| `"mixed_gpus"` (config), `--mixed-gpus on\|off\|helper\|split\|N` | measured once (Linux, AMD GPU + NVIDIA card) | **Experimental, Linux only.** DeepSeek and GLM (GLM-5.3, GLM-5.3-Flash) on an AMD GPU (HIP) with an NVIDIA card in the same PC: one switch, the layout that suits the model. The setup compiles the card's engine by itself (`build-cuda/`, and for GLM the AMD GPU's helper program `build-hip/maya-glm-helper`), and the first attended start measures the decode speed on the AMD GPU alone and on both, and keeps the faster - GLM-5.3 (744B) is not measured and starts on the AMD GPU alone, `--mixed-gpus on` turns both on (its helper can stall for seconds to minutes while the AMD driver re-validates the large shared RAM range) (DeepSeek runs on both until then; `installer.mixed_gpus_calibration`; `--speed-calibration` measures again); the dashboard and the log then say "AMD + NVIDIA". DeepSeek - `helper` (`"mixed_mode"`, the default): the AMD GPU runs the whole model, the card holds its most-routed experts and computes them for decode and prompts (every request runs this way); `split` (or a layer count N): the card runs the first layers - long prompts read faster still, decode about the same, and a request with pictures, log-probabilities or ablation runs on the AMD GPU alone. GLM: the card leads (attention, cache, MTP drafting, its hot experts) and the AMD GPU computes the other experts in place. Where the experts live: the ones the card does not hold stay in ordinary system RAM (pinned shared memory both programs map), not in the APU's BIOS VRAM carve-out - one copy of the model, only activations cross between the GPUs, and no large BIOS VRAM reserve is needed (on an APU the carve-out and system RAM are the same physical memory). Radeon 8065S + V100 32 GB: DeepSeek Maya-XS decode +6..+18 %, prefill +11..+14 %; GLM-5.3-Flash decode +14..+21 %, prefill +91 % to about 3x; GLM-5.3 (with `--mixed-gpus on`) decode about +35 %, prefill about 5x. Answers can be worded slightly differently from one GPU alone (the card sums in FP16). Off: `--mixed-gpus off` (or `"mixed_gpus": false`) - the AMD GPU alone. With `--parallel` above 1, on Windows, or without a second maker's card: as before. On an Intel build (`"backend": "intel"`, GLM Maya-XS) `"mixed_gpus": true` is opt-in and nothing is measured: an Intel card leads - or several by the layer split, a helper program a card - and `"helper_exe"` names the program (a HIP build's `maya-glm-helper`), `"helper_gpu"` the first helper's AMD GPU; with fewer AMD GPUs than cards, or with `--parallel` above 1, the model runs on the Intel cards alone and the start says why. |
| `"mixed_helper_experts"`, `"mixed_helper_cpus"` (config) | `"hot"`, not set | DeepSeek's two-GPU `helper` layout (Linux, AMD GPU + NVIDIA card). `"mixed_helper_experts": "cold"` is for an AMD GPU whose VRAM does **not** hold every expert (a discrete card smaller than the model): the NVIDIA card then holds the experts that come after the AMD GPU's own in the same usage order and computes the picks the AMD GPU's CPU lane would compute, instead of the most-routed ones that the AMD GPU holds too (`"hot"`, right for an AMD GPU that holds the whole model). `"mixed_helper_cpus": "14,15,30,31"` runs the card's engine on those CPUs only: its threads spin while they wait, and on the same cores as the AMD engine's CPU lane they halve decode. Measured on a Radeon AI PRO R9700 32 GB + RTX 3090 Ti, Ryzen 9 9950X, UD-IQ1_M pack (numbers in the pull request). With `"hot"` on such an AMD GPU the engine takes the card's sums through the service thread (correct; slower than the AMD GPU alone unless the card's engine has CPUs of its own). |
| `MAYA_DS4_RHELPER_TP` | off | `1` (with `"mixed_helper_experts": "cold"`): the NVIDIA card also takes the experts of **tensor-parallel** layers (`--tp 2` on two AMD GPUs) that the group's VRAM leaves over - without it a tensor-parallel layer keeps all of them on its CPU lane and the card helps only the layers of one GPU. The card's sums go through the lead's service thread into the CPU lane's answer, which the group already adds once, so nothing on the AMD GPUs waits on the shared block (each member only maps the requests). A recent VRAM slot never takes an expert the card computes, and `MAYA_DS4_MOE_LATE_PART` stays on (the answer is whole when its sequence is published). One conversation at a time, as every `helper` layout. Measured on two Radeon AI PRO R9700 (`--tp 2`) + RTX 4090, 2x Xeon E5-2696 v3, DeepSeek-V4.1-Flash EXL3 2.9 bpw: decode 46.7 against 40.1 tok/s (+16%, four runs) with the AMD engine kept off `"mixed_helper_cpus"` (taskset), +5% with the two engines on the same cores; prompt reading unchanged; `DS4_RHELPER_CMP=1`: 5 of 22,037 sums off by more than 1e-3, all rounding. |
| `MAYA_DS4_YOCO_TP` | off | `1`: the skip also for one tensor-parallel group that holds every layer and reads its prompts on the flow (`DS4_FLOW_TP=1`), its rows cut anywhere in a chunk as on one GPU (off the flow a group skips already) |
| `MAYA_DS4_DSPARK_CUM` | 0.5 | DSpark drafting: a draft is verified only while the chance that it and every draft before it are kept (the product of their confidences) stays at least this, so a window whose later drafts would likely be lost is not verified whole. The same tokens; a Radeon 8065S with Maya-S decoded 12.04 -> 12.82 tok/s (+6.5%). `0` = off (only each draft's own floor, `--dspark-conf`); a request's `strata_tune` `spec_cum` sets it for that request |
| `MAYA_DS4_FLY_WINDOW` | off (0) | **changes the answers**: approximate speculative verification after FLy ([arXiv:2511.22972](https://arxiv.org/abs/2511.22972)). `1` or `2`: when a verify window's draft is rejected it is kept anyway if the next `1` / `2` drafts of the window match what the target picks at their rows (rows the same forward pass already computed, with the kept draft as their context) and the draft passes the target's guard on its own row (`MAYA_DS4_FLY_TOPK`, `MAYA_DS4_FLY_MIN_P`); a rejection with fewer than that many drafts after it stands, and kept rejections chain. It applies to `verify` and `verify_multi`, greedy and sampled. More drafts are kept a window, so more tokens a step, at the price of tokens the exact rule would have rejected. `0` or unset: the exact rule, no extra work |
| `MAYA_DS4_FLY_TOPK` | 8 | with `MAYA_DS4_FLY_WINDOW`: the kept draft's rank on its row (the logits strictly above its own) must be below this; `<= 0`: no rank check |
| `MAYA_DS4_FLY_MIN_P` | 0.02 | with `MAYA_DS4_FLY_WINDOW`: the kept draft's probability on its row must be at least this share of the row's largest (at the request's temperature, 1 when greedy; raw logits, no penalties or `logit_bias`); `<= 0`: no check. With both checks off nothing stops a token the target finds wild |
| `MAYA_DS4_FLY_STATS` | off (0) | `1` (with `MAYA_DS4_FLY_WINDOW`): every 256 verify windows one stderr line with `windows`, `drafts`, `fly_deferred` (rejections kept) and `fly_rejected` (windows that still ended on a rejection) |
| `MAYA_DS4_LOOKUP_TRUST` | on (1) | with the prompt lookup (`--suffix-draft`) beside DSpark: a lookup whose match is long (12 tokens or more) and whose windows of that match length measured holding (90% of their drafts) is verified alone, DSpark's draft not made that round (`verify()` seeds the drafter with the kept tokens as after any window); its round counts in the policy with the draft's measured time added. Greedy, decode tok/s vs the lookup off, code / tool calls: Gorgon Halo Maya-S +17% with it, +14% without; 3x V100 `--tp 2` Maya-XS +7.2% / +1.6%; 1x V100 + RAM +10% / +11%; chat within +-2% either way. `0`: every round drafts first; a request's `strata_tune` `lookup_trust` (0/1) sets it for that request |
| `MAYA_DS4_PARALLEL_LOOKUP` | on (1) | per-slot prompt lookup under `--parallel` (`--suffix-draft` beside DSpark): extends matched DSpark prefixes when continuation acceptance clears the batch's measured marginal row cost, backing off low-hit buckets and fading back toward prior on skipped matches. `0`: restricts prompt lookup to a lone active request; `DS4_PARALLEL_LOOKUP=0` works too |
| `MAYA_DS4_DRAFT_COST` | off (0) on non-HIP; on on HIP when all experts are GPU-resident | Default off on non-HIP builds; on HIP builds defaults on when all experts are GPU-resident (`cpu == 0 && ram == 0`) and off otherwise. Explicit `0` or `1` always overrides. When enabled, sizes DSpark's window by what a verified row costs on this PC, in place of the cut above. Of the drafts above their own floor (`--dspark-conf`), a round verifies as many as commit the most tokens a millisecond: the chance each draft holds (its confidence, moved towards what drafts of that confidence at that position did) against the measured round time of a window of that many rows, kept apart for contexts under 8K, under 64K and longer. A round far slower than its size is known to take (a stall, a cold read) counts as twice that at most; a size measured in a slow stretch, or not yet, is tried again when its drafts are likely to hold. With `--parallel` the windows of a step are planned together at the measured time of a step of that many requests by its rows in all: one request's extra rows are charged for the time they add to the others, and a request whose drafts are likelier to hold may take more than its even share of the 16 rows. The same tokens: every draft is still verified, only how many are verified changes. A request's own `spec_cum` keeps the fixed cut for it. The engine log gives the measured costs after each request (`draft cost (DS4_DRAFT_COST)`); `DS4_DRAFT_COST=1` works too |
| `DS4_DSPARK_LAZY` | on (1) | DSpark drafting: the drafter's head, markov steps and confidences run only for the rows the round's cut (`--dspark-conf`, `MAYA_DS4_DSPARK_CUM`, `DS4_DSPARK_MAX`) can still keep, in up to three steps, the cut checked on the host after each; a head on one device only (a tensor-parallel head group and `DS4_DSPARK_DUMP` run every row). The same drafts and tokens. `0`: every row, as before |
| `MAYA_DS4_DRAFT_MAX` | off (0) | opt-in cost gate under `--parallel`. `N` (1 or more): at most N conversations draft in a step; with more wanting a draft the round drops every draft (a token of each), as it already does when no drafter group fits one pass. On a TP4 host with a CPU lane, drafting in groups gained 38% at one conversation but cost 8-21% aggregate at 4-8 conversations; `3` (the conversations one DSpark pass of 3 holds) kept the 1-2 conversation gain and restored the 6-8 conversation throughput to the drafting-off level |
| `--suffix-draft` (maya-ds4) | 3 (on, NVIDIA and AMD) | (the dashboard's Models page: Prompt lookup) prompt lookup beside DSpark: where the answer repeats earlier context (code edits, quoted text), a round verifies the tokens that followed that earlier occurrence (up to 15, past DSpark's block) instead of DSpark's drafts, when its first token agrees with DSpark's and the measured round times and acceptance say it commits more tokens a millisecond. The same tokens (greedy: identical; sampled: every token still the model's own draw). 9 GPUs (RTX 3090 + 8x RTX 5060 Ti), Mix-256G, `--tp 8`: whole-file edits 84 -> 111 and 96 -> 144 tok/s, ordinary answers unchanged. Without DSpark (`--dspark none` or `off`, or a round after DSpark's drafts all fell below their confidence) the lookup's drafts are weighed against a plain step the same way: EXL3 3.5 bpw, `--tp 8`, no DSpark, a whole-file edit 48 -> 166 tok/s, a JSON list 57 -> 154, prose unchanged. The value is the shortest match it proposes from; `--suffix-draft 0` turns it off; a request's `strata_tune` `suffix_draft` (0/1) sets it for that request. On AMD its long verify windows (up to 16 tokens) do not always give the same bits as the short ones, so a greedy answer can take another word at a near-tie (the same quality); a Strix Halo with DSpark: a whole-file edit 46 -> 58 tok/s, ordinary answers unchanged |

## DeepSeek: the link between two engines

With `--mixed-gpus split` both engines run on the same PC. The launcher keeps their TCP link on `127.0.0.1`.
For a split across PCs, set both addresses on the engine running `--part-serve`, or leave both unset.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_POOL_BIND` | all IPv4 interfaces | Local IPv4 address to listen on, e.g. `192.0.2.2`. The front connects to this address with `--remote-part`. |
| `MAYA_POOL_PEER` | any front | Source IPv4 address of the front as seen by the part, e.g. `192.0.2.1`. The part closes other connections and keeps listening. |

Use numeric addresses, not host names, `0.0.0.0` or `255.255.255.255`. An incomplete or invalid pair stops the
listener from starting. The address check neither authenticates the front nor encrypts the link; use a trusted network.

## DeepSeek: which way a prompt goes, and its buffers

With every layer's experts on the flow (a GGUF's, read in place), a prompt goes through the chunked pass or through
windows of 16 tokens by a timing prediction: this run's measured speeds, what earlier prompts took and what the page
cache holds. The two paths round differently, so the same prompt can take the other path in another run and give other
logits. `MAYA_DS4_PROMPT_PICK=length` decides by the prompt's length alone (the chunked pass from 96 tokens, windows
of 16 below), so a prompt always takes the same path, and the load no longer times the paths. It is opt-in until it is
measured.

A process's first cuBLAS products pay the library's start, and the first prompt through the chunked pass paid it. The
engine now pays it at load, on a thread of its own, while the first person still types: the pass's kinds of product on
zeros in the prompt buffers, which stay zeros, so the answers are the same. A prompt that comes first waits for it,
never longer than its own first products would have taken; a picture waits for it too (it may borrow those buffers).

Where the chunk's buffers do not fit the GPUs, the load no longer fails: the chunk is halved (down to 256 tokens), and
below that prompts run in windows of 16. The log says which.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_PROMPT_PICK` | the timing pick | `length`: the chunked pass from 96 tokens, windows of 16 below; `length:N`: from N tokens (opt-in until measured) |
| `MAYA_DS4_PROMPT_WARM` | on | `0`: the first chunked prompt pays the GEMM library's start, as before |
| `DS4_RING_MB` | by the link | the prompt path's staging ring a GPU (MB). Unset: sized at load from the GPU's measured host link - batches (a quarter of the ring each) of about 10 ms of it - one expert where the link takes 1 ms or more for one and runs under 8 GB/s (3x V100 on PCIe 3 x16 with 12.7 MB EXL3 experts: the link-sized batch read 2K / 8K / 32K prompts +2 / +4 / +2% faster than one a batch; its ring's room comes out of the VRAM experts, so on an EXL3 pack the sums' order and the answers can move slightly, the quality vs the full-precision model the same - KLD within noise; `MAYA_DS4_RING_FAST_LINK=0`: one expert on any link that takes 1 ms, as before) - at least one expert, at most the 400 MB it was before and 1/16 of the GPU's VRAM room for experts, so a slow link (PCIe Gen2) waits less for each batch and a fast one keeps 400 MB (the log's `prompt ring` line); `auto`: from each GPU's VRAM room for experts at load, 64 MB a GB of it, 400-1200 MB - more of a prompt's likely experts queued early where the GPUs cannot hold them, for that much VRAM less for experts (opt-in until measured) |
| `MAYA_DS4_SPEC_HEAD` | on | where a GPU's ring holds less than half a layer of its streamed experts, a prompt chunk of more rows than `DS4_SKIP_UNPICKED_ROWS` copies a layer's first experts (as many as the ring holds) before the layer's routing, then only the picked ones - the link busy through the layer's attention instead of idle (3x V100, EXL3 2.9 bpw, tensor parallel 2 + one GPU: 2K / 8K / 32K prompts +3 / +7 / +7%). The same experts' sums: the same answers. Copies from pinned RAM only (experts read from the files keep waiting for the routing). `0`: wait for the routing, as before (the log's `prompt copies` line says where it runs) |
| `MAYA_DS4_READAHEAD_PICKED` | off (0) | `1`: where a prompt chunk copies only the streamed experts its rows picked (`DS4_SKIP_UNPICKED`; on HIP whenever experts are read from the model's files), the read-ahead of their file regions waits for each layer's routing and advises only the experts the copies will read - instead of every streamed expert of the layer read from the files, picked or not (2x RX 7900 XTX + 8060S helper, EXL3 2.68 bpw from a USB4 SSD: a 513-token read copied ~7.4 GB while the disk read 11-13 GB). The same copies: the same answers |
| `MAYA_DS4_DRAFT_SPREAD` | on | with `MAYA_DS4_DRAFT_DEV` unset, a tensor-parallel drafter group and the experts not all fitting the GPUs: the DSpark blocks spread over the group's members, the lead the fewest (3 blocks on a pair: 0,1,1) - on the lead alone they take its room while the other members' goes unused (3x V100, EXL3 2.9 bpw: 2K / 8K / 32K prompts +4 / +2 / +3% on top of the spec head, decode the same; with the spec head and the fast-link ring +13 / +13 / +11% over neither). Placement only, but the experts in VRAM set the order of their sums (an EXL3 pack, or GGUF without `MAYA_DS4_LANE_PARITY=1`), so the answers can move slightly, the quality the same (KLD within noise). Elsewhere (one GPU, layer splits, every expert fitting) nothing changes (the log's `DSpark blocks spread` line says where it runs). `0`: all on the lead, as before |
| `MAYA_DS4_SETTLE_MS` | 0 (off) | after a chunked prompt, the expert cache learns from the prompt's picks (as it does from windows) and moves the hottest of them into VRAM in rounds of its usual swap rule, for at most this many ms, so the decode that follows finds them on the card; the first answer token comes that much later. Placement only, as the cache's own moves (opt-in until measured) |

## DeepSeek: long prompts on a layer split (`DS4_SPLIT`, several GPUs)

With the layers split across GPUs (one GPU a group) a prompt runs as a relay: a chunk goes through the first GPU's
layers, then the next GPU's. Four settings help that path when the experts sit in RAM; each is off by default.

- `DS4_FLOW_COPY_DMA=1`: a streamed expert whose RAM copy is pinned is DMA'd to the GPU from that copy - from one part,
  or, where the copies are split across the CPU sockets' memory (2 NUMA parts), each matrix's rows from the part that
  holds them (a layer on one GPU; tensor-parallel members keep the staging). One GPU too: see the table.
  Without it only MXFP4 experts went that way; the GGUF low-bit experts (IQ2_XXS, IQ3_S, ...) were first copied by a
  reader thread into the pinned staging, about 2.7 GB/s a GPU on PCIe 3.0, which the four GPUs waited on. The same bytes.
  Two sockets (two Xeon E5-2697 v2 + 2x RTX 3090 on PCIe 3.0 x16, Maya-S, a layer split): fresh prompts of 326 / 602 /
  1,638 tokens 7.6 / 9.0 / 11.5 -> 6.7 / 7.5 / 9.8 s, the stream at the link's ~11 GB/s instead of ~7.8.
- `DS4_YOCO_FLOW=1`: the prompt skip of the layers after the YOCO source (`DS4_YOCO`) also on a layer split whose groups
  read the prompt on the flow; the cut is at a chunk's start. It changes the answers as little as the skip does on one GPU.
- `DS4_CHUNK_AUTO=1`: a prompt's chunk is `n / (DS4_CHUNK_PER_GROUP x groups)` rows, rounded up to 16, at least
  `DS4_CHUNK_AUTO_MIN` and at most `--prefill-chunk`. A prompt that fit one chunk ran the groups one after another;
  smaller chunks keep every group busy. Only with more than one group. `DS4_CHUNK_MIN` is still the windows threshold.
  The chunks' boundaries move, so the answers can differ slightly from a run without it (as another `--prefill-chunk` does).
- `DS4_AI_RUN` (on by default since v1.1.55; `0` turns it off): the indexer's slabs sized by the keys this prompt has, not by `--max-context`. A large context split
  every prompt's indexer into many small slabs; now a prompt gets the rows a context of its own length would (the same
  GEMM shapes, fewer launches). Its buffers take room for 128 rows: at 512K about 2-3 experts of VRAM a GPU.

| Setting | Default | |
| --- | --- | --- |
| `DS4_FLOW_COPY_DMA` | off (0); on for `--mmap-experts auto`'s part copy | `1`: on the flow, an expert with a pinned RAM copy is DMA'd from that copy, any format - one part, or each matrix's rows from its NUMA part where the copies are split across sockets (a layer on one GPU) (the same bytes); `0` (or unset outside `--mmap-experts auto`'s part copy): the readers copy it into the pinned staging first. Worth turning on with AMD: one RX 7900 XTX beside 128 GB of dual-channel DDR4-3200 (Maya-XS, 94 GB of CPU-lane experts copied and pinned) read prompts of 16 / 64 / 256 / 1,024 / 4,096 new tokens 42-49% faster (4K: 28%): the staging's memcpy took 75-82% of the engine's CPU time while a prompt read, and the RAM's own counters gave ~1,350 GB of traffic for the reads against ~455 GB without it. The logits are the same bit for bit |
| `DS4_YOCO_FLOW` | off (0) | `1`: the YOCO prompt skip also on a layer split whose groups are on the flow (changes the answers slightly) |
| `DS4_CHUNK_GFX11` | `4096` on RDNA 3 / 3.5 (gfx11) GPUs | the largest prompt chunk, in tokens, on gfx11 GPUs. Integrated ones (Strix / Gorgon Halo) read a long prompt faster in 4K chunks (experts resident); a discrete card that streams its experts from RAM can read faster in the default's larger chunks (one RX 7900 XTX: +15-45% prompt speed with `0`). `N`: this cap; `0`: the default chunk (changes the answers slightly) |
| `DS4_CHUNK_AUTO` | off (0) | `1`: on a layer split, a prompt's chunk from its length, so every group has work (changes the answers slightly) |
| `DS4_CHUNK_PER_GROUP` | 2 | with `DS4_CHUNK_AUTO=1`: chunks a group |
| `DS4_CHUNK_AUTO_MIN` | 1024 | with `DS4_CHUNK_AUTO=1`: the smallest chunk, in tokens |
| `DS4_AI_RUN` | on (1) | the indexer's slab rows from this prompt's keys, not the context's (the same answers; VRAM for 128 rows); `0`: the context's rows, as before v1.1.55 |
| `DS4_IO_IOCP` | off (0) | Windows (`1`, opt-in): run the prompt flow's `IoQueue` over a Windows I/O Completion Port using overlapped unbuffered direct reads (`open_direct_par` / `FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED`) with a dedicated `mem_loop` worker pool so RAM-store `memcpy` jobs never block NVMe completions |
| `DS4_IO_QD` | 24 | Windows (`DS4_IO_IOCP=1`): maximum in-flight IOCP read queue depth (clamped to `8..64`) |
| `DS4_IO_QD_PRE` | `DS4_IO_QD - 8` (16) | Windows (`DS4_IO_IOCP=1`): maximum in-flight IOCP slots usable by low-priority prefetch jobs so demand reads never starve |

## DeepSeek: a long conversation's next turn (lent experts in RAM, prompt preparation by increment)

Two costs of a turn in a long conversation that are not the model's work:

- **Lent experts.** With `DS4_BORROW` a prompt's buffers lie over the last expert slots of a GPU; after the prompt
  those experts are read back, from the SSD or the page cache, before the first token. With `DS4_LENT_RAM_GB=N` the
  engine pins N GB of RAM at load and copies each expert into it just before the buffers overwrite its slot: while
  lent it is DMA'd from that copy (as a RAM expert is), and the hand-back DMAs it back on the GPU's stream - no disk on
  the prompt path. An expert with such a copy is also left out of the lent experts' page-cache prefetch. The bytes are
  the ones the slot held, so the answers are the same. Full, the oldest copy not lent now gives its place up.
  `DS4_CHECK_LEND=1` compares every copy handed back with the model's files (slow; for tests).
- **Prompt preparation.** The server marks the special-token literals in every message of every request, and an agent
  client re-sends the whole history each turn: about 1.8 s a turn at 150-350K tokens. `MAYA_PROMPT_MEMO` (on by default since v1.1.55; `0` turns it off) remembers
  the marked text per string and builds the token ids by increment from the last prompt's, the same ids;
  `MAYA_PROMPT_MEMO=verify` also builds them the whole way and fails a request whose ids differ (for tests). This one
  is the server's, so it works the same for every model (GLM, MiniMax and Qwen prompts too, not only DeepSeek). It
  keeps the marked text of up to about 100 M characters of messages (a few hundred MB of RAM on long agent sessions).

`MAYA_TURN_TRACE=1` (server) and `DS4_TURN_TRACE=1` (engine) print one line a request with its clock marks (prompt
preparation, first token, the engine's run; read them with one request at a time - with `--parallel` the server's
marks of several requests mix), and `DS4_RUN_POLL_MS` sets how often the engine looks whether the GPUs are
done with a prompt run (50 ms, the progress line keeps its 50 ms).

| Setting | Default | |
| --- | --- | --- |
| `DS4_LENT_RAM_GB` | off (0) | N: pinned RAM copies (N GB) of the experts a prompt's borrowed buffers lie over; they go back from RAM, not from the disk (the same bytes) |
| `DS4_CHECK_LEND` | off | `1`: every expert handed back from its RAM copy compared with the files |
| `MAYA_PROMPT_MEMO` | on (1) | the server's prompt preparation by increment (the same token ids); `0`: the whole way every request, as before v1.1.55; `verify`: checked against the whole way every request |
| `MAYA_TURN_TRACE` | off | `1`: a line a request with the server's clock marks |
| `DS4_TURN_TRACE` | off | `1`: a line a request with the engine's clock marks |
| `DS4_RUN_POLL_MS` | 50 | 1-50: how often the engine looks whether a prompt run's GPUs are done |

## DeepSeek: choosing the drafter GPU group (experimental)

With several GPU groups, the DSpark drafter normally occupies the first group's lead GPU. Set
`DS4_DSPARK_GROUP` to a zero-based group index to place its three blocks and experts on another group's lead.
This can free space on a tensor-parallel pair by moving the drafter to a separate GPU. It moves memory pressure
to the chosen GPU, whose main-model expert cache may shrink; it does not split the drafter across the group.

Use an explicit `DS4_SPLIT` so the trunk layout stays under your control. For example, with three GPUs and
`--tp 2`, `DS4_SPLIT=36,4 DS4_DSPARK_GROUP=1` puts the first 36 trunk layers on the two-GPU group, the last four
on the singleton group, and the drafter on that singleton GPU. Group indices refer to the engine's groups,
not physical GPU indices. The startup message identifies the selected group's lead device.

The setting requires DSpark to be loaded and a multi-GPU layout. Invalid group values or a missing explicit
split fail loading. Unset it to restore the first-group placement; it changes no default. Moving weights between
execution devices or changing expert residency can change floating-point results, so this is not a bit-exactness
or universal speedup claim. Measure your workload with drafting enabled and disabled.

## DeepSeek: long prompts on two tensor-parallel groups

A long prompt's chunks go through the GPU groups as a pipeline, and past the prompt skip's first layer (V4.1: 20)
the layers run only on the prompt's last rows - so the layers before it set a chunk's pace. One wide group
holding them all is slow: its members wait on the host-memory sums every layer, and DeepSeek-V4.1's 2304-wide
experts (18 blocks of 128) split over 8 GPUs leave two of them 3 blocks a layer that every sum waits for. Two
groups of four, each taking about half of those layers, run two chunks at once. `--tp 4` makes the groups (the
RTX 3090 alone, then two of four RTX 5060 Ti) and `DS4_SPLIT=3,10,27` gives the 3090 layers 0-2 and the drafter,
the first group layers 3-12 and the second 13-39 with the head (the automatic split does not yet weigh the skip:
it puts every layer before it on one group). RTX 3090 + eight RTX 5060 Ti, EXL3 3.5 bpw, `--prefill-chunk 8192`
(6400 lent, `MAYA_DS4_EXL3_LEND=1`), a fresh 118K-token prompt: `--tp 8` 1,775-1,786 tok/s, this 2,307 (each stage ~1.8-2.1 s a chunk);
decode at 118K context the same (33.0 against 31.9 tok/s, 32 greedy tokens); perplexity 3.4080 against 3.4083
(47,081 tokens). `DS4_RECENT=40` lends chunks of 8192: 2,389 tok/s, but fewer experts stay in VRAM (decode at
118K 28.6). `DS4_SPLIT=3,9,28`: 2,128; `2,10,28`: 2,071; `--tp 9`: 1,558. At short context it answers slower: 12
short prompts with DSpark (temperature 1) 63.7 against 69.8 tok/s - the first group's 10 layers keep ~89% of their
experts in VRAM, the second's 27 only ~23%, and each token waits on the second's CPU lane.

The split trades the two. The same PC and quant at v1.1.69 (`--tp 4`, `--parallel 2`, 512K context, DSpark; five short
prompts of 384 tokens each, greedy / temperature 1; a fresh 32,380-token prompt read in chunks of 6400), by where the
two groups' layers are cut - more layers on the first group even out the experts the two keep in VRAM, and leave it
more of the layers a prompt runs in full:

| `DS4_SPLIT` | experts in VRAM, first / second group | routed picks in VRAM | decode, tok/s | 32K prompt, tok/s |
| --- | --- | --- | --- | --- |
| `3,10,27` | 80% / 23% | 90.5% | 62.8 / 60.6 | 1,799 |
| `3,12,25` | 66% / 27% | 92.2% | 67.6 / 63.9 | 1,702 |
| `3,14,23` | 56% / 30% | 93.0% | 70.5 / 67.5 | 1,515 |
| `3,16,21` | 49% / 33% | 93.5% | 71.1 / 69.6 | 1,363 |
| `3,18,19` | 41% / 38% | 93.8% | 71.0 / 68.0 | 1,281 |

A point more of the picks in VRAM is worth about 5% of the decode there. `MAYA_DS4_DSPARK_CUM=0.35` adds 3-5% to
the greedy decode at any of these splits (more drafts verified a round); at temperature 1 it gains only together with
`DS4_DSPARK_SAMPLE=1` (the drafts drawn from the drafter's distribution: 72% -> 82% of them kept; a round with a
prompt-lookup proposal keeps the drafter's argmax, so the lookup works beside it as without), about 2%, and
`--dspark-conf 0.35` then adds 2.5% more (68.3 -> 70.1 at `3,16,21`; 0.65: 67.5). `DS4_DRAFT_COST=1` measured 3%
below the fixed 0.35 cut there, `DS4_DSPARK_QTEMP` 0.7 / 1.3 and `DS4_AR_P2P=1` within the runs' noise (about 2%).

`n@g` in `DS4_SPLIT` keeps both: the next `n` layers go to group `g` whichever its turn, so the trunk's last layers
can go back to a group that ran earlier ones. A long prompt's pace is set by the layers before its skip (0-19), and
those stay where the prompt wants them; the layers past it run only a prompt's last rows, so they can sit where the
decode wants them. With `3,9,22,6@1` the first group runs layers 3-11 and then 34-39 with the head, the second 12-33
between the two. Same PC, quant and runs as the table above:

| `DS4_SPLIT` | experts in VRAM, first / second group | routed picks in VRAM | decode, tok/s | 32K prompt, tok/s |
| --- | --- | --- | --- | --- |
| `3,10,27` | 80% / 23% | 90.5% | 62.8 / 60.6 | 1,799 |
| `3,10,23,4@1` | 50% / 32% | 93.0% | 68.9 / 66.8 | 1,790 |
| `3,10,22,5@1` | 45% / 34% | 93.4% | 69.6 / 67.7 | 1,766 |
| `3,10,21,6@1` | 42% / 37% | 93.5% | 70.4 / 66.7 | 1,740 |
| `3,9,23,5@1` | 48% / 32% | 92.9% | 70.0 / 67.1 | 1,832 |
| `3,9,22,6@1` | 44% / 35% | 93.5% | 71.3 / 67.7 | 1,818 |

The first group has the time for it: in a long prompt at `3,10,27` the RTX 3090 sets the pace (1.9 s a chunk of 6400
tokens, three layers and 9 GB of experts streamed), and each group of four is busy ~1.5 s of it (`DS4_RUN_TRACE=1`).
With layers back on it the first group streams more of its early layers' experts a chunk (19 -> 42 GB a member over
the 32K prompt at `3,10,23,4@1`), the second fewer, and the prompt's last chunk - the only one that runs the layers
past the skip - takes 4.3 s, not 5.1. The groups lend chunks of 7168 tokens there (not 6400). A fresh 129K-token
prompt: `3,10,27` 51.1 s (2,521 tok/s), `3,9,22,6@1` 52.4 s (2,460), `3,10,22,5@1` 55.6 s (2,319) - the first
group's nine early layers leave it the room its last ones take, ten do not quite.

One group can take layers twice, and the second time they are the trunk's last ones: each device's thread still puts
its layers on its stream in order and hands a window on once. Not the Engram layers, and not on a pool of PCs. In a
prompt, a chunk those last layers leave out still brings them its rows of the other group's source (the skip's first
layer); a device takes them a chunk later, after its first layers of the next chunk, so the two groups keep running
two chunks at once. While answering, the group's expert-cache copies go in the gap between its two runs of layers.

## DeepSeek: skipping light experts the SSD would read (experimental)

When DeepSeek-V4.1-Flash's experts do not fit in VRAM and RAM, a token waits for the SSD to read the experts it was
routed to. `MAYA_DS4_DISK_SKIP_W` lets a token go without a routed expert that weighs little in its route **and** is
not in RAM at that moment; experts already in VRAM or RAM are always computed. **It changes the answers**, is off by
default and is experimental. It applies while answering (and to a draft's check), never while reading the prompt.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_DISK_SKIP_W` | off (0) | leave out a routed expert below this share of its token's route weights when its pages are not in RAM (the page cache or the RAM tier; on Windows: sampled pages of the engine's working set). The weight it carried is lost. `0.10` changes the answers less, `0.14` leaves out more |
| `MAYA_DS4_DISK_SKIP_FROM` | 0 | the first layer it applies to |
| `MAYA_DS4_DISK_SKIP_TO` | off (0, all layers) | exclusive upper layer bound for disk/RAM skipping (e.g. `24` keeps layers 24+ exact) |
| `MAYA_DS4_SKIP_KEEP_MIN` | off (0) | minimum number of heaviest routed experts guaranteed to run per token even when below the skip weight threshold |
| `MAYA_DS4_SKIP_TOPP` | off (0) | cumulative route-weight threshold above which remaining tail experts may be skipped (after `MAYA_DS4_SKIP_KEEP_MIN`) |
| `MAYA_DS4_RAM_SKIP_W` | off (0) | the same rule for **every** routed expert VRAM does not hold, in RAM or not: a token goes without the light ones the PCIe lane or the CPU lane would read. Where the experts all sit in RAM the decode is bound by the RAM's bandwidth, and each one left out is an expert's bytes not read (an RTX 3090 + Ryzen 5 5600X, Maya-XS with DSpark, `--bench` decode 27.8 -> 33.3 tokens/s at `0.10`, 39.7 at `0.14`; 16-token windows of these docs, each sequence's perplexity against the exact build's: mean \|log ratio\| 0.117 at `0.10`, 0.153 at `0.14`, against 0.073 between two exact runs). With it `MAYA_DS4_DISK_SKIP_W` does nothing |
| `MAYA_DS4_RESIDENT_TOPK`, `MAYA_DS4_RESIDENT_SKIP_W` | off (0, 0) | **changes the answers - Turbo**: the same rule for every routed expert **wherever it lives** (VRAM too), where `MAYA_DS4_RAM_SKIP_W` only reaches the ones VRAM does not hold. A decoded token (or a draft window's row) computes only its `_TOPK` heaviest routed experts of the model's 6 (the top-1 always runs) and/or drops those whose share of the route's weights is below `_SKIP_W`; the kept weights are renormalised to the route's sum. Dropped experts get a null plan entry (the GPU kernels skip them, the CPU lane never sees them). Prefill is exact. AMD Strix Halo (Windows, all experts in VRAM), UD-IQ1_M with DSpark, greedy, a three.js page: 40.8 tok/s off, 42.5 with Turbo's other settings, 44.6 (`_TOPK=5`), 47.1 (4), 49.4 (3), 50.6 (2: the page still parsed, 2% more than 3); `_SKIP_W=0.12` 45.1, `0.20` garbage. Turbo uses `_TOPK=3` |
| `MAYA_DS4_ROUTE_PRIOR` (or `DS4_ROUTE_PRIOR`) | off (0) | **changes the answers**: residency-biased routing. A decoded token's router (and a verify window's rows, `--parallel` steps and the DSpark drafter's blocks) adds this value to the selection score (sqrt(softplus(logit)) + bias) of every expert the GPU holds in VRAM, so a near tie goes to the resident expert and fewer picks reach the CPU lane; the mixing weights stay the router's own (the unbiased scores of the picked experts, normalised to the route's sum). Layers with every expert in VRAM, prompts (windows and chunks) and the synchronous host-routed path (`DS4_SYNC`) route as before. The start logs one `ds4: DS4_ROUTE_PRIOR=...` line; the resident share is the request's `expert cache N% hit` (server line) or 100 % less `CPU lane N% of the experts`. Basalt's measurement on UD-IQ1_M: 0.1 moves the picks found in VRAM from 70 % to 81 % for +0.0047 KLD; 0.25 and 0.5 cost much more |
| `MAYA_DS4_DISK_SKIP_AUTO` | 0 | `1` (with `MAYA_DS4_DISK_SKIP_W`): skip only while the model is cold, so warm answers are the unmodified model's. It starts on after a start, and switches off - in the middle of an answer too - once the share of experts read from the SSD stops falling (a level that depends on the PC), or after `MAYA_DS4_DISK_SKIP_BUDGET` (512) tokens. It switches on again only between requests, never during an answer and never just because a conversation moves to a new topic: when most of the experts the last answer left in RAM are gone (an idle while other programs took the RAM) |

It helps where answering waits on the SSD - a PC whose RAM holds only part of the experts, most on a first answer
about a topic - and does nothing where the experts sit in VRAM and RAM. Without `MAYA_DS4_DISK_SKIP_AUTO`, where the
RAM cannot hold the experts a conversation uses, it keeps skipping on later answers too. The engine's decode summary
(`decode left out ...`, `DISK_SKIP auto: ...`) and the `skipped=` / `skip_on=` keys of its STAT lines show what it
did.

An expert it leaves out is never computed, so its pages never come off the SSD: where the RAM copies
(`--mmap-experts off`) do not hold every expert, one that is picked light again and again is left out all through a
conversation. `MAYA_DS4_COPY_SWAP=1` lets the copies follow the routes, as the RAM tier's do: between answers' tokens a
layer's hottest expert read from the files (its heat counts the left-out picks too) takes the place of its coldest
copy, read by a thread of its own into a free slot the layer keeps (one expert a layer more RAM, ~0.44 GB on Maya-S).
The copies keep their RAM, so nothing else leaves the page cache for them. The same answers' arithmetic: it changes only
where experts sit, and so fewer are left out. An RTX 3090 with 128 GB of RAM, Maya-S, `DS4_COPY_GB=96`,
`MAYA_DS4_DISK_SKIP_W=0.20`, 8,192-token answers: 15.0 / 15.8 -> 15.8 / 15.9 tok/s, 5.0-5.8 -> 3.5-4.5 experts a token
left out in the second half; after a 4,096-token answer, 6 prompts' KL against no skipping 0.0184 -> 0.0149 (no skip:
0.0171, all within the noise). The idea is Abyss's RAM fill for its disk tail skip
([zephel01/Abyss](https://github.com/zephel01/Abyss) v1.3.46, issue #8 there).

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_COPY_SWAP` | off (0) | `1` (copy mode: `--mmap-experts off`): a layer's hottest expert read from the files takes the place of its coldest copy; nothing to do where the copies hold every expert |
| `MAYA_DS4_COPY_SWAP_MARGIN` | 1.25 | a move when the hot one's heat is above the cold one's x this + 1 |
| `MAYA_DS4_COPY_SWAP_EVERY` | 8 | at most one move every this many tokens (one at a time); 4 or 2 left out no fewer on the PC above and were slower |

With `MAYA_DS4_DISK_SKIP_W` set, the engine log gets a line every 512 decoded tokens: the experts a token left out and
the copy swaps (`ds4: DISK_SKIP: ...`).

## DeepSeek: a RAM store for the experts read from the SSD (opt-in until measured)

Where the RAM cannot hold every expert VRAM leaves over (a 64 GB PC beside a 120-270 GB GGUF), the CPU lane reads them
in place from the model's files (`--mmap-experts`, auto when the copy does not fit), and the OS page cache decides which
stay in RAM: it knows nothing of which experts are hot, reads a page at a time as the lane faults, and gives them up to
any other I/O. `--ssd-cache` gives that RAM to a store of whole experts instead:

- an expert is read whole into a slot of the store's own, past the page cache (Linux: `O_DIRECT`; a file whose
  unbuffered reads fail - some USB bridges refuse them - is read through the page cache from then on, and the log says
  so; on Windows through the files' ordinary handles, so there the page cache still sees the reads - see
  `DS4_STORE_UNBUFFERED`);
- when it is full, `--ssd-policy` decides which expert gives way: `lru` the least recently asked for, `lfu` the least
  asked for lately (its count decays); never one a token is computing;
- at load it is filled with the profile's hottest CPU-lane experts, then (`DS4_STORE_SPARE`) with the VRAM experts the
  profile counts least - the ones the expert cache gives back to the CPU lane first - and an expert that leaves VRAM is
  copied into it from VRAM (`DS4_STORE_PUT`), so the lane does not read it from the SSD;
- a token computes the experts the store holds while it reads the others, each as its read lands (`DS4_STORE_SPLIT`);
- the PCIe lane, the expert cache's moves into VRAM and the prompt's chunks copy an expert out of the store when it
  holds one, instead of reading it;
- it grows in chunks while 8 GB of RAM stays free beside it, and gives chunks back when the free RAM falls below 4 GB
  (another program opened), checked every second.

It changes no arithmetic: the same bytes are computed the same way (the PCIe lane's split follows measured times, so
it may stream other experts, as it can from one run to the next). Whether it is faster than the page cache has not been
measured yet, so it is off by default. It applies to a GGUF's experts read in place; where
`--mmap-experts auto` copies them all into RAM it does nothing (the copy is the faster way), and it stays off with
`MAYA_DS4_RAM_TIER=1`. The engine log says what it took (`ds4: RAM store ...`) and, after a decode, how a token's
experts came (`RAM store: ...`; STAT lines: `store_hit=`, `store_miss=`, `store_wait_ms=`).

With or without the store, the reads that pass the page cache are unbuffered on Linux (`O_DIRECT`); where the system
refuses one (for example `EFAULT`, a destination in memory that it cannot pin), the log names the file and the errno
once (`ds4: an unbuffered (O_DIRECT) read of ... was refused`) and that file is read through the page cache from then
on - the same bytes. On a PC whose RAM does not hold the experts, a larger read-ahead on the SSD's block device
(`/sys/block/<device>/queue/read_ahead_kb`, a system setting) can speed up the reads through the page cache; measure
it on your PC.

The `DS4_STORE_*` settings go in a config's `"env"`, or as `MAYA_DS4_STORE_*` in the settings.

| Setting | Default | |
| --- | --- | --- |
| `--ssd-cache GB\|auto\|off` (or `DS4_STORE_GB`) | off | the store's size in GB, at most every expert it could hold; `auto`: the free RAM at load (after VRAM's experts and any RAM copies) less `DS4_STORE_ROOM_GB`, not started under 4 GB |
| `--ssd-policy lru\|lfu` (or `DS4_STORE_POLICY`) | `lru` | which expert gives way when it is full |
| `DS4_STORE_ROOM_GB` | 12 | `auto` leaves this much of the free RAM to the system and the owner's programs |
| `DS4_STORE_FLOOR_GB` | 4 | below this much free RAM the store gives chunks back |
| `DS4_STORE_GROW_GB` | 8 | a new chunk only while this much RAM stays free beside it |
| `DS4_STORE_THREADS` | 8 | its reading threads |
| `DS4_STORE_PRELOAD` | 1 | `0`: nothing read at load; the first tokens fill it |
| `DS4_STORE_SPARE` | 1 | `0`: no VRAM experts in the slots the CPU lane's leave over |
| `DS4_STORE_PUT` | 1 | `0`: an expert leaving VRAM is not copied into the store (the lane reads it from the SSD when it needs it) |
| `DS4_STORE_SPLIT` | 1 | `0`: a token waits for all its reads, then computes its experts at once |
| `DS4_STORE_FLOW` | 1 | `0`: a prompt's chunks read every expert from the files, as without the store |
| `DS4_STORE_AHEAD` | 0 | `1`: the lookahead's guesses for the next layers are read into the store behind every demand read, a guess still queued once the token is past its layer dropped. Off: with the store the guesses are not read at all (never into the page cache) |
| `DS4_STORE_PIN` | 0 | `1` (opt-in, single discrete GPU with PCIe lane): GPU-pin and map store chunks for zero-copy PCIe streaming in place; unpinned store experts stay on the CPU lane, and runtime pin/unmap work is deferred to `begin_request()` after stream sync so `watch()` never deadlocks with GPU spin-wait kernels |
| `DS4_STORE_PIN_GB` | store budget | cap in GB on how much of the store `DS4_STORE_PIN=1` pins |
| `DS4_PIN_HEADROOM_GB` | 10 | Windows (`DS4_STORE_PIN=1`): live available physical RAM headroom kept unpinned alongside the 75% total-RAM WDDM pin guard |
| `DS4_STORE_UNBUFFERED` | 0 | Windows: `1` reads with `FILE_FLAG_NO_BUFFERING`, a handle a reading thread; Windows' unbuffered reads of a file the engine also maps take a slow path, so measure it first |
| `MAYA_DS4_AHEAD_EXL3` | 0 | (the lookahead, not the store) `1`: an EXL3 pack read in place (`--mmap-experts on`) gets the decode's lookahead too - the next layer's guessed experts that the CPU lane will read from the files are read ahead (each its file region) while this layer computes, as a GGUF's are; the same outputs. Off: an EXL3 pack's experts are read when the CPU lane computes them (`DS4_AHEAD_EXL3=1` works too) |

Not taken over from the design this follows, as they measured as losses there: filling the store in the background
after the model is ready and filling it after each prompt with the prompt's experts (zero-copy GPU pulls from the store
are opt-in via `DS4_STORE_PIN=1` above).

To measure it against the page cache (one model, the same prompts, both ways): a GGUF set larger than the RAM, e.g. the
2.25 bpw set, the engine started in a memory cgroup (`systemd-run --user --scope -p MemoryMax=64G ...`) with the page
cache emptied before each run, `--n` decodes of the same prompts with and without `--ssd-cache auto`, comparing decode
tok/s, `decode reads from the disk` and the `RAM store` line.

## DeepSeek: explicit RAM residency

These independent settings are off by default. They are for Linux hosts with enough physical RAM to hold the
chosen model, its Engram tables and the other programs using the machine. They do not change tensor values or
skip any experts, and do not promise a speed increase over a warm page cache.

| Setting | Default | Effect |
| --- | --- | --- |
| `DS4_ENGRAM_RAM` | `0` | `1`: map and lock both complete Engram tables before serving. The reader copies rows from the locked mappings, including FP8 scales; an unregistered range fails instead of reading the file. Supports Q6_K, MXFP8 and native FP8 + separate scales. Linux; explicitly requesting it on Windows fails. |
| `MAYA_DS4_ENGRAM_PIN_THREADS` | `1` | Linux with `DS4_ENGRAM_RAM=1` only. `1` keeps serial locking unchanged. `2..32` threads prefetch up to 2 GiB ahead of serial `mlock` at startup (`auto` uses the hardware thread count clamped to 1..8). Alias `DS4_ENGRAM_PIN_THREADS`. Output and VRAM use are unchanged. |
| `DS4_RAM_MARGIN_GB` | `8` | DeepSeek: the system RAM (in GiB, 0 to 4096) the memory planning leaves to everything else when it sizes the expert copies, the warm-up and the prompt caches. A larger value keeps more RAM for other programs; the separate extra room `--mmap-experts auto` wants before it copies every expert is unchanged. It is planning headroom only: later allocations and page-cache growth are not limited by it. `DS4_COPY_GB` and `DS4_WARM_CAP_GB` still cap what is copied or warmed. Logged at start when set. |
| `DS4_REQUIRE_ALL_RAM` | `0` | `1`, with `--mmap-experts off`: copy every CPU-lane GGUF expert to anonymous RAM. Do not reduce the selection to the available-memory estimate or `DS4_COPY_GB`; insufficient allocation or an incomplete selection fails startup instead of silently leaving experts in their files. |

The second option applies to the GGUF expert-copy path. It does not lock the experts: **locked Engram tables and
CPU experts copied to RAM are different guarantees**. Ordinary expert RAM can still be swapped by the OS. Budget
the RAM, avoid swap pressure, and check the model process's `VmSwap` if the deployment requires zero swap.
The original automatic / file-backed modes, Windows and other models keep their existing behavior when these
options are unset or `0`. Restart the model after changing either option.

For an existing DeepSeek config, retain its other fields and add to `env`:

```json
{"DS4_ENGRAM_RAM": "1", "DS4_REQUIRE_ALL_RAM": "1"}
```

Also retain `--mmap-experts off` in the engine's `args`. Neither setting changes context length, DSpark, expert
precision, the GPU selection or the VRAM reserve.

**Locked-memory limit.** MXFP8 / native FP8 tables for 1017 occupy about 202.76 GB decimal; Q6_K depends on the pack.
The process's soft and hard `RLIMIT_MEMLOCK` must cover the page-rounded mappings. Set the limit for the account
or service that actually starts Maya (for systemd, the user manager's hard limit matters as well as the service's
`LimitMEMLOCK`). Many distributions start at 8 MB (`ulimit -l` prints 8192), which fails at the first chunk; the durable fix is a drop-in such as `/etc/security/limits.d/99-maya-memlock.conf` with the lines `<user> soft memlock unlimited` and `<user> hard memlock unlimited`, then a new login session (an old tmux or SSH session keeps the old limit). The error line names the limit it found. An unlimited limit does not supply RAM. A failed `mlock`, invalid range or unsupported table type
stops initialization with the reason; the engine does not silently fall back to disk.

**NUMA and cache pressure.** Locked file mappings can reuse pages already on one socket even with an interleave
policy. On a multi-socket host inspect `numastat -p PID`, `/proc/PID/numa_maps` and each node's free memory. Leave
headroom on every node. Unused tmpfs copies of another model consume RAM and possibly swap; they are not ordinary
reclaimable disk cache. These settings do not alter global cache limits, delete files or move pages between nodes.
Do not truncate or replace a mapped weight file while its model is running.

**Verify the result.** Look for `Engram RAM ONLY` and the count of experts copied to RAM in the engine log.
On Linux, check that the relevant table ranges in `/proc/PID/smaps` have `VmFlags: ... lo`, `Rss == Size`, and
`Swap: 0`; check the whole process's `VmSwap` separately. The expert-copy count must equal the CPU-lane expert
count. GPU-resident experts are separate. Do not infer these guarantees from total machine `MemAvailable` alone.

A small model-free regression test is available as `python tools/test_ds4_engram_ram.py` on Linux with a C++ compiler.
It checks file/RAM byte agreement, reads after unlink, split FP8 scales, MXFP8 extraction, bounds, and failure when
the memlock limit is zero. Run it as an ordinary user without `CAP_IPC_LOCK`.

## DeepSeek: MXFP4 on pre-AVX2 CPUs

MXFP4 experts can use the `ssse3` CPU tier (Intel Core 2 and later, including Xeon E5 v2): 128-bit integer
shuffles and dot products, without requiring SSE4.1, AVX2 or hardware FMA. Activation quantization, the fused
floating-point accumulation and the scalar tier's addition order are preserved, so the outputs are bit-identical.
On a CPU without the AVX2/FMA tier the start measures scalar against SSSE3 (and AVX1, below) and keeps the fastest.
The AVX2+ auto-selection is unchanged. `DS4_MX_TIER=ssse3`, `DS4_MX_TIER=avx1` or `DS4_MX_TIER=scalar` selects one
manually (only where supported). These are read at engine startup; changing the environment does not switch a loaded
engine's tier.

CPUs with AVX but without AVX2/FMA (Sandy Bridge, Ivy Bridge: Xeon E5 v1/v2) also have the `avx1` tier: the same
integer dot products in 128 bits, a block at a time, and the scale accumulation on 8 lanes at once. Without an FMA unit
it computes each binary32 fma in software, bit for bit what `std::fma` gives (`src/ds4/ds4_fma_ro.hpp`): the binary64
sum rounded to odd, then rounded once to binary32 (Boldo and Melquiond, IEEE Trans. Computers 57(4), 2008). A
midpoint and range check on the plain binary64 sum skips the rounding to odd where that sum already gives the result.
`DS4_MX_FAST_FMA` and `DS4_MX_FMA_UNGUARDED` do not apply to it. It needs the same environment as the fast FMA below
(round to nearest, no FTZ/DAZ); elsewhere a call takes the scalar tier's `std::fma`. `DS4_MX_FMA_VERIFY=1` checks it too.

SSSE3 decoding/integer dot products and software-FMA acceleration have separate switches:

| Variable | Default | What it does |
| --- | --- | --- |
| `DS4_MX_SSSE3` | unset: automatic tier selection above | `0`: exclude SSSE3; `1`: explicitly select it where supported, taking precedence over `DS4_MX_TIER`. Unsupported CPUs retain a supported tier. |
| `DS4_MX_FAST_FMA` | automatic: on for SSSE3, off for scalar | `0`: use the original `std::fma`. `1`: enable accelerated binary32 FMA in scalar/SSSE3. Unset: enable it when SSSE3 is selected, including during tier measurement. The guarded binary64 path is the default accelerated mode; AVX2+ kernels keep their existing arithmetic. |
| `DS4_MX_FMA_UNGUARDED` | off | `1` with `DS4_MX_FAST_FMA=1`: experimental binary64 multiply/add followed by a binary32 cast in the scalar and SSSE3 tiers. Skips the per-operation midpoint and range checks. Uses the same x86-64 rounding-mode and FTZ/DAZ checks as the guarded path. |
| `DS4_MX_FMA_VERIFY` | off | `1`: recompute accelerated matrix outputs (and the `avx1` tier's) with the original scalar `std::fma`, compare bits, and abort on a mismatch. Prints checked values/batches on clean exit. This is a slow diagnostic; leave it off when measuring speed. |

For an E5 v2, the four combinations are `DS4_MX_SSSE3=0 DS4_MX_FAST_FMA=0` (original scalar),
`1 0` (SSSE3 only), `0 1` (FMA acceleration only), and `1 1` (both). An E5 v2 also has the `avx1` tier, which
the start then usually picks when SSSE3 is excluded: add `DS4_MX_TIER=scalar` to the two `0` combinations to get
the scalar tier. Set them in the engine environment before starting it. To restore automatic selection, unset
`DS4_MX_SSSE3` and `DS4_MX_TIER`.
With `DS4_MX_FAST_FMA` unset, an SSSE3 call uses guarded FMA automatically. A scalar call keeps `std::fma`.
The decision uses each call's effective tier, so scalar fallback and startup tier measurement obey the same rule.
`DS4_MX_FMA_UNGUARDED=1` selects the experimental mode only when accelerated FMA is enabled;
`DS4_MX_FAST_FMA=0` takes precedence and keeps `std::fma`, even if the unguarded flag is set.

The FMA shortcut requires x86-64, round-to-nearest/ties-to-even and gradual underflow. Other rounding modes
or FTZ/DAZ retain `std::fma`. Midpoints between adjacent normal binary32 values, zeros, subnormals, overflow
and nonfinite results also use `std::fma`. This avoids binary64-to-binary32 double rounding; it does not
replace fused arithmetic with float multiplication/addition. The source is compiled with FP contraction
disabled. The guarded shortcut preserves result bits; floating-point exception flags are not part of its API contract.

For the experimental path, set `DS4_MX_FMA_UNGUARDED=1` before starting the engine. On the scalar tier,
also set `DS4_MX_FAST_FMA=1`; on SSSE3 it is enabled automatically when the fast-FMA setting is unset.
Double rounding can change finite results by one adjacent binary32 value per operation and can change overflow at the
boundary. Such differences can propagate through a matrix or through generation. `DS4_MX_FMA_VERIFY=1` also checks
this path against the original scalar result and aborts on any bit difference. Use it for diagnostics and use
`DS4_MX_FMA_VERIFY=0` for speed measurements. Set `DS4_MX_FMA_UNGUARDED=0` to use guarded FAST_FMA.

## DeepSeek: the CPU lane's threads

DeepSeek's engine computes the routed experts that are not in VRAM on the CPU (the CPU lane), a thread per physical
core; a core's second thread (SMT) is left to the disk and Engram readers. Where the PC offers another way - the
performance cores alone on a hybrid CPU (Intel's P- and E-cores), the first socket's cores alone on two sockets or
more (the experts read in place) - a start times each, once the experts are placed, on the same calls a decode step
makes (several rounds, in turns), and keeps another way only when it is more than 5% faster. The choice never changes
an answer, only the speed; the log says what was measured (`ds4: CPU lane: node, 22 threads (measured, ...)`). It
needs at least 8 experts of one layer on the lane (otherwise the lane hardly runs). Only the CPUs the engine may run
on are used (`taskset`, a container's cpuset).

| Setting | Default | |
| --- | --- | --- |
| `--cpu-threads N` (the config's engine `args`) | a thread per core | at most N threads, a thread per core; nothing is measured |
| `MAYA_DS4_CPU_LANE` | measured | `cores`, `pcores`, `node` or `smt` (a thread per logical CPU): that way, nothing is measured |
| `MAYA_DS4_CPU_LANE_CPUS` | unset (natural core order) | an ordered comma-separated CPU list for one CPU-lane part: listed allowed CPUs are pinned first, duplicates and disallowed CPUs are ignored, and every unlisted allowed CPU is appended in its original order. Use it to spread workers across CCD/L3 groups without applying `taskset` to the rest of the engine; only worker affinity changes, never the arithmetic. See [CPU-lane ordering](DS4_CPU_LANE_ORDER.md) for an example and measurements |
| `DS4_COPY_NUMA` (the config's `"env"`) | 2 parts at most | the CPU lane's RAM copies of its experts in this many NUMA parts, `1`-`4`, each on its own node with a worker pool there - so a host of three or four sockets uses them all (the default takes two). 4x Xeon E7-8880 v4 (88 cores), Maya-S + DSpark, `--mmap-experts off`: two RTX 3090s (a pair on sockets 0-1, and one on 2-3, two runs each on the first) 37-39 -> 49 tok/s decode, after a 68K prompt 24-26 -> 32-33 tok/s, the prompt read 644-655 -> 805 tok/s on the first pair (802 both ways on the second); four RTX 3090s (less on the CPU lane) unchanged. An EXL3 pack's CPU-lane experts (held in RAM, not read in place) take it too, each part whole 128-column bands of the FFN, so a width the parts do not divide evenly still splits (DeepSeek-V4.1-Flash's 18 bands: 5 / 5 / 4 / 4 over four parts); unset, an EXL3 pack keeps its two parts at most. A value above the host's nodes splits its cores into that many pools |
| `MAYA_DS4_COPY_ROOM` | on (Linux, two NUMA parts or more) | an EXL3 pack: each NUMA node makes room for its part of the CPU lane's RAM copies before they are filled: a node whose free memory is short but which holds file cache (another model's files, read before this start - the usual state after a switch of models) releases that much of the cache first, through the kernel's own reclaim, never more than the node holds. Without it the kernel lends the part's memory from the other node before it reclaims (the copies prefer their node, they do not require it), so one node's workers read their weights across the sockets and part of the copies lose their huge pages. The copies' memory is then touched at once, before the load's own reads fill the room again. 2x Xeon Gold 6152, RTX 3090 + eight RTX 5060 Ti, EXL3 3.5 bpw (142.6 GB of copies), 157 GB of another model's files in the cache at the start: the copies 115 / 35 GB on the two nodes (109 GB of them on huge pages) -> 82 / 68 GB (all on huge pages, as a start with the memory free), the load 804 -> 175 s, decode 55.4 -> 60.7 tok/s greedy and 54.4 -> 60.5 at temperature 1 (five prompts, 384 tokens each, DSpark; a start with the memory free: 63.2 / 60.1 before, 62.6 / 61.2 with it). The log says what each node released (`ds4: NUMA node 1 had ... GB free ...`). `0`: the copies wherever memory is free, as before |
| `MAYA_DS4_LANE_SPIN_US` | 20000 | the lane's workers spin this many us idle before they sleep (0 .. 1000000): a decode hands the lane work on few layers, and on an APU a shorter spin leaves the integrated GPU more of the shared power (the answers are the same) |
| `MAYA_DS4_LANE_PAR_QUANT` | off | `1`: on the CPU lane's low-bit (IQ) experts, the input rows' conversion to Q8_K, and each expert's hidden rows' before the down step, are split by 256-value blocks over the lane's threads instead of done one row after another on the service thread. A block's bytes depend on its 256 values alone, so the bytes are the same and so are the answers. Only an expert type whose activation is Q8_K is split; other types run as before |
| `MAYA_DS4_CPU_SPLIT_COLS` | off | `1`: a call of few EXL3 experts on the lane (a decoded token's one or two a layer) has its gate / up and down pieces cut by columns too, so more of the lane's threads share it. A step is cut only where its pieces would leave threads idle for a whole piece (fewer than 8 jobs a thread), into the equal runs that take the fewest rounds; a call of more experts runs as before. Each output is the same sum in the same order, so the answers are the same bit for bit (`ds4_cpu_split_test` checks it; with the engine's own `DS4_CPU_FLOW_CHECK=1` - that bare name, in the config's `"env"`, as the engine reads no `MAYA_` or `MAYA_` name of it - each call is checked against the uncut steps). Off until measured: it may help where the lane has many threads for the few experts a layer leaves it |
| `MAYA_DS4_CPU_W16` | off | `1`: on a CPU whose lane runs the AVX2 tier (no AVX-512), the EXL3 experts' codebook products and byte sums are computed in 16-bit lanes, a tile row's two halves at once (an expert's call of 1-3 tokens; 4 or more keep the 32-bit path) - fewer of the uops that Haswell and Broadwell run on one port only. The same byte sums and the same float steps, so the answers are the same bit for bit (`exl3_cpu_w16_test` checks it; `DS4_CPU_W16_CHECK=1`, the engine's bare name, checks each lane call against the 32-bit path). The log says whether it took (`ds4: CPU lane: EXL3 codebook products in 16-bit lanes on`); other tiers ignore it. Off until measured: CPUs with more integer-multiply ports (AMD Zen) may not gain |
| `MAYA_EXL3_AVX2_SHUF` | off | `1`: on a CPU whose EXL3 CPU lane runs the AVX2 tier (no AVX-512), the trellis windows that start on a byte boundary (a shift of 8, 16 or 24 bits) are cut out with byte shuffles instead of vector shifts - on Haswell and Broadwell every vector shift shares the one port the codebook multiplies are bound by. Read by the EXL3 CPU kernels, so every model's CPU lane takes it (`MAYA_EXL3_AVX2_SHUF=1` when an engine is started directly). The same states, so the answers are the same bit for bit (`exl3_cpu_shuf_test` checks it); at its first call the kernel also checks the shuffles against the shifts on random weights and stays off if any output differs, with one line in the log either way (`EXL3 CPU lane: MAYA_EXL3_AVX2_SHUF=1, ... start check 0 of N outputs differ - on`). Other tiers ignore it. Off until measured: CPUs with two vector-shift ports may not gain |
| `MAYA_EXL3_NO_VBMI2` | off | `1`: disables the specialized AVX-512 VNNI + VBMI2 (`vpshrdvd` / `vpermt2d`) unpack kernel for EXL3 `K=4` (`K2=8`) rows (`exl3_cpu_rows_acc*`) and falls back to the generic AVX-512 VNNI path. The VBMI2 path executes FMAs in exact `r=0..15` order and produces bit-for-bit identical outputs across `N=1..8` tokens. |

## DeepSeek: IQ1_S experts on AMD Zen, Zen+ and Zen 2 CPUs

ggml-cpu builds IQ1_S's grid indices (Maya-XS's experts) with the BMI2 `pdep` instruction. AMD's family 17h CPUs
(Zen, Zen+, Zen 2: Ryzen 1000 / 2000 / 3000 desktop, Ryzen 4000 and a few 5000 laptop chips, EPYC 7001 / 7002,
Threadripper 1000-3000) and Hygon's
run `pdep` in microcode, hundreds of cycles each, so the CPU lane spent most of an expert there. On those CPUs the
CPU lane now takes its own IQ1_S rows, which build the indices with plain shifts: the same numbers bit for bit
(checked against ggml-cpu's dot at the start; if they ever differ, ggml-cpu's rows are kept). A user's report from
an EPYC (Zen 2) with Maya-XS: an expert on the CPU 1.6 -> 0.44 ms. The log says
`ds4: CPU lane IQ1_S rows: ours without pdep (...)` when it applies.

Those rows decode a segment of 16 blocks at a time in vectors - the grid indices by a byte shuffle, a multiply and a
mask, the blocks' F16 scales with F16C, the delta's integer sums as exact int32 vectors - where ggml-cpu decodes each
block in scalar code (its one-token dot is bound by instruction issue, not memory); the float steps are ggml-cpu's, so
the numbers stay the same bit for bit (`ds4_iq1_rows_test`; `ds4_iq1_bench` times them). On Zen 3 and later and Intel
CPUs they are timed against ggml-cpu's dot at the start and taken where 10 % faster - a decode's single token too -
wherever the one-GPU decode path allows IQ1_S's own rows (`DS4_IQ1S_ROWS`). Ryzen 9 5900X, an expert 4096 x 2048,
one thread: 1 token 1.43 -> 1.14 ms, 4 tokens 3.2 -> 2.5 ms.

| Setting | Default | |
| --- | --- | --- |
| `DS4_IQ1_PDEP` | `0` on AMD family 17h / Hygon, else `1` | `0`: the own IQ1_S rows on every call and setup, untimed (tests: `ds4_iq1_rows_test` checks them against ggml-cpu); `1`: the measured choice (the own rows, none of which take `pdep`, where they time faster than ggml-cpu's dot - one token too - while the one-GPU decode path allows them) |
| `DS4_IQ1M_PDEP` | with BMI2: `0` on AMD before family 19h (Zen 3) / Hygon, else `1` | IQ1_M experts' own rows (one token and several): `1` builds the grid indices with `pdep`, `0` with plain table lookups; both bit for bit ggml-cpu's dot (`native_rows_exact_test` checks both; the start check tests the one in use). Only for checking the other form; without BMI2 always `0` |

## DeepSeek: IQ1_S, IQ1_M and IQ2_S experts on the GPU

IQ1_S, IQ1_M and IQ2_S decode through a codebook of 8 KiB, which the GPU kernels copy into each block's shared memory
before the block reads its weights - for a decoded token's few experts nearly as much as the weights themselves. On
CUDA the kernels of these three types for a token's and a verify window's experts, and for a prompt's experts of at
most 4 rows, run only as many blocks as the GPU holds at once: each loads the codebook once, then takes one tile of
rows after another; on SYCL eight blocks to each the compatibility layer counts (`MAYA_DS4_IQ_PERSIST_PER`). IQ1_M's codes then come from a table of 4096 entries (the grid value and its 1/8 shift in one
lookup). Each output is summed by the same lanes in the same order as before, so the answers are the same bits
(`ds4_gguf_test --persist` checks this on a GPU; `ds4_iq_host_test` checks the table against ggml without one). The
other types, MiniMax's kernels and AMD (HIP) are unchanged.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_IQ_PERSIST` | on (CUDA, compute capability 8.0 and up) | `0`: the full grids for IQ1_S / IQ1_M / IQ2_S as before (a block a tile, each loading the codebook); the same answers; `1` turns them on for older cards too (a V100 runs about 2% slower with them). `DS4_IQ_RP=4` or `DS4_IQ_AHEAD=1` also keep the full grids for the IQ1 types' token kernels |
| `MAYA_DS4_IQ_PERSIST_PER` | 8 (SYCL; nothing elsewhere) | The persistent grids' blocks, as a multiple of what the device reports: the SYCL compatibility layer answers one block for every kernel and counts 8 execution units a multiprocessor, so `1` is the grid of before (on a B60, `ds4_gguf_test --bench-q IQ1_S`: six IQ1_S experts' gate and up 973 us, their downs 346) and `8` fills the card (192 and 128); 12 is slower again. The same sums in the same lanes whatever the grid |
| `MAYA_IQ_DN_PAIR` | on (HIP, SYCL) | `1`: `down_kernel`'s PAIR form (4 rows a warp, 8 lanes a row, each lane keeping `kb = lane, lane + 16, ..` and `kb = lane + 8, lane + 24, ..` in two sums added before `lanes_sum<4>` - the same bits as `RW=2`, no extra VRAM) for token-window `IQ3_XXS` (`NE=2..8`) and `IQ3_S` (`NE=8`) routed experts where `n_ff / 32 >= 16` does not divide 16 evenly (e.g. DeepSeek-V4.1-Flash's `n_ff=2304`, 72 sub-blocks; models whose sub-blocks divide 16 evenly such as Hy4's 48 keep `RW=2`); on HIP and SYCL it is on by default, for the token kernels' IQ1_S experts too (a B60 with 8 blocks a multiprocessor: the down kernel 19 against 21 us an expert) |
| `MAYA_DS4_FAT_MXFP4` | off | `1`: allows the prompt path's busy-expert FP16 GEMMs (`DS4_FAT_ROWS`, default 64) on `MXFP4` and mixed `IQ`/`Q3_K` + `MXFP4` layers too (normally skipped whenever either gate/up or down is `MXFP4`), dequantising `MXFP4` weights to FP16 via `iq::f16_rows` and skipping those experts in the `MXFP4` tile kernels (`SetK::skip_ge`); same products, different FP summation order |

## DeepSeek: IQ4_NL experts

A pack whose experts are IQ4_NL (ggml type 20, blocks of 32 values) loads: the GPU kernels take them on every path
(token, window, prompt), and the CPU lane reads them through ggml-cpu's rows. The CPU lane rounds their activations to
Q8_0 (ggml's pairing for IQ4_NL), the GPU to Q8_K as for the other low-bit types, so such an expert's sums differ a
little more between the two lanes than the other types' do. A dense matrix in IQ4_NL takes ds4_iq's GEMV as the other
low-bit dense types do.

## DeepSeek: AVX-512 rows for IQ2_XS and IQ1_M experts

On a CPU with AVX-512 (F, BW, VL, DQ) and BMI2 - Intel Xeons since Skylake-SP, AMD Zen 4 and later - the CPU lane has
rows of its own for IQ2_XS and IQ1_M experts (and IQ3_XXS): ggml-cpu's AVX2 dot in 512-bit lanes, each 64 values
decoded once for the call's tokens. The 7-bit sign indices of IQ2_XS / IQ3_XXS get their parity bits in a vector (by
VPOPCNTDQ where the CPU has it) instead of a table load each, and IQ1_M's grid indices come from `pdep`. They need no
VBMI, and they give ggml-cpu's numbers bit for bit (checked against its dot at the start; if they ever differ, the rows
before are kept). By default they serve IQ2_XS from one token a call and IQ1_M from one token (from two on Zen 4).
A Xeon Gold 6152 (Skylake-SP), one thread, GB/s of weights for 1 / 2 / 4 tokens against the rows before: IQ2_XS
2.32 / 2.05 / 1.37 -> 3.62 / 3.02 / 2.09, IQ1_M 1.12 / 0.95 / 0.64 -> 2.05 / 1.63 / 1.08 (`ds4_iq512_rows_test
--bench`, not yet measured on a whole CPU lane). IQ3_XXS keeps its rows (on that Xeon its AVX2 rows were faster). The
log says `ds4: CPU lane iq2_xs rows: AVX-512` when they apply.

| Setting | Default | |
| --- | --- | --- |
| `DS4_IQ512` | by CPU (above) | `1`: these rows for every call of the three types wherever the CPU runs them (tests: `ds4_iq512_rows_test` checks them against ggml-cpu); `0`: never |
| `DS4_FAST_IQ1S`, `DS4_FAST_IQ1M`, `DS4_FAST_IQ2XXS` | on (when CPU supports it and bit-exact check passes; `IQ2_XXS` also DRAM-stream timed against `iq2v`/`native`) | `0`: disable the AVX-512 VNNI fused gate/up and down CPU-lane rows (`src/kernels/cpu/iq1v_rows.cpp`, bit-identical to ggml-cpu's dot) for that quant type; `1`: enable without timing |

## DeepSeek: a GEMV call's int8 inputs rounded in one launch

A GGUF pack's Q8_0 (and low-bit dense) GEMVs round their activations to int8 first. This used to take one small launch
per job: a decoded token runs a few hundred of them per GPU, each about 2 us of work behind a launch gap. Now a call's
jobs are rounded in one launch before its GEMVs, by the same per-block code. An input that several jobs of the call
read is rounded once and shared: the attention's `wq_a`, `wkv` and the compressor's two matrices all read one x, and
the shared expert's `w1` and `w3` read one too. The int8 values, the scales and the answers are bit for bit the same.
`MAYA_DS4_Q8_CHECK=1` checks the batched, shared rounding against the per-job one on every GPU at load (any
difference fails the start); `ds4_gguf_test --trims` checks every mode.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_Q8_BATCH` | on | `0`: a launch a job, as before (the same bits either way) |
| `MAYA_DS4_Q8_SHARE` | on | `0`: each job rounds its own input, even one another job of the call reads (the same bits either way); both `0`: as before |
| `MAYA_DS4_Q8_CHECK` | off | `1`: the batched, shared rounding checked against the per-job one on every GPU at load |

## DeepSeek: Q8_0 GEMVs on the tensor cores

A GGUF pack's Q8_0 matrices (the attention's projections, the shared expert, the output head) are read by `q8_mv`, one
lane a 32-value block with `dp4a`. With 3 to 16 columns - a DSpark verify window, a few requests at once - it is no
longer bound by the memory. `MAYA_DS4_Q8MV_TC=1` runs those calls on the tensor cores instead (`mma.sync` m16n8k32
int8, weights staged with `cp.async`): a block's integer sum is the same as the `dp4a` chain's and the float part keeps
`q8_mv`'s order of additions, so the answers are bit for bit the same. One and two columns stay on `q8_mv`, which
reads the weights at the memory's speed already. Compute capability 8.0 and newer (Ampere on), CUDA only; on Volta,
Turing and AMD the setting does nothing.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_Q8MV_TC` | off (0) | `1`: Q8_0 GEMVs of 3 to 16 columns on the tensor cores (the same bits); `2`: two columns too (no faster on an RTX 3090) |

## DeepSeek: BF16 GEMVs - rows a warp, and the tensor cores

A pack's BF16 matrices are read by `bf16_mv`, a warp a row, each lane reading every column's FP32 activations. With
4+ columns (a few requests at once, a verify window) `bf16_mv_rows_kernel` gives a warp 2-4 rows and streams the
weights past L1, so the activations stay cached: each row keeps its `fmaf` chain and `warp_sum`, the same bits. On by
default. `MAYA_DS4_BF16_TC` puts these GEMVs on the tensor cores (`mma.sync` m16n8k16): each FP32 activation is split
into three BF16 parts (hi + mid + lo, FP32's 24 bits), so every product is exact in FP32; the tensor cores sum
64-wide chunks and the chunks join FP32 running sums. Not the CUDA cores' bits (another order of FP32 sums), and
closer to the exact sums. Compute capability 8.0 and newer, CUDA only.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_BF16_ROWS` | 4 rows a warp at 4+ columns (2 at 16 columns and for two) | `1`: the stock kernel, a warp a row; `2` / `4`: that many rows a warp. The same bits. 4x CMP 170HX, `--tp 2`, 8 conversations: +9.8% |
| `MAYA_DS4_BF16_TC` | off (0) | `2`: every BF16 GEMV on the tensor cores, so a row's sums never depend on its batch; `1`: 3+ columns only (where they are faster). The answers change: against FP64 sums the error is 0.022-0.046 (mean, in units of 2^-24 x sum\|w x\|) where the CUDA cores' is 0.055-0.062. 4x CMP 170HX, `--tp 4`, 8 conversations: the dense GEMVs 0.37 -> 0.17 ms and the layer step 1.80 -> 1.48 ms; perplexity on held-out text 7.3578 -> 7.3655 (decode path), unchanged on the prompt path |

## DeepSeek: tensor-parallel layers without the host

A decoded layer whose routed experts are all in VRAM skips the host (no mailbox, no wait) when it runs on one GPU.
With `MAYA_DS4_HOST_FREE_TP=1` a tensor-parallel group's layer with every expert in its members' VRAM does the same:
nothing of it is on the CPU lane, and otherwise the lead's round trip through the host delays every member at the
next all-reduce. The tokens are the same either way.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_HOST_FREE_TP` | off | `1`: a tensor-parallel group's layer with every expert in VRAM decodes without the host, as a one-GPU layer does (the same tokens) |

## DeepSeek: a decoded token's small launches fused

A decoded token runs a few launches a layer that do almost nothing: the HC split (one warp) and its pre-norm (one
block), the attention input's int8 rounding and the layer's copy of the pre slots; and on a group's lead the router
stage - the layer's gate, the next layer's gate (the lookahead's guesses), the routing and the guesses, four launches.
`MAYA_DS4_HC_FUSE=1` runs the split and the norm in one launch and rounds the attention's input there (three launches
fewer a layer); `MAYA_DS4_ROUTE_FUSE=1` runs the two gates in one launch and the routing and the guesses in another.
`2` does the same for a DSpark verify window's rows too (`MAYA_DS4_HC_FUSE=2` also rounds the FFN's input for the
shared expert). On an EXL3 pack nothing is rounded - its GEMVs take the input as F32 - so `MAYA_DS4_HC_FUSE` there
runs the split, the norm and the pre copy in one launch (two launches and a copy fewer a layer). The old kernels stay;
at load, before any request, every GPU runs both paths on its first and last layers (random, edge and tie inputs) and
compares every byte - a difference fails the start, so the answers are the same. Not on a wave64 build (gfx908).

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_HC_FUSE` | off (0) | `1`: a decoded token's HC split and norm in one launch, the attention input rounded to int8 there (a GGUF; an EXL3 pack's input stays F32); `2`: a verify window's rows too, and on a GGUF the FFN input rounded for the shared expert (the same bits, checked at load) |
| `MAYA_DS4_ROUTE_FUSE` | off (0) | `1`: a decoded token's router stage on a group's lead in two launches instead of four; `2`: a verify window's rows too (the same bits, checked at load; one layer of lookahead, `DS4_AHEAD` 1, the default) |
| `MAYA_DS4_HC_MSN` | off (0) | `1` (with `MAYA_DS4_HC_FUSE=2`): a decode window's HC mix and its HC split and pre-norm - the attention's and the FFN's, after their `hc_post` - in one launch each instead of two (1024-thread blocks: the norm block runs the split's own code, each other block four mix blocks side by side). The same bits; compared at load (1, 3 and 16 rows) against the separate launches, a difference fails the start |
| `DS4_ROUTE_WARP` | off (0) | `1`: the fused routing's two top-k selections (`route_pair_kernel`) by one warp each instead of the whole block's barrier rounds - the same rule (the largest score, then the lowest index), so the same picks |
| `MAYA_DS4_X_EARLY` | off (0) | `1`: a decode window's rows of x go into the helper's request (host memory) from extra blocks of the router's gate launch, beside its dots, instead of `route_pair_kernel` storing them after the routing - the same bytes (with the one-token gate kernels: one row, or `DS4_ROUTER_ROWS` `2` / `0`) |
| `DS4_PUB_FOLD` | off (0) | `1`: the fused routing's last block to finish publishes the request (a system-scope fence, its row count, a fence, then the sequence number) instead of a one-thread publish launch after it - the same writes in the same order |
| `MAYA_DS4_KV_ONE` | off (0) | `1`: a decode window's attention core copies the ring's rows out, finishes the window's new KV rows (norm, rotation, rounding) and writes them back into the ring in one launch instead of three - the same bits (not a DSpark block, which keeps its ring as it was) |
| `MAYA_DS4_FIN_FOLD` | off (0) | `1`: the attention output's finish (its inverse rotation) in the few-queries sparse attention kernel, each block its own head's vector after its output; with `MAYA_DS4_KV_ONE=1` also q's rotation, in extra blocks of that launch - two launches fewer a layer, the same functions on the same vectors, so the same bits |
| `MAYA_DS4_GRAPHS` | off (0) | `1`: a decode step's whole window - every kernel, copy and event of the layer chain, one conversation a window, the async decode path - captured into a CUDA graph and replayed as a single launch, the per-launch host cost (and its sensitivity to a busy host) gone. One GPU or the threads form (`--threads`, `--tp 2`): a member's thread captures its own device's stream, its own journal, its own graph of the window, the members' hand-offs and all-reduces flag spins the kernels resolve at execution; a DSpark drafter is fine - the trunk's step and verify windows are the drafter's own (its draft chain stays eager, its per-position host syncs). Each graphs window runs ONE traversal, in capture mode: the host path runs once (as the eager path's does), every launch recorded; a bucket holds one window shape, and its execs replay re-fed from that traversal's journal (a dynamic site - a position, a ring slot, a sequence, a row count - re-fed with the window's own values; a static site's shape must hold), while a shape the bucket will not hold promotes the traversal's own capture as the bucket's next first run. The same kernels in the same order with the same values: the outputs are the eager path's, bit for bit. Anything that refuses - a capture error, a journal that cannot hold, a node that will not match - disarms graphs for the run (one line on stderr, the window running its own capture's graph first) and decode runs as before; the shapes this cut does not cover (a prompt, `--parallel`'s multi-conversation windows, HIP) run as before whether it is set or not. `MAYA_DS4_GRAPHS_DEBUG=1`: the match's, the fill's and every window's findings on stderr; `MAYA_DS4_GRAPHS_FUSE=N` (a test hook): a static site's shape bent from the Nth refill on, to prove the refusal-disarm machinery live. VRAM: a graphs run needs ~500-700 MiB of free VRAM beyond its usual reserve to instantiate; with `--reserve-mib` too low the instantiate runs out of memory and graphs disarm to eager (correct, just slower) - so give it a reserve with that much room (the `vram-late.txt` late-check usually adds a little on its own) |
| `MAYA_DS4_GRAPHS_DEBUG` | off | `1`: the graphs' bring-up findings on stderr - every window's launches, the refill's refusals with their kernels named, a capture that did not take and why |
| `MAYA_DS4_GRAPHS_FUSE` | off | `N`: from the Nth bucket-hit window on, a static site's grid is bent (compared only, never fed) - the bucket must refuse, re-capture, and the disarm must come within the recap budget with decode continuing eager and correct |

## DeepSeek: the router's weights in BF16

The router (384 experts x 5120 a layer) is read twice a decoded token a layer: its gate and the next layer's guesses.
DeepSeek-V4.1's GGUFs hold it in BF16, and the engine kept an F32 copy - 7.9 MB a read instead of 3.9. With
`MAYA_DS4_ROUTER_BF16=1` the BF16 rows stay as they are on the GPU and the kernels widen each value to F32 (exactly) and
sum the same products in the same order, so the logits are the same bits; the router's VRAM (~160 MB) goes to experts.
On AMD it is the default, with the router's loads four at a time a lane (gfx1151: 52 -> 21 us a read, decode +3.5%).
`MAYA_DS4_ROUTER_CHECK=1` compares every BF16 router at load against the F32 copy and against the host's replay of the
old kernel's sums (1, 3 and 40 rows, and the pair kernel of `MAYA_DS4_ROUTE_FUSE`) - a difference fails the start.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_ROUTER_BF16` | on (AMD), off (NVIDIA) | `1`: a BF16 or F16 router stays half-precision on the GPU (half the bytes, exact F32 widening); `0`: the F32 copy, as before |
| `MAYA_DS4_ROUTER_CHECK` | off | `1`: every BF16 router checked at load against the F32 copy and the old kernel's sums |

The HC mix and split (`hc_mix`, then a one-warp `hc_split`) run twice a layer. Where they are not fused as above,
one launch now does both: the block that finishes a token's last mix runs that token's split, with the same code, so
the values are the same. On NVIDIA they run on a second stream beside the attention and the MoE, off the layer's path,
so there the default keeps the two launches (`2` fuses them there too; not measured yet). On AMD, and with
`DS4_HC_STREAM=0`, they run on the layer's own stream and take the one launch.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_HC_MIX_SPLIT` | `0` | `1`: the HC mix and split in one launch where they run on the layer's own stream (AMD, `DS4_HC_STREAM=0`); `2`: on NVIDIA's side stream too; `0`: two launches everywhere, as before (the same bits every way; opt-in until measured) |

A GGUF pack's output head now takes 8 rows a pass instead of 4. Each pass reads the whole head (129280 rows, or a
GPU's share of them), so up to 8 rows (the drafter's block, a short verify window) read it once instead of twice, and
16 rows twice instead of four times. Each row's logits are the same bits at any count.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_HEAD_COLS` | 8 | a GGUF head's rows a pass, `1` .. `16` (it was 4; the same logits at any count) |

`MAYA_DS4_DECODE_TRIM=<bits>` takes four more small steps out of a decoded window, each checked at load the same way:
`1` the shared expert's swiglu rounds its output to int8 for its down GEMV, `2` q's norm rounds its output for wq_b,
`4` a verify window's compressor snapshot (four copies) and a ratio-1 layer's latent copy one kernel each, `8` the
DSpark drafter's hand-offs between its GPUs (`MAYA_DS4_DRAFT_DEV`) through host-mapped rows and a flag, as a layer
split's groups hand theirs, instead of copies through pinned memory and events. The bits add up (`15`: all four).

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_DECODE_TRIM` | 0 | bits: `1` s2's int8 input from the swiglu, `2` wq_b's from q's norm, `4` the snapshot and latent copies one kernel each, `8` the drafter's hand-offs by host-mapped rows (the same bits, checked at load) |

## DeepSeek: the attention's dense matrices re-quantized at load (opt-in, changes the answers)

A GGUF pack keeps its dense weights in Q8_0. Every decoded token reads all of them, and they take VRAM the experts
could use. `MAYA_DS4_DENSE_REQ=q5_k` re-quantizes the largest of them (the attention's `wq_b`, `wo_a` and `wo_b`) at load
with ggml's own quantizer. They then run as a GGUF's low-bit dense matrices do (ds4_iq's GEMV for a token, its FP16 rows
for a prompt). The first start converts them on the CPU (about 20 s for DeepSeek-V4.1-Flash) and keeps the result in
the pack (`<pack>/dense-req-<type>/`, about 3 GB for Q5_K). A later start reads that cache instead (about 2 s). A
cache from another source file or type is not used; delete the folder to free the space.

On an RTX 3090 (24 GB) with 128 GB RAM (Ryzen 7 9700X), DeepSeek-V4.1-Flash-1017 Maya-S, `--mmap-experts off`, `MAYA_DS4_DISK_SKIP_W=0.20`:

| | dense weights | experts in VRAM | chat decode | KL (10 questions) | 16K-token NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 (off) | 8.46 GB | 1,177 | 18.6 tok/s | 0.0194 | - |
| `q5_k` | 6.70 GB | 1,361 | 19.7 tok/s (+6%) | 0.0270 | +0.0049 |
| `iq4_xs` | 5.97 GB | 1,407 | 20.1 tok/s (+8%) | 0.0429 | - |

KL is against the unmodified model (no skip, Q8_0). `q4_k` and `iq4_xs` save a little more and change the answers two
to three times as much, so `q5_k` is the one to try. The gain comes from the experts the freed VRAM holds, so it is
largest where the CPU lane runs many experts, and nothing where VRAM already holds every expert.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_DENSE_REQ` | off | `q5_k`, `q4_k` or `iq4_xs`: the Q8_0 dense matrices below re-quantized to that type at load (changes the answers a little). The GPU kernels are in every build; the conversion needs the native-experts build (ggml) - without it the matrices stay Q8_0, with a log line |
| `MAYA_DS4_DENSE_REQ_MATCH` | `attn.wq_b,attn.wo_a,attn.wo_b` | the matrices it takes: a comma-separated list, a tensor whose name contains one of them |

## DeepSeek: projecting a direction out (`--ablate`)

`--ablate FILE` removes one direction r from every residual write: each layer's attention output and MoE output
become y - s r (r . y) right before `hc_post`. The use it is written for is abliteration (r a refusal direction), and
the pack is not changed. The direction comes from a `llama-cvector-generator` file (`direction.N`, pick N with
`--ablate-layer`) or from a rank-1 abliteration LoRA GGUF (`lora_a` = s r^T W, `lora_b` = -r, the
`abliterate.direction_layer` and `abliterate.scale` keys), whose direction, layer and scale it reads. An adapter is
applied only as a projection: it must carry the same direction on all three writers of every block (`attn_output_b`,
`ffn_down_shexp`, `ffn_down_exps`); one for some blocks only, without the routed experts, or for another depth is
refused. Its A halves are not used; on the weights it was computed against the result is the
adapter's, on other weights it is the exact projection rather than the adapter. Without `--ablate` nothing runs.
Measured with drafting off, 4x RTX 3090, four restart pairs alternating the two: decode 1.5-3.8% slower (about 3%),
no consistent prompt-speed difference.
With thinking on, a direction fitted on thinking-off prompts can need a higher `--ablate-scale`. On Maya-S, with the
refusal direction fitted at layer 22 on thinking-off prompts, 120 held-out harmful prompts, thinking "high" (4096
tokens): scale 1 refused 92, 1.375 refused 12 (thinking off, 256 tokens: 5 and 0). Neither refused any of 120
harmless prompts in either mode. The cost is the thinking: about 8,800 characters on a harmful prompt at 1.375
against 3,400 at scale 1 (medians), about 130 s a request against 76 s on 2x RTX 3090. Higher scales repeated
themselves more in the thinking; a direction refitted on thinking-on prompts did not help (one layer, one scale).

| Setting | Default | |
| --- | --- | --- |
| `--ablate FILE` (the config's engine `args`) | off | a control vector or a whole-model abliteration adapter (GGUF) |
| `--ablate-layer N` | the adapter's, or a one-direction file's | which `direction.N` of a control vector (1-4096) |
| `--ablate-scale F` | the adapter's `abliterate.scale` (x `adapter.lora.alpha`), else 1 | s, 1e-6 to 1e6; 1 removes the component along r, above 1 over-projects |

## Refusal ablation per request (`ablate`)

The direction above can be switched on and off per request, with no restart: the engine loads it once and each
request says whether its passes project it out. One name on every API: `"ablate": true` or `false` on OpenAI's Chat
Completions and Responses, Anthropic's Messages and Maya's model API (`/api/chat`, `/api/generate`: top level or in
`options`). A request that leaves it out takes the model's default, the Models page's **Refusal ablation** switch
(stored as the config's `ablate.default`, applied at once). The web chat has its own switch per chat (Settings, under
the sampling settings), which starts at the model's default. Off by default everywhere.

The switch is there only when the model has a direction file and its engine projects one: DeepSeek (`maya-ds4`),
MiniMax (`maya-mm3`, not with `--tp`: the tensor-parallel path does not project), and GLM-5.3-Flash and GLM-5.3
(`maya --glm-pack ... --ablate FILE`, a control vector of the model's hidden size; not on the Mac engine) and
Inkling-2-Mini (`maya-ik2`, not with `IK2_EP` / `IK2_TP`, which sum the residual on the other card) and
Qwen4-35B-A3B (`maya-qwen4moe`, on its CPU, CUDA, HIP and SYCL backends). Qwen has
none. Maya's own direction files are published for DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, GLM-5.3-Flash, GLM-5.3 and
Inkling-2-Mini, and Qwen4-35B-A3B's is fetched the same way from its repo (the setup downloads them, see below); for
another model `tools/ablate_fit.py` fits one. On GLM the projection covers every write of the
main layers on every path - the decode token, the verify windows, the batched rows of `--parallel` (each row by its
own conversation), the prompt chunks, every card of a split and the experts the CPU lane computes (they join the FFN
output before it is projected; the lossy `MAYA_GLM_DEFER_CPU` deferral is skipped for a projecting conversation). The
draft heads (the MTP block, DFlash) only propose tokens and are left as they are: the main layers check every draft,
so the tokens kept are the ablated model's. On Inkling-2-Mini the projection covers the two writes of every layer
visit - the attention's (the short conv's output, before it joins the stream or starts a block) and the MoE's - so the
three passes of the looped core each project their own: the token path, the verify windows, the prompt chunks, the
batched rows of `--parallel` (each row by its own conversation), two GPUs and the offload path with the experts in RAM.
The drafter (the DSpark model and the prompt lookup) only proposes: the main layers check every draft, so drafting
on and off give the same tokens with the direction on. On Qwen4-35B-A3B the projection covers the two writes of
every layer - the attention's or Gated DeltaNet's output and the MoE's, before they join the four hyper-connection
streams - on every path: the token, the verify windows, the prompt chunks and the batched rows of `--parallel`, on the
CPU and on the CUDA, HIP and SYCL backends. The streams also carry the token's embedding and the per-layer embeddings
(PLE), which no write projection reaches, so removing the component once (scale 1) leaves most refusals in place; the
model's file sets `maya.ablate.scale` 1.75 (an over-projection: each write's component along r is turned past zero),
measured on UD-Q4_K_XL and UD-IQ1_S. The MTP drafter only proposes and the projecting trunk checks every draft, so the
tokens kept are the ablated model's; as without a direction, a verify window's rows can round differently from
one-token steps, so a long answer with drafting on can be worded differently from one with drafting off. Without a file, the Models page
and the Chat show no switch, `/health` and `/props` say `"ablate": {"available":
false, ...}`, and a request with `"ablate": true` gets a 400 (an answer that came back unchanged could not be told from
one that was ablated).

How it runs: the server starts the engine with `--ablate FILE --ablate-default off`, and the engine says `INFO
ablate=1` when the direction is loaded. A request with ablation on carries `ablate=1` on its engine line; one with it
off carries nothing, so its line and its answer are the same as without a direction file. Under `--parallel` each
conversation has its own setting: a step that holds several conversations projects only the rows of those that asked
(the projection is a block per row, so a projected row has the same bits as with the startup flag, and the others
are not touched). A conversation's cache was read with one setting: a request with the other one starts it over (no
cached prefix, restore point, kept conversation or shared start is reused across the two), and an ablated
conversation is not kept as a slot or a shared start.

| Setting | Default | |
| --- | --- | --- |
| `ablate` (request field) | the model's default | `true` / `false`; `true` needs a loaded direction (else a 400) |
| Models page: Refusal ablation | off | the default for requests that leave `ablate` out (no restart) |
| `--ablate-default on\|off` (engine) | on (the startup flag as before) | off: loaded, projected only for requests with `ablate=1` |

**Direction files.** A model's repo can ship `<Model>-refusal-direction.gguf` in its `refusal-directions/` folder: a control vector
GGUF (`general.architecture` `controlvector`, one F32 tensor `direction.1` of the model's hidden size) with
`maya.ablate.scale` (its strength; `--ablate-scale` overrides it), `maya.ablate.fit_layer` (the layer it was taken
at), `maya.ablate.model`, `maya.ablate.fitted_on` (the quant it was fitted on) and `maya.ablate.version`. A config
names it as `"ablate": {"file": "<path>", "fitted_on": "<quant>"}` (optional `"scale"`), with `--ablate FILE
--ablate-default off` in its engine `args`. The setup downloads the file from the `refusal-directions/` folder of the
model's own Maya repo, or from the repo's top when that folder has none (`GLM-5.3-Flash`, `GLM-5.3`,
`DeepSeek-V4.1-Flash`, `MiniMax-M3.1-Flash`, `Inkling-2-Mini` and `Qwen4-35B-A3B-refusal-direction.gguf`, a few KB, into
`<models folder>/refusal-directions/`), and writes both; when the repo has none yet, there is no connection or the file
is not a direction for that model, the setup goes on without it and the switch stays off. A file named by hand (outside
that folder) is kept as it is.

**Fitting a direction** (`tools/ablate_fit.py`): `prompts` writes the prompt sets (harmful and harmless, each split
into fitting and held-out prompts, and everyday prompts for coherence); `probe` writes a random direction of the
model's hidden size; with `MAYA_ABLATE_CAPTURE=<file>` set for the engine and the probe as the config's direction,
`collect` sends each prompt once with `"ablate": true` and one token to generate - the engine then reads out every
residual write of the prompt's last token into the file instead of projecting - and `fit` takes the difference of the
two sets' mean residual at each layer, ranks the layers on the held-out prompts and writes the best one's direction
with its `maya.ablate.*` metadata. `eval` measures a direction against a normal server: the refusal rate on the
held-out prompts with ablation off and on, and loops, empty answers and length on the everyday prompts.

On a looped model (Inkling-2-Mini) a "layer" of the fit is a layer **visit**: the engine reads out the two writes of each
of the 48 visits in the order they run, so `fit` ranks the 48 visits (those from 20% to 80% of the depth are
candidates) and the direction of the best one is written (`maya.ablate.fit_layer` is that visit's index, 1-48) - the
sum of the writes up to a visit stands in for the stream there, as the streams' mean does on DeepSeek. The file's one
direction is then projected out at every visit's writes, as on the other models. A prompt is read in one chunk for the
fit (up to 512 tokens: the fitting sets' prompts are well below that).

On Qwen4-35B-A3B (hyper-connections, four streams) `collect` sums the plain writes as everywhere else, and
`MAYA_ABLATE_CAPTURE_MODE=res` reads the streams' mean of the residual each mixer reads instead (two records a layer,
already the residual: not for `collect`'s sum). The shipped direction is the writes' sum entering layer 26 (of 40),
thinking off and on pooled, fitted on UD-Q4_K_XL; `fit`'s own pick (the layer whose direction separates the held-out
prompts best, 17) still refused 88% of 25 held-out prompts at scale 1 and 12% at 1.5, so the layer and the scale came
from measured refusal rates, not from the separation score.

## DeepSeek: tensor parallel 2 on Maya's own quants

`--tp n` splits each expert's FFN between the group's GPUs, and a GGUF's experts split only in whole blocks of their
type: Maya's quants use 256-value blocks, n_ff 2304 = 9 blocks, so `--tp 2` (or 4 or 8) splits them no way. A `--tp`
you asked for and the pack's shapes do not split in gets a loud warning that names the reason, the widths that fit
and the settings that widen what does, then falls back to the widest that fits - the layer split when nothing fits,
each GPU its own layers. The warning rather than an error is deliberate: configs written by earlier setups carry such
a `--tp` (the setup put `2` on every two-GPU DeepSeek config), and stopping at start would take them all out until each
was re-run through setup. `MAYA_DS4_TP_ERROR=1` makes it an error for whoever would rather hear it at start. `MAYA_DS4_TP_GGUF_UNEVEN=1` lets a member take whole
blocks as even as they go, 5 + 4 for
two GPUs, with the odd block going round the members layer by layer, as EXL3's split128 does. Each member loads,
streams and swaps its own range, the shared expert is split at the same range, and each member's exact expert bytes
are fitted to its own VRAM (a slot fewer at a time when the mean overshoots). A member's prompt copies carry only its
own part (its gate / up rows and its columns of the down), not the whole expert. With `DS4_FLOW_TP=1` its members take
the prompt flow too, each streaming its own rows, the down gathered on the GPU (on a disk-streaming box the group's
prompts are much slower off the flow).

This is an experimental opt-in, not a general prompt speed-up. On two RTX 4090s connected by PCIe without NVLink,
forcing the two-member group instead of the automatic layer split reduced mean prompt reading from 1,092 to 224
tokens/s at about 9.2K tokens and from 1,867 to 590 tokens/s at about 36.5K tokens ([#888](https://github.com/mw00/project-maya/issues/888)).
Compare both layouts on your own link and workload before enabling it.

`MAYA_DS4_TP_CHECK=1` checks every expert format and rotation at load, before any request: one token through each
member's parts as decode runs them, summed on the host and compared with the whole expert and shared expert (more than
1e-3 of the largest output fails the start), and each member's prompt copies on its GPU against the file's bytes, bit
for bit.

A group's members rarely have the same room left for experts: the DSpark drafter, the head and some buffers sit on one
GPU, and the GPUs may differ in size or in what other programs hold. Each VRAM expert takes its part on every member, so
with equal parts the tightest member sets how many experts fit and the others keep VRAM unused (#766). On a GGUF pack
Maya now sizes the parts from the rooms themselves: the load measures each member's room for experts after its dense
weights, caches, buffers and the drafter's experts, gives each member a part of every layer's FFN in proportion
(units of the experts' block, 128 values at least; the shared expert follows), and loads again with those parts, so
every member fills up. It does so only where it pays (the experts do not all fit, and the parts hold at least one more
expert a layer); the second pass reads the dense weights again, mostly from the page cache. The start log says what it
chose (`tensor parallel group 0: the experts' room each GPU has left ...`). One GPU, a layer split and a group whose
experts all fit load as before; a group with uneven parts gives slightly different text from the even split, as any
split change does.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_TP_GGUF_UNEVEN` | off | `1`: a GGUF's experts split in whole blocks, as even as they go, so its group can form; with `MAYA_DS4_HELPER`, the helper takes the group's layers too (on its lead). On PCIe without NVLink, compare prompt speed with Maya's automatic layer split before enabling ([#888](https://github.com/mw00/project-maya/issues/888)) |
| `MAYA_DS4_TP_ERROR` | off | `1`: a `--tp` asked for that the pack's shapes do not split in (a GGUF's expert blocks, the heads) stops at start instead of falling back. Off, it warns - naming the reason, the widths that fit and the settings that widen what does - then falls back to the widest that fits, the layer split when nothing fits; that is the default because configs from earlier setups carry such a `--tp` and must keep starting |
| `MAYA_DS4_TP_CHECK` | off | `1`: each member's parts checked against the whole expert at load |
| `DS4_TP_SHARES` | from the members' rooms (GGUF packs) | the parts by hand instead, in whole blocks: `w0,w1,..` a member's share of each layer's FFN, `:` between patterns that go round the layers, `/` between groups (`4,5`: the lead 4 of 9 blocks); `off`: the split as before (even, or `MAYA_DS4_TP_GGUF_UNEVEN`'s) |
| `MAYA_DS4_FLOW_DOWN_SHARE` | off | `1` (with `DS4_FLOW_TP=1`): a group's members read each streamed expert's down from the files once, through the page cache (dropped once every member read it), where each member read it from the disk itself - the same bytes |
| `MAYA_DS4_FLOW_AR_DMA` | off | `1` (on the flow, `DS4_FLOW_TP=1`, and a group of three members or more, with the wire's sums in FP16 - `DS4_AR_F16`, on by default): a prompt chunk's all-reduce goes through `chunk_allreduce`, the helper the batches off the flow already use - the DMA reduce-scatter (`ar_rs16_kernel`), or the host's sums when `MAYA_DS4_AR_HOST` covers the group - instead of the group's F32 kernel all-reduce: the same rows, in FP16 on the wire. Two members and `DS4_AR_F16=0` are unchanged. On four mixed-capacity GPUs (two RTX 3090s, two CMP 170HX), weighted `--tp 4`, 50K-token prompt, `--prefill-chunk 4096`, `DS4_FAT_ROWS=64`, three repeats: 1,623.7 tok/s with the setting off, 1,684.5 with the DMA path, 1,734.0 with `MAYA_DS4_AR_HOST=4` and its four threads; decode 62.7 / 62.0 / 65.7, inside that box's noise (two copies of the same binary differed by 7% in decode across arms) |
| `MAYA_DS4_FLOW_DOWN_PART` | off | `1` (with `DS4_FLOW_TP=1` and `MAYA_DS4_TP_GGUF_UNEVEN`): each member copies only its own columns of a streamed expert's down to the GPU, compacted where it was read, not the whole down and a gather there - the same bytes in its slot (`MAYA_DS4_TP_CHECK` checks them at load) |
| `MAYA_DS4_TP_BORROW` | off | `1` (with `DS4_FLOW_TP=1`): a group's members lend the prompt path the room of their last expert slots for its buffers, as one GPU does, so larger chunks (16K / 32K tokens) leave the decode as many VRAM experts; the experts under the buffers stream during the prompt and are read back after it (its time logged, as the decode waits for it) |
| `MAYA_DS4_EXL3_LEND` | off | `1` (opt-in until a DeepSeek EXL3 pack has run it on our machines; never on one GPU, where lent buffers gave wrong answers): an EXL3 pack (its CPU-lane experts copied into RAM) with the expert cache on, on two GPUs or more: every GPU lends the prompt path the expert cache's recent slots for its chunk buffers while a prompt runs - copies of CPU-lane experts, which stream from RAM meanwhile and are copied back after it - so the chunk buffers hold no VRAM of their own between prompts and a larger `--prefill-chunk` costs the decode nothing (8192: as large as the recent slots and the RAM allow - the chunk is lowered to what each GPU's recent slots hold, and the host buffers grow with it). On such a GPU the cache's swap slot sits before the recent slots, so no expert without a copy in RAM is ever lent. A layer of a lending GPU that every expert fitted keeps one of them in RAM, so it has the cache's slots to lend. RTX 3090 + eight RTX 5060 Ti, EXL3 3.5 bpw, `--prefill-chunk 8192` (7424 lent) against 4096 without it: a fresh 118K-token prompt 1,490 -> 1,748 tok/s, an agent's turn of 4,100 tokens 10.1 -> 8.1 s, 1,040 tokens 4.4-4.9 -> 4.1-4.7 s, 5,456 experts a 5060 Ti in VRAM instead of 5,040 (decode at 130K context 54-64 -> 64-70 tok/s), perplexity 3.4117 -> 3.4083. `DS4_CHECK_LEND=1` compares each lent slot's bytes before and after. A layer split that lends refuses to load where its layers keep too few recent slots for the chunk (a smaller `--prefill-chunk` then) |

A group of two sums its members' partial rows (the attention output's and the MoE's, every layer) by writing its whole
partial out to host-mapped memory and then reading the other's in, four bytes a lane - one direction of the links at a
time. `MAYA_DS4_AR2=1` (the default on NVIDIA since v1.1.55: prompts +1.5% at 8K and +3% at 32K on 3x V100, `--tp 2`) does a prompt chunk's all-reduces in one launch that writes and reads in 128 KB pieces, the
other member's rows read 16 bytes a lane: the same sums, bit for bit. `2` also sends both partials as FP16 (half the
bytes; both members round theirs alike, so they stay equal, but the sums are FP16's, not exact).
`MAYA_DS4_AR2_DECODE=1` takes the decode windows' all-reduces to the same kernel, exact; `2` sends them as FP16 too, as
`MAYA_DS4_AR2=2` does a prompt's (half the bytes of every decode step's two all-reduces a layer, where the rows go
through host memory). A group of three or more is
unchanged, except on the flow (`DS4_FLOW_TP=1`) with `MAYA_DS4_FLOW_AR_DMA=1`, which takes its prompt chunks' sums
to the helper the batches off the flow already use (`MAYA_DS4_FLOW_AR_DMA` above). `ds4_gguf_test --ar <GPU> <GPU>` checks both
against the host's sums on two GPUs and times them.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_AR2` | `1` on NVIDIA, `0` on AMD | a group of two's prompt-chunk all-reduces: `1` pipelined in one launch, the same sums; `2` FP16 on the wire (half the bytes, the sums FP16's); `0`: as before v1.1.55 |
| `DS4_XFER_TIMEOUT_S` | 600 | Intel GPUs with `MAYA_SYCL_MULTI_DEVICE` (a layer split across cards): the hand-offs between cards wait on the host - the producer for its device-to-host copies, the consumer for the flag - and a flag that arrives no sooner than this many seconds writes one line and ends the process (a worker thread that never returns would leave the watchdog nothing to restart). The first use of a kernel compiles it, which can take minutes on these drivers, so the default is 600 |
| `DS4_STREAM_PRIO=0` | high | multi-GPU DeepSeek (a `--tp` pair): create the prompt all-reduce's streams at default priority instead of the highest the device reports. A VFIO-passthrough RDNA2 box wedges on the first request the moment these streams are high priority (lost completions, cold GPU, see #1027) even with `GPU_MAX_HW_QUEUES=3`; setting 0 keeps that box usable. Unset (the default) keeps today's high-priority streams everywhere else |
| `DS4_AR_F16` | on (FP16 on the wire) | a group of three members or more: `0` sums the members' partials exactly, in FP32 and in member order, in the decode (`ar_rs_kernel`) and in a prompt chunk's all-reduce (`allreduce_dma`: the same pieces' schedule with the FP32 rows, twice the bytes over PCIe - on 4x CMP 170HX at PCIe Gen2, `--tp 4`, a 32K prompt reads at 1,276 tok/s against 1,618 with FP16); unset or `1`: FP16 partials and sums (half the bytes; each partial rounded and clamped to FP16's range). Before this, `0` reached the decode only. The host-summed path (`MAYA_DS4_AR_HOST`, five members or more) stays FP16 |
| `DS4_AR_ZC_BLOCKS` | 1024 | the grid of a prompt chunk's zero-copy all-reduce kernels at most (three members or more: the sums and the gather read over PCIe from host memory). Their threads mostly wait on those loads, so a full grid holds every SM and the compute it should overlap (the next attention slab's) waits; a few blocks keep the link as busy. The same bits at any value. 4x CMP 170HX, PCIe Gen2 x16, `--tp 4`, `DS4_AR_F16=0`, 32K prompt: 1,273 tok/s at 1024; 1,382-1,402 at 4; 1,340 at 2; 1,175 at 1. A faster link wants more |
| `MAYA_DS4_MOE_LATE_PART` | off (0) | `1`: a tensor-parallel group's decode MoE sums the members' partials first and adds the host's answer (the CPU lane's / helper's experts) after that all-reduce, on every member, in F32 - instead of the lead waiting for the answer before it joins the all-reduce. The answer is no longer rounded with the lead's partial, so the answers can change (not with the per-pick lane answers or `MAYA_MIXED_HELPER`) |
| `MAYA_DS4_ATTN_PF` | off (0) | a mask (with `MAYA_DS4_MOE_LATE_PART=1`): while a member waits for the host's answer, blocks beside the wait read the next layer's dense weights ahead into the GPU's caches (the Infinity Cache of an RX 7900 XTX) - `1` the attention's GEMVs (`wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`), `2` the compressor's, the indexer's and the router's, `4` the shared expert's - and stop when the answer arrives. Nothing is written but a stop word, so the results are the same. HIP: two read-ahead blocks a multiprocessor |
| `MAYA_DS4_LATE_POST` | off (0) | `1` (with `MAYA_DS4_MOE_LATE_PART=1`): the answer's add and the MoE's HC post in one launch (the add's 16-byte order, then `hc_post`'s expression on each sum) - the same bits, one launch fewer a layer (not with the HC mix on its side stream or an ablation) |
| `MAYA_DS4_AR2_DECODE` | off (0) | `1`: a group of two's decode-window all-reduces in the same kernel, exact; `2`: FP16 on the wire (half the bytes, the sums FP16's - the answers can change) |
| `MAYA_DS4_AR_POST` | off (0) | `1` (a group of two with `MAYA_DS4_AR2_DECODE`): the attention's all-reduce applies the HC post (`hc_post`) to each summed value in the same kernel - the same expression on the same sums, one launch fewer a layer (not with the HC mix on its side stream or an ablation) |
| `DS4_AR_P2P` | off (0) | `1`: a group's all-reduce buffers in its first GPU's memory (above); `DS4_AR_P2P_LOG=1` names a group that stays host-mapped |
| `--prefill-chunk` (DeepSeek, default) | auto: 4096 / 8192 | the prompt chunk a PC sets when the model loads, by the share of the experts on the CPU lane (estimated from the VRAM and the pack): under 40% 4096, 40% and above 8192 (the engine log prints `prompt chunk 8192 (about N% ...)`); a prompt streams every expert from RAM once a chunk, so where the RAM holds most of them the larger chunk reads long prompts up to ~19% faster. With 40% and above on the CPU lane and each layer on one GPU (several GPUs, one pipeline) the chunk is 16384 and the prompt path borrows the room of the expert cache's last slots for the length of a prompt instead of keeping its own buffers (one GPU always did): the experts' room grows by ~7-10% (the decode up to 2-4% faster) and prompts of 12K-30K tokens read 5-12% faster, 2 x V100 (Maya-XS, 8000 MiB reserve) 12K +10%, 20K +9%, 29K +12%, 1K-3K unchanged, 8K about -3% (the lent experts are read back after the prompt: 0.3 s). While the prompt runs, the lent experts' file ranges are read into the page cache by 4 threads so that the read-back is not the disk's (`DS4_LEND_PREFETCH=0` off; only where the RAM has four times their size to spare; Linux and Windows file cache). `DS4_BORROW=0` keeps the 8192 chunk and its own buffers. `--prefill-chunk N` sets it by hand. Beside a helper engine that takes a prompt chunk's own experts (`DS4_RHELPER_PROMPT` on a cold lead, `DS4_RHELPER_COLD`) the chunk is 4096 whatever the share, and no room is borrowed: the helper engine takes at most 4096 rows a chunk, and with a larger chunk those layers ran on the lead alone, which streamed the helper engine's own experts from the files again. DeepSeek-V4.1-Flash-1214 Maya-XS on two B60s split by layers with an MI50 helper engine beside each: the 8K prompt took 31.8 to 32.8 s with `--prefill-chunk 4096` against 55.4 to 56.0 s at the defaults of the engine before this, and 26.6 to 26.8 s once nothing is read ahead either (the last subsection of *DeepSeek: loading the experts*) |

`DS4_AR_P2P=1` puts a group's all-reduce buffers and flags in the memory of its first GPU, the other members reaching them by peer access, where the host-mapped rows were a round trip through RAM. The buffers are moved at the end of the load (peer access enabled earlier broke the load's other kernels). A group of up to four members takes it only when every member's BAR1 is at least 1 GiB (ReBAR on: the kernels' loads and stores through a 256 MiB window hung, even for 64 KB); other groups, and a buffer the first GPU has no room for (raise `--reserve-mib`), stay host-mapped. On AMD (HIP builds) the buffers stay host-mapped whatever the BAR (the peer buffers hung the first request on a pair of RX 7900 XTX, #809); the BAR size in the log is read from the card's largest BAR there. Measured on 6x RTX 3090 (tensor parallel 2, three pairs), 12K real-text prompt: prefill 1041 -> 1290 tokens/s, 24K: 1116 -> 1399, decode 96 -> 103 (one stream); tensor parallel 3: no change. The output of this engine is not bit-for-bit repeatable with or without it (last-row logits differ by up to ~4 between two runs of the same setup); the sums themselves are the same.
| `MAYA_DS4_HIP_PEER_AR` | off (0) | a tensor-parallel pair's prompt-chunk all-reduces straight between the two GPUs' VRAM, exact (member 0's partial plus member 1's): HIP, and NVIDIA built with `DS4_CUDA_PEER_AR` (on; NVLink pairs ~1.3x faster long prompts on 8x RTX 3090). `auto` compares host, AR2 (when unset) and peer once at startup for eligible TP2 prompt groups; `0`/unset: the existing transport, no probing; `1` forces compatible P2P without timing. Requires bidirectional peer access and spare VRAM; explicit AR2 and flow groups retain their paths. `DS4_PEER_AR_TIMEOUT_S` (60) bounds a rank's wait for its partner. See [HIP_PEER_PREFILL.md](HIP_PEER_PREFILL.md) The peer pool is two full chunk rows a GPU (168 MiB at a 4096-token chunk, 336 MiB at 8192) where they fit beside the experts; where they do not, `1` and `auto` take a **piece ring** instead of giving the pair up to the host transport: 1 MiB slots, 2 MiB a GPU whatever the chunk, the row reduced piece by piece with the same exact two-GPU sums (the start-up line says "a piece ring"). `piece` asks for the piece ring from the start |
| `MAYA_DS4_PEER_VMM` | off (0) | `1` (CUDA builds): a tensor-parallel pair's peer buffers - the exact peer prompt all-reduce's receive rows and flags (`MAYA_DS4_HIP_PEER_AR`) and `DS4_AR_P2P`'s - are VMM allocations (`cuMemCreate` + `cuMemSetAccess`) granted to the partner alone, instead of `cudaDeviceEnablePeerAccess`, which maps the partner's whole context through its BAR1 aperture and fails wherever the engine holds more than BAR1 on each GPU (RTX 4090 D 48 GB: a 32 GiB BAR1 against 45-48 GB of DeepSeek EXL3 a GPU, #1202). The same transport and the same sums (member 0's partial plus member 1's), so the same answers; nothing else of either GPU's memory is mapped for the other. On 2x RTX 4090 D (EXL3 2.9 bpw, `--tp 2`) the prompt-chunk all-reduce is several times faster and a long prompt is read faster, decode is the same, and almost none of BAR1 is in use. `init_peer_ar` needs about three chunk rows free when it runs (544 MiB at chunk 8192 with `auto`): a fresh pack at the default reserve can come out short and keep the host transport (the log's `peer prefill all-reduce unavailable` line), so give it `--reserve-mib` (1000 there). With the peer prompt all-reduce on, `DS4_AR_P2P` leaves the unused chunk rows host-mapped. The driver entry points are looked up at run time (no libcuda link). HIP builds: unchanged |
| `MAYA_DS4_BAR1_GB` | off (read from sysfs) | the BAR1 aperture size in GB, given by hand where no sysfs table says it (Windows; `nvidia-smi -q` shows it under "BAR1 Memory Usage"). The load's BAR1 line also says whether each GPU has peer access to the group's first |
| `DS4_PEER_AR_PROBE_MS` | 3000 | `MAYA_DS4_HIP_PEER_AR=auto`: each pair's startup measurement budget in ms, from after its setup; a probe that does not finish in time keeps the host transport |
| `MAYA_DS4_HIP_PEER_AR_DECODE` | off (0) | a tensor-parallel pair's **decode-window** all-reduces straight between the two GPUs' VRAM (HIP, and NVIDIA built with `DS4_CUDA_PEER_AR`), exact - the same two-GPU sums as the host transport and `MAYA_DS4_AR2_DECODE=1`. `1`: windows of two rows or more (a verify round's); `2`: a single token's window too. Its pool is two slots of 16 rows a GPU (640 KiB for DeepSeek-V4.1-Flash), set up after the experts; a pair without peer access or without that room keeps its transport, and the start-up line says which pairs have it. A timed-out partner is looked for at each verify, before a token of the window is read. With `MAYA_DS4_PEER_VMM=1` (CUDA) the pool is granted to the partner per allocation, as the prompt pool's, instead of through context-wide peer access - which fails on GPUs that hold more than their BAR1 (2x RTX 4090 D 48 GB: one-row windows 9.1 against 18.7 us, four rows 16.1 against 50.1, `tests/ds4_ar_decode_latency.cu`; a one-row decode step 3% shorter). With `MAYA_DS4_AR_POST=1` a window the pool takes keeps the HC post in its own launch (the fused form is AR2's kernel); `MAYA_DS4_MOE_LATE_PART` and `MAYA_DS4_LATE_POST` act on the summed rows, whatever the transport |

## DeepSeek: helper memory in the Monitor

With `MAYA_DS4_HELPER`, the Monitor shows the helper's allocated expert pool as **Helper experts**, separately
from the drafter, the primary expert pool and the driver's miscellaneous memory. A dedicated helper outside
`--gpus` has its own GPU row. The byte count is the actual allocated pool (including recent-expert slots),
not the configured memory limit; small helper working buffers remain in the driver's miscellaneous category.

The expert-placement bar describes **Primary cache and RAM backing** when the helper is active. Helper copies
are not added to those unique-expert counts: CPU backing remains available for fallback. The note reports the
profiled cached-expert count and helper selections per evaluated token, and identifies helper failure. The
primary-cache hit rate continues to exclude helper execution; no routing or cache policy changes.

## DeepSeek: the DSpark drafter's blocks on a group's members

The drafter's blocks run whole on the drafter's group's lead, and their VRAM experts come out of the lead's room. A
tensor-parallel group's members hold the same trunk slots, so every drafter byte on the lead leaves as many idle on
the other members. `MAYA_DS4_DRAFT_DEV` puts each block on a member of its own: its weights, ring and VRAM experts on
that GPU, out of that member's room (the 99% rule as before, the extra experts only while the member keeps the next
tightest member's room), so the tightest member has more left for the trunk. Each block's GPU projects the taps
itself; between two blocks on different GPUs their rows go through pinned host memory, as a layer split's groups
hand theirs. The load line names the blocks a GPU holds (`+ blocks 0`).

How many of a block's experts VRAM keeps: on one GPU, all of them as the room goes; on a group of several, once the
expert profile has seen the drafter, those that take 99% of the block's routes, and more only while its member keeps
the room of the group's next tightest member - the rest on the CPU lane. `MAYA_DS4_DRAFT_VRAM` sets it instead: each
block keeps up to that many, the profile's hottest, as the room goes; the rest on the CPU lane, so the trunk keeps the
room. A request's log then says how many of the drafter's picks took the CPU lane.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_DRAFT_DEV` | off (every block on the lead) | the member each DSpark block runs on: one number for every block, or one a block (`1,0,0`: block 0 on member 1, the others on the lead); 0 is the lead |
| `MAYA_DS4_DRAFT_VRAM` | off (placed as above) | the most VRAM experts each DSpark block keeps, its profile's hottest: one number for every block, or one a block (`96,48,32`); 0 .. a block's experts (128) |
| `MAYA_DS4_DSPARK_AUTO_YIELD` | off (0) | opt-in: when DSpark is on and the main trunk's routed experts fit less than `MAYA_DS4_DSPARK_AUTO_YIELD_THRESHOLD` (default `0.60`) of their bytes in the group's tightest member's remaining room before the DSpark blocks take room, put DSpark's routed experts on CPU/RAM (or at most `MAYA_DS4_DSPARK_AUTO_YIELD_HOT`, default `0`, per block) so the trunk keeps the VRAM. Explicit `MAYA_DS4_DRAFT_VRAM` wins over the auto rule. The load log prints the main fit/budget/want and the decision. Placement can change last-bit sums/greedy output, so the policy is opt-in and off by default. On a 48 GB GPU with this pack the main fit measured 0.16-0.38, always below 0.60: the threshold is effectively "on = yield all" there, and `HOT` is the knob with a range. A tensor-parallel sweep of HOT 0/4/8/16/32 and repeated A-B-A-B runs found no reproducible throughput difference from the default placement (single-run differences did not repeat); keep the default off. |

`MAYA_DS4_MARKOV_Q8` keeps the drafter's markov head (its F16 bias over the vocabulary, about 66 MB, read in full by
every drafted token) as Q8_0 blocks instead, rounded from the pack as it loads (the pack is not changed): half the
bytes each step reads and half the VRAM. It applies on the drafter's lead and on a head group's members that split
the markov steps (`DS4_MK_SPLIT`). This changes outputs of the drafter: the bias moves by the rounding, so some drafts
may change and fewer or more may be kept. Every draft is still verified, so the answer's tokens stay the model's own
choices. **Default: on** when the drafter is loaded and the pack's markov head is an F16 / BF16 `[vocab][rank]` table
with the rank in whole 32-value blocks (since v1.2.34, default); `MAYA_DS4_MARKOV_Q8=0` turns it off,
`=1` turns it on (the load fails if the rank is not whole 32-value blocks); any other value fails the load. The load
log says which way it went (`... (DS4_MARKOV_Q8=0 disables)` for the default, `... (DS4_MARKOV_Q8)` when asked).

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_MARKOV_Q8` | on when the pack's markov head is F16 / BF16 `[vocab][rank]` and the rank is whole 32-value blocks (else off) | `1`: the DSpark markov head as Q8_0 blocks (half its bytes and memory; the drafts may change, the verified answers do not); `0`: off (the F16 / BF16 head as it is) |
| `MAYA_DS4_MTP_QUANT` (`DS4_MTP_QUANT`) | `mxfp4` on F32 FITQ drafters; off (native EXL3) on EXL3 packs | re-quantizes DSpark routed experts (`mtp.*.ffn.experts.*`) on first load into `mxfp4`, `q2_k`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `q3_k`, or `iq4_xs` and caches them under `<pack>/mtp-<tag>-L<il>.bin` (on EXL3 3.5 bpw, `iq2_xxs` shrinks the 6-bit DSpark experts from 10.21 GB to 3.50 GB, freeing 6.71 GB of VRAM on the drafter GPU for extra trunk experts; every draft is still verified by the trunk) |

`MAYA_DS4_DRAFT_GPU` instead names the GPU IDs printed at startup, including GPUs in different target TP groups.
For a target split over a two-card group and a third card, `2` puts every drafter block on GPU 2; `0,1,2` puts one
of three blocks on each GPU. Blocks still run whole and in order. Their dense weights, attention state and expert
storage belong to the chosen GPU; expert placement charges its target group, preserving the target's shared-slot
budget. The existing pinned-host handoff carries rows between blocks on different GPUs.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_DRAFT_GPU` | off (existing placement) | one selected GPU ID for all DSpark blocks, or one ID per block; cannot be combined with `MAYA_DS4_DRAFT_DEV` |

This is an opt-in placement experiment, not a speed recommendation. Moving blocks changes the target's available
expert-cache room and adds transfers at device boundaries; compare end-to-end throughput and draft acceptance.
It requires loaded DSpark blocks. An unknown/unselected ID, malformed list or wrong block count fails loading.

## RDNA4 EXL3 matrix prefill

For HIP gfx12 GPUs running EXL3 experts, these switches select the matrix
prefill path, opt-in on RDNA4 devices for now (`EXL3_WMMA_GFX12=1`), with 16-row tiles.
Use the exact `EXL3_*` names in the config's `env` or with setup's `--env`;
these kernel switches do not use the `MAYA_*` alias convention.

| Setting | Default | What it does |
| --- | --- | --- |
| `EXL3_WMMA_GFX12` | off | `1`: allow RDNA4 matrix instructions; unset or `0`: portable grouped EXL3 prefill on gfx12 |
| `EXL3_WMMA_GFX950` | off | `1`: the EXL3 prompt path on CDNA 4 (gfx950, MI350X) matrix cores (MFMA); unset or `0`: the portable path on gfx950, as before. Its sums are grouped differently, so the answers can differ slightly |
| `EXL3_WMMA_ROWS` | `16` | `16` or `32`: routed rows processed per block |
| `EXL3_WMMA_SHAPE` | on (RDNA 3 / 3.5, gfx11) | gfx11 only: K2 4, 5, 6 and 8 expert sets and dense `gemm_rows` / `mv` kernels pick their block size by row/column count (`16`, `32`, `64`) with lane-shuffled tile words and reduced LDS (`stage[]` omitted when unused). Same bits as the uniform blocks. `0` (or setting `EXL3_WMMA_ROWS` for MoE sets) = uniform blocks, as before |
| `EXL3_WMMA_GEMM` | on (RDNA 3 / 3.5, gfx11) | gfx11 only (overridden by `EXL3_WMMA=0`): `0` disables the WMMA path for dense `gemm_rows` (`rows >= 16`) and falls back to the portable `hip_rows_kernel` |
| `EXL3_WMMA_GEMM_NR` | auto | gfx11 only: force dense `gemm_rows` WMMA block rows to `16`, `32`, or `64` (unset or other values pick automatically by `rows` and WGP count) |
| `EXL3_WMMA_MV` | on (RDNA 3 / 3.5, gfx11) | gfx11 only (overridden by `EXL3_WMMA=0`): `0` disables the WMMA path for FP32 `exl3::mv` batches with `ncol >= 16` |
| `EXL3_WMMA_MV_MIN_BLOCKS` | auto (`48` for `>=32` WGPs, else `32`) | gfx11 only: minimum output blocks (`n / 128`) required for `exl3::mv` to dispatch to WMMA, preventing under-occupied small-matrix regressions (e.g. `48` on 42-WGP RX 7900 XT, `32` on 20-WGP Radeon 8060S) |
| `EXL3_WMMA` | enabled where supported | `0`: disable matrix prefill, overriding the gfx12 setting; `1`: allow it |

Restart after changing these settings. Decode/verification kernels retain
their existing arithmetic, but prefill rounding can change subsequent routing
and answers. See [RDNA4 EXL3 guided setup](EXL3_RDNA4.md#guided-setup) for the
configuration example, verification, measured scope and rollback.

## DeepSeek: a helper GPU for the experts VRAM leaves over

A pack's routed experts that do not fit the layer GPUs' VRAM run on the CPU lane. A GPU that is not one of the
layer devices - an integrated one (Strix Halo's Radeon 8060S beside discrete cards) or a small extra card - can take
those instead: `MAYA_DS4_HELPER=<visible GPU>` with `MAYA_DS4_HELPER_GB=<GB>` gives it a pool of the most-routed
experts the layer GPUs do not hold (by the expert profile). Its picks run on its own stream from the window's plan
(decode and a DSpark verify window), the CPU lane's service thread adds the sums, and a failure or a 10 s silence hands
the picks back to the CPU lane. An expert is summed on the helper instead of the CPU lane, so its output can differ in
the last bits. The DeepSeek counterpart of GLM's `MAYA_GLM_EXPERT_HELPER` (#201). **Linux only (tested); Windows +
AMD untested** - there AMD's driver starts queued GPU work only when the host waits, so the helper is likely to
stay silent past the 10 s limit and hand its picks back to the CPU lane.

A tensor-parallel group's layers stay off the helper (their picks on the CPU lane), unless
`MAYA_DS4_TP_GGUF_UNEVEN=1`: then the helper takes them too, on the group's lead - its pool holds whole experts, the
lead's requests take them and each pick's sum joins the lead's CPU part once, before the group's all-reduce.
`MAYA_DS4_HELPER_CHECK` checks such a layer apart from a one-GPU layer of the same format.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_HELPER` | off | the helper's visible GPU index (outside `--gpus` unless shared mode is enabled); with `MAYA_DS4_HELPER_GB`. Linux only (tested); Windows + AMD untested |
| `MAYA_DS4_HELPER_GB` | - | its experts' pool, GB |
| `MAYA_DS4_WARM_CAP_GB` | - | required with the helper: the load's experts in host RAM, GB, beside the pool (an integrated GPU's pool is host RAM too); ignored under `DS4_REQUIRE_ALL_RAM=1` (every expert in RAM) |
| `MAYA_DS4_HELPER_CHECK` | off | `1`: at load, two tokens per expert format through the helper against the CPU lane, and its grouped window path against its per-token one, bit for bit |

Uniform EXL3 layers can also use the helper, including layers sharded across a target TP group. Enable
`MAYA_DS4_HELPER_EXL3=1` explicitly; the helper stores complete experts and executes their contributions while
the CPU handles the remaining misses. Mixed-format EXL3 layers are not selected. EXL3 does not support nonzero `MAYA_DS4_HELPER_RECENT`;
its static helper pool remains available. CPU backing remains available
for fallback, and CPU versus GPU floating-point arithmetic can change model outputs.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_HELPER_EXL3` | off | `1`: allow uniform EXL3 experts in the helper pool |
| `MAYA_DS4_HELPER_DRAFT` | off | `1` (EXL3, with the helper): the DSpark blocks' experts without a VRAM slot go into the helper's pool too, ahead of the trunk's (the drafter runs every round; its hottest experts are in VRAM already, `MAYA_DS4_DRAFT_VRAM`); the draft pass posts its blocks' requests to the helper as a trunk window does (`--parallel` too). Placement only: the helper's sums differ from the CPU lane's in the last bits. With a full pool the blocks' experts take its last places from trunk experts, which go to the CPU lane, where the expert cache moves the busy ones into VRAM as their copies land - so with the cache on, a greedy answer can differ from one start to the next ([DeepSeek: an expert's bits wherever it sits](#deepseek-an-experts-bits-wherever-it-sits)); `--no-expert-cache` keeps it the same (2x RX 7900 XTX + a Radeon 8060S helper, EXL3 2.25 bpw: `--bench`'s three questions, 256 greedy tokens, two starts the same token for token, five starts with the cache on three different answers) |
| `MAYA_DS4_HELPER_SHARED` | off | `1`: let the helper also host DSpark blocks; currently requires EXL3, `--tp 2`, loaded DSpark blocks and zero target layers on that GPU |

With shared mode, select the helper in `--gpus`, place DSpark there with `MAYA_DS4_DRAFT_GPU`, and use
`MAYA_DS4_SPLIT` to keep target layers off it. The requested helper pool is reserved before drafter placement;
choose its budget to leave room for the drafter, context buffers, scratch and the normal VRAM reserve. Without
shared mode, the existing rule remains: the helper must be outside `--gpus`.

`MAYA_DS4_WARM_CAP_GB` remains required with either helper mode. It caps warm copies in mmap mode, not total
process RAM with `--mmap-experts off`. `MAYA_DS4_HELPER_CHECK=1` also verifies uploaded EXL3 bytes and retained
CPU fallback. The helper is disabled unless requested; no GPU ID, pool size, CPU thread count or cache policy
changes by default. See [EXL3 helper configuration and validation](EXL3-HELPER.md) for examples and limitations.

A prompt's experts that VRAM does not hold are read from the model's files as the prompt picks them (the flow), those
the helper's pool holds too. With `MAYA_DS4_FLOW_HELPER=1` an expert the pool holds is copied out of it instead - the
same bytes, so the same answers, the decode unchanged - and the disk reads only the rest. An EXL3 pack read in place
(`--mmap-experts on`, with `MAYA_DS4_HELPER_EXL3=1`) streams its prompt's experts in batches rather than the flow; the
setting does the same there: an expert the pool holds is copied out of it as its VRAM layout, one copy to the GPU.
`MAYA_DS4_FLOW_HELPER_CHECK=N` has the load's first N prompts compare every expert copied out of the pool with the
model's files (each read again, so those prompts are not timed); a difference fails the prompt.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_FLOW_HELPER` | off | `1`: a prompt's streamed experts the helper's pool holds copied out of it instead of read from the files (the same bytes) |
| `MAYA_DS4_FLOW_HELPER_CHECK` | 0 | N: the load's first N prompts compare every expert copied out of the pool with the model's files; a difference fails the prompt |
| `MAYA_DS4_HELPER_RECENT` | 0 (off) | N (up to 64): N slots a layer in the helper's pool (inside `MAYA_DS4_HELPER_GB`, carved first) for the CPU lane's experts the layer used lately - one used `MAYA_DS4_HELPER_RECENT_NEED` times in the layer's last `MAYA_DS4_HELPER_RECENT_WIN` decode steps is copied in, the least recently used goes; such an expert is summed on the helper, so the answers can differ in the last bits |
| `MAYA_DS4_HELPER_RECENT_NEED` | 2 | its uses in the window that bring an expert to a recent slot (1-64, at most `_WIN`) |
| `MAYA_DS4_HELPER_RECENT_WIN` | 8 | the decode steps a layer's uses are counted over (1-64) |
| `MAYA_DS4_HELPER_RECENT_FILLS` | 2 | new recent slots a layer a step at most (1-16) |

## DeepSeek: where the measured hipBLASLt picks are kept (AMD)

On AMD the engine measures hipBLASLt's kernels for each prompt GEMM shape at its first use on a GPU and keeps the
picks in `<pack>/lt-picks.txt`, so later starts reuse them. A pack whose files must not change (one shared between
installs, or checked by hash before each start) can keep them elsewhere. Where the file does not open for writing (a
pack mounted read-only), the log says so once, with the file, the errno and the setting that moves it (`ds4 gemm: the
measured hipBLASLt picks are not kept - ...`); the picks then last until the engine stops. Hy4-Flash keeps its picks
the same way (`HY4_LT_STORE`), and maya-mm3 too (`MAYA_MM3_LT_STORE`).

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_LT_STORE` | `<pack>/lt-picks.txt` | the picks in this file instead; empty: none kept, each start measures its own |

## EXL3: optional scalar prompt tiles on RDNA4

For uniform 3/4-bit mul1 EXL3 experts on gfx12, larger scalar tiles can share a decoded weight across more routed
rows. This is opt-in and hardware/workload dependent: a larger tile uses more registers and shared memory, and can
run fewer blocks at once. Matrix kernels retain priority; mixed layouts, other formats and other GPU architectures
keep their existing paths. The option changes neither expert selection nor weights and preserves each output's
DOT2 arithmetic order. Decode/verification-window kernels are unchanged.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_EXL3_HIP_SCALAR_ROWS` | `0` (original 8) | `8`, `12`, `16`, `24`, or `auto`; invalid values retain the original path. `auto` chooses one tile per dispatched expert batch from its maximum routed-row count, without extra GPU readback |
| `MAYA_EXL3_HIP_SCALAR_GU_MIN_ROWS` | `48` | with `auto`: below this many maximum rows, gate/up uses original 8; otherwise 12 |
| `MAYA_EXL3_HIP_SCALAR_DOWN_MIN_ROWS` | `128` | with `auto`: below this many maximum rows, down uses 12; otherwise 24 |

The cutoffs are nonnegative integers (`0` always selects the larger tile); invalid or overflowing values use their
documented defaults. They are starting points from a small R9700 study, not tuning recommendations for every card.
Serving configs use `MAYA_*`; native launches also accept the unprefixed `EXL3_*` names. See
[EXL3_HIP_SCALAR_ROWS.md](EXL3_HIP_SCALAR_ROWS.md) for the measured scope and reproducer.

## DeepSeek: packed EXL3 tensor-parallel cache transfers

`DS4_EXL3_PACKED_HOST=1` stores resident EXL3 host experts as GPU-ready member blobs;
the CPU reads views of those blobs while retaining the original split-K reduction
order. This experimental layout requires a two-member tensor-parallel group, one
host NUMA part, uniform integer-bit expert layouts and aligned FFN partitions.
The additional host storage is checked against the available RAM budget.

With that layout enabled, `DS4_EXL3_DIRECT_SWAPS=1` enables a cache replacement path.
It copies the GPU-ready member blobs directly between their host and VRAM slots,
avoiding host reassembly and splitting, and queues both members before waiting.
The existing GPU-turn copy guards and cache publication rules still apply.

Both options default to `0`; unsupported layouts use the original path. They change
transfer scheduling, not expert selection or compute kernels. Different cache
completion timing can still change CPU/GPU execution placement and model numerics.
Use `DS4_CHECK_SWAPS=1` for byte checks against the model files during validation;
leave those checks off for timing measurements.

## DeepSeek: the starting expert profile

The engine keeps how often each expert was routed in `<pack>/expert-profile.bin`: at a start the most-routed experts
go into VRAM and are read ahead into RAM first, and the counts grow with every answer (saved after each one). A new
pack has no counts yet, so the setup copies `data/expert-profile-ds4.bin` into it - DeepSeek's routing over a mix of
chat, code, multilingual text, reasoning and tool calls (`tools/ds4/profile.py`). Its counts weigh as much as about
2,000 tokens of answers, so what your PC routes soon outweighs them. A pack that already has a profile keeps its own;
an `--expert-profile` in the config's `args` (a file, or `none`) is used instead. A pack with no profile yet (set up by
hand, or mounted read-only so setup could not copy one in) starts from the shipped one too: the engine finds it beside
its own folder (`data/` next to `build-*/`) and writes what it learns to the pack's file if it can. The load's
`ds4: expert profile ...` line says which file was read; a missing or wrong-sized one is said there too. On three
RX 7900 XTX (layer split, 64K) the shipped profile against none: 38.3 against 35.7 tok/s served (4 starts each), 60 against
52 on a 1,024-token prompt's first 512 tokens.

## DeepSeek: tools for a pack, a build and the drafter

`maya-ds4` runs these only when asked; serving is the same without them.

| Argument | What it does |
| --- | --- |
| `--pack-info` (with `--pack <dir>`) | describes the pack without a GPU and without reading its weights: the routed experts' types layer by layer (gate and up / down) with an expert's and a token's bytes, where each part goes (the GPUs, pinned RAM, the files), how much of the expert profile's routing the most-routed experts take (50 / 80 / 90 / 95 / 99%: how many, how many GB - what VRAM and RAM must hold), the drafter's and the Engram's metadata, tensors of a type no kernel takes, and every file `model_dir` points at (there, and as long as its tensors need). A pack whose weights were moved or cleaned up still reads perfectly and only fails at the load: it is called a `DEAD PACK` here. Suspicious metadata is warned about, e.g. `dspark_block_size` 0 beside the drafter's tensors (the drafter is then not loaded), or an expert profile of another size (ignored at the load). Exit code 0: it can load; 1: not a pack; 2: it cannot load. `--expert-profile FILE` reads that profile instead of the pack's |
| `--version` | the release (the `VERSION` file's) and the commit the binary was built from, e.g. `maya-ds4 1.1.35 (build 193b851c0d2e)`; `--verbose` puts the same as a `ds4: build ...` line at the top of the engine log. The commit is git's at each build (`-dirty`: built with changes not committed); a source folder without git takes a `BUILD_ID` file's first line, and `cmake -DMAYA_BUILD_ID=...` sets it outright |
| `--profile-run FILE` | an expert profile from a corpus: each line of `FILE` a run of token ids (`0,128803,...`, BOS and text, as `--ppl` takes them: `tools/ds4/tok.py --text` gives a text's ids, the BOS id `0` goes first) read from a fresh state; the routing is counted and saved as it goes (every 10 lines or minute, and at the end) to `--profile-out` (default `FILE.profile.bin`): that run's counts alone. The pack's profile places the experts and is not written; the drafter is not loaded unless `--dspark` says so; every layer routes every token, the prompt skip off (`MAYA_DS4_PROMPT_SKIP` set keeps yours). `python tools/ds4/profile.py make --pack <pack> --out my-profile.bin RUN.profile.bin ...` turns such files into a starting profile (each run weighing the same), `profile.py compare` says how much two agree |
| `--profile-readonly` | the expert profile (the pack's, or `--expert-profile`'s) places the experts but is never written back: a test run with another layout, other settings or odd prompts leaves the pack's counts as they were |
| `--profile-out FILE` | any run: what this run routed alone (the counts read at the start taken off) also goes to `FILE`, whenever the profile is saved (after each answer, at the end) - e.g. `--serve --profile-readonly --profile-out mine.bin` collects a session's routing without touching the pack's |
| `--spec-eval FILE` (`--n N`, 256) | the DSpark drafter's acceptance: each line of `FILE` a prompt's ids (as `--profile-run`'s), read from a fresh state, then N tokens written after it (greedy; `--temperature` / `--seed` to sample) with every draft verified - no confidence floor or cut, no prompt lookup. Per prompt and in all: tokens a round, drafts kept, per draft position and by the drafter's confidence (tenths), the drafter's and the verify's time a round. The tokens are the model's own as always; only which drafts are verified differs from serving |
| `DS4_ROUND_LOG=<file>` | (environment) a line a decoding round that drafted, appended: the tag (`ids`, `p<n>` for a `--spec-eval` prompt, `r<n>` / `rid<n>` for a server's request), the position, the source (`dspark` or `lookup`), the drafts made, verified and kept, and the drafter's confidences - acceptance under any confidence floor can be worked out afterwards. One conversation's rounds (not a `--parallel` step of several); off: nothing written, serving unchanged |
| `--sampler-test N` (with `--ids`) | whether speculative sampling gives the model's own draws: after the prompt and its greedy next token, the token after that is drawn 20 N times from the model's own row and N times through a drafted round (the drafts drawn from the drafter's distribution, `DS4_DSPARK_SAMPLE=1` unless set; `DS4_DSPARK_SAMPLE=0`: its argmax), the state taken back to the prompt each time. A chi-square test compares the two for four sampling chains (the last with penalties, whose drafts are the argmax); p under 0.001 is a `MISMATCH` (exit 1), and the plain draws' two halves give the same test's reference. Use a prompt whose next words are open (a story's middle, not a fact); N 1000 takes a few minutes. The plain draws all come from one pass's row and the drafted rounds each from a window computed afresh, so where a pass's logits differ run to run (the PCIe lane's experts: the GPU and the CPU round differently) a correct verify can read as a `MISMATCH`; `DS4_SAMPLER_FRESH=1` adds N plain draws each from a step computed afresh and judges by them (a few minutes more) |

## DeepSeek: loading the experts

The engine reads the pack's expert regions into VRAM and RAM at start: 15,744 experts, 73 GB into VRAM and 147 GB
into RAM here. The load is disk-bound, and the pack's files are read one after another, so a single file's regions
are read in sequence. Three settings change how it reads them: the first is on, the other two keep today's behaviour
by default.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_LOAD_DROP_CACHE` | on | drop each region's pages from the file cache once its bytes are copied; `0` keeps them |
| `MAYA_DS4_LOAD_THREADS` | 12 | the threads that read the experts' regions (an EXL3 or other region pack; a GGUF pack's copies keep their own count): more threads load faster on a machine with the cores |
| `MAYA_DS4_LOAD_INTERLEAVE` | on (1) | the files round-robin - the first expert of each file, then the second, ... - so the threads read several files at once (a pack split over two drives streams both; the same bytes; a Gorgon Halo's EXL3 2.9 load 109 -> 75 s); `0`: file by file, as before v1.1.55 |
| `MAYA_DS4_INPLACE_TRIM_GB` | 6 on Windows, 0 elsewhere | the in-place experts' pages the working set may hold above the load's own: over it a trimmer demotes the oldest noted ranges to the standby list (`VirtualUnlock`), where they count as available and soft-fault back unchanged; `0` disables the trimmer |
| `MAYA_DS4_INPLACE_TRIM_MS` | 250 | the trimmer's pass interval, in milliseconds (minimum 50) |
| `MAYA_DS4_ARENA_THP` | off (0) | Linux: `1` asks for transparent huge pages (`MADV_HUGEPAGE`) for the RAM arena the CPU lane's experts are copied into. With THP defrag `madvise`, each fault in that arena compacts memory while the copy fills the page cache, and the copy runs several times slower. Where defrag is `defer` or `never` (`/sys/kernel/mm/transparent_hugepage/defrag`) a fault takes a free huge page or falls back to small ones and leaves the compaction to the kernel's background thread, and `1` is worth turning on: one RX 7900 XTX beside 128 GB of DDR4-3200 (Maya-XS, its experts copied and pinned, THP `madvise` with defrag `defer`) read prompts faster with it, the decode the same, the pinning shorter. The reserved 2 MB pool (`DS4_COPY_HUGETLB`) is a separate setting |

### The pages are dropped as the bytes are copied

A buffered read leaves the expert's bytes in the file cache as well as in VRAM or RAM - the same 223 GB twice, on
a machine with 251 GB. Past the first ~77 GB every new page is then allocated by reclaiming in the thread that
copies: 0.79-0.91 GB/s measured, with 124-140 GB of page cache, memory PSI full at 69.7% and `pgsteal_direct`
growing at the very rate of the copy. The load now calls `posix_fadvise(DONTNEED)` on each expert's region once its
bytes are copied (`copy_experts` for a GGUF's experts into RAM, `load_experts` for an EXL3 pack's): the page cache
stays at a few MB and the copy runs at the disk's speed. In place, where the CPU lane's experts *are* the file cache,
only the VRAM experts' pages are dropped, as they already were.

The drop is not free: walking 203 GB of pages costs about 20 us a MB, 4 s in all - and on a pack whose RAM tier
leaves the cache room, the reclaim that the drop saves costs less than that. It is on by default because the pack
that does not fit pays minutes, not seconds, and `MAYA_DS4_LOAD_DROP_CACHE=0` is the better setting where the drop
costs more than it saves.

### Windows: the in-place experts and the working set

On Linux the in-place experts' pages live in the page cache, which counts as available memory: a decode that reads
them grows nothing that matters. On Windows the same pages, faulted by the CPU lane's computes and the lookahead's
prefetches, sit in *this process's working set* and count as in use until trimmed - a 32k prompt plus a 2k decode on
a warm-capped pack added 18.6 GB that way (private bytes flat, so no allocation leak: mapped file pages). The
`MAYA_DS4_INPLACE_TRIM_GB` trimmer notes each in-place range the lanes touch and, past the ceiling, demotes the
oldest of them with `VirtualUnlock`: a clean file page moves to the standby list, where it counts as available and
soft-faults back unchanged, so this costs neither I/O nor the bytes. `os::advise(!need)`'s Windows branch demotes
through the view `map_ro` registered for the fd, which makes the promotion- and swap-time releases real there too.

Measured cold (the container stopped, `echo 3 > /proc/sys/vm/drop_caches`, then started; the engine's own
`ds4: loaded in` line):

UD-Q4_K_XL, GGUF, 11 files over two NVMe drives (65 GB of experts into VRAM, 223 GB copied into RAM):

- before: 0.79-0.91 GB/s, page cache 124-140 GB, ~6 min to `/health` 200
- after: 5.6-6.0 GB/s, page cache 4 MB, **56.7-58.6 s** to `/health` 200

EXL3 2.9bpw, 203 GB (14.7k experts into 146.7 GB of RAM, `--mmap-experts off`):

- today (12 threads, file by file, no drop): 41.4 and 42.1 s, page cache peaking at 140-143 GB
- pages dropped (12 threads, file by file): 45.2 and 48.5 s, page cache 11 GB
- pages dropped, 24 threads, interleaved: 27.1 and 27.0 s, page cache 12 GB, 11.4 GB/s

The second line is the cost above: the RAM tier leaves the cache room, so the drop alone is a little slower. What
takes 203 GB to 27 s is the order and the threads.

### If the load stalls part-way: huge pages

The RAM tier is allocated with `MADV_HUGEPAGE`. On a machine where the 2 MB blocks run out (here: at 190 GB of the
223), every further 2 MB fault does a synchronous direct compaction, and when that keeps failing the fault stalls
and retries: 77 MB/s measured, `/proc/buddyinfo` with no order-9 blocks left, `compact_stall` 108 a second and
`compact_success` 0. `echo defer > /sys/kernel/mm/transparent_hugepage/defrag` makes a fault that cannot have a
huge page fall back to 4 KB at once and leaves `kcompactd` to refill in the background: 77 MB/s -> 760 MB/s, and
no stalls. That is the machine's setting, not the engine's - a `tmpfiles.d` line keeps it:

    w /sys/kernel/mm/transparent_hugepage/defrag - - - - defer

### DeepSeek expert-copy I/O

These options apply only to GGUF CPU experts selected for copying into anonymous RAM
(`--mmap-experts off` or an explicit copy budget). They do not change routing, tensor bytes, Engram reads,
CPU/GPU placement, or inference arithmetic. Both default to `0`; the normal buffered read path remains the default. The release of the source pages runs by
default anyway through `MAYA_DS4_LOAD_DROP_CACHE` (above), with this boundary-page rule. `DS4_COPY_DIRECT` is Linux-only.

| Environment variable | Default | Effect |
|---|---|---|
| `DS4_COPY_DROP_CACHE` | `0` (the release is on through `MAYA_DS4_LOAD_DROP_CACHE`) | `1`: after all three matrices and both NUMA parts of an expert have copied successfully, release whole source pages. Linux uses `POSIX_FADV_DONTNEED`; Windows uses `VirtualUnlock` to remove them from this process's working set while preserving their file-backed contents for a later fault. Partial boundary pages are retained. Global eviction remains advisory, and pages shared with another process can remain cached. |
| `DS4_COPY_DIRECT` | `0` | `1`: copy expert data through the existing Linux direct-I/O descriptor and a reusable per-worker 4 KiB-aligned staging buffer. The exact bytes are then copied to the NUMA destination. Unsupported or failed direct reads fall back to buffered reads; startup reports direct and fallback byte counts. |

Put the variables in a model config's `env`, for example:

```json
{"DS4_COPY_DROP_CACHE": "1", "DS4_COPY_DIRECT": "0"}
```

For direct reads instead, use `DS4_COPY_DROP_CACHE=0`, `DS4_COPY_DIRECT=1`. They can also be combined so that
buffered fallbacks receive release hints. A hint may affect another process reading the same expert file, so use
it when startup cache pressure matters more than retaining that file's cache. Other tensor ranges are not explicitly
advised; OS eviction remains advisory and is page/folio-granular. Windows ignores `DS4_COPY_DIRECT`, but honors the
source-page release through `VirtualUnlock`. Direct reads are not necessarily faster than buffered reads with
source-page release.

The controls do not clear global caches, compact memory, change ZFS limits, lock CPU expert RAM, or guarantee zero
swap. They also do not eliminate page cache created by other startup readers. Check the existing Engram residency
and strict-expert RAM settings separately.

CPU-only checks: `python tools/test_ds4_copy_cache.py`. On filesystems that refuse direct I/O the test still checks
buffered fallback; its output says whether direct reads were exercised. `DS4_TEST_FILE_DIR=/path/on/nvme` selects a
filesystem for the fixture. Cache residency is diagnostic because DONTNEED does not promise immediate eviction.

### Beside a helper engine nothing is read ahead

A helper engine in another process (`DS4_RHELPER` on the lead; the helper's own engine started with `DS4_RHELPER_SERVE`)
computes, from its own VRAM, the experts the lead's VRAM leaves over. The lead chose its read-ahead before the helper's
list was known, so it read 40.1 GB ahead for experts the helper engine then computed from its VRAM, and the helper
engine read 48.8 GB ahead that no lead ever asks it for. A cold lead (`DS4_RHELPER_COLD`) now reads nothing ahead
before the list is known: its CPU lane is the experts of its own GPUs alone, which `--mmap-experts auto` copies into
RAM once the list is known, and a helper engine with `DS4_RHELPER_HOT` reads nothing ahead either, since a lead asks
it only for the experts in its VRAM. DeepSeek-V4.1-Flash-1214 Maya-XS on two B60s split by layers with an MI50 helper
engine beside each: the lead copies its 1918 experts (13.7 GB) into RAM, the helper engine leaves its 7056 left over
unread, and the eight prompts after the start's first read 0.00 GB from every disk of the machine where 71.07 GB were
read before - the 8K prompt 26.6 to 26.8 s against 55.4 to 56.0, the 2K prompt 11.8 to 12.1 s against 14.1 to 14.6.
The lead's own experts are not pinned for its cards there (the copies are ordinary memory on that build), so its
prompt path stages them: an 8K prompt's compute on the card with the display still waits about 6 s for them.

On the Intel build the copies are the runtime's own host memory, pinned as they are (`DS4_COPY_HOST`), and the prompt
path has the cards copy them in place instead of staging them through the CPU: the same 8K prompt's first token 25.9
and 25.4 s against 27.0 and 26.6 with the copies staged, and the compute on the card with the display, which waited
about 6 s for them, waits none.

The lead hands the helper engine each chunk's rows on a stream of its own, and the host waited for them before the
shared expert was queued: about 2 s of an 8K prompt in the stage of the routing and the shared expert on each card.
With `DS4_RHELPER_OVERLAP` the shared expert and the lead's own experts are computed meanwhile and the job is posted
once the rows have landed - the same bytes, the same answers. The stage of an 8K prompt takes 1020 and 1043 ms against
2085 and 2076, that of a 2K prompt 375 and 311 against 756 and 716; most of what it loses moves into the experts'
stage, so the first token gains 0.1 to 0.3 s (25.9 and 25.4 s against 26.0 and 25.7), at the edge of the spread from
one start to the next.

A cold lead hands the helper engine every chunk of a prompt, from one row on. Before, a chunk under
`DS4_RHELPER_PMIN` rows was the lead's alone, and the prompt skip's cut could leave such a chunk. Maya's server asks
by default for a restore point 512 tokens before a prompt's end (`MAYA_DS4_RESTORE_TAIL`), the engine caps the skip
at that point less its kept rows, and for a prompt of 8,196 tokens that left 448 rows of the layers 20-39 in the
second of its three chunks. The lead read those rows' share of the helper engine's experts from the files, 18 GB,
and the prompt's first token came after 45 to 51 s instead of 29; in the bench's gate its 8K cell went from 43.0 to
28.8 s. The floor keeps its meaning for a hot lead, whose stream carries those experts anyway.

| Setting | Default | |
| --- | --- | --- |
| `DS4_COPY_HOST` | on (the Intel build) | the copies of the CPU lane's experts are the runtime's own host memory, pinned for the cards, where they are pinned, lie in one NUMA part and not on the 2 MB pool: the prompt path has the cards copy them in place; `0`: the ordinary arena, staged through the CPU as before |
| `DS4_RHELPER_OVERLAP` | on (1) | beside a helper engine that takes a prompt chunk (`DS4_RHELPER_PROMPT`): the chunk's rows for it leave on a second stream right after the routing, the shared expert and the lead's own experts are computed meanwhile, and the job is posted once the rows have landed; `0`: the rows on the compute stream and the host waits for them first, as before |
| `DS4_RHELPER_PMIN` | 512 rows | a hot lead hands the helper engine only the chunks of at least this many rows; a cold lead (`DS4_RHELPER_COLD`) hands over every chunk |

## DeepSeek: the experts' RAM copies on 2 MB huge pages

The copies of the CPU lane's experts in RAM (`--mmap-experts auto` when they all fit, or `off`) are ordinary memory
with transparent huge pages. Pinned for the GPUs (on by default with several GPUs and chunked prompts,
`DS4_COPY_PIN`), such memory is registered in 4 KB pages, so a prompt's DMA from it goes through 512 times as many
translations. Where the admin reserves the kernel's pool of explicit 2 MB pages and it holds every copy, the copies
are taken from it instead (`MAP_HUGETLB`), and the pin keeps 2 MB pages. The pool is not counted in MemAvailable: the
RAM the copies may take adds its free pages. Without a reserved pool nothing changes.

The pool is reserved once a boot, in 2 MB pages: the copies' size (the load's `copied into RAM (N GB ...)` line)
divided by 2 MiB, plus a little for rounding (each layer's NUMA part rounds up to a whole page) - 150 GB of copies:

    sudo sysctl vm.nr_hugepages=72000

A line in `/etc/sysctl.d/` keeps it (`vm.nr_hugepages = 72000`). Pages reserved this way are out of every other
program's reach, whether the engine runs or not; reserve them early after a boot, before the RAM fragments (`grep Huge
/proc/meminfo` shows how many the kernel found). The pool is split evenly over the NUMA nodes, and each node's copies
are taken from its own node first.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_COPY_HUGETLB` | on when the reserved pool holds every copy | `0`: the ordinary arena; `1`: from the pool as far as it goes, the rest ordinary (a line says when it ran out) |
| `MAYA_DS4_COPY_PIN_RO` | off | `1`: the copies pinned read-only (`cudaHostRegisterReadOnly`; the GPUs only read them), where every GPU takes it - a GeForce does not, and the log says so |

## DeepSeek: integrated GPUs

An integrated GPU's memory is the PC's RAM. `--mmap-experts auto` no longer copies the CPU lane's experts into RAM
beside one: the GPU's own allocations (the experts it holds, and what it allocates later) come out of the same RAM,
and every copy beside them leaves the machine too little of it. The experts stay in the files; the log says so where
they would have fit. This is for integrated NVIDIA GPUs; an AMD APU (Strix Halo), whose GPU memory is mostly a BIOS
carve-out apart from the RAM the OS sees, copies them as before.

On Linux with an integrated NVIDIA GPU (a DGX Spark's GB10), the driver's free memory counts only MemFree, while the
model's files just read sit in the page cache the kernel can give back; `MAYA_DS4_UMA_FREE=1` places the experts (and
sizes the other GPU budgets) by MemAvailable less a headroom instead, so more of them are in GPU memory. It is opt-in
until it is measured.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_COPY_ALL` | none beside an integrated GPU | `1`: `--mmap-experts auto` copies them when they fit, as on a discrete GPU; `0`: auto never copies (on any GPU) |
| `MAYA_DS4_COPY_PART_MIN` | `0.80` | `--mmap-experts auto` when not every CPU-lane expert fits: the most-routed part is copied (sized as `--mmap-experts off` sizes it, and the prompt path DMAs it unless `DS4_FLOW_COPY_DMA=0`) when the RAM the process can get holds at least this share of their bytes; above `1`: never a part, all or none as before. A small part cost decode on 32 / 64 GB (#339); on 128 GB beside one R9700 (111 of 117 GB copied) every turn's first token came 7-20 % sooner with the same decode (#1075). Not beside an integrated GPU, nor with `MAYA_DS4_COPY_ALL=0` |
| `MAYA_DS4_UMA_FREE` | off | `1`: an integrated NVIDIA GPU on Linux places by MemAvailable less `MAYA_DS4_UMA_HEADROOM_GIB` when that is larger than the driver's free memory |
| `MAYA_DS4_UMA_HEADROOM_GIB` | 6 | with `MAYA_DS4_UMA_FREE=1`: the RAM left to the rest of the system (GiB) |
| `MAYA_DS4_UMA_CAP` | on | Linux, an AMD APU (Ryzen AI Max): the part of its graphics memory that is shared system RAM is planned within MemAvailable less a headroom (max(8 GiB, 10% of RAM); `MAYA_DS4_UMA_HEADROOM_GIB` sets it); a dedicated BIOS carve-out (amdgpu's `mem_info_vram_total`) is not limited. `0`: the driver's figures, as v1.2.16 |

## DeepSeek: Engram prompt read-ahead

On one GPU with a nonzero `DS4_ENGRAM_CACHE_MB`, `DS4_ENGRAM_PREFETCH=1` reads a prompt's Engram rows into the ordinary
row cache before the consuming layers ask for them. Sorted canonical rows are read in zones, duplicate destinations are
filled from the canonical row, and a consumer waits for its own unit rather than racing the prefetcher. This changes I/O
scheduling only: the row payload presented to the model is the same, and decode does not use the prefetcher.

The automatic policy uses 75% of the row-cache budget for its live-set estimate. It reads the whole prompt when that fits.
On chunk-major runs it otherwise picks the largest compute-chunk window whose current-plus-previous live set fits;
layer-major retains completed layers in the shared cache, so its automatic policy is whole-prompt-or-ordinary instead of
using that two-window estimate. Sparse YOCO unit lists also use the ordinary path because their chunk-index gaps cannot
receive consumption credits. Scratch space, the hash index, reader buffers, and the model itself still need RAM beyond
the row payload, so a large cache is not a promise that any particular full-context prompt fits. If even one look-ahead
unit cannot fit the estimate, the ordinary read path is used instead.

| Setting | Default | |
| --- | --- | --- |
| `DS4_ENGRAM_PREFETCH` | `0` | `1`: enable one-GPU prompt read-ahead; `0`: the existing prompt/decode behavior |
| `DS4_ENGRAM_PREFETCH_CHUNKS` | `-1` | `-1`: automatic cache-budgeted whole/bounded planning; `0`: explicit whole-prompt look-ahead, allowed up to actual row capacity; a positive value fixes look-ahead to that many compute chunks |
| `MAYA_DS4_EG_RANDOM` | off (0) | Linux: `1` turns the kernel's readahead off on the Engram reader's files (its rows are small reads at hashed offsets, so a readahead window is mostly bytes no one asked for, which can push the CPU lane's experts out of the page cache on a PC short of RAM). Off by default: where the page cache has room it made prompts a few percent slower |
| `DS4_EG_ZONE_KB` | `0` | maximum read-zone span in KiB (capped at 64 MiB); `0`: ordinary row reads. `4096` was validated on Windows with an NVMe Engram file; other storage may prefer another value |

`DS4_EG_SORT_MODE=std` forces the portable sort, and `DS4_EG_DEDUP=0` disables post-sort deduplication; both exist as
fallbacks and A/B controls. By default radix32 is used only after every row proves its 32-bit row-ID/byte-offset mapping;
otherwise radix64 or `std::sort` is used. `DS4_EG_PROFILE=1` logs planning and read/cache timings. Cancellation wakes the
prefetch condition variable, and an active batch finishes before its worker can exit. While prefetch is active, `STAT`
reports `eg_prefetch_rows`, `eg_prefetch_hits`, `eg_prefetch_reads`, `eg_prefetch_io_ms`, and `eg_prefetch_wait_ms`;
these are separate from the consumer's lookup/on-demand-read counters, so prefetched physical reads are not mislabeled
as consumer cache hits.

## DeepSeek: conversations kept (an agent's parent and workers on one model)

The engine holds one conversation: a prompt that continues it reuses its state, anything else starts over. An agent
whose parent and workers interleave - and whose prompts alternate between ~70k and ~185k tokens - then reads the
whole prompt again on every switch (257 of 632 requests in one log read from token 0; the 142 of them longer than 30k
tokens read at ~930 tok/s: a 70k-token prompt takes ~75 s, a 185k one ~200 s). With this on, the conversation in the
model is set aside when another one takes its place - its whole state: the position, every layer's 128-token window
ring, the compressors' partial groups and the four KV sources' compressed KV and index keys up to it - and a request
that continues a kept conversation takes it back, reading only its new tokens (a 12k-token conversation back in ~0.1 s
instead of ~12 s). A conversation with pictures is kept too: it holds each picture's place and fingerprint (not
the pixels), and comes back only for a prompt with the same pictures at the same places. Off by default, so the
engine is unchanged unless asked.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_SLOT_KEEP` | off | `1`: keep the conversation when another one takes the model, and across runs in the folder; `0`: every prompt that does not continue the conversation in the model reads it from token 0, as before |
| `MAYA_DS4_KEEP_THINKING` | off | `1`: an earlier turn's reasoning (`reasoning_content`) stays in the prompt, where DeepSeek's own serving drops it at the next user turn. A tool-less chat needs this as well as `MAYA_DS4_SLOT_KEEP`: with thinking dropped, every turn renders a history that differs at each assistant turn, so its next turn continues no state at all (a Strix Halo, Ryzen AI Max: a 4,215-token follow-up behind a 4,197-token state read in 19.3 s; with both on, it reused 4,197 of 4,215 and read in 2.7 s). Requests that carry tools keep their thinking already (`serve/ds41_encoding.py`), so agent traffic is unchanged. The prompts are longer by the reasoning they carry - paid once as reuse, not as a read |
| `MAYA_DS4_SLOT_CAP` | 4 | the conversations kept in RAM (one is tens to hundreds of MB, the context's compressed KV being the most); past it the least recently used is written to the folder - RAM first, the folder past the cap - and read back from there (reading a 185k-token state off an NVMe: ~0.5 s, against ~200 s of re-reading); `0` = no conversations kept |
| `MAYA_DS4_SLOT_RAM_GB` | 0 | optional steady-state RAM byte budget for parked conversations (GB): the incoming state is serialized before eviction, so its allocation can temporarily exceed the cap, then the least recently used spills to the folder; one RAM conversation is kept even when it alone is over the cap; `0` = count-limited only; invalid/non-finite/negative values fall back to `0` with a diagnostic |
| `MAYA_DS4_SLOT_GB` | 16 | the folder's conversations' total size (GB, over their `.bin` files): at start, and after every conversation written to it, the least recently used in the folder is removed while they are over it - never the one just written, so a conversation bigger than the cap stays |
| `MAYA_DS4_SLOT_DIR` | `<pack>/slots` | the folder: a conversation is a `.bin` (its state) and a `.meta` (this model's identity, its tokens and its size), both written under a temporary name first |
| `MAYA_DS4_SLOT_MIN` | 1024 | the shortest conversation set aside (tokens): a shorter one is read again in about the time its slot would take |
| `MAYA_DS4_SLOT_PREFAULT` | off (0) | On Linux, prepare writable pages before saving a conversation or shared prefix into a fresh buffer of at least 32 MiB. Set to `1`, `2`, `4` or `8` threads including the caller. Other values disable it. Uses `MADV_POPULATE_WRITE` where available. Normal buffer initialization still runs, including on failure. Does not change the cache format or budget. |
| `MAYA_DS4_SLOT_DAYS` | 7 | a slot not used for this many days is removed at start; so is any file not this model's, another engine's, or incomplete. The engine's end (QUIT or the end of its input) writes the conversations in RAM to the folder, so a restart reads on from them (the server gives it `MAYA_ENGINE_QUIT_S`, 50 s, to do so) |

The client sends each assistant turn's `reasoning_content` back with the turn, as it got it: from `content` alone the
prompt differs from the state and nothing is reused - no error and no log line.

The engine's log says what happened (`ds4 slots: saved/took back/wrote ...`; the server shows those lines as
`[maya] sessions: ...`). A slot's identity is the engine's version, the model's geometry and files and whether the
DSpark blocks are loaded, so a slot from another model, another pack or an engine that changed the state's layout is
refused rather than read.

## DeepSeek: restore points inside a prompt (opt-in until measured)

The engine can take a conversation back to three places: the end of its last prompt, the position before it, and the
anchor where its run of continued prompts began. A prompt that leaves the conversation before those - the last user
message edited, a new question after the same long document, an agent framework that renders its history again, another
agent behind the same system prompt - was read again from token 0 (or, with `MAYA_DS4_SLOT_KEEP`, from one of a kept
conversation's same three places). Now (`MAYA_DS4_RESTORE_POINTS`, 4 by default) the server asks the engine (`marks=` and `shared=` on its GEN line) to
keep the state at three more places of each prompt it reads:

- the start of the last user turn (a tool result's turn too): an edited or retried last message reads only itself;
- 512 tokens before the prompt's end, when the last turn is longer than that: a new question after the same document,
  in the same message, reads those 512 tokens and itself. The read stops there, so those tokens are a run of their own;
  where most experts are not in VRAM that short run costs nearly a whole pass over them, on the CPU lane or lent to the
  GPU's prompt path, and on a layer split whose experts stream it is one more pass of them through every GPU, one
  after another (#668: a ~20K-token prompt read ~13% slower on one GPU with 91% of the experts on the CPU lane; one
  V100 with 12% of the experts in VRAM: ~11%; a 4-GPU split: ~2.3 s more on every prompt). The engine measures it on
  the reads that keep the point - that run's wall time a token against the rest of the read's - and leaves the point
  out while it costs more than reading those tokens again (over twice the time a token); one read in 32 still keeps
  it, to measure again;
- the end of the system prompt and its tools (the first user turn), given up last: another conversation behind the same
  start reads only its own part.

None under 1,024 tokens. A prompt with pictures gets them too (without them, a client that sends only its newest
picture had the whole conversation read again on every picture, #1007): a point inside a picture's span
moves to the span's start (a span is read whole), and a prompt with another picture at a place goes back no further
than that place. The read keeps the state at each point - the window rings
and the compressors' partial groups, a few MB in RAM (V4.1: its 43 layers' 128-row rings; the engine's log gives the
size at the first one) - and a later prompt that leaves this one past a point reads on from there, from exactly that
state. Where the points lie near the prompt's end (the tail point, and the last user turn's start when that turn is
short), the read takes them on the way: one run of chunks, its layers keeping the state before each point as they pass
it (`MAYA_DS4_MARKS_INSIDE`). Before, the read stopped at each and read the stretch after it as a prompt of its own -
and with experts on the CPU lane each run of chunks streams them all once, a few seconds on GPUs that cannot hold them,
so an agent's turn of 1,000 tokens took two of those. Elsewhere it still stops at the point: with the prompt skip
(`MAYA_DS4_PROMPT_SKIP`) the one run would put the rows between a far point and the prompt's end through layers 20-39,
which the stretch read alone skips (one read through a point does so only while that costs at most a chunk's rows).
A read from token 0 also stops at the end of the system prompt and its tools, whose state is kept apart for new
conversations (below). A tail point taken on the way costs no stop, so the tail point's measured cost (above) counts
only the reads that stop at it. Each piece read alone, layers 20-39 also run on up to ~2,700 tokens before its point, which a read without the point
would have skipped, and the pieces' chunks end at the point, so that first read's answer can differ from a read without
points the way another `--prefill-chunk` can. `maya-ds4 --marks-check --ids ...` compares the two reads: with the skip
off the same logits bit for bit, and from each point the same state. Each conversation `--parallel` holds has its own points, and a kept conversation keeps them and
is taken back at them too. An RTX 3090 + eight RTX 5060 Ti, EXL3 3.5 bpw, an 18K-token chat: its last message edited, the
first token after 15.0 s without the points (every token read again), 0.2 s with them (18,041 tokens kept, 14 read);
the first read of the chat 16.7 -> 17.7 s.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_RESTORE_POINTS` | 4 | `N` (1-16): the server asks for the points, and the engine keeps up to N a conversation besides its three - the least recently used gives way, the shared start last - in RAM, in every conversation it holds and in every kept conversation's slot; `0`: no GEN line carries them, the engine as before |
| `MAYA_DS4_RESTORE_TAIL` | 512 | how many tokens before the prompt's end the tail point sits; `0`: no tail point |
| `MAYA_DS4_RESTORE_TAIL_AUTO` | 1 | the engine leaves the tail point out where it measured its cost higher than reading its tokens again (above); `0`: kept on every read, as before |
| `MAYA_DS4_MARKS_INSIDE` | on (1) | `0`: the read stops at every point, as before |
| `MAYA_DS4_BATCH_MARKED_TAIL` | on (1) | for fresh text prompts with a retained tail point, a scheduled piece batches up to 512 rows past that point and saves the point inside the feed; `0`: the read stops at the tail point, as before |

The tail batching path keeps the existing scheduler boundary. It applies when the last unshared restore point
is the requested tail, the piece has at least one prompt chunk before it, and the marked-feed cost check passes.
`MAYA_DS4_MARKS_INSIDE=0` also disables this path. The automatic tail policy counts separate reads when measuring
the cost of retaining a point. A point taken inside a feed provides no separate tail timing. On by default (it
was opt-in): where a prompt is read in pieces, a read that stops at the tail point makes the rows after it a run
of their own at many times a long read's time a token, and the engine leaves the point out only after two
measured reads - on a two-card Intel split with a helper engine a start's first round of four 8K prompts read
43 s the slower for it.

### New conversations behind the same system prompt and tools

The point at the end of the system prompt and its tools also serves conversations that start later: when a prompt read
from token 0 reaches it, the engine keeps a copy of the state there apart from the conversation (its compressed KV,
rings and partial groups, in RAM). A new conversation that starts with the same system prompt and tools - after an
unrelated chat, in another `--parallel` conversation, with or without `MAYA_DS4_SLOT_KEEP` - takes it back and reads
only its own part. It is the state a read of the same prompt from token 0 keeps at that point (that read also stops
there), so the rest is read from the same state a cold read reaches. The state is small (V4.1's compressed KV: about
20 MB for an 11K-token system prompt with 12 tools). Agent clients that open a new conversation for every task or
sub-agent gain the most: on one V100, a new conversation behind an 11.3K-token system prompt and tools had its first
token about 19x sooner after an unrelated conversation, and about 25x sooner with `--parallel 2` while another
conversation was answering.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_PREFIX_KEEP` | 2 | how many system-prompt starts are kept, the least recently used giving way; `0`: none |
| `MAYA_DS4_PREFIX_GB` | 2 | their RAM at most (a start bigger than this is not kept) |
| `MAYA_DS4_PREFIX_MIN` | 1024 | the shortest start kept, in tokens |

### Where a prompt leaves the states held (`MAYA_DS4_REUSE_CHECK`)

A prompt read again from far back although the engine held its conversation - a client that sends its history back
changed - shows only as a slow first token. `MAYA_DS4_REUSE_CHECK=1` (or `DS4_REUSE_CHECK=1`) makes the engine write
one line a request, once it has chosen what to reuse:

```
ds4 reuse-check rid=<id> prompt=<n> reused=<n> from=<state|slot|prefix|restore|none> best_match=<n> first_diff=<n>
    cand_len=<n> cand=<state|seq|slot|prefix|none> cands=<n> scan_ms=<x>
```

(one line in the log). The fields:

- `reused`, `from`: what the engine took - the state continued in place, a kept conversation (`slot`), a kept shared
  start (`prefix`), one of the state's own restore points (`restore`), or nothing.
- `first_diff`: where the prompt first differs from the held state that agrees with it longest - `cand`, of `cand_len`
  tokens (`seq`: another `--parallel` conversation). `first_diff` equal to `cand_len`: the prompt continues it whole.
  Every state is compared, before the prompt changes any of them: the state itself, the other `--parallel`
  conversations, every slot (in RAM or the folder) and every kept shared start (`cands` in all).
- `best_match`: the most any of them could give back - a state the prompt continues whole, else its latest restore
  point at or before its first difference.
- `first_diff - reused` is the matching history read again; `first_diff - best_match` is the part no restore point
  held.

The line goes to the engine's log and, after `NOTE`, to the server, which prints it. Positions and counts only: no
token ids, no text. The comparisons run on the host (`scan_ms`: with ~670 slots in the folder, 0.4 ms at the median and
1.4 ms at most over 217 requests); off, nothing is computed.

With `MAYA_REUSE_CHECK=1` the server also says which turn of the rendered conversation `first_diff` and `reused` fall
in, for example:

```
[maya] reuse-check: first_diff token 125161 = message #2 of 15 (role user, 98290 tokens into that message);
    reused 26871 = message #2 (role user, 0 tokens into that message)
```

(one line in the log). The turns are the prompt as the template rendered it (DeepSeek's turn tokens), not the client's
own messages: the tool results after an answer and the user message after them are one turn (`tool` when it opens
with a tool result), and the last turn is the open answer. In an assistant turn, `reasoning` or `answer` says which
side of its `</think>` the token is on. The server finds the turns before it sends the request (6.5 ms for a
190K-token prompt).

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_REUSE_CHECK` | off | `1`: the engine's reuse-check line for each request (counts only) |
| `MAYA_REUSE_CHECK` | off | `1` (the server; a run config's `env` can set it): the turn of the rendered DeepSeek conversation that the engine's `first_diff` and `reused` fall in (needs `MAYA_DS4_REUSE_CHECK=1` in the engine) |

## DeepSeek: tensor parallel groups of 3 with a GGUF pack (experimental)

A GGUF pack's tensor parallel width must divide the attention heads (64) and the output groups (8), so `--tp 3`
falls back to a narrower group (the log says `tensor parallel 3 -> ...`), although Maya-S's and Maya-XS's experts
split in 3 (n_ff 2304: 768 rows a member, whole 256-value blocks) and not in 2.

| Setting | Default | |
| --- | --- | --- |
| `DS4_TP_UNEVEN_HEADS` | off | `1`: keep a width the heads do not split in evenly. The heads go over the most members they split among evenly (64 heads over 3: 2 members of 32), the remaining member computes only its FFN share, as a non-GGUF pack's group does; a BF16 / Q8_0 head whose vocabulary does not split evenly takes 128-column shares. The FFN must still split in whole blocks |

## DeepSeek: pictures without VRAM between them

DeepSeek's vision tower keeps its weights (about 1 GB) in RAM and holds no VRAM between pictures, so that memory
goes to the model's experts. A picture borrows about 320 MB of the first GPU's memory while it is read, and the
engine gives it back before the prompt is read. Where the memory comes from depends on the setup:

- Usually it is the prompt buffers, which are idle between prompts. This costs nothing.
- On one GPU with unsloth's GGUFs, the prompt path borrows expert slots of its own, and a picture borrows those same
  slots. The experts in them are read back afterwards, as after a long prompt. A tensor-parallel group's borrowed
  slots (`DS4_TP_BORROW`) are not lent to pictures: there the tower keeps its room if the prompt buffers are smaller.
- Otherwise, a picture takes free memory while it is read.

The pictures of one request share a single borrowing. The monitor's GPU map shows the vision tower only while a
picture is being read. The picture itself is read exactly as before. When prompts run in windows
(`--prefill-chunk 0`), there are no prompt buffers to lend, so the tower keeps its room for the whole run, as before
v1.1.31.

| Setting | Default | What it does |
|---|---|---|
| `MAYA_DS4_VISION_RESIDENT` | off | `1`: the tower keeps its ~320 MB on the first GPU for the whole run (as before v1.1.31) |

## MiniMax-M3.1-Flash

`./maya.sh --setup --model MiniMax-M3.1-Flash` writes `maya-mm3.json` (Maya's GGUF quants: their own, below) with what fits this PC: the context (below), the
model's pictures on, the tensor-parallel groups from the GPU count, and the DSpark drafter only where this PC's speed
calibration (or your answer at the setup) says drafting is faster. A setup again keeps every engine option listed
here that the config already has.

**Defaults from MiniMax's model card**: temperature 1.0, top-p 0.95 (no top-k, no min-p). The thinking level a
request gets when it names none is `auto`: the card names no default effort, so none is set and the model decides
whether to think, as MiniMax's template does by default. The levels:

| `reasoning_effort` | The prompt |
|---|---|
| `auto` (default) | MiniMax's template as it is: adaptive thinking, no effort named |
| `low`, `medium`, `high`, `xhigh`, `max` | the same, with that effort (the card's five); the model still decides whether to think |
| `none` | thinking off: the turn opens with `</mm:think>`, the system prompt says thinking is disabled (MiniMax-M3's words) |

The prompt is Maya's own copy of MiniMax's template (`tools/mm3/chat_template.jinja`, used by every MiniMax pack):
byte for byte MiniMax's for every level but `none`. Change the default with `"reasoning_effort"` in the config.

**The context.** The setup offers 32K to 1M (the model's own reach) and recommends the largest, up to 256K, whose KV
cache fits beside the model in this PC's VRAM + RAM. With KV streaming (on by default) every position's K / V sits in
pinned RAM - about 120 KB a token in BF16, 62 KB in INT8 - and the newest 32K positions in VRAM as well. Past 256K the
engine has not been run end to end yet; the setup and the dashboard say so. The dashboard's Context size shows the
cache's RAM at each size and warns when it takes more than is free.

Engine options, in the config's `"args"`:

| Option | Default | What it does |
|---|---|---|
| `--max-context` | the setup's choice | the context, in tokens (the dashboard's Context size changes it) |
| `--kv-streaming` | `on` (the setup) | `on`: every position's K / V in pinned RAM, a ring of the newest in VRAM; `off`: all of it in VRAM |
| `--kv-resident` | 32768 | with KV streaming: the positions of each layer kept in VRAM |
| `--kv-cache` | `int8` | the K / V cache's format: `int8` or `fp8` (half of BF16's memory), `fp4` (a quarter), `bf16` (exact), or K and V apart (`int8,fp4`); the index keys stay BF16 |
| `--kv-rot` | `on` | the cache's rows rotated before they are rounded (outliers spread over the row); `--kv-rotate` is the same option |
| `--vision` | `on` (the setup) | the model's vision tower in the engine (~1.9 GB on its GPU); `off` frees it for experts (`--no-vision` at the setup) |
| `--vision-gpu` | 0 | which of the config's GPUs holds the vision tower |
| `--dspark` | `off` until measured | `on`: the DSpark drafter proposes tokens, the model checks them (the same tokens); `./maya.sh --speed-calibration` measures which is faster here |
| `--dspark-conf` | 0.7 | a draft is verified only while its confidence is at least this (the dashboard's Models page: Draft confidence) |
| `--tp` | from the GPU count | tensor parallel: the GPUs in groups of 4 or 2 (the first alone when the others make whole groups); `0`: layers split across the GPUs |
| `--cache-gb` | 1.5 | (the dashboard's Models page: Expert cache) with `--tp`: each GPU's expert cache, out of its experts in VRAM - at least this; where the GPU memory is tight the engine makes it larger by itself (a NOTE), and when `--tp` does not fit at all it runs the layer split instead (a NOTE) |
| `--tp-chunk` | 1024 | with `--tp`: the prompt's tokens a pipeline chunk takes |
| `--tp-ffn-rows` | 0 | with `--tp`: a chunk's FFN in slices of this many tokens (0: the whole chunk; 256 keeps more experts in VRAM) |
| `--dspark-cost` | 0 | (> 0) drafts are verified only while their confidences' product stays above this |
| `--suffix-draft` | 3 on one GPU (the setup writes it), off on several GPUs (opt-in there: with DSpark it gained ~2% and greedy answers repeated less often run to run) | prompt lookup, as maya-ds4's: where the answer repeats earlier context (file edits, tool-call arguments, quoted text) a round verifies the tokens that followed that earlier occurrence (up to 15) when the measured round times and acceptance say it commits more tokens a millisecond - beside DSpark when its first token agrees with DSpark's, else against a plain step. The same tokens: greedy answers identical (Gorgon Halo, all experts in VRAM: 7 of 8 prompts identical on/off in every run, the 8th's difference a tool call's random id). Gorgon Halo, Maya-XS, greedy, decode tok/s vs off: without DSpark code and tool calls +84%, chat -4%; with DSpark code +9%, chat 0. The value is the shortest match it proposes from (3 when on); a request's `strata_tune` `suffix_draft` (0/1) sets it for that request |
| `MAYA_MM3_LOOKUP_TRUST` | on (1) | with `--suffix-draft` and DSpark: a lookup whose match is long (12 tokens or more) and whose windows of that match length measured holding (90% of their drafts) is verified alone, DSpark's draft not made that round (its context comes from the model's own forwards, so the next drafted round is current). `0`: every round drafts first; a request's `strata_tune` `lookup_trust` (0/1) sets it for that request |
| `--cpu-threads` | one a physical core (2 cores left free where there are no SMT siblings) | the CPU lane's threads, the calling one included (the experts VRAM does not hold are computed on the CPU from pinned RAM), at most one a physical core; `-1`: no CPU lane. Up to v1.1.33 the engine started one thread more than asked |
| `--reserve-gb` | 1.0 (0.3 with `--tp`) | VRAM each GPU keeps free beyond the plan (the dashboard's Models page: VRAM kept free) |
| `--resident-cap` | as many as fit | routed experts kept in VRAM, a layer at most |
| `--chunk` | the prefill calibration's (1024 before it) | prompt tokens a forward takes at most; given here, the calibration's is not taken (the dashboard's Models page: Prompt chunk) |
| `--prefill-gemm` | the prefill calibration's (`blas` before it) | Maya's GGUF quants: the prompt's dense matrix products through the BLAS (cuBLAS / hipBLAS) or, on AMD, `hipblaslt` (each shape's fastest kernel timed on this GPU once, kept beside the model in `lt-picks.txt`); `auto`: the calibration's |
| `--no-prefill-tune` | - | the engine's defaults instead of this PC's prefill calibration (`--prefill-tune FILE`: another file than the pack's `prefill-tune.txt`) |
| `--staging` | 48 | expert staging slots a GPU |
| `--profile` | `data/expert-profile-mm3.bin` | the routing profile: the most-routed experts are placed in VRAM |
| `--parallel` | 1 | up to N conversations at once (1-8): a KV cache each (the context the engine fits is for every one of them), a token of each running conversation through the model together - the dense matrices read once for all of them, each conversation's attention over its own cache, so each answer is the one it gets alone (greedy, the CPU lane off). On a layer split the GPUs work as a pipeline, each on a different group of the conversations. Above 1: no DSpark drafting, no KV streaming, and `--tp` runs the layer split |

**Maya's GGUF quants.** `./maya.sh --setup --model minimax-maya-xs` (or `minimax-maya-s`; before:
`--model MiniMax-M3.1-Flash --mm3-quant gguf-xs`, which still works) sets up Project Maya's own quants instead of the
EXL3 one: MiniMax M3.1 · Maya-XS (the experts in about 1.6 bits, ~93 GB: the whole model in a 128 GB PC's memory) or
MiniMax M3.1 · Maya-S (about 2.1 bits, ~122 GB), from
[peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF](https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF)
(`Maya-XS/MiniMax-M3.1-Flash-Maya-XS-IQ1_S-0000N-of-00002.gguf`, `Maya-S/MiniMax-M3.1-Flash-Maya-S-IQ2_XXS-...`); each
gets a config of its own, `maya-minimax-maya-xs.json` / `maya-minimax-maya-s.json`. They run on NVIDIA
from V100 on and on AMD, Linux and Windows. The files follow llama.cpp's MiniMax-M3 layout; the sparse-attention
indexers of the first three layers sit in a small file of their own beside them (`...-maya-indexers.bin`, a GGUF; `.gguf` up to v1.1.30, renamed by the setup), which
Maya loads so the model runs as MiniMax defines it - keep it with the other files. Pictures and the DSpark drafter
come from the EXL3 repo's own files (its vision tower and its draft, about 4 GB, downloaded into
`MiniMax-M3.1-Flash-companions` beside the model, or taken from an EXL3 download already there), on NVIDIA and on
AMD alike. The options above apply, but for `--tp` (the GGUFs run the layer split) and `--cache-gb`;
`tools/mm3/pack_gguf.py --model <folder>` builds the pack by hand (`--text-only`: without the companions).

**The prefill calibration.** How a PC reads prompts fastest depends on its GPU, so it is measured there: the setup
(step 9), `./maya.sh --calibrate` and the first start of a MiniMax config set up before it run the engine once over a
~4K-token text (`maya-mm3 --calibrate-prefill`, tools/calibrate_mm3_prefill.py) with a few settings - the chunk of
tokens a step takes and, with Maya's GGUF quants on AMD, the matrix products' library - and keep the fastest. A larger
chunk's buffers take VRAM from the experts: where every expert still fits it is simply taken when faster; where most
experts stay in RAM (each chunk then copies them over PCIe, so a larger one reads prompts much faster) a second start
with the default chunk measures the decode too, and the larger chunk is kept only when it reads prompts at least 25%
faster and decodes at most 3% slower. The engine stores it beside the model (`prefill-tune.txt`, a line
for this PC: its GPUs, their architecture, the GPU runtime and the driver) and takes it at every start; a new GPU or
driver gets the defaults until it is measured again. The config records the result (`installer.prefill_calibration`).
It takes one start of the model and a few minutes; the answers are the model's either way.

**Projecting a direction out (`--ablate`; off by default, changes the answers).** As DeepSeek's
[`--ablate`](#deepseek-projecting-a-direction-out---ablate): `--ablate FILE` removes one direction r from every residual write - each layer's attention output and its FFN output
(the dense MLP's in a dense layer, else the routed experts' and the shared expert's together) become
y - s r (r . y) before they are added to the residual stream. The use it is written for is abliteration (r a refusal
direction); the pack is not changed. The direction comes from a `llama-cvector-generator` file (`direction.N`, pick N
with `--ablate-layer`); an abliteration adapter is DeepSeek's only and is refused here. It runs on the layer split:
`--tp` with `--ablate` loads the layer split instead (a NOTE). Without `--ablate` nothing runs; `--ablate-layer` or
`--ablate-scale` without it is an error. A refusal direction can need `--ablate-scale` above 1 on this model: 1.5
for the one fitted on Maya-XS. With thinking on (24 harmful prompts, 4096 tokens) it refused none at 1.5, but 4
ended at the token cap with no answer, against 22 refusals and 2 with no answer for the stock model.

| Option | Default | What it does |
|---|---|---|
| `--ablate FILE` | off | a control vector (GGUF) whose direction is projected out (changes the answers; without it nothing is loaded or run) |
| `--ablate-layer N` (with `--ablate`) | the file's only `direction.N` | which `direction.N` of the control vector (1-4096) |
| `--ablate-scale F` (with `--ablate`) | 1 | s, 1e-6 to 1e6; 1 removes the component along r, above 1 over-projects |

Setup and debugging variables:

| Variable | Default | What it does |
|---|---|---|
| `MAYA_MM3_HOST_FREE` | `1` | decode: a layer whose routed experts are all in VRAM plans them on the GPU, so a token or a verify window runs without waiting for the host at each layer; `0`: the host plans every layer (the same tokens) |
| `MAYA_MM3_PIPE` | `1` | `--parallel` on a layer split: the GPUs as a pipeline (each holds a different group of the running conversations, the same tokens); `0`: all of them through the GPUs together, one GPU at a time |
| `MAYA_MM3_GRAPH` | `1` | decode on one GPU with every MoE layer host-free: a token's and a verify window's forward replayed as one graph (the same tokens); `0`: launched kernel by kernel |
| `MAYA_MM3_HOST_STAGE` | `0` | several GPUs: `1` hands the activations between GPUs over through pinned host memory on every pair (by default a pair copies peer to peer only where the driver offers it, the IOMMU translates neither GPU and a test copy at load arrives intact; `MAYA_MM3_PEER=1` tries peer copies under a translating IOMMU too, still tested) |
| `MAYA_MM3_WIN_SUBMIT` | `1` | Windows + AMD: each layer's queued work started as it is enqueued (the driver otherwise waits for the host); `0`: off |
| `MAYA_MM3_ATTN_WIDE`, `MAYA_MM3_MSA_WIDE` | `1` | the sparse attention's decode kernel with more threads, the indexer's prompt scores in register tiles - each the same results as before; `0`: the earlier kernels |
| `MAYA_MM3_LT_STORE` | the pack's `lt-picks.txt` | where hipBLASLt's measured kernels are kept |
| `MAYA_MM3_LANE_FREE` | `2` | without `--cpu-threads`, on a CPU without SMT siblings free (a VM's vCPUs, a CPU without SMT): the cores the CPU lane leaves to the engine's other threads and the OS; `0`: every core, as before |
| `MAYA_MM3_PROF` | off | debugging: `1` each forward's GPU time by part (events), `2` the same with the host waiting at each part (AMD), and the DSpark proposals' parts |
| `MAYA_MM3_MIN_CC` | - | testing only: `70` lets the setup take GPUs before RTX 30 / A100 (a V100), with a warning |
| `MAYA_MM3_IQ_Q8K` | `1` | GGUF quants: the routed experts' inputs rounded as the CPU lane rounds them (a scale every 256 values), so an expert gives the same sums on the GPU and the CPU; `0`: a scale every 32 |
| `MM3_TIMING`, `MM3_CONF`, `MM3_LANE_PROF`, `MM3_MISS_STATS`, `MM3_TP_PROF`, `MM3_TP_TRACE`, `MM3_NSYS` | off | debugging: the engine prints timings, the drafts' confidences, the CPU lane's and tensor parallel's profiles |
| `MM3_PROMOTE` | - | debugging: the expert cache's promotion rule with `--tp` (`threshold,pending,decay`) |
| `MM3_STRESS`, `MM3_STRESS_T` | off | debugging: a drafting stress run |
| `MM3_DUMP_KEPT`, `MM3_DUMP_HS` | off | debugging: write the sparse attention's kept blocks / hidden states to files |
| `MM3_TOPK` | the model's | debugging only: routes each token to this many experts - the answers are no longer the model's |

## DeepSeek: routed prompt experts on AMD

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_EXPERT_MMQ` | unset (off); on for a helper engine (`DS4_RHELPER_SERVE` set) | `1`: use the existing GLM q8_1/int8 MMQ path for supported DeepSeek IQ expert prompt sets (IQ1_S, IQ2_S, IQ2_XXS, IQ3_S, IQ3_XXS) of at least 32 rows; other sets keep the existing path. HIP only. A helper engine, whose prompt chunks a lead hands over, has it on by default with every expert of the set; `MAYA_DS4_EXPERT_MMQ=0` turns it off there |
| `MAYA_DS4_EXPERT_MMQ_MIN` | 32 for IQ1_S, else 1; 1 for a helper engine (`DS4_RHELPER_SERVE` set) | the rows an expert needs to take MMQ within such a set; the set's other experts stay on the existing path. `1`: every expert of the set. Values of 2 to 16 count as 17, because the light kernels already take every expert of up to 16 rows |
| `MAYA_DS4_PREFILL_FUSED` | on for gfx1151 (Strix / Gorgon Halo) | the prompt sets through GLM's fused int8 experts (`MAYA_GLM_PREFILL_FUSED`'s kernels at DeepSeek-V4.1's 5120 / 2304 shape, with IQ1_M gate / up and down and IQ2_XXS / IQ2_XS downs added): the weights decoded to int8 in the WMMA tiles' shared memory, the activations and the SwiGLU's H rounded to int8 per 32 values, the products on the int8 matrix cores - where it covers both formats of a layer's experts (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS gate / ups), else the existing path. No VRAM of its own: the int8 rows sit in the set's down output and H in its FP16 rows until the down writes them. Radeon 8060S, the GSQ-RCO IQ2_XXS GGUF (IQ1_M / IQ2_XXS / IQ2_XS experts): `--bench` prompts 234 -> 257 tok/s (2K), 430 -> 468 (8K), decode unchanged; perplexity over 7,699 tokens of these docs 8.4907 -> 8.4937. It changes answers slightly (the int8 activations). `0` = off; `1` = on for gfx1100 and RDNA4 too (not measured). Takes the sets it covers before `MAYA_DS4_EXPERT_MMQ` |

The switch quantizes both the prompt activations and the FP16 SwiGLU intermediate to q8_1.
This approximate prompt path can change answers; it is off by default, and on for a helper engine (`DS4_RHELPER_SERVE`
set), whose prompt chunks a lead hands over. It uses a separate workspace for each
host thread, device and stream, and keeps the existing path during graph capture.

## DeepSeek: the prompt's dense GEMMs on RDNA 2

rocBLAS is tuned on `gfx103x` (RX 6000, Radeon PRO V620) only for GEMMs with FP16 outputs; the prompt's dense projections
(FP16 in, FP32 out) take a generic route there. With this setting they run FP16 in and FP16 out, and each row is widened to
FP32 in place. It changes the answers slightly (each output is rounded to FP16 first). AMD `gfx103x` only; other cards and
NVIDIA keep the existing path.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_DS4_PROMPT_F16` | unset (off) | `1`: the prompt's dense GEMMs FP16 in and out on `gfx103x` (the log says so per GPU) |
| `MAYA_DS4_PROMPT_F16_CHECK` | unset (off) | `1`: with the above, the outputs past FP16's range (not finite after widening) counted, and the log says how many per GPU after each chunked prompt. Should read 0 |

## DeepSeek: the indexer's scores on the matrix cores

The sparse attention's indexer scores every earlier position of the context for each new row (prompt and answer).
On RDNA 3 / 3.5 (`gfx11`: RX 7000, Radeon 780M, Strix / Gorgon Halo's 8060S / 8065S) these scores run on the WMMAs by
default: the same exact products, summed in another order than the portable kernel, so the last bits differ and a
long greedy answer can part from the other kernel's after a while; the quality is the same (a Gorgon Halo, DeepSeek EXL3
2.25: KL to the full-precision model 0.1649 against 0.1661, the same top token 91.08% against 91.07%) and long
prompts read faster (+3% at 8K, +6% at 32K, +10% at 64K; answers the same speed). RDNA 4 (`gfx12`: RX 9070, RX 9060)
has its own kernel for its `_gfx12` WMMA, opt-in (`DS4_INDEX_TC_GFX12=1`; a 2 x RX 9060 XT reads an 8K prompt about
5.5% faster); by default it keeps the portable kernel, as other AMD cards do. On NVIDIA it stays opt-in.

| Setting | Default | |
| --- | --- | --- |
| `DS4_INDEX_TC` | on for AMD `gfx11` (RDNA 3 / 3.5); off on NVIDIA and other AMD cards | `0`: the portable kernel on AMD too (the log says so). `1` on NVIDIA (compute capability 8.0+): the tensor cores' kernel (int8 MMAs); the first eligible indexer call logs the selected path, including a fallback on older cards. Multi-conversation batching (`index_score_rows`) falls back to per-run dispatch when enabled so single and batched picks stay aligned |
| `MAYA_DS4_INDEX_TC_MIN_N` | `0` (no gate) | opt-in (`DS4_INDEX_TC_MIN_N` alias), active only when `DS4_INDEX_TC` is on: minimum key-row count `N` required to use the int8 tensor-core / WMMA indexer kernel (e.g. `4096`). Short multi-conversation batches with `N < min_N` keep single-launch `index_score_rows`, while long-context prefill, decode (`T=1..6`), and `cand16k` layers with `N >= min_N` use tensor cores (summation order differs on `N >= min_N`, same quality) |
| `DS4_INDEX_TC_GFX12` | off | `1`: on RDNA 4 (`gfx12`) the indexer's scores on its WMMAs too (the last bits differ from the portable kernel, as on gfx11); `DS4_INDEX_TC=0` still turns every AMD card off |
| `DS4_INDEX_SM120A` | off (0) | opt-in, CUDA `sm_120`/`sm_121` (Blackwell, CUDA 12.8+): native `sm_120a` MXFP4 `m16n8k64` indexer for `kKvFp4p` keys (`T >= 32` or `n >= 2048`). Falls back to portable kernel on older GPUs or when `DS4_INDEX_TC=0`; multi-conversation batching falls back to per-run dispatch when active |
| `DS4_UNPACK_SM120A` | off (0) | opt-in, CUDA `sm_120`/`sm_121`: hardware FP4 KV unpack (`cvt.rn.f16x2.e2m1x2`) for `kKvFp4` attention rows; falls back cleanly to portable unpack on unsupported GPUs |
| `DS4_ATTN_SM120A` | off (0) | opt-in, CUDA `sm_120`/`sm_121`: fused hardware-FP4 sparse decode attention (`d == 512`, `kKvFp4`) with 4-way split-KV at `T == 1` (changes summation order); falls back to portable attention when declined or unsupported |
| `DS4_FUSED_MOE_ACC` | off (0) | opt-in, CUDA `sm_80+` EXL3 (`fmt == 0`) non-mixed prompt batches: fuses weighted MoE scatter-add (`atomicAdd`, non-deterministic expert order) into `set_down` and reuses `c.y` for larger groups. FITQ (`fmt == 5`) and GGUF always stay on C-row batches with standard combine; explicit `0` also disables `DS4_MOE_SLAB_AR` |
| `DS4_PREROT_DOWN` | off (0) | opt-in (with `DS4_FUSED_MOE_ACC=1`): pre-rotates EXL3 `set_down` inputs (`k2 <= 8`, aligned `h16`) |
| `DS4_MOE_SLAB_AR` | off (0) | opt-in (`2..4`), CUDA EXL3 (`fmt == 0`, `nm > 2`, `T >= 3072`): splits MoE prompt work into slabs to overlap all-reduce; requires fused EXL3 accumulation and respects `DS4_FUSED_MOE_ACC=0` |
| `DS4_EG_Q8` | off (0) | opt-in: quantises F16 `engram.wkv` projection weights to `Q8_0` at load instead of converting to BF16 (changes precision) |
| `DS4_HC_BF16` | off (0) | opt-in: stores `hc_attn_fn` / `hc_ffn_fn` weights in BF16 instead of F32 (rounds F32/F16 inputs to BF16) |
| `DS4_HC_INV_REUSE` | off (0) | opt-in (`hc == 4`): reuses the inverse RMS norm computed during `hc_post_inplace` or the fused `allreduce_host` epilogue in `hc_mix_chunk` instead of running `hc_mix_scale` (changes FP32 reduction order) |
| `DS4_EG_TP` | off (0) | opt-in (`nm > 1`): input-shards `engram.wkv` across TP ranks and all-reduces the partial projections (changes reduction order) |
| `DS4_GATE_BLAS` | off (0) | opt-in (`T >= 32`): computes prompt router logits via `cublasSgemm` instead of `gemv_f32` (changes summation order); falls back to `gemv_f32` if BLAS returns `CUBLAS_STATUS_NOT_SUPPORTED` |
| `DS4_PREFILL_CPU_EXPERTS` | off (0) | opt-in, EXL3 (`fmt == 0`) groups with confirmed host-reducer transport (`nm > 2`, `bflags` allocated, no peer chunk transport): offloads selected prompt experts to CPU workers |
| `DS4_AR_HOST_PIN` | off (0) | opt-in: pins `HostReducer` worker threads to NUMA-local cores intersected with the process's allowed CPU affinity mask (`sched_getaffinity` on Linux) |
| `DS4_YOCO_CACHE` | off (0) | opt-in (multi-chunk prefill, `>= DS4_YOCO_CACHE_MIN_TOK` tokens, default `16384`): temporarily caches hot pre-YOCO host experts inside idle post-YOCO / MTP VRAM slots after synchronous host backup; falls back cleanly without publishing slot metadata if backup fails |
| `DS4_TREE_SPEC` | off (0) | opt-in (alias `MAYA_DS4_TREE_SPEC`), greedy multi-GPU decode: adaptive Markov tree speculative verification capped to the request's remaining output budget (`DS4_TREE_MAX_T`, `DS4_TREE_MARGIN`, `DS4_TREE_EV_THRESH`) |
| `DS4_SFX_EXT` | off (0) | opt-in (alias `MAYA_DS4_SFX_EXT`), greedy decode with `--suffix-draft`: extends DSpark chains using matching suffix-table continuations |
| `DS4_MTP_GRAPH` | off (0) | opt-in (alias `MAYA_DS4_MTP_GRAPH`), CUDA host-free MTP blocks: captures a per-sequence static CUDA graph for `mtp.0..2` when `p0 >= win` |
| `DS4_MOE_T1_OL` | on (1) | (alias `MAYA_DS4_MOE_T1_OL`) EXL3 `T == 1` decode: overlaps `moe_down` with CPU MoE and adds CPU/shared outputs in `wait_seq_add` in the same F32 order (`0` disables) |
| `DS4_TP_ROT_BAL` | on (1) | (alias `MAYA_DS4_TP_ROT_BAL`) EXL3 uneven TP FFN splits: balances 128-block rotation offsets by per-GPU free VRAM headroom (`0` disables) |
| `MAYA_EXL3_MV12_MINB5` | unset (auto) | CUDA `sm_80+` EXL3 6-bit (`K2=12`, `cb=2`) `mv_kernel_k12_v2`: unset selects the 5-block/SM variant by comparing block-wave counts (`ceil(blocks / (5 * sms)) < ceil(blocks / (3 * sms))`); `0` disables it; a positive integer overrides the cutoff in blocks |
| `MAYA_EXL3_MV12_OCC` | on (1) | CUDA `sm_80+` EXL3 6-bit (`K2=12`, `cb=2`): queries SM occupancy against `mv_kernel_k12_v2` for eligible dispatch (`0` falls back to generic `mv_kernel` occupancy) |
| `DS4_ROUTER_ROWS` | `1` | the router's gate GEMV for more than one token. `1`: the rows kernel for every T > 1; `2`: a decode window's rows (up to 16 tokens) take the one-token kernel, a row of blocks a token, and a prompt chunk keeps the rows kernel - faster verify rounds on RTX 3090s; `0`: the one-token kernel for every T. The same bits in every case. With `MAYA_DS4_ROUTE_FUSE=2` the setting covers its pair kernel too (the layer's gate and the next layer's in one launch): `2` / `0` run a decode window's rows on the one-token pair kernel, a row of blocks a token |

## Qwen-3.8-Flash-Next (CYBER-FROST)

`./maya.sh --setup --model cyber-frost` sets up Qwen-3.8-Flash-Next (CYBER-FROST): peasantsmith's GGUF of Blackfrost-AI's
CYBER-FROST-3.8 (a fine-tune of
Qwen3.8-Flash-Next: 512 experts, 10 a token, GatedDeltaNet and sparse-attention layers, an n-gram table, an MTP block;
the Qwen Community License 1.0, `LICENSE.qwen-community-1.0`). One 112.5 GB file, downloaded from the commit
`tools/qwen/download.json` pins and checked against its sha256. It runs on the `maya` engine's own Qwen path, from the
file in place: the setup writes `maya-cyber-frost.json` (`maya-cyber-frost-hip.json` on AMD), the pack (the index of
the file's tensors, its small float weights and the tokenizer with the model's chat template) and the MTP drafter, built
from the file's NextN block (`tools/mtp_from_gguf.py`, in `<model folder>/pack/mtp`). Pictures: the fine-tune kept the base model's vision
tower byte for byte, so the setup downloads the base model's mmproj (0.9 GB, pinned and sha256-checked, into
`<model folder>/vision`) and writes the config's `"vision"` entry and the engine's `--vision`; the image encoder
(`build-vision/bin/maya-vision`) starts only when a picture arrives, on the first GPU: in VRAM that is free, and where
that is short the engine gives back as much of its expert cache as the encoder needs (all of it on a small card, and
then the draft layer's experts too) while the picture is read, then maps it again and refills the same experts (a
second or so per request with new pictures; text answers and the decode speed stay as they were; NVIDIA, the HIP build
lends only free VRAM). Only when the GPU cannot spare that much does the encoder run on the
CPU, and the engine's log says why. `--no-vision`, or Images off on the Models page, reads text only.

**Where the experts live.** The most-used experts go to VRAM (`--expert-cache auto`: the free VRAM less the reserve).
When this PC's RAM cannot hold all the others, the engine reads them straight from the GGUF: the next-most-used are
copied into RAM, as many as the available RAM allows less 12% of it (at least 6 GB) for the system and the page cache,
and the rest are read from the file when they are routed (from the page cache, or the SSD). The 52 GB n-gram table is
always read from the SSD row by row and never enters RAM. With about 84 GB of VRAM and RAM together every expert stays
in memory.

**Defaults from the model card**: temperature 1.0, top-p 0.95, top-k 20 (the GGUF's `general.sampling`). Its template
always thinks; its reasoning effort is the thinking level:

| `reasoning_effort` | The prompt |
|---|---|
| `xhigh` (default; the server's `max`) | the template's default: a system note asks for careful reasoning |
| `medium` (the server's `high`) | no note |
| `low` | a note asks for brief thinking |
| `none` | the think block closed at once (`<think>\n\n</think>`, as its Qwen base writes thinking off) |

The prompt is the GGUF's own template, verbatim (`<pack>/tokenizer/chat_template.jinja`): it always adds a fixed
system prompt of the model's makers ahead of any system message a request sends, and thinking is always on in
it. Tool calls are Qwen's XML form. A
thinking budget (`"thinking_budget"` in the config, 32768 by default; 8192 for GLM-5.3-Flash Maya-XS; Settings > Chat defaults > Thinking budget changes it without a restart) closes the think block when it is reached.

**The context.** 32K to 256K (the model's reach). Only the 12 attention layers keep a KV cache, about 14 KB a token in
INT8 (26 KB in FP16), in VRAM; the setup recommends the largest context whose cache takes at most ~12% of the VRAM.

**Drafting.** The MTP drafter proposes up to three tokens a window; the model checks them, so the answer is the same.
The setup measures whether it is faster on this PC (it is, by far, where most experts run on the GPU and on code; less
where most run on the CPU) and keeps it only then; `./maya.sh --speed-calibration` measures again.

Engine options, in the config's `"args"`:

| Option | Default | What it does |
|---|---|---|
| `--max-context` | the setup's choice | the context, in tokens |
| `--expert-cache` | `auto` | experts in VRAM: `auto` takes the free VRAM less the reserve; a number caps it |
| `--vram-reserve-mib` | 700 | VRAM left free for the driver, the desktop and other programs |
| `--expert-profile` | `<pack>/expert-profile.bin` | the ranking of every (layer, expert) pair: which start in VRAM, then RAM |
| `--experts-from-gguf` | `auto` | `auto`: the experts from the GGUF (RAM tier, then the file) when the RAM cannot hold them all, else all in RAM; `on` / `off` force it |
| `--mtp` | `<pack>/mtp` | the MTP drafter's folder - always loaded (the engine's server needs it) |
| `--mtp-max-t` | the setup's measurement | `1`: the drafter's drafts off (windows of one token, prompt-lookup drafts only) - where drafting does not measure faster; unset: drafts up to `--spec` |
| `--spec` | 4 | the decode window's tokens (the drafts plus one) |
| `--prefill` | `auto` | the prompt's chunk: `auto` takes the largest the expert cache can lend |
| `--kv` | `int8` (the setup) | the KV cache's format: `int8` (the model card's own llama.cpp line runs q8_0 K / V; the attention takes as long as in FP16, with half the VRAM), `fp16` (exact; the engine's default without the flag, except GLM's: INT8 since v1.1.55), `k8v4` (INT8 K, rotated 4-bit V) or `q4_0` |

| Variable | Default | What it does |
|---|---|---|
| `MAYA_CPU_SENSOR_ROOT` | unset (`/sys`) | an alternate CPU-temperature sensor tree, read before `/sys`; it may hold `class/hwmon` and `class/thermal`, or `hwmon` and `thermal` directly beneath it. Intended for a VM whose host exports or simulates CPU sensors; values read there are trusted. This does not change the AMD GPU's sysfs paths |
| `MAYA_EXPERT_RAM_GB` | unset (what the RAM allows) | caps the experts' RAM tier, in GiB (the dashboard's Models page: Experts in RAM) |
| `MAYA_EXPERT_HEADROOM_GB` | buffered reads: max(6 GiB, 12% of total RAM); direct reads: max(4 GiB, 8%) | overrides the headroom subtracted from available RAM when the automatic expert tier is sized, in GiB. Read once at start; a larger value leaves a smaller expert tier. For example, `MAYA_EXPERT_HEADROOM_GB=12` leaves 12 GiB outside that tier. This is not a process-RSS limit, and the tier does not shrink under later memory pressure |
| `MAYA_EXPERT_STAGERS` | Linux: the reads at once the model's drive serves fastest (2, 4, 8 or 16, measured in ~1 s at the first start on a drive and kept in `~/.config/project-maya/drive-reads.txt`; `MAYA_EXPERT_DRIVE_PROBE=0` skips the measurement); otherwise a quarter of the CPU threads, 2 to 8 | the threads that read a layer's experts from the file while the CPU prepares the layer (their reads overlap); `0`: read one by one when the CPU needs them |

## Hy4-Flash

`./maya.sh --setup --model hy4-flash-maya-xs` (or `--hy4-quant maya-xs`; Windows: `START-MAYA.bat`, or pick
"Hy4-Flash" in the setup's model list) sets up Tencent's [Hy4-Flash](https://huggingface.co/tencent/Hy4-flash) from
Project Maya's own GGUF quants,
[peasantsmith/Hy4-Flash-Maya-GGUF](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF): Hy4-Flash · Maya-XS now
(the model file 44.8 GB, the routed experts in 2 bits), Maya-S (53.0 GB, 2 and 3 bits), Maya-M (68.4 GB, 3 bits) and
Maya-L (89.5 GB, 4 bits) - the setup recommends one by the PC's RAM + VRAM. It checks the PC, picks
the layout and the context that fit the card (4K to 1M: every one that fits its VRAM), downloads the model file and the n-gram
table, builds the pack and the engine by itself and writes `maya-hy4-flash-maya-xs.json`. `--model-dir <folder>` uses
files you already have (checked by size and sha256). The model runs on an engine of its own, `maya-hy4`
(contributed by [@needmorevram](https://github.com/needmorevram), #1040): NVIDIA GPUs (CUDA) from the V100 on, Linux
and Windows, and AMD GPUs (HIP; its AMD build contributed by [@Cass67](https://github.com/Cass67)) on Linux.

**On AMD.** `--backend hip` builds `build-hip/maya-hy4`. On a GPU that shares the PC's memory (Strix Halo / Gorgon Halo) the engine takes what the RAM has available less a headroom for the system - 8 GB, or a tenth of the RAM if that is more (`HY4_RAM_HEADROOM_GB`) - says the figures in one line at its start, and keeps every routed expert in the GPU's memory where the size fits: the model file is not held twice (its file cache is given back as the weights are copied in), and the n-gram table stays on the SSD. Run on a Gorgon Halo (Radeon 8065S, `gfx1151`); Radeon cards (`gfx1100`) by the contributor, with Tencent's Q4_K_M. Tensor parallel on AMD compiles but has not been run. Windows with an AMD GPU: experimental (offered by the setup, not tested by us; [AMD_MAYA.md](AMD_MAYA.md#hy4-flash-under-windows-experimental)) - there a GPU that shares the PC's memory keeps within the memory Windows dedicates to it (`HY4_APU_DEDICATED_GB=<n>`: n GB instead, a test) and within what Windows can still commit less the same headroom, tensor parallel is not taken unless `--tp N` asks for it, and the engine hands the GPU its queued work at the points where the host or another GPU waits for it (`HY4_WIN_SUBMIT=0`: not, for tests).

**Defaults from Tencent's release**: temperature 0.9, top-p 1.0, no top-k; the thinking budget is 32768 tokens; the
prompt is the release's own chat template (inside the GGUF). The loop guard is on, as for every model. The model
thinks at one level or not at all, so the dashboard offers High and Off only:

| `reasoning_effort` | The prompt |
|---|---|
| unset, `high`, or any other level (`low`, `max` ...) | `high` |
| thinking off (`none`) | `no_think` (`chat_template_kwargs: {"reasoning_effort": "no_think"}` works as on the model card) |

**The n-gram table.** Every size shares one file (63.4 GB, Tencent's FP8 table value for value). It stays on the SSD
and is read page by page; it is not mapped into memory in the background (`HY4_EG_POPULATE`, below) and never loaded
into RAM whole. Keep it on an SSD / NVMe, never a hard disk.

**VRAM.** Everything but the routed experts has to fit in VRAM; the experts that do not fit run on the CPU from RAM.
Maya-XS needs about 8.7 / 9.0 / 9.8 GiB of free VRAM at 4K / 8K / 32K context. For a card under about 10 GB the
setup picks the "8 GB" layout by itself (a second model file with smaller attention weights, 43.6 GB; slightly lower
quality): about 6.5 / 6.8 GiB at 4K / 8K, and about 7.0 / 7.1 GiB at 16K / 32K (the engine keeps the context's
cache in 8 bits there by itself: `--kv auto` below). So an 8 GB card that also drives a desktop is offered up to 32K.
The context's cache sits in VRAM alone in this engine, so the setup and the Models page offer every context up to the
model's 1M that fits the cards (Maya-XS at 1M: about 19 GiB, a 24 GB card), never one that does not, and say in one
line when a larger one needs more VRAM. A card with less than about 7 GB cannot run it.

**Pictures** are on wherever the model runs (the setup downloads Maya's vision file, 0.8 GB, unless
`--no-vision`), at the tower's full size (2048 x 2048), 8 GB cards included. The tower's weights stay in the file and
the room a picture takes while it is read (up to 0.8 GB) is lent by the engine's prompt buffers, which are idle
then: no VRAM is kept for pictures, so they cost no context, no cache precision and no expert its place in VRAM
(the engine's start line says `lent by the prompt buffers`). Images on the Models page turns them on or off; the details are under "Pictures" below.

**Drafting with Maya's sizes:** they draft with Tencent's MTP block through the same `--mtp` as below. The sets made
from the public release do not carry the block, so it comes as a file of its own: by default the pre-quantized
`Hy4-Flash-mtp-Q3_K.gguf` (1.69 GB, about 1.6 GB of VRAM, with Q3_K routed experts and Q8_0 matrices; the 7.5 GB
`Hy4-Flash-mtp-BF16.gguf` block, about 4 GB of VRAM, remains available in Maya's repo as an alternative — one file for
every size). The setup puts it in
the model's folder and the pack (`tools/hy4/pack_gguf.py`, `--mtp FILE|none`) indexes it as one more file; the engine
then finds the block as it does in a set that carries it. The setup
turns drafting on where the block fits beside the model's own parts, and leaves it off (and the block
out of the pack) on smaller cards and in the 8 GB-card layout. `--drafting on|off` at the setup, or Drafting on the
Models page, changes it. An answer written with drafting is the answer without it, token for token, on NVIDIA and on
AMD (every size).

**DFly2, where the block does not fit:** every Maya size also has Tencent's DFly2 drafter in its own file
(`Hy4-Flash-Maya-<size>-drafter.dfly2`, 0.7-0.9 GB, from Maya's repo): five small layers that read the model's own
caches and propose up to 5 tokens in one pass, checked by the model like the block's (the same tokens). It takes
about as much VRAM as its file (no prompt work of its own), so the setup takes it where the block does not fit -
12 and 16 GB cards, and 8 GB cards where it still fits (a short context) - on one GPU (`--dfly2`; tensor parallel, or a layer split that
puts its layers away from the head: the model runs without drafts and says why). KV streaming
(`--kv-streaming on --kv-resident N`, also with `--parallel N`) is supported: the ext layers gather their picked rows
from the resident ring and the pinned host; KV spill still runs without drafts. Where both fit, both go into the pack
and the faster of the two on this PC drafts: a short speed calibration measures them once (two loads, about 500
tokens each - at the first start that is not unattended, or `--speed-calibration`, or `--drafting measure` at the
setup) and keeps the faster; until it runs, the size's default (HY4_DRAFT_RULE in maya.py: the faster one where it was
measured). `--drafting mtp|dfly2` at the setup picks one by name (nothing measured), `--drafting on` lets Maya pick;
Drafting on the Models page offers each one the pack has.

**Faster drafting on a small card (opt-in, `--fast-drafting on`):** where the DFly2 drafter has no room beside the
cache's F16 rows at the context chosen (and the MTP block has none either), the setup can keep that context with the
latent cache in 8-bit rows (`--kv q8`), which leaves the drafter its room: faster drafting, slightly different
wording than the default. On an 8 GB card at 8K it decoded about 8-27% faster than the default there. The setup
works this out from the card's free VRAM and the size's plan, and asks where it applies (`--yes`, and
`--fast-drafting off`: the default, F16 rows - Maya's default answers). A setup again keeps the choice; KV cache on
the Models page shows it (Auto or 8-bit). Within that config, drafting on and off give the same tokens.

**Free VRAM under Windows:** Windows keeps part of every NVIDIA card from the programs on it, which nvidia-smi does
not show (an idle RTX 3050 8 GB: CUDA reports 7.0 GB free). So on Windows the setup measures the card the way the
engine does at its start (CUDA's own free figure, in a short separate process) and counts no more than that - its
line "VRAM: Windows keeps part of this card ..." says the figure - so it claims the DFly2 drafter, and asks about
faster drafting, where the engine then really loads it. CUDA's own share of the card, which Windows keeps out of that
figure, is a first guess (0.5 GB) until the engine's first start on the PC measures it for that card: how much less
free VRAM its start's choices hold with, against what the setup's reading saw. The figure is kept in
`data/vram-room.json` for this PC, the card and its driver (a new driver or card is measured again), and from then on the setup's line says
"measured" instead of "estimated"; the Models page counts it too. With a measured figure the setup claims the
drafter by its sums without their safety margin, as the engine then decides (the contexts and the cache's rows keep
theirs). A config on several cards (a layer split or tensor parallel) is measured at its first start on them
together: the engine also says how much less free on every card at once its choices hold with, and each card's share
is kept for that set of cards (a start on one of them alone is measured on its own). Linux and AMD cards are counted
as before.

**Not available for Hy4-Flash yet**: Mac, and AMD on Windows.

The rest of this section describes the engine itself, as contributed, and what it does with a GGUF set that carries
the model's MTP block (Tencent's own Q4_K_M from [AngelSlim](https://huggingface.co/AngelSlim/Hy4-flash-GGUF),
which the setup offers after Maya's sizes): 42 layers; 512 routed experts, 16 a token, and a shared one; MLA attention - 30 sliding-window layers of 512
positions and 12 whose indexer picks 2048 positions in groups of 4 out of the whole context (up to 1M); four
hyper-connection streams; and an n-gram (Engram) table read at 4 layers.

**The setup of Tencent's own Q4_K_M.** `./maya.sh --setup --model hy4-flash-q4_k_m` (run on Linux with NVIDIA RTX 30 /
A100 and newer) builds `maya-hy4`, downloads AngelSlim's Q4_K_M (`tools/hy4/download.json`: pinned to a commit, each
file's sha256 checked; `--model-dir` takes the files you have), builds the pack and writes `maya-hy4-flash.json`:
`--pack`, `--max-context` (32K, 64K, 128K or 256K, and 512K / 1M where the smallest GPU has 20 / 40 GB or more - recommended by the smallest GPU's VRAM, since tensor parallel
keeps the whole cache on every GPU of the group: about 16 KB a token, 9.6 KB in 8 bits) and `--mtp` (`--drafting off`: without). The engine's
other settings keep their defaults; ones added by hand (`--chunk`, `--reserve-gb`, `--tp` ...) are kept by a setup
again. Its sampling is Tencent's (`generation_config.json`: temperature 0.9, top-p 1), its level High. The download
includes the vision tower (AngelSlim's `mmproj-Hy4-flash-bf16.gguf`, 1 GB; `--no-vision`: not downloaded, or
`--vision off` when it is already there). The dashboard's Models page sets drafting, images, tensor parallel (Auto or
Off), the VRAM kept free, the prompt chunk and the CPU lane's threads.

**The pack.** The setup builds it by itself. By hand, `python tools/hy4/pack_gguf.py --model <folder>` writes
`<folder>/maya-hy4/`: the geometry
(`hy4.txt`), the index of the set's tensors (`tensors.txt`: names, types, offsets - no weights are copied), the
n-gram hash (`engram.bin`) and the tokenizer with the GGUF's own chat template. It checks the whole set before it
writes anything; a set still downloading, another architecture or a type the engine does not read is refused.
Of AngelSlim's sets, Q4_K_M is the build run end to end. Q3_K and IQ2-AH use types the same kernels read but have
not been run; the SPARK-4Bit builds (NVFP4) are refused.

**The answers.** With AngelSlim's Q4_K_M, greedy answers are the reference build's token for token on the prompts
compared; over its perplexity tool's logits the KL divergence is the size of the reference's own difference between
two batch sizes (the model is unusually sensitive to rounding).

Tool calls work as GLM's do: every tag token of Hy4's (`<think:..>`, `<tool_call:..>`, `<arg_key:..>`, ...) carries
the template's suffix, and the pack's tokenizer names each by GLM's spelling, so the server reads its answers with
GLM's parser; a turn ends at `<｜hy_end:..｜>`.

**Tensor parallel.** Where two or more GPUs are of one kind (`--tp auto`, the default), every layer runs on all of
them at once: each holds its share of the attention heads, of the dense and shared FFNs' width and a slice of every
routed expert (a block of its width, so the slices of an expert add up to it), and a copy of the small matrices and
the caches. Where the blocks do not go round the GPUs evenly (an expert of Q4_K, Q3_K or IQ2 is 6 blocks, so 4 GPUs
would each hold 2 blocks of every expert for 1.5 used, a third more VRAM and work, and 5 GPUs two thirds more) each
expert stays unsplit on one GPU instead, the layer's experts dealt round the GPUs from the most routed down (the
profile's counts), and an INFO line says so. A layer's two partial sums (its attention's, its FFN's) go through pinned host memory, where the host
adds them in a fixed order, so every GPU's copy of the model's state stays the same bit for bit. The main GPU - the
fastest memory, measured at the load (`--main-gpu` names another) - holds the output head and the MTP block; where it
is not of the group's kind it also computes a share of every layer's routed experts, by its memory's speed against
the others' and as its VRAM allows, from the routing the first member hands it. Where the group cannot hold every
routed expert, each of its GPUs keeps as many of every layer's experts as its VRAM takes (unsplit, the most routed
first by the profile's counts, so a GPU with less room holds fewer) and the others go the CPU lane's way: for a token
the first member's thread computes them on the CPU, and for a prompt chunk of 256 rows or more every member sends its
share of them over PCIe to its own GPU, once for both halves of the chunk. `--tp auto` takes this for a group of 3
GPUs or more where it holds half of the experts or more, `--tp N` wherever the members' own parts fit; a group of 2
keeps the layer split under `--tp auto` (its prompts read faster there) unless `HY4_TP_LANE=1`, and `HY4_TP_LANE=0`
keeps the layer split for every group (the INFO line says what the group would hold); the cache is then in 8-bit rows
where `--kv auto` allows and the MTP block's pass runs in line. With `HY4_HOT=1` (asked for: off by default with
tensor parallel) such a group places its experts at the start by the routing the file holds and trades none during
answers. Where the group cannot hold the model's own parts
and the context's caches (every member keeps a copy), the layer split runs instead, and an INFO line says why.

**Where the experts live.** All of them in VRAM where they fit (about 108 GB with Q4_K_M), on tensor parallel or a
layer split over the GPUs (the head and the MTP block on the main GPU either way). Where they do not, each layer keeps the same share of its experts in VRAM and the others are computed on
the CPU from the model's file (the page cache) while the GPU computes its own - the CPU lane, a thread a physical
core. On a PC of several NUMA nodes each expert's work goes to one node's threads, and a background thread moves
that expert's pages to the node's memory after the load. A prompt chunk's experts that are not in VRAM go either to
the CPU lane or are copied to the GPU, whichever the engine measures faster on this PC (its PCIe against its CPU).
With an expert profile (`--profile`) each layer keeps its most routed experts in VRAM.

**The context.** Only the 12 indexed layers (and the MTP block) keep every position: about 17 KB a token in VRAM
(F16 latent rows and the indexer's pooled keys), so 128K takes ~2.2 GB and 1M ~17 GB - on every member with tensor
parallel. The sliding-window layers keep a ring of their 512 positions and 16K more. `--kv q8` keeps them in 8 bits
instead: the latent's 512 values as int8 in blocks of 32 with an F16 scale and the rotated 64 in F16 (672 bytes a row
against 1152), the indexer's per-position rows and pooled keys in F16 (the reference's own cache type) - about 9.6 KB
a token, the sliding-window rings too. `--kv nvfp4` and `--kv rq4` keep the 512 latent values in 4-bit rows (400 bytes a
row, H256-rotated, the rotated 64 still F16, the indexer's rows F32) - about 6.7 KB a token; they are lossy and strictly
opt-in (the default `--kv auto` never chooses them, and 4-bit answers/wording can differ from F16/q8, not only in the
last bits). `HY4_ATTN_4BIT_FAST=1` turns on the 4-bit warp-register dequantization and Q/O H256 basis-shift paths; the
default is the legacy block-per-row path. `HY4_ATTN_FLASH=1` with `HY4_ATTN_4BIT_FAST=1` (or `HY4_ATTN_FLASH_4BIT=1`)
enables 4-bit prompt flash; `HY4_ATTN_TC=1` keeps the 4-bit token path on the legacy TC kernel. `--kv auto`, the
default, takes F16 wherever the context fits in VRAM with it
and the 8-bit rows where it fits only with them (an INFO line says so) - on one GPU, on the layer split and on tensor
parallel alike: on eight 16 GB members 256K fits only so, on an 8 GB card 16K and 32K. Pictures take no part in
it: their room is lent by the prompt buffers (see "Pictures" below), so the rows are those of a start without
pictures. (Only where a hand-set tiny `--chunk` leaves buffers smaller than a picture's room does the engine add
what is missing, and then pictures go before the rows' precision: F16 rows and the largest picture; 8-bit rows and
it; F16, then 8-bit rows and a smaller picture.) A start that fits with F16 rows is never
changed; `--kv f16`, `--kv q8`, `--kv nvfp4` and `--kv rq4` force one. The setup's fit and the Models page count on the
same choices (auto's F16/8-bit rows and the explicit formats); the engine's log says what it chose. The prompt path
dequantizes the rows a layer's chunk reads into an F16 scratch once; the token path's attention reads the 8-bit rows
directly. Their KL divergence against the reference, F16 rows / 8-bit rows: 0.143 / 0.140 (512-token chunks), 0.200 /
0.193 (2048), 0.239 / 0.256 (4096) - the model moves about this much with any small change of its arithmetic (F32
instead of F16 tensor-parallel sums: 0.10-0.13 against the F16 run itself; the 8-bit rows 0.11-0.15). The rotated
part in 8 bits as well (624 bytes a row) measured 0.223 / 0.260 on the 2048 / 4096 files, so it stays F16. Decode and
prompt speed are the same either way.

**Drafting** (GGUF sets with an MTP block - Tencent's own Q4_K_M - and Maya's sizes with the block's own file
beside them). `--mtp` loads the GGUF's MTP block (any remaining BF16 matrices rounded to Q8_0 at load, already-quantized
tensors such as Q3_K routed experts or Q8_0 matrices loaded as they are; its copy of the output
head for the drafts' top token in Q4_K - only how often a draft holds depends on it) and drafts up to
`--draft` tokens a step; the model checks them in one window, so the tokens are the model's own: greedy answers are
the same with and without it, and with sampling a draft is kept with the model's probability of it. The VRAM plan
counts the room of the drafter the start runs only - none without one, so the routed experts get all of the VRAM -
and a pack with the MTP block and the DFly2 drafter keeps room for the one it runs; an automatic prompt chunk and the
prompts' dense span (`HY4_DENSE_MAX`) are the ones beside that room (they may be smaller than without the drafter:
tensor parallel on eight 16 GB cards at 256K takes 16384 positions with the MTP block, 24576 without - the start line
says both). Within a start, drafts on and off (a request's own) give the same answers. Where a drafter's room would
change more than that - the cache's rows, KV streaming, the GPUs' layout - the start leaves it out and says so ("INFO
the MTP block is not loaded: ..."), and decodes without drafts; `--kv q8` (the 8-bit rows by hand) gives it room on a
card where F16 rows and the block do not fit together.

**`--drafting auto`** (what the setup writes for a Maya size whose pack holds a drafter): the first start on a PC
loads each choice once with its own VRAM plan - no drafting, the MTP block, the DFly2 drafter (one GPU) - and times a
short greedy decode of each on three chat requests in the model's template (192 tokens in all; the first choice reads
them once more untimed before, so no choice pays the disk's first reads of the n-gram table) - before the engine is
ready: a load and a few short answers a choice, roughly one to two minutes in all on one GPU, where part of the model
runs on the CPU then about one minute more for its CPU lane and prompt route (the server says the time left at this
PC's pace after each choice); the fastest is kept (within 2%, the one with less VRAM of its own: no drafting, then DFly2,
then the MTP block) and remembered in `data/hy4-drafting.txt`, per PC, GPUs, model and start options - the starts
after read it and skip the measuring, so they give the same answers. `maya --speed-calibration` measures again.
`--drafting on`: the faster of the drafters (never none); `--drafting off`, `mtp`, `dfly2` (the setup's `--drafting`,
or Drafting on the Models page): that choice by hand, nothing measured - its VRAM plan can differ from the measured
one's, so an answer may be worded slightly differently than with the measured choice.

Measured by the engine's contributor (@needmorevram) on his own PC, with AngelSlim's Q4_K_M set, not with Maya's
files - a 9-GPU NVIDIA PC (an RTX 3090 and eight RTX 5060 Ti on PCIe 3, two Xeon sockets):

| Experts in VRAM | Decode, tok/s | Prompt, tok/s |
|---|---:|---:|
| all, tensor parallel over the eight 5060 Ti (the 3090: head, drafts, a share of the experts), no drafts | 86 | a little above `--mtp`'s |
| ... `--mtp`, greedy (code / chat) | 201-203 / 163 | 1980-1990 (8K) / 1680 (16K) |
| ... `--mtp`, sampled at 0.9 (code / chat) | 182-197 / 142-151 | the same |
| all, layer split (`--tp 0`), no drafts | 33.7 | 450-580 |
| ... `--mtp` (code / prose) | 66 / 55 | the same |
| 75% (layer split) | 24.5 | - |
| 50% (with a profile) | 22.5 | 166 |
| none | 16-17 | 97 |

Tensor parallel there fits up to 128K of context (the 3090 holding a share of the experts frees the others' VRAM);
with `--chunk 2048` (the prompts' speed above) at 128K it needs `--reserve-gb 0.6`.

**A prompt with tensor parallel.** A chunk's rows go through each layer in two staggered halves - one half's sums
through the host while the other half computes - and the sums travel by blocks of rows, in F16 with a power-of-two
factor a row (no overflow; half the bytes over PCIe and through the host's memory; the decode's sums stay F32), the
host adding the parts in F32 in a fixed order on threads of the GPUs' NUMA node, whose memory holds them. The KL
divergence against the reference moves from 0.181 to 0.192 (`HY4_TP_F32=1`: the F32 sums). The MTP block's pass over a
chunk runs on its own scratch and stream of the main GPU, beside the next chunk. After the load the engine runs a
prompt chunk, a token window and a draft once (about 2 s), so the first request does not pay the GPUs' first
launches.

**Pictures.** The pack indexes the vision tower's file when it is in the model's folder (the folder's mmproj GGUF of
this projector, or `--mmproj FILE`; `--mmproj none`: text only), and the engine runs it on the main GPU (`INFO
vision=hy4`). The tower: a SigLIP-shaped encoder (16 x 16 patches, the learned 128 x 128 position grid resampled
bilinearly to the picture's, 27 pre-LayerNorm layers of 1152, 16 heads, tanh-GELU MLPs of 4304), then an RMSNorm, each
2 x 2 block of patches through a strided convolution (4608), an exact GELU and a 1 x 1 convolution to the model's 3072,
and a learned newline row after each row of blocks: a picture of h x w pixels (sides multiples of 32, 4096 to 4,194,304
pixels - the server resizes it, Lanczos, aspect kept) is (h / 32) x (w / 32 + 1) image tokens between its start and end
of image tokens. The weights stay in host memory (the pack's mapping); a picture copies them in a layer at a time and
takes up to 0.8 GB of the main GPU while it is read, which the plan keeps free (the expert share there is sized
without it). Attention runs in blocks of query rows (128 MB of scores at a time), its products in TF32
(`HY4_VISION_F32=1`: F32), the MLP 4096 rows at a time. Against the reference build's encoder (on the CPU) the rows
differ by about 0.4% (relative), cosine 0.99999. An image token's position takes its picture's row instead of the
token's embedding (the MTP block's too) and has no Engram lookup (a later token's n-gram pads it), as in the reference.
The state is shared with the next request only where the same picture sits at the same place. On an RTX 3090:
1024 x 768 (792 tokens) in about 0.25 s, 2048 x 2048 (4,160 tokens) in about 5.4 s - there attention over all 16,384
patches is most of it. `maya-hy4 --pack <pack> --encode-image FILE.rgb --size WxH --dump-image OUT [--gpus I]` runs
the tower alone (raw RGB in, F32 rows out). A quantized mmproj file is read too (Maya's: the layers' matrices in Q8_0,
F16 where a row is no multiple of 32): those matrices are made BF16 as a layer is copied in, and its rows are within
cosine 0.99996 of the BF16 file's. A picture's room is never resident: a picture is read before its prompt, when the head GPU's prompt buffers are idle,
so the tower works in them (one allocation: 1.0 GB at the 8 GB layout's 256-token chunk, 3.6 GB at 1,024 tokens; the
largest picture takes 0.83 GB) and the bytes it used are zeroed afterwards. Nothing is kept free for pictures, the
experts are placed as with `--vision off`, and text answers are the same with pictures on or off. On an RTX 3050
8 GB with a desktop on it the largest picture (2048 x 2048) is read at every context from 4K to 32K (before: scaled
down to 1.77 million pixels at 8K and 512 x 512 at 32K). Where buffers are smaller than a picture's room (a hand-set
tiny `--chunk`) the engine makes them longer by what is missing, or reads the largest picture they hold and says
the size (`INFO pictures up to N pixels on this GPU`, and `vision_max_pixels` to the server, which resizes to it).
`INFO vision=hy4 ... vision_room=chunk vision_room_mib=N` tells the server where the room comes from. `--vision
off` loads no tower; `--vision on` asks for it by name and stops with an error where it does not load.
`HY4_VISION_LEND=0` keeps the room free between pictures instead (the earlier behaviour).

**KV streaming and KV spill (Hy4-Flash).** The 12 indexed layers (and the MTP block) keep one cache row a position,
but a token's attention reads only the 2,048 positions its indexer picks. `--kv-streaming auto` (the default) keeps
the newest 32,768 positions' rows in VRAM and every position's row in pinned RAM where the context does not fit in
VRAM otherwise; with `HY4_KV_MORE=1` (opt-in) also where it fits but not every routed expert does and the freed VRAM
gives every layer more experts (DFly2 drafts can run here too: its ext layers gather the picked rows from the streamed
ring and pinned host; KV spill still turns the drafter off). Nothing is read from RAM until a
conversation passes the 32,768 positions, and the rows read are the same bits, so the answers are the ones of the
same placement without streaming. `--kv-streaming off` keeps every row in VRAM, `on` streams wherever the context is
larger than `--kv-resident N` (default 32768). Where the RAM does not hold every position's row either,
`--kv-spill auto` (the default) keeps the newest positions' rows in RAM and writes the others to a file on a drive
(`--kv-spill-dir D`, default the model's directory; deleted when the engine stops); a token's picks that are on the
drive only are read from it before its attention (the same bits). The start measures the drive once and refuses a
drive that reads slower than 10 MB/s in 4 KB pieces one at a time (a hard disk; an NVMe reads about 50). `--kv-spill off` never uses a drive; `on` asks for
it where the context is streamed.

**Restore points (Hy4-Flash, opt-in).** The 30 sliding-window layers keep their rows in rings of the last 16,896
positions (the 512 of the window and `HY4_RING_SLACK`'s 16,384), so a prompt that leaves the conversation further back
than that - an agent client that compacts its history, or rewrites an early message - is read again from 0.
`--snap-every N` (off by default; a multiple of 4, at least 512) copies what a read from N, 2N, ... needs that the rings
write over later - the sliding-window layers' rows of the 512 positions before it and the trunk's state a position
before (the MTP block's first input) - to pinned RAM as the conversation passes the point, and such a prompt is read
from the latest point at or before where it leaves the conversation (`maya hy4 serve: restore point P of S shared
tokens`). The indexed layers' and the MTP block's caches keep a row a position, so a point needs nothing of them. A point
is kept only while the conversation still starts with its tokens (checked by a hash of them before it is used). The
start says the size (`INFO restore points: every 2048 positions, 10.3 MB each in pinned host memory (1.32 GB at the full
context)` with `--kv q8` at 262,144 tokens). The rows put back are the bits the read wrote; the positions after the point
are read as a continuation is, so where a prompt's kernels depend on the chunk's shape (the indexer's tensor-core scores,
`HY4_IX_GEMM`) a word can differ from a read from 0, as it can after any reuse. With tensor parallel, the DFly2
drafter or the start's restore points are kept out and the start says so; KV streaming also keeps restore points
out, but no longer turns the DFly2 drafter off.

Engine options, in the config's `"args"`:

| Option | Default | What it does |
|---|---|---|
| `--pack` | - | the pack's folder (`<model folder>/maya-hy4`) |
| `--max-context` | 32768 | the context, in tokens (rounded up to a group of 4); `0`: the model's 1M |
| `--gpus` | every GPU the config gives | the GPUs, in order |
| `--tp` | `auto` | tensor parallel over this many GPUs of one kind; `auto`: the largest group of one kind when it holds the model and the context, else one GPU fewer (the one left out holds the head, the drafts and a helper's share of the experts), down to 2, else the layer split; `0`: the layer split |
| `--main-gpu` | the fastest (measured) | the GPU for the output head and the MTP block, an index into `--gpus` |
| `--layer-split` | `auto` | the layer split: the layers a GPU holds, comma-separated (`auto`: by each GPU's free VRAM) |
| `--reserve-gb` | 0.75 | VRAM each GPU keeps free beyond the plan, in GB of 10^9 bytes (4 = 3815 MiB; 4.295 = 4096 MiB) |
| `--chunk` | `auto` | prompt tokens a forward takes at most. `auto` (no `--chunk`): the engine's plan takes the largest of 4096, 2048 and 1024 at every start whose plan comes to what 1024's does - the same layout (tensor parallel stays tensor parallel), the same rows of the cache, pictures as large; where a larger chunk would cost one of these, the next smaller is taken (`INFO prompt chunk: N tokens`). Larger chunks read long prompts faster: a chunk has a fixed cost, and the experts that are not in VRAM are sent to the GPU once a chunk. What it costs: about 1.2 GB of VRAM for every 1024 tokens of chunk on each GPU that runs layers (about 3.5 GB more at 4096 than at 1024; with `--mtp` on tensor parallel as much again on the head's GPU for the block's own pass, where that fits - else the pass runs in line, said). On a PC whose routed experts do not all fit in VRAM that room holds fewer of them, so more are computed on the CPU while the model answers. `--chunk N` sets one by hand (the setup and the Models page keep it); a chunk given by hand that tensor parallel cannot hold falls to the layer split, as before. The chunk changes the prompt's rounding (as `--prefill N` does for GLM): the same chunk gives the same answers, another chunk can give another greedy answer |
| `--vram-experts` | 1 (as many as fit) | the share of each layer's routed experts kept in VRAM, 0 to 1; the rest run on the CPU lane |
| `--cpu-threads` | one a physical core but the first | the CPU lane's threads besides the calling one |
| `--profile` | - | an expert profile (uint32 routings, [layers][experts]): each layer's most routed experts are the ones in VRAM |
| `--profile-out` | - | where the routings counted in this run (with `--profile`'s) are written, after each request |
| `--mtp` | off | the MTP block drafts tokens, the model checks them (the same tokens) |
| `--dfly2` | off | the pack's DFly2 drafter drafts tokens instead (one pass a round, one GPU), the model checks them (the same tokens) |
| `--draft` | 3 (`--dfly2`: 5) | drafts a step at most (with `--mtp`, `--draft-more` may add to them) |
| `--draft-floor` | 0.55 (`--dfly2`: 0.8) | the drafts end at one the drafter gives less than this probability |
| `--draft-more` | 1 | with `--mtp`: drafts a step may add beyond `--draft` - one for every `--draft-streak` steps in a row before it whose drafts were all kept, while every draft of the step so far and the added one are at least `--draft-sure` sure. Where the added drafts stop being kept (fewer than half of the recent ones), they are left out for a while, twice as long each time. A step's token and its drafts stay within 16 positions. `0`: `--draft` at most (the DFly2 drafter: none added) |
| `--draft-sure` | 0.8 | with `--draft-more`: the block's probability each draft of the step needs before one more is drafted |
| `--draft-streak` | 1 | with `--draft-more`: the steps in a row with all their drafts kept that an added draft needs (`0`: none) |
| `--eos` | the GGUF's | the token ids that end an answer |
| `--kv` | `auto` | the latent cache's rows: `f16`, `q8` (8 bits: 58% of the VRAM a position), `nvfp4` or `rq4` (4-bit latent rows: 400 B a row, H256-rotated, the rotated k_pe part F16, the indexer's rows F32; strictly opt-in and never chosen by `auto`), or `auto` - F16 where the context fits in VRAM with it, the 8-bit rows where it fits only with them (any layout: one GPU, the layer split, tensor parallel). 4-bit latent rows are lossy: answers and wording can differ from F16/q8 |
| `--snap-every` | 0 (off) | restore points every N positions (a multiple of 4, at least 512): a prompt that leaves the conversation where the rings no longer reach is read from the latest one before it instead of from 0 (above) |
| `--vision` | on when the pack has the tower | `off`: text only, and no room kept for pictures on the main GPU; `on`: an error when the pack has no tower |
| `--images` | - | with `--ids`: a pictures file (the server's GENI file, `MMI1`) for the prompt's image spans |

A request's `spec` (0 / 1) turns the drafts off or on for it.

| Variable | Default | What it does |
|---|---|---|
| `HY4_LANE_WAITS` | on | the CPU lane's waits as a set: `1` the measured ones (the three variables below at their defaults), `0` the plain ones (a 3 ms spin, no polling, the engine's thread not pinned). The measured waits keep the lane's CPU cores busy through a whole answer: decoding is faster, and the CPU runs hotter while the model answers - `HY4_LANE_WAITS=0` (in the config's `env`, or the Models page's environment box) turns them off |
| `HY4_LANE_SPIN_US` | measured | the CPU lane: how long its threads spin for the next layer before they sleep, in microseconds - measured: 3 ms at least and twice the longest gap between two layers seen lately (a sleeping thread comes back late on some PCs); `0`: asleep at once |
| `HY4_LANE_WARM` | off | `1`: the CPU lane on a PC of one NUMA node - after the load a background thread reads the lane's experts into the engine's memory when the free RAM (file cache included) holds them all, so later answers do not pay each expert's first read (or the disk after a cold start); it takes a minute or two and slows an answer beside it a little meanwhile |
| `HY4_LANE_PIN_CALLER` | on | the CPU lane: the engine's own thread stays on the core the lane's threads leave free; `0`: wherever the system runs it |
| `HY4_EV_POLL_US` | 2000 | the CPU lane: how long the engine polls for a layer's routes before it sleeps on the GPU's event; `0`: asleep at once |
| `HY4_Q4X` | measured (`2`) | the CPU lane on a model of IQ2_XXS experts: its most routed CPU experts re-coded at 4 bits a weight in spare RAM between answers - the same bits as the file's rows, about twice as fast an expert on a CPU bound by its arithmetic. `2` (unset): kept only when this PC runs them faster (a probe at the start, then - once the copies are made and the lane's experts are warm - the answers' lane calls timed in turns with and without them, window by window until two agree; the engine prints its verdict). The engine remembers that verdict once per PC, model and lane-kernel build in `data/hy4-cpu-lane.txt` (`HY4_Q4X_FILE` names another file): the next starts build the copies untimed, or none at all; new lane kernels are measured again, and `--speed-calibration` measures again (`HY4_Q4X_MEASURE=1`; `HY4_Q4X_PROBE=0` times them even where the start's probe found them not faster); `1`: always, untimed; `0`: never |
| `HY4_Q4X_GB` | the free RAM, a quarter of the RAM at most | the RAM the 4-bit copies take at most, in GB |
| `HY4_LANE_NT` | 32 | the CPU lane: a prompt's tokens an expert's weights are read once for (1-64) |
| `HY4_LANE_SMALL_FAST` | off (`1`: on) | the CPU lane, single-token decode with 1-4 missed experts: uses 32-row chunks and limits worker wake-up/dispatch to the NUMA nodes holding those experts (and only as many workers as items), avoiding cross-socket cache-line contention on large multi-socket CPUs; same arithmetic and output bits |
| `HY4_RAM_HEADROOM_GB` | max(8, a tenth of the RAM) | a GPU that shares the PC's memory (Strix Halo / Gorgon Halo, Linux): the memory (GB) the engine leaves the system and the other programs - what the RAM has available beyond it is the model's |
| `HY4_LANE_WAVE` | off | `1`: Hy4 single-token CPU lane with 5-16 expert groups. Try aligned 96-, 64- or 32-row jobs only when they reduce the estimated work of the busiest worker. The 1-4 group `HY4_LANE_SMALL_FAST` path and Ling are unchanged. |
| `HY4_VISION_F32` | off | the vision tower's attention products in F32 instead of TF32 (a little slower where TF32 is faster) |
| `HY4_TP_HELPER` | by speed | tensor parallel: `0` no expert share for the GPUs outside the group; `k`: k slices each (as their VRAM allows) |
| `HY4_TP_EXPERTS` | by the blocks | tensor parallel: `unsplit` every routed expert on one GPU, `slices` a slice of every expert on each GPU; unset: unsplit where the slices would hold a tenth or more of zero blocks (4 or 5 GPUs with 256-value blocks) |
| `HY4_TP_LANE` | on for 3+ GPUs | where the group cannot hold every routed expert, `--tp auto` takes tensor parallel with the CPU lane for a group of 3 GPUs or more (where it holds half of the routed experts or more) and keeps the layer split for a group of 2; `1`: a group of 2 takes it too; `0`: the layer split for every group |
| `HY4_TP_MIXED` | off | tensor parallel over GPUs of different kinds (their copies of the state may drift apart) |
| `HY4_TP_DOWN` | on | `--tp auto`: where the largest group does not hold the model and the context, groups of one GPU fewer down to 2 are tried before the layer split (an INFO line says so). `0`: the largest group or the layer split, as before |
| `HY4_DENSE_MAX` | picked at the start | prompts: up to how many earlier positions the 12 indexed layers' attention runs on the tensor cores (one FP16 product over every earlier key, the indexer's picks kept by a mask) before it goes to the gathering kernel the token path uses. Both read the indexer's same picks, so the limit moves no pick - only how a token's attention is summed (answers can differ in the last bits, as between two prompt chunks). The tensor-core path's time grows with the positions, the gathering kernel's does not: on Tesla V100s they cross at about 24,000. At every start the engine takes the largest of 24576 / 16384 whose buffers (about 215 MB a GPU for 24576, a third of that on a tensor-parallel member) fit the plan without costing the layout, the cache's rows, the pictures, the MTP pass's own scratch, the output head's rows over the members (`HY4_TP_HEAD`) or a routed expert its place in VRAM, on GPUs with tensor cores (compute capability 7.0 and later), and 8192 otherwise; its start line says which (`INFO prompts: the indexed layers' attention on the tensor cores up to N positions`). The span is the one beside the room of the drafter the start runs: where that room shortens it, the drafter still loads and the line adds the span without it (`(beside the MTP block's room: 24576 without it)`). So GPUs that hold every expert (tensor parallel, a layer split with room) take a longer span, and a card that holds a part of the experts beside the CPU lane keeps 8192 - its decoding and its answers stay as they were. `HY4_DENSE_MAX=N` tries N alone (up to 65536; it is taken where the plan holds it, also where it moves some experts from the VRAM to the CPU lane: on one Tesla V100 a 16K prompt read 7% faster with 24576, with 1.5% fewer experts in VRAM); `HY4_DENSE_MAX=8192`: as before v1.1.68 |
| `HY4_VISION_LEND` | on | `0`: a picture's room is not lent by the prompt buffers - it is kept free on the main GPU between pictures and allocated for each (the earlier behaviour; for comparisons) |
| `HY4_KV_MORE` | off | `--kv-streaming auto`: `1` streams also where the context fits but the freed VRAM gives every layer more routed experts (opt-in: a long prompt read ~1% slower on a V100) |
| `HY4_KV_SPILL_RES`, `HY4_KV_SPILL_SLOTS`, `HY4_KV_SPILL_MIN_MBS` | by the RAM; 32768; 10 | KV spill: the newest positions whose rows stay in RAM; the rows a layer's read may bring from the drive at once; the slowest drive (MB/s in 4 KB reads) auto takes |
| `HY4_PSTREAM` | off (`1`: on) | a PC whose GPU holds only some of a layer's routed experts: the others (the CPU lane's) copied into pinned RAM at the start (the start's log says how much and how long); a prompt chunk of `HY4_PSTREAM_MIN_T` tokens (1024) or more streams them to the GPU in passes through two staging buffers, each pass's copy beside the pass before it, and the CPU lane reads the copies instead of the model's file. One GPU, no tensor parallel, not with `HY4_FETCH`; off by itself where the RAM is short (`HY4_PSTREAM_HEAD_GB`: more RAM kept free, 10% of the total or 4 GB at least). The prompt chunks' answers may differ from the other route's in the last places, as between the two routes of `HY4_ROUTE`. `HY4_PSTREAM_VERIFY=1`: the copies checked against the file at the engine's end. `0`: off |
| `HY4_TP_PSTREAM` | off (`1`: on) | tensor parallel (`--tp N`) with CPU lane: pre-copy each GPU rank's non-VRAM routed experts at startup into NUMA-local pinned RAM (respecting `RLIMIT_MEMLOCK` and `HY4_PSTREAM_HEAD_GB`), and stream prompt chunks (`T >= 256`) directly from pinned RAM via coalesced async H2D DMA instead of spawning per-layer CPU bounce threads; requires no `profile_out` and no `HY4_FETCH`; `HY4_PSTREAM_VERIFY=1`: verify TP pinned copies on teardown; `0`: off |
| `HY4_TP_PSTREAM_MAX_GB` | `0` (no cap) | tensor parallel with `HY4_TP_PSTREAM=1`: limit the pinned expert payload across ranks in decimal GB (up to nine fractional digits). In layer order, pin all streaming ranks of a layer if they fit, otherwise use bounce buffers for it and try the next layer. RAM headroom still applies. Unset, empty, zero or invalid values leave the pool uncapped. Expert math is unchanged. |
| `HY4_TP_PSTREAM_ASYNC` | off (`1`: on) | tensor parallel with `HY4_TP_PSTREAM=1`: use a dedicated non-blocking DMA stream (`gp.ps_s`) and routing/completion events (`gp.ps_ev_route`, `gp.ps_ev_done`) to overlap non-rank-0 routing D2H and coalesced pinned-RAM H2D copies with resident VRAM `experts_sets()`, and skip the blocking `cudaStreamSynchronize(gp.s)` on the last pass while guarding host `pmap_h` reuse via `gp.ps_ev_done`; bit-identical to `HY4_TP_PSTREAM=1`; `0`: off |
| `HY4_ROUTE` | by the rates measured once on this PC | a PC whose routed experts are not all in VRAM: where a prompt chunk's other experts are computed - streamed to the GPU or on the CPU lane. The two routes sum a token's experts in another order, so the engine does not pick by the moment's timings: it picks per layer and chunk by two rates this PC measured once (the lane's time an expert-token, each GPU's streaming time a MB) - the same prompt takes the same routes and gives the same tokens from start to start. Not yet measured: the first start's prompt chunks take the two routes in turns, timed once the lane's experts are warm, until two windows agree (its log says `prompt route: ...`); the rates are remembered per PC, GPUs and driver, model, layout (each layer's VRAM experts, the chunk) and lane kernels in `data/hy4-prompt-route.txt` (`HY4_ROUTE_FILE` names another file; without one: beside `HY4_Q4X_FILE`, else beside `--profile`); a new layout or new lane kernels are measured again, and `--speed-calibration` measures again (`HY4_ROUTE_MEASURE=1`). `stream` or `lane` pins the route (runs and builds compare token for token) |
| `HY4_MEASURE`, `HY4_MEASURE_IDS`, `HY4_MEASURE_S` | on, with the server's text, 300 | the first start on a PC: what `HY4_Q4X` and `HY4_ROUTE` would measure while the first answers read their prompts (2.5-3x slower then) is measured before the engine says READY - on `HY4_MEASURE_IDS`, a file of token ids (the server writes this install's `docs/SETTINGS.md` and `README.md` in the model's tokens into `data/hy4-measure-ids-<tokenizer>.txt` once), with the same timing code: a prompt chunk and 64 tokens give the routing counts the 4-bit copies are made by, then the text goes on a token at a time until the copies' turns decide, then it is read in chunks of the prompt's size until the route's windows agree. The log says `measuring this PC once ...` and `measured this PC once in N s ...`; both results are remembered as before, so the starts after skip it, and the first answer then reads its prompt by the rates the later starts use (the same tokens as theirs). Only where the results are remembered (a data folder named); `HY4_MEASURE=0`, no file, or not decided within `HY4_MEASURE_S` seconds: the answers measure the rest, as before |
| `HY4_LAST_ALONE` | on | `--serve`: a prompt's last token is read alone on the token path after the rest, as a repeat of the request (its prompt in the caches) reads it - the first answer and every repeat begin from the same row (one extra step a new prompt), on every layout. `0`: off |
| `HY4_PP` | off | a layer split over exactly two GPUs (the first GPU's layers a prefix of the trunk, the head and the MTP block on it): `1` reads a prompt of two chunks or more as a two-stage pipeline - one host thread queues GPU 0's layers (and the head) of chunk k while a second queues GPU 1's layers of chunk k-1, so GPU 0 reads the next chunk while GPU 1 reads the current one. Every kernel reads the inputs it reads in the serial loop and each GPU's stream keeps its work in the serial loop's order, so the tokens are the same bit for bit (checked at the deterministic settings with `HY4_LOGIT_HASH`, or `--kld`/`--kld-save` + `cmp`). It runs only when: not tensor parallel, exactly two GPUs total, no vision tower loaded, no KV spill, no picture, both GPU-to-GPU directions chose a tested peer/driver copy (not host staging - PP has no host-staged hand-off), the prompt route's rates are known (not being measured), the 4-bit lane copies are settled (`HY4_Q4X=0` to allow it at once) and the extra buffers fit. One `INFO PP: on (...)` / `INFO PP: off (<reason>)` line at the load says which; a pipelined forward prints `PP: forward n=<n> chunks=<N> pipelined, <ms> ms`. It adds about 192 MB of VRAM on the head GPU (`hx`, one chunk's trunk output) plus stage-1 pinned host buffers. `HY4_NO_WARMUP=1` returns before PP is set up, so PP stays off with **no** `INFO PP:` line (use the warm-up on). Unset: serial behaviour retained (only `sh[0]` allocated/used) |
| `HY4_PP_KEEP_MB` | 256 | `HY4_PP=1`: the VRAM headroom (MB) kept free on the head GPU **beyond** `hx` - PP needs `free >= hx (~192 MB) + this`, else it stays off with the figures in its INFO line. Lowering it reduces the headroom asked for; it does not shrink `hx` |
| `HY4_LEND` | off (`1`: on) | a PC whose GPU holds only some of a layer's routed experts: between prompts a GPU's prompt buffers (the one block a prompt chunk works in, about 1.2 GB per 1,024 tokens of `--chunk`) sit idle but for a token window's few. With `1` the rest of that block holds more of the GPU's layers' routed experts - the most used ones the CPU lane would run (by `HY4_HOT`'s scores, else the profile's counts) - so a token runs them on the GPU. A prompt of more than a token window (16 tokens) first takes them all out of use and frees the room its chunk needs (a short prompt frees only the least used few); after it the kept ones come back and the freed room is filled again from the model's file, by background threads during the answer (`HY4_LEND_THREADS`) and the rest at the request's end. The experts the GPU runs change only between requests, as with `HY4_HOT`: an answer runs on one placement. The start says `INFO lend: CUDA<n> lends <x> GB (<k> experts)`, or `INFO lend: off (<reason>)` where it does not lend: with the GPU fetch (`HY4_FETCH`, which owns the slots), tensor parallel, helper split (`HY4_SPLIT_HELPER` / `HY4_HS_HOST`), `--parallel N` (`N > 1`), the DFly2 drafter, `HY4_KV_GROW` (it renumbers the experts' slots between answers, which would leave the lent ones pointing at the wrong slots), the MTP block loaded (unless `HY4_LEND_MTP=1`), `--chunk` at the token window, or every expert in VRAM. It works beside `HY4_HOT` (a lent expert counts as one in VRAM; no expert is held twice), `HY4_PSTREAM`, `HY4_PP`, 4-bit KV (`--kv nvfp4`/`rq4`), streamed KV, and pictures (a picture frees the room it needs first). An expert that moves between the VRAM and the CPU lane changes the answers' last bits, so answers can differ from those with it off (as with `HY4_HOT`); unset or `0`: nothing is made and nothing changes |
| `HY4_LEND_MTP` | off | with `HY4_LEND=1` and the MTP block loaded: `1` lends beside it - the block's passes between prompts go in pieces of the token window's 16 rows, the room its buffers have then. Unset, the MTP block keeps lending off (its INFO line names this switch) |
| `HY4_LEND_NOSTAGE` | 512 | `HY4_LEND=1`: a prompt of up to this many tokens (and under a full `--chunk`) is read without the staging slots - its experts outside VRAM run on the CPU lane, none streamed - so a short turn frees little more than the token window's buffers. A chunk `HY4_PSTREAM` streams keeps the slots whatever its size |
| `HY4_LEND_THREADS` | 2 | `HY4_LEND=1`: the background threads a GPU that copy the freed room's experts back from the model's file during the answer |
| `HY4_LEND_ASYNC` | on | `HY4_LEND=1`: `0` copies the freed room's experts back before the prompt's call returns, so its answer runs on them (a longer wait for the first token); on: in the background during the answer, the rest at the request's end, and the next request runs on them |
| `HY4_LEND_LOG` | off | `HY4_LEND=1`: `1` logs the records at the start, and each prompt's and each picture's carve (what it kept and freed), each refill and when it was published |
| `MAYA_HY4_LEND_FAULT` | off | a test knob for `HY4_LEND`: `once` makes the first copy a background copier thread issues fail, once a run (its expert is copied again in line between requests, as after any failed copy); `always` makes every refill copy after the load's first fill fail, the background ones and the in-line ones. A copy that fails in line (between requests, or at a prompt's end with `HY4_LEND_ASYNC=0`), or background copies that fail three requests in a row, turn lending off for the rest of the run: one line on stderr, the lent experts back on the CPU lane, the prompt buffers as without `HY4_LEND`. So with `HY4_LEND_ASYNC=0` (no copier threads) `once` never fires, and the first failed copy - `always`'s first - turns lending off |
| `HY4_DRAFT_FILE`, `HY4_DRAFT_MEASURE` | the data folder's `hy4-drafting.txt`; off | `--drafting auto` / `on`: where the drafting measured once on this PC is remembered (the server's data folder; the engine alone: beside `HY4_Q4X_FILE` or `--profile`, else not measured - the MTP block drafts); `HY4_DRAFT_MEASURE=1` measures again (`maya --speed-calibration` drops the file). `HY4_DRAFT_TOKENS` (192), `HY4_DRAFT_ROUNDS` (3), `HY4_DRAFT_PROMPT` (512), `HY4_DRAFT_TIE` (0.02): the timed decode, its prompts, their length, the tie |
| `HY4_FETCH` (`--gpu-fetch`) | off | decode: the routed experts VRAM does not hold copied into pinned RAM, and the GPU fetches the ones a token routes to it itself. `gpu`: all of them on the GPU; `mix:K`: each token's first K others a layer on the GPU, the rest on the CPU lane; `lane`: the CPU lane alone (no copy); `auto`: the three timed once at the first start on the same tokens and the fastest kept (the lane unless another is 3% faster), remembered per PC (`HY4_FETCH_FILE`; `HY4_FETCH_MEASURE=1` or `--speed-calibration` measures again); a lane verdict gives the copies back at once. `HY4_FETCH_GB`: the most RAM the copies take |
| `HY4_LANE_RESERVE`, `HY4_LANE_RESERVE_CORES` | auto | the CPU lane of the size the engine picks (12 cores or more): a few cores (min(4, cores / 8)) left out of its threads only while other programs keep the PC busy (measured, with hysteresis), so a busy PC's lane does not wait for a core it shares; `1`: always left out; `0`: never; `_CORES`: how many |
| `HY4_ATTN_WMMA`, `HY4_IX_WMMA` | on for RDNA 3 / 3.5 (gfx11) | AMD, prompts past 8,192 positions: the indexed layers' attention over the picked keys (`ATTN`) and the indexer's scores (`IX`) on the matrix cores (WMMA). `0`: the earlier kernels; `HY4_ATTN_WMMA=1`: RDNA 4 (gfx12) too |
| `HY4_RDNA_FUSED`, `HY4_FUSED_MIN_T` | off; `256` | AMD RDNA 3 / 3.5 / 4 (HIP builds only): `HY4_RDNA_FUSED=1` runs prompt routed expert sets of at least `HY4_FUSED_MIN_T` tokens (default 256) on the fused int8 matrix-core kernels (`1536 x 1536` shape, supported IQ/Q2 formats). Activations are rounded to int8 per 32 values, so answers can differ slightly in the last bits; unset or `0` keeps the default path |
| `HY4_ATTN_WIN_WMMA`, `HY4_ATTN_WIN_F16`, `HY4_ATTN_WMMA_G` | off; off; auto | AMD RDNA 3 / 3.5 / 4 (HIP builds, F16 or Q8 KV only): `HY4_ATTN_WIN_WMMA=1` runs a prompt chunk's sliding-window attention in one WMMA launch instead of sub-batched GEMMs. `HY4_ATTN_WIN_F16=1` uses single F16 queries and probabilities (halves WMMA products, may change last bits). `HY4_ATTN_WMMA_G=1` or `4` overrides the groups of 16 heads per block (4 stages window tiles once across all 64 heads). Falls back cleanly on 4-bit KV (`nvfp4`/`rq4`) and non-RDNA GPUs |
| `HY4_IX_GEMM`, `HY4_IX_GEMM_FROM` | `16` on NVIDIA, `0` on AMD; from 8,192 positions | prompts: the indexer's scores past the given position count as FP16 (`16`) or F32 (`32`) products on the tensor cores instead of the token kernel; `0`: the token kernel as in v1.1.68. The picks are the same except where two scores at the threshold are a rounding apart |
| `HY4_SPARSE`, `HY4_SPARSE_SUB`, `HY4_SPARSE_FRAC` | on where the tensor-core span is tried (NVIDIA), `0` on AMD | prompts: the indexed layers' attention past the dense span gathers the rows the neighbouring tokens pick once and runs the dense products over those rows alone (each token's own picks kept by a mask); `0`: the gathering kernel as before. `_SUB`: the tokens a gathered piece; `_FRAC`: the share (percent, 75) of the dense span's rows under which the gathered rows are taken inside the span (`0`: the span's own dense path there) |
| `HY4_IX_SPLIT`, `HY4_IX_SPLIT_FROM` | on with tensor parallel on NVIDIA below 65,536 pools; from `g.ix_top_k` positions | tensor parallel, prompts: each GPU scores and picks its share of a chunk's sub-batches and the cards swap the picks (16-bit historical pool numbers) instead of every GPU doing all of it. Explicit `HY4_IX_SPLIT=1` also admits exactly 65,536 aligned pools (256K at `KP=4`); larger contexts do not split; `0`: off |
| `HY4_LAT16` | off | prompts: a chunk's latent rows rounded to F16 once a layer for the routed experts' gate / up sets, whose tensor-core tiles then load 8 values at once instead of rounding the F32 rows in every block (the same `__float2half_rn`: the same bits, the same tokens). One F16 buffer of the chunk's latent rows more a GPU (25 MB at `--chunk 8192`); not taken with tensor parallel. On an RTX 3090 + RTX 3080 layer split with a quarter of the experts in VRAM, 32K / 41K / 58K prompts read 2.3% faster. `1`: on |
| `HY4_EG_RANDOM` | on (Linux) | the Engram table's mapping is marked random access, so a lookup's page fault reads only its own page instead of the kernel's read-around (which pushed the CPU lane's experts out of RAM). The same rows, the same tokens. `0`: the kernel's default |
| `HY4_EG_THREADS` | auto | The first caller creates the shared `eg_crew` for prompt embeddings and Engram gathers, including short-window `O_DIRECT` batches with at least four misses when parallel reads are allowed. A positive decimal sets its size, capped at 64 and `Lane::cpus()`. Unset, zero or invalid keeps the original automatic size. `HY4_EG_SERIAL` still suppresses parallel embeddings when present and parallel gathers when nonzero. |
| `HY4_EG_WILLNEED` | on (Linux) | the Engram rows a token window or a prompt chunk will read have their pages asked for first, all at once, so a cold table is read side by side instead of one page after another. The same rows, the same tokens. `0`: as before |
| `HY4_ATTN_TC`, `HY4_ATTN_FLASH`, `HY4_SOFTMAX_WARP`, `HY4_ATTN_PAD8` | off | NVIDIA Volta and newer: the attention on the tensor cores - a token window's (`HY4_ATTN_TC`), a prompt's in one pass (`HY4_ATTN_FLASH`), a warp a row softmax (`HY4_SOFTMAX_WARP`) and the keys padded to a multiple of 8 (`HY4_ATTN_PAD8`). Faster prompts and decode on a V100; the answers can differ in the last bits. `1`: on |
| `HY4_ATTN_4BIT_FAST` | off | 4-bit latent cache (`--kv nvfp4` / `rq4`) fast paths: warp-register dequantization and Q/O H256 basis shift for the token/prompt attention and `kv_deq`. `1`: on; off keeps the legacy block-per-row 4-bit path (F16/q8 unaffected) |
| `HY4_ATTN_FLASH_4BIT` | off | 4-bit prompt flash override (`--kv nvfp4` / `rq4` with `HY4_ATTN_FLASH=1`): when unset it follows `HY4_ATTN_4BIT_FAST`; `0` disables 4-bit flash only (4-bit fast token paths stay on). 4-bit flash is always the fast path; `attn_tc_kernel` 4-bit remains legacy |
| `HY4_KV_GROW` | off (`1`: on) | one GPU, the latent cache in VRAM (no KV streaming, no tensor parallel): between answers the cache's room past the conversation (and 16,384 more positions) holds the layer's most routed experts of the CPU lane; a window that would write a row inside that room first gives the slots back (no copies), so the cache still holds every position. The experts in VRAM change between answers only, but an expert that moves between the VRAM and the CPU lane changes the answers' last bits, so answers can differ from those with it off |
| `HY4_STREAM_PIPE` | off (`1`: on) | prompts with experts streamed from the model's file (where `HY4_PSTREAM` is not taken: two GPUs, RAM short, `HY4_FETCH`): the streamed experts go in two halves in flight, so the copy from RAM, the bus and the GPU's sets overlap. The answers can differ in the last bits from one pass at a time. `0`: off, one pass at a time |
| `HY4_FAT_ROWS` | 0 (off) | prompts: an expert routed to at least this many rows of a chunk runs as cuBLAS FP16 GEMMs (e.g. `256`). The answers can differ in the last bits. `HY4_ATTN_SUB=N` (off by default) reads a prompt's attention in sub-chunks of N rows, with the layer's dense matrices decoded to F16 once for its sub-chunks (`HY4_WCACHE=0`: decoded a GEMM at a time) |
| `HY4_HOT`, `HY4_HOT_SWAPS`, `HY4_HOT_FILE`, `HY4_HOT_LEARN` | on (tensor parallel: off) | on a PC whose GPU holds only some of a layer's experts, the experts in VRAM follow the ones the answers use - between requests the cold ones trade places with hotter CPU-lane ones (`_SWAPS`: at most that many a time; all by default), an answer runs on one placement, so drafting on or off gives the same answers - and a start places each layer's most-used first (faster decoding where it acts; the wording can differ from `HY4_HOT=0`, measured no further from the full model). The start's scores are kept in `_FILE` (the server: `data/hy4-expert-hot-<model>.bin`; the engine alone: `<pack>/expert-hot.bin`): the first start learns them from its answers and writes them, the starts after read them as they are - so every start begins the same and the same requests give the same tokens; `--speed-calibration` (or `_LEARN=1`) learns them again. Where no layer has experts both in VRAM and on the CPU lane it does nothing. `HY4_HOT=0` turns it off, `HY4_HOT=1` asks for it with tensor parallel (its start placement only); `HY4_HOT_LOG=1` logs the swaps |
| `HY4_TP_HOT` | off (`1`: on) | tensor parallel with `HY4_HOT=1`: also run between-request expert swaps across TP GPU ranks and CPU-lane ownership tables in `idle()` instead of keeping start placement static |
| `HY4_LT` | on (AMD) | AMD: the prompt path's FP16 matrix products run through hipBLASLt with the fastest kernel measured for each shape on the PC; `0`: hipBLAS as before (the sums are in another order, so wording can differ slightly) |
| `HY4_LT_STORE` | `<pack>/lt-picks.txt` | AMD, with `HY4_LT`: the measured kernels kept in this file instead (a pack mounted read-only, or one whose files must not change); empty: none kept, each start measures its own |
| `HY4_TP_CHECK` | off | debugging: after each forward, every member's copy of the state compared |
| `HY4_TP_HEAD` | on | tensor parallel with a BF16 output head: each member computes its share of the head's rows (the main GPU one share) from its own copy of the final state and copies its logits straight to the host; `0`: the main GPU alone |
| `HY4_TP_HEAD_UNITS` | 1 | with `HY4_TP_HEAD`: the main GPU's share of the head's rows, in members' shares |
| `HY4_TP_DRAFT_HEAD` | on | with `HY4_TP_HEAD`: the drafts' Q4_K head over the members too (each finds the top token of its rows, the host the top of those); `0`: on the main GPU alone |
| `HY4_TP_RESPECT_AFFINITY` | on (Linux) | tensor parallel: intersect NUMA-node CPU lists (`node_cpus`) and helper/summer pinning (`pin_to`) with the process affinity mask inherited at startup (e.g. `taskset` or `cpuset`) when non-empty; `0`: ignore inherited affinity and pin across all CPUs of the GPU's NUMA node |
| `HY4_TP_STAGE_SLOTS` | `128` | tensor parallel: cap per-GPU streaming staging buffer to `N` slots (clamped to `[16, 128]`; values `<= 0` keep `128`), freeing excess staging VRAM for additional resident experts and splitting oversized prompt misses across multiple passes |
| `HY4_TP_STAGE_REUSE` | off (`1`: on) | tensor parallel, prompts with `T >= 256`: when a layer's second half partially overlaps the first half still in `gp.stage`, append only the missing experts into the remaining slots instead of re-copying all requested experts; disabled when `HY4_FAT_ROWS` is active; `0`: off |
| `HY4_MTP_FULL` | off | the MTP block's pass over a token window computes its FFN and head for every row, as before, instead of only for the rows a draft starts from (none: the cache's rows alone) |
| `HY4_IX_FORK`, `HY4_ATTN_FORK` | by the GPU | the token path: an indexed layer's indexer, and a window layer's cache row and gate, on a second stream of the GPU beside the query's chain - on for NVIDIA from Ampere on and AMD before RDNA 4 on Linux, off on Volta / Turing (measured slower there), RDNA 4 (two busy streams could slow every kernel of the GPU 2 to 3 times for whole requests) and AMD on Windows; `1`: on, `0`: in line |
| `HY4_TP_HAND_INLINE` | by the GPU | tensor parallel: the routing's hand-off to the helper GPUs on the layer's own stream instead of a side stream - for token windows on RDNA 4 (the reason above), nowhere else; `1`: everywhere, prompts included; `0`: nowhere |
| `HY4_NARROW` | on | an F32 matrix whose every value is a BF16 (the router's) kept as BF16 in VRAM: half the bytes a token reads, the same sums (a prompt chunk turns it back to F32); `0`: F32 |
| `HY4_EG_ASYNC` | on | tensor parallel: a token window's Engram rows are looked up on a thread of their own while the GPUs queue the window's layers, and each member waits at an Engram layer for that module's rows alone. With the table left on the disk (`HY4_EG_POPULATE` off) each row is a page fault at its first touch - about 0.7 ms a window of four tokens - so in line it holds up every GPU; `0`: in line, before the window |
| `HY4_ROW_TOP_HOST` | off | `1`: the top token of each row of logits found by the engine's host loop, a walk over the whole row (about 0.1 ms a row), instead of by the GPUs that computed the row's parts, with the head over the members (`HY4_TP_HEAD`) - greedy decoding, and the largest value sampling starts from; the same tokens either way |
| `HY4_CREW_SPIN_MS` | 25 | tensor parallel: how long a member's host thread watches for the next token window before it sleeps, in ms |
| `HY4_SUM_PER` | 2048 | tensor parallel: the fewest values of a sum a host thread takes (fewer threads join a smaller sum). AMD builds with the CPU lane, unset: a token window's sums run on one thread (its helpers would spin on the lane's cores; INFO line); setting it decides alone |
| `MAYA_IQ_MV8` | on | the quantized GEMV kernel's own form for windows of 5 to 8 tokens (the same sums); `0`: the 16-token form, as before |
| `HY4_PREFETCH` | measured at the start (AMD: on gfx1100; other AMD GPUs off) | tensor parallel, a token window: a member reads the dense weights its next kernels take into the GPU's cache while its partial is out for the sum (the GEMVs then run from the cache, not at the memory's pace). At the start each member's cache is measured - ranges of 8, 16 and 24 MB read twice - and the read-ahead is on where the second pass took under 0.6 of the first (`INFO tensor parallel: a token window's dense weights read ahead ...`). `-1`: measured on any GPU (other AMD GPUs than gfx1100 too); `0`: off; a number: on without the measurement, its bits what is read ahead - 1 the FFN's router, down-projection and shared expert's gate and up, 2 its up-projection and the shared expert's down, 4 the next layer's `q_a`, `kv_a` and gate, 8 its other attention matrices. Reads only: the same results |
| `HY4_PF_BLOCKS` | the GPU's SMs (8 to 64) | the read-ahead kernel's blocks |
| `HY4_PF_ATTN_EARLY`, `HY4_PF_SMALL` | on | the read-ahead: the next layer's attention matrices from behind the routed experts' last kernel (`0`: from behind the FFN's partial), and the norms' and hyper-connections' small arrays before the matrices (`0`: the matrices alone) |
| `HY4_PULL_BLOCKS`, `HY4_PUB_BLOCKS` | 3 | tensor parallel, a token window: the blocks of the kernel that reads a sum back, and of the one that sends a partial out |
| `HY4_TP_SUM_STREAM` | on | tensor parallel, a token window: the host's summing threads add each member's part as its flag comes, in the members' order (the same additions as the sum of all parts once the last has come); `0`: that sum, as before |
| `--lookup on\|off`, `HY4_LOOKUP` | on | maya-hy4: the copy drafts - where an answer repeats text it has seen (its prompt or itself: an edit, a quote, a refactor), the tokens that followed the longest earlier occurrence of its last tokens are the step's drafts: no draft step, a window of up to 16 tokens, verified token by token like the MTP block's (the tokens are the model's either way). A run is taken once the runs before it foretold `--lookup-hot` (4) tokens in a row and its match is 6 long, or where the drafter's own drafts agree with its start; with no drafter, where the match is `--lookup-match` (12) long. A request's `spec=0` turns them off with the drafts |
| `--lookup-max N` | 15 | the copy drafts a window at most: 7 at first, N after a window of them kept whole (a window of 8 tokens is 18 ms on eight RTX 5060 Ti, one of 16 31 ms) |
| `MAYA_IQ_MV_SPLIT16`, `HY4_GROUP_CAP`, `HY4_WARM_WINDOWS` | on | a window of 9 to 16 tokens: the Q8_0 GEMVs in two launches of at most 8 columns, an expert's entries in groups of at most 8 (the 8-entry kernels), and every window size run once in the warm-up (each size's kernels load at their first launch); `0`: the 16-column / 16-entry kernels and the warm-up's window of 4 alone, as before. The same sums either way |
| `MAYA_IQ_MV_REG` | on | Q8_0 GEMVs of 2 to 8 columns over rows of up to 3072 values (CUDA): a lane keeps its sub-blocks' activations in registers and its warp takes a run of rows, where every row's warp read them again (the same sums in the same order); `0`: the row-a-warp kernel, as before |
| `MAYA_IQ_MV_REG_MIN`, `MAYA_IQ_MV_REG_THREADS` | 2, 128 | that kernel: the columns it is taken from (a single column's GEMV waits on its weights, not its activations), and its block's threads (a multiple of 32 up to 256: its registers let an SM run few threads at once, and smaller blocks fit beside another kernel's) |
| `HY4_Q8_FUSE`, `HY4_FFN_FORK`, `HY4_EG_EARLY`, `HY4_GEMV56`, `HY4_GEMV_AHEAD`, `HY4_GROUP_PAR2`, `HY4_RMS_AHEAD`, `MAYA_IQ_MV56`, `MAYA_IQ_NE56`, `MAYA_IQ_DN_RW4`, `MAYA_IQ_Q8_WIDE` | on | A/B switches of a token window's kernels and paths (`0`: the ones these replaced - the same results, slower): the kernels that write the next GEMV's int8 rows themselves, the FFN's two chains side by side, an Engram layer's lookup GEMV behind the layer before's FFN partial, the router's GEMV on 5 / 6 columns' own instances and with a lane's loads asked for a few steps at a time, the experts' grouping with four barriers, the norm kernel's loads asked for first, the quantized GEMVs' and the routed experts' 5 / 6-column instances, the down's 4 rows a warp on a member's slice, a Q8_0 block in 9 aligned loads |
| `HY4_MTP_Q4K` | off | `1`: the MTP block's routed experts rounded to Q4_K at the start instead of Q8_0 (the type the model's own are) - a draft step reads half their bytes and the block is 1.8 GB smaller (the plan counts the smaller block, so that VRAM holds more of the trunk's routed experts); the answers do not move (a draft is kept only where the model agrees). Off by default: the rounding takes some 17 s more of a start (512 experts) |
| `HY4_LOGIT_HASH` | off | debugging: a hash of every window's rows of logits, bit by bit, printed at the end - two builds or settings that print the same hash made the same logits |
| `MAYA_HY4_REPLY_REUSE` | off | `1`: the server keeps the ids the Hy4 engine actually wrote for the last four replies and puts them back into the next prompt when a client re-renders the same text with different tokens or whitespace; the engine then starts from the answer's end instead of re-reading it. Set it in the **server** process environment (the run config's `env` goes to the engine); off by default |
| `MAYA_GLM_REPLY_REUSE` | off | `1`: for GLM-5.3 the server keeps the ids the engine actually wrote for the last four replies and puts them back into the next prompt when a client re-renders the same text with different tokens or whitespace; the engine then starts from the answer's end instead of re-reading it. Set it in the **server** process environment (the run config's `env` goes to the engine); off by default |
| `MAYA_IK2_REPLY_REUSE` | off | `1`: for Inkling-2 the server keeps the ids the engine actually wrote for the last four replies and puts them back into the next prompt when a client re-renders the same typed segments with different tokens or whitespace; the engine then starts from the answer's end instead of re-reading it. Set it in the **server** process environment (the run config's `env` goes to the engine); off by default |
| `MAYA_LING_REPLY_REUSE` | off | `1`: for Ling-3.2-air the server keeps the ids the engine actually wrote for the last four replies and puts them back into the next prompt when a client re-renders the same reasoning or tool call with different whitespace or tokens; the engine then starts from the answer's end instead of re-reading it. Set it in the **server** process environment (the run config's `env` goes to the engine); off by default |
| `MAYA_DS4_REPLY_REUSE` | off | `1`: for DeepSeek-V4.1 the server keeps the ids the engine actually wrote for the last four replies and puts them back into the next prompt when a client returns a trimmed reasoning or re-serializes a tool argument with different spaces; the engine then starts from the answer's end instead of re-reading it. Verbatim reasoning already renders byte for byte. Set it in the **server** process environment (the run config's `env` goes to the engine); off by default |
| `MAYA_MM3_REPLY_REUSE` | off | `1`: for MiniMax-M3.1 the server keeps the ids the engine actually wrote for the last four replies and puts them back into the next prompt when a client trims the reasoning's trailing newline or otherwise re-renders it with different tokens; the engine then starts from the answer's end instead of re-reading it. Verbatim reasoning already renders byte for byte. Set it in the **server** process environment (the run config's `env` goes to the engine); off by default |
| `MAYA_REPLY_REUSE_DEBUG` | off | `1`: the server prints why a remembered reply was not spliced - the first differing ids and the prompt text around them for a re-tokenized older answer in the head, and the first differing character when the current answer's text does not match; the normal `N answer ids kept as written` marker is always printed. Set it in the **server** process environment (the run config's `env` goes to the engine); off by default |
| `MAYA_IQ_MV_RW` | on with AMD gfx1100, off with other GPUs | the attention heads' short Q8_0 / Q6_K rows (16 sub-blocks or fewer, as Hy4-Flash's `k_b` and `v_b`) packed 2 or 4 to a warp instead of one, so a warp's lanes all work (the same sums); `0`: one row a warp, as before; `1`: on with any GPU |
| `HY4_TP_PROF` | off | debugging: the host's waits and sums a token window |
| `HY4_TP_LATENT_SUM` | off | tensor parallel: the FFN's partials summed in the latent space, projected up after the sum (a third more to send) |
| `HY4_TP_FFN0_FAST` | off (`1` or `2`) | tensor parallel with the CPU lane (model-space sum, token windows): `1` skips empty CPU-lane dispatch + zero H2D/add on 0-miss layers and overlaps shared-expert `swiglu`/`sh_down` beside the CPU lane; `2` also forks `rdown` and the shared-expert chain onto the side stream (`s4`) on partial layers; same kernels and output bits |
| `HY4_TP_EV`, `HY4_TP_EV_M` | off | debugging: a member's GPU time by part of each layer (events), member 0 or the one named; `HY4_TP_EV=all`: every member's, by window size |
| `HY4_DRAFT_PROF` | off | debugging: a draft step's launches and its time to the token on the host |
| `HY4_TP_F32` | off | tensor parallel: a prompt chunk's sums in F32 (twice the bytes; the earlier numbers) |
| `HY4_MTP_SYNC` | off | the MTP block's pass over a prompt chunk in line, after the chunk, on the head's own scratch (tensor parallel takes this by itself, with an INFO line, where the pass's own scratch - a whole chunk's buffers on the head's GPU - is not in a member's plan) |
| `HY4_NO_WARMUP` | off | no warm-up after the load (the first request then pays the first launches: ~1 s on a long prompt) |
| `HY4_TP_NO_STAGGER`, `HY4_TP_ONE_BLOCK`, `HY4_TP_PULL_MAIN` | off | A/B: a chunk in one piece, its sums in one block, read back on the main stream (each slower) |
| `HY4_TP_SKIP_SUM`, `HY4_TP_SKIP_COPY` | off | debugging only (the answers are no longer the model's): the host's sums, or the copies, left out - what each costs |
| `HY4_ENGRAM_EPS` | 1.1920929e-07 | the Engram norms' eps (the graph's norms have none set: FP32's machine epsilon; `0.0078125` is BF16's, what the release takes when it runs in BF16). The pack's `--engram-eps` sets it for a model |
| `HY4_ENGRAM_SCALES` | on when the set has them | `0`: the Engram table's row scales (`*.engram-scales.bf16` beside a table of per-row scaled codes) are not applied |
| `HY4_ENGRAM_ODIRECT` | off (Linux only) | `1`: read missed Engram table rows and row scales through `O_DIRECT` unbuffered I/O on Linux (falls back to `mmap` if refused by the filesystem; ignored when `--pin-engram` or `HY4_EG_POPULATE=1` is active) to keep the OS page cache at zero growth on tight-RAM rigs |
| `HY4_ENGRAM_LRU_MB` | `64` (`0` when pinned/populated) | bounded user-space 8-way set-associative exact LRU cache in MiB for recently looked-up Engram rows and their BF16 scales (capped at `4096` MiB); `0` disables the cache and allocates zero bytes |
| `HY4_EG_POPULATE` | off | `1`: the Engram table's pages are mapped into the engine in the background after the load, on Linux and Windows (the whole table goes through the page cache; the load's `INFO Engram:` line says so); off, the table stays on the disk and each looked-up page is read at its first use |
| `HY4_DRAFT_HEAD` | `q4k` | `q8`: the drafts' head in Q8_0 |
| `HY4_GEMV_OLD`, `HY4_GROUP_SERIAL`, `HY4_TOP1_ONE`, `HY4_HC_ONE`, `HY4_ROUTER_WARP`, `HY4_TP_SUM_EACH`, `HY4_TP_HAND0`, `HY4_MTP_EAGER`, `HY4_EG_SERIAL`, `HY4_ATTN_OLD`, `HY4_HC_ROWS` | off | A/B switches: the earlier kernels and paths these replaced (the same results, slower) |
| `HY4_ROUTER_SORT` | off | the router's earlier block-wide sort instead of the warp's picks (the same picks) |
| `HY4_PROF` | off | debugging: each forward's GPU time by part |
| `HY4_DUMP` | off | debugging: each layer's sums |
| `HY4_INJECT`, `HY4_INJECT_FROM`, `HY4_SAVE` | off | debugging: a layer's inputs taken from a reference dump to compare one layer at a time |
| `HY4_VISION_FP16` | on on HIP `gfx906`/`gfx10`, else off | `1`: run `maya-hy4` vision tower GEMMs in IEEE FP16 (`CUDA_R_16F` with NaN-preserving `[-65504, 65504]` clamp and GPU-side BF16->FP16 stage conversion) where hardware BF16 BLAS is unavailable; `0`: keep BF16 (`CUDA_R_16BF`) |

### Hy4-Flash: host-backed helper split (`HY4_SPLIT_HELPER` + `HY4_HS_HOST`)

With `HY4_SPLIT_HELPER=1`, the Lead+Helper split runs dense/KV/head on the lead GPU and routed experts on the helper GPU
(all in VRAM). `HY4_HS_HOST=1` (opt-in, default off) adds a host-backed capacity tier for helpers whose VRAM cannot hold
every cold expert: a bounded number of cold-expert VRAM slots per layer (see `INFO helper split host:`) plus one pinned
host copy of every expert blob per MoE layer (used on demand for the cold ones), fetched on demand through the same
`fetch_resolve`/`fetch_copy` path as
`--gpu-fetch gpu`. Token windows fetch misses into the slot cache; prompt chunks copy used misses into staging slots,
with the first pass optionally overlapped against the slot experts' compute. `HY4_HS_PROMPT_PREFETCH=1` enables that
prompt first-pass overlap (opt-in, default off, only active on the host path). Without `HY4_HS_HOST` the all-in-VRAM
helper split is unchanged byte for byte.

`HY4_HS_STAGE_STATIC=1` (opt-in, default off) makes helper-host ping-pong prompt chunks build one static host-expert
list per layer from the synchronized slot tables, stage the layer's host weights once per prompt chunk into `gp.stage`,
and reuse them across both halves instead of re-copying for each half; non-PP prompts and token windows keep the original
path. `HY4_HS_STAGE_SLOTS=N` changes the helper-host stage capacity only when `HY4_HS_STAGE_STATIC=1` (default 160,
clamped 16..256); with static off the old `kStage`/TP capacity is unchanged. Host metadata uses per-layer pinned host
buffers plus per-layer device copies and a pair of events to order the first fetch, the stage use, and the next layer's
prefetch; the static path drains both helper streams on exit. If a chunk's host-expert count exceeds the stage capacity,
that chunk falls back to the original path. The default static-off path is unchanged byte for byte.

### Hy4-Flash: conversations kept (an agent's parent and workers on one model)

Hy4-Flash's engine holds one conversation, like DeepSeek's before its [conversations kept](#deepseek-conversations-kept-an-agents-parent-and-workers-on-one-model)
(with `--parallel N` above 1 it holds N, each its own, a step at a time; kept conversations are off there):
a prompt that continues it reads only its new tokens, any other starts over - and at Hy4-Flash's prompt speed (~400
tok/s on two RTX 5090s with most experts on the CPU lane) an agent's worker of 16K tokens is ~40 s read again, a 100K
one ~4 min, on every switch between the parent and its workers. With `MAYA_HY4_SLOT_KEEP=1` the conversation in the
model is set aside when another one takes its place, and a prompt that continues a kept one takes it back: a
12K-token conversation back in 0.03 s from RAM (its next turn in ~1.2 s instead of ~12 s), from the folder after a
restart in a few seconds. The design and the settings are DeepSeek's (#356), under `MAYA_HY4_`.

What a conversation keeps: every indexed layer's and the MTP block's cache row of each position (the latent row and
the indexer's pooled keys: ~16 KB a position with F16 rows, ~9 KB with `--kv q8`), the last `MAYA_HY4_SLOT_RING`
positions' rows of every ring - the sliding-window layers' latent rows, the indexer's value and gate, the trunk's
final states the MTP block reads (~60 KB a position) - and its tokens. The Engram keeps nothing: its rows depend on
the tokens alone. A 12K-token conversation is ~0.45 GB, a 100K-token one ~1.9 GB. A kept conversation is taken back
whole, or at any position its rings reach back to (`MAYA_HY4_SLOT_RING` less the 512-position window: a history whose
last answer was rendered again). A picture is kept as its place and fingerprint, and the conversation comes back
only for a prompt with the same pictures at the same places. The state is saved by position, so a start with another
ring size (another `--chunk` or context) reads it; under tensor parallel one copy is saved and every member's is
written back.

Taken back, a conversation gives the answers it gives continued in place, token for token - `tools/hy4/slot_keep_test.py`
checks it (greedy, with `HY4_HOT=0` and `HY4_ROUTE=lane`): A, B, A's next turn and B's cut-back turn each against the
same turns with no switch; a turn sent again after a switch, its conversation back from a slot, against its first
answer in the same process (the layer split and tensor parallel, `--tp 2`: a tensor-parallel start's plan can move the
last bits between processes, so there the check within one process is the one claimed); a restart from the folder,
and the folder's cap. With KV streaming and KV spill too (`--kv-streaming on --kv-resident 4096`, and
`--kv-spill on` with `HY4_KV_SPILL_RES=65536` at a 128K context and an 80K-token conversation): a slot's rows are by
position, so a save reads them from pinned memory and the drive and a load writes them back to both - the VRAM ring
gets the newest, the RAM tier the newest it holds, the drive the rest - and a slot saved under one layout loads under
another. An 80K-token conversation with spill: 1.58 GB, set aside in 1.1-1.8 s, back from RAM in 0.16 s. With
streaming the experts a start leaves in VRAM can differ by a few between starts (the VRAM it finds free), which moves
the last bits of every answer, slots on or off: the test says so and claims the check within one process then.

| Setting | Default | |
| --- | --- | --- |
| `MAYA_HY4_SLOT_KEEP` | off | `1`: keep the conversation when another one takes the model, and across runs in the folder |
| `MAYA_HY4_SLOT_CAP` | 4 | the conversations kept in RAM; past it (or past `MAYA_HY4_SLOT_RAM_GB`) the least recently used is written to the folder; `0` = none kept |
| `MAYA_HY4_SLOT_RAM_GB` | 0 | their RAM at most (GB; one is always kept, even alone over it); `0` = the count alone (as DeepSeek). A Hy4-Flash conversation is large and the RAM also holds the CPU lane's experts, so a PC short of RAM can set a cap |
| `MAYA_HY4_SLOT_GB` | 16 | the folder's conversations' total size (GB): the least recently used removed past it, never the one just written |
| `MAYA_HY4_SLOT_DIR` | `<pack>/slots` | the folder: a conversation is a `.bin` (its rows) and a `.meta` (the identity, its tokens, its rings' rows, its pictures), each written under a temporary name first; less than 8 GB free beside one: not written |
| `MAYA_HY4_SLOT_MIN` | 1024 | the shortest conversation set aside (tokens) |
| `MAYA_HY4_SLOT_RING` | 4096 | the ring rows a conversation keeps (positions before its end): how far back before its end it can be taken (less 512); each 4096 costs ~0.25 GB a conversation |
| `MAYA_HY4_SLOT_DAYS` | 7 | a slot unused for this many days is removed at start, and so is any file not this model's or this engine version's, or incomplete; QUIT writes the conversations in RAM to the folder (the server gives it `MAYA_ENGINE_QUIT_S`) |

The log says what happened (`hy4 slots: saved / took back / wrote ...`, the server's `[maya] sessions: ...`).

## Inkling-2-Small

thinkingmachines' [Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (594B, ~17B active) on
the engine Inkling-2-Mini runs on, `maya-ik2` (`src/ik2`; NVIDIA Volta on, Linux and Windows; AMD RDNA 3 / 3.5 / 4 on
Linux), from its IQ2_XXS-mix GGUF ([peasantsmith/Inkling-2-Small-GGUF](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF)):
`maya.py --setup --model inkling-2-small` downloads it (pinned by revision and sha256) - or its IQ1_S-mix GGUF
(129.7 GB, the same repo; `--model inkling-2-small-iq1_s-mix` by name) where the IQ2_XXS-mix does not fit in the PC's
VRAM and RAM together - checks the fit first (`tools/ik2_fit.py`, "small" / "small-iq1s") and writes `maya-inkling-2-small.json`. The routed experts that do not fit in VRAM sit in
pinned host memory (one GPU or more, up to 8 on Linux; a Ryzen AI Max with 192 GB holds them all); one request at a time; pictures
through its vision tower (on by default, read only while a picture is encoded). Other GGUFs of it (unsloth's UD-Q4_K_XL / UD-Q3_K_XL, ~323 / ~260 GiB of experts) run by hand: docs/INKLING2.md
section 6 has the tokenizer folder and the run config, then `python serve/server.py --engine maya --config ik2.json`.

**Defaults**: temperature 1.0, top-p 1.0 (its card and files name none); the thinking level High, the template's own
default (0.9). The setup writes `IK2_KV=fp8` (the FP8 cache) and `--drafting auto` with its MTP block
(`Inkling-2-Small-MTP-BF16.gguf`). The template is thinkingmachines' (`tools/ik2/chat_template.jinja`), which takes every level by name:
none, low (0.2), medium (0.7), high (0.9), xhigh and max (0.99); Off is none.

Engine flags: `--max-context N` (262144), `--cache-gb N` (60: the expert cache's most, less if VRAM is short),
`--gpus 1|2`, `--threads N` (8: the loading and the CPU lane), `--eos a,b`. Environment:

| Variable | Default | What it does |
| --- | --- | --- |
| `IK2_KV` | `f16` | `fp8`: the KV cache in FP8 E4M3, half the bytes (the full layers' 32 KB a token -> 16 KB); against the reference it changed 5 of 48 top-1 tokens where FP16 changed none (docs/INKLING2.md 6.1) |
| `IK2_WARM` | off | a profile of how often each expert is picked (written by `IK2_POP_OUT=FILE` over some prompts): the cache filled with the most picked at load, and the prompts' prefetch seeded with the counts. The first requests then do not start from an empty cache (a 600-token first request 7.0 -> 4.2 s on an H200) |
| `IK2_HOT`, `IK2_HOT_FILE`, `IK2_HOT_HORIZON`, `IK2_HOT_SWAPS`, `IK2_HOT_MIN_MS`, `IK2_HOT_LOG` | on (the offload path, IQ experts: Inkling 2 Small; `IK2_HOT=1` any model) | the experts in VRAM (GPU 0's tier and each other GPU's share) follow the ones the answers pick: between requests an expert in RAM picked clearly more than one in VRAM of the same layer trades places with it (a few at a time, until the next request comes; at least `_MIN_MS`, by default a hundredth of the last request's time, at most 100 ms), older picks fading over `_HORIZON` tokens (4096); `_SWAPS`: at most that many a round. The scores are kept in `_FILE` (default `ik2-expert-hot-<model>.bin` beside `IK2_WARM`'s profile, else beside the model; `none`: not kept) and placed at the next start right after the load (a warm start). The answers are the same as with `IK2_HOT=0` (every decode-mode choice is made on the profile's placement, and an expert's rows are the same arithmetic wherever it sits). GPU 0's experts leaving VRAM get a pinned copy in RAM while a tenth of the RAM stays free. `_LOG=1` a line a round (the share of the picks VRAM held), `=2` every swap. Intel GPUs: on for every model; the trade is between any two experts of a slot size, whatever their layers (the GPU fetches every miss itself), by the answers' picks beside `IK2_HOT_PRIOR` tokens (2048) of every expert picked alike, a layer's visits counted - no history from `IK2_WARM`'s profile; `IK2_HOT_CORE=keep`: a looped layer's expert in VRAM is never given up (tests) |
| `IK2_UNSUPPORTED` | off | `1`: `maya-ik2` runs outside the hardware it is supported on where it can run at all - the older two-GPU modes (untested). Off, the engine stops at the start with one line saying why (docs/INKLING2.md 8). A GPU older than sm_80 never runs it |
| `IK2_EP` | off | `1` with `--gpus 2` (and `IK2_UNSUPPORTED=1`): expert parallel - each layer's experts dealt to both GPUs by how often they are picked, each GPU its own cache and link; attention and the KV cache on GPU 0. Decode 22 -> 42 tok/s on two RTX PRO 6000s. Off, `--gpus 2` is the two-GPU split (docs/INKLING2.md 8) |
| `IK2_EP_SPLIT` | `0.55` | GPU 1's share of the picks under `IK2_EP` (GPU 0 also holds the dense weights and the cache of the KV) |
| `IK2_TP` | off | `1` with `--gpus 2` (and `IK2_UNSUPPORTED=1`): the experts tensor parallel instead (each GPU half of every expert): decode 42.8 vs EP's 41.3 tok/s, prompts slower |
| `IK2_CPU` | off | `1`: in decode, a missing NVFP4 expert computed on the CPU (`hy4::Lane`, AVX-512 or AVX2) when that is sooner than its copy over PCIe (H200 node, with `IK2_CPU_LAZY=0`: 34.5 -> 36.2 tok/s); one GPU only. `IK2_CPU_LAZY=0`: such an expert is not copied into the cache afterwards either (the link carries less) |
| `IK2_VRAM_TRACE` | off | `1`: every VRAM allocation of 1 MiB or more with its source line and the card's free memory after it, as the load makes them; `2`: every allocation (tests) |
| `IK2_RECENT` | on where the engine picks the bus-fetch decode mode (one NVIDIA GPU, Linux and Windows, a looped model with its expert profile, from the second start of a PC on); a setting on AMD cards; off elsewhere | `0`: off. `1`: on wherever it can run. The recent experts (one GPU's offload path, for the decode mode that fetches every missing expert over the bus; not on a split, with KV streaming or with drafting on the offload path): a part of the VRAM tier's room becomes staging slots that keep the last tokens' fetched experts, so a token finds there what the tokens before it fetched. A prompt reads a kept expert in place, as it reads the tier's (the slots start as the tier's next experts), so prompts copy as many experts as before. The same answers; nothing where every expert is in VRAM. Decode clearly faster on an 8 / 10 GB card in that mode. Windows (compiled, not run on a PC of ours): the kept experts leave more of the model pinned in RAM, so they switch on by themselves only where that fits Windows' pinning budget for the engine and the free RAM, each with 1.5 GiB beside it; where it does not, or the budget cannot be read, the engine prints one `recent experts: off for this run` line and loads as without them (`1` skips this check). `N` (2 or more): N staging slots in all (tests) |
| `IK2_RECENT_PCT` | `25` | the recent experts' share of the tier's room in percent (at most the bytes of the experts the room does not hold), dealt over the slot sizes by a token's layer visits (tests) |
| `IK2_WLEND`, `IK2_WLEND_CHECK` | on in the bus-fetch decode mode (one NVIDIA GPU's offload path, Linux and Windows, one conversation, no KV streaming, no drafting on that path); a setting on AMD cards; on by itself on Intel GPUs (the offload path, one GPU, both decode modes); off elsewhere | `0`: off. `1`: on wherever it can run (lane parity too). Work-buffer lending: the prompt pass's work buffers are sized for a whole chunk and a token uses their first rows only, so between prompts the rows past the first 128 hold more experts - the next most picked outside the tier - and give them back before a prompt chunk runs (the tables say null first; the experts return at the next answer's first tokens, a batch at a time). The same answers. It pins and allocates no memory of its own (Windows: compiled, not run on a PC of ours). `IK2_WLEND_CHECK=1` (tests): every lent expert compared with its bytes in RAM when it is given back |
| `IK2_HEADROOM_MB` | unset (off) | experimental (tests; giving the memory back to other programs is not proven yet): a setting for a card with room to spare: `N` = MiB of the card's memory always left free. What is free above N at a request's first token goes to a block of its own that holds more experts (through prompts too). The free memory is read again at every request, prompt chunk and 64th token: when other programs leave less than half of N free the block is freed at once, and taken again after 3 requests with the room back. The same answers. Same layouts as `IK2_WLEND` |
| `IK2_HOT_POOL` | `0` | `1` with `IK2_HOT=1` (one GPU, the bus-fetch decode mode): the learned placement deals a slot size's places over all its layers (a looped layer's expert counts every visit; `IK2_HOT_PRIOR` tokens, 2048, of an even prior) instead of layer by layer. Tests: no gain measured on new prompts beside the recent experts |
| `IK2_KEEP_EST` | on (Linux + NVIDIA, one GPU) | `0`: the decode mode's estimate as before. On: the bus-fetch side counts only the misses the recent experts and the lent rows leave - this PC's own measured share (kept in the calibration file + `.keep` after a bus-fetch run), two thirds of them before a PC has measured |
| `IK2_CAPE_POOL` | `0` (off) | opt-in lossy prefill heuristic inspired by [CAPE-MoE (arXiv:2612.24005)](https://arxiv.org/abs/2612.24005) (omits SwiftKV two-stage boundary routing and model retraining): `N` (`9 .. 127`, e.g. `64` for `E=128, K=8`) restricts each eligible prefill chunk (`16 <= T <= 4096`, single-GPU CUDA only) to a shared `N`-expert pool formed from the chunk's final token (`T - 1`) top-8 experts plus the top `N - 8` remaining experts ranked by `0.5 * anchor_score + 0.5 * mean(rows 0 .. T - 2 biased sigmoid scores)`, then routes each token's top-8 within that pool with unbiased normalized sigmoid weights. Cuts unique experts fetched from host RAM per prefill chunk on VRAM-offloaded GPUs (RTX 3060 12 GB, Inkling 2 Mini UD-Q4_K_XL, `IK2_CAPE_POOL=64`: `-30%` prefill latency and `~35%` lower H2D transfers on short prompts; `-23%` to `-25%` latency at 2K / 8K and `-19%` at 124K with `~44-48%` lower H2D transfers and flat decode throughput). Single-token decode and speculative verify keep exact routing (over the approximate prefill KV state, so generated text can differ from baseline); `--dump` / all-logits scoring, traces, multi-GPU, HIP/SYCL, and out-of-range shapes/lengths stay exact. Noncausal within each prefill chunk: because a chunk's pool depends on all rows in that chunk, cold vs prefix-reused prompts can differ when a cached prefix boundary falls mid-chunk (or switches between `forward_prefill_sup` and `forward`); observed greedy token agreement held on a chunk-aligned 2048-token prefix test on the single-GPU `forward` path. `0` / unset: exact baseline behaviour |
| `IK2_CASE_SKIP` | `0` (off) | opt-in lossy decode optimization inspired by [CASE (arXiv:2612.18209)](https://arxiv.org/abs/2612.18209): `N` (`1 .. K-1`, e.g. `2` for Inkling 2 Mini `K=8 -> 6`) skips the `N` lowest-contribution routed experts per decode token in `route_token_kernel`, ranked by `sigmoid(logit_i) * |sd_t[i]|` without renormalizing surviving gates. Skipped slots avoid host-RAM expert fetches and GPU gate/up/down work (`blob = 1`, `wt = 0`), speeding up offloaded Q4_K_XL decode by ~19% on single-GPU RX 9070 XT (HIP) and RTX 3060 (CUDA) at the cost of approximate outputs (greedy token stream changes). `0` / unset: exact baseline behaviour |
| `IK2_OFF` | on where the experts do not all fit | the offload token path (one GPU): the resident path's launches (one CUDA graph a token) with a tier of the experts in VRAM - the cache's slots, sized per byte from `IK2_WARM`'s profile (the setup writes Maya's `data/expert-profile-ik2mini.bin` for an 8 - 16 GB card) - and every other pick copied by the GPU itself from pinned RAM into staging slots (`IK2_STAGE`, 2 x 8 a slot size); the same expert kernels on the same bytes, so the same answers as with every expert in VRAM. `0`: the cache path instead (a visit at a time); `1`: the offload path even where everything fits (tests). `IK2_ROOM_MB` (1024): the VRAM it leaves free beside the tier |
| `IK2_PIN_CAP_GB`, `IK2_PIN_CHUNK_MB`, `IK2_PIN_ROOM_MB` | no cap; `256`; `1024` | the offload path pins the experts the VRAM tier does not hold a run at a time; where the system refuses a run whole (Windows locks only part of the RAM for the GPU, #1378) it is pinned in pieces of whole experts, `IK2_PIN_CHUNK_MB` at most, until a piece is refused or `IK2_PIN_CAP_GB` is reached. If some cannot be pinned, the engine starts on the cache path instead of stopping (the GPU cannot fetch from plain RAM): an expert is copied in when it is picked, by DMA where it is pinned, from where the model files are mapped where not - slower than the offload path, one NOTE says so. Windows with an NVIDIA card: the engine reads what Windows still lets it pin and holds the pinning to that less `IK2_PIN_ROOM_MB` - no pin that Windows would refuse is tried (after a refused one the card took no allocation at all, #1378); the experts over it, the least picked, get no copy in RAM. Where a pin is refused all the same, the experts it left in plain RAM are given back and read from the files too (`IK2_PIN_KEEP_RAM=1`: kept in RAM, as before). `IK2_PIN_ROOM_MB`: the part of the budget left alone, for what the load pins later. `IK2_PIN_CHUNK_MB` set: every run in pieces (tests); `IK2_PIN_CAP_GB=0`: nothing pinned (tests); `IK2_PIN_BUDGET_GB=N`: N GiB as the budget read, on any system (tests); `IK2_TIER_CACHE_MIN=0`: the VRAM tier planned without the cache path's least a pool, `2`: with it on any system (tests) |
| `IK2_LANE` | off | the offload path's lane parity: every expert (in VRAM, fetched, or on the CPU) in one exact arithmetic (`src/ik2/ik2_exact.h`: fixed-order FP32 sums, our own exp / tanh) so the CPU lane (AVX-512 or AVX2, NVFP4 and Q8_0, Hy4's lane threads) takes misses beside the GPU's fetch, split by measured costs; answers the same whichever side ran an expert, not bit-equal to the tensor-core experts. `fetch` / `cpu`: every miss to one side (tests); `IK2_LANE_THREADS` (timed at the start), `IK2_LANE_LOG=1`: lane jobs' times. On a split of 2+ NVIDIA GPUs of one kind, unset: the engine's choice - lane parity where the split's own estimate (the PC's calibration, then the links' and the lane's times measured with every link copying) says it is the faster, else mode A (the `decode mode (the split)` line); `0`: mode A there |
| `IK2_LANE_NUMA` | on (Linux, 2+ NUMA nodes with CPUs, the process free to run on all of them) | the offload path: each RAM expert's gate / up / down rows split over the NUMA nodes at the load (each part's pages first touched on its node), the CPU lane's threads taking a part's rows on its own node first - the lane reads local memory only; `0` off |
| `IK2_LANE_ROWS` | the CPU's best | tests: the CPU lane's rows in a form below the CPU's best (`avx2`, `scalar`) - the same answers, the speed of a CPU without the better form; its own calibration |
| `IK2_LANE_TUNE` | on (lane parity, the lane's size left to the engine) | the CPU lane's size chosen while it decodes: the lane is made at its largest (every logical CPU of the process but one, left to the thread that waits for the GPU) with the threads past the size in use asleep, and a trial measures the candidate sizes on the answers' own tokens - a few tokens a size in turns up and down, round after round, over as many answers as it takes (sizes far behind leave it after the first rounds; a many-core PC's sizes past its cores are not tried), the time between two decoded tokens only (never a prompt read, a pause or an answer's first tokens). Kept: the smallest size that is not behind the best by more than the trial's own measured noise (0.75% at least, 1.5% at most), so sizes that cannot be told apart leave the most CPUs to other programs, and every logical CPU but one is used only when that is measured the best. Written beside the calibration (`IK2_CALIB`'s file, key `...|size|h<share of the experts in RAM>`, with the rounds and the noise it rests on); later starts read it back. Every 2,000 decoded tokens (twice as far apart each time it agrees) the size kept is tried against its two neighbours again and changes only when another beats it by more than the noise and 1.5%. The same answers at every size. Other programs: a trial waits while they use 1.25 CPUs or more over two seconds (one line says so, one when it goes on; the rounds measured before stay); outside a trial the lane gives back the CPUs they need beyond the free ones at once (half of its size at most, never under one thread a core but one) and takes them again after 1.5 quiet seconds. `0`: the size the load's timing picks, as before; a number above 1: the decoded tokens between two looks. `IK2_LANE_TUNE_LOG=file`: every token's size, time and state. Not used with `IK2_LANE_THREADS` |
| `IK2_SPLIT_EARLY` | Windows with two NVIDIA GPUs: when the experts to pin would pass what Windows lets the engine pin, or the free RAM | Inkling 2 with `--gpus 2`: the second GPU takes its experts before the rest is pinned in RAM, so the experts it holds take no RAM (#1381). `1`: always (tests); `0`: never (pinned first, as before) |
| `IK2_ARC_TUNE` | on (Intel Arc A-series cards on native Linux only) | an A-series card on native Linux gets its own kernel settings (fewer rows a sub-group in the experts' kernels, the large register file, a smaller staging for a larger VRAM tier; the same sums) and, with the `i915` driver, the driver's faster kernel submission; any of them set by hand is kept (#1481). `0`: not the kernel settings; `1` (tests): them on any Intel GPU and system. B-series cards, Windows and WSL2: none of it |
| `MAYA_SYCL_MAX_ALLOC_MB` | not set | tests: the Intel build behaves as if the driver gave at most this many MiB in one device allocation (an A-series card on native Linux gives 4 GiB), so the engine's split of large allocations into pieces runs on any card |
| `MAYA_SYCL_MULTI_DEVICE` | not set (one card) | Maya's Intel engine layer: the Arc cards named by the config as separate devices (a queue and its memory each, peer copies where the driver offers them); the setup writes `1` into a config that runs on two or more cards (Qwen4-35B-A3B, NemoChonk, GLM-5.3-Flash · Maya-XS). Other Intel engines stay on one card |
| `IK2_LANE_WAIT` | on (lane parity, NVIDIA) | a token's end waited for in short pauses between looks at the stream, so the lane's thread on the same core's second logical CPU keeps its speed; `0`: the driver's own wait. The same answers |
| `IK2_AHEAD` | `0` (off); `4` on Intel GPUs where `IK2_HFETCH` is on (on Windows by default) | tests: on the offload path, mode A, the next layer visit's `n` likely picks (its router on this visit's input) copied into staging ahead, on GPU 0 and on each card of the split that fetches - the same answers (the same bytes and kernels, only when a copy happens). Off by default on NVIDIA and AMD cards: the guesses miss too often for the extra copies to pay. On Intel GPUs with `IK2_HFETCH` on, the look-ahead's copies follow the visit's own (`0`: off there too) |
| `IK2_HFETCH` | on by default on Intel GPUs on Windows (the offload path, one GPU, mode A); off on Intel GPUs on Linux; not a setting on NVIDIA and AMD cards | `0`: off (the copy kernel, as before). `1`: on, on Linux too. Intel GPUs: a token's experts that are fetched from RAM are copied by the host while the experts the card already holds run, the fetched ones right after - the same answers. Measured on an Arc B580 on Windows; on Linux through WSL2 it was not a gain in our test, so it is off there unless set |
| `IK2_Q6_ONE` | on | (NVIDIA) one token's Q6_K products through a row a warp with exact magic-number floats instead of I2F - the column kernel's bits; `0`: the column kernel |
| `IK2_IQ_FAST` | on | (NVIDIA) one token's IQ experts (IQ2_XXS / IQ2_XS / IQ1_S / IQ1_M: Inkling 2 Small's) through kernels of their own type - aligned word loads a step ahead, the grid in shared memory, no I2F for half the values - the row dots' bits; `0`: the generic row dots |
| `IK2_Q6_COLS` | on | Q6_K matrices (Inkling 2 Small's attention outputs and head) through the column kernel - a lane's 8 values of a block against the input in the lanes' order, the row dots' sums to the bit - for one token and for a verify window, on AMD and NVIDIA; `0`: the row dots |
| `IK2_TIER_ORDER` | by the decode mode | the offload path's VRAM tier, which experts it holds: `layers` - whole layers, the most layer visits a byte first (Inkling-2-Mini's looped layers 6 .. 17, run three times a token, then the other NVFP4 layers, then the Q8_0 ones), inside a layer by picks; `picks` - every expert by the profile's picks a byte (v1.1.82's order). By default `layers` on a looped model where the decode is lane parity, `picks` in mode A (two GPUs, AMD, drafting on the offload path, a PC whose CPU lane is not the faster); the KV lending and GPU 1's share take the same order. Only where the experts sit changes: the answers are those of the decode mode, and what follows the mode (the recent experts in mode A) is worked out under a forced order as without one. The decode mode itself is still chosen from v1.1.82's tier's share of the profile's picks |
| `IK2_VRAM_GB` | off | tests: GPU 0 as a card of N GiB (the rest of its memory held from the start); with `--gpus 2` both GPUs (`IK2_VRAM_GB1`: GPU 1's own) |
| `IK2_TWO` | off | `--gpus 2`: `1` splits the experts across the two cards even where the first holds them all (by default it runs alone there - faster) |
| `IK2_HOST_STAGE` | off | `--gpus 2`: `1` hands a token's rows between the cards through pinned host memory (by default peer to peer only where the driver offers it, the IOMMU translates neither card and a test copy at load arrives intact, else the shorter wait of the driver's copy and this, timed at load - `MAYA_LINK_PICK`; `IK2_PEER=1` tries peer under a translating IOMMU too, still tested) |
| `IK2_TWO_GRAPH` | on with `IK2_PART`, else off | the split with peer copies: `1` replays a token's launches on every card as one CUDA graph, `0` one by one (2x V100, Inkling 2 Mini: 73.1 against 78.7 tok/s one by one; 3x V100, Inkling 2 Small with its misses in parts: 16.9 against 14.4) |
| `IK2_PART` | on where it applies | the split, mode A: an expert in RAM that a token picks is fetched by every card at once, each its share of the rows (its part of the gate / up rows and of the down rows) over its own link, the parts of h then read across the cards and each card's down rows made on the whole h - every row the one GPU 0 would make, the same answers as `0` (each expert in RAM fetched whole by one card). Where every card pair has peer access, the experts are not the NVFP4 tensor-core kind, and the rows divide evenly |
| `IK2_PART_WIN` | on with `IK2_PART` | drafting on the split: a verify window's experts in RAM fetched in parts on every card as a token's (`IK2_PART`), each expert once for the window - the window's rows the one-token path's to the bit, so drafting gives plain decoding's answers; `0`: GPU 0 fetches a window's misses whole (3x V100, Inkling 2 Small: a 4-token window 146 ms against 255). Not with `IK2_AHEAD` |
| `IK2_SPLIT_TP` | off (opt-in) | `auto`: tensor parallel where this PC measures it faster - the first start times the split and tensor parallel, each loaded on its own in a run of the engine before the start takes any VRAM (the server's requests, `--drafting`'s own choice), keeps tensor parallel where it decodes `IK2_SPLIT_TP_TIE` (3%) faster, and remembers the choice beside the drafting's (`data/ik2-drafting.txt`: the cards, the model, the context, `--drafting`); where tensor parallel cannot run, the split without a second run; `maya --speed-calibration` measures again. `1` with `--gpus 2` to `8` (NVIDIA on Linux): the split tensor parallel - every expert in VRAM held in rows on every card (each card its gate / up rows of h and its down rows of y, the shares by each card's free VRAM in steps of 16 rows, the down rows making up what the gate / up steps left over), so all cards hold the same experts and every pick runs on all of them at once; the parts of h and y go through host memory every card maps where there is no peer access (GeForce cards), else peer to peer. `IK2_PART`'s arithmetic: the split's answers to the bit, with drafting or without. The misses are fetched in parts by every card; a prompt runs on GPU 0 with whole experts. Not with lane parity (mode A), `IK2_AHEAD`, the prompt on every card (`pfx`), `IK2_HOT`, `IK2_PEER_DIRECT_SIGNAL`, EXL3 packs, or NVFP4 experts on the tensor cores (`IK2_EXPERT_MMA=0` runs them in rows). Opt-in (the split stays the default; on 3× V100 Inkling 2 Small TP was slower, while on 8 GPUs RTX 3090 + 7× RTX 5060 Ti it measured 26.9 -> 39.6 tok/s without drafting, 33.5 -> 54.9 with it) |
| `IK2_SPLIT_PIN` | unset (opt-in) | the split: `0` keeps the experts the other cards hold out of RAM - copied to their cards from where the files are mapped at load - so the RAM holds only the experts no card holds (8 cards, Inkling 2 Small: the engine's RAM 115 -> 8 GB, decode the same; a prompt reads those experts from the page cache). `1`: every expert pinned in RAM as well; unset: out of RAM only where the RAM would not hold them all. With `IK2_SPLIT_TP` the experts in VRAM never have a copy in RAM either way |
| `IK2_WIN_PICKS` | on where it applies | drafting, NVIDIA, IQ2_XXS / IQ2_XS experts (Inkling 2 Small): a verify window's experts through the one-token kernels a pick at a time - the same rows as the window's own kernels, which are bound by their arithmetic there (3x V100: a 4-token window 125 ms against 146); `0`: the window's kernels |
| `MAYA_LINK_PICK` | measured | A pair without peer access (maya-ik2's two-GPU split, maya-mm3's layer split): at load the driver's copy and pinned host memory are timed on a chain of copies the engine's own size, and the shorter wait is taken. `driver` (or `off`): the driver's copy wherever its test passed. `MAYA_LINK_PICK_MARGIN`: the percent ours has to be shorter by (5) |
| `IK2_PEER_DIRECT_SIGNAL` | off | `--gpus 2`: `1` hands a layer's visit between the cards through a ring in host memory both map: GPU 0 writes x and the router's logits into a slot, GPU 1 (woken by an event) copies them in and writes its rows back with the visit's number, and GPU 0 takes the rows only where it has a pick of GPU 1's - most visits have none, so it waits for nothing. No copy either way, the same tokens (RTX 5080 + RTX 4060 Ti without P2P, Q4_K_XL: 67.4 -> 84.4 tok/s answers after a 302-token prompt, 66.9 -> 83.1 after 2,048; the first card busy 55 -> 77 percent of a token). A verify window of drafting keeps the copies. NVIDIA sm_70 and newer; a wait that runs out of time (5 s) stops the engine with its visit's number |
| `IK2_ROOM1_MB` | `256` | `--gpus 2`: the VRAM the second card leaves free beside its experts |
| `IK2_SUP` | picked at load: 4096, 8192 or 16384 | the tokens of one layer-major prompt pass (each pass copies every expert it misses once); a pass's scratch (~280 KB a token for Inkling 2 Small) comes out of the expert cache. Unset: 4096 doubled while the bigger pass's scratch stays within a ninth of GPU 0's free VRAM at load (measured before drafting's allocations, so drafting on and off pick the same), never past the context (`prompt passes: N tokens` in the log). 3x Tesla V100 32 GB + RAM, Inkling 2 Small: 8192 - an 8K prompt in one pass, +21% prompt speed at 8K, decode about -3% (a smaller expert tier). Another pass size can change the last bits of a prompt longer than 4096 tokens |
| `IK2_PFX` | `1` | `--gpus 2+`, Inkling 2 Small's layer-major prompt passes: every card runs its share of a layer's experts and GPU 0 adds the rows in index order (the same bits as GPU 0 alone); `0`: GPU 0 alone, every other card's expert streamed from RAM over its link |
| `IK2_PFX_LOG` | `0` | `1`: after each prompt pass, the experts each card ran and fetched, its busy time, the rows sent back to GPU 0 |
| `IK2_PFX_STAGE` | `4` | `IK2_PFX`: the staging slots each other card fetches RAM experts into |
| `IK2_PF_P` | `0.999` | the prompt prefetch: an expert is copied ahead when the chance that some token of the layer picks it is at least this |
| `IK2_WGMMA` | on | `0`: the mma.sync attention on Hopper too (the wgmma one needs a build with sm_90a) |
| `IK2_ALLOC` | mmap + register | `hostalloc`: the experts' host memory by `cudaHostAlloc`, which pins ~3 GiB/s (load 110-190 s instead of ~50-75 s) |
| `IK2_HOST` | pinned; `mmap` when every expert stays in VRAM | `mmap`: the experts read through the page cache instead of pinned (for a host without the RAM: unusably slow from network storage, 0.34 tok/s). With every expert in VRAM they are copied there straight from the mapped files and no pinned copy is kept (Inkling-2-Mini loads in 3 s from the page cache) |
| `IK2_FAST` | on when every expert fits in VRAM | the resident token path (docs/INKLING2.md 8): every expert in VRAM, a token's launches with nothing from the host between its embedding and its logits. `0`: tokens take the cache path |
| `IK2_GRAPH` | on | `0`: the resident path's launches one by one instead of a CUDA graph a token (for profiling: nsys does not see inside a graph) |
| `IK2_ATTN_MMA` | `1` | a token's attention on the tensor cores, a warp straight from the KV cache (65,536 tokens deep on an RTX 3090: 63 -> 77 tok/s with an FP16 cache, 53 -> 84 with FP8). `0`: the scalar kernels; `2`: the layers without a window only. A V100 (sm_70) takes its own kernel (`mma.m8n8k4`, 32 keys a warp step) |
| `IK2_ATTN_S8` | `1` on AMD | AMD (HIP) only: a token's attention reads an FP8 cache through `e4m3x4_h4_s8` (4 operations for two values, against `e4m3x4_h4`'s dozen), its 2^8 folded into the logit scale and the combine - the same values to the bit (RX 7900 XTX, Inkling 2 Mini, FP8 cache at 262,144: 90.7 -> 93.1 tok/s empty, 73.7 -> 76.2 at 60K deep, 57.3 -> 62.3 at 200K). `0`: `e4m3x4_h4` as before. NVIDIA is unchanged |
| `IK2_ATTN_RDNA` | `0` | AMD RDNA 3 / 4 (wave32) only, `1`: a token's attention on an FP8 cache (and the drafter's verify window) in `attn_decode_rdna_kernel` - `v_dot2` and DPP lane moves in place of `attn_decode_mma_kernel`'s emulated m16n8k16, the same blocks and combine, always the `e4m3x4_h4_s8` dequant (RX 7900 XTX, Inkling 2 Mini, FP8 cache at 262,144: 93.1 -> 96.3 tok/s empty, 76.5 -> 81.4 at 60K deep, 62.5 -> 66.7 at 200K). Its sums run in another order, so the logits are not `attn_decode_mma_kernel`'s to the bit (the drafter's window still matches the one-token path's). NVIDIA and wave64 builds are unchanged |
| `IK2_XE_ATTN` | unset: the tiled kernel | Intel GPUs (SYCL) only: a token's attention. Unset: the cache's keys in tiles of 16 a sub-group, a thread a key - it reads the key's whole K row and takes its K / V group's heads' dot products by itself (no sums across the lanes), one softmax rescale a head a tile, the tile's V rows read whole by the sub-group; 4 sub-groups share a chunk of a layer with a window. Its sums run in another order: the outputs within float rounding of the kernel before (at most 3.4e-6 of the largest value over 256 tokens after a real 62,188-token prompt, 5.1e-6 in `ik2_kernels_test`), so greedy answers part after some tokens. Arc B580, Inkling 2 Mini, FP8 cache, the CLI, 256 tokens after a real 62,188-token prompt: 18.8 -> 24.5 tok/s (the attention 15.3 -> 3.5 ms a token: 72 -> 317 GB/s); after a prompt placed deep (`IK2_DEPTH`): 31.2 -> 33.8 tok/s at 2,000, 25.5 -> 32.0 at 30,000, 22.5 -> 29.7 at 60,000, 17.9 -> 26.9 at 95,000 (the attention 22.0 -> 2.5 ms a token there). `IK2_DEPTH`'s rows before the prompt are zeros, which the card reads faster than real ones (2.5 ms at 95,000 would be 660 GB/s, more than the card's 456). `1` to `4`: the kernel before (a key read once for the heads of its K / V group, that many heads a thread; `4` was the default), `0`: the portable kernel |
| `IK2_EXPERT_MMA`, `IK2_EXPERT_MMA_SPLIT`, `IK2_EXPERT_MMA_SPLIT_DOWN` | `1`, `8`, `4` | a token's NVFP4 experts on the tensor cores straight from their blocks (resident path): the gate / up input as two FP16 limbs in two columns, a code times its scale exact in FP16, FP32 sums. A group of 16 rows is a block of `SPLIT` warps, each a stride of the 64-value blocks (the weights in flight). One RTX 3090, Inkling-2-Mini: 121 -> 127 tok/s. `0`: the scalar kernels (also what Q8_0 experts take). A V100 (sm_70) takes its own kernel (`mma.m8n8k4`; the same rows and splits) |
| `IK2_ARCH` | - | tests only: `70` or `75` runs an older GPU class's kernels on a newer GPU (Volta's everywhere; Turing's where the build has them, a `75-virtual` build) - docs/INKLING2.md section 6 |
| `IK2_DRAFT_WIDTH` | `8` | `--draft` on Inkling-2-Mini's resident path: the widest window a step verifies (the anchor and its drafts, 2 .. 8) |
| `IK2_DRAFT_ADAPT`, `IK2_DRAFT_PROBE`, `IK2_DRAFT_PROBE_W`, `IK2_DRAFT_DECAY`, `IK2_DRAFT_POS_DECAY`, `IK2_DRAFT_POLICY` | `1`, `4`, `4`, `0.85`, `0.9`, by position | the controller: a window only when its expected tokens over that width's measured time beat a plain token's - the expected tokens from the share of the drafts kept at each draft position (`POS_DECAY` how fast it is forgotten; `IK2_DRAFT_POLICY=geo`: one acceptance for every position, `DECAY`); after `PROBE` plain tokens one window `PROBE_W` wide to look again. `IK2_DRAFT_ADAPT=0`: always `IK2_DRAFT_WIDTH` wide |
| `IK2_DRAFT_CTX` | the context | the positions the drafter's layer without a window sees (the last ones; its cache FP16, 4 KB a position, or FP8, 2 KB) |
| `IK2_DRAFT_KV` | FP16 where it fits beside every expert, else FP8 | `f16` / `fp8`: the drafter's context rows of its layer without a window (FP8: K times 16, V times 4, E4M3 - the drafts only; at 262,144 tokens on a 24 GB card FP16's 1.0 GiB does not fit, FP8's 0.5 does) |
| `IK2_DRAFT_GRAPH`, `IK2_DRAFT_FOLD`, `IK2_DRAFT_ATTN` | on, `i8`, tensor cores | a GGUF (Q8_0) drafter: `IK2_DRAFT_GRAPH=0` its launches one by one instead of one recorded CUDA graph a draft count (2.7 -> 2.1 ms); `IK2_DRAFT_FOLD=f16` the Markov head's fold through the output head in FP16 instead of int8 rows (the same drafts, 0.35 ms more); `IK2_DRAFT_ATTN=scalar` its attention's F32 kernels instead of the tensor cores' over FP8 / FP16 context rows (a draft after 65K positions: 6.1 -> 2.0 ms) |
| `IK2_DRAFT_COUPLE` | on | a sampled request's tokens drawn with noise by (request, position, token) and the drafter's drafts with the same noise (the model's distribution exactly; more drafts kept). `0`: the drafter's best tokens, each kept with the model's probability of it |
| `IK2_DRAFT_CONF`, `IK2_DRAFT_REST` | on (a GGUF Q8_0 drafter on the model's GPU), `0` | the width from the drafter's own probability of each draft: the drafter drafts first (`IK2_DRAFT_WIDTH` - 1 drafts), the window then ends where the next draft's expected token no longer pays its slot's time at the rate the answer runs at - the chance a draft is kept comes from the record of the drafts the model judged, by probability and position, greedy and sampled requests apart (before any record: the drafter's probability itself) - and a plain token where even the first draft does not pay. `IK2_DRAFT_REUSE=1` (off by default): a block of drafts is used to its end - where the model took the block's own draft the drafts after it stand, where it took another token the Markov head alone drafts them again after that token (about a fortieth of the drafter's step on a Radeon 8065S), and the drafter's whole step runs only where no draft is left or a new block is expected to give more (greedy requests; `2`: sampled ones too - at temperature 1 on a Radeon 8065S prose gained 8% and code, tables and thinking lost 7-10%). `IK2_DRAFT_REST=N` (off by default; with `IK2_DRAFT_REUSE`): while the blocks lose time against plain tokens on balance the drafter rests between them, 4, 8 .. N plain tokens, longer after each block that lost; a block that clearly paid drafts again at once; each request starts without rests. The plain tokens' context rows for the drafter are written together before its next block. Both are opt-in: on a Radeon 8065S they made plain prose about 9% faster (still under drafting off) and six mixed prompts 2% faster, but the standard speed test's answers about 10% slower - the rests start too easily in text the drafter follows a little. `IK2_DRAFT_PROF=1`: the drafter's step timed by part (stderr, a measurement). The decision only: the tokens are the same. `IK2_DRAFT_CONF=0`: the width by position alone, as before |
| `IK2_DRAFT_START`, `IK2_DRAFT_LEARN` | `1` (AMD: `0`), `16` | how `IK2_DRAFT_CONF`'s rule starts. `1`: a start chooses its windows by position with the costs it always started from, the record of the drafts judged learning from those windows, and the rule by the drafter's probability takes over - greedy and sampled requests each on their own record - once every probability bin that holds a tenth of the judged drafts or more has `IK2_DRAFT_LEARN` of them (16: four times the weight the rule gives the drafter's own probability); the costs then become the measured ones (the plain token's, the windows' without the drafter's step). `0`: the rule from a start's first token, the first plain token's time scaling the widths' costs - the default on AMD, where it was measured so. The decision only: the answers are the same |
| `IK2_DRAFT_VOCAB`, `IK2_DRAFT_VOCAB_N`, `IK2_DRAFT_VOCAB_DYN` | off (`data/draft-vocab-ik2mini.bin` on NVIDIA Mini configs), `32768`, `4096` | a file of int32 token ids, the most frequent first: the drafter picks its drafts among the first `IK2_DRAFT_VOCAB_N` of them (on an FP16 or planar Q8_0 head, including an EXL3 head's planar Q8_0 decode, with the drafter on the model's GPU) - a drafting step then reads that many rows of the head instead of the whole vocabulary's. On planar Q8_0 heads, `IK2_DRAFT_VOCAB_DYN` (default `4096`) reserves additional dynamic rows populated on the fly from each conversation's tokens outside the static list. The drafts only: the model verifies every draft over its whole vocabulary, so answers are unchanged |
| `IK2_SPEC_LOG` | off | measurement: a file that takes a line a step of every request - `R` a request (its temperature), `P position token ms` a plain token, `W position width source anchor kept \| draft:probability .. \| the model's tokens ..` a window (source `M` / `C` the drafter, `L` the prompt lookup) with `t drafting-ms window-ms` after it, `D position ms \| draft:probability ..` drafts that gave no window, `H position kind judged-drafts` the step the rule by the drafter's probability takes over at (`IK2_DRAFT_START`; kind `0` greedy, `1` sampled) |
| `IK2_COLS_AHEAD`, `IK2_ATTN_TOKS`, `IK2_ATTN_SHARE`, `IK2_GATE_TOKS`, `IK2_BLOCK_FUSE` | on | A/B switches (`0`) of the exact window, each the same values to the bit: the dense products with their loads asked for ahead (a window of 5: 7.6 -> 3.4 ms); the tokens' attention as one launch; on a layer without a sliding window the tokens' queries on a key's rows read once (65K positions, a window of 5: 0.84 -> about 0.36 ms a visit); the loop gates' dots a block a (rank, gate) for every token; a layer's two convs and its norms sharing launches |
| `IK2_SPEC_PROF`, `IK2_BLOCK_WARM`, `IK2_WINDOW_CHECK` | off | measurement: a step's drafting, window and rest, and each step's width and drafts kept; the windows' graphs recorded before the first request (a `--tokens` run's timing); the first n windows compared with the one-token path row for row |
| `IK2_BLOCK`, `IK2_BLOCK_CHECK` | `1`, `0` | `0`: a verify window through forward() instead of the block path; `n`: the first n windows through both, their logits compared |
| `IK2_RG_SLOTS` | 96 tokens' picks | with every expert in VRAM, a prompt of up to this many slots (tokens x picks) has its experts read by groups - an expert's blocks once for up to 8 of its tokens - instead of decoded to FP16 for a GEMM (a chat turn of 12 new tokens 118 -> 56 ms). `0`: never |
| `IK2_CAND` | on | sampling takes the largest logits found on the device (a thousand and a few more) instead of the vocabulary's logits every token (100 -> 110 tok/s at temperature 1; the same tokens for the same seed). `0`: the logits |
| `IK2_BATCH_PREFILL` | off | `1` (NVIDIA, one GPU, every expert of a prompt chunk in VRAM): a chunk of 64 tokens or more gathers its routed rows once, grouped by expert, runs one SwiGLU over all of them and sums each token's picks in expert order (`moe_rows_combine`, as the AMD path does) - a gather, a SwiGLU and an add a chunk instead of one each an expert; the same tokens. On an RTX 3090 (FP8 K / V, 229,376 context, no drafter): 2,154 -> 2,362 tok/s on 12K-token prompts, 1,962 -> 2,087 on 48K (medians of three alternating runs each); from alesha-pro/maya-inkling-mini |
| `IK2_SESSION_CACHE_GB`, `IK2_SESSION_CACHE_MIN` | off, `1024` | `--serve` (one conversation at a time): a conversation the next request does not continue is put aside in this many GiB of host RAM (its last snapshot's states and windows, the full layers' K / V rows, the drafter's context) instead of dropped, least recently used out first; a later request that continues it takes it up from there - the same tokens, and on an RTX 3090 0.4-0.8 s instead of reading 12K-30K tokens again (docs/INKLING2.md section 8). Off with `--parallel` and with the K / V cache streamed from RAM. Conversations shorter than `IK2_SESSION_CACHE_MIN` tokens are not kept |
| `IK2_PAR_DECODE_PCT` | `0` | `--parallel`: time-budgeted decode interleaving while another conversation is reading its prompt. `1`–`90` gives active writers `pct / (100 - pct)` of each prompt pass's time to decode before the next prompt pass (default `0`: one decode step per prompt pass, as before; same greedy outputs) |
| `IK2_FLASH`, `IK2_MV`, `IK2_GROUP`, `IK2_OVERLAP`, `IK2_PREFETCH`, `IK2_SCAN`, `IK2_RELB`, `IK2_BORROW` | on | A/B switches (`0`): the paths these replaced - the attention through logits in memory, few tokens' experts through the GEMMs, no grouping, copies on the compute stream, no prefetch, plain LRU in prompt passes, no relative-bias table, no scratch lent from the cache for long prompts |
| `IK2_DENSE` | FP16; `q8` when every expert stays in VRAM | `q8`: the dense weights kept as the GGUF's Q8_0 blocks (half an FP16 copy's bytes), a token's products straight over them, planar (`mv_q8p`); a prompt chunk decodes a matrix to FP16 for its GEMM. `f16`: the FP16 copy |
| `IK2_PROF`, `IK2_STATS` | off | each request's time by phase; where its experts came from (cached, prefetched, copied on a miss, the CPU) |
| `IK2_TRACE`, `IK2_POP_OUT`, `IK2_FORCE`, `IK2_LOGITS_OUT`, `IK2_MARGIN`, `IK2_VERIFY_CHECK`, `IK2_UP_MS`, `IK2_ALLOC_THREADS` | off | measurement: every layer's picks to a file; the pick counts (for `IK2_WARM`); fixed tokens fed (`--tokens` runs: two builds compared on the same text, and how often each one's pick agrees); every generated token's logits to a file (with `IK2_FORCE`: two builds' logits over the same tokens); the drafter's checks (`--draft`); the CPU lane's estimate of an expert's copy time; threads allocating host memory |

## GLM-5.3 (744B)

GLM-5.3 ([the model's page](GLM53.md)) runs on the same engine as GLM-5.3-Flash, so the GLM settings above apply to it
too (the expert tiers, the CPU lane, `MAYA_GLM_SPLIT`, `MAYA_GLM_PREFETCH_*`, `MAYA_GLM_ROW_HALVES`, the thinking
budget, ...). Its thinking budget is 32768 tokens by default - also at Max, its default level - and up to 65536 for a
request that asks for Max itself (its own `reasoning_effort` / `output_config.effort` / `thinking`, or a Max picked in
the web chat), as far as its `max_tokens` or the context left keeps 32768 tokens for the answer, while the budget is
that default; a budget the user set (the dashboard's field, or another `"thinking_budget"` in the config) applies at
every level ([the model's page](GLM53.md#its-defaults)). Its own:

| Setting | Default | What it does |
|---|---|---|
| `MAYA_GLM_KV_INT8` | on (1) | its latent cache in INT8: 64,352 bytes a token; `0` (or `--kv fp16`): FP16, 102,272 bytes a token |
| `--kv-streaming on`, `--kv-resident N` | off (the setup) | opt-in on GLM-5.3: the latent and k_pe caches (53,088 bytes a token) in pinned RAM with N positions of each layer in VRAM (20,480 at least); the indexer's keys (11,264 bytes a token) stay in VRAM. `on` without a window streams only when the whole cache does not fit beside the expert pools. The Models page takes both, and a setup again keeps them ([the model's page](GLM53.md#context-and-memory)) |
| `MAYA_GLM_IDX_FP16` | off | `1`: the indexer's keys in FP16 instead of F32 (58,720 bytes a token with the INT8 latent); the indexer picks from FP16 scores, so the answers can differ |
| `MAYA_GLM_DSA_GRAPHS` | off | `1`: a token's attention steps run as GPU graphs (fewer launches a token). A request can turn them off for itself (`"graphs": false`, below) |
| `MAYA_GLM_LANE_ROW4` | on (`auto` on AMD Zen / Zen+) | `0`: off. On, the CPU lane computes four rows of an expert's matrix at once (x86-64 CPUs with AVX2, FMA and F16C; other CPUs ignore it), with the same results bit for bit; a request can switch it (`lane_row4`). `auto`: only for the expert formats where that timed faster on this CPU than ggml-cpu's own row - timed once, at a format's first use, on rows read from RAM (`MAYA_GLM_LANE_ROW4_VERBOSE=1` logs the two speeds). It is the default on AMD Zen / Zen+, where ggml-cpu's row is the faster for every format but IQ1_S (a Threadripper 1950X runs the four rows at 0.63-0.76x). On a CPU with performance and efficient cores the timing sees only the kind of core its thread runs on |
| `MAYA_GLM_NGRAM_DRAFT` | off | `1`: where the conversation repeats itself (edits, quoted code, tool-call arguments), the tokens that followed the earlier occurrence are drafted instead of the MTP block's (`MAYA_GLM_NGRAM_MIN`, default 3: the shortest match that drafts; `MAYA_GLM_NGRAM_MAX`, default 4, at most 8: the longest draft); the model checks every drafted token, as it checks the MTP block's |
| `MAYA_GLM_PROMPT_CACHE_DIR` | unset (off) | a folder on a fast SSD: the conversation the engine holds is saved there before another one takes its place, and a later prompt that starts with a saved conversation goes on from it instead of reading that part again. `MAYA_GLM_PROMPT_CACHE_GB` caps the folder (64), `MAYA_GLM_PROMPT_CACHE_MIN` (512 tokens) is the shortest one kept, `MAYA_GLM_PROMPT_CACHE_MAX` (64) the number kept. The kept-conversation slots are off while it is on |
| `MAYA_GLM_SPLIT_CARDS` | unset | `"<free GiB>:<GB/s>[:<name>],..."`, one entry for each GPU the engine is given: the layer split is planned for those cards instead of the ones it finds - to see the split another set of cards would get (`MAYA_GLM_SPLIT_LOG=1` prints every placement it weighed) |

**A request's own engine settings.** A request to GLM-5.3 can set these in its `"strata_tune"` object (beside
`pcie_frac`, `cpu_threads`, `read_chunks` and `spec`); the engine applies them from the request's first token and puts
every one the request leaves out back to how it started, so a request without them runs exactly as the engine
started. A value out of range, or of the wrong type, is dropped.

| Key | Values | The start setting it overrides |
|---|---|---|
| `promote_min` | 0..65535 | `MAYA_GLM_PROMOTE_MIN` |
| `prefetch_n` | 0..2 | `MAYA_GLM_PREFETCH_N` (above 0 the decode graphs stay off) |
| `prefetch_at` | `route`, `fetch`, `cpu` | `MAYA_GLM_PREFETCH_AT` |
| `prefetch_rank` | 0..64 | `MAYA_GLM_PREFETCH_RANK` (0: any rank) |
| `prefetch_blocks` | 0..1024 | `MAYA_GLM_PREFETCH_BLOCKS` (0: half the GPU's SMs) |
| `mtp_keep` | 0..8 | `MAYA_GLM_MTP_KEEP` |
| `cpu_split` | 0..64 | `MAYA_GLM_CPU_SPLIT` (0: about 48 pieces in all) |
| `vram_evict` | `lfu`, `lru` | `MAYA_GLM_VRAM_EVICT` |
| `ngram` | true / false | `MAYA_GLM_NGRAM_DRAFT` |
| `lane_row4` | true / false | `MAYA_GLM_LANE_ROW4` |
| `graphs` | true / false | false: this request decodes without the attention's CUDA graphs |
| `pcie_frac_head` | 0..1 | the CPU lane's share for the parts of a draft's verification head (the rest keep `pcie_frac`) |

## HIP EXL3 single-row matrix jobs

HIP automatically uses a smaller EXL3 matrix-vector kernel when every job in a batch has one activation row.
It keeps workspace for one row instead of eight. A batch containing any multi-row job keeps the generic kernel.
No setting is needed. Set `DS4_EXL3_MV1=0` in the engine configuration's `env` and restart to force the generic
path; unset it or use `1` to restore automatic single-row selection. Use this exact spelling for the kernel switch.

The input-split planner stays unchanged, preserving the order of partial sums. This does not expand weights, reserve
another expert cache, or change model quantization. It affects native EXL3 matrix jobs; GGUF jobs use their own path.

Validation command after building `exl3_test` on an idle GPU:

```sh
ctest --test-dir build-hip -R '^(exl3_test|exl3_mv1_test|exl3_mv_generic_test)$' --output-on-failure
```

The default, explicit-enable and opt-out tests run the existing CPU-reference and exact multi-row checks, plus mixed one-/three-row batches with
strided inputs and guarded outputs. It includes integer EXL3 bitrates with all three codebooks and the supported
half-integer bitrates. A controlled DS4 native-driver screen on three R9700s, based on v1.1.27, measured 3.4-5.0% higher generation
throughput with draft proposals disabled, and about 0.7% with MTP. Expert placement was frozen and adjacent on/off
requests shared one loaded model; the drafter stayed loaded in both modes. A separate fresh-load comparison was
inconclusive because the controls drifted. These are limited model measurements, not production API acceptance or
a general speed guarantee. Full-vocabulary diagnostic dumps matched across settings and repeats on the tested
states; other GPU architectures and broader workloads remain unvalidated.

## AMD: setting up with a ROCm older than 7

The HIP setup takes ROCm 7 or newer. A distribution's own ROCm 6.x packages (Debian's 6.4 under `/usr`, hipBLAS 2.x) are
untested and refused unless this is set when the setup or `--check` runs (in the shell, not the config's `"env"`); see
[AMD_MAYA.md](AMD_MAYA.md). With ROCm 7 the setting does nothing.

| Variable | Default | What it does |
|---|---|---|
| `MAYA_HIP_ALLOW_ROCM6` | unset (ROCm 6 refused) | `1`: the setup goes on with a ROCm 6.x, with a warning (untested: the build or the engine may fail); the build then takes hipBLAS 2's `HIPBLAS_V2` API and leaves out `hipblasSetWorkspace`, which hipBLAS 2 does not have |

## Qwen4-35B-A3B

Qwen4-35B-A3B runs on `maya-qwen4moe`. Its full switch list is in [docs/qwen4moe/SWITCHES.md](qwen4moe/SWITCHES.md).
See [Choosing the GPU cache](QWEN4.md#choosing-the-gpu-cache) for KVarN, FP16 tails and CUDA prefill.

| Variable | Default | What it does |
|---|---|---|
| `MAYA_Q4_GPU_PEER` | unset (probe each GPU pair) | Multi-GPU CUDA / HIP: after enabling peer access between GPUs, `maya-qwen4moe` probes each pair with a 1 MiB round-trip copy and disables peer access in both directions when a PCIe fabric silently reads back zeros (ACS/IOMMU), staging copies through the host instead. `0` or `off` forces host-staged copies for every pair (same answers; useful for troubleshooting or A/B checks). Single-GPU runs ignore it |
| `MAYA_Q4_RES16` | unset (`2` / `fp16`) | CUDA `maya-qwen4moe` prompt fast path: stores the prefill residual stream in 16-bit (`2` or `fp16` for FP16, `1` or `bf16` for BF16) to cut memory bandwidth during prompt reading; `0` keeps the full FP32 residual stream. Ignored under `--repeatable` (which always uses FP32) |
| `MAYA_Q4_POOL_SPIN_US` | `0` | Opt-in microseconds (`0..1000000`) that `maya-qwen4moe`'s CPU thread pool spins before sleeping on a condition variable between jobs (`0`: sleep immediately, default) |

## NemoChonk Nano: the CPU lane's flow pipeline

On one socket, the CPU lane runs a layer's RAM experts as one "flow": a single barrier, with every thread taking the
next up or down band as soon as it is ready. `MAYA_NC_CPU_FLOW=0` runs the same bands as two passes (all up bands,
then all down bands) instead. The default (`1`) is today's behaviour.

Each output row is still computed once, by the same kernel, so answers agree with the default within the engine's
usual run-to-run differences. Try `0` if your CPU lane decodes slowly: on a 14-core Cascade Lake-X (i9-10940X, two RTX 30-series GPUs, about
11,600 of the 14,300 routed experts in RAM) it raised Maya-L decode with drafting off from 28.8 to 49.2 tok/s, and
Maya-M from 47.3 to 50.4 tok/s. Prefill is unchanged: prompts route to more than 64 distinct experts per layer, and
those already take the two-pass path.

## NemoChonk Nano: session parking (`MAYA_NC_SLOT_KEEP`)

When serving with `--parallel 1` (or switching conversations on a slot), setting `MAYA_NC_SLOT_KEEP=1` parks the
switched-out conversation's full state (sparse-attention KV cache in its active F16/Q8/F32 format, indexer KV,
GDP recurrent/conv state, optional MTP state, and restore points) in host RAM so resuming it later reads only the new
turn's tokens instead of re-prefilling from token 0. On clean shutdown (`QUIT`), parked and live conversations are
written with CRC-32 checksums to a `.ncslots` file on disk and reloaded on the next start when the model, engine
version, geometry, and KV format match. Works on all backends (CPU, CUDA, HIP, and SYCL), including `--kv auto`,
`--kv-streaming on`, and multi-GPU TP/pipeline layouts.

- `MAYA_NC_SLOT_KEEP` (default `0`): `1` enables RAM parking on conversation switches and `.ncslots` disk persistence across restarts.
- `MAYA_NC_SLOT_CAP` (default `4`, `0..64`): maximum number of parked conversations kept in RAM besides the live one (LRU eviction).
- `MAYA_NC_SLOT_MIN` (default `1024`): minimum unshared tokens a conversation must have before it is parked on a switch.
- `MAYA_NC_SLOT_MIB` (default `0`, unlimited): RAM cap in MiB for parked conversations (evicts least-recently-used first; at least one conversation is kept).
- `MAYA_NC_SLOT_FILE` (default `<model>.ncslots`): path to the on-disk persistence file written at `QUIT` and read at startup. `off` keeps conversations in RAM only.
- `MAYA_NC_SLOT_FILE_MIB` (default `16384`): maximum size in MiB of the `.ncslots` file.
- `MAYA_NC_SLOT_POINTS` (default `0` = all, `0..64`): how many restore points a parked conversation keeps. Each one is a copy of
  the GDP recurrent state (about 32 MB on the 95B model), so with many parked conversations a small number saves most of the RAM.
- `MAYA_NC_SLOT_SHARE` (default `1` with `--parallel` above 1): the slots of a parallel server share one set of parked
  conversations. A request continues the conversation it belongs to on whichever slot is free, and a new conversation that
  only shares its beginning with another one (the same system prompt) starts from a copy of that beginning, which leaves the
  other conversation whole. `0` gives every slot its own set, as before.

The legacy `MAYA_Q4_SLOT_KEEP`, `MAYA_Q4_SLOT_CAP`, `MAYA_Q4_SLOT_MIN`, `MAYA_Q4_SLOT_MIB`, `MAYA_Q4_SLOT_FILE`, and
`MAYA_Q4_SLOT_FILE_MIB` names continue to work as fallbacks whenever the corresponding `MAYA_NC_SLOT_*` variable is
unset.

## NemoChonk Nano: thinking off (`MAYA_NC_THINK_OFF`)

| Setting | Default | What it does |
|---|---|---|
| `MAYA_NC_THINK_OFF=1` | off | Opt-in real "thinking off" for Mistral 5 Nano. Its chat template has no off level, so `enable_thinking: false` and `reasoning_effort: "none"` run at `low`, where the model still opens `[THINK]` and reasons. With this set, a request that turns thinking off and has no tools and no server prefill gets an empty `[THINK][/THINK]` at the end of its prompt (as GLM's gets an empty `</think>`), so the first generated token is the answer's. The template still sees `low`. Requests with thinking on, with tools or a forced tool call are unchanged; unset, every request is unchanged |

## NemoChonk Nano: repeatable mode (`--repeatable` / `MAYA_NC_REPEATABLE`)

| Setting | Default | What it does |
|---|---|---|
| `--repeatable` / `MAYA_NC_REPEATABLE=1` | off | Opt-in cross-start repeatability for `maya-nemochonk` (zero speed cost to default runs): freezes `draft_policy` to its fixed cost curve and deterministic draft step cost (ignoring wall-clock `draft_ms`/`verify_ms` so greedy MTP chooses identical draft windows across starts), replaces load-time wall-clock `PrefillStageCost` microbenchmarks with deterministic fixed seeds, skips the startup multi-GPU bandwidth probe (`MAYA_NC_BW_PROBE`), and disables runtime expert promotion/rebalancing/hot-swapping (`promote_enabled_ = false`, `rebalance_every_ = 0`, `hot_swap_ = false`) |
| `MAYA_NC_DRAFT_PROG_CONF=1` | `0` (off) | Opt-in progressive per-step confidence schedule for sampled MTP drafting (applied identically in both nucleus and full-row paths: step 1 capped at `0.22`, step 2 unchanged, step 3+ floored at `0.65`, still honouring `spec_n_min` free steps). Off by default so explicit and default `spec_min_p` thresholds are honoured verbatim; automatically ignored whenever `--spec-min-p` / `spec_min_p` is set explicitly or `--repeatable` / `MAYA_NC_REPEATABLE=1` is active. Note: enabling this changes the number of sampled draft proposals and therefore the RNG draw order for acceptance/residual sampling on fixed seeds, while preserving the exact target sampling distribution |

## NemoChonk Nano: the vision tower's GPU (`MAYA_NC_VISION_GPU`, opt-in)

With `--mmproj`, NemoChonk Nano's vision tower runs on demand on a GPU (its weights are uploaded per picture, nothing
stays resident) - the first GPU of `--gpus` unless `--vision-cpu` is given. On several GPUs the first one is often the
fullest. This setting picks another one. Nothing changes while it is unset.

| Variable | Default | What it does |
|---|---|---|
| `MAYA_NC_VISION_GPU` | unset (the first GPU of `--gpus`) | `N`: run the vision tower on CUDA device `N` (numbered as in `--gpus`). The load line `vision mmproj ... (on-demand GPU N, 0 MiB resident)` shows the choice; a value that is not a number, or a GPU outside `--gpus`, is ignored with a log line. No effect with `--vision-cpu` or the CPU backend. |
| `MAYA_NC_VISION_CACHE_MIB` | auto (`1/32` of host RAM, clamped to `512..4096` MiB; `2048` MiB fallback) | Host RAM budget in MiB for cached picture embeddings in `--serve` (`0` disables the cache). Pictures whose token spans are wholly covered by the reused KV prefix skip vision encoding regardless of cache size. |

## NemoChonk Nano: SSD-tier prefill acceleration (`MAYA_NC_SSD_*`)

| Setting | Default | What it does |
|---|---|---|
| `MAYA_NC_SSD_THREADS` | `min(max(8, cores), 12)` on Windows, `min(cores, 8)` on POSIX | Number of persistent worker threads in `nc::tiers::SsdIoPool` (`1..32`) used for offset-sorted parallel SSD expert reads |
| `MAYA_NC_SSD_HOST_MOE=1` | `0` (off) | Opt-in prefill path (`T >= 32`, single-NUMA host pool) that routes already-staged tier-2 SSD experts in `ssd_ring_up_h` through the host CPU/hybrid MoE lane instead of reading mapped host memory over PCIe inside grouped GPU WMMA kernels |
| `MAYA_NC_SSD_PREFETCH=1` | `0` (off) | Opt-in double-buffered asynchronous layer `L+1` SSD expert prefetch for single-GPU non-TP prefills (`T >= 256`). Sizes the SSD staging ring into two disjoint half-banks (up to `768` slots) so layer `L+1` reads from NVMe while GPU/CPU compute layer `L` |

## NemoChonk Nano: KV staging for long prompts (`MAYA_NC_KV_STAGE`, CUDA, opt-in)

With `--kv-streaming on` the K / V rows live in pinned host RAM and only the newest `--kv-resident` rows sit in VRAM.
A long prompt chunk then reads the selected history over PCIe row by row, which is slow. With `MAYA_NC_KV_STAGE=1`
each prompt chunk copies the layer's history from the pinned copy into a VRAM staging buffer in large transfers, and
the tensor-core attention kernels read it from there. When the history is larger than the buffer, it is streamed
through the buffer in pieces: each query's selected positions are sorted once, every piece attends to the selected
positions inside its own range, and the pieces are folded into one running softmax (FlashAttention's m, l, O), so the
staging buffer stays a fixed size however long the context grows. Decode and prompts that fit in the resident window do
not change, and nothing changes while `MAYA_NC_KV_STAGE` is unset. The planner holds the staging buffer in each GPU's
budget up front, so the layer split / tensor-parallel shares are sized around it.

| Variable | Default | What it does |
|---|---|---|
| `MAYA_NC_KV_STAGE` | unset (off) | `1`: stage a prompt chunk's K / V history in VRAM as above. CUDA only (HIP and SYCL builds keep the per-row path); needs `--kv-streaming on`, not `--kv auto` or KVarN/`q8+pt`. Opt-in because it holds VRAM per GPU and the pieces change the order of the softmax's sums (prompt answers can differ in the last bits; greedy output matched word for word in our checks) |
| `MAYA_NC_KV_STAGE_ROWS` | 65536 (the whole context when `MAYA_NC_KV_PIECES=0`) | rows each GPU's staging buffer holds (capped at the context). With F16 K / V, 64K rows hold 64 MiB on each GPU (the engine logs it in its `kv-stage plan:` line). Raise it to stage a longer history whole; a smaller buffer costs more pieces per chunk, not more VRAM |
| `MAYA_NC_KV_PIECES` | `1` (when staging is on) | `0`: no pieces, a history larger than the staging buffer is read per row from host RAM as without staging (an A/B switch). Pieces need F16 K / V (`--kv f16`), 256-wide heads and a CUDA GPU with tensor cores (sm_70 or newer); other layouts read per row |
| `MAYA_NC_KV_IDX_HOST` | unset (off) | `1`: with `--kv-streaming on`, keep the indexer's key cache in host RAM too (frees its VRAM; the indexer then reads it over PCIe). Without it the planner moves it to host RAM only when the layer's KV would not fit |

Measured on 3x RTX 3090 (PCIe, P2P), `--tp 3`, Mistral 5 Nano MXFP4, 1M-token context, K / V streamed,
`--kv-resident 8192`: prompt reading at 337K tokens 491 tok/s with per-row host reads, 2,277 tok/s with
`MAYA_NC_KV_STAGE=1` (pieces). At 768K context: 3,246 tok/s at 98K tokens, 2,206 tok/s at 352K tokens. Decode is the
same (92-94 tok/s at 337K tokens). Greedy (temperature 0) output matched word for word with staging off.

## NemoChonk Nano: the TP index on GPU 0 only (`MAYA_NC_TP_IDX0`, CUDA, opt-in)

Under tensor parallel (`--tp N`) every GPU keeps a full copy of the sparse indexer's key cache, 2 GiB per GPU at
1M context. With this setting only GPU 0 keeps it: GPU 0 scores the rows and picks each query's top-k, and pushes
the picks over P2P to the other GPUs, which attend to their own heads with them. The other GPUs get that VRAM back
(the load line says how much) for weights, the KV ring or a longer context.

A prompt chunk then reads its picked rows with the chunked attention kernel of `MAYA_NC_KV_PIECES` on every GPU:
from VRAM, or with `--kv-streaming on` past the resident window, from host RAM through a staging buffer (64K rows,
as with `MAYA_NC_KV_STAGE`, made even when that is unset). That kernel sums in another order than the default one,
so logprobs differ by a few hundredths and a near-tie between two tokens can flip. Hence opt-in.

| Variable | Default | What it does |
|---|---|---|
| `MAYA_NC_TP_IDX0` | `0` | `1`: keep the TP trunk's sparse index on GPU 0 only and broadcast the selections. Used with F16 K/V (`--kv f16`), the index in VRAM, tensor-core CUDA GPUs (sm_70+) and 2-4 GPUs with classic full-mesh P2P between them (including `--parallel` above 1, where GPU 0 holds every conversation's index); otherwise the index stays replicated (without P2P the load says so). CUDA only. |

## NemoChonk Nano: several conversations at once (`--parallel`, opt-in extras)

With `--parallel N` the server keeps N conversations. Each turn it reads a prompt chunk for every conversation that
is reading, then advances every decoding conversation by one token; by default those tokens run one after another.
These settings make that faster. Each one is off while unset.

| Variable | Default | What it does |
|---|---|---|
| `MAYA_NC_BATCH` | `0` | `1`: under tensor parallel (CUDA, non-extended KV), the decoding conversations' tokens go through the layers as one batch of rows: weight GEMMs, MoE and all-reduces run once for all of them; the KV store, indexer/top-k (with `MAYA_NC_TP_IDX0` support), sparse attention and recurrence run per row on that row's conversation, with MTP catch-up supported. Up to 8 rows (the verify window). A batch of rows rounds differently than single rows, so logprobs differ by a few hundredths (and depend on which conversations share a step). |
| `MAYA_NC_BATCH_NUCLEUS` | `1` | With `MAYA_NC_BATCH=1`: rows whose sampler takes the compact top-k/top-p summary get it from the GPU, as the one-conversation path does. `0` copies every row's logits (the reference). |
| `MAYA_NC_BATCH_MERGE` | `0` | `1`: with `MAYA_NC_BATCH=1` and `MAYA_NC_TP_IDX0=1`, a batched step's sparse layers store every conversation's K/V and index keys, and run their attention, in one launch each instead of one per conversation; the GPUs holding a conversation's index select first, so the others wait once per owner. The same arithmetic per row. A step it does not cover (a row group across the top-k length, widths without the fast kernels) runs as before. CUDA, tensor parallel. |
| `MAYA_NC_GDP_MERGE` | `0` | `1`: with `MAYA_NC_BATCH=1`, a batched step of 2 to 8 conversations runs the DeltaProduct layers' conv and recurrence in one launch each instead of one per conversation. The same arithmetic per conversation. CUDA, tensor parallel. |
| `MAYA_NC_BATCH_GRAPH` | `0` | `1`: with `MAYA_NC_BATCH=1`, `MAYA_NC_TP_IDX0=1` and `MAYA_NC_BATCH_MERGE=1`, a batched step is captured as one CUDA graph per GPU for each ordered set of conversations and replayed. What a graph holds by value is compared before every replay; a difference captures it again. Steps it does not cover run uncaptured. `MAYA_NC_GRAPH=0` turns it off too. |
| `MAYA_NC_BATCH_GRAPH_MAX` | `12`; `64` with `MAYA_NC_BATCH_GRAPH_WIN=1` | With `MAYA_NC_BATCH_GRAPH=1`: sets of conversations whose graphs are kept, least recently used first out. |
| `MAYA_NC_BATCH_GRAPH_LOG` | `0` | `1`: with `MAYA_NC_BATCH_GRAPH=1`, print every capture with its cost and, at exit, the steps replayed and uncaptured. |
| `MAYA_NC_BATCH_GRAPH_WIN` | `0` | `1`: with `MAYA_NC_BATCH_GRAPH=1`, a batched step that holds verify windows (`MAYA_NC_BATCH_DRAFT`) is captured and replayed too, one graph per GPU for each composition: the step's conversations and each one's rows. Each row's position is read from device memory and the rows' embeddings are launched before the graph; every pointer and count a captured launch holds is compared before a replay. A composition with a window is captured the second time it is seen. With the setting a step's conversations run in ascending sequence order (plain steps too), so the round's turn order does not multiply the compositions. |
| `MAYA_NC_PREFILL_INTERLEAVE` | unset (off) | `<tokens>[,<rounds>[,<pct>]]`: while another conversation decodes, read one prompt a turn (in turn), in chunks of at most `<tokens>` (`0`: the normal chunk), then at least `<rounds>` decode rounds, more while they take under `<pct>`% (default 25) of the turn. Keeps decoding conversations moving while a long prompt arrives. `0`: off. |
| `MAYA_NC_SEQ_PREALLOC` | `0` | `1`: make every conversation's state (pinned host K/V, VRAM ring) before READY, so the first request to each slot does not wait for it. |
| `MAYA_NC_PAR_DRAFT_MAX` | `0` | `1`-`8`: with `--parallel` above 1, drafting runs only while at most this many conversations decode; with more, no conversation drafts and every one's single token goes through the batched step (`MAYA_NC_BATCH` makes that one step on the TP path). `0` (default): every conversation drafts, as upstream does. |
| `MAYA_NC_BATCH_DRAFT` | unset (off) | `mtp`: with `--parallel` above 1 and drafting on, while more conversations decode than `MAYA_NC_PAR_DRAFT_MAX` (more than one when that is `0`), a round is planned for all of them together. Every conversation plans up to the MTP head (its prompt lookup first, as alone); the head then drafts for all that ask it in one batched draft, one pass of the head per draft depth instead of one per conversation and draft; the round's drafts are fitted to the rows of one batched step by expected value (a draft rides while it raises the step's expected tokens per millisecond; the cost of a row is measured from the rounds; a request's `spec_n_min` drafts ride while a row is left), and every conversation's pending token and drafts are verified in that one step as its verify window. With the head's top tokens the pick is made on the GPU, every depth is launched at once and the host waits once; a request that draws its drafts from the head's rows takes a host wait per depth. Drafts only propose: every written token is decided by the main model's row with the accept rule a conversation alone uses. With fewer conversations a round is exactly the one without the setting. The batched pass needs CUDA, tensor parallel and `MAYA_NC_BATCH=1` (about 1 KiB of VRAM on GPU 0); elsewhere the head is asked one conversation after another and the windows are appended one by one. |
| `MAYA_NC_BATCH_FIT_CONVS=1` | off | `MAYA_NC_BATCH_DRAFT=mtp`: the fit that decides which drafts ride in a batched step weighs a draft's confidence against what a row adds to the step. That cost came from one line through the round times of every row count, which mixes steps of one or two conversations (one or two rows) with steps of four: 1.1 to 2.4 ms a row where a fifth to eighth row of four conversations adds about 0.65 ms, so drafts that pay were cut. With the setting the cost is the slope within steps of the same conversation count and the step's time is that count's own. A round held up by something else counts at 1.5 times the mean at most, and after 32 rounds in a row whose drafts were all cut one round's drafts ride whatever the cost, so that a cost that came out too high is measured again. Changes which drafts are verified, never a written token. `MAYA_NC_BATCH_DRAFT_STATS=1` prints the cost in use. |
| `MAYA_NC_BATCH_DRAFT_STATS` | `0` | `1`: with `MAYA_NC_BATCH_DRAFT=mtp`, when a request ends, log the batched-drafting rounds by row count (rounds, mean time split into the batched draft, the step and the rest), the chains and head steps drafted, the drafts proposed and cut by the fit, and the measured cost of a row. |

Also with `--parallel`: when slot sharing is off, a request goes to the conversation whose live or set-aside state
reaches furthest into its prompt, so a returning conversation finds the state it parked in another slot.
`MAYA_NC_TP_IDX0=1` also works with `--parallel` above 1 (GPU 0 holds every conversation's index).

## NemoChonk Nano: index pool, index owner per conversation, load-time buffers (with `MAYA_NC_TP_IDX0=1`)

With `MAYA_NC_TP_IDX0=1` (opt-in) the trunk's sparse index lives on one GPU per conversation. These settings refine
that and size the load around it. Without `MAYA_NC_TP_IDX0=1` nothing here changes, except the two default rows
marked *always*.

| Variable | Default | What it does |
|---|---|---|
| `MAYA_NC_IDX_OWNERS` | unset (every conversation's index on GPU 0) | `g0,g1,...`: the GPU holding each conversation slot's index (one number per `--parallel` slot). |
| `MAYA_NC_MTP_IDX_OWN` | `1` | With `MAYA_NC_IDX_OWNERS`: the MTP layer's index on the owner GPU only too; `0` keeps it on every GPU. |
| `MAYA_NC_IDX_POOL` | `1` | With `MAYA_NC_TP_IDX0=1`: the index rows live in a shared, paged VRAM pool (CUDA VMM) with a host-RAM spill tier instead of one full-context buffer per conversation; spilled rows are read back exactly. `0`: per-conversation buffers. |
| `MAYA_NC_IDX_POOL_MIB` | planned | `m0,m1,...`: the pool's VRAM per GPU, MiB (default: all VRAM left after the prompt batch, up to every conversation's whole context). |
| `MAYA_NC_IDX_POOL_FLOOR_TOKENS` | one full context | The rows the pool keeps in VRAM in total before the load plan takes room from it. |
| `MAYA_NC_IDX_POOL_MIN_TOKENS` | unset | The same floor per conversation instead of in total. |
| `MAYA_NC_KV_RESIDENT_CLAMP` | `1` | With the pool: shrink `--kv-resident` (down to 8192 rows) when the pool could not keep its floor otherwise; `0` keeps the window. The load logs the change. |
| `MAYA_NC_KV_STAGE_EAGER` | `1` | With `MAYA_NC_KV_STAGE=1`: make the planned staging and chunk-attention buffers at load, not at the first long prompt. |
| `MAYA_NC_KV_STAGE_SHRINK` | `1` | With `MAYA_NC_KV_STAGE=1`: a GPU that cannot get its staging buffer falls back to halved sizes (down to 8192 rows) instead of turning staging off everywhere. |
| `MAYA_NC_WS_ALIAS` | `0` | `1` (CUDA, TP): a smaller prompt workspace - buffers that are never live together share memory. The same values either way. |
| `MAYA_NC_BATCH_3072` | `1` | With `MAYA_NC_WS_ALIAS=1` and the pool: plan a 3072-row prompt batch between 4096 and 2048. |
| `MAYA_NC_GRAPH_MAX_PER_SEQ` | `24` (*always*) | At most this many TP / MTP CUDA graphs per conversation, least recently used dropped first; a capture that failed out of memory is retried after graphs are freed. |

*Always* also: the prompt-workspace size follows the load plan (it counts the reserve, KV staging, the pool and the
conversation states once each), and the load logs a VRAM ledger per GPU.

## NemoChonk Nano: one shared host K/V copy for every TP GPU (`MAYA_NC_KV_HOST_SHARED`, opt-in)

With `--kv-streaming on` under `--tp`, every GPU keeps its own pinned host copy of the K/V history it streams, although
the bytes are identical. These settings share one copy and make the pinned buffers faster to set up.

| Variable | Default | What it does |
|---|---|---|
| `MAYA_NC_KV_HOST_SHARED` | `0` | `1`: one pinned host K/V copy per layer and conversation, written by every TP GPU (identical bytes) and read by all; host RAM for K/V drops to 1/N. |
| `MAYA_NC_KV_HOST_CHECK` | `0` | `1` (with per-GPU copies): compare the copies every GPU wrote after each append - the premise of the shared copy; run once on new hardware. |
| `MAYA_NC_HOST_ALLOC` | unset (`cudaHostAlloc` one buffer after another) | `fast`: pinned host K/V buffers made with mmap (huge pages where possible), first-touched on many threads and registered in one call. `nostall`: the same without the huge-page mark (`MADV_HUGEPAGE`). With the kernel's usual THP setting (`defrag` = `madvise`) the mark makes a first touch that finds no free huge page compact memory on the spot; on a machine whose RAM is mostly page cache one 9 GiB conversation state then took 4 to 10 s instead of about 1 s, and requests waited for it. With `nostall` a touch takes a huge page when one is free (THP `always`) and a small page at once when none is; with THP `madvise` the buffers are all small pages. |

## NemoChonk Nano: faster start and slot-file restore

| Variable | Default | What it does |
|---|---|---|
| `MAYA_NC_UPLOAD_THREADS` | `0` | `1`: under `--tp`, upload weights with one thread per GPU (each with its own pinned staging buffer; weights land where one thread puts them). `0` (default): one thread, GPU after GPU. |
| `MAYA_NC_PREFAULT` | `0` | `<threads>`: fault the model file in on that many threads while the GPUs are set up (`min(16, cores / 2)` is a good value). |
| `MAYA_NC_UNMAP_BG` | `0` | `1`: unmap the model file in the background after the upload, so READY does not wait for it. |
| `MAYA_NC_SEQ_PREALLOC_BG` | `1` | With `MAYA_NC_SEQ_PREALLOC=1` and `--parallel` above 1: READY after the first conversation's state; the rest are made while idle. `0`: all before READY. |
| `MAYA_NC_SLOT_CHECK_AT_LOAD` | `1` | `1` (default): check every kept conversation in the slot file at start; `0` (opt-in): defer backend state checks until a kept conversation is taken back (a bad one is refused then and the request reads from 0). |

Always: the slot file is read through a mapping and its CRC-32 is computed slice-by-8 (the same CRC value), and the
startup log has one line per phase with the time since the process started.

## NemoChonk Nano: prefix share across conversations (`MAYA_NC_PREFIX_SHARE`, opt-in)

| Variable | Default | What it does |
|---|---|---|
| `MAYA_NC_PREFIX_SHARE` | `0` | `1` (with `--parallel` above 1): a new prompt that starts with another conversation's prompt (e.g. the same system prompt) starts from a copy of that conversation's state at the shared point instead of reading it again. Only points a read from 0 would also reach (prompt steps end at the share point) are shared, so the state is bit-identical to reading the prompt; with `--kv-streaming on` the new conversation's VRAM ring is filled from its own host rows. |
| `MAYA_NC_PREFIX_WAIT` | `1` | With `MAYA_NC_PREFIX_SHARE=1`: prompts that arrive together and share a system prompt wait for the first one to read it, then start from its state. `0`: each reads its own. |
| `MAYA_NC_BF16_TC_ROWS=1` | off | CUDA (Ampere and newer), steps of 5 to 8 rows: the BF16 products that still run on the plain kernels go to the tensor cores, as the single matrices of 64-aligned width already do at 3 to 8 rows. These are the fused projections of a DeltaProduct or attention layer and of the router with the latent projection, and a matrix whose width is a multiple of 16 but not of 64 (a tensor-parallel slice of the shared expert's down matrix: 1376 on 3 cards). A block also runs up to 4 groups of 16 weight rows where the matrix is large enough, and splits its input into the three BF16 parts once for all of them. The same weights and the same FP32 input; the sums are rounded in the tensor cores' order, bit-identical to today for the matrices already there. At 3 and 4 rows one more product moves: a matrix of 16384 rows or more (the output head, also a tensor-parallel slice of it, in batched steps and verify windows) runs 4 row groups a block instead of one, bit-identical (the head slice on 3 cards: 1.17 to 0.78 ms at 4 rows on an RTX 3090). Needs `MAYA_NC_BF16_TC` (on unless set to `0`). Steps of 1 and 2 rows, and every other product at 3 and 4 rows, are unchanged. |
| `MAYA_NC_MOE_FAST=<n>` | off | CUDA, tensor parallel, MXFP4 experts: steps of `<n>` to 8 rows (`1`: every step of up to 8 rows) run the routed experts in one kernel for the up and one for the down product. A block looks its expert up in the step's other rows and reads each distinct expert once for all the rows that picked it (the rows of a draft window share experts), without a grouping launch; a warp issues the loads of its 4 weight rows together; the 4-bit codes are decoded 4 to an instruction; the up product quantises its output itself. The same weights, the same int8 activations and scales, no expert skipped; sums are rounded in another order. Takes these steps from `MAYA_NC_MOE_GROUP_MIN`. Prompt steps and steps of more than 8 rows are unchanged. |
| `MAYA_NC_Q8_FLOAT=1` | off | CUDA: a Q8_0 dense matrix outside the experts (the output head, the DeltaProduct projections, any other; a single matrix or the fused projections of a layer, whole or as a tensor-parallel slice) is read with its activations in FP32 at 1 to 8 rows: decode, batched steps, verify windows, the MTP pass. Without it the Q8_0 decode kernels round the activations to int8 as well (`quant_x_q8_kernel`). 1 and 2 rows are plain FP32 sums of the int8 times the block scale; from 3 rows on Ampere and newer the tensor cores, the int8 as BF16 (exact) against the three BF16 parts of each activation (all 24 bits), the block scale on the block's FP32 partial sums. A Q8_0 matrix that still reaches an int8-activation kernel with the setting on is reported once (`WARNING MAYA_NC_Q8_FLOAT=1 but ...`). Prompt steps (more than 8 rows) are unchanged: the Q8_0 tensor-core kernels, weights and activations in FP16, which is what a BF16 matrix's prompt kernels do too. Measured on an RTX 3090, one card of three, GPU time of the 32 DeltaProduct layers' projections and the head a step against the same matrices in BF16: 1 row 2.25 to 1.33 ms, 4 rows 3.05 to 1.95, 8 rows 3.10 to 2.12; 868 MB less VRAM a card. A file with these tensors as Q8_0: `tools/nemochonk/gguf_q8_dense.py`. |
| `MAYA_NC_IQ_DENSE_TC` | `1` | CUDA (Volta and newer), prompt steps of 32 tokens and up: IQ and K-quant matrices outside the experts (GSQ-RCO, `Q3_K` / `Q4_K` files) are dequantised to FP16 in strips of 16 MiB and multiplied on the tensor cores with cuBLAS. `0`: the int8 kernels, which unpack the matrix again for every 8 tokens. A file without such matrices allocates nothing and reads as before. |

## NemoChonk Nano: a short output head for the drafts (`MAYA_NC_MTP_DRAFT_VOCAB`)

A draft step of the MTP head ends in the output head: every token's row, 1.6 GB of BF16 for 262,144 tokens. The
drafts only propose - every written token is the model's own row over the whole vocabulary - so the drafter may
choose among fewer tokens: a draft outside the list is a draft not made, never a different answer. Off unless set.

| Setting | Default | What it does |
|---|---|---|
| `MAYA_NC_MTP_DRAFT_VOCAB=<K>` | unset (the whole head) | The drafter picks among `K` tokens (at least 1024). **CUDA with tensor parallel** (a BF16 or Q8_0 head): every GPU holds a gathered copy of its share of the rows of a list of `K` likely tokens (`MAYA_NC_MTP_DRAFT_VOCAB_FILE`), entry i on GPU i modulo the GPUs, so the GPUs read the same amount, and a draft step reads those rows instead of its shard of the head: the draft step and its captured graph alike. VRAM a GPU: (`K` / GPUs + `MAYA_NC_MTP_DRAFT_VOCAB_DYN`) rows of 6,148 bytes - 80 MB for `32768` on three GPUs, 147 MB for `65536` - planned with the weights. The head's confidence in a draft is then the softmax over the list's tokens, a little above the whole vocabulary's; it only decides how far the drafter goes. **CUDA on one GPU / layer split**: the first `K` token ids (no list, no copy, no VRAM). Not with `--repeatable`. |
| `MAYA_NC_MTP_DRAFT_VOCAB_FILE=<path>` | unset (the token ids in order) | Tensor parallel: the list, int32 token ids, the most likely first; the first `K` distinct ones are taken (and the next ones fill the spare rows at first). `data/draft-vocab-nemochonk.bin` is the list for NemoChonk's Tekken tokenizer: the control tokens, then 131,044 tokens by frequency in public text (English and multilingual prose and chat, source code, documentation, JSON and tool calls; `tools/nemochonk/draft_vocab_build.py` builds and checks one). Without a file the list is the first `K` token ids, which for this tokenizer is a poor list (its ids are spread over many scripts): on held-out public text the first 32,768 ids hold about 84% of the tokens, the file's first 32,768 about 95%, its first 65,536 98 to 99%. |
| `MAYA_NC_MTP_DRAFT_VOCAB_DYN=<rows>` | `2048` | Tensor parallel: spare rows a GPU (`0..16384`) for the tokens of the conversations themselves - a prompt's and the written tokens that the list lacks (names, identifiers, another language) take a row, the oldest giving way; the row is copied on the GPU from its shard of the head. Shared by all conversations. `0`: the list alone. |
| `MAYA_NC_MTP_DRAFT_VOCAB_SAMPLED=0` | on | Tensor parallel: a request with a sample (temperature above 0) that draws its drafts from the head's distribution keeps the whole head. On, its drafts are drawn from the distribution over the short head's tokens, and that same distribution is the q of its accept test (a draft stands with probability min(1, p/q), else the token is drawn from the normalised max(0, p - q), p being the model's own distribution over the whole vocabulary), so the written tokens keep the model's distribution exactly. |

## NemoChonk Nano: other programs' VRAM inside the reserve (`MAYA_NC_RESERVE_COVERS_EXTERNAL`, opt-in)

`--reserve-gb 0.3,0.3,1.5` keeps more VRAM free on a card that also serves another program (a video transcoder, a
desktop, a second model). VRAM that program already holds when the engine loads comes on top of the reserve, so the load
gets a different amount of room depending on whether the program is running. With this setting it counts inside. Nothing
changes while it is unset.

| Variable | Default | What it does |
|---|---|---|
| `MAYA_NC_RESERVE_COVERS_EXTERNAL` | unset (`0` on every GPU) | `c0,c1,...` in the engine's device order (the order of `--gpus`): where `1`, the reserve on that GPU is the room kept for other programs, so the VRAM they already hold at load counts inside it; only their use past the reserve takes room from the load. Their use is measured once at load: the GPU's used VRAM minus this process's own context (taken as the smallest used VRAM of the GPUs, so it needs one GPU with nothing else on it). If the other program grows past the reserve later, that VRAM is not there; size the reserve for its peak. |
| `MAYA_NC_EXTERNAL_MIB_PER_GPU` | unset (measured) | `m0,m1,...`: other programs' VRAM use per GPU in MiB for `MAYA_NC_RESERVE_COVERS_EXTERNAL`, in place of the measurement (needed with a single GPU). |

Example: three GPUs, a video transcoder that peaks at about 1.4 GiB on the third one:
`--reserve-gb 0.3,0.3,1.4` with `MAYA_NC_RESERVE_COVERS_EXTERNAL=0,0,1` leaves the load the same room on the third GPU
whether or not the transcoder is running when the engine loads.

## NemoChonk Nano: fused index scoring and the index stripe (`MAYA_NC_IDX_FAST`, `MAYA_NC_IDX_STRIPE`, opt-in)

Both need `MAYA_NC_TP_IDX0=1` and the index pool.

| Variable | Default | What it does |
|---|---|---|
| `MAYA_NC_IDX_FAST` | `0` | `1`: a prompt chunk's index scores are computed and reduced to each query's top-k in one streaming pass (exact top-k, same picks), instead of writing every score first. |
| `MAYA_NC_IDX_FAST_ROWS` | 1024 | Tuning: query rows per pass of the fused kernel (32-4096). |
| `MAYA_NC_IDX_FAST_TPC` | planned | Tuning: threads per query of the fused kernel. |
| `MAYA_NC_IDX_STRIPE` | `0` | `1`: a conversation's index starts on its owner GPU; past `MAYA_NC_IDX_STRIPE_AT` rows, new pool blocks go to the other GPUs, every GPU scores its own rows and the per-GPU top-k lists are merged exactly. Long conversations then use every GPU's pool. |
| `MAYA_NC_IDX_STRIPE_AT` | `262144` | Rows on the owner before new blocks go to the other GPUs. |
| `MAYA_NC_IDX_STRIPE_XROWS` | planned | Rows of the cross-GPU merge buffers. |
| `MAYA_NC_IDX_POOL_FOCUS` | `0` | `1`: make one GPU's pool large enough for one whole context (weights move off it); new conversations start there. |
| `MAYA_NC_IDX_POOL_FOCUS_GPU` | the planner's pick | With `MAYA_NC_IDX_POOL_FOCUS=1`: which GPU. |
| `MAYA_NC_IDX_TIMING` | unset | Debug: per-chunk index timing lines. |
| `MAYA_NC_IDX_SEL_DUMP` | unset | Debug, `<file>`: a per-query hash of the selected rows (with `MAYA_NC_GRAPH=0`). |

## NemoChonk Nano: the prompt lookup through JSON escaping (`MAYA_NC_LOOKUP_JSON`)

| Setting | Default | What it does |
|---|---|---|
| `MAYA_NC_LOOKUP_JSON=1` | off | A tool call's arguments are JSON (`[TOOL_CALLS]name[ARGS]{...}`), so text the model copies into a string argument - a file it writes back - is written escaped (`\n`, `\"`), and its tokens are not the tokens of the plain text it copies: the prompt lookup lost its match at every line. With the setting, while a request writes a string inside a tool call's arguments, the lookup follows the string's own text (unescaped) through the conversation's plain text and proposes the source's next bytes escaped again, cut into tokens by longest match over the vocabulary. Any tool, any argument name, any kind of text; a source that is escaped text itself (an earlier call) is left to the token lookup. The drafts are the lookup's (the same verify step, the same statistics; the request's log line adds `json lookup kept/offered in N rounds`): every written token is still the model's own row. Needs the prompt lookup (`--drafting auto`, `on`, `lookup`, `mtp+lookup`) and a byte-level vocabulary with an `[ARGS]` token; costs the vocabulary as bytes once (about 10 MB) and, from a request's first tool call on, its conversation as text (about 4 bytes a token). |
