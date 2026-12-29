# Changelog

Every release is on GitHub (Releases) with these notes; every published change moves the last number. Update: the
page's Settings › About and updates (About > Update before the redesign; from v1.0.18), or `git pull`, then `./setup.sh` (Windows: `START-MAYA.bat`) - it recompiles
only what changed and starts; the model is not downloaded again.

## v1.2.48 - 2026-12-29

**Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** now frees GPU memory for the vision encoder only while an image is being processed and restores experts back to GPU memory immediately afterwards, keeping more experts on the GPU for text generation on tight-VRAM cards.

### Mistral 5 Nano (`maya-nemochonk`)
- **On-demand vision VRAM sharing and expert restore.** Loads vision encoder weights onto the GPU only when an image turn runs, temporarily frees GPU expert memory when space is tight, releases vision GPU memory as soon as encoding finishes, and restores those experts back to GPU memory before text generation continues.
- **Cross-backend reliability.** Applies across NVIDIA CUDA, AMD HIP, and Intel SYCL builds, preserving existing memory reserves and clean recovery if an image request cannot fit on the GPU.

## v1.2.47 - 2026-12-29

**Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** delivers faster prefill on older NVIDIA GPUs, faster IQ2 processing when the CPU and GPU share the work, better GPU memory planning, safer expert-profile saving, and a dashboard fix showing only its supported thinking levels.

### Mistral 5 Nano (`maya-nemochonk`)
- **Faster prefill and hybrid IQ2 offload.** Improves prefill on older NVIDIA GPUs without Tensor Cores and accelerates IQ2 expert execution when the CPU and GPU share the work.
- **Better GPU memory planning and expert-profile saves.** Uses GPU memory more effectively while respecting memory reserves across integrated, discrete, and Intel Arc systems. Expert profiles are written via safe replacement, and `--repeatable` ignores automatic profiles.

### Web Dashboard (`serve`)
- **Mistral 5 Nano thinking levels.** Recognizes `mistral-5-nano` and shows only its three supported thinking levels (`Low`, `High`, and `Max`) while leaving other models unchanged.

## v1.2.46 - 2026-12-29

**Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** adds **`Maya-XS`** (`IQ2_XXS`, `28.44 GB` / `26.49 GiB`, 8 GB GPU tier), a single-file quant with built-in MTP drafting and shared on-demand vision recommended for an 8 GB GPU + 32 GB RAM (~40 GB combined memory, or ~48 GB on a unified-memory APU). On 8 GB GPU + 24 GB RAM it serves as the smallest fallback tier and may read experts from NVMe unless tuned with explicit `--ram-gb`, Q8 KV, and context cap. This release also fixes multi-GPU tensor-parallel `Q6_K` token embedding gathers and external Mistral-native `--mtp` loading in `maya-nemochonk`, and updates the NemoChonk setup picker to smallest-first order.

### Mistral 5 Nano (`maya-nemochonk`)
- **NemoChonk-Nano-95B-A7B-Preview Maya-XS (`nemochonk-maya-xs`, `28.44 GB`).** Single-file `IQ2_XXS` quant (`26.49 GiB`) with built-in MTP drafting and shared `3.34 GB` BF16 vision projector, pinned in `tools/nemochonk/download.json` (overall held-out KL `0.1172` vs `Maya-L`). Recommended for 8 GB GPU + 32 GB RAM (~40 GB combined VRAM + RAM) or ~48 GB unified memory; on 8 GB GPU + 24 GB RAM it is the smallest fallback tier and may read experts from NVMe unless tuned with explicit `--ram-gb`, Q8 KV, and context (for example, `v1.2.45` with `--reserve-gb 25.5 --ram-gb 20 --kv q8` at 32K placed 0 SSD experts with drafting off, and 936 SSD experts with MTP).
- **Setup, picker, and import wiring.** Adds `--model nemochonk-maya-xs`, `--nemochonk-quant maya-xs`, `--model-dir` filename detection, `--import-model` catalog wiring, and smallest-first picker ordering (`Maya-XS`, `Maya-S`, `Maya-M`, `Maya-L`) while recommending `Maya-XS` on tight 8 GB GPU systems and keeping `Maya-S` / `Maya-M` / `Maya-L` recommendations unchanged on larger machines.
- **Multi-GPU `Q6_K` embedding and vision fix.** Adds the missing `T_Q6_K` embedding gather branches in `maya-nemochonk`'s tensor-parallel trunk/vision, MTP, and `--parallel` batch-graph paths so multi-GPU (`TP>=2`) text and image runs with `Q6_K` token embeddings work cleanly without falling through to FP32.
- **External `--mtp` Mistral-native mapping.** Teaches the external `--mtp` loader to map Mistral-native `mtp_layers.0.*` and `tok_embeddings.weight` tensors alongside standard `blk.*` MTP files, leaving inline MTP unchanged.

## v1.2.45 - 2026-12-28

**Hy4.1-Flash** adds mixed-GPU layer-split DFly2/DFly2.1 shadow KV support so heterogeneous multi-GPU setups can run the shared drafter cleanly without falling back to `--drafting off`. This release also ships **25 community pull requests** and targeted fixes across Hy4.1-Flash, DeepSeek-V4.1-Flash, Mistral 5 Nano, Qwen4-35B-A3B (including Intel Arc Xe1 sub-group support), Windows HIP, and the server, plus new Hy4.1-Flash and DeepSeek-V4.1-Flash speed benchmarks and updated download badges.

### Hy4.1-Flash (`maya-hy4`)
- **Mixed-GPU layer-split DFly2/DFly2.1 shadow KV.** Enables DFly2 and DFly2.1 drafting across heterogeneous layer-split GPU setups (`--tp 1`) with shadow KV state on the lead GPU and matching setup support.
- **Multi-GPU, parallel serving, and RDNA fixes.** Preserves private host KV rows on extra tensor-parallel slots during prefill (#2296 by @oscarlius), fixes `slot_load` with DFly2 shadow KV and cache rebinding (#2303 by @oscarlius), keys DFly2 draft CUDA/HIP graphs by sequence slot and bound pointers (#2319 by @oscarlius), uses per-conversation `stopped()` checks in parallel decode draft loops so stopping one chat never cancels a sibling (#2327 by @picmax, fixes #2326), keeps one attention-output layout per prompt chunk on RDNA (#2312 by @mulder-fbi, fixes #2315), and re-enables RDNA prompt expert kernels on RDNA 4 (#2317 by @mulder-fbi).
- **Planner diagnostic and opt-in tuning controls.** Clearly names `--chunk` when an explicit chunk size exceeds VRAM (#2279). Adds opt-in controls by @oscarlius: admit 65,536 aligned pools for explicit `HY4_IX_SPLIT=1` (#2306), share `HY4_TP_PSTREAM_ASYNC` stream state across staggered GPU views (#2302), configure shared Engram crew threads via `HY4_EG_THREADS` (#2301), cap the TP pinned expert pool with `HY4_TP_PSTREAM_MAX_GB` (#2297), and enable wave-balanced CPU lane row blocks with `HY4_LANE_WAVE=1` (#2289).

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Stability, host ring fencing, and shared-memory cleanup.** Event-fences `light_set`'s 16-slot compact expert host ring with safe function-local static teardown (#2308), throttles `light_buf()` allocation retry storms while clearing sticky CUDA/HIP errors and warning once per device (#2325 by @SimonX200), and unmaps and unlinks `/dev/shm/maya-rh-*` on remote-helper failure or teardown while reporting the underlying CUDA error string (#2050).
- **CUDA 12.0 Volta (`sm_70`) and Windows HIP compatibility.** Fixes CUDA 12.0 builds on Volta `sm_70` across DeepSeek and NemoChonk (#2183 by @josejavierlizano-wq) and uses unqualified `memcpy` in device kernels for Windows HIP (#2311).
- **Engram validation, Linux slot prefault, and Markov Q8 docs.** Validates `engram.bin` header and geometry against `ds4.txt` on load (#2157 by @yeze), adds opt-in Linux `MAYA_DS4_SLOT_PREFAULT` (`MADV_POPULATE_WRITE`) before saving KV snapshots (#2298 by @RevueDryve), and extracts the pure-host Markov-head `Q8_0` default rule with unit tests and updated docs (#2249 by @yeze).

### Mistral 5 Nano (`maya-nemochonk`) and Qwen4-35B-A3B (`maya-qwen4moe`)
- **Mistral 5 Nano fixes and opt-in batched drafting.** Preserves valid sibling `[TOOL_CALLS]` entries when another call in the same turn has malformed JSON arguments (#2290), fixes MTP embedding deduplication for 2D/4D GGUF tensors (#2299 by @sdroege), avoids merged batched steps for striped conversations (#2314 by @ButterMeWaffle), and adds opt-in `MAYA_NC_BATCH_FIT_CONVS=1` to prevent batched drafting row-cost stalls (#2283 by @ButterMeWaffle).
- **Qwen4-35B-A3B Intel Arc Xe1, calibration persistence, and shard hashes.** Keeps `Q4S_KERNEL` and `q4s_probe` at sub-group size 16 on Intel Arc Xe1 via `Q4S_KERNEL_XE1` and per-kernel split (#1647), persists `"off"` in the `--drafting auto` calibration file after a greedy mismatch so subsequent starts skip the 36-second re-sweep (#2291), and accepts the Dec 7 (`400b9113`) SHA-256 hashes for the remaining 22 Unsloth Qwen4 shards (#2292 by @alisalman0499).

### Server, CLI, Bench, and Windows HIP
- **Mixed-GPU fallback and tokenizer accuracy.** Always waits for GPU VRAM release on exited mixed-GPU fallback processes and refuses unsupported multi-GPU `maya-ds4` helper configs cleanly up front (#2032). Computes exact vision token counts in `/tokenize` (#2322 by @sanastasiou).
- **Windows HIP, benchmarking, and test hygiene.** Honors `MAYA_WIN_CPU_FEATURES` AVX-512 with `MAYA_PORTABLE` on Windows HIP without false warnings (#2313), accounts for incomplete streams and drains all admitted requests in `tools/agent_bench.py` (#2294 by @RevueDryve), suppresses macOS ReportCrash Mach exception ports in the intentional SIGSEGV telemetry test (#2321 by @sanastasiou), and updates the web test for the Hy4.1-Flash thinking label (#2287 by @mercant1982).

### Speed Benchmarks and Download Badges
- **New `README.md` benchmarks.** Adds the new `Hy4.1-Flash speed benchmarks` table (#2318 by @oscarlius) and 5 verified `DeepSeek-V4.1-Flash` entries: RTX PRO 6000 Blackwell (#2182 by @DikiyLifter), 32 GB RTX 4080 Super (#2295 by @Vrownie), 2x RTX 3090 (#2280 by @FidoWue), GTX 1080 Ti + RTX 2060 (#2254 by @tannerln7), and 2x Radeon AI PRO R9700 TP2 (#2309 by @acmebiella-spec).
- **Download badges.** Adds the `Hy4.1-Flash` download badge, folds all Qwen4-35B-A3B and Inkling 2 Mini repos into their combined totals, and syncs `.github/scripts/hf_badges.py` and `tools/test_hf_badges.py` with all four `README` files.

### Contributors
Thanks to @alisalman0499 (#2292), @ButterMeWaffle (#2283, #2314), @josejavierlizano-wq (#2183), @mercant1982 (#2287), @mulder-fbi (#2312, #2317), @oscarlius (#2289, #2296, #2297, #2301, #2302, #2303, #2306, #2318, #2319), @picmax (#2327), @RevueDryve (#2294, #2298), @sanastasiou (#2321, #2322), @sdroege (#2299), @SimonX200 (#2325), and @yeze (#2157, #2249), plus speed-report contributors @acmebiella-spec (#2309), @DikiyLifter (#2182), @FidoWue (#2280), @tannerln7 (#2254), and @Vrownie (#2295), and everyone who reported and verified issues #1647, #2032, #2050, #2279, #2290, #2291, #2308, #2311, #2313, #2315, and #2326.

## v1.2.44 - 2026-12-27

**Hy4.1-Flash** gets major speedups on Intel Arc B580 across both Windows and WSL2 Linux, cutting `Q6_K` DFly2.1 draft step latency by **6.6x** on Windows (`9.4 ms` down from `62.0 ms`) and **52-61x** on WSL2 (`11.3 to 13.2 ms` down from `690.0 ms`), while lifting prompt reading up to **484.9 tok/s** on Windows (+25.3%) and **392.2 tok/s** on WSL2 (+32.7%). This release also ships P0 long-prompt stability and recall fixes for Hy4.1-Flash (#2269) and Mistral 5 Nano (#2277), targeted DeepSeek-V4.1-Flash and AMD RDNA 4 fixes, and **13 community pull requests**.

### Hy4.1-Flash (`maya-hy4`)
- **Intel Arc B580 (Windows and WSL2 Linux SYCL).** Measured on `Hy4.1-Flash-Maya-XS-IQ2_XXS` with the `Q6_K` DFly2.1 drafter and zero tuning environment variables:
  - **Windows SYCL:** `Q6_K` DFly2.1 draft step is **6.6x** faster (`9.4 ms` down from `62.0 ms`). Prompt reading reached **484.9 tok/s** at 4K (+25.3%), **476.0 tok/s** at 8K (+23.0%), **453.1 tok/s** at 2K steady (+19.8%), and **405.5 to 422.0 tok/s** on `doc_2k` (+21.5%). DFly2.1 generation reached **14.29 tok/s** aggregate (`16.90 tok/s` on JSON/code, `--lookup off`) and **13.37 to 13.88 tok/s** aggregate (`--lookup on`). Partial-VRAM cards also keep more hot experts resident beside DFly2.1.
  - **WSL2 Linux SYCL:** `Q6_K` DFly2.1 draft step is **52-61x** faster (`11.3 to 13.2 ms` down from `690.0 ms`). Prompt reading rose to **392.2 tok/s** at 8K (+32.7%), **376.5 tok/s** at 4K (+28.9%), and **354.9 tok/s** at 2K steady (+14.2%). Plain decode rose to **10.71 tok/s** aggregate (+18.1%), and DFly2.1 generation reached **11.06 tok/s** aggregate (`14.84 tok/s` on JSON/code, `--lookup on`).
- **AMD RDNA 4 and CPU improvements.** Loads native RDNA 4 WMMA operands during prompt reading (#2253 by @mulder-fbi), keeps RDNA 4 token windows on a single stream to prevent 2-3x decode slowdowns and greedy drift (#2270 by @mulder-fbi), and parallelizes multi-GPU host reduction across rows (#2252 by @oscarlius).

### DeepSeek-V4.1-Flash (`maya-ds4`), Inkling 2 (`maya-ik2`), Server and Setup
- **Inkling 2 on AMD RDNA 4 (#1758 by @mulder-fbi).** Avoids variable WMMA operand indexing on RDNA 4 to keep prompt reading fast on HIP.
- **DeepSeek-V4.1-Flash.** Honors `MAYA_EXPERT_DIRECT=0` for buffered expert reads consistently across loaders (#2247 by @TheCrockett) and disambiguates the CPU `IQ1_M` VNNI self-check rounding (#2261 by @RevueDryve).
- **Server (`serve`, #1828 by @saika-m).** Keeps live decode metrics accurate for the active request when an older overlapping request finishes.
- **Setup (#2243, #2245 by @KimGLee).** Waits for parallel model downloads to exit cleanly when setup is cancelled, preventing partial or corrupt files on resume.

### Fixes
- **Hy4.1-Flash long-prompt recall (#2269).** Makes FP8 prompt attention strictly opt-in (`HY4_ATTN_FP8=1`) and fixes attention plan keying, tile format tracking, and per-sub-batch scaling so long prompts (>=4.8K tokens) no longer lose content silently on NVIDIA `sm_89+` / `sm_120` GPUs.
- **Mistral 5 Nano long-prompt CUDA stability (#2277).** Hardens prefill staging ring synchronization, runtime bounds checks, worker thread teardown, and periodic stream flushes for large `--prefill-chunk 4096` prompts.
- **Mistral 5 Nano mixed IQ/BF16 GGUF prompt path (#2263 by @mkultraware).** Fixes a CUDA input-cache bug and slow prompt path when loading generic Mistral 5 Nano GGUFs that mix IQ/K-quant and BF16 dense matrices (zero impact on Maya Nano quants, which keep dense layers in BF16/Q8).
- **Mistral 5 Nano MTP recovery (#1935).** Bounds adaptive MTP lockout cooldown and re-probes drafting automatically so heterogeneous dual-GPU setups recover drafting across decode segments.
- **Hy4.1-Flash multi-GPU and routing guards.** Sizes tensor-parallel scratch for the widest placed routed expert (#2246, #2251 by @oscarlius), guards prompt attention flags against the FP16 pipeline (#2250 by @oscarlius), bounds indexer P2P exchange to half-buffer capacity (#2267 by @oscarlius), and fixes the tensor-parallel prompt-route chunk guard off-by-one while skipping non-persisting calibration (#2284 by @Cass67).
- **DeepSeek-V4.1-Flash fixes.** Disables automatic `DS4_IQ1_RDNA_PF` on RDNA 4 (`gfx12xx`) to restore prompt speed (#2031), fixes HIP dynamic shared-memory sizing to avoid decode regressions past 154K context on dual RX 7900 XTX TP2 (#2062), fences MXFP4 expert-cache swaps after per-device table flushes (#2166), serializes CPU-lane pool start/wait to prevent long-context worker faults (#2113), and preserves and logs the first drain fault details before latching fail-closed (#2167).

### Contributors
Thanks to @Cass67 (#2284), @KimGLee (#2245), @mkultraware (#2263), @mulder-fbi (#1758, #2253, #2270), @oscarlius (#2250, #2251, #2252, #2267), @RevueDryve (#2261), @saika-m (#1828), and @TheCrockett (#2247), plus everyone who reported, investigated, and contributed to issues and PRs #1935, #1990, #2031, #2062, #2113, #2166, #2167, #2179, #2243, #2246, #2269, and #2277.

## v1.2.43 - 2026-12-26

**Hy4.1-Flash** now serves parallel chats from one model split across GPUs. Four chats on three NVIDIA V100s generated **195.87 tok/s combined**. In a single chat, DFly2.1 reached **169.65 tok/s** generating JSON on two AMD GPUs and **149.62 tok/s** editing code on three V100s. This release also improves streaming in Open WebUI and includes **25 community pull requests**.

### Hy4.1-Flash (`maya-hy4`)

**Four chats in parallel.** Use `--parallel 4` with `--tp auto` or an explicit tensor-parallel GPU count. Each chat keeps its own state. On one, two and three V100s, all four chats matched their solo runs for every one of the 64 tokens checked per chat. When we cancelled one chat on three V100s, the other three finished normally.

The tests used `Hy4.1-Flash-Maya-XS-8GB` on NVIDIA and `Hy4.1-Flash-Maya-XS` on AMD with `--kv q8`. The table shows the best combined rates for each timing measure across four chats with drafting and lookup off. Decode measures generation alone. End-to-end timing includes prompt processing.

| Hardware | Combined decode (tok/s) | End to end (tok/s) |
| --- | ---: | ---: |
| 3× NVIDIA V100 (TP3) | **195.87** | 150.01 |
| 2× NVIDIA V100 (TP2) | **171.36** | 129.05 |
| 1× NVIDIA V100 | 72.94 | 45.48 |
| RX 7900 XTX + Gorgon Halo | **146.04** | 130.61 |
| Gorgon Halo | 67.04 | 61.46 |

A separate four-chat run on three V100s reached **156.10 tok/s end to end** and **194.54 tok/s** during decode.

**DFly2.1 in a single chat.** These warm runs used the shared `Q6_K` drafter. The default draft length is five tokens with prompt lookup on. The last column shows the result after changing the indicated setting.

| Hardware | Task | Default (tok/s) | With one setting changed (tok/s) |
| --- | --- | ---: | --- |
| RX 7900 XTX + Gorgon Halo | JSON generation | 148.56 | **169.65** with `--draft 7` |
| RX 7900 XTX + Gorgon Halo | Code edits | **154.19** | 164.12 with `--draft 7` |
| 3× NVIDIA V100 (TP3) | Code edits | 140.78 | **149.62** with `--lookup off` |
| 2× NVIDIA V100 (TP2) | Code edits | 127.76 | **132.16** with `--lookup off` |
| RX 7900 XTX alone | Code edits | 103.10 | **103.30** with `--draft 7` |
| Gorgon Halo alone | JSON generation | 70.90 | **80.55** with `--draft 7` |

- **AMD.** With default drafting settings, the two GPUs reached **116.11 tok/s** answering questions about a 2K-token document and **92.57 tok/s** in general chat. Gorgon Halo alone reached **76.03 tok/s** on code edits.
- **NVIDIA.** TP CUDA Graphs stayed on without environment overrides. With lookup off, the main three-V100 code edit run delivered **146.04 tok/s**. With lookup on, document Q&A reached **143.55 tok/s** on the 3,700-token `doc_2k` prompt. On three V100s, greedy decoding with and without drafting matched for **128/128 tokens** on both short and long prompts.
- **Prompt reading.** Three V100s read an 8K prompt at **2,255.0 tok/s**, the AMD pair read a 4K prompt at **2,210.65 tok/s** and Gorgon Halo alone read a 2K prompt at **993.8 tok/s**. In a separate test without drafting, Gorgon Halo generated **27.09 tok/s**, or **90.1%** of its estimated LPDDR5X weight-read limit of 30.07 tok/s.
- **Setup and context.** Setup offers the same `Q6_K` DFly2.1 drafter across model sizes and estimates memory for each parallel chat. The dashboard now marks **256K tokens** of context as tested, up from 32K in v1.2.42. The chat template fixture matches the upstream Hy4.1-Flash template.

### Server and Chat (`serve`)
- **Smoother streaming in Open WebUI and API clients.** Maya now streams over reusable HTTP/1.1 connections with HTTP/1.0 fallback. The loop guard holds back less text when Markdown, JSON or code repeats short sequences. In a warm Markdown table and JSON test, no gap between chunks exceeded **500 ms**.
- **Live progress in Chat.** Prompt progress and live generation speed in tok/s appear under the active answer, with no duplicate speed in the sidebar.
- **Template preview (#2015 by @mkultraware).** The new `POST /apply-template` endpoint renders a prompt without generating a reply.

### Mistral 5 Nano (`maya-nemochonk`)
- **Thinking controls.** Set `MAYA_NC_THINK_OFF=1` for direct answers (#1989 by @cuda-cat). Use `preserve_thinking=false` or `clear_thinking=true` to omit earlier reasoning from chat history (#1993 by @lunarnexus).
- **Memory and CPU.** The dashboard offers `seal4` streaming KV (#2176 by @saatvik-viniak). The engine reuses quantised inputs across tensor-parallel projections (#2181 by @saatvik-viniak) and prefetches MXFP4 experts on the CPU (#2169 by @Cass67).
- **Opt-in serving controls by @ButterMeWaffle.** Batch GPU work and replay CUDA graphs across chats (#2238), draft and verify several conversations together (`MAYA_NC_BATCH_DRAFT=mtp`, #2240) and reuse prompt text inside JSON file-writing calls (`MAYA_NC_LOOKUP_JSON=1`, #2241).
- **Opt-in memory and indexing controls by @ButterMeWaffle.** Count other applications' VRAM towards the load reserve (#2119), distribute exact top-k indexing across GPUs (#2131) and use FP32 activations with `Q8_0` weights or a `Q8_0` draft head (#2207).

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Mixed GPUs (#2048 by @acmebiella-spec).** `MAYA_DS4_RHELPER_TP` lets a secondary NVIDIA GPU help an AMD tensor-parallel setup.
- **Expert processing and indexing.** Groups of two experts can run together (#2233 by @trappsquid). The integer indexer now supports RDNA2 `gfx1030` GPUs (#2237 by @WhatIsMyOldUserName).
- **Parallel prompt lookup (#2199 by @embogomolov).** Maya skips lookups when too few continuations match to justify the extra work.

### Inkling 2, Qwen4 and CPU
- **Inkling 2 (`maya-ik2`, #2041 by @discochuck).** Adds opt-in expert pooling while reading prompts (`IK2_CAPE_POOL`) and selective expert skipping during generation (`IK2_CASE_SKIP`).
- **Qwen4-35B-A3B (`maya-qwen4moe`, #2074 by @gopinath87607 with @mercant1982).** Adds automated checks for multi-GPU MTP drafting state changes.
- **CPU (#2007 by @oscarlius).** Simplifies AVX-512 sign packing for `IQ2_XXS` and `IQ1` weights with bit-identical results.

### Fixes
- **Hy4.1-Flash on two AMD GPUs.** Fixed a bug that could corrupt prompts of 64 to 511 tokens when the RX 7900 XTX and Gorgon Halo shared the model. All 24 checks passed with drafting and hot-expert caching independently switched on and off.
- **Hy4.1-Flash on matching GPUs.** With tensor parallelism enabled, `--dfly2` now loads the shared-head DFly2.1 drafter automatically and keeps drafting active during CUDA Graph replay. No environment overrides are needed.
- **Hy4.1-Flash (#1328).** Five safeguards keep incomplete measurements, long-context runs and concurrent starts from overwriting saved routing choices for later sessions.
- **Mistral 5 Nano (#2235).** Preserves array and object arguments that could arrive as empty `{}` in streamed tool calls, including multiline commands. Unrelated dashboard saves also preserve custom KV modes (#2175 by @saatvik-viniak).
- **DeepSeek-V4.1-Flash.** Reserves memory for first-request allocations on discrete AMD GPUs with `--reserve-mib` below 512 (#2162) and fixes the `hc_fuse_check` load failure for small batches (#2239, #2229 by @trappsquid). On RDNA2 systems using GPU passthrough, `DS4_STREAM_PRIO=0` can avoid hangs with two GPUs (#2236 by @WhatIsMyOldUserName).
- **Monitor (#2051, #2173 by @coffee405).** A remote DeepSeek helper GPU now appears on its own card, matched by PCI address.
- **Loop detection.** Thinking penalties now end before the answer starts. `MAYA_LOOP_P_MAX` sets the maximum cycle length, defaulting to 4,096 tokens (#2155 by @stas-dok). Mid-turn reminders no longer reset loop detection across turns (#2164 by @oscarlius).

### Contributors
Thanks to @acmebiella-spec (#2048), @ButterMeWaffle (#2119, #2131, #2207, #2238, #2240, #2241), @Cass67 (#2169), @coffee405 (#2173), @cuda-cat (#1989), @discochuck (#2041), @embogomolov (#2199), @gopinath87607 (#2074), @lunarnexus (#1993), @mercant1982 (#2074), @mkultraware (#2015), @oscarlius (#2007, #2164), @saatvik-viniak (#2175, #2176, #2181), @stas-dok (#2155), @trappsquid (#2229, #2233), and @WhatIsMyOldUserName (#2236, #2237), plus everyone who reported and checked issues #1328, #2051, #2162, #2235 and #2239. Thanks also for the performance investigation in #2178.

## v1.2.42 - 2026-12-25

Major Hy4.1-Flash prefill and decode speedup, stability, vision-cache, Windows/AMD/Intel compatibility, and community release. Ships verified Hy4.1-Flash speedups across NVIDIA CUDA (V100), AMD HIP (Gorgon Halo, RX 7900 XTX, and 2-GPU split), and Intel SYCL (Arc B580), fixes #2218 2D gridDim.y overflows, #2219 2-GPU layer-split corruption, #2221 CUDA 12.0 build compatibility, and 6 runtime/VRAM/logging bugs, resolves Volta/Turing flash warm-up and Windows Intel SYCL SPIR-V JIT stalls, fixes a NemoChonk RX 7900 XTX cross-stream race, and merges 8 community pull requests.

### Hy4.1-Flash (`maya-hy4`) & Server (`serve`)
- **NVIDIA CUDA (V100 `sm_70`) speedups:** Added single-hop Direct All-to-All P2P BF16 AllReduce (`p2p_a2a_bf16_kernel`, cutting PCIe P2P barriers in half from 168 to 84 per token), unlocked the Volta FP16 end-to-end prompt attention pipeline and `fork_wanted()` graph overlap, bypassed cross-NUMA PCIe small-window P2P decode in favor of pinned host Summer while keeping CE-pipe2 P2P Ring for prompts, vectorized `set_tc_kernel` 128-bit SMEM stores with 96 KB SMEM carveout, added `kQ4_K` to `mv_heads_rows_kernel`, and enabled `HY4_STREAM_PIPE=1` and Volta `LPR16`/`LPR8`/`MV_HOLD=4` defaults. Measured on `Hy4.1-Flash-Maya-XS-8GB` (`--kv q8 --drafting off`):
  - 1x V100: `p2048` prefill `612.0 -> 772.5 tok/s` (+26.2%), `p8192` prefill `758.6 -> 962.0 tok/s` (+26.8%), decode `37.08 -> 37.59 tok/s` (+1.4%).
  - 2x V100 TP2: `p2048` prefill `1,398.2 -> 1,674.5 tok/s` (+19.8%), `p8192` prefill `1,525.5 -> 1,733.2 tok/s` (+13.6%), decode `64.61 -> 68.61 tok/s` (+6.2%).
  - 3x V100 TP3: `p2048` prefill `1,823.5 -> 2,149.1 tok/s` (+17.9%), `p8192` prefill `2,009.8 -> 2,227.7 tok/s` (+10.8%), decode `69.62 -> 75.59 tok/s` (+8.6%).
  - 2x V100 layer split (`HY4_PP=1`): `p8192` prefill `954.3 -> 1,166.6 tok/s` (+22.2%).
- **AMD HIP (RDNA 3 / RDNA 3.5) speedups:** Added `+64`-half stride padding on power-of-2 GEMM/attention strides to eliminate L1/L2/MALL cache-set aliasing, enabled end-to-end FP16 `attn_prompt` WMMA and `F32` router/indexer WMMA dispatch, unlocked `opt=6` adaptive per-expert BM tiering and FP16-packed `IQ2_XXS` dequantization, enabled `wire16` FP16 latent transfer for `IQ2_XXS`, and defaulted `hip_blas_ok()` off on RDNA3/4 (saving 126-164 MiB VRAM and removing Tensile overlay dependency). Measured on `Hy4.1-Flash-Maya-XS-8GB` (`--kv q8 --drafting off`) with 100% bit-exact greedy parity:
  - Gorgon Halo (`gfx1151`, 192 GB unified): `p2048` prefill `532.9 -> 851.5 tok/s` (+59.8%), `p4096` prefill `546.1 -> 863.2 tok/s` (+58.1%), `p8192` prefill `510.0 -> 797.2 tok/s` (+56.3%), decode `26.18-26.20 tok/s` (82.6% of ceiling).
  - RX 7900 XTX (`gfx1100`, 24 GB VRAM): `p2048` prefill `823.2 -> 895.4-904.0 tok/s` (+8.8% to +9.8%), `p4096` prefill `989.7 -> 1,148.5-1,151.5 tok/s` (+16.0%), `p8192` prefill `~950 -> 1,105.5 tok/s` (+16.4%), decode `47.26-47.65 tok/s` (90.9-91.6% of ceiling).
  - 2-GPU split (`gfx1100` lead + `gfx1151` peer): `p2048` prefill `~1,436 -> 1,614.4-1,646.6 tok/s` (+12.4% to +14.7%), `p2330` prefill `1,646.7 -> 1,947.2 tok/s` (+18.2%), `p4096` prefill `1,720.5 -> 2,026.9 tok/s` (+17.8%), decode `51.84 tok/s`.
- **Intel SYCL (Arc B580 12 GB, Windows + WSL2) speedups:** Defaulted `HY4_FAT_ROWS=64` on SYCL (routing busy experts to oneMKL FP16 XMX GEMMs), removed the per-layer `cudaStreamSynchronize(s)` drain in `streamed_pipe`, seeded the single-GPU SYCL route from load-time probes, added load-time SYCL/oneMKL pre-warm, and enabled `MAYA_IQ_Q6_LPR8` and `MAYA_IQ_Q8_LPR16` by default on SYCL. Measured on Windows Arc B580 (`Hy4.1-Flash-Maya-XS-8GB`, `--kv q8 --drafting off`):
  - First-prompt `p2048`: `66.7 -> 339.3 tok/s` mean / `350.6` peak (5.09x vs default, +32.2% vs `stream`).
  - Steady-state `p2048`: `306.4 -> 399.3 tok/s` mean / `400.2` peak (+30.3%, 82.3-82.5% of ceiling); WSL2 steady `p2048` jumped from `~173` to `291.7 tok/s` (+68%).
  - Steady-state `p8192`: `327.5 -> 421.7 tok/s` mean / `422.6` peak (+28.8%, 86.9-87.1% of ceiling).
  - Decode: `12.12 -> 14.51-14.69 tok/s` mean (+19.7%; up to `15.09-15.88 tok/s` / +31.0% with 533 resident experts).
- **Fixed multi-GPU layer-split silent prompt corruption (#2219, #2220 by @IronicDeGawd, #2227 by @Cass67):** Resets per-GPU `sFFE` and `helper_only` scratch state in `undo()`, `again()`, and on entry to `tensor_split()` when tensor parallel falls back to layer split, verified live on 2-GPU TP fallback and explicit layer split.
- **Fixed `#2218` / `#2228` 2D `gridDim.y` overflow across `src/hy4/hy4_kernels.cu`:** Converted `f16_to_f32_2d`, sibling `q8_heads` (`T * H > 65535`), and all unbounded 2D row kernels in `hy4_kernels.cu` to grid-stride loops capped at `min(rows, 65535)`, verified at `70,016` rows on CUDA, HIP, and SYCL.
- **Fixed 6 Hy4.1 runtime/VRAM/path/handle bugs and added watertight crash logging:**
  - Sized `gp.xh16` using `kv_row()` (576) instead of `kv_lora` (512) in `scratch_bytes()` and `carve()` to stop a 512 KB OOB write into `gp.wband`.
  - Moved `init_fp8_arena()` to the end of `Impl::load()` after `vis->load()`, honoring `o.reserve_of(gi)` plus unlent vision room and extra parallel session caches.
  - Tightened `sh_bf16_out` guards to `gp.defer && tp_x_bf16_plan(tp) && !head_member()` to prevent BF16/FP32 corruption.
  - Added `gp.abl_r != nullptr` guard in `hc_post_write`, fixed `Pack::load()` Windows `C:\...` path mapping via `file_path()`, and closed `self.log` on early `StrataEngine.__init__` exit.
  - Added unbuffered `stderr`, C++ `try/catch` + `std::set_terminate`, POSIX crash signal handlers, Windows `SetUnhandledExceptionFilter`, `stdout`/`stderr` log teeing, `faulthandler`, main/thread excepthooks, `^maya-hy4:|^hy4 ` log extraction, and Windows NTSTATUS / POSIX signal exit formatting.
- **Fixed Volta/Turing (`sm_70`/`sm_75`) flash warm-up failure:** Aligned `flash_on(const Gpu& gp)` in `src/hy4/hy4_model.cu` with `k::attn_flash()` (`gp.cc >= 80` by default) and preserved non-empty error messages.
- **Fixed Windows Intel SYCL `/Zi` SPIR-V bloat and >10 min JIT stalls:** Guarded MSVC `/Zi` and `/DEBUG` away from `IntelLLVM` in `CMakeLists.txt` (shrinking `ds4_iq.cu.obj` from `91.8 MB` to `32.2 MB` and `hy4_kernels.cu` SPIR-V from `11.99 MB` to `1.79 MB`) and added opt-in `MAYA_HY4_SYCL_TARGETS`.
- **Fixed AMD `gfx906` / `gfx90a` HIP `__nanosleep` compilation (#2213):** Replaced conditional expressions in `__builtin_amdgcn_s_sleep(...)` inside `include/maya/hip_compat/intrinsics.hpp` with constant-immediate branches (`8` vs `1`) for wave64 AMD targets (verified via isolated `gfx906` ROCm 7.14 compile + `s_sleep 1`/`8` assembly).
- **Fixed Japanese Windows (`cp932`) model downloads (#2216):** Set `PYTHONIOENCODING=utf-8` and `PYTHONUTF8=1` on the `model_pull.py` child `maya.py --setup` process.

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Fixed Ubuntu 24.04 CUDA 12.0 build in `maya-ds4` (#2221):** Guards debug-only `cudaKernel_t` / `cudaGetKernel` lookup in `kernel_name()` (`src/ds4/ds4_model.cu`) with `CUDART_VERSION >= 12010` so stock CUDA 12.0 toolkits build cleanly.
- **Fixed multi-GPU YOCO split-chunk remote KV staging (#2217, #2212):** Defers cross-GPU staging on the KV-only first half of a split YOCO source chunk (`layer 20`) and sends the full contiguous chunk once after the second half finishes. Restores `DS4_YOCO_CONE` (`--fast-prefill`) on multi-GPU layouts to explicit opt-in (`DS4_YOCO_CONE=1`, default off).
- **Fixed Windows >64-CPU processor group pinning and NUMA discovery (#2201):** Enumerates physical cores across all processor groups via `RelationNumaNodeEx` (with fallback), sorts NUMA nodes by `NodeNumber`, and pins threads via `SetThreadGroupAffinity` while respecting explicit single-group affinity restrictions.
- **DraftPolicy convex cost fit and zero-draft cooldown (#2200 by @embogomolov):** Replaces the affine verify-window cost fit with a centered ridge-regularized non-negative-curvature quadratic curve (`d >= 0`), unifies outlier weighting, and restores one-round zero-draft cooldown.
- **Opt-in DSpark VRAM auto-yield policy (#2210 by @yeze):** Adds `MAYA_DS4_DSPARK_AUTO_YIELD` (default off).

### NemoChonk (`maya-nemochonk`)
- **Fixed RX 7900 XTX (`gfx1100`) cross-stream synchronization race:** Synchronizes `flush_mtp_pipe()` and `run_tokens_batch()` in `src/nemochonk/gpu/nc_gpu_backend.cu` between legacy stream `0` and non-blocking `devs_[0].stream`, resolving nondeterministic multi-image MTP token divergence.
- **Reused-prefix vision encode skip and adaptive picture cache (#2215):** Splits prompt vision layout planning from encoding so pictures wholly inside a reused KV prefix skip the vision tower, and replaces the fixed 512 MiB / 64-entry cache cap with an adaptive `picture_lru_cache` (`1/32` of host RAM clamped to `512..4096` MiB, up to 512 entries, overridable via `MAYA_NC_VISION_CACHE_MIB`).
- **Fixed TP P2P all-reduce slot alternation (#2202 by @ButterMeWaffle):** Guarantees consecutive 1-stage P2P all-reduces under `MAYA_NC_TP_IDX0=1` never share a buffer slot.
- **Opt-in CUDA decode, MTP short vocab, and nostall host allocation (#2205, #2206, #2208 by @ButterMeWaffle):** Adds `MAYA_NC_BF16_TC_ROWS`, `MAYA_NC_MOE_FAST`, `MAYA_NC_MTP_DRAFT_VOCAB`, and Linux CUDA `MAYA_NC_HOST_ALLOC=nostall` (all off by default).

### Contributors
Thanks to @ButterMeWaffle (#2202, #2205, #2206, #2208), @Cass67 (#2227), @embogomolov (#2200), @IronicDeGawd (#2220), @yeze (#2210), and issue reporters @apollonpg-glitch, @bajkistellera1-web (#2217), @hogemaru321 (#2216), @kuchsk (#2201), @nocelic (#2213), @patrickh217 (#2221), @raman164 (#2228), @sociolog (#2218), @tanutanu56 (#2215), and @xinlai (#2212).

## v1.2.41 - 2026-12-25

Adds the Hy4.1-Flash Maya-XS 8 GB GPU layout and opt-in refusal ablation engine/server support, completes the remaining `#2189` Hy4.1-Flash updates (default `--kv q8`, 1M-context TP shadow-KV DFly2 streaming, and multi-GPU prefill optimizations), delivers Blackwell `sm_120`/`sm_120a` optimizations across DeepSeek-V4, EXL3, and Mistral 5 Nano (`#2008`, `#2009`), adds DSpark sampled drafting and 2-block chaining (`#2014`), and fixes a multi-GPU CUDA chunk-signal deadlock in `maya-ds4` (`#1948`, `#2105`).

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

### Headline Features
- **Hy4.1-Flash Maya-XS 8 GB layout (`peasantsmith/Hy4.1-Flash-Maya-GGUF`):** Wires `Maya-XS-8GB/Hy4.1-Flash-Maya-XS-8GB-00001-of-00002.gguf_file` (43.6 GB, pinned at revision `d6f9a0ef1fe3d755888ebb8c3c2ece3e3e753e9d` with exact SHA-256 verification) into `tools/hy4/download_41.json` as the `8gb` layout of `hy4.1-flash-maya-xs`. GPUs under about 10 GB of VRAM automatically select it with `--chunk 256 --reserve-gb 0.5 --vram-experts 0` (6.5 / 6.8 GiB at 4K / 8K F16 KV, 7.0 / 7.1 GiB at 16K / 32K Q8 KV) and share the existing 63.4 GB FP8 Engram table, 1.32 GB BF16 scales, and on-demand Q8_0 vision projector.
- **Hy4.1-Flash refusal ablation engine, server, & pinned direction support:** Adds opt-in refusal ablation (`--ablate FILE`, `--ablate-layer`, `--ablate-scale`, `--ablate-default`, per-request `ablate=0|1`, `MAYA_ABLATE_CAPTURE`, and `serve/models.py` `ABLATE_FAMILIES` wiring) to `maya-hy4` across CUDA, AMD HIP, and Intel SYCL (single-GPU, layer-split, and tensor-parallel), plus pinned auto-download of the Hy4.1-Flash refusal direction during setup (stored on Hugging Face as `.bin`, saved locally as `Hy4.1-Flash-refusal-direction.gguf`, off by default). Applies pre-fold projection on every layer's attention and FFN residual writes with per-conversation graph key isolation and automatic prefix invalidation on toggle; stays off by default with zero extra VRAM allocation or kernel launches when disabled.
- **Hy4.1-Flash setup picker order & 256K tested context:** Orders Hy4.1-Flash sizes smallest-first (`Maya-XS`, `Maya-S`, `Maya-M`, `Maya-L`) in the setup picker and raises `HY4_TESTED_CONTEXT` from 32K to 256K (matching DeepSeek-V4, MiniMax-M3, and Q4_K_M; full 1M native context remains selectable where memory fits).
- **Hy4.1-Flash multi-GPU prefill, default `--kv q8`, & 1M-context TP shadow-KV DFly2 (`#2189`):** Defaults `maya-hy4` to 8-bit KV (`--kv q8`), enables TP shadow-KV DFly2 with KV streaming up to 1M context, mirrors shared KV-streaming host rows from TP member 0 only with 128-bit `uint4` writes, and adds multi-GPU prefill optimizations (`sm_120a` NVFP4 dense/fused-HC/CE ring with `sm120a_binary_ready()` SASS guard, FP8 attention/MoE, and 2-way staggered overlap).
- **Blackwell `sm_120`/`sm_120a` optimizations for DeepSeek-V4, EXL3, & Mistral 5 Nano (`#2008`, `#2009`):** Adds coherent 256-bit loads, single-barrier `mxfp4_index_score_kernel`, vectorized `hc_pre_norm4_vec8` / `hc_post_inplace4_inv_vec8`, and prompt chunk embedding deduplication in `maya-ds4` / EXL3 (`#2008`), plus native Blackwell `sm_120a`/`sm_121a` block-scaled W4A8 MXFP4 MoE prefill kernels (`nc_sm120a.cu`) with `binary_ready()` dispatch guard in `maya-nemochonk` (`#2009`).
- **DeepSeek-V4 DSpark sampled drafting, 2-block chaining, & top-k sampler (`#2014`):** Parallelizes head-group norm + `lm_head` across head workers for sampled drafting (`DS4_DSPARK_SAMPLE=1`), extends opt-in 2-block chained DSpark (`DS4_DSPARK_CHAIN=1`) to sampled and single-GPU setups with per-sequence `mtp_chain_graphs` caching, and adds a bit-exact coarse pre-filter in `sampler_kernel`.

### Fixes
- **DeepSeek-V4 multi-GPU chunk-signal sync (`#1948`, `#2105`):** Waits on the host CPU (with bounded timeout via `DS4_XFER_TIMEOUT_S`, default 600 s) for cross-group hand-off and KV-source signals before queuing GPU stream waits, preventing multi-GPU CUDA deadlocks under lazy cuBLASLt initialization, elevating `c.src_st` stream priority, and propagating peer abort reasons accurately.
- **Hub `.gguf_file` handling for `--model-dir` and `--import-model`:** `hy4_layout_in()`, `hy4_model_step()`, and `import_catalog()` now also recognize and link manually downloaded `.gguf_file` Hub files to local `.gguf` names with SHA-256 verification, preventing missing-file or `cannot open or map` errors on 8 GB layouts across Linux and Windows.
- **Hy4.1-Flash `split_lc` buffer sizing (`#2189`):** Fixes `df.in` allocation sizing in `split_lc` (`std::max<size_t>(2, w) * e`) when `W > 2`.

### Contributors
Thank you to @needmorevram (`#2008`, `#2009`, `#2014`, `#2189`) for the Blackwell `sm_120`/`sm_120a` optimizations, DSpark sampled drafting and 2-block chaining, and Hy4.1-Flash prefill and KV streaming updates.

## v1.2.40 - 2026-12-25

Hy4.1-Flash joins Project Maya as the default Hy4 model in the setup picker and model catalog, backed by live Maya-XS, Maya-S, Maya-M, and Maya-L GGUFs, shared FP8 Engram tables, on-demand vision, DFly2.1 drafting, cross-platform AMD HIP and Intel Arc SYCL speedups, bounded Engram LRU caching, and a critical multi-GPU tensor-parallel fix. Legacy `hy4-flash-*` setup IDs and existing Hy4-Flash installations continue to work unchanged.

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

### Headline Features
- **Hy4.1-Flash in setup, picker, and catalog (`peasantsmith/Hy4.1-Flash-Maya-GGUF`):** Replaces Hy4-Flash as the default Hy4 entry in the setup picker and Models catalog with four live Maya GGUF sizes (`hy4.1-flash-maya-xs` 44.8 GB, `hy4.1-flash-maya-s` 53.0 GB, `hy4.1-flash-maya-m` 68.4 GB, `hy4.1-flash-maya-l` 89.5 GB), sharing the 63.4 GB FP8 Engram n-gram table, 1.32 GB BF16 per-row scales, and 784.5 MB Q8_0 vision projector (`mmproj`, loaded on demand with 0 MiB idle VRAM).
- **Legacy Hy4-Flash compatibility:** Existing Hy4-Flash configs and explicit `hy4-flash-*` CLI and `/api/pull` IDs remain supported alongside the new `hy4.1-flash-*` IDs and short aliases (`hy4.1`, `hy4.1-flash`, `hy41`).
- **Hy4.1-Flash lossless GGUF, DFly2.1, and multi-GPU optimizations (`#2189`):** Adds Hy4.1-Flash lossless GGUF support, DFly2.1 drafter updates, indexed tensor-core attention (`attn_tc_ix4_kernel`), `ix_all` CUDA graph fast path, Q4_0/Q8_0 short-K and tensor-core sliding-window attention, P2P reduce-scatter + all-gather, BF16 MMA high-SM head balancing, and zero-sync timeout checks.
- **Intel Arc B580 SYCL speedups (Windows and Linux):** Adds XMX `joint_matrix` FP16 DPAS prefill, 9x faster `moe_sort_kernel`, streaming pipeline with warmup safety, fused mapped D2H lane copy, and default `HY4_LEND` on SYCL (up to 55% faster decode and 2x to 5x faster prefill on Arc B580 with zero extra VRAM).
- **AMD RDNA3/4 HIP speedups (`gfx1100`):** Fixes dual-CU WGP counting on RX 7900 XTX, adds 16-lane/row `Q8_0` decode GEMV, coalesced mapped D2H lane copy, `IQ2_XXS` RDNA3 WMMA prefill, default `HY4_STREAM_PIPE=1`, and adaptive hybrid CPU+GPU prefill (`HY4_HYBRID_PF`, up to +12% decode and +67% long-prompt prefill).
- **Bounded Engram row LRU cache and opt-in Linux `O_DIRECT`:** Adds `HY4_ENGRAM_LRU_MB` (default 64 MiB, `0` disables completely) and opt-in `HY4_ENGRAM_ODIRECT=1` for tight-RAM Linux rigs, cutting cold prefill latency (+42% cold `p512` prefill) and OS page cache pressure (-690 MB default, 0 MB with `O_DIRECT`).

### Fixes
- **Multi-GPU tensor-parallel decode fix:** Fixes a `window_tp()` guard regression from `#2189` where `head_tp == false` on homogeneous CUDA and HIP multi-GPU rigs left `tops_n`/`samps_n`/`topk_n` at 0 and emitted fallback tokens; restores full TP2/TP3 coherence and throughput (70+ tok/s decode on 3x V100).
- **TP hot/pinned pool sync (`#2184`):** Keeps `HY4_TP_PSTREAM` pinned pools in sync across `HY4_TP_HOT` swaps and preserves upstream FFN error state.
- **Cross-platform build fixes:** Guards `__builtin_ctz` with `_BitScanForward` under MSVC, defines `__logf(x)` as `logf(x)` in SYCL compat headers, and fixes `_mm_pause()` on Linux CUDA builds.
- **Multi-session TP shadow KV sizing:** Includes DFly2.1 TP shadow KV in multi-session allocation and memory planning (`src/hy4/hy4_model.cu`).
- **Tests & docs:** Refreshes `hy4/*` golden entries in `serve/ling_shared_golden_v1180.json` for `v1.2.39` KV/parallel choices, updates `README.md` and `docs/MODELS.md` with live Hy4.1-Flash sizes and setup IDs, and documents Hy4 `--parallel`.

### Contributors
Thank you to @needmorevram (`#2189`) for the Hy4.1-Flash lossless GGUF support, DFly2.1 drafter updates, and multi-GPU CUDA throughput optimizations, and to @Cass67 (`#2184`) for the `HY4_TP_PSTREAM` / `HY4_TP_HOT` sync fix.

## v1.2.39 - 2026-12-24

Major multi-GPU, concurrency, memory, and startup release for Mistral 5 Nano (NemoChonk) and Hy4-Flash, plus per-GPU `--reserve-gb` across every engine. Highlights include up to 2.39x faster cold starts, bit-identical cross-conversation prefix sharing (up to 1.90x faster concurrent prompt reads), 66.7% lower pinned host K/V RAM in multi-GPU tensor-parallel setups, and a full Hy4-Flash wave adding `--parallel N`, 4-bit latent KV caches, DFly2 streamed-KV drafting, and opt-in AMD RDNA matrix-core kernels.

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

### Headline Features
- **Mistral 5 Nano fast startup & slot-file restore (`#2129`):** Adds opt-in per-GPU weight upload threads (`MAYA_NC_UPLOAD_THREADS=1`), mmap prefault (`MAYA_NC_PREFAULT`), background unmap (`MAYA_NC_UNMAP_BG=1`), slice-by-8 CRC, and memory-mapped `.ncslots` restore. Note: `MAYA_NC_UPLOAD_THREADS=1` is a boolean opt-in (`0`/`1`; setting `1` spawns 1 upload thread per TP GPU).
- **Mistral 5 Nano bit-identical prefix sharing (`#2130`):** Opt-in `MAYA_NC_PREFIX_SHARE=1` (with `MAYA_NC_PREFIX_WAIT=1`) reuses KV state for matching prompt prefixes across concurrent conversations with bit-identical output.
- **Hy4-Flash multi-conversation serving (`#1953`), 4-bit latent KV (`#2028`), & DFly2 streamed drafting (`#2039`):** Adds opt-in `--parallel N` serving with request isolation, opt-in `--kv nvfp4|rq4` 4-bit latent KV caches (`400 B` rows), and DFly2 drafting over streamed KV in multi-slot starts.
- **Per-GPU `--reserve-gb` across every engine (`#2011`):** Accepts a comma-separated reserve per GPU (for example `--reserve-gb 2,4`) across NemoChonk, Hy4-Flash, Qwen4, Ling, and MM3, with Models page UI support and immediate Monitor expert-card reporting.

### Speed & Memory Gains
- **2.39x faster cold starts (`#2129`):** On 3-GPU tensor-parallel 95B Maya-L (`ctx=65536`), `MAYA_NC_UPLOAD_THREADS=1 MAYA_NC_PREFAULT=2 MAYA_NC_UNMAP_BG=1` cut cold-start READY time from 28.19 s to 11.75-12.20 s (saving ~16.4 s), with bit-exact `.ncslots` save/restore.
- **Up to 1.90x faster concurrent prompt reads (`#2130`):** Sharing a 4,096-token prefix across concurrent conversations copied KV state in 26.2-83.4 ms, cutting second-request prompt time by 1.79x-1.90x and 2-request total wall time by 1.44x-1.47x (hot reuse in 58.5-151.8 ms), 32/32 bit-identical.
- **66.7% less pinned host K/V RAM (`#2128`):** Opt-in `MAYA_NC_KV_HOST_SHARED=1` with `MAYA_NC_HOST_ALLOC=fast` shares one pinned host K/V copy across all TP GPUs, cutting pinned host K/V RAM from 1.50 GiB to 0.50 GiB on 3-GPU TP with 0 of 73,728 GPU-pair rows differing and 16/16 bit-identical tokens.
- **Lower TP index VRAM & load-planned workspace (`#2121`, `#2127`):** Opt-in `MAYA_NC_TP_IDX0=1`, `MAYA_NC_IDX_POOL=1`, and `MAYA_NC_WS_ALIAS=1` keep sparse index state on GPU 0 (broadcasting selections over P2P), add a pooled index with host spill tier, and cut per-sequence KV VRAM from 640 to 512 MiB/GPU with 32/32 bit-identical output.
- **Multi-conversation TP decode, SSD prefetch, & on-demand vision (`#2005`, `#2043`, `#2120`, `#2124`, `#2140`, `#2141`):** Adds batched TP `step_batch` decode, prefill interleave, `MAYA_NC_PAR_SHARE` scheduling, shared parked slots, VRAM staging of streamed K/V history (`MAYA_NC_KV_STAGE`, `MAYA_NC_KV_IDX_HOST`), persistent offset-sorted SSD I/O with L+1 prefetch, chosen-GPU on-demand vision (`MAYA_NC_VISION_GPU`, 0 MiB resident when idle), and ViT scratch buffer aliasing.
- **Hy4-Flash helper split, arena lending, & RDNA matrix-core kernels (`#1432`, `#1805`, `#1806`, `#1910`):** Adds opt-in host-backed Lead+Helper split (`#1910`), idle prompt arena lending (`HY4_LEND=1`, `#1432`), opt-in AMD RDNA fused int8 prompt experts (`HY4_RDNA_FUSED=1`, `#1805`), and one-pass RDNA window attention WMMA (`HY4_ATTN_WIN_WMMA=1`, `#1806`, 44.36 tok/s and 32/32 bit-identical on dual-GPU AMD ROCm).
- **Community speed benchmarks:** Added 8 community speed rows to `README.md` (`#1824`, `#2036`, `#2047`, `#2083`, `#2102`, `#2107`, `#2111`, `#2123`).

### Fixes
- **Hy4-Flash `streamed_pipe` missing return (`#1565`):** Fixed a missing return in the `streamed_pipe` fill lambda.
- **HIP/SYCL build guard:** Guarded `kTcSmem` startup logging under `MAYA_USE_HIP` and synced `tools/intel_src_pass.py` line tables and `docs/qwen4moe/PARITY.md`.
- **Windows slot-keep test & clean-room hygiene:** Drained stderr continuously in `tests/nemochonk/test_slot_keep.py` to prevent Windows pipe deadlocks, and refactored `src/nemochonk/nc_convo.cpp` checkpoint budget reset for clean-room compliance.

### Contributors
Thank you to @ButterMeWaffle (`#2043`, `#2120`, `#2121`, `#2124`, `#2127`, `#2128`, `#2129`, `#2130`), @One-sixth (`#1910`, `#1953`, `#2028`, `#2039`), @hpnout2000-spec (`#2140`, `#2141`), @merbanan (`#1805`, `#1806`), @ComfyChloe (`#2011`), @arpleasa (`#1432`), @ErikOHiggins (`#1565`), and @saatvik-viniak (`#2005`) for the PRs, benchmarks, and fixes in this release!

## v1.2.38 - 2026-12-23

Mistral 5 Nano gains opt-in asymmetric KVarN KV caches and a rolling FP16 tail, cutting KV-cache memory by up to 56% vs FP16 (17% vs Q8) with bit-identical output across verified configurations. This release also brings per-request thinking budgets, hardened DSML tool-call handling, Qwen4 dashboard concurrency and vision controls, multi-card Intel Arc setup for GLM-5.3-Flash, and stability, validation, and opt-in kernel improvements for DeepSeek-V4.1.

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

### Mistral 5 Nano (NemoChonk)
- **Asymmetric KVarN KV caches and rolling FP16 tail (`#2149`):** Supports independent K/V KVarN bit widths and a rolling FP16 tail for Mistral 5 Nano, cutting KV memory by up to 56% vs FP16 (17% vs Q8) with bit-identical output. Rebased onto `v1.2.37` and tested across NVIDIA (`sm_70` and `sm_60`–`sm_120`), AMD ROCm, and Intel Arc (Linux and Windows).

### Server, Frontend & Setup
- **Per-request thinking budget & answer reserve (`#2148`, fixes `#2109`):** Honours per-request `thinking_budget` (alias `reasoning_budget`; `0` disables the cap for that request) and `answer_reserve` across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` without mutating the server default.
- **DSML quoted calls & reasoning salvage (`#2143`):** Keeps balanced quoted `<DSML invoke>` blocks inside parameter values as literal data without stalling streaming, closes unclosed invokes cleanly, preserves native DSML in reasoning traces, and salvages the last complete tool call written in reasoning when a turn emits no answer.
- **Models page Qwen4 `--parallel`, Images switch & external `--mtp` (`#2058`, fixes `#2057`):** Adds Answers at once (`--parallel` 1–8) and the Images (`--mmproj`) switch for Qwen4-35B-A3B, and recognises external `--mtp` drafter files (e.g. FITQ + Q8_0 drafter).
- **GLM-5.3-Flash multi-card Intel Arc setup (`#1847`):** Runs GLM-5.3-Flash Maya-XS across multiple discrete Intel Arc GPUs (`MAYA_SYCL_MULTI_DEVICE=1`), matching Qwen4, NemoChonk, and DeepSeek setup behaviour.
- **Expert-pruned DeepSeek-V4.1-Flash DSpark packing (`#2116`):** `tools/ds4/pack_gguf.py::dspark_fill` now fills DSpark geometry for expert-pruned V4.1-Flash trunks (`0 < n_routed_experts <= 384`).
- **Benchmarks (`#2106`):** Added 4× RTX 4090 benchmark rows for DeepSeek-V4.1-Flash-1214 and Hy4-Flash.

### DeepSeek-V4.1 (`maya-ds4`) Stability, Validation & Opt-in Kernels
- **Pack & slot validation (`#2150`, `#2142`):** Validates `tensors.txt` file indexes and bounds-guards `Pack::read_at`/`Pack::at`; validates loaded slot token IDs against the vocabulary, checks picture mark spans without integer wrap, and rejects `.bin`/`.meta` token mismatches.
- **TP prompt ring equalization & YOCO backup THP fix (`#1999`):** Equalizes prompt staging `ring_n`/`ring_parts` across ranks of each TP group to prevent uneven-split all-reduce deadlocks, and disables `MADV_HUGEPAGE` on YOCO backup allocations to prevent first-prefill compaction stalls.
- **Mixed-GPU `--part-from` fusion check fix (`#2030`):** Skips `away()` layers in load-time HC MSN, HC fuse, decode-trim Q8, and route-fuse checks so split front/part engines only self-check layers they hold.
- **Per-slot `DS4_MTP_GRAPH=1` cache (`#2096`, opt-in):** Caches captured MTP CUDA graphs per sequence slot under `--parallel > 1`, validated against bound ring and hidden-state pointers, with tightened eligibility checks and leak-free lifecycle management.
- **Tensor-core indexer key-row gate (`#2108`, opt-in):** Adds `MAYA_DS4_INDEX_TC_MIN_N` (default `0`, unchanged) so short multi-conversation batches stay on single-launch `index_score_rows` while long contexts use tensor cores / WMMA.
- **Busy-expert FP16 GEMMs on MXFP4 / mixed layers (`#2137`, opt-in):** Adds `MAYA_DS4_FAT_MXFP4=1` (default off) to enable `fat_gate_up`/`fat_down` FP16 GEMMs on MXFP4 and mixed IQ/Q3_K + MXFP4 layers.
- **CPU lane Zen 3 AVX2 IQ2_XXS / IQ2_S forms (`#2135`):** Adds bit-exact scalar-grid AVX2 forms 4 and 14 (auto-verified against `ggml-cpu` and timed at startup) with a standalone parity test.

### Contributors
Thank you to **Anbeeld** (`#2149`), **coffee405** (`#2148`), **yeze** (`#2142`, `#2143`, `#2150`), **alisalman0499** (`#2116`), **oscarlius** (`#2096`, `#2106`, `#2108`), **ComfyChloe** (`#2058`), **vikcious** (`#1847`), **needmorevram** (`#1999`), **trappsquid** (`#2137`), **SimonX200** (`#2135`), **acmebiella-spec** (`#2030`), and **Sloox** (`#2030`) for the PRs, reports, and fixes in this release!

## v1.2.37 - 2026-12-23

Broad stability, speed, and robustness release across DeepSeek-V4.1-Flash, GLM-5.3-Flash, Hy4-Flash, Mistral 5 Nano, Qwen4, Ling, and the shared server/dashboard. Highlights include faster bit-exact DeepSeek MXFP4 and shared EXL3 GPU/CPU kernels, multi-GPU deadlock and memory fixes, per-request Monitor progress bars, and hardened message/document/MCP handling.

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Faster bit-exact MXFP4 kernels (`#1974`, `#2139`):** Vectorizes `mx_combine_f4_kernel` (float4 with shared plan metadata) and adds a bit-exact 2-rows-per-warp `mx_down_rows2_kernel` for `NE=1,8`.
- **Multi-GPU deadlock and safety fixes (`#1992`, `#1998`, `#2088`, `#2099`, `#2118`):** Pre-warms FP16-output cuBLAS GEMMs to prevent multi-GPU deadlocks under `DS4_ATTN_F16_OUT=1`, refuses unknown FITQ code IDs instead of silently mis-running them, guards `fitq_wait_kernel` acquire/`__nanosleep` to `sm_70+` (Pascal compile fix), refuses over-context prompts cleanly before mutating state, and guards `mx_geometry` / Engram bounds and scratch cleanup.
- **Prefill, parallel slot, and Windows WDDM fixes (`#1942`, `#1946`, `#2021`, `#2022`, `#2023`, `#2024`):** Fixes multi-mark prefill reserve guards, uses device pull time in zero-copy split checks, reserves Windows WDDM pinning headroom (`DS4_PIN_ROOM_GB`), smooths `DraftPolicy` cost fitting, isolates ablated slot/prefix caching by ablation state, and adds per-slot lookup, prefix cuts, and per-request decode/store stats under `--parallel`.
- **Engram loading and packing (`#1931`, `#2044`):** Adds opt-in parallel Engram RAM prefetch (`MAYA_DS4_ENGRAM_PIN_THREADS`) and supports official FP8 safetensors Engram shards in `tools/ds4/pack_gguf.py --engram`.

### GLM-5.3-Flash & Shared EXL3 / CPU Kernels
- **Shared EXL3 GPU speed and deadlock fixes (`#2070`, `#2078`):** Adds `sm_80+` XOR-swizzled reconstruction and compact `TileRing` dispatch (bit-exact default), fixes the multi-GPU `RunRows` carveout deadlock, keeps Pascal `sm_60/61` within the 4,096-byte kernel parameter limit, adds HIP RDNA3/3.5 WMMA dense prefill kernels (`gemm_rows`, `mv`, `K2=6/8`), and keeps Intel SYCL stubs in sync.
- **DFlash2 VRAM, prefill, and TP fixes (`#1702`, `#1725`, `#1765`, `#2063`, `#2069`):** Shares `kda_bak_` on slot 0 under `--parallel > 1 --dflash`, widens the `glm_prefill` staging ring (`NG=8`) with opt-in W16/CPU/MMQ knobs, adds opt-in `MAYA_GLM_KDA_WY=1` tensor-core chunked WY prefill (`sm_80+`, Windows CUDA fixed with portable `memcpy`), adds opt-in `MAYA_GLM_TP_SLICE_READ=1|2` byte-range slice reads, and fails closed with HTTP 422 on GLM link-mode helper faults.
- **Shared CPU AVX2 `Q3_K` rows (`#2136`):** Adds bit-exact multi-token AVX2 `Q3_K` expert rows (`nt >= 2`) shared across CPU lanes.

### Hy4-Flash, Ling, Mistral 5 Nano & Qwen4
- **Hy4-Flash (`#1727`, `#1807`):** Widens the `moe_sort` bitonic fast path to 8,192 rows with opt-in `HY4_PSTREAM_BUFS` / `HY4_WCACHE_M`, and adds opt-in `HY4_TP_PSTREAM_ASYNC=1` DMA overlap for TP pinned streaming.
- **Ling (`#2053`):** Pre-allocates per-device `rms_wsum_buf` at load and guards CUDA/HIP graph capture across multi-GPU prompts.
- **Mistral 5 Nano (`#2052`):** Deduplicates identical separate-MTP `token_embd.weight` and `output.weight` GPU uploads to save VRAM on models that share them.
- **Qwen4 (`#2068`):** Checks `STOP`/`PAUSE` between vision tower blocks so image encoding cancels promptly.

### Server, Monitor & Security Hardening
- **Per-request Monitor bars (`#2066`):** Shows individual `live.requests` bars in Right now, Context, and Sidebar using a single locked snapshot so finished requests never stay stuck in summary/history while another chat runs.
- **Resilience and input hardening (`#2087`, `#2092`, `#2093`, `#2094`, `#2095`, `#2097`, `#2098`, `#2110`, `#2112`, `#2114`, `#2134`):** Adds `MAYA_START_TIMEOUT_S`, returns HTTP 503 on failed engine restarts, restarts dead engines in `_sliced`, prevents queued requests from inheriting previous `DONE` figures, releases held stop-string prefixes before quoted markers, handles malformed message content / `content_blocks` / `token-savings.json` / MCP JSON-RPC responses and HTTP transport faults, and bounds hostile PDF, Office, and RTF parsing.

### Contributors
Thank you to **mkiche** (`#2118`), **ComfyChloe** (`#2066`, `#2068`), **yeze** (`#2087`, `#2088`, `#2092`–`#2095`, `#2097`–`#2099`, `#2110`, `#2112`, `#2114`, `#2134`), **oscarlius** (`#1727`, `#2044`), **merbanan** (`#1807`), **trappsquid** (`#1974`, `#2136`, `#2139`), **QuanLam2006** (`#1992`), **embogomolov** (`#1942`, `#1946`, `#2021`–`#2024`), **midhatn** (`#1931`, `#1998`), **sanastasiou** (`#2069`, `#2070`), **zyYuc** (`#2078`), **leonelv** (`#2063`), **contrapuntal** (`#1725`), **neuromaniacMD** (`#1765`), and **jeremiahlangner** (`#1702`) for the PRs, reports, and fixes in this release!

## v1.2.36 - 2026-12-23

Mistral 5 Nano adds concurrent speculative drafting across up to eight simultaneous conversations, native inline thinking-budget closing, expanded vision image capacity for long sessions, and dashboard multi-chat controls (default remains one conversation). DeepSeek-V4.1-Flash gains repeatable CPU-lane expert ordering with caching off, unified MXFP4 prompt row thresholds, and Windows AMD/Intel build and link fixes.

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)
- **Concurrent speculative drafting across multiple conversations (`--parallel 2..8`):** Enables per-slot MTP and prompt-lookup drafting, per-slot rollback and sampler isolation, warm multi-slot draft-policy sharing, and contention-aware verify caps while keeping `--parallel 1` as the default.
- **Native inline thinking-budget closing (`think_open`):** Closes reasoning inside the engine in a single `GEN` call (avoiding cross-pipe `STOP` races and prefix rewinds across recurrent layers), with integer `INFO think_open=1` detection and automatic fallback for older engines.
- **Models page concurrent chat controls (`#2057`, `#2058` Mistral part):** Exposes **Answers at once** (1–8) in **Models → Engine settings**, preserves custom manual values above 8, and scales context memory estimates with slot count.
- **Expanded vision session capacity:** Raises the `MMI1` limit from 64 pictures / 256 MiB to 1,024 pictures / 1,024 MiB so long multi-image agentic sessions do not stop at image 65.
- **Prompt-cache accounting and read-only profile protection (`#2000`):** Keeps accurate prompt-cache and generation totals when a resumed or budget-closed answer ends at EOS or disconnects, and ensures `MAYA_NC_PROFILE_READONLY=1` skips saving on mixed-helper shutdown.

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Repeatable CPU-lane expert ordering with caching off (`#2073`):** Keeps CPU-lane expert ordering fixed to the startup profile when expert caching is disabled so repeated prompts stay stable after unrelated requests.
- **Aligned MXFP4 prompt row thresholds (`#2086`):** Uses a single `light_rows()` threshold across both `gg::set_gate_up` and `gg::set_down` dispatch paths, preventing skipped rows under `DS4_PROMPT_FAST` and custom `DS4_IQ_LIGHT_MAX` settings.
- **Windows AMD (HIP) and Windows Intel (SYCL) build fixes (`#2038`):** Guards the MSVC-only host all-reduce path away from clang on Windows and links the active oneAPI compiler builtins library for CPU feature detection on Windows x64 SYCL builds.

### Server
- **Multi-segment usage totals on resumed answers:** Preserves the original prompt/cache counts and sums generation totals when a resumed answer completes or disconnects cleanly.

### Contributors
Thank you to **coco-famihiro** (`#2000`), **tobitege** (`#2038`), **ComfyChloe** (`#2057`, `#2058`), **olobarius** (`#2073`), and **lyashevska** (`#2086`) for the PRs, reports, and fixes in this release!

## v1.2.35 - 2026-12-20

Qwen4 adds opt-in asymmetric KVarN KV caches with a rolling FP16 tail, CUDA KV streaming, and experimental DFlash2 drafting. Intel Arc Pro B65 and B70 (Battlemage G31) gain ahead-of-time SYCL kernels and XMX support across engines, alongside hardened updater verification, multi-engine fixes, and 18 community benchmark rows.

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

### Qwen4-35B-A3B (`maya-qwen4moe`)
- **Asymmetric KVarN KV caches and rolling FP16 tail (`#1938`):** Adds opt-in `kvarn2`–`kvarn8` KV caches (including asymmetric `--k` / `--v` pairs), `q4_0` (`q4`) and `k8v4` modes, configurable rolling FP16 tails (`--kv-tail`), and a `--kv-capabilities` probe on CUDA and HIP builds. Setup and the Models page preserve custom KV configurations automatically; default `q8` behavior is unchanged.
- **CUDA KV streaming, multi-GPU drafting, and experimental DFlash2 (`#1938`):** Adds opt-in host-backed CUDA KV streaming (`--kv-streaming on|auto`), multi-GPU pipelined and parallel drafting improvements, and experimental DFlash2 speculative drafting (`--draft dflash2`).
- **Unified-memory planning fix (`#1768`):** Stops capping unified-memory device plans by the OS `MemAvailable` figure when the GPU reports more memory than the OS counts as RAM (such as Windows on RTX Spark N1X), keeping experts resident in VRAM instead of spilling to storage.
- **Attribution notice in `--help` / `-h`:** Appends the engine's attribution notice to `--help` and `-h` output to match `--version` and `--licence`.

### Intel Arc
- **Ahead-of-time kernels and XMX for Battlemage G31 (`#1925`):** Adds `intel_gpu_bmg_g31` detection (PCI IDs `e220`–`e223` and `Arc Pro B65 / B70` naming) and AOT SYCL compilation targets across DeepSeek-V4.1-Flash, Mistral 5 Nano, and Qwen4 builds and setup, plus XMX kernel enablement for Mistral 5 Nano and Qwen4.

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Loopback mixed-GPU splits and remote part address filtering (`#1968`):** Keeps local `--mixed-gpus split` traffic bound to `127.0.0.1` and adds optional `MAYA_POOL_BIND` and `MAYA_POOL_PEER` IPv4 controls to restrict cross-machine `--part-serve` links.
- **Per-device indexer scratch sizing (`#1970`):** Sizes per-GPU decode indexer scratch buffers to the layers actually placed on each card rather than allocating full context on every card.
- **Active ablation row check (`#1973`):** Only disables `DS4_AR_POST` and `DS4_LATE_POST` when ablation rows are actually active.
- **Strict CLI numeric validation (`#1954`):** Routes the remaining core placement and runtime numeric flags through `num()` range checking so invalid values fail cleanly instead of silently turning into `0`.

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)
- **Default thread count on 8-core and smaller SMT CPUs (`#1957`):** Uses the physical core count by default on CPUs with 8 or fewer physical cores while keeping `1.5x` SMT scaling on larger symmetric CPUs.
- **Windows on ARM64 build compatibility (`#1933`):** Checks target architecture before compiler in `cpu_relax()` and `cpu_relax_moe()` so `maya-nemochonk` builds cleanly with MSVC on ARM64.

### Updater, Server, Benchmarks & Docs
- **Hardened official updater compatibility:** Verifies the official repository by numeric GitHub repository ID (`1407997858`) with pre-connect redirect checks, automatic stale-offer clearing on failed refreshes, strict offer-to-source binding with single-tag fetches, and rate-limit/timeout hardening (preserving `mw00/project-maya`).
- **GLM tool-call parser recovery (`#1959`):** Cleanly terminates a GLM tool-call value when the model omits `</arg_value>` before the next declared `<arg_key>` pair, across both complete and streamed responses.
- **Mid-stream error accounting in `agent_bench` (`#1961`):** Counts mid-stream engine error events followed by `[DONE]` as failed requests instead of completed turns.
- **Systemd session-parking guidance (`#1960`):** Recommends `KillMode=mixed` in `docs/SETUP.md` so `maya.py` can flush parked conversations (`.ncslots`) cleanly on service stop.
- **Community benchmark additions:** Added 18 verified community benchmark rows to `README.md` across Mistral 5 Nano (`#1929`, `#1852`, `#1918`, `#1861`, `#1937`, `#1866`), GLM-5.3-Flash (`#1820`, `#1825`), and DeepSeek-V4.1-Flash (`#1801`, `#1809`, `#1776`, `#1791`, `#1753`, `#1892`, `#1850`, `#1783`, `#1781`, `#1867`).

### Contributors
Thank you to **Anbeeld** (`#1938`), **tragicwinds** (`#1959`), **DKeken** (`#1968`, `#1961`), **roihuvaara** (`#1925`), **midhatn** (`#1970`), **Obscuras211** (`#1933`, `#1768`), **trappsquid** (`#1973`), and **yeze** (`#1954`) for the PRs, as well as **LeandrosCatania** (`#1957`), **salty-solnet** (`#1960`), **penink-WH** (`#1929`), **dailygeek** (`#1852`), **KB-hmm** (`#1918`), **drrck82** (`#1861`), **phuai007** (`#1937`), **ppkrol** (`#1866`), **zeljkokalezic** (`#1820`, `#1809`, `#1791`), **Vyviel** (`#1825`), **DikiyLifter** (`#1801`), **KCrawford100** (`#1776`), **talisp** (`#1753`), **ghbench** (`#1892`), **itsskin** (`#1850`), **Artur400tr** (`#1783`), **arpleasa** (`#1781`), and **capylab** (`#1867`) for the reports, testing, and benchmarks in this release!

## v1.2.34 - 2026-12-20

Mistral 5 Nano can now use NVIDIA and AMD cards together on Linux. DeepSeek-V4.1-Flash-1214 gains two EXL3 options and native Blackwell FP4 kernels. You can also export benchmark results locally as JSON and Markdown.

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)
- **Cross-vendor NVIDIA CUDA + AMD HIP multi-GPU on Linux (`#1868`):** Pairs NVIDIA and AMD cards in one setup with either vendor able to lead (pass `--mixed-gpus off` to run on the lead card alone). Includes shared-memory validation, clean failover if the second process stops, Windows build compatibility, and an opt-in MTP draft vocabulary cap (`MAYA_NC_MTP_DRAFT_VOCAB`).
- **Sampled decode and expert placement improvements (`#1868`):** Mistral 5 Nano now uses expert usage profiles to divide work between cards. Set `MAYA_NC_DRAFT_PROG_CONF=1` to try progressive confidence thresholds for sampled decoding.
- **Direct weight streaming and lower RAM pressure during loading (`#1883`):** Streams weights directly from storage during startup using unbuffered I/O on Windows (with automatic buffered fallback and clean mapped-page release) to reduce RAM pressure during startup.
- **Tighter `--kv-streaming auto` planning (`#1908`):** Checks per-card KV fit before switching to streaming. When full KV already fits in VRAM, `auto` only streams if freeing KV opens substantial space for offloaded experts, and prints a clear startup hint when auto-offload activates. Explicit `--kv-streaming on/off` flags are unchanged.
- **Picture-boundary restore points (`#1893`):** Saves bounded restore points at picture boundaries, including cold reads and pictures starting right at the live prefix end.
- **Pascal tensor-parallel fix (`#1919`) & Linux HIP PIE build fix (`#1934`):** Preserves the wait loop on NVIDIA Pascal (`< sm_70`) for host-based tensor-parallel all-reduce, and builds `nc_core` with position-independent code (`-fPIC`) for PIE/lld ROCm links (such as Fedora 44).

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **DeepSeek-V4.1-Flash-1214 EXL3 2.9 & 3.5 bpw (`#1940`):** Wires LibertAIDAI's 1214 EXL3 quants (`--ds4-quant 1214-exl3` and `1214-exl3-3.5`) into setup, CLI, and the Models page (replacing the older 1017 EXL3 listings while keeping explicit 1017 keys working), backed by verified 1214 Engram shards with SHA-256 reuse checks and `tokenizers<1` compatibility.
- **Optional EXL3 DSpark expert quantization (`#1940`):** Extends `DS4_MTP_QUANT` (`MAYA_DS4_MTP_QUANT`) to EXL3 packs with source-verified atomic cache writes; native EXL3 remains the default.
- **EXL3 optimizations & native Blackwell (`sm_120a`) FP4 kernels (`#1940`):** Adds EXL3 decode/prefill optimizations and native `sm_120a` kernels on NVIDIA Blackwell, keeping the new precision-changing, CPU-prefill, YOCO cache, and tree-speculation paths safely opt-in by default while protecting FITQ prompt batches and weight caches and keeping existing prompt controls (`DS4_Q_F16`, `DS4_WOA_CONTIG`, `DS4_O_F16_FUSED`) intact.
- **Multi-GPU stability and recovery hardening:** DeepSeek now checks for failed operations before reusing saved state and discards invalid results from remote workers.
- **Built-in MTP / DSpark VRAM budgeting and clear GPU OOM reporting (`#1912`):** Budgets pre-load drafter weights, runtime drafting scratch, checkpoint snapshots, and exact per-member tensor-parallel trimming across all multi-card groups; the server wrapper now reports GPU VRAM out-of-memory errors distinctly instead of blaming system RAM.
- **Intel SYCL long-context shared-memory cap (`#1927`):** Caps SYCL dynamic shared-memory opt-in and top-k merge sizing to both the card's local memory and the compiled SYCL budget to address the first-token failure reported after a 51K prompt on Intel Arc.
- **Draft-cost band & AMD HIP calibration fixes (`#1846`, `#1829`):** Selects the active context band before recording trusted-lookup timing (including early returns), and uses the AMD HIP card inventory in profile order when planning `--calibrate` trials.

### Server, Dashboards, Intel Arc, Benchmarks & Docs
- **Voluntary offline local benchmark export (`--bench-export` / `--export-bench`):** Exports privacy-sanitized local JSON (`schema_version: 1`) and Markdown benchmark files on demand, stripping paths, usernames, hostnames, IPs, GPU UUIDs, prompts, outputs, and raw logs, with zero network calls or automatic submission.
- **Per-request progress tracking (`#1941`):** Keeps token counts and first-token timestamps per request so overlapping streams report accurate console progress rates.
- **Qwen4 dashboard expert placement (`#1904`):** Uses startup expert counts for any missing live dashboard values while preserving reported zeros (display only).
- **Intel Arc post-update rebuilds (`#1913`):** Passes detected Arc card details through refresh rebuilds so card names and targets stay accurate.
- **AMD RDNA 2 multi-GPU / VFIO guide (`#1819`):** Documents optional `GPU_MAX_HW_QUEUES=3` and `HSA_ENABLE_SDMA=0` settings and the vision note in the AMD guide.
- **Community benchmark additions (`#1812`, `#1890`, `#1882`, `#1838`, `#1826`, `#1714`):** Added nine benchmark rows in `README.md` (and `#1812`'s RTX 5070 DeepSeek-1214 Maya-XS row in all four README languages), explicitly noting the local modified chat template on the four `#1890` entries.

### Contributors
Thank you to **needmorevram** (`#1868`, `#1940`), **bigbrid2023** (`#1934`), **orlyandico** (`#1919`), **vikcious** (`#1913`), **oscarlius** (`#1846`), **embogomolov** (`#1941`), **dailygeek** (`#1893`), **WhatIsMyOldUserName** (`#1819`), and **hugou74130** (`#1812`) for the PRs, as well as **Anbeeld** and **Vyviel** (`#1883`), **QuanLam2006** and **ComfyChloe** (`#1908`), **Ph0rk0z** (`#1912`), **dzonek** (`#1927`), **kennethx** (`#1904`), **zXRockBearXz** (`#1829`), **harment** (`#1890`), **gafferino-maker** (`#1882`), **gegnep** (`#1838`), **uris-code1** (`#1826`), and **rorait** (`#1714`) for the reports, testing, and benchmarks in this release!

## v1.2.33 - 2026-12-20

Focused on **Mistral 5 Nano** multi-GPU stability and vision reliability: fixes the CUDA tensor-parallel P2P AllReduce first-prompt hang (`#1916`), restores sampled multi-GPU MTP drafting acceptance (`#1926`), hardens vision GPU OOM fallback with `STOP` cancellation and progress heartbeats (`#1915`), and enables per-picture KV prefix cache reuse across multi-image turns (`#1915`).

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)
- **Multi-GPU P2P AllReduce launch separation (`#1916`):** separates every P2P AllReduce barrier launch loop from surrounding compute loops across all tensor-parallel GPUs and gives Stage 3 its own completion event (`ev_ar_ffn_done`) instead of reusing Stage 1's event, eliminating first-prompt deadlocks on overlapped P2P AllReduce setups (`ov_p2p_moe` / `ov_p2p_mtp_moe`) while preserving bit-exact output and overlap performance.
- **Sampled multi-GPU MTP drafting acceptance fix (`#1926`):** threads `want_full_logits` through `run_mtp_batch_tp` and encodes it into the TP MTP CUDA graph key (`mtp_graphs_`) so non-greedy MTP drafting (`draft_nucleus` / `draft_row`) populates full logits instead of reading stale buffers from the fused BF16 top-1 kernel, restoring healthy sampled acceptance while keeping the fused kernel speedup for greedy TP drafting.
- **Vision GPU OOM fallback, `STOP` cancellation, and per-picture KV prefix reuse (`#1915`):**
  - Checks free VRAM up front (including adapter outputs and headroom) before allocating transient GPU vision buffers, clears sticky GPU errors, and skips stream sync when no GPU work was launched.
  - Emits layer progress heartbeats (`NOTE`/`PP`), honors `STOP` cancellation between pictures and ViT layers on both GPU and CPU, tiles CPU vision matmuls with AVX2+FMA dispatch where available, and guards `thread_pool::parallel_for` against nested deadlocks.
  - Replaces whole-conversation KV cache resets whenever pictures change with per-picture `{start, digest, span_len}` prefix clamping so appending new images reuses the full prior KV prefix and editing/removing an image reuses everything before it (bit-exact vs cold prefill).

### Contributors
Thank you to **jorgermp** (`#1916`), **Imperator71** (`#1926`), and **foruxs** (`#1915`) for the detailed reports, diagnostics, and bisect work behind this release!

## v1.2.32 - 2026-12-19

Focused on **Mistral 5 Nano** session parking on GPU, repeatability, stability, and AMD/CPU speedups (full GPU session parking and `.ncslots` persistence across CUDA, HIP, and Intel SYCL; opt-in `--repeatable` mode `#1889`; graceful graph OOM fallback and tight-VRAM 262K prompt recovery `#1894`; RDNA 4 prefill `#1876`; AMD HIP `TP=2` multi-GPU prefill `#1900`; and opt-in AVX-512 BW+VNNI CPU tier `#1891`), alongside the **native Apple Silicon Metal backend for `maya-qwen4moe` (`#1887`)**.

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)
- **GPU session parking and disk persistence (`MAYA_NC_SLOT_KEEP=1`):** enables full conversation parking on CUDA, HIP, and Intel SYCL backends (matching CPU support) so switching between conversations resumes without re-prefilling from token 0. Supports standard VRAM KV, `--kv-streaming on`, `--kv auto`/`f16`/`q8`/`f32`, MTP drafting, single-GPU, and multi-GPU TP/layer-split layouts, with CRC-checked `.ncslots` persistence across restarts. Adds `MAYA_NC_SLOT_KEEP` / `_CAP` / `_MIN` / `_MIB` / `_FILE` / `_FILE_MIB` (keeping `MAYA_Q4_SLOT_*` as automatic fallbacks).
- **Opt-in cross-start repeatability (`--repeatable` / `MAYA_NC_REPEATABLE=1`, `#1889`):** locks greedy decoding and MTP draft-window choices across restarts (including heterogeneous multi-GPU setups) without affecting default speed, plus an always-on expert-promotion synchronization fix.
- **Tight-VRAM 262K stability and prefill recovery (`#1894`):** adds graceful fallback to eager decode when CUDA/HIP graph capture or instantiation hits an out-of-memory limit on tight VRAM, and preserves tensor-core sparse-indexer prefill when VRAM headroom constrains batch size to `64`.
- **AMD RDNA 4 and HIP `TP=2` prefill speedups (`#1876`, `#1900`):** accelerates RDNA 4 (`gfx1200`/`gfx1201`) Mistral prompt processing (`1.4×–2.0×` reported on Radeon AI PRO R9700) and enables AMD HIP `TP=2` multi-GPU tensor-core MoE/attention prefill and fast peer-to-peer all-reduce while keeping existing opt-outs and single-GPU behavior unchanged.
- **Opt-in AVX-512 BW+VNNI `IQ3_S` CPU tier (`#1891`):** adds `MAYA_NC_IQ_CPU_TIER=avx512bw` for AVX-512 CPUs without VBMI (such as Skylake-SP and Cascade Lake), bit-identical to AVX2 with a new `nc_test_iq_tiers` self-test (auto-selection unchanged).

### Qwen4-35B-A3B (`maya-qwen4moe`)
- **Native Apple Silicon Metal backend (`#1887`):** adds a clean-room native Metal backend inside `src/qwen4moe/` (`-DMAYA_ENABLE_METAL=ON`, `--backend metal`) targeting Apple Silicon (Apple7+ GPUs on macOS 27+ via Metal Shading Language 4.1, GGUF quants), with full Metal kernel/backend test suites and macOS CI coverage.

### Contributors
Thank you to **Mark Henderson** (`#1887`), **krzsda** (`#1876`), **QuanLam2006** (`#1891`), and **jiayeZhu** (`#1900`), as well as **gafferino-maker** (`#1889`) and **salty-solnet** (`#1894`) for the contributions, testing, and reports in this release!

## v1.2.31 - 2026-12-19

A broad multi-engine update focused on **Mistral 5 Nano** performance, memory efficiency, and hardware support (major speedups across AMD Radeon, NVIDIA Tesla V100, long-context 480K decode, and Intel Arc B580; NVIDIA Pascal `sm_6x` support; automatic GGUF unmapping when zero experts stay on SSD; Windows AMD RAM-budget fix; and opt-in `MAYA_NC_CPU_FLOW=0`), alongside a **21×–31× Qwen4 FITQ drive-tier prefill fix (`#1869`)**, **DeepSeek-V4.1-Flash multi-card Intel Arc (`#1855`) and `--repeatable` parity mode (`#1743`)**, **API `id_slot` conversation pinning (`#1863`)**, and **macOS / Apple Silicon Metal & MCP improvements (`#1871`–`#1873`, `#1886`)**.

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)
- **Major decode and prompt speedups across AMD Radeon, NVIDIA Volta, long context, and Intel Arc (all bit-exact vs `v1.2.30`):**
  - **AMD Radeon (`RX 7900 XTX` + host RAM, `32K` `--bench --compare` vs `v1.2.30`, `--kv auto`, MTP on):** Maya-M decode **`106.2 tok/s` (`+8.4%`)**, 2K prompt **`2,520 tok/s` (`+47.9%`)**, 8K prompt **`2,394 tok/s` (`+50.3%`)**; Maya-S decode **`117.9 tok/s` (`+7.5%`)**, 2K prompt **`2,897 tok/s` (`+53.8%`)**, 8K prompt **`2,646 tok/s` (`+52.4%`)**.
  - **NVIDIA Tesla V100 (`32K` `--bench --compare` vs `v1.2.30`, `--kv auto`, MTP on):** `2× V100 TP=2` Maya-L decode **`124.3 tok/s` (`+40.8%`, bit-exact)**; `1× V100` Maya-S (`--reserve-gb 1.5`) decode **`104.9 tok/s` (`+36.6%`)**, 2K prompt **`1,673 tok/s` (`+4.4%`)**, 8K prompt **`1,906 tok/s` (`+4.6%`)**.
  - **Long-context 480K (`2× V100 TP=2` Maya-L, `--kv q8`):** decode **`+89.1%` faster** (`36.5 → 69.1 tok/s`) and 480K prompt processing **`+19.5%` faster** (`1,495 → 1,786 tok/s`), bit-exact.
  - **Intel Arc B580 (Linux/WSL2 & Windows 11 SYCL):** faster decode, MTP verification, and grouped XMX prefill across Maya-M and Maya-L (keeping bit-exact `MAYA_NC_SYCL_SG16_GEMV=1` default), reaching **`34–40 tok/s`** MTP on Maya-M and Maya-L with Intel Level Zero immediate command lists applied automatically on Linux/WSL2 SYCL launches when unset by the user.
- **NVIDIA Pascal (`sm_60`/`sm_61`) support (`#1857`, `#1860`, `#1870`):** compiles cleanly for Pascal GPUs, enables setup on Pascal-only systems, and adds non-WMMA prompt processing paths for dense and IQ3_S expert layers.
- **Release GGUF file mappings when zero experts are on SSD (`#1883`):** once all weights are loaded into VRAM/RAM and zero experts stream from disk, `maya-nemochonk` unmaps and closes the GGUF shard views automatically (reducing resident host memory by over `55 GiB` on Maya-L; set `MAYA_NC_KEEP_MMAP=1` to opt out).
- **Windows / Linux AMD HIP automatic RAM budget fix (`#1865`):** stops capping automatic RAM expert placement at the pinned-memory limit when all RAM experts run on the unpinned CPU-MoE path, preventing unnecessary SSD spillover on 64 GB+ systems.
- **CPU MoE controls & tier selection (`#1885`):** adds opt-in `MAYA_NC_CPU_FLOW=0` to select the two-pass CPU-lane path instead of the flow pipeline, and fixes startup CPU tier tie-breaking so AVX-VNNI / AVX-512 tiers are not downgraded on near-ties.
- **Monitor & draft-policy stability:** clears stale stats on engine reload, reports prompt-processing progress per batch in Monitor, and prevents initial graph-capture latency from skewing MTP draft-policy timing on multi-GPU TP and offload setups.

### Qwen4-35B-A3B (`maya-qwen4moe`)
- **Fixed drive-tier FITQ prompt cliff (`#1869`):** keeps batched FITQ prompt processing active even when some experts spill to the drive tier instead of falling back to per-slot evaluation, lifting 2K–8K prompt speed by over `20×` on 16 GB VRAM + 32 GB RAM rigs while staying bit-exact with RAM-only layouts.

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Multi-card Intel Arc support (`#1855`):** adds host-synchronized multi-card hand-offs, per-card SYCL memory accounting, and multi-Arc setup support for DeepSeek-V4.1-Flash layer splits, with strict device-ordinal validation.
- **Opt-in `--repeatable` parity mode (`#1743`):** aligns cold solo, warm solo, and concurrent greedy outputs (including `reasoning_content`) by evaluating the final prompt token on the decode window, pinning expert placement, and keeping `expert-profile.bin` read-only without changing default behavior. Also fixes `MAYA_DS4_LAST_WINDOW` parsing and auto-enables it under `MAYA_DS4_LANE_PARITY=1`.

### Server, MCP, Benchmark & Apple Silicon Metal
- **Conversation slot pinning via `id_slot` (`#1863`):** requests can pass `id_slot` to target a specific conversation slot on engines that support slot pinning, returning a clear error on unsupported engines or out-of-range slot indices.
- **MCP & macOS / Metal improvements (`#1871`, `#1872`, `#1873`, `#1886`):** ensures the MCP tool loop finishes with a final answer when `max_rounds` is reached; reports chip, unified memory, macOS version, busy-GPU checks, and Metal drafting telemetry in `--bench`; adds Metal `IQ2_XXS`/`IQ2_S` matvec kernel optimizations and `metal-kernel-bench`.

### Contributors
Thank you to **Orly Andico** (`#1857`, `#1860`, `#1870`), **Victor C.** (`#1855`), **Mark Henderson** (`#1871`, `#1872`, `#1873`, `#1886`), **wmehanna** (`#1863`), and **QuanLam2006** (`#1885`), as well as **kennethx** (`#1869`), **Anbeeld** (`#1883`), **ppkrol** (`#1865`), and **DikiyLifter** / **hajekt2** (`#1743`) for the contributions, testing, and reports in this release!

## v1.2.30 - 2026-12-19

A major multi-engine release covering **Mistral 5 Nano** (full 1M-token context with dynamic KV cache and KV streaming, NVIDIA V100 and multi-GPU speedups, Intel Arc multi-card support, P2P startup verification, and ROCm 7.2 / concurrency fixes), **Qwen4-35B-A3B** (faster FITQ prompt processing, live Monitor VRAM map and speculation telemetry, and HIP/Volta fixes), **Inkling 2** (EXL3 pack support on NVIDIA, drafter shortlist, opt-in split tensor parallel, and Intel Arc fix), and **Hy4-Flash** (copy drafting with wide verify windows, drafter retention on long dense spans, and Intel Arc fix).

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)
- **Full 1M-token context with dynamic KV cache (`--kv auto`, new default):** starts in full 16-bit (`f16`) precision up to 512K tokens and automatically converts the K/V cache in-place to `q8` past 524,288 tokens while keeping sparse indexer keys in `f16`. At 1M context, this saves over `3–4 GiB` of KV memory per GPU (`29.1 GiB` peak GPU0 VRAM on 3× V100 TP=3, `11.7 GiB` GTT on AMD Gorgon Halo) while keeping 5/5 verbatim needle recall and exact MTP drafting across the full 1M context (`--kv f16` and `--kv q8` remain available).
- **KV cache streaming (`--kv-streaming auto` / `--kv-resident N`):** keeps a recent-positions ring in VRAM and the full history in pinned host RAM (reported as `kv_ram` in Monitor) so single-GPU setups keep more resident experts at 256K–1M contexts.
- **Major prompt and decode speedups across NVIDIA, AMD, and Intel:**
  - **NVIDIA Tesla V100 (`32K` `--bench --compare` vs `v1.2.29`, MTP on):** `3× V100 TP=3` Maya-L decode **`131.3 tok/s` (`+32.6%`)**, 2K prompt **`3,095 tok/s` (`+142.7%`)**, 8K prompt **`3,550 tok/s` (`+176.8%`)**; `2× V100 TP=2` Maya-L 2K prompt **`2,580 tok/s` (`+32.4%`)**, 8K prompt **`2,885 tok/s` (`+60.0%`)**, bit-exact; `1× V100` Maya-L decode **`49.6 tok/s` (`+13.7%`)**; `1× V100` Maya-S (`--reserve-gb 1.5`) decode **`78.8 tok/s` (`+14.5%`)**, 2K prompt **`1,554 tok/s` (`+31.1%`)**, 8K prompt **`1,808 tok/s` (`+67.5%`)**. On 2× V100 long context (`--kv q8`), cumulative prompt processing is `2.3×–3.9×` faster across 20K–250K tokens.
  - **AMD Radeon (`32K` `--bench --compare` vs `v1.2.29`, MTP on):** Mixed Halo + RX 7900 XTX Maya-L decode **`85.0 tok/s` (`+6.1%`)**; RX 7900 XTX Maya-M decode **`95.5 tok/s` (`+7.6%`)**, 2K **`1,728 tok/s` (`+6.3%`)**, 8K **`1,680 tok/s` (`+8.6%`)**; RX 7900 XTX Maya-S decode **`107.1 tok/s` (`+8.4%`)**, 2K **`2,061 tok/s` (`+15.1%`)**, 8K **`1,862 tok/s` (`+11.8%`)**; Gorgon Halo UMA Maya-L remains bit-exact.
  - **Intel Arc:** multi-card Linux setup and runtime support (`#1841`, `#1842`), plus native Intel SYCL and CPU IQ improvements.
- **Startup P2P verification and safe fallback (`#1852`):** checks peer-to-peer memory transfers and SM peer access at startup with timeout/poison protection and falls back automatically to host all-reduce when advertised P2P is unusable (for example on inactive-NVLink SXM2 or ACS/IOMMU systems), producing bit-exact outputs.
- **Correctness, repeatability, and build fixes:**
  - Fixed a synchronization race in grouped MoE dispatch (`#1858`) and a shared-memory race in sparse indexer top-k selection, plus calibrated prefill staging so repeated uncached 12K prompts are bit-exact.
  - Fixed ROCm 7.2 / clang 21 HIP build failures from `__shared__ alignas(...)` attribute ordering (`#1864`) and added a static compatibility guard.
  - Aligned Mistral 5 Nano engine attribution and Monitor licence display with the Qwen4 engine terms.

### Qwen4-35B-A3B (`maya-qwen4moe`)
- **Faster NVIDIA FITQ prompt processing (`#1718`):** accelerates CUDA FITQ prefill and shared-expert/GDN pipelines, with matching AMD HIP FITQ fixes so native kernel suites pass across CUDA (`17/17`), HIP (`11/11` on both Halo and XTX), and Intel SYCL (`10/10`).
- **Monitor telemetry and runtime improvements (`#1581`, `#1596`):** live GPU VRAM map, expert tier metrics, and speculation counters in Monitor (verified on NVIDIA, AMD, and Intel Arc), safer capture-event recycling, and opt-in CPU pool spin-wait (`MAYA_Q4_POOL_SPIN_US`, default off) and adaptive MTP draft length (`spec_adapt`, default off).
- **Intel multi-Arc setup support (`#1841`):** setup now supports running Qwen4 across multiple Intel Arc cards on Linux.

### Inkling 2 (`maya-ik2`)
- **NVIDIA EXL3 packs and drafter vocabulary shortlist (`#1537`):** adds EXL3 pack support for Inkling 2 Mini on NVIDIA GPUs and narrows drafter vocabulary overhead.
- **Multi-GPU split tensor parallel (`#1415`):** adds opt-in `IK2_SPLIT_TP=1` multi-GPU split mode (keeping default split unchanged) and reduces host RAM duplication (`IK2_SPLIT_PIN=0`), with empty-tier startup fixed.
- **Intel Arc SYCL fix:** resolved pre-existing compiler/runtime crashes in `ik2_kernels_test` on Intel Arc B580.

### Hy4-Flash (`maya-hy4`)
- **Copy drafting and wide verify windows (`#1280`):** drafts repeated spans from prompt/context history alongside MTP/DFly2 with verify windows up to 16 tokens, delivering `+50%–+67%` faster decode on repetitive and code-editing workloads (up to `126.5 tok/s` on Mixed Halo+XTX) with 23/23 bit-exact greedy parity.
- **Drafter retention on long dense spans (`#1105`):** keeps the drafter loaded beside the dense prompt span instead of dropping it early.
- **Intel Arc SYCL reduction fix:** fixed a subgroup reduction ordering mismatch on Intel Arc B580 (`hy4_experts_test` 45/45 shapes bit-exact, DeepSeek-V4.1-Flash SYCL verified bit-exact).

### Contributors
Thank you to **needmorevram** (`#1854`, `#1853`, `#1718`, `#1596`, `#1581`, `#1537`, `#1415`, `#1280`, `#1105`), **Victor C.** (`#1841`, `#1842`), **Orly Andico** (`#1858`), and **ppkrol** (reporting `#1864`) for the contributions, testing, and reports in this release!

## v1.2.29 - 2026-12-18

Interactive setup now lets you choose between **Mistral 5 Nano · Maya-L, Maya-M, and Maya-S** (and `--import-model` recognizes all three sizes), and the **Monitor** page now shows live VRAM hit rate, expert tier residency, and the per-GPU VRAM map for Mistral 5 Nano in single-GPU, mixed-GPU, pipeline, and tensor-parallel setups. Model outputs remain bit-exact against v1.2.28 across every backend, and all other models and engines are unchanged.

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) · Setup & Monitor
- **Interactive size picker and `--import-model` support:** running setup with `--model nemochonk` now offers **Maya-L** (`MXFP4`, lossless), **Maya-M** (`IQ3_S`, KL `0.0197`), and **Maya-S** (`IQ2_M`, KL `0.0444`), recommending the largest size that fits your PC's combined VRAM and RAM while keeping Maya-L as the default wherever it fits. Passing `--model nemochonk-maya-l` / `nemochonk-maya-m` / `nemochonk-maya-s` (or `--nemochonk-quant`) skips the prompt and selects that size directly; `--model-dir` infers the size from local GGUF filenames, and `--import-model` recognizes all three sizes and the vision file (#1849, thanks needmorevram).
- **Live Monitor expert tiers and per-GPU VRAM map:** the Mistral 5 Nano engine now reports live expert tier metrics (`vram_hit`, RAM/disk fetches, promotions, resident expert counts and GiB) in `STAT` lines and emits per-GPU VRAM breakdown lines at startup so the Monitor's "What fills the GPU" map fills cleanly across single-GPU, mixed-GPU (discrete lead + unified-memory helper), pipeline-parallel, and tensor-parallel setups (#1848, thanks needmorevram).

## v1.2.28 - 2026-12-18

Major speed-ups for **Mistral 5 Nano · Maya-M (`IQ3_S`, KL `0.0197`)** and **Maya-S (`IQ2_M`, KL `0.0444`)** across AMD, NVIDIA, and Intel Arc (bringing both up to or past Maya-L on most setups while keeping Maya-L bit-exact), full 16-bit (`f16`) KV cache by default at every context length, and live MTP drafting acceptance in the Monitor. All other models and engines are unchanged from v1.2.27.

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) · Maya-M and Maya-S speed-ups
- **Faster CPU and GPU IQ kernels across AMD, NVIDIA, and Intel Arc:** upgraded CPU IQ expert matvecs (`block_q8_K`, AVX-VNNI, AVX-512 VBMI+VNNI), grouped WMMA prefill and LDS decode kernels on AMD (HIP) and NVIDIA (CUDA), and native Xe2 XMX prefill + SG=16 decode kernels on Intel Arc (SYCL). Lossless Maya-L (`MXFP4`) outputs remain bit-exact against v1.2.27 on every platform.
- **Measured `v1.2.28` performance vs Maya-L (MTP on by default; plain in parentheses):**
  - **AMD Gorgon Halo + RX 7900 XTX mixed:** **Maya-M** `114.9 tok/s` (`79.3` plain), `3,592` 2K / `3,025` 8K prompt (`+14%` MTP decode over Maya-L); **Maya-S** `106.9 tok/s` (`78.3` plain), `3,511` 2K / `2,976` 8K prompt (`+6%` MTP decode over Maya-L).
  - **AMD RX 7900 XTX alone:** **Maya-M** `96.7 tok/s` (`57.5` plain), `2,266` 2K / `2,133` 8K prompt (`+15%` MTP decode and `+19%` 2K prompt over Maya-L); **Maya-S** `89.4 tok/s` (`57.5` plain), `2,389` 2K / `2,186` 8K prompt (`+6%` MTP decode and `+26%` 2K prompt over Maya-L).
  - **AMD Gorgon Halo (UMA):** **Maya-M** `46.2 tok/s` (`30.7` plain), `1,383` 2K / `1,288` 8K prompt (`+50%` MTP decode over Maya-L); **Maya-S** `45.7 tok/s` (`30.6` plain), `1,344` 2K / `1,259` 8K prompt (`+48%` MTP decode over Maya-L).
  - **NVIDIA 3× Tesla V100 (`TP=3`):** **Maya-M** `149.3 tok/s` (`106.7` plain), `1,521` 2K / `1,390` 8K prompt (`+6%` MTP decode and `+14%` 2K prompt over Maya-L); **Maya-S** `148.0 tok/s` (`109.4` plain), `1,505` 2K / `1,397` 8K prompt (`+5%` MTP decode and `+13%` 2K prompt over Maya-L).
  - **NVIDIA 2× Tesla V100 (`PP=2`):** **Maya-S** `93.8 tok/s` (`71.2` plain), `1,484` 2K / `1,308` 8K prompt; **Maya-M** `91.1 tok/s` (`69.6` plain), `1,497` 2K / `1,318` 8K prompt.
  - **NVIDIA 1× Tesla V100 offload:** **Maya-S** `66.8 tok/s` (`52.0` plain), `1,180` 2K / `1,037` 8K prompt (`+26%` plain decode and `+21%` 2K prompt over Maya-L); **Maya-M** `57.4 tok/s` (`46.3` plain), `825` 2K / `784` 8K prompt (`+12%` plain decode over Maya-L).
  - **Intel Arc B580 (12 GB + 64 GB RAM, WSL2 56 GiB):** **Maya-M** `27.3 tok/s` (`22.9` plain, up to `33.7 tok/s` sustained on long answers), `365` 2K / `311` 8K prompt. **Windows 11:** **Maya-M** `23.2 tok/s` MTP (`283` 8K prompt).

### KV cache default & Monitor
- **Full 16-bit (`f16`) KV cache at every context length:** Mistral 5 Nano now keeps its KV cache at full 16-bit precision at every context length (`q8` stays available with `--kv q8`). `f16` KV takes `2.81 GiB` at 256K and `11.25 GiB` at 1M; re-running setup on a previous `q8` config switches it back to `f16` with a short notice.
- **Live drafting acceptance in the Monitor:** Monitor now shows live drafting acceptance percentage during Mistral 5 Nano MTP answers (#1843, thanks josejavierlizano-wq).

## v1.2.27 - 2026-12-18

Enabled Intel Level Zero immediate command lists by default when starting Intel Arc (SYCL) engines on Linux and WSL2, and restored the Intel Arc (SYCL) build on Windows. Windows, NVIDIA (CUDA), AMD (HIP), and CPU runtime launches are unchanged.

### Intel Arc (Linux / WSL2) launcher update
- **Immediate command lists enabled out of the box on Linux / WSL2:** `maya.py` and `serve/server.py` now set `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` and `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1` automatically on Linux / WSL2 SYCL spawns unless already set in your shell environment or config.
- **Measured with the default launcher on Mistral 5 Nano · Maya-L (`60.0 GB`, Arc B580 12 GB + 64 GB host RAM, 56 GiB WSL2 memory, model on Linux ext4):** `28.1 tok/s` plain / `31.3 tok/s` with MTP and `392 tok/s` 2K prompt (requires raising the WSL2 memory limit in `%UserProfile%\.wslconfig`, e.g. `memory=56GB`, and storing the model on the Linux ext4 disk `~/maya-models`).

### Fixes
- **Fixed:** Intel Arc on Windows builds again (v1.2.26).

## v1.2.26 - 2026-12-18

Added **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) · Maya-S** (`IQ2_M`, `38.6 GB` single GGUF file with built-in MTP) to setup and the Models page (`--setup --model nemochonk-maya-s`), opt-in refusal ablation for Mistral 5 Nano (Maya-L, Maya-M, and Maya-S), major Linux / WSL2 Intel Arc speed-ups on Maya-L, and a fix for 3-GPU tensor-parallel startup on Maya-M. Maya-L stays the default where it fits; all other models are unchanged from v1.2.25.

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) · Maya-S
- **Compact single-file quant:** `38.6 GB` (`36.0 GiB`) in a single GGUF file (`IQ2_M` routed experts, `Q8_0` dense weights, inline MTP) at [peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF), sharing the same `3.34 GB` BF16 vision projector (`vision/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`) with Maya-L and Maya-M. Held-out KL divergence against Maya-L: **`0.0444`** (80 held-out sequences, 121K own tokens across 15 categories).
- **Which PCs it suits:** for PCs where Maya-L (`60.0 GB`) and Maya-M (`45.9 GB`) do not fit — about `38.6 GB` of weights (`48–56 GB` of VRAM + RAM in total recommended). Where Maya-L fits, it stays the default. On NVIDIA Tesla V100 (`1×`, `2× PP`, `3× TP`), Maya-S matches or edges out Maya-L in both decoding and 2K prompt reading; on AMD it answers faster with MTP on Gorgon Halo (`+43%`), Halo + RX 7900 XTX (`+4%`), and RX 7900 XTX (`+9%`).
- **Measured performance on Maya-S (`maya-nemochonk`):**
  - **NVIDIA (CUDA, built for Volta and newer `sm_70+`; tested on Tesla V100):** **3× V100 (`TP=3`)** `109.1 tok/s` plain / `144.4 tok/s` med (`156.9` peak) with MTP (`1,472 tok/s` 2K / `1,363 tok/s` 8K prompt); **2× V100 (`PP=2`)** `69.9 tok/s` plain / `90.8 tok/s` med (`95.5` peak) with MTP (`1,404 tok/s` 2K / `1,284 tok/s` 8K prompt); **1× V100 offload** (warm `.nc_eprof`) `45.0 tok/s` plain / `60.7 tok/s` med (`66.8` peak) with MTP (`1,053 tok/s` 2K / `913 tok/s` 8K prompt; cold `43.2 / 55.4`).
  - **AMD (HIP):** **Gorgon Halo + RX 7900 XTX mixed** `78.2 tok/s` plain / `105.6 tok/s` with MTP (`+4%` over Maya-L; `1,858 tok/s` 2K prompt); **Gorgon Halo (UMA)** `30.2 tok/s` plain / `44.3 tok/s` with MTP (`+35%` / `+43%` over Maya-L; `807 tok/s` 2K prompt); **RX 7900 XTX alone** `57.3 tok/s` plain / `91.4 tok/s` with MTP (`+9%` over Maya-L; `1,729 tok/s` cold / `1,432 tok/s` warm 2K prompt).
  - **Intel Arc (SYCL):** not measured on Maya-S in this release (SYCL IQ2/IQ3 kernels passed synthetic verification; Maya-L stays the default on Intel Arc where it fits).
- **Install:** `./setup.sh --model nemochonk-maya-s` (Windows: `START-MAYA.bat --model nemochonk-maya-s`), or install from the **Models** page in the browser.

### Refusal ablation (opt-in)
- **Refusal ablation for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, opt-in):** Maya's own direction file (layer 25, scale `1.75`, shared across Maya-L, Maya-M, and Maya-S) is in the model's repo; setup downloads it (pinned by commit and SHA-256) and the Models page shows its switch. It is off until you switch it on (the Models page, or a request's `"ablate"`), and with it off the answers are bit-identical to plain runs across NVIDIA, AMD, and Intel Arc. On our held-out test prompts, refused requests went from `100%` to `3.9%` with thinking off (`0%` false refusals on ordinary prompts on Maya-L and Maya-S, `1.0%` on Maya-M) and from `95.8%` to `4.2–12.5%` with thinking on (`0%` false refusals on ordinary prompts across all three sizes).

### Intel Arc (Linux / WSL2) speed-ups on Mistral 5 Nano (`maya-nemochonk`)
- **Much faster Linux / WSL2 performance on Maya-L** (`Arc B580` 12 GB + 64 GB host RAM).
- **Measured with the default launcher on Maya-L (`60.0 GB`) at 56 GiB WSL2 memory with the model on the Linux ext4 disk:** `24.9 tok/s` plain / `25.8 tok/s` with MTP and `252 tok/s` 2K prompt (up to `29.4` plain / `33.0` MTP / `394 tok/s` warm 2K with `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1`). Achieving the 56 GiB figures requires raising the WSL2 memory limit in `%UserProfile%\.wslconfig` (for example `memory=56GB` on a 64 GB PC) and storing the model on the Linux ext4 disk (`~/maya-models`, which setup already defaults to on WSL2).

### Fixes
- **Fixed:** Maya-M no longer fails to start on three GPUs in tensor-parallel mode (v1.2.25). Verified on 3× Tesla V100 (`TP=3`): Maya-M `106.1 tok/s` plain / `147.2 tok/s` MTP (`1,471 tok/s` 2K), Maya-S `109.1 tok/s` plain / `144.4 tok/s` MTP (`1,472 tok/s` 2K), and Maya-L bit-exact unchanged.

## v1.2.25 - 2026-12-18

Added **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) · Maya-M** (`IQ3_S` routed experts + `Q8_0` dense weights + built-in MTP) to setup and the Models page (`--setup --model nemochonk-maya-m`). Maya-L and all other models are unchanged from v1.2.24.

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) · Maya-M
- **Smaller quant, very close to Maya-L:** `45.9 GB` (`42.8 GiB`) across 2 GGUF shards (`IQ3_S` routed experts, `Q8_0` dense weights, inline MTP) at [peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF), sharing the same `3.34 GB` BF16 vision projector (`vision/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`) with Maya-L. Held-out KL divergence against Maya-L: **`0.0197`** (80 held-out sequences, 121K own tokens across 15 categories).
- **Which PCs it suits:** for PCs where Maya-L does not fit — about `46 GB` of weights instead of `60 GB` (`56–64 GB` of VRAM + RAM in total recommended). Where Maya-L fits, it stays the default. Maya-M answers faster on Gorgon Halo (`+37%` plain, `+44%` with MTP) and the same on Halo + XTX.
- **Measured performance on Maya-M (`maya-nemochonk`):**
  - **AMD (HIP):** **Gorgon Halo + RX 7900 XTX mixed** `78.3 tok/s` plain / `100.2 tok/s` with MTP (`1,311 tok/s` 2K prompt); **Gorgon Halo (UMA)** `30.6 tok/s` plain / `44.6 tok/s` with MTP (`+37%` / `+44%` over Maya-L; `624 tok/s` 2K prompt); **RX 7900 XTX alone** `54.1 tok/s` plain / `71.0 tok/s` with MTP (`1,430 tok/s` cold / `1,211 tok/s` warm 2K prompt).
  - **NVIDIA (CUDA, built for Volta and newer `sm_70+`):** tested on NVIDIA L4 (`sm_89`).
  - **Intel Arc (SYCL):** tested on Windows 11 (Arc B580).
- **Install:** `./setup.sh --model nemochonk-maya-m` (Windows: `START-MAYA.bat --model nemochonk-maya-m`), or install from the **Models** page in the browser.

### Fixes
- **Fixed:** Windows NVIDIA (CUDA) build of the Mistral engine on PCs with a non-UTF-8 system code page (#1832, thanks ajb3296).

## v1.2.24 - 2026-12-18

Major speed-ups for **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** across AMD, Intel Arc, and NVIDIA; adaptive MTP drafting with fast suffix prompt lookup; thinking-budget controls; **19 engine robustness fixes**; **16 setup, API, and dashboard user-path fixes**; and full IQ/K-quant runtime support ready for smaller Mistral 5 Nano quants coming in a follow-up release. Default answers for DeepSeek-V4.1-Flash and other existing models are unchanged from v1.2.23.

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) speed-ups
Measured on lossless **Maya-L** (`60.0 GB` MXFP4 + BF16 + inline MTP + `3.34 GB` vision):
- **AMD (HIP):**
  - **Gorgon Halo + RX 7900 XTX mixed:** `79.5` tok/s plain (`+34%` vs `59.3` in v1.2.23) / `101.2` med (`136.8` peak) with MTP (`+20%` med / `+38%` peak vs `84.0` / `99.3`), `3,672` tok/s 2K prompt (`+27%` vs `2,887`), `3,233` tok/s 8K prompt. Driven by coherent flag synchronization, dual-stream HIP graph capture, parallel MTP expert splitting, graphed MTP helper, 2-token HIP WMMA MQA, and fused BF16 norms/FFN.
  - **Gorgon Halo (unified memory):** `22.4` tok/s plain (`+8%` vs `20.7`) / `30.9` med (`37.9` peak) with MTP, `1,449` tok/s 2K prompt (`+55%` vs `934`), `1,400` tok/s 8K prompt. Driven by swizzled RDNA3.5 BF16 WMMA, upgraded chunk-parallel WY Gated-Delta-Product prefill, 2-token HIP WMMA MQA, and fused BF16 decode/norm kernels.
  - **RX 7900 XTX alone (24 GB VRAM + RAM offload):** `57.2` tok/s plain (`+45%` vs `39.6`) / `84.1` med (`101.3` peak) with MTP (`+58%` vs `53.2` / `63.9`), `1,899` tok/s 2K prompt (`+45%` vs `1,309`), `1,816` tok/s 8K prompt. Driven by overlapped CPU+GPU RAM-resident MoE with L3/CCD-aware worker placement, startup `.nc_eprof` hot-expert preloading (`tools/nemochonk/refresh_nc_profile.py`), and fused BF16 decode kernels.
- **Intel Arc (SYCL) and WSL2 setup:**
  - **Arc B580 12 GB (64 GB RAM), Windows 11:** `28.6` tok/s warm plain (up to `33.1`; `~3.4×` vs `8.5` in v1.2.23) / `31.6` med (`39.7–43.1` peak) with MTP (`2.6–3.3×` vs `12.3` / `13.1`), `310` tok/s 2K prompt / `309` tok/s 8K prompt (`345` warm). Driven by native Xe2 SG=16 BF16 & MXFP4 decode kernels, native Xe2 XMX dense/MoE prefill (when oneMKL is absent), hybrid CPU+GPU RAM-resident MoE, startup `.nc_eprof` hot-expert preloading, and Win32 virtual-memory prefetching.
  - **Arc B580 12 GB, Linux / WSL2:** `5.2` med (`6.3` warm) tok/s plain / `10.8` med (`12.4` peak, up to `18.2` with `.nc_eprof`) with MTP (`~4.9×` vs `2.2` / `2.6` in v1.2.23, even when reading from `/mnt/c` 9p in a 31 GiB VM), via direct OS-cached `mmap` Tier-2 CPU MoE reads and persistent staging pools. Setup now defaults WSL2 installs to native Linux ext4 (`~/maya-models`), offers to copy existing Windows model files across, and prints `.wslconfig` memory guidance without modifying your file.
- **NVIDIA (CUDA, built for Volta and newer `sm_70+`; tested on Tesla V100 1, 2, or 3 cards):**
  - Ported `maya-ds4` CUDA speed-ups (PDL, VMM peer all-reduce, pipelined FP16 host all-reduce, uneven TP shares, `ldcs`/2-row BF16/`sm_80` MMA, and P2P pipeline graphs) plus opt-in exact 3-term Ozaki-2 tensor-core GDP WY prefill (`MAYA_NC_GDP_WY=ozaki`).
  - Measured on Maya-L: **3× V100 (`TP=3`)** `108.2` tok/s plain (`+24%` vs `87.4` in v1.2.23) / `140.3` med (`148.8` peak) with MTP (`+17%` med vs `120.0`), `1,329` tok/s 2K prompt (`+15%` vs `1,154`), `1,347` tok/s 8K prompt (`134.6` / `139.1` tok/s MTP on vision); **2× V100 (`PP=2`)** `64.7` plain / `91.2` med (`122.3` peak) with MTP (`+9%` peak vs `112.1`), `1,521` tok/s 2K prompt (`+18%` vs `1,292`), `1,398` tok/s 8K prompt; **1× V100 offload** (`CPU MoE` on, measured under a 12-thread single-socket thermal cap) `41.4` tok/s warm plain with `.nc_eprof` (`28.4` cold / `31.6` med / `43.7` peak MTP), `978` tok/s 2K prompt (`+6.5%` vs `918`), `898` tok/s 8K prompt.
- **Adaptive MTP drafting and suffix prompt lookup (`maya-nemochonk`):** cost-aware draft depth with automatic widening/trimming, fused full-accept catchup, and fast suffix prompt lookup for repeated code and document spans. Greedy answers remain bit-exact with drafting off on the same machine and expert placement (`MTP on == off`).
- **IQ/K-quant runtime ready (`maya-nemochonk`):** added CUDA, HIP, SYCL, and AVX2+FMA CPU kernels for all 10 IQ/K expert types plus packed `Q8_0` dense weights and `Q6_K` embeddings, preparing the engine for smaller Mistral 5 Nano quants (Maya-M / Maya-S) in a follow-up release. Their setup and Models-page entries stay hidden until those quant files are published.

### Fixes and improvements
- **Thinking budget and answer reserve for Mistral 5 Nano:** added `thinking_budget` / `reasoning_budget`, `answer_reserve`, and Anthropic `thinking.budget_tokens` support so long thinking passes stop in time to leave room for the final answer. Also fixed disabled thinking (`enable_thinking=false`, `reasoning_effort="none"`, Anthropic `thinking.type="disabled"`) so answers are no longer trapped inside `reasoning_content`.
- **16 user-path fixes across setup, APIs, Models page, Monitor, and Settings:**
  - Added `--backend cpu` and `-DMAYA_NEMOCHONK_ONLY=ON` standalone CPU build support (compiles only the 17 `maya-nemochonk` source files).
  - Fixed NVIDIA cards with `<23 GB` VRAM being wrongly checked against GLM-5.3-Flash memory rules during Mistral 5 Nano setup; fixed AMD HIP vision enablement and Intel `--gpus` preservation during setup.
  - Raised Mistral 5 Nano context limits in the server API and UI up to 1 M tokens; fixed Models-page settings saves, partial `mmproj` download resume with SHA-256 verification, and `[TOOL_CALLS]` malformed-JSON recovery; added Mistral 5 Nano entries to the Monitor and Settings UI.
- **19 engine robustness and safety fixes (`maya-nemochonk`, `serve/nemochonk_vision.py`):**
  - Hardened GGUF, `mmproj`, model `hparams`, and `.ncslots` state parsers against truncated headers and integer overflows; closed POSIX file descriptors right after `mmap` on multi-shard models so `ulimit -n` is not exhausted.
  - Added 64 MP / 16,384 px decompression-bomb guards before decoding images and 256 MiB caps on MMI1 payloads and the vision cache, plus 32-bit index overflow and sync checks in GPU vision kernels.
  - Fixed GPU sequence/staging OOM leaks, unchecked cuBLAS status returns, `serve_session` unwind aborts, `--parallel` OOM isolation, picture KV cache keys (`GENI` vs `GEN`), and `DirectFile` `STATX_DIOALIGN` / `O_CLOEXEC` handling.

## v1.2.23 - 2026-12-18

**Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** support on its own native engine (`maya-nemochonk`) with text, pictures, and built-in MTP drafting across NVIDIA, AMD, and Intel; **DeepSeek-V4.1-Flash-1214 Maya-M** in setup and the Models page; and fixes and improvements for **DeepSeek-V4.1-Flash**, **Intel Arc**, and the **Monitor**. Default answers for existing models across all backends are unchanged from v1.2.22.

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)
- **New model and engine (`maya-nemochonk`, base engine and CUDA speed-ups by @needmorevram).** Runs
  [Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  — a 95 B parameter (7 B active) hybrid Gated-Delta-Product / sparse-attention MoE model (512 experts, top-10, up to
  1 M context) with built-in MTP speculative drafting, text and pictures.
- **Lossless Maya-L files and BF16 vision tower:** two GGUF shards (`60.0 GB` total, MXFP4 routed experts + BF16 dense
  weights + inline MTP, byte-identical to Mistral's original weights) plus the `3.34 GB` BF16 Pixtral vision projector
  (`vision/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`, loaded on demand with zero persistent VRAM between
  pictures) at
  [peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF),
  installed with `--setup --model nemochonk-maya-l`.
- **Hardware support and measured performance across NVIDIA, AMD, and Intel:**
  - **NVIDIA (CUDA):** built for Volta and newer (`sm_70+`); tested on Tesla V100 (1, 2, or 3 cards), and by
    @needmorevram on RTX 3090 + RTX 5060 Ti. Includes weighted uneven tensor-parallel sharding (`TP=3` on three GPUs),
    `P2P-f16` Reduce-Scatter / All-Gather all-reduce, packed Q8_0 and fused kernels, CUDA graphs, MTP drafting, faster
    attention lookups while writing (batched DSA indexer and Split-K FlashDecoding, by @needmorevram), much faster
    prompt reading on NVIDIA (tensor-core MoE / indexer and pooled workspace, by @needmorevram), chunk-parallel WY
    Gated-Delta-Product prefill, and 3-tier VRAM/RAM/SSD expert offload with O_DIRECT/LRU caching and hybrid CPU+GPU
    in-place computation of experts kept in system RAM on platforms where it tested faster (by @needmorevram). Measured
    on Maya-L: **3× V100 (`TP=3`)** `87.4` tok/s plain / `120.0` med (`155.4` peak) with MTP (`1,154` tok/s 2K prompt);
    **2× V100 (`TP=2`)** `79.4` / `105.3` med (`135.8` peak; `1,617` tok/s 2K); **2× V100 (`PP=2`)** `62.9` / `89.9`
    med (`112.1` peak; `1,292` tok/s 2K); **3× V100 (`PP=3`)** `61.4` (`1,284` tok/s 2K); **1× V100 offload** `44.5` /
    `62.5` med (`77.5` peak; `918` tok/s 2K).
  - **AMD (HIP):** tested on Ryzen AI Max unified-memory APUs (Gorgon Halo, direct-reading weights in unified memory
    with zero double counting, RDNA3.5 BF16 WMMA and chunk-parallel WY GDP prefill), mixed APU + discrete Radeon
    setups (discrete GPU lead with shortcut-overlapped APU expert helper, HIP MQA FlashAttention, and grouped WMMA
    MXFP4 MoE, tested on Gorgon Halo + RX 7900 XTX), and standalone discrete Radeon cards (tested on RX 7900 XTX with
    async SDMA staging, hybrid CPU+GPU RAM-resident expert compute, parallel O_DIRECT SSD offload, and dynamic
    hot-expert VRAM caching). Measured on Maya-L: **Gorgon Halo** `20.7` tok/s plain / `31.8` med (`38.3` peak) with
    MTP (`934` tok/s 2K prompt); **Halo + RX 7900 XTX mixed** `59.3` / `84.0` med (`99.3` peak; `2,887` tok/s 2K);
    **RX 7900 XTX alone** `39.6` / `53.2` med (`63.9` peak; `1,309` tok/s 2K).
  - **Intel Arc (SYCL):** tested on Intel Arc B580 12 GB (64 GB RAM) under Windows 11 and Linux / WSL2 with oneMKL
    XMX prefill, chunk-parallel WY GDP prefill, 3-tier VRAM/RAM/SSD offload, dynamic hot-expert caching, vision, and
    MTP drafting. Measured on Maya-L: **Arc B580 Windows 11** `8.5` tok/s warm plain / `12.3` med (`13.1` peak) with
    MTP (`84.4` tok/s cold first-touch 2K prompt; up to `283–412` tok/s warm OS cache); **Arc B580 WSL2** (31 GiB VM
    RAM reading model over `/mnt/c` 9p) `1.8–2.2` tok/s plain / `2.2` med (`2.6` peak) with MTP (`47.0` tok/s 2K
    prompt; most of the WSL2 gap comes from reading the model from the Windows drive over `/mnt/c` and from WSL2's
    default memory limit, so a copy on the Linux disk and a larger WSL2 memory limit help).
- **Thinking length note:** Mistral 5 Nano thinks at length on hard tasks (a coding answer can take 5,000–6,000 tokens
  at the default level): leave `max_tokens` unset or at `8,192` or more, or pick a lower thinking level.

### Fixes and improvements
- **Added DeepSeek-V4.1-Flash-1214 Maya-M to setup and the Models page** (`--model deepseek-1214-maya-m`). Six-file
  IQ3_XXS split (about 172 GB of weights in memory plus the shared 161 GB Q6_K n-gram tables on the SSD, 2-bit DSpark
  drafter, and BF16 vision tower — about 0.086 KL, closest to full precision of the three), automatically reusing
  existing 1214 n-gram tables via hard links on NVIDIA and AMD.
- **Fixed: Monitor memory reporting on unified-memory APUs (`maya-ds4`).** On unified-memory systems (such as AMD Strix
  Halo and Gorgon Halo), the expert read-ahead budget is now re-clamped after GPU memory allocation so `VRAM + RAM`
  cannot exceed physical memory, expert sizes are reported in GiB to match the rest of the dashboard, Linux tracks live
  OS page-cache residency (`mincore`), and the Monitor automatically labels unified GPU memory, BIOS carve-outs,
  evictable file cache, and mixed APU + discrete GPU setups.
- **DeepSeek-V4.1-Flash-1214 Maya-S on Intel Arc (experimental).** Setup and `--model deepseek-1214-maya-s` now support
  Maya-S on discrete Intel Arc GPUs alongside Maya-XS, and automatically reuse Maya-XS's verified 161 GB Q6_K n-gram
  tables via hard links when both are installed.
- **Fixed: uneven GGUF tensor-parallel splits now catch unaligned expert slices at start-up** (#1815, reported by
  @Ekgardt-E). Under `MAYA_DS4_TP_GGUF_UNEVEN=1` or `DS4_TP_SHARES`, `maya-ds4` now enforces the 64-column expert kernel
  tile alignment (`BN = 64`) during load — falling back to the widest working `--tp` with a clear warning (or failing at
  start with `MAYA_DS4_TP_ERROR=1` / invalid `DS4_TP_SHARES`) instead of failing every request — and reports
  `"gguf win_experts failed"` rather than `"exl3 win_experts failed"` on the GGUF path.
- **Fixed: hand-made DeepSeek GGUF packs no longer show as EXL3** (#1813, reported by @harment). When
  `installer.ds4_quant` is missing from a DeepSeek config, `tools/maya_quants.py` now reads the real pack metadata
  (`ds4.txt`) and paths instead of defaulting to `"exl3"` and parsing a `bpw` figure from the folder name.
- **Fixed: CUDA `sm_60` (Tesla P100 / Quadro GP100) builds of `maya-ds4` GGUF and IQ kernels** (#1818 by @Mitsuru-F07).
  Included the existing `sm_60` `__dp4a` fallback header in `ds4_gguf.cu` and `ds4_iq.cu`; `sm_61` and newer GPUs, AMD
  HIP, and Intel SYCL are completely unchanged.
- **Fixed: `MAYA_ABLATE_CAPTURE` no longer deadlocks under `--tp 2` on `maya-ds4`** (#1760, reported by @olobarius).
  The cross-stream capture hook now syncs outside the process-wide mutex and writes only from the lead TP member,
  keeping tensor-parallel captures deadlock-free with identical outputs.
- **Fixed: multi-GPU CUDA graph capture failure handling and diagnostics (`MAYA_DS4_GRAPHS=1`)** (#1728, reported by
  @tanutanu56). `maya-ds4` now logs per-member `cudaStreamBeginCapture`/`cudaStreamEndCapture` codes and handles,
  unwinds any secondary stream left capturing, clears sticky errors, disarms graphs cleanly, and finishes the request
  eagerly instead of leaking errors into subsequent calls.
- **DeepSeek-V4.1-Flash-1214 3-bit unsloth GGUFs** (`UD-IQ3_XXS`, `UD-IQ3_S`, `UD-Q3_K_XL`) are no longer listed in the
  setup picker or the Models page; they still work when added by name or by hand, and existing installs keep working.

### Opt-ins
- **Native FITQ 1.0 support for DeepSeek-V4.1-Flash (`maya-ds4`)** (#1804 by @needmorevram). Adds opt-in FITQ 1.0
  weight packing (`tools/ds4/pack_fitq.py`), AVX-512/AVX2/scalar CPU kernels, and NVIDIA CUDA (`sm_80+` / `sm_70`
  fallback) kernels for FITQ-packed DeepSeek models. Default non-FITQ DeepSeek models and AMD HIP / Intel SYCL builds
  are unchanged.
- **Concurrency drafting gate for DeepSeek: `MAYA_DS4_DRAFT_MAX=<n>`** (#1816, #1817 by @hajekt2; default `0`, unchanged
  behavior). Under `--parallel`, when more than `n` conversations want a draft in the same step, the engine drops drafts
  for that round and runs one token per conversation — allowing hosts that benefit from drafting at 1–2 conversations
  to avoid multi-pass drafting overhead at 4–8 parallel conversations.

### Contributors
Thanks to @needmorevram (`maya-nemochonk`, #1804), @Ekgardt-E (#1815), @hajekt2 (#1816, #1817), @harment (#1813), @Mitsuru-F07 (#1818), @olobarius (#1760) and @tanutanu56 (#1728).

## v1.2.22 - 2026-12-17

Fixes and reliability release for **DeepSeek-V4.1-Flash**, the **server**, and **Qwen4-35B-A3B**: AMD start-up no
longer stops when a default speed-up's self-check differs on another compiler, stronger default agent loop protection
for repeated multi-tool calls, third-party 1214 EXL3 pack fixes, two-GPU helper and integrated-GPU guards, Windows AMD
build fixes, start-time `--drafting` overrides, Pascal `MAYA_Q4_GPU_DECMM=0`, graceful engine shutdown, cleaner
DeepSeek model pickers, and two community opt-ins. Default answers across all backends are unchanged from v1.2.21.

### Fixes and improvements
- **AMD start-up no longer stops when a default speed-up's self-check differs** (#1803, reported by @Cass67). When a
  newer ROCm/LLVM build produces a different result on a backend-default start-up self-check, `maya-ds4` now turns
  that speed-up off with one clear warning and continues on the exact reference path with identical answers. Explicitly
  enabling a speed-up (for example `MAYA_DS4_HC_MSN=1`) still stops on a mismatch.
- **Improved agent loop guard for repeated multi-tool batches, on by default** (#1777 reported by @0xcrstn; #1794 by
  @DailyDisco). Catches stuck calls inside repeating multi-tool turns even when another call in the same batch keeps
  changing, warns first, and blocks only the stuck calls while leaving working calls available.
- **Fixed: malformed or namespaced tool names no longer crash the request handler** (#1749 by @yeze). Invalid tool
  entries or unsupported tool names now return a clean HTTP 400 error instead of dropping the connection.
- **Fixed: third-party DeepSeek-V4.1-Flash-1214 EXL3 packs** (#1741 by @DoktorMincs, #1759 by @olobarius). Packing now
  drops unused official FP8 Engram weights when a third-party quant provides its own, and accepts third-party drafter
  bit-width layouts during pack checks.
- **Fixed: two-GPU helper mode failing on a VRAM-reserve restart** (#1802 by @ShockWaveFlash). Restarting a two-GPU
  helper setup after a reserve shortfall now clears stale per-run helper settings so both engines start cleanly.
- **Fixed: integrated-GPU direct-read guard with `DS4_LAND=1`** (#1752, reported by @ZeyuanLuo). Direct-reading
  integrated GPUs now refuse landing-slot placement and conflicting pinned-store modes so weights in VRAM stay intact.
- **Fixed: Windows AMD (HIP) test builds failing to link** (#1782, reported by @noctrex). Fixed `__cpu_model` link
  errors under MSVC-targeted Windows Clang builds in DeepSeek and Hy4 tests.
- **Fixed: `--drafting` now applies on start without re-running `--setup`.** Passing `--drafting` with an existing
  saved config updates that config directly (or prints a plain warning on backends where the chosen mode is not
  available).
- **Fixed: `MAYA_Q4_GPU_DECMM=0` now also covers Pascal integer decode paths in Qwen4** (#1756, reported by
  @ptobiasdiaz). Default paths on Volta and newer GPUs are unchanged.
- **Fixed: graceful engine shutdown restored** (#1751 by @yeze). Separated request cancellation from engine shutdown so
  stopping or reloading an engine runs its full shutdown path.
- **DeepSeek-V4.1-Flash-1017 third-party GGUFs** (unsloth's 1017 GGUFs and orcarouter's abliterated Mix-128G / Mix-256G)
  are no longer listed in the setup picker or the Models page; they still work when added by name or by hand, and
  existing installs keep working.
- **DeepSeek-V4.1-Flash-1214 low-bit unsloth GGUFs** (`UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ2_XXS`, `UD-Q2_K_XL`) are no longer
  listed in the setup picker or the Models page; they still work when added by name or by hand, and existing installs
  keep working.
- **CI:** skipped a CUDA-only Qwen4 test file in the HIP compatibility check.

### Opt-ins
- **Cleaner CPU-lane IQ activation handling** (#1769 by @oscarlius). Avoids duplicate activation quantization when
  `MAYA_DS4_LANE_PAR_QUANT=1` is enabled, including alongside `MAYA_DS4_LANE_XQ=1`.
- **AVX2 shuffle path for half-integer EXL3 CPU bitrates** (#1799 by @gopinath87607). Extends `MAYA_EXL3_AVX2_SHUF=1`
  to 1.5, 2.5 and 3.5 bpw EXL3 CPU weights with bit-exact results.

### Contributors
Thanks to @0xcrstn (#1777), @Cass67 (#1803), @DailyDisco (#1794), @DoktorMincs (#1741), @gopinath87607 (#1799),
@noctrex (#1782), @olobarius (#1759), @oscarlius (#1769), @ptobiasdiaz (#1756), @ShockWaveFlash (#1802), @yeze (#1749,
#1751) and @ZeyuanLuo (#1752).

## v1.2.21 - 2026-12-16

AMD speed release for **DeepSeek-V4.1-Flash**: faster prompt reading and writing by default on AMD RDNA 3 GPUs with
identical answers, a faster helper mode for an AMD Gorgon Halo with a discrete AMD card, and an opt-in fast prompt
mode. NVIDIA, Intel and CPU setups are unchanged.

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Faster by default on AMD RDNA 3 (HIP), with identical answers.** On the AMD Gorgon Halo's built-in GPU,
  DeepSeek-V4.1-Flash-1214 Maya-XS now reads prompts at **384 / 621 tokens/s** (2K / 8K; 304 / 519 in v1.2.20,
  +26% / +20%) and writes at **40.1 tokens/s** (39.1 in v1.2.20), with the same greedy answers as v1.2.20. The engine
  adapts to each GPU and its free memory, and every new default can be switched off on its own.
- **Opt-in fast prompt mode on AMD RDNA 3: `DS4_PROMPT_FAST=1`.** On the Gorgon Halo it reads prompts at
  **502 tokens/s at 2K and 847 tokens/s at 8K** (+65% / +63% over v1.2.20), with the same answer quality on our
  50-text check.
- **Faster helper mode for an AMD Gorgon Halo with a discrete AMD card** (`DS4_HELPER`). With an RX 7900 XTX helping the
  Gorgon Halo, prompts are read at **602 tokens/s at 2K and 1,093 tokens/s at 8K** (+45% / +60% over v1.2.20). The
  helper's memory is now sized automatically (`DS4_HELPER_GB=auto`).
- **New, opt-in on Linux: `--setup --ds4-calibrate-layout`** compares the single-GPU, split and helper layouts on a PC
  with an AMD APU and discrete AMD cards, and keeps the fastest one it confirms.
- Setup now also finds ROCm's rocBLAS and hipBLASLt libraries when ROCm ships them in nested folders.

## v1.2.20 - 2026-12-16

Hotfix for **DeepSeek-V4.1-Flash** and **Qwen4-35B-A3B**: concurrent conversations on NVIDIA, Windows multi-GPU
out-of-memory on copied experts, Windows CPU-lane worker contention, literal image tags in messages, mixed EXL3 packs,
DeepSeek-V4.1-Flash-1214 Maya-S in setup, the Maya-XS download pin, Qwen4 FITQ on Pascal GPUs, and the Qwen4
UD-Q5_K_XL checksum.

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Added DeepSeek-V4.1-Flash-1214 Maya-S to setup and the Models page** (`--model deepseek-1214-maya-s`). Six-file
  split with ~149 GB of weights to place in memory (plus the 161 GB Q6_K n-gram tables read from the SSD), sharing the
  2-bit DSpark drafter and BF16 vision tower with Maya-XS. Setup suggests Maya-S on PCs with enough memory and Maya-XS
  on smaller ones.
- **Fix for wrong answers when running several conversations at once on NVIDIA** (#1743, reported with a reproducer by
  @hajekt2; awaiting the reporter's confirmation). With `--parallel` above 1 and long prompts, concurrent
  conversations could interfere with one another during generation. Each launch now keeps its own per-conversation
  inputs, leaving single-conversation answers unchanged.
- **Fixed: out-of-memory errors on the first prompt and long load times on Windows PCs with multiple NVIDIA GPUs**
  (#918 reported by @paull325; #1774 reported by @DAIKICHI-PSC and @jakromm). Pinning copied CPU-lane experts in RAM is
  now off by default on Windows when using more than one NVIDIA GPU, avoiding Windows's per-process pinning cap; set
  `DS4_COPY_PIN=1` to force it on. Linux, single-GPU Windows, AMD and Intel setups are unchanged.
- **Fixed: Windows CPU-lane worker contention when checking `DS4_IQ_AVX2`** (#1525, found with @Zonnery's
  measurements). The CPU lane now reads `DS4_IQ_AVX2` once at startup instead of on every work chunk across worker
  threads, avoiding Windows's process-wide environment lock during decode.
- **Fixed: third-party EXL3 packs that keep some attention weights in FP16 or BF16** (#1740 by @DoktorMincs, #1766 by
  @gopinath87607, confirmed in #1771 by @yv84). Mixed-format batches now dispatch EXL3 and dense matrices separately,
  while uniform EXL3 and GGUF packs take the same path as before.
- **Updated the DeepSeek-V4.1-Flash-1214 Maya-XS download pin** for fresh installs. Existing verified local copies
  continue to work without re-downloading.

### Qwen4-35B-A3B (`maya-qwen4moe`)
- **Fixed: garbled FITQ answers on NVIDIA Pascal GPUs (such as P104-100 / GTX 10-series) when drafting is enabled**
  (#1756, reported by @ptobiasdiaz; cause confirmed and patch tested by @NotebookKiller). Multi-token projection
  kernels that require compute capability 7.0 or newer are now skipped below 7.0, falling back to the compatible
  multi-token kernel. Volta and newer GPUs are unchanged.
- **Fixed: fresh installs of `UD-Q5_K_XL` failing their checksum since v1.2.12.** Setup now accepts both published
  SHA-256 hashes of part 1 (the pinned revision and the repository's current copy), so new downloads and existing
  installs both verify.

### Server
- **Fixed: a literal `<｜deepseek_image｜>` tag in text no longer returns HTTP 400 on DeepSeek-V4.1-Flash-1214**
  (#1770, reported by @DikiyLifter). Literal placeholder text in user, assistant, reasoning or tool messages is kept as
  ordinary characters, while real image inputs continue to work as before.

## v1.2.19 - 2026-12-15

Hotfix for **GLM-5.3-Flash on Windows PCs with several NVIDIA cards**.

### GLM-5.3-Flash (`maya`)
- **Fixed: GLM-5.3-Flash answers at full speed again on Windows with several NVIDIA cards** (#1696, traced to its
  cause by @anyezhixie, confirmed by @Coldcelestial and @checkpoint51677). On Windows the engine checks whether the
  cards are done without pausing between checks, as up to v1.2.13; on every system a wait now ends as soon as the cards
  are done.

## v1.2.18 - 2026-12-15

Hotfix for **DeepSeek-V4.1-Flash on AMD Ryzen AI Max (Strix Halo / Gorgon Halo) under Linux** when the BIOS sets a
large amount of memory aside for the graphics.

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Fixed: fewer experts in graphics memory after updating to v1.2.17.** On a Ryzen AI Max PC whose BIOS gives the
  graphics a large dedicated share (for example 96 GB), v1.2.17 counted that memory as if it came out of the PC's
  remaining RAM and placed far fewer experts in it, reading more of them from the SSD instead. The
  engine now reads how much memory is dedicated to the graphics and limits only the shared part, so these PCs place
  their experts as in v1.2.16 again. PCs where the graphics share the system RAM keep v1.2.17's safer loading.
  Workaround for v1.2.17: `MAYA_DS4_UMA_CAP=0` in the config's environment.

## v1.2.17 - 2026-12-15

**DeepSeek-V4.1-Flash-1214** on Maya: DeepSeek's new checkpoint with Maya's own **Maya-XS** GGUF and all nine of
unsloth's 1214 GGUFs, under its own name in the setup and on the Models page; DeepSeek on **Intel Arc** (experimental);
faster prompt reading for DeepSeek on NVIDIA, a safer default on AMD Ryzen AI Max PCs with a Radeon card, and fixes
from the community.

### DeepSeek-V4.1-Flash-1214 (`maya-ds4`)
- **New model: DeepSeek-V4.1-Flash-1214** (748 B, MIT, up to 1M context, reads pictures). Its own entry in the setup's
  model list and on the Models page (`./setup.sh --model deepseek-1214`, or `deepseek-1214-maya-xs` for Maya-XS
  directly). Existing DeepSeek-V4.1-Flash-1017 installs and configs are not changed.
- **Maya-XS** ([peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)):
  first in the list and recommended on every PC; about 121 GB in memory for the model, its DSpark drafter and the
  vision tower, with the n-gram tables read from the SSD (about 283 GB to download). Its default sampling is the
  page's Balanced preset (temperature 0.6, top-p 0.95, top-k 20); a request's own values always win.
- **unsloth's nine 1214 GGUFs** listed below Maya-XS, smallest first (UD-IQ1_S to UD-Q8_K_XL; also by name, e.g.
  `--model deepseek-1214-ud-iq1_m`). For each, only the model files come from unsloth's repo: the n-gram tables (one
  161 GB copy shared by all), the DSpark drafter and the vision tower come from Maya's. Not offered on Intel GPUs yet.
- **Refusal ablation for DeepSeek-V4.1-Flash-1214 Maya-XS:** Maya's own direction file is in the model's repo; the
  setup downloads it and the Models page shows its switch. It is off until you switch it on (the Models page, or a
  request's `"ablate"`), and with it off the answers are the same as before. On our held-out test prompts (thinking
  off) the share of refused requests went from 98% to 2%, with no refusals of ordinary requests with it on or off.
- **The 1214 prompt format:** parallel tool calls, a reasoning effort as a number (1-100) or a word, and system
  messages in the middle of a conversation, exactly as DeepSeek's own encoder writes them.
- Measured on three Tesla V100s (`./maya.sh --bench`, Maya-XS, DSpark drafting on): prompt reading 475 tokens/s (2K)
  and 842 tokens/s (8K), answers 58.3 tokens/s.

### DeepSeek-V4.1-Flash (`maya-ds4`) on Intel Arc (experimental, Windows and WSL2)
- **DeepSeek runs on discrete Intel Arc cards** (A- and B-series), under Windows and under Linux through WSL2, with the
  1214 Maya-XS GGUF and its n-gram tables: text, pictures, tool calls and thinking, one conversation at a time
  (`./maya.sh --backend intel --model deepseek-1214-maya-xs`; Windows: `START-MAYA.bat` with the same options). The
  experts that do not fit in the card's VRAM and the PC's RAM are read from the SSD, so it starts with 64 GB of RAM.
- Tested on one Arc B580 12 GB with Maya-XS of 1214: the same greedy answers token for token under Windows 11 and
  WSL2. Under WSL2 Intel's GPU runtime 26.x is needed (the setup says how to install it); under Windows the driver
  prepares the engine's GPU programs once, during the first answer (10-15 minutes on a B580; the setup says so).
- Not yet on Intel: more than one GPU, and EXL3 quants. Integrated Intel graphics are refused with a message.

### DeepSeek engine (`maya-ds4`, every DeepSeek checkpoint)
- **Faster prompt reading on NVIDIA:** on three V100s DeepSeek reads prompts 11% faster at 2K tokens and 6% faster at
  8K than v1.2.16 (`./maya.sh --bench --compare`).
- **AMD Ryzen AI Max (Halo) beside a Radeon card:** the setup now recommends the processor's own GPU alone for
  DeepSeek (the split with the discrete card could run out of memory while loading), and the engine keeps the memory
  such a GPU shares with the PC in mind while it loads. The split stays selectable.
- **AMD:** a restarted engine waits until the old one has ended and its memory is back, and an engine that was
  restarting when the server stopped no longer outlives it.
- **CUDA graphs stay on** with `MAYA_DS4_GRAPHS=1` (#1720 by @meteorite6; part of #1728).
- **Windows:** an opt-in read queue for the experts (`DS4_IO_IOCP=1`), and small uploads that no longer wait behind
  big copies (#1717 by @meteorite6).
- **RAM store (`--ssd-cache`)** holds more experts of a mixed-format GGUF in the same RAM, and an opt-in mode lets the
  GPU read the store directly (`DS4_STORE_PIN=1`) (#1716 by @meteorite6).
- **IQ1_S experts on the CPU** take a shorter AVX-512 VNNI path with the same results, bit for bit (#1719 by
  @meteorite6).
- **Prompt lookup drafting** starts with a small table and grows it only for long conversations (#1715 by @meteorite6).
- **Packing your own 1214 EXL3 quant** (`tools/ds4/pack.py`) works with `fp8_dense.py`'s dense file (#1734 by
  @olobarius) and points at 1214's own vision tower and n-gram tables.
- Downloads of other publishers' files keep working when a publisher rewrites its repo's history (the same files are
  taken from its main branch only when their size and sha256 match).

### Everything else
- **`MAYA_NO_OPEN=1`** keeps the browser from opening when the server is ready; the web page is still served (idea by
  @DarkCodeWizard, #1721).
- **`./maya.sh --bench`** measures prompt reading cold, so a cached conversation no longer makes it look faster (#1713).
- Qwen4 setup: says why a part of the n-gram table is skipped, and `--check-file` points to `--ple` where it is
  needed (#1711).
- Qwen4: a build warning on non-IMMA builds removed (#1726).
- CI: a Windows MSVC + CUDA build of `maya-ds4` on every change.

### Known behaviour
- Answers at temperature 0 (greedy) can differ between two runs of the same question where two next words are almost
  equally likely.
- On Linux, a Radeon RX 7900 card (gfx1100) needs ROCm's rocBLAS kernels for gfx1100: the setup warns when they are
  missing (`[!] ROCm's rocBLAS Tensile library ... has no kernels for gfx1100`); install the package it names.

### Contributors
Thanks to @meteorite6 (#1715, #1716, #1717, #1719, #1720), @olobarius (#1734) and @DarkCodeWizard (#1721).

## v1.2.16 - 2026-12-13

Hotfix for **Qwen4-35B-A3B** (`maya-qwen4moe`) on multi-GPU PCIe setups with ACS/IOMMU enabled (#1712 by @tenkun0317, fixes #1710).

### Qwen4-35B-A3B (`maya-qwen4moe`)
- **Multi-GPU peer-copy round-trip probe (#1712 by @tenkun0317, fixes #1710):** probes each GPU pair with a 1 MiB round-trip copy after enabling peer access and disables peer access in both directions for any pair whose PCIe fabric silently reads back zeros (ACS/IOMMU), falling back to host-staged copies instead of collapsing multi-GPU answers to token 0. Single-GPU runs are unchanged; working multi-GPU fabrics stay on peer copies with identical answers and no load-time overhead. Adds `MAYA_Q4_GPU_PEER=0` (`off`) to force host staging.

### Contributors
Thanks to @tenkun0317 (#1712, #1710).

## v1.2.15 - 2026-12-13

Major speed-ups and automatic multi-GPU support for **Qwen4-35B-A3B** on NVIDIA CUDA (both GGUF and FITQ), experimental **AMD Radeon RX 6700 XT** (`gfx1031`) and **RX 9060 XT** (`gfx1200`) support across every model *(not validated yet)*, clearer **Monitor** expert-tier labels, **GLM-5.3-Flash** safety fixes and diagnostic switches, and six community pull requests.

### Qwen4-35B-A3B (`maya-qwen4moe`)
- **Faster 1-GPU and 2-GPU CUDA GGUF prompt reading and answers:** enables `kernels2` dense GEMM with adaptive Tensor Core tiles, full GPU prefill chunks, balanced multi-GPU layer splitting with 2,048/4,096-token pipeline hops, a row-sharded multi-GPU GGUF output head, multi-token zero-LDS direct GEMV and multi-GEMV, fused `Q8_0` shared experts, fast `q8_0` QSA scoring, wide `Q8_0` GDN decode routing, Volta `hc_rank256`, and a parallel-8-expert MoE down kernel (`--repeatable` remains unchanged).
  - **Two Tesla V100s (20K prompt, 262K Q8 KV, default flags):** `UD-Q4_K_XL` reads at **4,378 tok/s** and answers at **182 tok/s** with MTP drafting (**93 tok/s** drafting off); a **500K prompt** at 524K context reads at **3,848 tok/s**. `UD-Q8_K_XL` reads at **4,529 tok/s** and answers at **154 tok/s** with MTP drafting (**85 tok/s** drafting off); a **400K prompt** at 524K reads at **3,629 tok/s**. Quality verified within Maya's quality rule (`UD-Q4_K_XL` KLD `0.000545–0.001134`, `UD-Q8_K_XL` KLD `0.000504–0.000915`, 100% top-1 on both; greedy drafting off == on 128/128 on both).
  - **One Tesla V100 (`UD-Q4_K_XL`, vs v1.2.14):** **+56% to +61%** faster prompt reading and **+46% to +54%** faster answers.
- **Faster CUDA FITQ decode, MTP verification and prefill (#1693 by @needmorevram):** adds warp-tile IMMA FITQ kernels and FlashAttention-2 prefill on Ampere and newer NVIDIA GPUs (`sm_80+`), bit-plane 4-bit head path on Turing and newer (`cc >= 75`), fused router/MoE/MTP verification kernels, VRAM restore points, compact step uploads and fast greedy argmax with identical answers (with a Windows MSVC `/W4 /WX` & CUDA 12.9 `sm_120` `ptxas` build fix in `q4g_fitq.cu`). Measured on one Tesla V100 (FITQ 4.0 bpw, 128K Q8 KV) vs v1.2.14: **+17.5%** faster answers with built-in MTP drafting, **+20.9%** faster answers with the external Q8_0 MTP drafter, and **+3.5%** faster 2K prompt reading (all with 100% identical tokens; `--repeatable` logits byte-identical).
- **Automatic multi-GPU selection, long-context VRAM KV and rare Volta `NaN` fix:** Qwen4 now uses a second GPU by itself when one card is not enough for the model and KV cache (keeping single-GPU runs unchanged when GPU 0 fits, and skipping small display cards or integrated GPUs beside discrete cards), so long contexts such as 512K stay in VRAM instead of spilling to RAM. Also fixes a rare non-finite output (`NaN`) on Tesla V100 when running FITQ with `MAYA_Q4_GPU_FITQ_FAST=0`.

### AMD HIP
- **Experimental Radeon RX 6700 XT (`gfx1031`) and RX 9060 XT (`gfx1200`) support across all models (not validated yet):** enables GPU detection, setup, fit planning and HIP builds for both cards across every Maya model and engine (`maya`, `maya-ds4`, `maya-hy4`, `maya-mm3`, `maya-ik2`, `maya-ling`, `maya-qwen4moe`, `maya-vision`), adds portable non-WMMA kernel fallbacks on RDNA 2 (`gfx1030`/`gfx1031`) in GLM-5.3-Flash, Hy4-Flash and Inkling 2, and lowers the Inkling 2 Mini AMD VRAM floor to 8 GB on `gfx1200`/`gfx1031` (other AMD cards and Inkling 2 Small keep the 12 GB floor). Compile-checked on ROCm 7.14; not yet validated on real RX 6700 XT or RX 9060 XT hardware.

### GLM-5.3-Flash (`maya`)
- **Fixed AMD multi-GPU split peer-mailbox deadlock:** serialises `pne == 0` peer-mailbox handoffs across consecutive layers and drafts (`kSeqNoAddBit`), synchronises the helper peer stream before prefill/table transitions and error aborts, and adds the `hip_glm_peer_mailbox` regression test.
- **Fixed pipelined window residual seam on plain `hc=1` packs (#1691 by @jon-nielsen):** routes `win_pipe_part` through `glmres::res_embed` and `glmres::res_head` so plain (`hc=1`, `n_embd=6144`) packs no longer overwrite the carried DSA latent cache or exceed `head_prep`'s shared-memory limit, with a new host regression test.
- **Opt-out Ampere diagnostic switches and sanitizer cleanup (#1688):** adds `MAYA_GLM_PROMPT_DSA_HALF=0` (disables the 99 KB 16-pool `HALF` prompt DSA kernel on consumer `sm_86`/`sm_89`/`sm_120` cards) and `MAYA_GLM_HC_COOP_GRAPH=0` (routes `hc2`/`hc3` to the barrier-free kernel during CUDA graph capture), keeping all defaults unchanged, and guards prestage `cudaEventElapsedTime` with `cudaEventQuery`.

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Windows build fix (#1699 by @kenking2536, fixes #1703):** `maya-ds4` now builds on Windows.
- **Opt-in `down_kernel` PAIR form for non-16-divisible `n_ff/32` (#1573 by @oscarlius):** adds `MAYA_IQ_DN_PAIR=1` (off by default), a bit-exact `RW=4` PAIR reduction for `IQ3_XXS` and `IQ3_S`, with a 2,000-trial host verification test.
- **Documentation and build fixes (#1690 by @yeze, #1694 by @sbleschke):** documents the ~500–700 MiB free VRAM headroom needed by `MAYA_DS4_GRAPHS` in `docs/SETTINGS.md`, links `maya_kernels` into the `ds4` test and bench targets that compile `ds4_kernels.cu`, and links `src/ds4/ds4_host_ar.cpp` into `ds4_attention_layout_bench`.

### Dashboard
- **Clearer Monitor expert-tier labels:** labels experts kept in RAM and computed on the GPU as **"Stored in RAM · run on the GPU"** and experts computed by the CPU as **"Run on the CPU"** across the Monitor panel so GPU-executed RAM experts are no longer confused with CPU-computed experts.

### Setup
- **Windows setup fix:** Setup no longer crashes on non-English Windows when it looks for Visual Studio (#1695).

### Contributors
Thanks to @jon-nielsen (#1691), @kenking2536 (#1699), @needmorevram (#1693), @oscarlius (#1573), @sbleschke (#1694) and @yeze (#1690).

## v1.2.14 - 2026-12-12

Multi-model speed, setup and community release adding automatic AMD Gorgon Halo + RX 7900 XTX multi-GPU splitting on stock ROCm for **GLM-5.3-Flash** and **Hy4-Flash**, faster **Inkling 2 Mini** on Intel Arc, faster **Qwen4-35B-A3B** cold starts and AMD RX 7900 XTX prompt reading, AMD multi-GPU setup for **Inkling 2 Small**, 17 community pull requests, and targeted fixes across **Ling-3.2-air**, **Hy4-Flash**, **Qwen4-35B-A3B** and **AMD HIP**.

### GLM-5.3-Flash (`maya`)
- **New — AMD Gorgon Halo + RX 7900 XTX multi-GPU split (stock ROCm):** automatically splits GLM-5.3-Flash (`Maya-S-v2-IQ2_XXS`) across an AMD Gorgon Halo and an RX 7900 XTX in either GPU order with built-in RDNA3/4 kernels (no `gfx1100` rocBLAS overlay needed) and the same quality as on one GPU (`MAYA_GLM_HIP_SPLIT_HELPER=0` disables). Measured with `./maya.sh --bench` (32K context):
  - Answers (decode): **up to 68 tok/s** (`66.6` median, up to `68.4` — about **2.3×** Gorgon Halo alone in v1.2.13) with MTP drafting on, **42.7 tok/s** (`41.2–42.9`) with drafting off (same `66.6` tok/s median in reversed GPU order).
  - Prompt reading: **up to 1,664 tok/s** (`1,643` MTP on / `1,664` off at 8K; `1,135` / `1,148` at 2K).
  - Gorgon Halo alone: **up to 3.5× faster** prompt reading (`510` MTP on / `518` off at 8K vs `146–148` in v1.2.13; `487` / `496` at 2K) and **+7%** faster answers with MTP on (`31.0` vs `29.1` tok/s; `20.1` vs `19.7` with drafting off).
- **Opt-in CUDA decode and prefill controls (#1662, #1663, #1664, #1666, #1667 by @jeremiahlangner):** adds `MAYA_GLM_DSA_SELECT_MB`, Volta `sm_70` support for `MAYA_GLM_ROWS_ATTN`, `MAYA_GLM_DSA_SCORE_TC`, sleep-backoff event waits with `MAYA_GLM_KDA_BAK_PARALLEL`, and a `q8_1` activation staging fix with `MAYA_GLM_MTP_HEAD_SPLIT` on native packs (all opt-in switches off by default).

### Hy4-Flash (`maya-hy4`)
- **Faster AMD Gorgon Halo + RX 7900 XTX multi-GPU split (stock ROCm):** splits Hy4-Flash (`Maya-M`) across both AMD GPUs in parallel on stock ROCm without needing a `gfx1100` rocBLAS overlay, keeping 1M context, vision and the same quality (`HY4_SPLIT_HELPER=0` disables). Measured with `./maya.sh --bench` (1M context) vs v1.2.13 split:
  - Answers (decode): **up to 79 tok/s** (`73.2` median, up to `79.3` — **+69%** with MTP on, **+77% to +84%** with drafting off; **up to 2×** vs Gorgon Halo alone).
  - Prompt reading: **up to 1,585 tok/s** (**up to 9.8× faster** at 8K, **6.3× faster** at 2K).

### Inkling 2 (`maya-ik2`)
- **Faster Inkling 2 Mini on Intel Arc B580 (Windows SYCL):** **+3.7%** faster answers (`32.3` median, up to `33.5` tok/s vs `31.2` in v1.2.13 on `./maya.sh --bench`, 128K FP8 KV) with bit-exact answers, and drops `ONEAPI_DEVICE_SELECTOR` from default Intel configs.
- **AMD 2-GPU split setup for Inkling 2 Small:** `./maya.sh --setup` now detects discrete + APU AMD pairs and writes a 2-GPU split configuration automatically.

### Qwen4-35B-A3B (`maya-qwen4moe`)
- **Faster cold starts and verify copy-back:** pre-warms the PLE table at load (#1668 by @Antero128; cold-start answers up to **+32% faster** on Tesla V100: `118.6` vs `90.1` tok/s) and copies back only each verify row's top-k candidates (#1671 by @Antero128), with identical answers.
- **Faster AMD RX 7900 XTX (`gfx1100`) prompt reading:** extends RDNA3 prompt paths to `gfx1100` (#1660 by @Antero128).
- **Intel setup cleanup:** drops `ONEAPI_DEVICE_SELECTOR` from default Intel Qwen4 configs while keeping explicit `--env` overrides.

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Opt-in CUDA graphs for decode windows (#1590 by @yeze):** `MAYA_DS4_GRAPHS=1` captures and replays decode windows with built-in `--graphs-check` verification (off by default).
- **Opt-in FLy verification window (#1645 by @Noir-Lime):** `MAYA_DS4_FLY_WINDOW` enables approximate speculative verification after FLy (off by default).
- **Per-size-class lane spread calibration (#1613 by @router0mail):** learns CPU/GPU pick spread per prompt-size class in `lane-times.txt`.
- **Uneven `--tp` warning & strict opt-in (#1544 by @yeze):** warns with supported widths when a pack cannot split evenly under `--tp`, and exits with an error under `MAYA_DS4_TP_ERROR=1`.

### Setup, AMD HIP & Fixes
- **Setup UX improvements:** prefers Visual Studio 2022 over 2019 in `vswhere` (#1678, reported by @shmox75), checks Linux ROCm `rocBLAS` Tensile libraries for selected GPUs (#1514, reported by @omarrabhi-cmd), checks disk space and HF token before building, and aligns Models page backend labels.
- **Fixed Ling-3.2-air 2-GPU 8K+ unpinned-RAM crash/deadlock** *(reported by @limajri9)*: serialises concurrent lane dispatch, makes shared kernel/fetch diagnostics atomic, and separates non-P2P cross-GPU transfer streams.
- **Wired Ling-3.2-air `--reserve-gb` / `--vram-reserve-mib` into setup and the Models page** *(reported by @limajri9)*.
- **Bounded Hy4-Flash load-time weight quantisation by `--cpu-threads`** *(reported by @limajri9)*.
- **Fixed Qwen4 Pascal-only (`sm_60`/`sm_61`) GPU setup (#1685, reported by @Haukr777):** allows Pascal GPUs on Pascal-only PCs while keeping `sm_70+` priority on mixed rigs.
- **Fixed Qwen4 `--parallel > 1` with MTP drafting (#1661, reported by @rorait):** warns when combined with drafting, skips unused MTP loads, and reports `spec=none mtp=0 lookup=0`.
- **Fixed DeepSeek 3-flag attention overlap race (#1507 by @yeze):** fixes deferred `q` rotation synchronisation under `MAYA_DS4_ATTN_OL` + `DS4_KV_ONE` + `DS4_FIN_FOLD`.
- **Fixed Linux mixed-GPU GLM prompt buffer registration (#1683 by @RenWuJun):** registers pinned host memory on the lead before spawning the helper and cleans up on close.
- **AMD HIP fixes:** adds `gfx90a` (MI200/MI210, CDNA2) as a wave64 target (#1449 by @IvanRossi), fixes Linux HIP vision encoder builds (#1684 by @RenWuJun), and tolerates non-UTF-8 sysfs `product_name` strings (#1672 by @IvanRossi).

### Contributors
Thanks to @Antero128 (#1660, #1668, #1671), @Haukr777 (#1685), @IvanRossi (#1449, #1672), @jeremiahlangner (#1662, #1663, #1664, #1666, #1667), @limajri9, @Noir-Lime (#1645), @omarrabhi-cmd (#1514), @RenWuJun (#1683, #1684), @rorait (#1661), @router0mail (#1613), @shmox75 (#1678) and @yeze (#1507, #1544, #1590).

## v1.2.13 - 2026-12-11

Small fix release for Windows Intel Arc builds and the Monitor dashboard on AMD GPUs, Thunderbolt eGPUs and built-in APUs.

### Fixes
- **Windows Intel Arc (`icx`) engine builds:** fixes three v1.2.12 build breaks so all four Intel Arc engines (`maya-ik2`, `maya`, `maya-hy4`, `maya-qwen4moe`) compile and link cleanly on Windows while leaving CUDA, HIP and MSVC (`cl.exe`) builds unchanged:
  - Adds `/clang:-mf16c` for `/arch:AVX` CPU kernel sources (`src/kernels/cpu/iq_avx1.cpp`) under `IntelLLVM` and `Clang` (alongside the existing `/arch:AVX2` and `/arch:AVX512` extensions), fixing the F16C target-feature error in `maya_kernels_cpu`.
  - Adds `src/platform/memory.cpp` to the Intel SYCL `maya-hy4` target so `maya::platform::lock_resident` (`--pin-experts` / `--pin-engram`) resolves at link time.
  - Declares `cudaDevAttrCooperativeLaunch` (`0`) and a `cudaErrorNotSupported` `cudaLaunchCooperativeKernel` stub in `include/maya/sycl_compat/cuda_runtime.h` so `maya` (GLM) compiles cleanly and takes its normal barrier-free path on Intel GPUs.
- **Dashboard Monitor on AMD GPUs, Thunderbolt eGPUs and built-in APUs:** fixes the Monitor's "What fills the GPUs" panel and Hardware cards on Linux AMD systems:
  - Recognises Thunderbolt and USB4 PCIe tunnel hops and reads the Thunderbolt generation from `/sys/bus/thunderbolt`, reporting the real bottleneck (for example, `Thunderbolt 5 · Gen4 x4`) instead of a placeholder `Gen1 x4` link while still catching slower root ports or dock slots.
  - Detects built-in AMD APUs (such as AMD Gorgon Halo), displays them as `Built-in` instead of an internal fabric PCIe link, and counts both VRAM carve-out and shared GTT memory so per-GPU bars and panel totals add up without attributing shared-memory overhead to other programs.
  - Uses backend-aware labels (`HIP and the rest` on AMD, `SYCL and the rest` on Intel, `CUDA and the rest` on NVIDIA), resolves AMD card names when sysfs omits `product_name`, and cleans up multi-GPU VRAM and mixed power-limit subtitles. NVIDIA telemetry paths are unchanged.

## v1.2.12 - 2026-12-11

Multi-model speed and community release adding AMD Gorgon Halo + RX 7900 XTX multi-GPU splitting for **Inkling 2 Small**, **GLM-5.3-Flash** speed-ups and automatic 3-GPU tensor parallelism on NVIDIA Tesla V100, faster **Qwen4-35B-A3B** FITQ on Intel Arc (WSL2), faster **DeepSeek-V4.1-Flash** decode, opt-in controls for **Hy4-Flash**, **MiniMax-M3.1** and the server, fixes for NVIDIA Pascal and AMD RX 7900 XTX, and 47 community pull requests.

### Inkling 2 (`maya-ik2`)
- **New — AMD Gorgon Halo + RX 7900 XTX multi-GPU split for Inkling 2 Small:** splits Inkling 2 Small (`IQ1_S-mix`) across an AMD Gorgon Halo and an RX 7900 XTX with the same quality as on one GPU and identical answers across drafting modes. Measured with `./maya.sh --bench` (128K context): **up to 1,863 tok/s** prompt reading and **up to 78.8 tok/s** answers.
- **Faster Inkling 2 Mini on AMD Gorgon Halo:** measured with `./maya.sh --bench` (128K context) vs v1.2.11: **+7.2%** faster answers without drafting (**+3.6%** with drafting) and **+2%** faster prompt reading (`+2.0%` to `+2.8%`).

### GLM-5.3-Flash (`maya`)
- **NVIDIA Tesla V100 (`sm_70`) speed-ups and automatic 3-GPU tensor parallelism:** faster prompt reading and decode on Volta GPUs, improved multi-GPU balance with DFlash2 (**+8.2%** faster answers), and automatic tensor parallelism across 3 or more Volta GPUs when drafting is off (`MAYA_GLM_TP=1` or `0` disables; `MAYA_GLM_TP=N` selects explicitly; RTX `sm_75+` untouched). Measured with `./maya.sh --bench` on 3× Tesla V100 vs v1.2.11: **up to 2.1×** faster prompt reading (2K up to `+192%`, 8K `+99%` to `+113%`) and **up to 52%** faster answers (automatic 3-GPU mode with drafting off).
- **DFlash2 solo drafting under `--parallel` (#1658 by @salty-solnet):** lets a single active request use DFlash2 drafting when serving with `--parallel > 1`, switching back to multi-request scheduling when another request arrives.
- **Multi-shard v4 packs and docs:** reads each expert role from its own GGUF shard in v4 packs (#1267 by @HuggingFaceAI) and documents `MAYA_GLM_PRESTAGE=160` (#1656 by @autemetry-james).

### Qwen4-35B-A3B (`maya-qwen4moe`)
- **Intel Arc on Windows WSL2 (Linux):** faster FITQ prompt reading and answers on WSL2, eliminating slowdowns when desktop GPU applications are open and bringing WSL2 close to native Windows speed with bit-identical answers. Measured with `./maya.sh --bench` (128K `q8` KV, Arc B580) vs v1.2.11's quiet baseline: **+40% to +57%** faster prompt reading (`+40.5%` to `+56.9%`) and **+14.5% to +21%** faster answers (up to **21%** faster). Native Windows Arc B580, AMD Radeon and 1–3× NVIDIA Tesla V100 remain unchanged with bit-identical answers.
- **Docs:** updates `docs/QWEN4.md` for the 128K `q8` KV default and `--backends` diagnostic (#1605 by @mercant1982).

### DeepSeek-V4.1-Flash (`maya-ds4`)
- **Faster default decode:** faster CPU-lane scheduling (#1505, #1506 by @yeze) and faster batched BF16 decode with an opt-in `sm_80+` tensor-core switch (`MAYA_DS4_BF16_TC`, #1611 by @TheOfficialAmos), making Maya-XS answers on Tesla V100 **up to 5% faster** vs v1.2.11 (**+4.7%** single request in A/B multi-check; **+2.0%** on `--bench`) with bit-identical answers (`DS4_CPU_FLOW=0` restores the previous schedule).
- **Broader and faster x86-64 CPU expert paths:** bit-exact AVX-512 VNNI+VBMI (#1558 by @oscarlius, #1562 by @meteorite6), AVX1 (#1501 by @PrimusInterParis), and SSSE3/AVX1 MXFP4 CPU rows (#931 by @UnagiDojyou and @PrimusInterParis), plus exact FP16 token-embedding loading (#854 by @NektoDron).
- **Multi-conversation, multi-GPU, AMD `gfx906`, opt-in tuning and tools:** grouped DSpark drafting and multi-conversation indexing (#1419, #1508 by @yeze), marked prefill tail batching (#1279 by @LostVector), NUMA-aware prefill reader ordering (#1557 by @oscarlius), per-concurrency `--parallel` turn totals on `STAT` and `/metrics/prometheus` (#1354 by @mgabor3141), opt-in attention overlap (#1507, #1543 by @yeze), opt-in VRAM-residency decode routing bias (`DS4_ROUTE_PRIOR`, #1608 by @router0mail), opt-in wave-balanced CPU blocks (`MAYA_DS4_LANE_WAVE=1`, #1550 by @oscarlius), opt-in expert-skip bounds (`MAYA_DS4_DISK_SKIP_TO`, `MAYA_DS4_SKIP_KEEP_MIN`, `MAYA_DS4_SKIP_TOPP`, #1564 by @meteorite6), opt-in TP2 peer decode all-reduce and NVLink piece-ring prompt all-reduce (`MAYA_DS4_HIP_PEER_AR_DECODE`, `MAYA_DS4_PEER_VMM`, #1157 by @vdkcf, #1450 by @handmade0octopus and @vdkcf), opt-in AMD `gfx906` dot-product indexing (`DS4_INDEX_SDOT4=1`, #889 by @nicholas631), multi-socket NUMA copy layout (`DS4_COPY_NUMA`, #1504 by @m-christen), EXL3 helper drafting and read-ahead (`DS4_HELPER_DRAFT`, `DS4_READAHEAD_PICKED`, #904, #1393 by @pepuscz), prompt-reuse diagnostics (`DS4_REUSE_CHECK` / `MAYA_REUSE_CHECK`, #1511 by @handmade0octopus), detailed `DS4_PROF` attention timing (#1509 by @yeze), and packing tool improvements (#1386 by @oscarlius, #933 by @mercant1982, #1193 by @LostVector).

### Hy4-Flash (`maya-hy4`), MiniMax-M3.1 (`maya-mm3`) and Server
- **Hy4-Flash opt-in controls:** RAM page locking (`--pin-experts`, `--pin-engram`, #1307 by @gopinath87607), inherited CPU-affinity awareness (#1348 by @oscarlius), and opt-in multi-GPU tensor-parallel and small-batch controls (`HY4_LANE_SMALL_FAST`, `HY4_TP_FFN0_FAST`, `HY4_TP_STAGE_SLOTS`, `HY4_TP_STAGE_REUSE`, `HY4_TP_PSTREAM`, `HY4_TP_HOT` — #1349, #1350, #1357, #1358, #1372, #1373 by @oscarlius); all off by default.
- **MiniMax-M3.1 memory options:** plain-RAM overflow pool when Windows host-memory pinning caps out (#1534 by @cobra91) and `MM3_RAM_HEADROOM_GB` headroom override (#1535 by @cobra91).
- **Server opt-in controls:** answer token reuse across turns (`MAYA_*_REPLY_REUSE=1`, #1526 by @DmitryAkDev) and bounded loop-guard memoization (`MAYA_LOOP_GUARD_MEMO=1`, #1142 by @vdkcf), both off by default.
- **Contribution terms & READMEs:** streamlined Qwen4 pull-request contribution terms in `CONTRIBUTING.md` and the PR template, and updated combined Hugging Face download badges in the READMEs.

### Fixes
- **NVIDIA Pascal (`sm_61`) long-context Qwen4 decode-drop fix:** fixed the post-16K slowdown when hybrid VRAM+RAM KV spills into host RAM (e.g. Tesla P4 8 GB at 131K `q8` KV with 16K in VRAM), restoring speculative drafting gains past 16K with bit-identical drafting parity (`sm_70+` untouched). Measured at 32K context vs v1.2.11: **about 2.3×** faster prompt reading (`2.25×`–`2.27×`) and **+34% to +47%** faster answers (`+34.3%` to `+46.9%`).
- **Inkling 2 Mini on AMD Radeon RX 7900 XTX:** fixed an abort on prompts of 32+ tokens when `gfx1100` Tensile files are absent; Inkling 2 Mini now runs cleanly on RX 7900 XTX with exact drafting parity (`./maya.sh --bench`, 128K context: **up to 223 tok/s** answers and **up to 3,762 tok/s** prompt reading).
- **Windows NVIDIA Pascal (`sm_61`) build for Qwen4:** fixed a Windows `nvcc` + MSVC (`/W4 /WX`) compile error in `maya-qwen4moe` on Pascal targets.
- **Qwen4 thinking-budget answer reserve:** reserves output budget for the final answer when a thinking budget meets or exceeds `max_tokens`.
- **Qwen4 `UD-Q5_K_XL` manifest checksum (#1655 by @nakedhavoc):** fixed the SHA-256 checksum for shard 1.
- **DeepSeek-V4.1-Flash watchdog logging (#1318 by @abluesheep):** fixed handshake flag reads and improved watchdog diagnostics.

### Contributors
Thanks to @abluesheep (#1318), @autemetry-james (#1656), @cobra91 (#1534, #1535), @DmitryAkDev (#1526), @gopinath87607 (#1307), @handmade0octopus (#1450, #1511), @HuggingFaceAI (#1267), @LostVector (#1193, #1279), @m-christen (#1504), @mercant1982 (#933, #1605), @meteorite6 (#1562, #1564), @mgabor3141 (#1354), @nakedhavoc (#1655), @NektoDron (#854), @nicholas631 (#889), @oscarlius (#1348, #1349, #1350, #1357, #1358, #1372, #1373, #1386, #1550, #1557, #1558), @pepuscz (#904, #1393), @PrimusInterParis (#931, #1501), @router0mail (#1608), @salty-solnet (#1658), @TheOfficialAmos (#1611), @UnagiDojyou (#931), @vdkcf (#1142, #1157, #1450) and @yeze (#1419, #1505, #1506, #1507, #1508, #1509, #1543).

## v1.2.11 - 2026-12-10

- **Fix, Qwen4-35B-A3B FITQ 4.0 bpw (`qwen4-fitq-4.0bpw`):** FITQ-4.0bpw is now listed first and pre-selected in setup and on the Models page wherever your PC's memory and disk hold it, as the v1.2.10 notes said; it was held back in v1.2.10 by a leftover switch (`FITQ_LIVE`). The README and Qwen4 guide now list FITQ-4.0bpw first as well.

## v1.2.10 - 2026-12-10

Qwen4-35B-A3B (`maya-qwen4moe`) launches **FITQ 4.0 bpw** across NVIDIA (Pascal `sm_61` through Blackwell), AMD Radeon (single and multi-GPU splits), Intel Arc (Windows and WSL2 (Linux)) and CPU as the top recommended quant, adds automatic placement of the most-used routed experts in VRAM with live swapping and saved profiles for both FITQ and GGUF, enables large-GPU hardware scaling (`MAYA_Q4_GPU_SCALE=auto`) by default above 80 compute units, defaults Hy4-Flash to its compact Q3_K MTP draft block, and ships 24 community pull requests and 2 issue fixes across Qwen4, DeepSeek-V4.1-Flash, GLM, Inkling 2, Ling-3.2-air, Hy4-Flash, setup and server.

### Qwen4-35B-A3B: FITQ 4.0 bpw on every backend
- **Top of the picker and recommended first (`qwen4-fitq-4.0bpw`):** FITQ 4.0 bpw (`peasantsmith/Qwen4-35B-A3B-FITQ`, 30.2 GB in one `model.fitq` file holding the trunk, built-in MTP draft layer and 10.6 GB 4-bit n-gram table kept in RAM) is listed first in setup and on the Models page and pre-selected wherever your PC's memory and disk hold it, including smaller GPUs (with overflow experts placed in RAM by use) and CPU-only PCs. Pictures continue to use the shared `mmproj` file, and tool calling, thinking modes, refusal ablation, loop guard, Monitor counters and the Models page work as for GGUF.
- **Tuned across every GPU generation and OS:**
  - **NVIDIA RTX 30/40/50 (`sm_80+`):** 8-bit integer tensor-core paths for FITQ weights and 8-bit dense layers (`MAYA_Q4_FITQ_IMMA`, `MAYA_Q4_DENSE8_IMMA`), verified by an automatic start-up self-check with fallback to the shared 8-bit path.
  - **NVIDIA RTX 20 class (`sm_75` — RTX 20, Quadro RTX, T4):** decode runs on the shared 8-bit integer path (`sm_70+`); prompt reading uses the general FP16 tensor-core kernels (`sm_70+`) for FITQ weights and dense layers, plus dedicated `sm_75` tensor-core kernels for the Gated DeltaNet chunked step and attention scores behind an automatic start-up self-check with fallback to the general kernels (`MAYA_Q4_SM75_TC=off` disables them; compiled and tested in emulation, not yet run on a real RTX 20 card here).
  - **NVIDIA Tesla V100 (`sm_70`, 1, 2 and 3 GPUs):** tuned single- and multi-GPU FITQ decode, multi-GPU output-head sharding and faster prompt attention with identical greedy tokens across 1, 2 and 3 cards.
  - **NVIDIA Pascal (`sm_61`, e.g. Tesla P4 8 GB):** dedicated Pascal-only prefill and decode paths, compact output-head pruning, and an opt-in hybrid VRAM+RAM KV tier (`MAYA_Q4_GPU_KV_VRAM_CTX`, e.g. keeping 16K of a 131K context in VRAM while streaming the rest from pinned RAM); on an 8 GB Tesla P4 at 131K context (`q8` KV, 16K in VRAM), built-in MTP drafting lifts decode by **+18.4%** over drafting off (77% drafts accepted).
  - **AMD Radeon (HIP on Linux — single GPU and multi-GPU splits):** HIP graphs on by default on RDNA 3 / 3.5 GPUs (Radeon 8065S and RX 7900 XTX), fused decode paths, compact 4-bit MTP weights on discrete RDNA 3+, and speed-weighted heterogeneous layer splitting across mixed AMD setups (such as a Gorgon Halo Radeon 8065S paired with an RX 7900 XTX) with per-device HIP graphs and overlapped inter-GPU transfers.
  - **Intel Arc discrete GPUs (SYCL on Windows 11 and WSL2 (Linux)):** tuned XMX prompt attention and MoE tiles, fast output-head pruning and async pinned transfers, plus a WSL2 memory-tier fix that keeps overflow experts in unpinned host RAM instead of hitting WSL2's small pinned-memory cap. Drafting works on Intel Arc for FITQ; for GGUF quants on Intel Arc, setup keeps drafting off by default due to a pre-existing issue on long prompts.
  - **x86-64 CPUs (Linux and Windows):** AVX2, AVX-VNNI, AVX-512 and AVX-512 VNNI kernels selected automatically, plus parallel host n-gram table decode.
- **Automatic drafter choice:** setup uses Maya's separate Q8_0 MTP drafter (`MTP/mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf`) when the whole model fits in VRAM (or unified memory) alongside it, and defaults to the built-in MTP layer inside `model.fitq` otherwise (downloading no extra drafter file so VRAM stays free for routed experts). `--qwen4moe-mtp q8` and `--qwen4moe-mtp builtin` select either explicitly and persist across re-setups.
- **Measured speeds (`./maya.sh --bench`, FITQ 4.0 bpw, 128K `q8` KV):**
  - **Community testers (quoted with permission):**
    - **1× NVIDIA RTX 3090 24 GB** (tested by @needmorevram): **195.6 tok/s** decode (drafting on: Q8_0 MTP file + lookup, 82% accepted), **5,438 tok/s** 2K prompt, **5,256 tok/s** 8K prompt.
    - **2× NVIDIA RTX PRO 4000 Blackwell** (tested by @bastoker): **203–206 tok/s** decode (drafting on: Q8_0 MTP file + lookup, 80% accepted), **6,624–7,278 tok/s** 2K prompt, **7,977–8,117 tok/s** 8K prompt.
  - **Relative comparisons on our machines (percentages/ratios only; FITQ 4.0 bpw vs `UD-IQ4_XS` on v1.2.9 unless noted):**
    - **1× Tesla V100 32 GB** (CUDA, Linux): **+59.6%** 2K prompt, **+77.5%** 8K prompt, **+52.5%** decode (drafting off), **+36.5%** decode (drafting on: Q8_0 MTP file + lookup, 74% accepted; **+24.9%** over drafting off).
    - **2× Tesla V100 32 GB** (CUDA, Linux, vs 1× V100 FITQ): **+8.7%** 2K prompt, **+31.7%** 8K prompt, **+1.4%** decode (drafting off), **+0.9%** decode (drafting on: Q8_0 MTP file + lookup, 74% accepted; **+24.3%** over drafting off).
    - **3× Tesla V100 32 GB** (CUDA, Linux, vs 1× V100 FITQ): **+20.8%** 2K prompt, **+62.0%** 8K prompt (**+61.7%** 2K / **+82.4%** 8K vs 3× V100 `UD-IQ1_S` on v1.2.9), **+0.9%** decode (drafting off), **+0.8%** decode (drafting on: Q8_0 MTP file + lookup, 74% accepted; **+24.8%** over drafting off).
    - **AMD Radeon 8065S** (Gorgon Halo, 192 GB unified, HIP, Linux): **+37.9%** 2K prompt, **+37.5%** 8K prompt, **+20.6%** decode (drafting off), **+39.3%** decode (drafting on: Q8_0 MTP file + lookup, 82% accepted; **+67.3%** over drafting off; built-in MTP block + lookup at 73% accepted adds **+44.3%** over drafting off).
    - **AMD Radeon RX 7900 XTX 24 GB** (HIP, Linux, resident): **+19.9%** 2K prompt and **+17.9%** 8K prompt vs `UD-IQ1_S` on v1.2.9; drafting on lifts decode by **+37.3%** (built-in MTP block + lookup, 72% accepted) and **+64.6%** (Q8_0 MTP file + lookup, 81% accepted) over drafting off.
    - **AMD Radeon 8065S + RX 7900 XTX split** (HIP, Linux, vs single Radeon 8065S): **+46.6%** 2K prompt, **+87.0%** 8K prompt, **+53.3%** decode (drafting off), **+52.8%** decode (drafting on: built-in MTP block + lookup, 75% accepted; **+43.9%** over drafting off), **+63.5%** decode (drafting on: Q8_0 MTP file + lookup, 83% accepted; **+78.5%** over drafting off).
    - **Intel Arc B580 12 GB** (SYCL, Windows 11, vs `UD-IQ4_XS` on the same card): **~25×** 2K and 8K prompt reading, **+62.6%** decode (drafting off), **+76.5%** decode (drafting on: built-in MTP block + lookup, 75% accepted; **+8.5%** over drafting off); **WSL2 (Linux)**: drafting on (built-in MTP block + lookup, 78% accepted) lifts decode by **+17.7%** over drafting off.

### Qwen4-35B-A3B: hot experts in VRAM, large-GPU scaling, GGUF speedups and fixes
- **Most-used experts kept in VRAM with live swapping and saved profiles (FITQ and GGUF):** when routed experts do not all fit in VRAM, `maya-qwen4moe` keeps the hottest experts on the GPU, swaps them with RAM-held experts as conversation topics shift, and saves the learned profile beside the calibration file (`expert-profile-<quant>.bin`) for the next start, with identical greedy answers (`MAYA_Q4_GPU_EXPERT_SWAP=off` reverts to fixed file order). For FITQ, idle prompt scratch and unused KV cache pages are lent to experts while decoding (`MAYA_Q4_GPU_EXPERT_LEND`), and RAM-held experts automatically run on whichever side (CPU or GPU) measures faster on the host (`MAYA_Q4_GPU_RAM_EXPERTS`).
- **Large-GPU scaling on by default (`MAYA_Q4_GPU_SCALE=auto`):** GPUs reporting more than 80 compute units now automatically scale prompt, decode and attention launch sizing from their capability record. GPUs at 80 compute units or fewer run unchanged; set `MAYA_Q4_GPU_SCALE=off` to restore fixed sizes.
- **24 GB card memory planning and KV placement (#1606, #1617, #1589):** tighter VRAM planning and buffer pooling, including counting the prompt workspace in the VRAM plan (#1589 by @azaeldrm), fix out-of-memory failures at startup and on long prompts on 24 GB cards without needing `--reserve-gb` (#1606). On 64K+ contexts, automatic KV placement weighs RAM-expert traffic against moving KV pages to RAM, keeping KV pages in VRAM for FITQ on two 24 GB-sized cards (about 4x faster on a 30K prompt; GGUF keeps its previous rule where it measures faster; `MAYA_Q4_GPU_KV_RAM=0|1` overrides).
- **Exact mode (`--repeatable`) independent of VRAM placement:** fixed a multi-chunk async upload race so `--repeatable` produces bit-identical tokens across whole-card and VRAM-capped runs (8, 12 and 16 GB) and across backends.
- **GGUF speedups and drafting parity vs v1.2.9:**
  - **AMD Radeon RX 7900 XTX 24 GB (`UD-IQ1_S` vs v1.2.9):** **+83.0%** decode (drafting off), **+64.3%** decode (drafting on: Q8_0 MTP file, 87% accepted) / **+63.6%** (Q8_0 MTP file + lookup, 86% accepted), **+13.6% to +16.8%** 2K prompt, **+9.2% to +13.3%** 8K prompt.
  - **AMD Radeon 8065S (`UD-IQ1_S` vs v1.2.9):** fixed pre-existing drafting-on vs drafting-off divergence on AMD Radeon GPUs (including scaled plans above 80 units); **+3.5%** decode (drafting off), **+8.1%** decode (drafting on: Q8_0 MTP file + lookup, 84% accepted), **+6.6% / +12.2%** 2K prompt, **+5.4% / +10.6%** 8K prompt.
  - **1× Tesla V100 32 GB (vs v1.2.9):** `UD-IQ1_S` **+0.3%** decode (drafting off) / **+3.5%** decode (drafting on: Q8_0 MTP file, 92% accepted), **+3.3% / +5.5%** 2K prompt, **+11.3% / +15.3%** 8K prompt; `UD-Q4_K_XL` **+0.5%** decode (drafting off) / **+1.9%** decode (drafting on: Q8_0 MTP file, 95% accepted), **+3.0% / +5.2%** 2K prompt, **+10.6% / +14.5%** 8K prompt.
  - **Intel Arc B580 12 GB (drafting off vs v1.2.9):** on Windows 11, `UD-IQ1_S` is **+2.0%** decode, **+1.3%** 2K prompt and **+0.8%** 8K prompt (bit-identical), and `UD-IQ4_XS` reaches **~4×** decode and **~6.5×** prompt reading with hot experts in VRAM; on WSL2 (Linux), `UD-IQ1_S` at 32K `q8` KV matches v1.2.9 bit-for-bit (**+0.1%** decode, **+1.4%** 2K, **+0.8%** 8K) and 128K `q8` KV starts cleanly where v1.2.9 ran out of memory under WSL2's pinned-memory cap.
- **Serve, build and setup fixes:**
  - **Serve request-id validation and watchdog:** invalid non-numeric request IDs now return a clear `ERR` naming the bad ID and log refusals on stderr, and the hang watchdog watches request ID `0` in multi-conversation mode.
  - **WSL2 (Linux) memory-tier fix:** overflow experts on WSL2 now use an unpinned host RAM tier with corrected staging-ring sizing and profile accounting instead of hitting WSL2's small pinned-memory cap.
  - **Linux Intel Arc setup (`intel-ocloc`):** Linux setup offers `intel-ocloc` and builds portable kernels cleanly when `ocloc` is not installed.
  - **AMD GPU setup diagnostics & single-arch HIP builds (#1614):** setup now reports unsupported or non-KFD AMD cards clearly instead of printing a bare "no NVIDIA GPU found" error, stops a leftover CPU config from defaulting later setups to NVIDIA, and passes `-DQ4_HIP_ARCHITECTURES` for only the detected AMD GPU(s) (#1614) instead of building all 12 targets.
  - **Windows stale `CMakeCache.txt` guard (#1367):** Windows setup automatically clears stale `CMakeCache.txt` and `CMakeFiles` when the cached `cl.exe` mismatches the chosen Visual Studio / MSVC toolset.
  - **Switch reference & context slider:** all 64 `MAYA_Q4_*` switches are documented in `docs/qwen4moe/SWITCHES.md`, and the dashboard context slider reads the model's trained context (1M) for both GGUF and FITQ configs.

### Other models, server and community contributions
- **Hy4-Flash: Q3_K MTP draft block default (#1295, #1652):** Hy4-Flash setup now defaults to the compact Q3_K MTP draft block (~1.63 GiB VRAM; BF16 remains available as fallback), adds `tools/hy4/requant_mtp.py` (#1652 by @router0mail, recipe by @Astemiir), and logs only remaining BF16 tensors rounded at load.
- **DeepSeek-V4.1-Flash (`maya-ds4`):**
  - **Partial RAM expert copy in `--mmap-experts auto` (#1649 by @router0mail, #1075):** copies the most-routed share of CPU-lane experts into RAM when available RAM holds at least 80% of them (`MAYA_DS4_COPY_PART_MIN`), reducing SSD reads on 128 GB systems.
  - **Faster `IQ1_S` AVX2 CPU rows (#1642 by @Noir-Lime, with a Windows MSVC fix):** removes the per-segment scale table with bit-identical results (**+3.0% to +8.2%** faster decode on `Maya-XS` when the AVX2 `IQ1_S` row path is active).
  - **Prevent prompt-only runs from poisoning `lane-times.txt` (#1561 by @meteorite6):** `--ppl` and `--profile-run` default to `DS4_LANE_CAL=none` and scope saved keys per device and thread layout (saved entries re-calibrate once).
  - **CPU-lane, store and vision fixes (#1580, #1560 by @meteorite6; #1400 by @LostVector; #1578 by @orlyandico; #1417 by @yeze):** prevents RAM-store misses from skewing lane timing, keeps speculative retiming symmetric, moves `anon_free` outside the store mutex and guards null residency pointers (#1580); accepts `F32` and split-MLP `mmproj` vision tensors and respects `DS4_PROF=0` (#1560); stages vision weight copies via pinned buffers on Linux ROCm (#1400); fixes Pascal (`sm_61`) builds by guarding WMMA kernels to `sm_70+` (#1578); checks the steady clock every 256 idle spins instead of every iteration (#1417).
  - **Opt-in settings (off by default):** `MAYA_DS4_LANE_PAR_QUANT=1` (#1639 by @Noir-Lime), `MAYA_DS4_READ_SLOTS=<n>` (#1478 by @yeze), `DS4_TRUNK_HOST_TIMING=1` (#1623 by @Noir-Lime), `DS4_SAMPLER_FRESH=1` (#1628 by @MakajiAI, #1627), `DS4_AR_F16=0` on chunked prompt all-reduce (#1609 by @TheOfficialAmos) and `DS4_AR_ZC_BLOCKS=<n>` (#1610 by @TheOfficialAmos).
- **GLM (`maya`):** prevents multi-GPU grid-barrier decode freezes via cooperative kernel launches with safe fallback and graph-capture handling (#1545 by @salty-solnet, addressing #1447/#1448), and restores C++17 compatibility for `nvcc` + `clang` (#1530 by @alexgotardi).
- **Inkling 2 (`maya-ik2`):** honours `IK2_PIN_CAP_GB` in the `nopin` budget split before `VirtualAlloc` (#1528 by @cobra91), and sets `MPOL_LOCAL` on Linux at startup to avoid AutoNUMA/KFD userptr evictions (`IK2_NUMA_BALANCE=1` opt-out, #1456 by @Cass67).
- **Ling-3.2-air (`maya-ling`):** setup now supports multiple discrete RDNA 3/3.5/4 AMD GPUs while rejecting mixed APU combos (#1343 by @Antero128), and `build_target_dist` selects `top_k` in one pass with identical output distribution (#1521 by @Antero128).
- **Server and docs:** makes `idle_unload` resilient across model switches, manual loads and in-flight restarts with `MAYA_IDLE_UNLOAD_S` fallback (#1529 by @alexgotardi), and documents `MAYA_EXPERT_HEADROOM_GB` beside `MAYA_EXPERT_RAM_GB` in GiB (#1607 by @mercant1982).

### Contributors and testers
Thanks to @azaeldrm (#1589), @Noir-Lime (#1623, #1639, #1642), @MakajiAI (#1628), @yeze (#1417, #1478), @meteorite6 (#1560, #1561, #1580), @TheOfficialAmos (#1609, #1610), @salty-solnet (#1545), @router0mail (#1649, #1652), @Astemiir (#1295), @alexgotardi (#1529, #1530), @mercant1982 (#1607), @Antero128 (#1343, #1521), @LostVector (#1400), @cobra91 (#1528), @Cass67 (#1456), @orlyandico (#1578), @domgom (#1614) and @LauraTDN-01 (#1367) for their pull requests and bug reports.

Thanks to @needmorevram (RTX 3090) and @bastoker (2× RTX PRO 4000 Blackwell) for testing.

## v1.2.9 - 2026-12-09

Hotfix for Intel Arc builds (fresh installs and updates since v1.2.5) and CUDA 12.0 builds of Qwen4-35B-A3B (`maya-qwen4moe`).

### Fixes
- **Intel Arc installs and updates build again:** a step of the Intel build named a source line that had moved, so the engine build stopped with "LINE_PATCH expects ... there", whichever model was chosen. New installs stopped at the engine build, and existing installs stopped at the first start after an update. The step now finds patched lines by their text where that is unambiguous, and a new check runs it on the whole tree on every change so a moved line is caught before merge.
- **Qwen4-35B-A3B (`maya-qwen4moe`) builds with CUDA 12.0 (#1637):** nvcc 12.0, the CUDA that Ubuntu 24.04 ships, treated an unused-variable warning in the Qwen4 GPU kernels as an error, stopping the build. The shared-memory pointer is now marked `[[maybe_unused]]`, so the engine builds cleanly without `-diag-suppress=550`. The compiled GPU code is unchanged, with identical answers and speed on NVIDIA and AMD Radeon.

## v1.2.8 - 2026-12-08

Qwen4-35B-A3B (`maya-qwen4moe`) gets faster decode on wider quants (such as `UD-IQ4_XS` and `UD-Q4_K_XL`) on NVIDIA and AMD Radeon, fixes Volta/Turing (`sm_70` / `sm_75`) drafting parity on long answers, adds unified hardware capability probing and multi-GPU fixes across NVIDIA, AMD and Intel, and introduces experimental large-GPU scaling (`MAYA_Q4_GPU_SCALE`, off by default).

### Qwen4-35B-A3B: faster decode on wider quants (`MAYA_Q4_GPU_MOE_WIDE`)
Measured with `./maya.sh --bench` on `UD-IQ4_XS` (32K context, 8-bit KV) against v1.2.7 on the same machine.

| Hardware | Drafting | Decode vs v1.2.7 |
| --- | --- | ---: |
| **Tesla V100 32 GB** (CUDA, Linux) | off | **+25.5%** |
| **Tesla V100 32 GB** (CUDA, Linux) | on (`--mtp`) | **+35.3%** |
| **AMD Radeon 8065S** (Gorgon Halo, 192 GB unified, HIP, Linux) | off | **+4.7%** |
| **AMD Radeon 8065S** (Gorgon Halo, 192 GB unified, HIP, Linux) | on (`--mtp`) | **+6.8%** |

- **Wide-row fast MoE decode on by default:** routed-expert gate/up and down decode kernels are decoupled from the shared-memory tile budget so wider quant types (`IQ4_XS`, `IQ4_NL`, `Q5_K`, `Q6_K`, `Q8_0`) run through zero-LDS fast MoE kernels on NVIDIA CUDA and AMD HIP. On `UD-IQ1_S` with the Q8_0 `--mtp` drafter on Tesla V100, this also lifts drafted decode speed by **+3.5%** on 1 card and **+3.9%** on 3 cards with identical greedy tokens. Set `MAYA_Q4_GPU_MOE_WIDE=0` to revert to the previous path; `--repeatable` remains bit-identical to v1.2.7.

### Qwen4-35B-A3B: GPU probing, drafting parity and experimental large-GPU scaling
- **Volta and Turing (`sm_70` / `sm_75`) drafting parity fix:** fixed a pre-existing issue (since v1.2.2) where `--drafting mtp` or `--drafting on` could diverge from `--drafting off` on long answers on V100-class NVIDIA cards. Verify-window RMSNorm now runs in a single fast launch across all CUDA compute capabilities, giving identical greedy tokens for `off`, `mtp` and `on` while reducing per-step verify-window launch overhead on Ampere and newer GPUs as well.
- **Unified GPU capability probing and backend fixes:** each GPU's compute units (SMs on CUDA, CUs on HIP, Xe-cores on Intel SYCL), L2/MALL cache size, shared memory and scaling mode are probed once per device and printed at start-up. On AMD HIP, capability caches are now per-device (fixing shared static state across mixed AMD GPUs), architecture checks are family-based, and MALL budgets follow the reported cache size. On Intel SYCL, tile slab budgets follow L2 size and compute units report Xe-cores cleanly. On NVIDIA CUDA, tensor-core prompt scratch sizing adapts to free VRAM.
- **Experimental large-GPU scaling (`MAYA_Q4_GPU_SCALE`, off by default):** compute-unit-adaptive launch sizing for GPUs with more than 80 compute units (prompt GEMM tiles and L2 swizzle, Gated DeltaNet state splitting, decode projections and attention slot budgets). Ships off by default (`MAYA_Q4_GPU_SCALE=off`); set `MAYA_Q4_GPU_SCALE=auto` (activates above 80 units) or `on` to try it (compiled across all NVIDIA, AMD and Intel targets and tested in emulation; not yet run on a real >80-unit GPU here).

## v1.2.7 - 2026-12-07

Hotfix for Windows NVIDIA builds of Qwen4-35B-A3B (`maya-qwen4moe`).

### Fixes
- **Windows NVIDIA build fix for Qwen4-35B-A3B:** removed GNU-only `__builtin_memcpy` calls in `src/qwen4moe/gpu/q4k_attn_fast.h` (using the engine's portable `q4d_le16` and `q4q_ld32h` device loaders), guarded the AMD-only `ext_vector_type` typedef in `src/qwen4moe/gpu/q4k_pf_tc.h` under `#elif defined(Q4_GPU_HIP)`, and fixed an unused-local `/W4 /WX` error (`gx`) in `src/qwen4moe/gpu/q4g_qsa.cu`, unblocking `nvcc` + MSVC (CUDA 12.9 and 13.5) builds on Windows with identical token IDs and speed on NVIDIA and AMD.

## v1.2.6 - 2026-12-07

Qwen4-35B-A3B (`maya-qwen4moe`) gets faster prompt reading and decode across NVIDIA, AMD Radeon and Intel Arc, gains automatic multi-GPU layer splitting, an updated Q8_0 MTP drafter, support for four ISTA-DASLab GSQ-RCO quants, GPU picture support, faster local CUDA builds and Windows Intel runtime bundling.

### Qwen4-35B-A3B: speed on NVIDIA, AMD Radeon and Intel Arc
Measured with `./maya.sh --bench` on `UD-IQ1_S` (32K context, 8-bit KV) against v1.2.5 on the same machine. "Drafting on" compares v1.2.6 with the updated Q8_0 `--mtp` drafter (draft window 4) against v1.2.5's built-in MTP drafter (window 8).

| Hardware | Layout | Drafting | 2K prompt (tok/s) | 8K prompt (tok/s) | Decode (tok/s) |
| --- | --- | --- | ---: | ---: | ---: |
| **Tesla V100 32 GB** (CUDA, Linux) | 1 card | off | **1,926** (+13.6%) | **1,655** (+11.3%) | **94.6** (+4.8%) |
| **Tesla V100 32 GB** (CUDA, Linux) | 1 card | on (`--mtp`) | **1,860** (+14.7%) | **1,586** (+12.4%) | **124.1** (+22.0%) |
| **2x Tesla V100 32 GB** (CUDA, Linux; vs 1 card in v1.2.5) | 2 cards (`auto`) | off | **2,073** (+22.2%) | **2,138** (+43.7%) | **94.0** (+4.1%) |
| **2x Tesla V100 32 GB** (CUDA, Linux; vs 1 card in v1.2.5) | 2 cards (`auto`) | on (`--mtp`) | **1,979** (+22.0%) | **2,054** (+45.6%) | **124.1** (+22.0%) |
| **3x Tesla V100 32 GB** (CUDA, Linux; vs 1 card in v1.2.5) | 3 cards (`auto`) | off | **2,324** (+37.0%) | **2,633** (+76.9%) | **92.7** (+2.7%) |
| **3x Tesla V100 32 GB** (CUDA, Linux; vs 1 card in v1.2.5) | 3 cards (`auto`) | on (`--mtp`) | **2,256** (+39.1%) | **2,569** (+82.1%) | **123.7** (+21.6%) |
| **AMD Radeon 8065S** (Gorgon Halo, 192 GB unified, HIP, Linux) | 1 GPU | off | **1,907** (+79.3%) | **1,777** (+92.7%) | **70.7** (+25.0%) |
| **AMD Radeon 8065S** (Gorgon Halo, 192 GB unified, HIP, Linux) | 1 GPU | on (`--mtp`) | **1,809** (+76.7%) | **1,677** (+89.8%) | **106.0** (+38.8%) |
| **Intel Arc B580 12 GB** (SYCL, Windows 11) | 1 card | off (default) | **1,243** (+78.0%) | **1,123** (+118.2%) | **74.2** (+38.2%) |

- **NVIDIA:** faster prompt reading and decode on V100 (`sm_70`), with identical greedy token IDs to v1.2.5. Fast CUDA kernels are now chosen by what each card supports (compute capability and shared memory) instead of a fixed architecture check (#1567), which should bring the fast prompt and decode paths to A100 and CMP 170HX (`sm_80`) class cards and newer architectures as well (compiled across architectures and checked on V100; not run on an A100 or 170HX here).
- **AMD Radeon (Linux, HIP):** faster prompt reading and decode kernels enabled by default on Radeon GPUs.
- **Intel Arc (SYCL):** faster prompt reading and decode on Arc Battlemage (`bmg_g21`) with Level Zero as the default runtime, plus multi-Arc kernel support covering Battlemage (`Xe2+`) and Alchemist (`Xe1`, compiled and linked; not run on Alchemist hardware here).

### Qwen4-35B-A3B: multi-GPU, drafting, quants and pictures
- **Several GPUs via layer split (#1595):** `maya-qwen4moe` now splits layers across multiple NVIDIA GPUs (`--gpus`, `--layer-split auto` by default; the same split is built for AMD cards, where it is compiled and tested in emulation but not yet run on a multi-Radeon machine here) with pipelined prompt reading across cards. Setup automatically selects multiple GPUs whenever a quant does not fit on one card, fixing #1595 where multi-GPU setups ran on one card.
- **Updated Q8_0 MTP drafter (`--mtp`):** `maya-qwen4moe` now supports loading a separate MTP drafter file (`--mtp`), sharing matching embedding and output weights with the main model to save VRAM. Setup and existing installs pick up the updated 2.0 GB Q8_0 drafter (`MTP/mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf`) from Maya's repo once without re-downloading model files (unless `--qwen4moe-mtp builtin` was chosen). Default draft window is now `4` (up to 3 drafted tokens per step, with per-PC window selection under `--drafting auto`), lifting draft acceptance and decode speed with identical greedy answers.
- **Four ISTA-DASLab GSQ-RCO quants:** added support in the engine, setup picker and Models page for `GSQ-RCO-IQ2_S`, `GSQ-RCO-Q2_K_XL`, `GSQ-RCO-IQ3_XXS` and `GSQ-RCO-IQ3_S` (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`), paired with Maya's Q8_0 n-gram table (`peasantsmith/Qwen4-35B-A3B-Maya-GGUF`) loaded lazily via `--ple`.
- **Pictures on GPU backends (#1586):** image inputs (`--mmproj`) now run on GPU backends (NVIDIA CUDA, AMD HIP and Intel Arc SYCL).

### Build and Windows Intel packaging
- **Faster local CUDA builds (#1597):** `maya-qwen4moe` CUDA builds now target the machine's present GPUs by default and compile architectures in parallel (`Q4_CUDA_ARCHITECTURES=all` still builds the full release set).
- **Windows Intel runtime files:** Windows Intel SYCL builds now bundle the Level Zero runtime DLLs (`umf.dll`, `libhwloc-*.dll`, `ur_loader_shared.dll`, `ur_adapter_level_zero_v2.dll`) beside the engine so `ONEAPI_DEVICE_SELECTOR=level_zero:gpu` works out of the box.

### Issues addressed
#1595, #1567, #1597, #1586.

## v1.2.5 - 2026-12-07

Qwen4-35B-A3B gains per-request refusal ablation on CPU and GPU (NVIDIA, AMD and Intel Arc), together with fixes
across Inkling 2 Mini, DeepSeek-V4.1-Flash, Hy4-Flash, MiniMax-M3.1-Flash, pictures and Windows setup.

### Qwen4-35B-A3B: refusal ablation (new, off by default)
- **Refusal ablation on every backend** (CPU, CUDA, HIP and SYCL): turn it on with `--ablation on` in setup, the
  switch on the Models page or in Chat, or `"ablate": true` on an API request. Off by default everywhere.
- **Direction file included in setup:** setup downloads `Qwen4-35B-A3B-refusal-direction.gguf` (a few KB) from Maya's
  Qwen4 model repo (`peasantsmith/Qwen4-35B-A3B-Maya-GGUF`).
- **Unchanged when off:** requests without `"ablate": true` produce the exact same answers and speed as v1.2.4.
- **Per-conversation `--parallel` steering:** each conversation carries its own steering setting when running
  multiple conversations together.

### Fixes
- **Inkling 2 Mini: crash at start at very long context with experts in RAM (#1582).** When one expert format fit
  completely in VRAM while the other spilled to RAM (such as 960K–1M context on a 32 GB card), startup calibration
  could read an unmapped host buffer. Fixed.
- **Pictures (vision encoder): CPU fallback no longer touches the GPU (#1570).** Setting `"gpu": false` (or falling
  back to CPU when VRAM is full) now runs the vision encoder strictly on CPU without `--gpu` or CUDA env variables.
- **Windows setup: bundled Visual Studio CMake fallback (#1523).** When `cmake` is not on `PATH`, setup now falls
  back to Visual Studio's bundled `cmake.exe`.
- **Server diagnostics: engine crashes are no longer reported as out-of-RAM (#1533).** Windows access violations
  (`0xC0000005`) and Linux `SIGSEGV` exits now report as crashes instead of suggesting a lack of RAM.
- **MiniMax-M3.1-Flash diagnostics (#1556):** failed CUDA scratch allocations now name the GPU, failing CUDA call,
  and error string.
- **Qwen4-35B-A3B server startup (#1576):** stops printing a misleading multi-GPU layer-split line on multi-GPU
  machines (the engine computes on one GPU).
- **Hy4-Flash (#1355):** fixes a synchronization lock issue when combining `HY4_PP` with `HY4_STREAM_PIPE`.
- **DeepSeek-V4.1-Flash (#1555, #1549):** fixes a deadlock in diagnostic `DS4_PROF` builds on tensor-parallel
  setups, reports the failing step and CUDA error when an expert fails to load, and adds `MAYA_DS4_BAR1_GB` to set
  the BAR1 size manually.
- **Docs (#1484):** corrects the 4x V100-SXM2 + RTX 3060 README row to name the V100 NVLink 2.0 mesh.

Thanks to @woodsonl (#1570), @cobra91 (#1523), @gappoi001-droid (#1355), @yeze (#1555) and @dodamih (#1549) for
their contributions.

## v1.2.4 - 2026-12-06

Qwen4-35B-A3B gets much faster on NVIDIA RTX 30-series cards, with kernels written for them by @alesha-pro
(#1579). Nothing changes for the other models.

### Qwen4-35B-A3B: speed on NVIDIA RTX 30-series
Measured by the author on one RTX 3090 with UD-IQ4_XS and 8-bit KV, against v1.2.2.
- **Prompt reading 2.0x faster on a 2,000-token prompt and 2.3x on an 8,000-token prompt.** The grouped experts,
  the dense projections, the Gated DeltaNet layers and the prompt attention have tensor-core kernels for these
  cards, and the sparse attention's selection runs in parallel.
- **Decode 1.6x faster, and 2.2x faster with drafting.** The routed experts, the projections, the stream mixer,
  the router and the attention have decode kernels for these cards.
- **Drafting now gives the same answers as drafting off on these cards.**

### Qwen4-35B-A3B: other NVIDIA cards
- On one V100 32 GB, prompt reading is 3% faster than v1.2.3.

Thanks to @alesha-pro for this work.

## v1.2.3 - 2026-12-06

A third round of speed for Qwen4-35B-A3B on its engine, maya-qwen4moe, led by Intel Arc: prompts are now read on
the card's matrix engine and decode has its own fast kernels. Nothing changes for the other models.

### Qwen4-35B-A3B: speed
Measured with UD-IQ1_S, 8-bit KV, a 2,700-token prompt and 500 tokens out, against v1.2.2 on the same PC.
- **Intel Arc: prompt reading 2.7x faster on an Arc B580 12 GB** (Windows 11), now 516 tok/s. The dense
  projections, the grouped experts and the prompt attention run on the card's matrix engine (XMX), with a larger
  prompt batch.
- **Intel Arc: decode 35% faster, and 55% faster with drafting** (`--drafting mtp`), now 53 and 61 tok/s. Decode
  has fast kernels for the attention, the router and the experts, several tokens are taken in one launch, and the
  draft is picked on the card.
- **NVIDIA: decode 6% faster on one V100 32 GB**, with and without drafting, and prompt reading 2% faster. The
  routed experts run in fewer steps on the card and the KV cache is stored in parallel.
- **AMD Radeon (Linux): decode 6% faster with drafting** on a Radeon 8065S, with a multi-row exact GEMV.

On NVIDIA and AMD, drafting gives the same answers as drafting off.

## v1.2.2 - 2026-12-06

A second round of speed for Qwen4-35B-A3B on its engine, maya-qwen4moe: prompts are read on the cards' tensor and
matrix cores, and drafting now makes decode faster. Nothing changes for the other models.

### Qwen4-35B-A3B: speed
Measured with UD-IQ1_S, 8-bit KV, a 2,700-token prompt and 500 tokens out, against v1.2.1 on the same PC.
- **NVIDIA: prompt reading 5.4x faster on one V100 32 GB.** The dense projections, the grouped experts and the
  prompt attention now run on the tensor cores, with a larger prompt batch.
- **NVIDIA: decode 46% faster with drafting, 19% faster without.** A round's MTP drafts are now checked in one
  step on the card and cut back there, the draft is picked on the card, and the decode kernels take several
  tokens in one launch. Drafting gives the same answers as drafting off.
- **AMD Radeon (Linux): prompt reading 2.2x faster and decode 34% faster with drafting** on a Radeon 8065S, with
  matrix-core kernels for the dense projections, the experts and the prompt attention.
- **NVIDIA with experts in RAM** (an 8 GB VRAM limit on the same V100): prompt reading 20% and decode 11% faster.
- On NVIDIA and AMD, `--drafting auto` now starts with MTP drafting on.

Thanks to @Ajay9o9, whose measurements and proposals pointed the way for the drafting changes: checking a round's
drafts in one step on the card, picking the draft there, and wider loads in the exact GEMV.

## v1.2.1 - 2026-12-06

Qwen4-35B-A3B gets much faster on every build of its engine, maya-qwen4moe, and now runs on Intel Arc cards too.
Nothing changes for the other models.

### Qwen4-35B-A3B: speed
Measured with UD-IQ1_S, 8-bit KV, a 2,700-token prompt and 500 tokens out, against v1.2.0 on the same PC.
- **NVIDIA: prompt reading 6.6x and decode 5.3x faster on one V100 32 GB.** Every layer now computes on the card,
  the steps of a token are fused into far fewer launches, and prompts are read in batches (grouped expert GEMM,
  tiled attention).
- **NVIDIA with experts in RAM** (an 8 GB VRAM limit on the same card): prompt reading 2.4x, decode 4.4x faster.
- **AMD Radeon (Linux): prompt reading 2.2x and decode 2.4x faster** on a Radeon 8065S, with matrix-core kernels
  for prompt reading and decode.
- **CPU: prompt reading about 14% faster** on a Ryzen AI Max+ and 26% on a two-socket Xeon, with AVX-512 and AVX2
  expert kernels and placement per NUMA node.
- `--drafting auto` now measures on the server's first requests and keeps drafting only where it is faster on
  this PC.

### Qwen4-35B-A3B on Intel Arc (new, preview)
- **Intel Arc cards run Qwen4 on the GPU**, on Windows and on Linux. The setup and the picker choose it on an Intel
  PC: `./maya.sh --setup --model qwen4` (Windows: `START-MAYA.bat --model qwen4`).
- Measured on an Arc B580 12 GB, Windows 11, UD-IQ1_S: prompt reading 198 tok/s, decode 37 tok/s.

### Fixes
- **Qwen4 no longer stops with "q4g_ctx: out of memory on device 0"** when the setup's suggestion did not fit the
  card (#1559): the setup now counts what the engine really maps on a card and the whole file set, `--gpus` and
  `--reserve-gb` are honoured, and a start that does not fit moves the experts down a tier (RAM, then SSD)
  instead of ending. Thanks to the four reporters.
- On NVIDIA and AMD the exact path of the Qwen4 engine now matches the CPU's answers on the real model.

## v1.2.0 - 2026-12-05

Qwen4-35B-A3B arrives on Maya with an engine of its own, maya-qwen4moe. It runs on NVIDIA cards from the V100 on,
AMD Radeon (Linux) and on the CPU, on Linux and Windows, and every unsloth GGUF quant of it is in the picker. Nothing changes for
the other models.

### Qwen4-35B-A3B (new)
- **In the picker with all 23 of unsloth's GGUF quants**, from UD-IQ1_S (21.3 GB) to BF16. The setup suggests the
  largest one that fits this PC's GPUs with room for a 256K context. `./maya.sh --setup --model qwen4` (Windows:
  `START-MAYA.bat --model qwen4`); a quant by name with `--model qwen4-ud-q4_k_xl`.
- **The drafter, the n-gram table and the vision projector come from Maya's own repo**
  ([peasantsmith/Qwen4-35B-A3B-Maya-GGUF](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-Maya-GGUF)).
- **On NVIDIA and AMD GPUs this is a preview**: answers there can differ slightly from the CPU's.
- **Runs where the memory is**: the experts that don't fit in VRAM stay in RAM and are read in place, and when RAM is
  short too, they are read from the SSD. A PC without a supported GPU computes on the CPU.
- **8-bit KV cache on the GPU** by default, so long contexts fit in less VRAM.
- **The n-gram table stays on the SSD**: the engine reads only the rows each token needs and never loads the table
  into RAM or VRAM.
- **Drafting with the model's own MTP block and n-gram lookup**: `--drafting mtp`, `lookup` or `both`. Same answers
  with drafting on and off.
- **Pictures in chat** (the vision part computes on the CPU for now), **tool calls**, thinking on or off, and saved
  conversations that resume where they stopped.

### The Qwen4 engine's licence
- The Qwen4 engine's folders (`src/qwen4moe`, `tests/qwen4moe`, `tools/qwen4`, `docs/qwen4moe`) carry the
  **Project Maya Attribution License 1.0**. It is MIT plus one condition: anyone who ships this engine credits
  Project Maya prominently (in their README's first section, their app's About or `--version`, and their release
  notes), not only in a licence file. The rest of Maya stays under MIT, unchanged.
- `maya-qwen4moe --version` prints the notice, `--licence` prints the licence in full.
- Engine pull requests now carry a contributor checkbox (CONTRIBUTING.md).

## v1.1.94 - 2026-12-04

Hy4-Flash now runs on Intel Arc cards, on Windows and on Linux through WSL2, with drafting. Inkling 2 Mini on Intel
decodes faster after long prompts, and GLM-5.3-Flash gives the same answer on every start on splits of three or more
GPUs. Plus fixes for Inkling 2, DeepSeek-V4.1 and GLM, and community PRs, most new behaviour behind switches you turn on
yourself. With every new switch off, answers on NVIDIA and AMD cards are the same as in v1.1.93 in all our checks, except
GLM on splits of three or more GPUs and Inkling 2 requests with a small `max_tokens` (see below).

### Hy4-Flash on Intel Arc (experimental)
- **Hy4-Flash Maya-XS runs on one discrete Intel Arc card, on Windows and on Linux through WSL2.**
  `START-MAYA.bat --backend intel --model hy4-flash-maya-xs` (Windows) or
  `./setup.sh --backend intel --model hy4-flash-maya-xs` (WSL2) sets it up; files you already have are used with
  `--model-dir`. Text only for now (pictures and the MTP block are not run on Intel GPUs yet).
- **Drafting with the size's DFly2 drafter**: `--drafting auto` measures it on the first start and keeps it where it
  pays. Same answers with drafting on and off.
- **Speed on an Arc B580 (12 GB) with 64 GB of RAM, Maya-XS, 16K context, measured with `--bench`:**
  - Windows: decode 9.8 tokens/s, prompt reading 196 tokens/s on a 2K-token prompt and 197 on an 8K-token prompt;
    with drafting, decode 11.6 tokens/s.
  - WSL2 (55 GB of RAM given to Linux): decode 10.4 tokens/s, prompt reading 140 (2K) and 145 (8K) tokens/s; with
    drafting, decode 12.7 tokens/s.
- **The first start measures this PC** (how to route a prompt's experts, whether drafting pays) and remembers it, so
  it can take up to ten minutes once; later starts skip it.
- **Under WSL2 the setup copies the model and its drafter from a Windows drive to the Linux disk**, as for
  GLM-5.3-Flash.
- **Answers on Intel can differ slightly from the same model on an NVIDIA card**: same weights, sums done in another
  order. In our checks the difference is inside what NVIDIA cards show between their own settings.

### Inkling 2 Mini on Intel: faster decode after long prompts (#1513)
- **A new attention kernel on Intel GPUs, on by default: decode after long prompts is faster on an Arc B580, on Windows
  and on WSL2**; prompt reading is unchanged. Answers can differ slightly from v1.1.93's
  (the kernel adds its sums in another order); in our checks they stayed correct and on topic. `IK2_XE_ATTN=4` gives
  v1.1.93's kernel and its answers exactly. NVIDIA and AMD builds are unchanged. Thanks @harisraharjo.

### GLM-5.3-Flash: the same answer on every start on GPU splits
- **On splits of three or more GPUs, the same request now gets the same answer on every start**, with MTP or DFlash2
  drafting. Before, the first answers of a start could differ from start to start. These answers can differ from
  v1.1.93's; `MAYA_GLM_WIN_PROV=0` gives v1.1.93's behaviour. One GPU + RAM and two-GPU splits are unchanged (same
  answers as v1.1.93). Same speed in our `--bench` checks.

### Fixes
- **Inkling 2, AMD: a ROCm whose BLAS library refuses a call no longer stops the start (#1514).** The drafter's setup
  step no longer needs that library call, and if the library still refuses one while the drafter loads, Maya starts
  without drafting and says so in one line. Same answers either way.
- **Inkling 2: requests with a small `max_tokens` now keep room for the answer (#1397).** With no thinking budget set and
  `max_tokens` of 1024 or less, part of the limit is held for the answer, so a short JSON request no longer comes back
  empty. Answers to such requests can differ from v1.1.93's; larger limits are unchanged.
- **Inkling 2: the session cache picks up resumed and branched conversations (#1497).** A cached session keeps a few
  earlier points of the conversation; a request that leaves it before its end goes back to the latest point it shares
  and reads only the rest. Needs `IK2_SESSION_CACHE_GB`, as before; same answers.
- **The server no longer blames RAM when an engine stops with an error of its own (#1306)**; it shows the engine's
  message.
- **GLM-5.3: after a thinking budget closed the thinking, the model's own second `</think>` in the answer ends the
  thinking there (#1286, on by default)**, so the text before it goes to the reasoning, not the answer.
  `MAYA_LATE_CLOSE=0` turns it off.
- **GLM: tool calls whose arguments carry raw GLM markup for parameters the tool does not declare are refused as errors
  (#1412)** instead of being passed on. Thanks @jorphex.
- **GLM: prompts with pictures reuse the conversation before the picture (#1334)**, so a changed last message no longer
  reads the whole chat again. Thanks @jon-nielsen.
- **DeepSeek-V4.1: thinking that goes on after an early close goes to the reasoning, not the answer (#1392, on by
  default).** The first part of each answer (up to 400 characters) is held back a moment for this, so a
  streaming client sees it arrive in one piece. `MAYA_THINK_RECLOSE_HOLD` sets the size; `0` turns it off.
- **DeepSeek-V4.1: a CPU worker pool runs one caller's batch at a time (#1421)** and logs one line if two ever meet.
- **Hy4-Flash `--tp`: three thread-safety fixes, one of them a deadlock at the first dispatch (#1371).** Same answers.
  Thanks @oscarlius.
- **Build: a plain `cmake` with no CUDA architecture named builds for this PC's own GPUs (#1241)**; a named
  architecture or a `CUDAARCHS` environment variable still wins. The setup, Docker and CI name theirs, so they are
  unchanged. Thanks @ClintMoody.

### Faster
- **Hy4-Flash decode on two cards with `--tp 2`: +3-4%, same answers (#1310, #1312, #1316)**, from work spread over more
  of the GPU (`HY4_HC_SPLIT=0` / `HY4_RMS_SPLIT=0` turn the first two off). Measured with `--bench` on two V100s; one
  GPU with drafting is level. Thanks @merbanan.

### Opt-in switches (off by default; with them off nothing changes)
- **`MAYA_GLM_ROLE_STOP=1` (#1474)**: a GLM answer also ends on a generated `<|assistant|>` or `<|system|>` token, so
  the answer is not written a second time. Engine and server; also accepted in the run config's `env`. Thanks
  @kaichri.
- **`IK2_CHECKPOINTS=N` (#1396)**: while Inkling 2 reads a long prompt it keeps a point every N tokens or more (the
  latest 4), so an edited tail goes back to the last point before the edit, also from the session cache.
- **`IK2_LEND=1` and `--kv-streaming on` on two or more GPUs (#1482)**: Inkling 2's KV lending and KV streaming on
  multi-GPU splits, plus a fix for multi-chunk KV streaming. One GPU is unchanged. Thanks @Cass67.
- **`--layer-split N0,N1,...` for Ling (#1369)**: set each GPU's layer count by hand. Thanks @cobra91.
- **`MAYA_LING_RAM_HEADROOM_GB` (#1326)**: the RAM Ling's engine leaves for the system. Thanks @Ajay9o9.
- **`HY4_MTP_Q4K=1` now counts the smaller rounded MTP block at its real size (#1498)**, so the VRAM it frees holds
  routed experts. Thanks @ErikOHiggins.
- **`DS4_INDEX_TC=1` on NVIDIA logs which indexer kernel each GPU picked (#1365).** Thanks @rohan-patra.

### Other
- **DeepSeek-V4.1: a progress line as soon as a read starts, saying how much of the prompt was already held (#1351)**,
  so clients and the dashboard show what is really left to read. Thanks @mgabor3141.
- **docs/DGX_SPARK.md: the Maya-S v2 pack's MTP block, described as the engine uses it (#1452).** Thanks @atakann.
- **README speed table: two GLM-5.3-Flash rows from users' `--bench` reports**: 2x A30 (#1517, thanks @privat) and a
  Quadro P5200 laptop (#1440, thanks @Haukr777).
- **New settings** (docs/SETTINGS.md): the switches named above.

### What we did not run
- Hy4-Flash on Intel: tested on one Arc B580 only (Windows and WSL2).
- #1513: Intel Arc B580 only (Windows and WSL2).
- GLM steady answers: run on three NVIDIA GPUs; Windows and AMD / Intel splits built but not run.
- #1514: the reporter's ROCm nightly is not on our PCs; checked by making the BLAS call fail on purpose.
- #1241 with CUDA 13 (we build with CUDA 12.4).
- DeepSeek-V4.1 changes (#1392, #1421, #1351, #1365): built and tested by unit and stress tests, not with the model.
- #1498 with the switch on (our test model has no MTP block).

## v1.1.93 - 2026-12-03

GLM-5.3-Flash now runs on Intel Arc cards, on Windows and on Linux through WSL2, and a new Token usage page in
Settings shows every token Maya read and wrote. Many community PRs land too, most of them as switches you turn on
yourself. With every new switch off, answers on NVIDIA cards are the same as in v1.1.92 in all our checks, except
DFlash2 drafting on one GPU + RAM (see GLM-5.3-Flash).

### GLM-5.3-Flash on Intel Arc (experimental)
- **GLM-5.3-Flash Maya-XS runs on one discrete Intel Arc card, on Windows and on Linux through WSL2.**
  `START-MAYA.bat --backend intel --model glm-maya-xs` (Windows) or `./setup.sh --backend intel --model glm-maya-xs`
  (WSL2) sets it up; files you already have are used with `--model-dir`. What does not fit in the card's VRAM and your
  RAM is read from the SSD while it answers, so it starts on any PC with the disk space; it is faster with more RAM.
  Text only, one conversation at a time, no drafting yet.
- **Speed on an Arc B580 (12 GB) with 64 GB of RAM, Windows: decode 8.9 tokens/s, prompt reading 236 tokens/s on a
  2K-token prompt and 391 tokens/s on an 8K-token prompt.** Measured with `--bench`, Maya-XS, 32K context, oneMKL
  installed.
- **Under WSL2 the setup copies the model to the Linux disk and tells you how to give Linux more RAM.** Files on a
  Windows drive (/mnt/c) read much more slowly from Linux, so the setup offers to copy them to the models folder on the
  Linux disk (yes by default). WSL2 gives Linux half of the PC's RAM unless `.wslconfig` says otherwise; the setup
  prints the line to add. On Linux the prompt's CPU lane is off by default (`MAYA_GLM_PREFILL_CPU=1` turns it on).
- **Answers on Intel can differ slightly from the same model on an NVIDIA card**: same weights, sums done in another
  order. In our checks the difference is inside what NVIDIA cards show between their own settings.
- **Setup under WSL2: no false "spinning hard disk" warning** (WSL2's virtual disk reported itself as a hard disk).
- Inkling 2 Mini on Intel is unchanged.

### Token usage page
- **Settings > Usage > Token usage** shows every token Maya read and wrote, and how much came from the cache. View
  today, the last 7 or 30 days, or everything; a chart shows each day's web chats and API clients, and a table splits
  the totals by model and by client. Start over sets it back to 0 (the savings page keeps its own count). Counts are
  stored beside your configs; no prompts, no addresses.

### GLM-5.3-Flash
- **Decode steps are leaner by default fused DFlash2 drafting steps run as one CUDA graph (#1443),
  faster GEMV, hc and fetch kernels (#1445) and a route kernel that can use 16 scratch slots (#1402, opt-in
  `MAYA_GLM_WIN_SCRATCH_16=1`).** Decode with DFlash2 on one GPU + RAM was 3% faster in our test. Same answers as v1.1.92 in our checks on NVIDIA and on an AMD Radeon 8065S, except that with DFlash2 on one GPU + RAM
  the expert pool can hold one expert fewer, which can change those answers slightly. Thanks @Maxrio9.
- **The verify window's work is shared out better (#1441, default) and can be batched (#1427, opt-in
  `MAYA_GLM_WIN_FETCH_BATCH`, `MAYA_GLM_WIN_FETCH_OVERLAP`), with a fused KDA step (#1425, `MAYA_GLM_WIN_KDA_FUSED`),
  CPU-lane pinning on one-socket PCs (#1446, `MAYA_GLM_CPU_PIN_1S`, `MAYA_GLM_X3_OVERSUB`) and host snapshots for
  `--parallel` (#1496, `MAYA_GLM_MULTI_HOST_SNAP`).** Thanks @Maxrio9.
- **Prompt reading on newer cards:** a one-pass DSA indexer on RTX 30/40/50 cards with 99 KB of shared memory a block
  (#1485; cards with more keep the larger kernel), opt-in tensor-core prompt attention on sm_80+ (#1490,
  `MAYA_GLM_PREFILL_ATTN=mma64`; it can change answers), and opt-in TF32 /
  BF16 tensor-core products (#1492, `MAYA_GLM_SGEMM_TF32`, `MAYA_GLM_PREFILL_BF16_TC`; they can change answers).
  Thanks @Maxrio9. We have no sm_80+ card: these ran on the author's cards.
- **Opt-in: a smaller prompt prestage on one GPU + RAM (#1493, `MAYA_GLM_PRESTAGE_PROP=1`): +41% prompt reading on
  2K-token prompts in our test with one GPU + RAM** (answers can change; off by default). `MAYA_GLM_PREFILL_CPU_BASE`
  tunes the CPU lane's share. Thanks @Maxrio9.
- **Opt-in: the CPU lane's row cost timed on your CPU (#1500, `MAYA_GLM_PREFILL_CPU_ROW_TIMED=1`).** Thanks
  @PrimusInterParis.
- **Opt-in: an answer reserve for thinking budgets (#1476, `MAYA_GLM_ANSWER_RESERVE`)**: when a request's thinking
  budget would use up `max_tokens`, part is kept for the answer. It works for every model with a thinking budget,
  Inkling 2 included. Thanks @kaichri.
- **The verify-window commit code is shared by DFlash2 and MTP (#1475 follow-up).** Thanks @kaichri.
- **GLM link mode with a discrete AMD helper card beside an NVIDIA lead (#1275; `MAYA_GLM_HELPER_REG_DISCRETE=1`
  registers the helper's RAM tier, for an A/B).**
  Checked on two NVIDIA cards standing in for the pair; we have no NVIDIA + Radeon PC, so please report in #1275.
  Thanks @router0mail.

### DeepSeek-V4.1
- **Opt-in decode switches for two-card groups (#1388, #1461, #1462, #1463, #1464, #1472): `MAYA_DS4_MOE_LATE_PART`,
  `MAYA_DS4_HC_MSN`, `DS4_ROUTE_WARP`, `MAYA_DS4_X_EARLY`, `DS4_PUB_FOLD`, `MAYA_DS4_KV_ONE`, `MAYA_DS4_FIN_FOLD`,
  `MAYA_DS4_ATTN_PF`, `MAYA_DS4_LATE_POST`, `MAYA_DS4_AR_POST`; `DS4_ROUTER_ROWS=2` now covers the router pair
  too.** With
  `MAYA_DS4_MOE_LATE_PART=1` and the attention read-ahead or the fused all-reduce, decode was 6-7% faster on two cards
  in our test. `MAYA_DS4_MOE_LATE_PART` changes answers slightly (the sums are added in another order); the others give
  the same answers. Thanks @pepuscz.
- **Expert copies: the staging buffer is reused in a safer order, which can shorten long waits on AMD cards
  (#1382).** Thanks @LostVector.
- **DeepSeek helper mode with a discrete AMD lead card (#1278)**, which also fixes a hang in helper mode when the
  lead card cannot hold every expert. Checked on two NVIDIA cards standing in for the pair; please report in #1278. Thanks @router0mail.
- **On PCs with two or more NUMA nodes, prompt readers run on the GPU's own node (#1477, on by default)**; same
  answers. Thanks @yeze.
- **Opt-in pipelined decode across a layer split (#1467, `MAYA_DS4_PIPE=1`, with `--threads off` and `--tp 1`).**
  Thanks @danielwoz.
- **`DS4_PROF=1` now reports each decode window (#1479).** Thanks @yeze.

### EXL3
- **Faster EXL3 decode and prompt kernels on sm_80+ cards (#1442, #1486), a new 6-bit decode kernel on by default on
  RTX 50-series cards (#1494; `MAYA_EXL3_MV12_OPT=1` for other sm_80+ cards), an opt-in FP16 weight cache for GLM
  EXL3 prompts (#1487, `MAYA_GLM_PREFILL_W16_CACHE=1`, can change answers), and a CPU check for the AVX-512 VBMI2
  path (#1438).** Same outputs as v1.1.92 on the cards we have; the speed-ups were measured by the author on a
  Blackwell card (sm_120). Thanks @Maxrio9.

### Other
- **Vision: the image encoder can run on a card you choose (#1050, `"vision": {"gpu": <n>}`).** Thanks @acs48.
- **New settings** (docs/SETTINGS.md): the new switches named above.

### What we did not run
- GLM-5.3-Flash on Intel: tested on one Arc B580 only (Windows and WSL2).
- Blackwell / sm_80+ kernels (#1442 #1485 #1486 #1490 #1492 #1494): built and checked for same outputs where our
  cards can run them; their speed-ups come from the authors' cards.
- NVIDIA + Radeon pairs (#1275, #1278): run on two NVIDIA cards standing in.
- #1467 with `--parallel` on cards that hold every expert in VRAM (the author's setup).

## v1.1.92 - 2026-12-02

Fixes for crashes and load stops reported by users: Ling-3.2-air with drafting on one card, Hy4-Flash drafting on AMD Radeon cards, Inkling 2 and GLM-5.3-Flash loads on Windows with NVIDIA cards, and Intel Arc A-series cards on Linux. Answers on paths that already worked are the same as in v1.1.91. Nothing to switch on.

- **Fix: Ling-3.2-air with drafting no longer stops with "an illegal memory access" on one card whose experts do not all fit in VRAM (#1398).** The draft step's experts are larger than the main model's in Maya-S, and a long answer could overrun the space set aside for copying them. We reproduced the crash on a Tesla V100 and checked that the fix runs clean with the same answers, with drafting on and off.
- **Fix: Hy4-Flash drafting (DFly2) no longer crashes on AMD Radeon cards (#1384).** Since v1.1.84 the first drafting step ended with a GPU fault (HSA 0x1016) on every Radeon card. We checked the fixed GPU code on a Radeon 8065S; we have not run a Hy4-Flash model on a Radeon card, so please tell us in #1384 how it goes. NVIDIA cards run exactly the same code as before.
- **Fix, not yet confirmed on Windows: GLM-5.3-Flash and Inkling 2 Small loads on Windows with an NVIDIA card no longer ask Windows to lock right up to its limit (#1366, #1378).** Windows sometimes refused a lock just under the limit it reports, which left the card unusable. The engine now keeps a margin under that limit, and if Windows still refuses, it locks less and goes on instead of stopping. `MAYA_GLM_RAM_GB` and `IK2_PIN_CAP_GB` still set it by hand. This is compiled and unit-tested on Windows; we have no Windows PC with an NVIDIA card and have not run it there.
- **Inkling 2 with `--gpus 2` on Windows with NVIDIA cards: the second card gets its experts before the rest is locked in RAM, so the experts it holds take no RAM (#1381).** Not run by us on Windows with NVIDIA cards. Thanks @cobra91.
- **Intel Arc A-series cards (A770, A750 and others) on native Linux: Inkling 2 Mini loads and runs without settings by hand (#1481).** These cards refuse one memory allocation above 4 GB, so the engine now splits a large one into pieces, and it sets the driver's faster kernel submission and the A-series' own kernel settings by itself (`IK2_ARC_TUNE=0` turns the kernel settings off). We have no A-series card: this is tested on an Arc B580 only (same answers and speed as v1.1.91 on Windows and WSL2), so please post your `--bench` line in #1481. A-series cards on Windows and WSL2, and B-series cards, are unchanged.
- **Fix: GLM-5.3-Flash, a new prompt stopped while it was still being read no longer leaves the previous conversation with a wrong saved state (#1335).** Thanks @rushisan.
- **Fix: GLM-5.3-Flash with drafting, an answer stopped or paused inside a drafting step keeps its saved state, so continuing it does not read the whole prompt again (#1475).** Thanks @kaichri.
- **Fix: requests sent at the same moment right after the server starts no longer fail with an error 500 (#1466).** Thanks @danielwoz.
- **README: three user speed reports added.** Thanks @atakann (#1430), @danexpo (#1481) and @pavelrzn (#1484).
- **New settings** (docs/SETTINGS.md): `IK2_ARC_TUNE`, `IK2_SPLIT_EARLY`; for tests: `MAYA_SYCL_MAX_ALLOC_MB`.

## v1.1.91 - 2026-12-02

Inkling 2 runs much faster on AMD Radeon graphics. On a Radeon 8065S (Ryzen AI Max+ PRO 495, 192 GB of memory, Linux) Inkling 2 Small writes answers at 27.1 tok/s instead of 16.6 and reads prompts at 413 tok/s instead of 347; Inkling 2 Mini writes at 63.6 tok/s instead of 51.0. The answers of our tests are the same as before. Nothing to switch on.

- **Inkling 2 Small on AMD: decode 16.6 -> 27.1 tok/s (+63%) with drafting, the default.** The model's experts and its drafter now run on GPU code written for Radeon, and the engine decides how far to trust each draft from how sure the drafter is of it. With drafting off: 15.2 -> 19.1 tok/s (+25%).
- **Inkling 2 Small on AMD: prompt reading 347 -> 413 tok/s on a 2K-token prompt (+19%) and 335 -> 406 tok/s on an 8K-token prompt (+21%).** A long prompt's experts are worked through in larger pieces, and the attention step fetches what it needs earlier.
- **Inkling 2 Mini on AMD: decode 51.0 -> 63.6 tok/s (+25%) with drafting, the default; prompt reading 1,244 -> 1,349 tok/s on a 2K-token prompt (+8%) and 1,132 -> 1,231 tok/s on an 8K-token prompt (+9%).** Mini's experts (NVFP4) and its drafter got the same Radeon code.
- **How we measured.** `./maya.sh --bench`, v1.1.90 against v1.1.91 in alternated rounds, on one PC: AMD Ryzen AI Max+ PRO 495 with its Radeon 8065S and 192 GB of unified memory, Linux. Inkling 2 Small: the IQ1_S-mix file at 128K context. Inkling 2 Mini: the Maya-L file at 64K context. Default settings. Every answer of the test is identical to v1.1.90's, with drafting and without. The new expert code covers IQ1_S, IQ2_XXS and NVFP4 experts on the Radeon cards the engine runs on (RDNA 3 and newer); we have not measured other cards, other files, or Windows with a Radeon card.
- **Inkling 2 Small: short prompts answer sooner on AMD.** A question of a few lines now goes through the Radeon code too, so the first text of the answer arrives much sooner.
- **Inkling 2 drafting: the engine now sizes each drafting step from the drafter's own confidence.** On NVIDIA and Intel cards a start begins as in v1.1.90 and the new rule takes over once it has learned from your first answers. Inkling 2 Small with drafting: about 10% faster decode on our three-card NVIDIA server, same answers. `IK2_DRAFT_CONF=0` keeps v1.1.90's rule.
- **Inkling 2 Mini on an NVIDIA card it does not fit: the part that runs on the CPU now sizes itself to your CPU.** The engine tries several numbers of CPU threads on your own answers and keeps the smallest that is as fast as the best; the CPU workers no longer all read the same block, and the lane gives CPUs back while other programs are busy. With our NVIDIA server held to 6 CPU cores and 10 GB of VRAM (Linux, drafting off) we measured about 20% faster decode, same tokens. The Windows build has the same code; we have not run it there. `IK2_LANE_THREADS` still sets it by hand, `IK2_LANE_TUNE=0` switches the trial off.
- **Fix, Inkling 2 with thinking off: the answer's first words show as soon as they are written.** Since v1.1.86 the first line of an answer was held back until its line break; now it is held only while it still looks like a reasoning note.
- **Follow-up to #1378, not yet confirmed on Windows: Inkling 2 Small on Windows with an NVIDIA card should no longer stop at load when Windows will not lock more memory.** The engine now reads how much Windows lets it lock, locks only that much and reads the other experts from the model files. On Linux, with a limit set by hand, this path loads and gives the same tokens; the Windows build compiles, and we have not run it on Windows.
- **Fix: forcing the expert order (`IK2_TIER_ORDER`) no longer switches off the recent-experts feature.**
- **New settings** (docs/SETTINGS.md): `IK2_LANE_TUNE`, `IK2_LANE_WAIT`, `IK2_DRAFT_CONF`, `IK2_DRAFT_START`, `IK2_DRAFT_LEARN`; opt-in: `IK2_DRAFT_REUSE`, `IK2_DRAFT_REST`, `IK2_SPEC_LOG`, `IK2_PIN_KEEP_RAM`, `IK2_PIN_BUDGET_GB`.

## v1.1.90 - 2026-12-02

Maya now runs on Intel Arc graphics cards (preview): Inkling 2 Mini on a discrete Arc card, on Windows and on Linux through WSL2. On an Arc B580 with 12 GB of VRAM it writes answers at 34.2 tok/s and reads a 2K-token prompt at 1,119 tok/s on Windows. Also in this release: an opt-in prompt kernel for AMD Instinct MI300 / MI350 cards from the community.

- **Intel Arc support (preview): Inkling 2 Mini runs on discrete Intel Arc cards.** A-series and B-series cards with 8 GB of VRAM or more, one card, on Windows and on Linux through WSL2. We tested it on one card, an Arc B580 with 12 GB of VRAM. Other Arc cards have not been run by us yet: if you have one, please post your `--bench` line or tell us how it went in an issue. Thanks to X user `@_vkaku`, who supplied the Arc B580 this was developed and measured on.
- **Speed on the Arc B580 (12 GB VRAM), Windows: decode 34.2 tok/s, prompt reading 1,119 tok/s on a 2K-token prompt and 1,043 tok/s on an 8K-token prompt.** Measured with `--bench`, the Maya-L model file, a 32K context, with oneMKL installed. The part of the model that does not fit in VRAM is kept in RAM (about 8.5 GB on this 12 GB card at a 32K context; 32 GB of RAM or more is the comfortable size).
- **Speed on the same card on Linux through WSL2: decode 33.3 tok/s, prompt reading 889 tok/s on a 2K-token prompt and 847 tok/s on an 8K-token prompt.** The same `--bench`, model file, context and oneMKL.
- **On Windows with an Arc card, the parts of the model kept in RAM are fetched while the card goes on working with the parts it already holds.** It is on by default there, gives the same answers, and the Windows decode figure above includes it; `IK2_HFETCH=0` switches it off (see docs/SETTINGS.md).
- **Setup finds the Arc card by itself.** On a PC with a discrete Arc card and no NVIDIA card or supported AMD card, `START-MAYA.bat` (Linux: `./setup.sh`) picks the Intel engine and Inkling 2 Mini, compiles the engine and starts; `--backend intel` asks for it by name. PCs with an NVIDIA card or a supported AMD card are set up exactly as before, and nothing for Intel is downloaded or compiled there.
- **What to install first.** Maya compiles its Intel engine on your PC with Intel's own compiler, which comes from Intel's installer (tested with the 2026.2 line):
  - Windows: Visual Studio Build Tools 2022 or 2026 with "Desktop development with C++", and Intel's oneAPI Base Toolkit offline installer with two components ticked: "Intel oneAPI DPC++/C++ Compiler" and "Intel oneAPI Math Kernel Library" (oneMKL). It is one download for both.
  - Linux (Ubuntu under WSL2), from Intel's apt repository: `sudo apt-get install --no-install-recommends intel-oneapi-compiler-dpcpp-cpp-2026.2 intel-oneapi-mkl-sycl-devel-2026.2`, with the GPU runtime packages `intel-opencl-icd libze-intel-gpu1 libze1`.
  - Setup checks for the compiler and for oneMKL and says what is missing.
- **For full prompt-reading speed, install oneMKL together with the compiler: it comes from the same Intel installer (Linux: the same apt command), so there is no extra step.** With oneMKL installed next to the compiler, prompt reading runs on the card's matrix engines (the figures above). oneMKL is optional and comes only from Intel's own installer: Maya downloads and ships nothing of Intel's. Without it, Maya runs the same model on its own kernels, and setup tells you how to add oneMKL later; run setup again afterwards and it is picked up. A first setup took about 5 minutes on Windows and about 3 under WSL2 on our PC, with the model already downloaded.
- **Preview limits.** Inkling 2 Mini only - other models on Intel: not yet. Text only (no pictures yet), plain decoding (no drafting yet), one GPU, one conversation at a time. If you point setup at a model folder you downloaded yourself, add `--model inkling-2-mini`. Integrated Intel graphics are not supported: Maya needs a discrete Arc card. Linux without WSL2 has not been tested yet.
- **Answers on Intel can differ slightly from the same model on an NVIDIA card, and between a setup with oneMKL and one without**: the same model and weights, with the sums done in a different order.
- **AMD Instinct MI300 / MI350 (experimental): a matrix-core kernel for GLM prompt attention, off by default**; switch it on with `MAYA_GLM_PREFILL_ATTN=mfma`. Measured by its author on an MI350P; not run on an MI300 and not run by us (we have no such card). Thanks @zehm (#1048).
- **Fix: the GLM-5.3-Flash engine builds on Pascal cards (GTX 10 series, Tesla P4 / P40) again (#1431).** Since v1.1.86 the build stopped with a compile error on these cards. We built the fixed engine on a Tesla P4; we did not run a model on it. Thanks @Haukr777 for the report and the patch.
- **Fix: the Hy4-Flash engine compiles on Windows with an AMD card (#1368).** It did not build there from v1.1.84 to v1.1.89. We built the fix on Linux with an AMD card and compiled it on Windows with an NVIDIA card; Windows with an AMD card itself was not built by us (we have no such PC), so please tell us in #1368 how it goes. Thanks @zeppelin-24 for the report and @thomas9120 for building this fix on a second PC.
- **Part-fix: Inkling 2 Small stopping at load on Windows with an NVIDIA card (#1378).** Where Windows will not lock in RAM the part of the model that stays outside VRAM, the load stopped with "the VRAM tier is too small for the cache path". The load now reads Windows' limit first and plans the VRAM for that case from the start (`IK2_TIER_CACHE_MIN=0` gives the old plan). This is compiled on Windows only - we could not run this model on Windows - and it may not cover every case: if you were affected, please update and post your load log in #1378.
- **README: four user speed reports added.** Thanks @Thymos2027 (#1170), @gappoi001-droid (#1356), @PurPotato (#1383) and @ByteJuggler (#1429).

## v1.1.89 - 2026-12-01

Inkling 2 Mini decodes much faster on graphics cards that cannot hold the whole model: +46% to +74% on PCs that fetch the missing experts over PCIe and +18% to +28% on PCs that compute them on the CPU, with the same tokens as v1.1.88 in our runs; and the web page's three.js starter idea is now a complete scene.

- **Inkling 2 Mini on a card that cannot hold the whole model, on PCs that fetch the missing experts over PCIe: decode +74% on a 10 GB layout and +46% on an 8 GB layout against v1.1.88**, with the same tokens as v1.1.88. Measured with `./maya.sh --bench` on one NVIDIA card limited to 10 GB and to 8 GB of VRAM, context 51,200, drafting off, with the engine set to fetch over PCIe (`IK2_LANE=0`). More of the experts a conversation needs now stay in VRAM. On by default on Linux and on Windows with one NVIDIA GPU, from a PC's second start on, for plain decoding of one conversation at a time (not with drafting or KV streaming in use on that card). On Windows the engine first checks that the experts this keeps pinned in RAM fit Windows' limit for the engine and the free RAM; where they do not, it says so in one line and starts as it did before. On AMD cards it is a pair of settings, `IK2_RECENT=1` and `IK2_WLEND=1`, that we have not run there yet. `IK2_RECENT=0` and `IK2_WLEND=0` switch them off.
- **Inkling 2 Mini on PCs that compute the missing experts on the CPU: decode +28% on an 8 GB layout and +18% on a 10 GB layout against v1.1.88**, with the same tokens, in the same `--bench` runs on a two-socket PC. The CPU kernels for the default model file's experts are faster on AVX-512 and on AVX2 CPUs, and on Linux PCs with two or more CPU sockets the experts held in RAM are now spread over the sockets. A one-socket PC gets the faster kernels alone, so a smaller gain. `IK2_LANE_NUMA=0` switches the spreading off.
- **Where the whole model fits in VRAM nothing changes**: same tokens and the same speed as v1.1.88 in our run.
- **Fix: on PCs that compute the missing experts on the CPU, the first start of Inkling 2 Mini decoded slower than every later start.** The first start is now as fast as the next.
- **Not tested here:** RTX 30, 40 and 50 cards (our measurements are from one older NVIDIA card limited to 8 GB and 10 GB) and Windows, where the new code is compiled but not run: we have no Windows PC with an NVIDIA card. If you run Inkling 2 Mini on an 8 to 12 GB card, on Linux or on Windows, please post your `--bench` line.
- **New settings**, described in docs/SETTINGS.md: `IK2_RECENT`, `IK2_WLEND`, `IK2_KEEP_EST`, a wider `IK2_LANE_NUMA`, and an experimental `IK2_HEADROOM_MB` for cards with memory to spare (read its row before using it).
- **Web page:** the three.js starter idea now asks for a complete scene - Neptune with its rings and moons, which you can rotate and zoom.

## v1.1.88 - 2026-12-01

GLM-5.3-Flash decodes about 8% faster on one GPU with part of the model in RAM and keeps its CUDA graphs with the DFlash2 drafter loaded; EXL3 gets updated GPU kernels and a bit-exact CPU kernel for AVX-512 VBMI2; DeepSeek gets an opt-in for two-GPU pairs with a small BAR1 and no longer reads a whole prompt again after a stopped read; and eight community PRs.

- **GLM-5.3-Flash on one GPU with part of the model in RAM: decode about 8% faster than v1.1.87** in our `./maya.sh --bench` run (Maya-S, one GPU). GLM now keeps more of its experts in VRAM where the model does not fit there whole. On such a layout the answers can differ from v1.1.87's; they are the same from run to run. Where every expert is in VRAM nothing changes (#1347).
- **GLM-5.3-Flash with the DFlash2 drafter (NVIDIA): the decode layers keep their CUDA graphs.** Loading the drafter used to switch the graphs off for every layer. The answers are the same with the graphs on or off. `MAYA_GLM_KDA_GRAPH=0` switches the graphs off (#1403).
- **EXL3: updated GPU kernels for RTX 30 and newer NVIDIA cards and for AMD**, with settings of their own for RTX 50 cards and an opt-in `MAYA_EXL3_WIN_TOK=1` for drafting windows on NVIDIA. The kernel test gives the same results as before on AMD and, with the new kernels forced, on an older NVIDIA card; they were not run on an RTX 30, 40 or 50 card of ours, and the RTX 50 settings come from the contributor's card (#1423).
- **EXL3 at 4 bpw: a new CPU kernel for CPUs with AVX-512 VNNI and VBMI2**, on by default on those CPUs. It gives bit for bit the same results as the path it replaces, checked on a CPU that has VBMI2. `MAYA_EXL3_NO_VBMI2=1` goes back to the previous path (#1422).
- **GLM-5.3-Flash: new opt-ins, all off by default.** `MAYA_GLM_DFLASH_GPU_STAGE=1` keeps the DFlash2 drafter's staging in VRAM instead of RAM; it takes some VRAM, so answers can differ where part of the model is in RAM (#1424). `MAYA_GLM_WIN_CPU_MERGE=1`, for one-socket PCs with DFlash2, saves repeated expert reads in a drafting window, with the same answers; `MAYA_GLM_WIN_ALLCPU_MAX_T=<T>` sends the RAM-tier experts of short drafting windows to the CPU and can change answers; `MAYA_GLM_WIN_STAGGER_MIN_T=<T>` sets the smallest drafting window that is staggered (#1426). docs/SETTINGS.md describes each.
- **DeepSeek on two GPUs (`--tp 2`, NVIDIA): opt-in `MAYA_DS4_PEER_VMM=1`** sets up the link between the two cards for only what the pair exchanges. It is meant for cards whose BAR1 is smaller than the VRAM the engine holds on each (the RTX 4090 D 48 GB case of #1202). Off by default. It runs on our test cards, which are not that case, so results from the cards it is for are welcome (#1238).
- **Fix: DeepSeek read a whole prompt again after a stopped read.** The next turn now takes its kept conversation back when that conversation covers clearly more of the prompt (#1272).
- **DeepSeek: a redundant step at start is skipped**, with the same answers (#1375).
- **GLM on Windows with an NVIDIA card:** the RAM tier's pinning limit is now worked out from Windows' own budget for the process, for the RTX 3090 report where GLM could not start with the automatic RAM tier (#1366). We have no Windows PC with an NVIDIA card to run it on: if you were affected, please tell us in #1366 whether it starts now.
- **Fix: Inkling 2 on Windows kept only the first saved list of its most-used experts.** The list is now saved again as you use the model, so the experts kept in VRAM follow your own use. Compiled on Windows; we have not run it there on an NVIDIA card.
- **For testers:** `tools/ci` holds the quick check we run on a test box to compare the answers of two builds (README inside).
- **Credits.** @Maxrio9 (#1403, #1422, #1423, #1424, #1426), @rushisan (#1347), @handmade0octopus (#1238), @LostVector (#1375).

## v1.1.87 - 2026-11-30

The dashboard no longer keeps offering an update you already have; Inkling 2 Small starts short prompts sooner on several GPUs and its Monitor page shows the right numbers; a Q8_0 drafter stays in 8 bits on every NVIDIA card; and five community PRs.

- **Fix: the dashboard kept offering v1.1.86 after you had updated to it**, and each click on Update loaded the model again. The update check now skips a release the folder already holds (#1411).
- **Inkling 2 Small on several GPUs: short prompts start sooner.** A prompt of 9 to 64 tokens now reads its experts through every GPU, as longer prompts already did, with the same answers.
- **Inkling 2 Small on several GPUs: the Monitor page shows the right numbers.** Experts in VRAM are counted on every card, GPU 0's memory is listed part by part with the drafter named, and VRAM hit, From RAM and the decode figure with drafting are now true (#1415's first commit, and ours).
- **Inkling 2: a Q8_0 drafter stays in 8 bits on older NVIDIA cards too** (it was expanded to 16 bits there), so it takes less VRAM and more experts fit, with the same answers. A Q8_0 drafter for Inkling 2 Small is in peasantsmith/Inkling-2-Small-GGUF (`dspark-Inkling-2-Small-Q8_0.gguf`); point `--draft` at it.
- **Inkling 2: `--drafting auto` measures again after each update**, once, so a choice made by an older release is not reused.
- **Fix: Inkling 2 tool results keep the tool's name and call id**, as the model's own template expects (#1395).
- **Fix: a crash at load on builds made with gcc 13** (#1416).
- **Fix: GLM answers that quote a `</think>` tag** keep it in the reasoning (#1407).
- **Docs:** per-service GPU allowlisting with ROCm (#1408), and `MAYA_DS4_ARENA_THP=1` for systems where THP defrag is `defer` or `never` (#1391).
- **Credits.** @needmorevram (#1415), @eddiefleurent (#1395), @yeze (#1416), @jorphex (#1407), @LostVector (#1408), @linus-aegu (#1391).

## v1.1.86 - 2026-11-29

Inkling 2 Small gets a smaller 129.7 GB file and runs on two GPUs under Linux without first filling the RAM; Inkling 2 Mini takes `--parallel` from the setup; answers with thinking off no longer show the model's reasoning; a Windows start fix; and 12 community changes.

- **Inkling 2 Small: a smaller file, 129.7 GB** (IQ1_S-mix, from peasantsmith/Inkling-2-Small-GGUF) beside the 150 GB one, for PCs with about 20 GB less VRAM and RAM together, at slightly lower quality (docs/MODELS.md has both). The setup, its model list and the Models page offer it; `--model inkling-2-small` picks it by itself where the 150 GB file does not fit. The setup checks every file before use.
- **Inkling 2 Small on two GPUs (NVIDIA, Linux).** The setup now counts every card it will use when it checks the RAM, and the engine keeps the experts the second card holds out of RAM, so the load no longer fills the RAM before the second card gets its share. Two 16 GB cards run it with about 118 GB of RAM. A PC whose RAM cannot hold the load gets one clear line before it starts instead of the load being stopped by the system. On Windows it still runs on one GPU, and the setup says how much RAM two cards would need under Linux.
- **Inkling 2 Mini: `--parallel` from the setup** (`./maya.sh --setup --model inkling-2-mini --parallel 4`, or on a start). The setup says how many answers at once fit and how long each conversation can be, or why it will answer one at a time on that PC; each extra conversation also takes less VRAM, so more fit (#1385).
- **Fix: with thinking off, Inkling 2 answers no longer show the model's reasoning.** A short reasoning note the model sometimes writes before its answer now goes to the reasoning field (reasoning_content, the thinking block) in every API, not into the answer's text. Answers without such a note are unchanged.
- **Fix: Inkling 2 on Windows stopped at load** where the system would not pin every expert the VRAM does not hold. The experts are now pinned in pieces, and where some still cannot be pinned the load goes on; PCs where pinning works start exactly as before (#1378).
- **Fix: Inkling 2 Mini GGUFs written by the newest llama.cpp** (unsloth's files since 23 Nov) now load (#1332, #1331).
- **GLM-5.3:** the DSA indexer scores and selects in one call on RTX 30 and newer, with the same answers; every GPU is checked on its own, so older cards keep the old path (#1231, #1337).
- **Hy4-Flash:** opt-in `HY4_KV_GROW=1` lends the cache's unused room to routed experts (#1299). An MTP block already quantized in the file is planned at its own size (#1295).
- **DeepSeek:** new opt-ins, all off by default: `DS4_ROUTER_ROWS=2` (#1140), `DS4_EG_LATE=1` (#1030), `MAYA_DS4_CPU_LANE_CPUS` (#953) and `MAYA_DS4_LANE_JOBS` (#1336).
- **Ling-3.2-air:** decode on Radeon RX 7000 without setting `MAYA_GLMD_MLA_DEC` (#1342).
- **AMD Zen and Zen+ CPUs:** the CPU lane picks its row layout by itself (#996).
- **Two GPUs without peer access:** the engine times both ways of copying between them at load and takes the faster one, or keeps the driver's copy (#1256).
- **Docs:** docs/SETTINGS.md, docs/INKLING2.md and docs/MODELS.md cover the new settings and the new file, and the README has a new Hy4-Flash result on one V100.
- **Credits.** @needmorevram (#1385), @Kanorin-chan (#1231, #1337), @cobra91 (#1256, #1332), @merbanan (#1299), @mgabor3141 (#996), @vdkcf (#1140), @pepuscz (#1030), @handmade0octopus (#953), @Noir-Lime (#1336), @Antero128 (#1342).

## v1.1.85 - 2026-11-29

Inkling 2 Small is fully supported: one setup command sets it up with pictures, its thinking levels, its own MTP drafter and contexts up to 1M, on NVIDIA and AMD PCs with about 150 GB of VRAM and RAM together. Inkling 2 Mini can now be split over three or more GPUs, and `--bench --compare` alternates which build opens each round.

- **Inkling 2 Small through the setup** (`./maya.sh --setup --model inkling-2-small`, or its row in the setup's model list and on the Models page). Thinking Machines' 594B model (about 17B active) runs on the engine Inkling 2 Mini runs on, from its IQ2_XXS-mix GGUF (150 GB, every file checked before use). The setup works out the fit before it downloads anything and says in one line where a PC is too small, naming the VRAM and the RAM.
- **Where Inkling 2 Small runs:** about 150 GB of VRAM and RAM together. NVIDIA V100 / RTX 20 and newer with 12 GB of VRAM or more: one GPU or more on Linux (up to 8: each further card holds more of the experts, the rest stay in RAM), one GPU on Windows. AMD under Linux: a Radeon with 12 GB or more, or a Ryzen AI Max with 192 GB, which holds the whole model in its memory.
- **Inkling 2 Small's defaults:** pictures on (its vision tower is read only while a picture is encoded, so the model's fit does not change; `--no-vision` leaves them out), thinking High with the levels Off, Low, Medium, High and Max, the model's own sampling (temperature 1.0, top-p 1.0), the FP8 cache, and contexts up to its trained 1M where they fit (the setup recommends one for the PC). Drafting is auto with the model's own MTP block (3.4 GB) and the prompt lookup: the engine measures once on the PC which is fastest, and the answers are the same with drafting or without.
- **Inkling 2 Mini on three or more GPUs** (NVIDIA, Linux, up to 8): `maya-ik2` splits its experts over every card given at setup (`--gpus 0,1,2`), each next card holding more of them. Where the first card holds every expert it still runs alone.
- **Fix: `--bench --compare` handicapped the build that ran first in each round**, so close results could point the wrong way. The build that opens a round now alternates, so over the default two rounds each build opens once.
- **Fix: `--bench` said "no drafting" for DeepSeek V4.1-Flash** although its DSpark drafter is on by default; it now names DSpark, with the share of drafts accepted.
- **Fix: stopping Maya's server with SIGTERM on Linux** (a service manager or `kill`) ended in an abort instead of a clean exit; it now exits cleanly (code 0).
- **Docs:** docs/MODELS.md, docs/MEMORY.md, docs/INKLING2.md and docs/SETTINGS.md cover Inkling 2 Small: where it runs, how much memory it needs and its settings.

## v1.1.84 - 2026-11-28

Hy4-Flash decodes about 9% faster and Ling-3.2-air keeps its decode speed deep into long contexts, both with the same answers; and 15 community changes for Hy4-Flash, Inkling 2 Mini, GLM-5.3 and DeepSeek.

- **Faster matrix-vector kernels on NVIDIA, the same answers** (#1292, #1293, #1294, #1296, #1308, #1314, #1315), shared by Hy4-Flash, Ling-3.2-air and DeepSeek's GGUF quants: Hy4-Flash decodes about 9% faster on a V100.
- **Ling-3.2-air: decode holds its speed deep into a long context** on NVIDIA, and long prompts read a little faster, with the same answers. With the bench's short prompts on two V100s: decode about 2% and 8K prompts about 4% faster.
- **Hy4-Flash: conversations kept, opt-in (#1274).** Off by default; with `MAYA_HY4_SLOT_KEEP=1` a conversation is set aside when another one takes the model and comes back without reading its prompt again, also after a restart - for an agent's parent and its workers on one model. A conversation taken back gives the same answers as one continued in place. Settings in docs/SETTINGS.md.
- **Inkling 2 Mini on RTX 20: long prompts much faster, opt-in (#1233).** Off by default: `IK2_FLASH_TURING=1` on one card, `IK2_PF_GPU1=1` (and `IK2_PF_PEER=1` with NVLink) on two. The defaults and their answers are unchanged; with `IK2_FLASH_TURING` some answers can differ in their wording. The measured rows and `tools/ik2_check.py` are in docs/INKLING2.md.
- **Inkling 2 Mini on AMD under Windows (#1135).** `maya-ik2` builds with AMD's ROCm SDK (`tools\hip\build_ik2_windows.bat`) and runs with a config of your own; the setup does not offer it there yet.
- **GLM-5.3: KV streaming opt-in (#1023).** Off by default, as the setup writes it; turn it on on the Models page with a window, or with `"--kv-streaming", "on", "--kv-resident", "20480"` in the config's `"args"`. See docs/GLM53.md.
- **Fix: GLM-5.3 `--prefill auto` could fall back to token by token at the start (#1254, #1184)** where a smaller chunk would fit. It now picks the largest chunk that fits the measured expert pool, and `GET /metrics` reports `engine.prefill_batched`.
- **Fix: Hy4-Flash pictures on AMD GPUs without BF16 matrix math (#1153)**, gfx906 (such as the MI50) and gfx10: the picture encoder runs in FP16 there by itself (`HY4_VISION_FP16=0` keeps BF16).
- **Fix: Windows: a build check blocked by Smart App Control no longer gives a CPU build without AVX2.** The build asks the CPU itself which instructions it has, and the setup says so in one line when a blocked check had to be corrected or the CPU build still came out without AVX2.
- **DeepSeek:** docs/SETTINGS.md says what the opt-in `DS4_FLOW_COPY_DMA=1` (off by default) does on one AMD GPU and when it is worth turning on (#910).
- **Tools:** `tools/ik2/checkpoint_gguf.py` converts a checkpoint of the Inkling 2 family in its original format into a GGUF that `maya-ik2` reads (#1115).
- **Docs:** docs/MEMORY.md has rows for Ling-3.2-air and Inkling 2 Mini, and docs/MODELS.md says where Hy4-Flash and Inkling 2 Mini run.
- **Credits.** @merbanan (#1292, #1293, #1294, #1296, #1308, #1314, #1315), @mrsirg97-rgb (#1274), @coolio986 (#1233), @HermesVC (#1135), @BrandoB (#1023), @oscarlius (#1254), @nicholas631 (#1153), @linus-aegu (#910), @CDC6600 (#1115).

## v1.1.83 - 2026-11-27

Ling-3.2-air now runs on Windows with NVIDIA cards and on AMD under Linux; Inkling 2 Mini decodes much faster on 8-16 GB cards; and 32 community changes for Hy4-Flash, Inkling 2 Mini, DeepSeek and the server.

- **Ling-3.2-air on Windows (NVIDIA).** `START-MAYA.bat` builds `maya-ling`, and the setup and the Models page offer Ling-3.2-air on NVIDIA cards from the V100 and RTX 20 series on, from 8 GB, with pictures, tool calls and drafting as on Linux. The setup notes that Windows' Smart App Control may block programs built on your PC.
- **Ling-3.2-air on AMD under Linux.** One RDNA 3 / 3.5 / 4 GPU from 8 GB, or a Ryzen AI Max APU: `./maya.sh --setup --backend hip --model ling-3.2-air-maya-s`. It gives the same top token as NVIDIA almost every time (the differences are near-ties). AMD on Windows and several AMD GPUs are not supported yet; the setup says so in one line.
- **Inkling 2 Mini: much faster decode where the experts don't all fit in VRAM.** The model runs its middle layers three times per token, so the VRAM now holds whole layers, those looped layers first. On 8 / 12 / 16 GB cards decode is about 1.5x to 1.8x faster, with the same answers. `IK2_TIER_ORDER=picks` gives v1.1.82's placement.
- **Hy4-Flash: faster, the same answers.** The Engram table is read without the page cache's read-ahead and its pages are asked for first (#1291, #1305, Linux), and four engine steps are quicker (#1251, #1304): decode about 3% faster on our V100s.
- **Fix: Hy4-Flash setup took another model's vision file (#1264)** when several models shared one `--model-dir`.
- **Fix: DeepSeek `--tp 2` paired the wrong GPUs (#1276)** when the first card reports a few MiB less than its twin.
- **Fix: Windows: the CPU lane's AVX-512 rows were built without AVX-512 (#1235)**, which cost about 40% of decode on AVX-512 CPUs. They are AVX-512 code again.
- **Fix: GLM-5.3 on a GPU too small for its dense weights (#1169)** is now said plainly, by the setup before the download and by the engine.
- **Fix: a request with no messages (#1290)** is a 400 on every API instead of a closed connection.
- **Prompt progress per request (#1271):** with several conversations at once, each request reports its own prompt progress.
- **DeepSeek:** `--ppl` and `--dump-logits` work through decode windows (#1197); CPU lane rows for AVX CPUs without AVX2 such as Sandy / Ivy Bridge (#1204; AVX2 CPUs pick the same rows as before); AVX-512 prompt rows reuse their unpacked weights across up to 16 tokens (#1252); DSpark and prompt-lookup drafts are counted apart in the log and on `/metrics` (#684); `DS4_PROF` per GPU on a tensor-parallel pair (#1239).
- **GLM-5.3-Flash:** a repeated CUDA setup keeps your manual tuning (#1125); `MAYA_GLM_DUMP_LOGITS` for comparing two builds (#1146). `ref_gguf --workers N` for the reference tool (#1061).
- **Opt-ins, off by default.** Hy4-Flash: `HY4_PSTREAM` (#1222, prompt reading up to 44% faster where experts stream from RAM; answers can differ slightly), `HY4_STREAM_PIPE` (#1300, up to 26%), `HY4_PP` (#1269, two-GPU prompt reading about 20% faster at 8K), `HY4_LAT16` (#1175, about 4-5%, the same tokens), `--snap-every N` restore points (#1123), and attention and FFN switches (#1298, #1301, #1302, #1303). Inkling 2 Mini: `IK2_SESSION_CACHE_GB` (#1130, a session cache in RAM: a conversation taking turns with others resumes about 6x faster), `IK2_BATCH_PREFILL=1` (#1144, prompts about 5% faster, the same tokens), `IK2_ATTN_RDNA=1` (#1283, AMD decode up to 4% faster; answers can differ slightly), `IK2_PAR_DECODE_PCT` (#1192, with `--parallel`), and `IK2_PEER_DIRECT_SIGNAL=1` (#1257, #1265, only for GPU pairs that cannot talk directly). Prompts: `MAYA_PREFILL_FAST_DEQUANT=1` (#1225). Details in docs/SETTINGS.md.
- **Inkling 2 Mini:** on AMD the FP8 cache is read faster in a token's attention (#1282, the same tokens, decode about 1% faster), and the CPU lane uses Hy4's thread pool (#1240).
- **`maya-ling --help`** prints its usage, and a wrong argument prints the reason instead of stopping the program.
- **Linux: the CPU temperature is read from the CPU's own sensor only**, without scanning every device each second (matters on VMs and cloud machines without a CPU sensor).
- **Credits.** @acochrane (#1290), @mgabor3141 (#1271), @vdkcf (#1197, #1146), @oscarlius (#1125, #1252), @handmade0octopus (#684, #1239), @sramteare (#1061), @PrimusInterParis (#1204), @Kanorin-chan (#1225), @merbanan (#1291, #1305, #1304, #1300, #1298, #1301, #1302, #1303), @lastbl0c (#1251, #1192), @lij768423-svg (#1222, #1123), @arpleasa (#1269), @gappoi001-droid (#1175), @Antero128 (#1282, #1283), @OscarSheng (#1240), @mrexodia (#1144 from @alesha-pro's engine, #1130), @cobra91 (#1257, #1265).

## v1.1.82 - 2026-11-26

Ling-3.2-air arrives on Maya: inclusionAI's model on its own engine, `maya-ling`, with Maya's own quants from 36.9 GB, thinking on or off, tool calls and drafting with the model's own MTP block, on NVIDIA cards under Linux.

- **Ling-3.2-air, a new model (#1224).** inclusionAI's Ling-3.2-air (MIT licence) runs on its own engine, `maya-ling`. Set it up with `./maya.sh --setup --model ling-3.2-air-maya-s` or from the Models page. It runs on NVIDIA cards under Linux, from the V100 and RTX 20 series on, on one GPU or several; the experts that do not fit in VRAM are computed on the CPU. The context goes up to 262,144 tokens.
- **Maya's own quants of it,** in [peasantsmith/Ling-3.2-air-Maya-GGUF](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF). Quality is how often the next token matches the original model's: Maya-S (IQ2_XXS, 36.9 GB) 88.1%, Maya-M (IQ2_S, 46.0 GB) 91.1%, Maya-L (IQ3_S, 59.2 GB) 93.8%.
- **Speed,** measured with `./maya.sh --bench` on Tesla V100-PCIE-32GB cards (2x Xeon Gold 6138, PCIe 3.0), drafting on, median of 3 runs, decode and prompt reading at 2K / 8K: Maya-S on 1 GPU 107.8 tok/s, 1,875 / 1,823 tok/s (part of the experts run from RAM); Maya-S on 3 GPUs 124.7 tok/s, 1,908 / 3,561 tok/s; Maya-M on 2 GPUs 125.5 tok/s, 1,888 / 2,834 tok/s; Maya-M on 3 GPUs 124.1 tok/s, 1,893 / 3,498 tok/s; Maya-L on 3 GPUs 127.8 tok/s, 1,810 / 3,383 tok/s.
- **Everything you use with the other models.** The OpenAI and Anthropic APIs and Maya's model API, streaming, tool calls, stop and the loop guard. Thinking is on (High) by default and can be turned off per chat or per request; the model keeps its own sampling defaults.
- **Pictures.** The setup downloads the model's vision file (0.9 GB) with it, and Ling-3.2-air reads pictures in chat and through the APIs.
- **Drafting with its own MTP block.** Ling-3.2-air drafts its next tokens with the model's own MTP block. The setup measures once on your PC whether drafting is faster and keeps the faster choice; the Models page switches it On or Off.
- **The setup picks the faster options for each PC:** the context is recommended from your cards' VRAM and drafting is kept only where it is faster. The Models page shows Ling's own card (context, drafting, KV cache, prompt chunk, CPU threads) and the dashboard shows its figures.
- **Inkling 2 Mini: new setups download Maya's own file.** A new Inkling 2 Mini setup now downloads Maya's own `Inkling-2-Mini-Maya-L-NVFP4` (17.6 GB). An existing install of unsloth's `UD-Q4_K_XL` keeps its file and downloads nothing again; both are on the Models page.
- **Inkling 2 Mini: tool calls stream while the model writes them (#1134).** Coding agents see a call's name and arguments as they are written instead of waiting for the whole call.
- **Inkling 2 Mini: more GGUF block types load (#1219):** IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ4_NL and Q4_K experts, so files such as unsloth's `UD-IQ3_XXS` load. Answers with the default file are unchanged.
- **Inkling 2 Mini: "minimal" effort now means a little thinking (#1129).** A request with `reasoning_effort: "minimal"` now reaches the model as a thinking level of 0.1, as its template defines it, instead of thinking off. **This changes answers for clients that send "minimal"**; requests with no level or any other level are unchanged.
- **Fix: Inkling 2 Mini after very short prompts with experts in RAM (#1263, fixes #1262).** With part of the experts kept in RAM, a turn that added 8 tokens or fewer - for example right after a tool call that returned nothing, such as an empty grep in a coding agent - could crash the engine (Windows) or give wrong tokens (Linux), and the agent stopped. Both are fixed; other setups give the same tokens as before.
- **Inkling 2 Small:** engine support for Inkling 2 Small GGUFs, including IQ1_S and IQ1_M expert blocks.
- **Credits.** @alesha-pro contributed the base engine for Ling-3.2-air, `maya-ling` (#1224), with split GGUF loading and the CUDA 13 build fix by @Ajay9o9; the setup, the web page and the quants are by @mw00 (peasantsmith). Inkling 2 Mini: @cobra91 (#1263, #1219, with decoders from @TokenTinkererAI's #1133), @HermesVC (#1134) and @mrexodia (#1129).

## v1.1.81 - 2026-11-25

Three fixes: the Hy4-flash settings can be saved again, the loop guard catches long loops, and the Windows setup avoids a compiler crash.

- **Fix: Hy4-flash settings could not be saved on the Models page (#1249).** "Save" stayed disabled for every Hy4-flash config whose tensor parallel was left on auto, which is the default. It works again.
- **Loop guard: loops of more than 12 different tool calls (#1220).** A model that ran the same round of 13 to 100 tool calls again and again, with the same results, was never stopped. The guard now sees a whole round repeated: a note to the model after 3 rounds, the calls blocked after 5. Shorter loops are handled as before, and a round with any different call or result does not count.
- **Windows setup: a compiler crash with CUDA 13.3 and the newest Visual Studio toolset (#992).** With CUDA 13.3 or newer and MSVC toolset 14.52 or newer the build stopped in `cudafe++`. The setup now builds with the newest older toolset that is installed and says so; if only the newest one is installed, it names the component to add (MSVC v143, toolset 14.44). This follows two users' reports and was not compiled on Windows by us; if a build already failed, delete the `build` folder once.
- **Docs:** the quant-making tools and recipes are no longer part of this repository.

## v1.1.80 - 2026-11-25

Inkling 2 Mini's thinking budget is now an option, not a default.

- **Inkling 2 Mini: no thinking budget unless you set one.** v1.1.79 capped Inkling's thinking at 32,768 tokens by default. It now thinks as long as it needs, as before v1.1.79; set a budget in Settings > Chat defaults > Thinking budget or with `"thinking_budget"` in the config when you want one. A budget you already set is kept. The other models are unchanged.
- **Fix: running the setup again dropped a thinking budget you had set** (DeepSeek, MiniMax, Hy4-flash and Inkling 2 Mini). The setup now keeps it, as it already did for GLM.

## v1.1.79 - 2026-11-25

Inkling 2 Mini becomes a fully supported model, with a thinking budget, the ablation option and forced tool calls.

- **Inkling 2 Mini: a thinking budget.** Like the other models, Inkling now closes its thinking once it reaches the budget and goes on to the answer, so a long output limit is no longer spent on thinking alone. The default is 32,768 tokens; set it in Settings > Chat defaults > Thinking budget, with `"thinking_budget"` in the config, or `0` for no limit. Answers that think for less than the budget are unchanged.
- **Inkling 2 Mini: the ablation option**, as for the other models: `--ablation on` in the setup, the switch on the Models page, or `"ablate"` in a request. It is off by default; the small file it needs comes from Maya's model repo.
- **Inkling 2 Mini: `tool_choice: "required"` now always opens with a tool call (#1160).**
- **Inkling 2 Mini is a supported model.** The "experimental preview" label is gone; the Models page and the engine's messages say plainly which hardware it runs on.
- **Inkling 2 Mini: prompt progress on the dashboard.** Long prompts show "reading the prompt: N of M tokens" while they are read, and the finished answer shows the prompt speed.
- **Fix: Inkling 2 Mini with `--parallel` could fail requests when VRAM was almost full (#1196).** It keeps running.
- **Setup:** the Inkling drafter estimate now agrees with the engine at long contexts; a folder first set up for AMD and then for NVIDIA builds its picture reader correctly; for the full GLM-5.3 on one GPU the setup no longer says drafting is on when the engine keeps it off; the picture reader's build time is stated honestly.
- **GLM, from the community:** `MAYA_GLM_NO_REUSE=0` now means off (#1210); warnings at start for two settings that slow GLM down on PCs with two CPU sockets (#1214); the one-time CPU timing uses a wider sample, so a fresh measurement is steadier (#1209); the `MAYA_GLM_PRESTAGE` documentation matches the code (#1213).
- **Benchmark:** `--bench` keeps each round's engine log and prints a layout line per start, and `--compare` names what differed between rounds.
- **Credits.** #1160 was contributed by @OscarSheng; #1209, #1210, #1213 and #1214 by @oscarlius. The rest of this release is by @mw00 (peasantsmith).

## v1.1.78 - 2026-11-24

The full GLM-5.3 runs again, Inkling 2 Mini keeps its drafter with pictures on, and the setup is shorter and quieter.

- **Fix: the full GLM-5.3 failed every request since v1.1.75 (#1200, #1191)** with "kernel launch(es) failed". It answers again. GLM-5.3-Flash was not affected. Maya now checks this at load, and every release is tested with the full model too.
- **Fix: Inkling 2 Mini lost its drafter on 24 GB cards when pictures were on** (the setup's default), so it decoded at plain speed. The drafter now always loads; the picture reader uses the GPU when there is room at that moment and the CPU otherwise. Verified on a card limited to 24 GB - if you have a 24 GB RTX card, please report your `./maya.sh --bench` line.
- **Fix: DeepSeek could end a turn empty after thinking (#1206, #1207).** The turn now gets its answer, and a tool call written inside the thinking is read out of it.
- **Fix: stopping the server while a model was loading left the engine running (#1181).** The engine now ends with the server, on Linux and Windows.
- **Fix: temporary picture folders piled up (#1180).** They are removed when the server ends, and old ones are cleaned at start.
- **Fix: GLM on Linux kept several GB of file mappings in memory after loading (#1182).** They are released once the model is in VRAM: about 6.4 GB less on GLM-5.3-Flash, the same answers and speed.
- **Fix: the DeepSeek speed calibration could be fooled by a kept conversation (#1203);** it now measures on a clean slot.
- **DeepSeek across PCs on a slow link (#1143):** the choice near the 1 ms mark no longer flips between starts (`MAYA_DS4_RING_FAST_LINK=0` keeps the old mark).
- **Setup: shorter and quieter.** The picture reader compiles only what Maya's models use (19-28% less time for that step, identical results), and each compile step shows one progress line; the full output goes to `build-engine.log` / `build-vision.log` (`--full-build-output` shows it as before). If the lean build fails, the setup falls back to the full one.
- **A note at start** when NVIDIA-only DeepSeek switches are set on a single AMD GPU, where they do not apply (#1120).
- **Benchmark:** `--bench` now starts the engine exactly as the server does, and `--bench --bench-smoke` gives a short check.
- **Credits.** #1191 was contributed by @Cass67, and #1207 by @lmh555168. The rest of this release is by @mw00 (peasantsmith).

## v1.1.77 - 2026-11-24

Fixes for PCs that could not run Maya, steadier answers, and a batch of same-answer speed-ups from the community.

- **Fix: DeepSeek could read out of range when a routing row had no valid score (#1114).** It now stays in range and drops that pick.
- **Fix: DeepSeek packs without an expert profile (#1161)** start from the profile Maya ships, and the load says which profile it read.
- **Fix: GLM-5.3-Flash with the DFlash drafter (#1137):** the first answer token after a forced end of thinking continued the thinking.
- **Fix: pictures (#915):** picture data is kept while a request is being prepared.
- **Fix: Windows setup (#1128)** also finds Visual Studio through a standalone `vswhere` on the PATH.
- **Fix: Inkling 2 Mini's engine could hang on exit after a fatal error (#1136);** it now ends at once.
- **Fix: building with plain `cmake`** (without Maya's setup) failed since v1.1.75.
- **Inkling 2 Mini on small NVIDIA cards: the first start runs at full speed.** The one-time drafting measurement no longer borrows VRAM from the experts for the rest of that session, and it times plain decoding on the real layout.
- **GLM-5.3-Flash: answers stay the same after an update.** The CPU timing Maya measures once is now kept per PC, not per version; `--speed-calibration` measures again. On Linux PCs with two CPU sockets and three or more GPUs, the CPU helper threads are pinned one per core (`MAYA_GLM_CPU_PIN=0` turns it off), so a fresh measurement is the same every time; a fresh install there may word answers differently from a fresh v1.1.76 install, an updated one keeps its answers.
- **Same-answer speed-ups from the community:** Hy4-Flash on AMD with the CPU helping under tensor parallel (#1168, the author measured +53% on Maya-M), faster sums on Radeon RDNA cards (#1164), Hy4-Flash on Radeon RX 7900-class cards (#1150, #1151), and GLM-5.3-Flash decoding (#1138, #1139). #1168, #1150 and #1151 run on hardware we do not own - please report how they do.
- **A malformed request now gets a clear "400 bad request"** on all three APIs instead of an internal error.
- **Benchmark and release checks:** `--bench` fixes (the first-start label, the Windows log, `--bench-lock-ok`), and new tools that test only what a release changed and compare every night against the last release (docs/RELEASE-CHECKS.md).
- **Credits.** #1168, #1164, #1161, #1151 and #1150 were contributed by @Antero128; #1139, #1138 and #1137 by @vdkcf; #1128 by @Thymos2027; #915 by @jorphex. The rest of this release is by @mw00 (peasantsmith).

## v1.1.76 - 2026-11-23

A fix release: since v1.1.73 some PCs could no longer load a model when a VRAM reserve was set. That is fixed, and the VRAM Maya keeps free is now always shown.

- **Fix: a model that no longer loaded with a VRAM reserve (#1026).** Since v1.1.73 Maya keeps a measured amount of VRAM free on top of your reserve, so the reserve stays free while it runs. On cards with little room that amount could keep growing (up to a quarter of the card), and DeepSeek then refused to load a model that loaded before. It is now capped at 1 GB, DeepSeek lowers it instead of refusing, and amounts saved by earlier versions shrink by themselves.
- **Nothing kept free silently (#1156).** Every engine now says at the start how much VRAM it keeps free beside the reserve and why, and `MAYA_VRAM_LATE_MB=0` turns it off (DeepSeek honours it too). When a model truly cannot fit, the message names `--vram-reserve-mib` where lowering it helps.
- **AMD:** the reserve the setup writes by itself is treated as the default, so nothing extra is kept on top of it; a reserve you set keeps the measured extra as above. Existing configs get this at the next setup.
- **Fix: a slow server start where the network's name lookups are slow or down.** The server looked up its own address's host name at every start (nothing used the answer); it no longer does.
- **Without a reserve setting nothing changes:** the same placement, answers and speed as v1.1.75.

## v1.1.75 - 2026-11-23

Inkling 2 Mini drafting is the star of this release: on an RTX 3090 new code goes from 140 to about 200 tok/s with the same tokens, drafting now works at every context up to 1M, and Maya turns it on wherever your PC measures it faster. GLM-5.3-Flash gives the same answers on every start, and a standard benchmark compares two builds in minutes.

- **Inkling 2 Mini drafting (#1154).** The drafter loads as a GGUF, fits beside the full 262,144-token context on a 24 GB card, and each drafting step is about 30% shorter, with the same tokens as without drafting.
- **Drafting at every context, up to 1M.** Above 262K on a 24 GB card the experts that don't fit stay in RAM; drafting now works there too, with the same tokens.
- **Drafting wherever it is faster.** `--drafting auto` (the default) measures your PC once - no drafting, earlier text of the chat, the drafter - and keeps the fastest, now also on V100 / RTX 20 cards, on two GPUs, and where the CPU helps with experts. Deep in a long chat the drafter steps aside while it is not winning.
- **Inkling 2 Mini's drafter and picture file come from Maya's own repo.** The setup downloads the GGUF drafter (0.4 GB) at your next setup; existing copies are reused.
- **Inkling 2 Mini on Radeon cards from 12 GB (Linux).** The experts that don't fit stay in RAM, as on NVIDIA. We tested it with a Gorgon Halo set as a 12 / 16 GB card; reports from Radeon owners are very welcome.
- **GLM-5.3-Flash: the same answers on every start.** Choices that followed how fast something happened to run are now measured once on your PC and kept. Prompt reading is about 2% slower for it; answers may be worded differently from v1.1.74's. `MAYA_GLM_SAME_ANSWERS=0` brings back the old behaviour.
- **GLM-5.3-Flash: faster decoding on three or more V100s.**
- **Hy4-Flash: the first start answers like the rest.** Maya ships each size's expert-use file, so a fresh install places its experts the same way from the very first start.
- **Hy4-Flash on the Monitor (#1127):** the Saved line, VRAM hit, what fills the GPUs and where the experts live, from the start.
- **A standard benchmark.** `./maya.sh --bench` checks the PC is quiet, warms up and reports medians with one result line; `./maya.sh --bench --compare <folder or git ref>` compares two builds on the same PC, answers first, in a few minutes.
- **Fix: Inkling 2 Mini on two GPUs through the server** stopped at the first request in v1.1.74.
- **Maya's own names inside:** the engine's internal folders and build options are now Maya's (`include/maya`, `MAYA_*`); the old `STRATA_*` options and settings still work for now.
- **Credits.** Inkling 2 Mini's drafting (#1154) and the Hy4-Flash Monitor (#1127) were contributed by @needmorevram. The rest of this release is by @mw00 (peasantsmith).

## v1.1.74 - 2026-11-22

Inkling 2 Mini now runs on Windows, on two GPUs and with up to its full 1M-token context, and answers several chats at once. Hy4-Flash is faster on tensor parallel, and there are fixes for the VRAM reserve and GPU-to-GPU copies.

- **Inkling 2 Mini on Windows (NVIDIA).** The same cards as on Linux: V100 / RTX 20 and newer from 8 GB, with the experts that don't fit in RAM.
- **Inkling 2 Mini on two GPUs (Linux).** Where one card can't hold the model, the second holds the next experts before RAM, with the same answers as one card. Where one card holds everything, it runs alone.
- **Long context for Inkling 2 Mini, up to 1M tokens.** The conversation cache stays on the GPU and experts move to RAM first, so long chats stay usable; the cache's still-empty space holds extra experts until the chat needs it. On V100 cards, new messages deep in a long chat are read much faster. The setup still recommends up to 262K and offers 512K and 1M.
- **Several chats at once for Inkling 2 Mini** (Answers at once on the Models page, where every expert fits on one GPU). Each answer is the same as when it runs alone.
- **Inkling 2 Mini on the Monitor:** where its experts live, what fills the GPU, and status lines; a watchdog names a stuck step, and the engine stops at once when asked.
- **Hy4-Flash on tensor parallel: faster token windows (#1122)**, with the same tokens. The author measured 205 -> 267 tok/s at 256K with `--mtp` on eight RTX 5060 Ti and an RTX 3090.
- **Fix: the VRAM reserve for GLM, MiniMax and Hy4-Flash (#1026).** Like DeepSeek in v1.1.73, they now keep the reserve free for the whole run; the first start after updating may restart the engine once by itself to measure it.
- **Fix: MiniMax on two or more GPUs** now copies between them directly only where a test copy works, and otherwise through RAM (as Hy4-Flash in v1.1.73, #1100).
- **Opt-ins:** `MAYA_DS4_AR2_DECODE=2` for DeepSeek on GPU pairs (#1094), and an RDNA 4 kernel for DeepSeek's indexer, `DS4_INDEX_TC_GFX12=1` (#1097, untested on our side - please report).
- **Dashboard:** CPU temperature beside the GPU temperature (#893), and Qwen's completed expert promotions (#1103).
- **Credits.** The Hy4-Flash tensor-parallel windows (#1122) were contributed by @needmorevram, the DeepSeek pair decode option (#1094) by @pepuscz, the RDNA 4 kernel (#1097) by @honozakka, the CPU temperature (#893) by @org-tekeli-borisp and Qwen's promotions (#1103) by @jaffer1979. The rest of this release is by @mw00 (peasantsmith).

## v1.1.73 - 2026-11-22

Inkling 2 Mini runs on far more PCs: NVIDIA cards from 8 GB (the experts that do not fit stay in RAM), V100 and RTX 20
cards, and AMD on Linux (Radeon RDNA 3 / 4 cards and the Strix / Gorgon Halo); it drafts with its official drafter and
earlier text where that is faster, with the same answers. Fixes: `--vram-reserve-mib` is kept on every start and
DeepSeek keeps the reserve for the whole run (#1026); Hy4-Flash on two GPUs copies between them only where that is safe
(#1100) and no longer crashes at the start when a draft step gets invalid numbers (#1084).

- **Inkling 2 Mini on cards from 8 GB (NVIDIA, Linux):** where the card does not hold every expert, the most-used experts stay in VRAM (from a profile shipped with Maya) and the others in RAM; for each token, the GPU copies the missing experts in or the CPU computes them beside it, split by rates measured once on the PC and saved (`~/.maya/ik2-offload-calib.txt`). An expert gives the same result wherever it runs, so the answers do not depend on the split. RAM holds only the experts the card does not keep: about 13 GB with an 8 GB card, 9 GB with 12 GB, 5 GB with 16 GB. The setup's verdict says what a PC needs and refuses in one line where RAM and VRAM together cannot hold the model. Where every expert fits, the v1.1.72 path runs unchanged.
- **Inkling 2 Mini on V100 and RTX 20:** their own tensor-core kernels (Volta and Turing); the setup accepts them and refuses only older GPUs, with the reason.
- **Inkling 2 Mini on AMD (Linux):** `maya-ik2` is built in HIP builds for RDNA 3 / 3.5 / 4 and runs where every expert fits: a Radeon with 24 GB or a Halo / APU with that much free memory. Prompts use the matrix cores and hipBLASLt picks measured once and kept beside the model (a read-only folder says so once). Tested on a Radeon 8065S; Radeon RX 7000 / 9000 cards are built but untested - please report.
- **Inkling 2 Mini drafting (`--drafting auto`, the setup's default where it can run):** the official drafter (`mtp.safetensors`, 0.6 GB, downloaded and checked by the setup) and prompt lookup (earlier text of the conversation) propose tokens, and one window checks them with the same math as one token at a time, so drafting on and off give the same answers. The first start measures no drafting, lookup and the drafter once and keeps the fastest for the PC (`--speed-calibration` measures again; `--drafting off|on` by hand). A drafter that would change the context or the pictures is left out with a NOTE (on a 24 GB card it fits up to about 200K positions; the lookup still drafts). On V100 / RTX 20 and where experts stay in RAM since v1.1.75.
- **Inkling 2 Mini: the looped layers' gate step is faster on every card**, with bit-identical results.
- **Inkling 2 Mini: the Monitor** no longer shows a "0% of experts in VRAM" card for it.
- **Fix: `--vram-reserve-mib` on a normal start (#1026):** `./maya.sh --vram-reserve-mib N` was only taken by the setup (GLM and DeepSeek); a start now writes it into the config as each engine's own setting, and the MiniMax, Hy4-Flash and Qwen setups take it too.
- **Fix: DeepSeek kept less VRAM free than the reserve (#1026):** what the engine allocated after placing the experts came out of the reserve, so on an 8 GB card requests could fail for lack of memory. It now measures that once, keeps it free from then on (`vram-late.txt` beside the pack) and, on the start that measured it, restarts once by itself, so no request runs short.
- **Fix: Hy4-Flash on two GPUs with the IOMMU translating (#1100):** the layer split copied between the GPUs directly, which faults on such PCs. Direct copies are now used only where the driver offers them, the IOMMU allows them and a test copy arrives intact; otherwise the hand-offs go through pinned RAM (`HY4_HOST_STAGE=1` forces it, `HY4_PEER=1` tries direct copies anyway). Tensor parallel no longer turns direct access on.
- **Fix: Hy4-Flash crashed at the start on some two-GPU PCs (#1084):** a draft step whose numbers were all invalid read far outside the vocabulary; it now ends the draft, and a start whose model gives invalid numbers stops with a clear message.
- **Credits:** Inkling 2 Mini's engine is @alesha-pro's (with @mrsirg97-rgb, @OscarSheng and @cobra91, v1.1.72), and the experts-in-RAM support builds on @OscarSheng's cache code; the rest of this release is by @mw00 (peasantsmith).

## v1.1.72 - 2026-11-21

Inkling 2 Mini arrives as an experimental preview on its own engine, `maya-ik2`: the whole model in the VRAM of one
24 GB NVIDIA card on Linux, with thinking levels, tool calls and pictures.

- **Inkling 2 Mini, an experimental preview (#1095):** a new engine, `maya-ik2`, for Inkling 2 Mini (26 B; its middle layers run three times, as a loop). Every expert stays in the VRAM of one 24 GB NVIDIA card (RTX 30 / A100 and newer, Linux) with an FP8 cache, up to a 262,144-token context. `./maya.sh --setup --model inkling-2-mini` (or the Models page, where it is marked experimental) downloads unsloth's `Inkling-2-Mini-UD-Q4_K_XL` (17.6 GB) and its vision tower (`mmproj-BF16`, 0.64 GB; Apache 2.0) and checks both. It answers through the OpenAI and Anthropic APIs and Maya's model API, with streaming, tool calls, stop and the loop guard, and greedy answers repeat across requests and starts. Its own defaults: temperature 1.0, top_p 1.0, thinking from Off to Max (High by default). On one RTX 3090 (the author's `./maya.sh --bench`): decode 124.6 tok/s and prompt reading 2,542 tok/s. See [docs/INKLING2.md](docs/INKLING2.md).
- **Inkling 2 Mini reads pictures (on by default):** Maya's image encoder (`maya-vision`) now reads Inkling 2's pictures. It starts when a picture arrives - on the GPU where the card has room beside the model, otherwise on the CPU - and ends after that request, so the model's VRAM plan does not change. Images on the Models page turns it off.
- **Where the preview does not run:** on AMD, on Windows, on cards with less than 24 GB, on GPUs older than the RTX 30 / A100 and with more than one GPU named, the setup and the engine stop with a one-line reason. The other engines build and run as before; Windows and older-GPU builds skip `maya-ik2` and say so.
- **GLM-5.3-Flash and Qwen-3.8-Flash-Next pictures:** `maya-vision` is compiled once more at the next setup (about 10-20 minutes, once), because its source changed for Inkling 2; their pictures are read the same as before.
- **Credits:** Inkling 2 Mini on `maya-ik2` (#1095) was contributed by @alesha-pro, built on @mrsirg97-rgb's file format and reference forward pass (#981) and @OscarSheng's engine and server wiring (#1079), with @cobra91's Windows, CUDA 13 and two-GPU work in the branch; the setup, the Models page and the pictures by @mw00 (peasantsmith).

## v1.1.71 - 2026-11-21

Hy4-Flash decodes faster where the CPU computes experts (the experts in VRAM follow the ones the answers use, and the
CPU lane no longer stalls on a busy PC), reads long prompts faster on Radeon RDNA 3 / 3.5, keeps its prompt route and
its first answers the same from start to start and as their repeats, picks the fastest drafting for each PC, measures
a PC once at its first start so the first answers read their prompts at full speed, and can keep a long context's
cache on an SSD; `--rebuild` compiles every engine and running the setup again keeps a config's choices and every
server setting; an API-only server is one setting away; GLM-5.3 with drafting no longer stalls; DeepSeek no longer
hangs on two AMD GPUs, places the CPU lane's copies on their own NUMA node, and keeps reading unbuffered after a
refused read caused by the destination memory.

- **Hy4-Flash: the experts in VRAM follow the answers (`HY4_HOT`, on by default):** where the GPU holds only some of a layer's experts, a start places each layer's most-used experts in VRAM first (from a file of the experts' use, written once and then kept unchanged, so every start begins the same), and between requests the coldest VRAM experts trade places with the busiest ones the CPU computes, counted from the tokens the answers kept (an answer runs on one placement, so drafting on or off gives the same answers; a swap round between requests takes well under a second). Decode on our test PCs against `HY4_HOT=0`: about +6% (16 GB of a Tesla V100 used) to +10% (32 GB) with Maya-XS, and more while serving on a V100 whose lane computes half the experts; no change where every expert or almost none fits in VRAM. `--speed-calibration` learns the file again; `HY4_HOT=0` turns it off. Tensor parallel keeps it off for now.
- **Hy4-Flash: the CPU lane on a busy PC (#1082):** the CPU threads that compute the experts outside VRAM no longer wait for each other in a queue at every layer, and they gather the experts `HY4_HOT` moves in parallel. While other programs keep the PC busy, the lane now leaves a few cores to them (measured during the run, so an idle PC keeps every core). Decode on our test PC with one Tesla V100 and two busy CPU threads beside it: about 3.3x; idle about +2%. `HY4_LANE_RESERVE=0` / `1`: never / always.
- **Hy4-Flash: long prompts on Radeon RDNA 3 / 3.5:** past 8,192 positions the indexed layers' attention over the picked keys and the indexer's scores run on the matrix cores (WMMA). Prompt reading on a Radeon 8065S (Maya-XS): about +11% at 16K, +17% at 32K, +23% at 64K tokens. `HY4_ATTN_WMMA=0` / `HY4_IX_WMMA=0` turn them off.
- **Hy4-Flash: the prompt route measured once per PC:** where the GPU does not hold every routed expert, a prompt chunk's other experts are streamed to the GPU or computed on the CPU lane. The engine picked by the moment's timings, so two starts could take different routes; it now times both once on the PC (at the first start) and picks by those rates from then on, the faster route for each layer and chunk. It is remembered per PC, GPUs, model and layout; `--speed-calibration` measures again.
- **Hy4-Flash: the first answer is the same as its repeats:** a repeated request found its prompt in the caches and read only the last token again, on another path than the first request's prompt read, so the first answer could differ from every repeat. The prompt's last token is now always read alone, the same way, on every layout - one GPU, the layer split and tensor parallel (the first prompt about 3% slower; decode and repeats unchanged; `HY4_LAST_ALONE=0` turns it off). Short prompt chunks of tensor parallel with the CPU lane follow the measured route, and a race between two GPUs' draft rows is gone.
- **Hy4-Flash: the fastest drafting for each PC (`--drafting auto`, the setup's default for Maya's sizes):** the first start on a PC loads each choice once with its own VRAM plan - no drafting, the MTP block and the DFly2 drafter (one GPU) - times a short decode of each, and keeps the fastest (remembered per PC, GPUs, model and settings; `--speed-calibration` measures again). Only the drafter that runs keeps room in VRAM, so where drafting does not pay the routed experts get all of it, and a pack with both drafters keeps room for one. The starts after read the choice: the same answers from start to start, and drafting on or off within a start gives the same answers. A choice by hand (`--drafting off|on|mtp|dfly2`, Drafting on the Models page) plans the VRAM for that choice and may word an answer slightly differently. A drafter whose room would change the cache, the context or the pictures is left out (an INFO line says so); the automatic prompt chunk is chosen beside the drafter's room. On an 8 GB card `--mtp` no longer stops the start. The first start on a PC takes about one to two minutes longer for it, once - the setup and the server say so before it starts, with roughly how long, and then the time left at the PC's own pace.
- **Hy4-Flash: a first start measures the PC before it is ready:** whether the CPU lane's 4-bit expert copies pay and the prompt route's rates were measured while the first answers read their prompts (2.5-3x slower then); a first start now measures them on Maya's own docs before it says ready (about half a minute to a minute and a half more, once - the setup and the log say "measuring this PC once"), so the first prompt is read at full speed, with the same choices and answers as the starts after.
- **Hy4-Flash: a long context's cache on an SSD (`--kv-spill auto`):** where the RAM does not hold a streamed context's rows, the newest positions stay in RAM and the others go to a file on a drive (`--kv-spill-dir`, by default the model's folder; deleted when the engine stops); a drive slower than about 10 MB/s in small reads is not used. `HY4_KV_MORE=1` (opt-in) also streams where the cache fits but the freed VRAM gives every layer more experts.
- **Hy4-Flash: the GPU fetch, opt-in (`--gpu-fetch` / `HY4_FETCH`, off by default):** the routed experts VRAM does not hold are copied into pinned RAM and the GPU fetches the ones a token needs itself; `auto` times the GPU, the CPU lane and a mix once at the first start and keeps the fastest.
- **Windows with several NVIDIA cards:** the VRAM Windows keeps for itself is measured for each card in one start of all of them (v1.1.70 measured one card), and `--room-report` compares the cards together with what the setup claims.
- **AMD: one build for every installed model's GPUs:** the HIP build compiles for the AMD GPUs every installed model uses, as the CUDA build does.
- **`--rebuild` compiles every engine (#1066):** it compiled only the first model's engine; it now compiles every engine the PC uses (the ones the configs point to and any built before) and lists them.
- **Setup again keeps the config (#1066):** running the setup again took the default answers for an existing config (all GPUs, the refusal direction loaded); it now keeps the config's GPUs as the default answer, leaves the refusal direction out if the config did not have it (`--ablation on|off` picks), keeps a copy of each config it changes (`<config>.json.bak-<date>`) and lists the changes.
- **Setup again keeps every server setting (#1089):** running the setup again kept `host`, `api_key`, `cors_origins` and `mcp_servers` but dropped `model_management`, `idle_unload_s`, `loop_guard`, `fit_max_tokens` and a port of your own; every model's setup now keeps them, and a `--port` / `--host` / `--api-key` given to the setup wins.
- **An API-only server (opt-in, #1089):** `"web_ui": false` in the config (or `MAYA_WEB_UI=0`) serves the API alone - `/`, `/web/*` and `/fonts/*` answer 404, the API, the model API and `/health` answer as before, and no browser opens at the start. Off by default.
- **AMD: a read-only model folder's GEMM timings (#1090):** where the model's folder does not open for writing, the hipBLASLt picks measured at a start were timed again at every start without a word; the start now says so once, and `HY4_LT_STORE=<file>` (Hy4-Flash; `DS4_LT_STORE` DeepSeek, `MAYA_MM3_LT_STORE` MiniMax) keeps them in another place, so the next starts reuse them. The answers are the same.
- **Fix: Hy4-Flash: wrong answers after an agent client rewound to different depths (#1091):** a client that rewinds a conversation (drops its last turns and sends it again) could, after an earlier rewind, resume deeper than the sliding-window caches still held and read rows a longer read had written over - the answer then turned to garbage. The engine now remembers what each rewind left behind and reads the prompt again where those rows are gone (the drafts' catch-up skips them too).
- **Fix: GLM-5.3 (and GLM-5.3-Flash) with drafting stalled (#860):** when an expert had just moved from VRAM to RAM, drafting could wait for its copy and stall, then stop with an error (a regression since v1.1.53); the expert is now read where it still is, in its VRAM slot (the same data and answers), and on Windows those copies are sent at once. `MAYA_GLM_DRAIN_WAIT=1` / `MAYA_GLM_WIN_SUBMIT=0` turn each part off.
- **Fix: DeepSeek hung on two AMD GPUs (#1086, #1027):** with the expert cache on, the update of the expert tables between windows waited for the whole stream of the second GPU, and on two AMD GPUs that wait never returned. It now waits only for the last reader of the table input it overwrites (`--no-expert-cache` is no longer needed). One GPU runs as before.
- **Fix: DeepSeek after a refused unbuffered read caused by the destination memory:** a read the system refused with EFAULT (memory that unbuffered reads cannot use, not the file's doing) switched that file to the page cache for good (v1.1.70); the RAM store now keeps reading the file unbuffered and logs the refusal once.
- **DeepSeek: the CPU lane's copies on their NUMA node (#1083):** on Linux PCs with two NUMA nodes or more, where a node is short of free memory but full of another model's file cache, the copies of the experts the CPU computes stay on their node, on huge pages (`MAYA_DS4_COPY_ROOM=0` turns it off). Also opt-in: `DS4_SPLIT n@g` puts the trunk's last layers back on a GPU group that ran earlier ones, and with `DS4_DSPARK_SAMPLE=1` a round with a prompt-lookup proposal keeps the drafter's best token.
- **Credits:** the CPU lane's busy-PC fix (#1082) was contributed by @lastbl0c; the DeepSeek NUMA copies, `DS4_SPLIT n@g` and the lookup with `DS4_DSPARK_SAMPLE` (#1083) by @needmorevram; the read-only GEMM timings' message (#1090) by @Antero128; the fix for Hy4-Flash's answers after rewinds (#1092) by @lij768423-svg; the rest by @mw00 (peasantsmith).

## v1.1.70 - 2026-11-20

Hy4-Flash decodes faster where the CPU computes experts (small cards, one GPU with a big model, and tensor parallel
with the CPU lane on three or more GPUs), runs on NVIDIA Blackwell cards built with CUDA 12.9 or 13.0, and setups on
Windows count the VRAM the engine really gets; DeepSeek keeps restore points for prompts with pictures, stops dropped
requests at once under `--parallel`, no longer hangs right after the load on two NVIDIA GPUs, and its EXL3 kernels are
faster on AMD; Maya builds on Rocky Linux / RHEL 9; and fixes from the community and for the Monitor's GPU readings
and the request statistics.

- **Hy4-Flash: faster decoding where the CPU computes experts:** the CPU threads that compute the experts outside VRAM have new row kernels for every expert format Maya's sizes use (IQ2_XXS and IQ2_S for Maya-XS, IQ3_XXS for Maya-S and -M, IQ4_XS for Maya-L, and the 4-bit copies), in AVX2, AVX-VNNI and AVX-512 forms. At the start each form is checked against the reference results on that CPU and the fastest is kept, so the answers are exactly the same as before. A layer's shared expert is also computed on the GPU while the CPU works on its experts, and the attention heads' small products run in one launch on NVIDIA where that is faster. Decode against v1.1.69 on our test PCs: an RTX 3050 8 GB card with Maya-XS about +20-27% (every expert on the CPU), one Tesla V100 with Maya-M about +8%, two Tesla V100s with Maya-M about +10-14%, and a Tesla V100 beside the Gorgon Halo PC with every expert on the CPU about +10% (Maya-XS, -S) and +7% (Maya-M).
- **Hy4-Flash: tensor parallel with the CPU lane (#1068):** where a group of three or more GPUs cannot hold every routed expert, `--tp auto` now runs tensor parallel anyway when the group holds half of the experts or more: each GPU keeps as many experts as its VRAM takes and the CPU computes the others. Its copies to the GPUs use the CPU's cores shared out over the GPUs. On our test PC with three Tesla V100s (Maya-M, a 16K-token prompt, a 1M context): decode about +12% and prompt reading up to +26% against v1.1.69. Two GPUs keep the layer split by default, which reads prompts faster there; `HY4_TP_LANE=1` turns tensor parallel with the CPU lane on for them (decode a few percent faster than the layer split), `HY4_TP_LANE=0` keeps the layer split for every group, and `--tp N` takes it wherever the GPUs' own parts fit.
- **Hy4-Flash: tensor parallel on 4 or 5 GPUs (#1062):** where a slice of every expert on each GPU would leave part of each slice empty (4 or 5 GPUs), each routed expert stays whole on one GPU, so such groups need less VRAM and run faster, and the memory plan now counts the slices' empty part, so these groups load at the default chunk size. `HY4_TP_EXPERTS=slices` keeps slices.
- **Hy4-Flash: `--tp auto` tries one GPU fewer (#1078):** where the largest group of GPUs cannot hold the model, `--tp auto` now tries tensor parallel on one GPU fewer (and so on down to two) before the layer split; the GPU left out holds the head, the drafts and a share of the experts. On a contributor's PC with three 24 GB cards (Maya-S with MTP) decode went from 91 to 166 tokens/s. `HY4_TP_DOWN=0` keeps the old choice; `--tp N` is unchanged.
- **Fix: Hy4-Flash on NVIDIA Blackwell cards built with CUDA 12.9 or 13.0 (#1073):** the compiler of CUDA 12.9 and 13.0 built one of the hyper-connection kernels for Blackwell (sm_120) with a 32-bit address, so the engine stopped at its warm-up with "a GEMV the kernels do not take". The kernel now gives each stream its own thread, the same products in the same order (the same results on every other GPU), and compiles correctly for sm_120. After a GPU fault the engine's error now names the first launch that failed instead of a later message, and it stops printing launch failures after 8 (#1063, #1066).
- **Fix: DeepSeek hung right after the load on two NVIDIA GPUs (#1006):** right after the load the engine warms up the prompt path's matrix products on background threads, and those first calls load the library's kernels into the GPUs. A short request sent at that moment (`--bench`, `--calibrate` and `--speed-calibration` send one at once) could run kernels on both cards that waited for each other behind that loading. Every request now waits for the warm-up first (well under a second, once per start). The answers are the same.
- **Fix: DeepSeek after a failed peer all-reduce (#1059):** a request whose all-reduce between two GPUs failed left the engine refusing every later request. The engine now ends after that request's reply and the server starts a fresh one; the normal path is unchanged.
- **DeepSeek EXL3 on AMD: faster kernels (#968, #1000, #1008):** the EXL3 kernels' byte sums, expert reads and lane exchanges on AMD (HIP) take fewer instructions, with the same bits. On a Radeon 8065S: the decode window's kernels 10-22% faster, the decode GEMV 10-20% faster, and DeepSeek EXL3 2.25 (one GPU, a 2.5K-token prompt) prompt reading about +11% and decode about +3%, the tokens the same as v1.1.69. NVIDIA is unchanged.
- **DeepSeek: `MAYA_DS4_HC_FUSE` on EXL3 packs (#1001):** the opt-in fused hyper-connection step now also runs on EXL3 packs; its start-up check compares its outputs byte for byte and refuses the start on a difference. Off by default.
- **DeepSeek: faster starts where the page cache is full (#1042):** the RAM copy of the experts no longer asks Linux for transparent huge pages by default (with a full page cache the kernel spent minutes compacting memory for them: on the contributor's PC the start went from 296 to 105 seconds). `MAYA_DS4_ARENA_THP=1` asks for them as before. The same bytes are copied.
- **DeepSeek: `DS4_FLOW_COPY_DMA` across CPU sockets (#958):** the opt-in copy path now also covers RAM copies split across the CPU sockets of a two-socket PC.
- **DeepSeek: the vision tower's streams at the first picture on AMD (#1070):** on AMD the vision tower's handle and streams are now made when the first picture arrives instead of at the load, so the engine's own streams get the GPU's hardware queues first (on the contributor's three RX 7900 XT cards, tensor parallel 3, prompts read about 25% slower with the vision tower loaded before). NVIDIA keeps them at the load.
- **DeepSeek: a file whose unbuffered reads are refused is named once (#1076):** on Linux the experts read from the SSD past the page cache go through `O_DIRECT`; where the system refused such a read, Maya read the same bytes through the page cache, silently, and tried again on every read. It now logs the first refusal once, with the file and the error, and reads that file through the page cache from then on. The docs also note that a larger read-ahead on the SSD's block device can help PCs whose RAM does not hold the experts.
- **DeepSeek serve: `cold=1` for benchmarks (#1012):** a request line's `cold=1` reads its prompt from the first token, keeping nothing from earlier requests; without it nothing changes.
- **Build on Rocky Linux / RHEL 9 (#1080):** binutils 2.35 does not know the AVX-VNNI instructions, so `maya-ds4`, `maya-mm3` and the new CPU rows did not build there with GCC 11 or newer. CMake now checks whether the assembler takes them and otherwise builds those CPU kernels without their AVX-VNNI form (the AVX2 form runs in its place, the same results). Other toolchains build as before.
- **Setup on Windows: Visual Studio 2026 Insiders / Preview (#1067):** the setup and the Windows AMD build script now also find the Insiders and Preview Build Tools; with CUDA older than 13.2 the setup still takes only Visual Studio 2019 or 2022.
- **Setup: faster drafting on small cards, opt-in (`--fast-drafting on`):** where the small DFly2 drafter does not fit beside the cache at the chosen context, but fits beside the cache in 8-bit rows, the setup asks "Faster drafting?" (the default answer keeps the cache as it is). Decode on an RTX 3050 8 GB card at 8K: about +8% to +28%. With the 8-bit cache the wording can differ slightly from the default; the Models page has the KV cache as a setting (Auto / 8-bit).
- **Setup on Windows: the VRAM the engine really gets:** on Windows the setup counted more free VRAM than Hy4-Flash's engine gets (Windows keeps part of each card), so on an 8 GB card it chose the DFly2 drafter at 8K and the engine then left it out. The setup now reads each NVIDIA card's free VRAM the way the engine does, and at the first start the engine measures the part Windows' CUDA keeps for itself on that card; Maya remembers it per PC, card and driver (the setup then says "measured" instead of "estimated"). Linux and AMD are unchanged.
- **Hy4-Flash: the 4-bit expert copies decided once the CPU is warm, and remembered:** whether the CPU's 4-bit copies of the busiest experts are faster on a PC was timed at the start, sometimes while the experts were still coming from the disk, so one start kept them and the next dropped them (and one start built 16.8 GB of copies before deciding). The engine now times them during the first answers, once the experts are warm, and remembers the result for that PC, model and kernels. Where the copies are not faster it builds none (no RAM, no CPU time). The setup no longer loads the model for this check; `--speed-calibration` measures again. The answers are the same either way.
- **Fix: the Monitor's GPU readings kept restarting:** one GPU reading that failed (for example a power reading a driver did not give) ended the whole NVML reader, over and over ("NVML reader stopped ... Broken pipe"). A reading that fails is now left out and the others go on; the error is written once to the log. `--report` has a new "GPU readings" section, and it shows Hy4-Flash's picture state correctly (it said "images off").
- **DeepSeek: prompts with pictures keep their restore points (#1007):** a client that sends only its newest picture (the one before dropped from the conversation) had the whole conversation read again for every new picture: prompts with pictures got no restore points, so the engine went back to the shared start or to the beginning. They now get them like text prompts. In our test (a 24.7K-token agent conversation, newest picture only), a new picture read 284 tokens instead of 24,743.
- **Fix: DeepSeek with `--parallel`, a request sent again after its client gave up (#1057):** the stop for the dropped request went out only with the engine's next line for it, or after 10 seconds, and the request sent again was placed in another conversation and read from the shared start. The stop now goes out as soon as the client goes away, and the engine ends the stopped requests before it places a new one, so the request sent again finds its own conversation.
- **Fix: an engine that aborts is no longer blamed on RAM:** when an engine stopped mid-request with an abort (a check inside the engine or a library it uses that failed), Maya's note said it had probably run out of RAM. It now says the engine aborted and quotes the failed check's line from the engine's log (or points to the lines above it); the out-of-memory note stays for the case it fits.
- **Fix: request statistics after a tool call or a resumed answer (#1058):** where the server runs the engine again within one request (after a blocked tool call, a keep or a thinking resume), the request's row and the /metrics totals counted only the last engine call (decode speeds far too high, a negative prompt-token total). They now count every call. Statistics only; the answers are unchanged.
- **Fix: `HY4_EG_POPULATE` on Windows (#1069):** the setting that maps the Engram table's pages in the background did nothing on Windows. It now works there too (off by default as before).
- **Dashboard:** Hy4-Flash shows Tencent Hunyuan's mark, like the other models' makers.
- **Credits:** the fix for Hy4-Flash on Blackwell cards (#1073) was contributed by @wegvon; tensor parallel with the CPU lane (#1068) and whole experts on 4 or 5 GPU tensor-parallel groups (#1062) by @alesha-pro; community fixes: #1067 by @cobra91, #1059 by @LostVector, #968, #1000, #1001, #1008 and #1012 by @pepuscz, #958 by @PrimusInterParis, #1070 by @paltian, #1042 by @Licenser, #1078 by @Antero128, #1080 by @OscarSheng; the rest by @mw00 (peasantsmith).

## v1.1.69 - 2026-11-20

Hy4-Flash reads pictures without VRAM of their own (whole pictures on 8 GB cards too), reads long prompts faster, reaches
longer contexts with KV streaming and drafts with a small DFly2 drafter on cards too small for the MTP block; the setup
offers Hy4-Flash on AMD under Windows as experimental; and a fix for GLM on Windows with a Radeon card that did not start.

- **Hy4-Flash: pictures take no VRAM of their own:** in v1.1.68 the engine kept up to 0.8 GB of VRAM free on the main GPU for a picture, and 8 GB cards read big pictures scaled down. A picture is now read in the engine's prompt buffers, which are idle while it is read, so no VRAM is kept for pictures: that room holds experts instead (on our one-V100 test PC, 53% of the routed experts in VRAM instead of 50%, as with pictures off), and 8 GB cards read pictures at full size (a 2048 x 2048 picture whole). On a PC where the experts do not all fit in VRAM, other experts now sit in VRAM, so answers can differ slightly from v1.1.68's with pictures on; they are the answers v1.1.68 gave with pictures off. `HY4_VISION_LEND=0` keeps the room free as before.
- **Hy4-Flash: long prompts read faster:** past 8,192 tokens the indexer's scores run on the tensor cores, and with tensor parallel each card picks the positions for its share of the prompt and the cards swap their picks. Prompt reading (prefill) against v1.1.68 on our test PC with three Tesla V100s (Maya-XS, tensor parallel): about +8% at 16K tokens, +28% at 64K and +56% at 128K; with one V100 and the CPU computing the other experts: about +7% to +14% from 16K tokens. Prompts up to 8,192 tokens are read exactly as before. Past that the scores are rounded to 16 bits, so a long prompt's answer can differ slightly in wording (in our checks the top token matched as often as between two prompt chunk sizes). NVIDIA only; AMD reads prompts as before. `HY4_IX_GEMM=0 HY4_SPARSE=0` reads them as in v1.1.68.
- **Hy4-Flash on AMD under Windows (experimental):** the setup no longer stops on a Windows PC with an AMD GPU (Strix Halo / Gorgon Halo, or a Radeon card): it builds Hy4-Flash's engine for AMD there as it does on Linux and says once that this is experimental - we have not run it on Windows ourselves. Tensor parallel is off there unless `--tp` asks for it, and on a Halo the engine counts only the memory Windows gives the GPU. If it misbehaves, please open an issue with the engine's log; [docs/AMD_MAYA.md](docs/AMD_MAYA.md#hy4-flash-under-windows-experimental) says how to fall back.
- **Hy4-Flash: longer contexts with KV streaming:** where the cache of a long context does not fit in VRAM, the engine can keep only the newest positions of the indexed layers' cache in VRAM and every position in RAM, and read the few positions each token looks at from RAM. `--kv-streaming on|off|auto` (off by default; `auto` streams only where the context does not fit any other way and the RAM holds the rows). The setup and the Models page now offer the contexts that fit this way and show the RAM they take (for example an 8 GB card reaches 256K instead of 32K). The answers are the same as with the whole cache in VRAM; it costs a few percent of speed where it streams (about 3-5% on prompts and decode at 128K on our one-V100 test PC), and nothing where it does not.
- **Hy4-Flash: DFly2 drafting:** besides Tencent's MTP block, Maya's sizes can draft with a small DFly2 drafter (one file a size, under 1 GB of VRAM where the MTP block takes about 4 GB), so cards too small for the block get drafting too. Where both fit, a short speed check at the first start keeps the faster of the two on that PC (`--speed-calibration` measures again); until then Maya-XS drafts with DFly2 and Maya-S, -M and -L with the MTP block. `--drafting on|off|mtp|dfly2|measure` picks by hand. As with the block, the model checks every drafted token, so Maya only writes tokens the model itself would pick. The drafter is loaded only where its room changes nothing else in the start (cache rows, picture size, prompt span, KV streaming); elsewhere the engine says so and decodes without drafts, so drafting on and off give the same answers. Decode against no drafting on our test PCs: an RTX 3050 8 GB card at a 4K context about +29% on code and +3% on chat (at 8K the drafter does not fit beside the F16 cache, and the setup says so and names the context that fits); a Radeon (Gorgon Halo) with Maya-XS about +40-85%; one Tesla V100 with the CPU computing the other experts about +38-41% on code and +6-13% on chat. DFly2 runs on one GPU (several GPUs keep the MTP block), and is off where the cache is streamed.
- **Hy4-Flash on AMD: prompts read about 2-2.5x faster, drafting about 30% faster:** on AMD the prompt's large matrix products now run through hipBLASLt with the fastest kernel measured for each shape on the PC (as DeepSeek and MiniMax already do), and the attention, the window products and the conversions got faster kernels. On our Gorgon Halo (Radeon 8065S) with Maya-XS against v1.1.68: prompt reading about 2-2.5x faster from 2K to 16K tokens, decode about +10% without drafting and +27-31% with it. The new matrix products sum in another order, so wording can differ slightly from v1.1.68 (as much as a different prompt chunk does; same quality in our checks); `HY4_LT=0` uses hipBLAS as before.
- **Fix: Hy4-Flash on AMD, drafting could change an answer's wording:** on AMD, the kernels that check drafted tokens rounded one term of the K-quant experts (Maya-L's) differently from the kernels that write a token alone, so an answer with drafting could differ from the same answer without it. They round alike now: drafting on gives exactly the answer of drafting off (checked with Maya-L and Maya-XS).
- **Hy4-Flash: faster decoding where the CPU computes experts (small cards):** the CPU threads that compute the experts outside VRAM prepare each token's inputs once instead of once per expert, and take their cores from the whole process. Decode against v1.1.68 on our test PCs, the same answers: one Tesla V100 about +8-12%, the Gorgon Halo PC with every expert on the CPU about +6-18%, an RTX 3050 8 GB card about +3-4%. In addition, for the 2-bit (IQ2_XXS) experts, the CPU can keep 4-bit copies of the busiest ones, which give exactly the same results and are faster on some CPUs: Maya measures this once per PC at the first start (`--speed-calibration` measures again) and keeps the copies only where answers come faster (our RTX 3050 PC: kept, about +7-12% more; our V100 PC: not kept). `HY4_Q4X=1` / `0` keeps them on or off by hand.
- **Hy4-Flash: faster decoding with drafts on tensor parallel, and on AMD (#1056):** where the main GPU is not one of the tensor-parallel GPUs, the output head and the drafts' head are split over the GPUs; a step can add a fourth draft while the drafts keep being right (`--draft-more`, `--draft-sure`, `--draft-streak`); the MTP block's passes skip the rows no draft needs; the Engram lookups run beside the GPUs; on newer GPUs (NVIDIA from Ampere on, AMD on Linux) a second GPU stream runs the indexer and the cache rows beside the rest (`HY4_IX_FORK` / `HY4_ATTN_FORK`; off on Tesla V100s, where it was slower); and the attention, indexer and low-bit matrix-vector kernels got faster. The same answers (greedy: every layout we checked, byte for byte). Decode on our test PCs with Maya-XS and the MTP block, against the same build without it: three Tesla V100s in tensor parallel about +9% on code, +10% on chat and +10% without drafts; two V100s about +10-12%; a main GPU outside the group (our three V100s with `--tp 2`) about +5-9%; the Gorgon Halo (Radeon 8065S) about +10% with drafts and +9% without; one V100 with the CPU lane about +1-3%; an RTX 3050 8 GB card unchanged.
- **Fix: Hy4-Flash's engine could end with a crash when Maya stopped it** (seen on AMD under Linux): after its answers, the engine's input thread could touch memory already freed at the stop, and the engine ended with a glibc error and a core dump instead of a clean exit. It now exits cleanly; the answers were never affected.
- **Monitor: Hy4-Flash's experts in VRAM under tensor parallel:** with two or more GPUs in tensor parallel, "Where the experts live" said no expert was in VRAM although every expert was on the cards (a user's report): the engine counted only one placeholder copy. It now counts every card's experts. Hover notes now explain Requests served, PCIe, System RAM and Disk read. The answers are unchanged.
- **Fix: GLM on Windows with a discrete Radeon card did not start** (#1035, #924): the start ended with "warmed expert tables did not upload". Maya looked for how much memory Windows lets it lock while the card was already nearly full, and that search left the card unusable for the rest of the start. On Windows with one discrete Radeon card, Maya now measures that limit before the expert pool is placed and sizes the RAM tier under it. Linux, NVIDIA, the APUs and PCs with several GPUs are unchanged. `MAYA_GLM_PIN_MEASURE_FIRST=0` brings back the old order. We have no such PC; a user is testing it.
- **Setup: a Hy4-Flash size too big for the card names itself:** for example "Hy4-Flash · Maya-S needs about 8.8 GB ...", and where a smaller size fits the card the setup names it and the command to set it up (Maya-XS for an 8 GB card). The engine's own message, when the model's parts do not fit at the smallest context, no longer suggests a smaller context.
- **Hy4-Flash: experts in VRAM that follow the answers (`HY4_HOT=1`, opt-in):** on a PC whose GPU holds only some of a layer's experts, the experts kept in VRAM follow the ones the answers use, swapped in during long answers and between requests, and the start places last time's most-used ones first. Off by default; with it off nothing changes. On, other experts sit in VRAM, so wording can differ slightly (same quality in our checks). Decode on our one-V100 test PC: about +22% with 16 GB of VRAM for the model, +7% with 12 GB, nothing on an 8 GB card (no experts there to swap).
- **Community fixes:**
  - Windows + AMD, GLM: the expert prefetch's copies (`MAYA_GLM_PF_CE`) are submitted at once, so the prefetch no longer stalls decoding (#1015).
  - AMD, EXL3: the matrix-vector kernel loads the next chunk's input before its weights - the same loads and the same results (#1013).
  - DeepSeek on two AMD RDNA3 cards: the buffers the cards sum their parts through are read uncached, so each card sees the other's writes (#1053).
  - The tokenizer says plainly when its token table is damaged, instead of a bare KeyError (#1014).
  - DeepSeek: a GGUF expert-cache move that fails is discarded instead of being used (#935).
  - Windows: the build log's text is no longer garbled, and MSVC's C4819 warnings are off (#894).
  - Docs: `MAYA_GLM_DSA_FFN_GRAPH` documented, and the KDA graph rows match the code (#1041).
  - AMD, GLM: switching conversations copies through one pinned buffer kept for the engine's life, so a switch no longer stops the answer (#1037).
  - AMD, GLM: the FP16 weight scratch is sized for `MAYA_GLM_PREFILL_BLAS` when that setting is on (#1047).
- **For developers:** when a GLM drafting step stalls, its log line now says what the stalled step waits for: a look-ahead read or a demoted expert's copy (#860). It only reports.
- **Docs:** the README (all four languages), docs/MEMORY.md, docs/MODELS.md and docs/SETTINGS.md say pictures work on every card that runs Hy4-Flash; docs/AMD_MAYA.md and docs/WINDOWS.md have the new Windows + AMD section.
- **Credits:** the faster Hy4-Flash decoding with MTP drafts on tensor parallel (#1056: the output and draft heads split over the GPUs, a fourth draft when the drafts are sure, leaner MTP passes, Engram lookups beside the GPUs, a second GPU stream on newer GPUs, faster attention, indexer and GEMV kernels) was contributed by @needmorevram. Faster long-prompt reading in Hy4-Flash (the indexer's scores on the tensor cores and the indexer's picks split over the cards) and the experts that follow the answers (`HY4_HOT`) build on ideas from @alesha-pro's Hy4-Flash engine work (the latter on an adaptive expert cache). Thank you both. The community fixes above are by @Mqrius, @pepuscz, @paltian, @TheArchitectit, @NektoDron, @Cayahuanca, @Andrey0710, @EncryptionLTD and @zehm. The rest of this release (the picture, prompt, drafting, KV streaming, AMD and Windows work, the GLM fix and the dashboard) is by @mw00 (peasantsmith).

## v1.1.68 - 2026-11-19

A new model: Hy4-Flash, Tencent's 220 B model, on an engine of its own, with Maya's own quants in four sizes for PCs from about 56 to 128 GB of RAM + VRAM and cards from 8 GB.

- **New model: Hy4-Flash:** Tencent's [Hy4-flash](https://huggingface.co/tencent/Hy4-flash) (220 B parameters; the Tencent Hy License) runs on a new engine, `maya-hy4`. Set it up with `./maya.sh --setup --model hy4-flash-maya-xs` (Windows: `START-MAYA.bat`), or pick "Hy4-Flash" in the setup's model list.
- **Maya's own quants of it:** four sizes are [available now](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF): **Maya-XS** (a model file of 44.8 GB, the routed experts in 2 bits; for PCs with about 56-64 GB of RAM + VRAM), **Maya-S** (53.0 GB, 2 bits on layers 1-23 and 3 bits on layers 24-41; 68-80 GB), **Maya-M** (68.4 GB, 3 bits; 80-96 GB) and **Maya-L** (89.5 GB, 4 bits; 104-128 GB). The setup lists them and recommends one by the PC's memory (`--model hy4-flash-maya-s`, `hy4-flash-maya-m`, `hy4-flash-maya-l` name one). Every size shares one n-gram table (63.4 GB, Tencent's own values): it is downloaded once, stays on the SSD and is read from there while the model answers, so it does not need to fit in memory. About 110 GB of disk in all for Maya-XS (116 GB for Maya-S, 132 GB for Maya-M, 153 GB for Maya-L); keep it on an SSD / NVMe, not a hard disk.
- **Setup and model picker:** the setup checks the PC and picks the layout and the context that fit the card by itself (4K to the model's 1M, each offered where it fits the VRAM). For a card of 8 GB it picks a layout of Maya-XS made for small cards (slightly lower quality), with contexts up to 32K. A card with less than about 7 GB of free VRAM cannot run the model, and the setup says so. It downloads the files from Maya's repo, builds the engine's index of them and writes the config. `--model-dir <folder>` uses files you already have.
- **Drafting on Maya's sizes:** Maya-XS, Maya-S, Maya-M and Maya-L draft with Tencent's MTP block, the block Tencent's own GGUF files carry: it guesses the next tokens and the model checks every one, so Maya only writes tokens the model itself would pick. The block is one extra file for every size (7.5 GB, in Maya's repo, downloaded once by the setup). It takes about 4 GB of VRAM, so the setup turns drafting on where that fits beside the model (cards from about 16 GB) and leaves it off on smaller cards; `--drafting off`, or Drafting on the Models page, turns it off. On our test PC (one Tesla V100, the other experts computed on the CPU), decode with drafting on against off was about 20-40% faster on code, thinking answers and tool calls and about 7-20% faster on plain chat, with Maya-XS and Maya-L; a long prompt is read up to about 20% slower with it, because the block reads the prompt too.
- **Prompt reading sized to the cards:** the engine reads a prompt in chunks and picks the chunk at every start: the largest of 4096, 2048 and 1024 tokens that the VRAM holds beside the model, its cache and the pictures' room (pictures and the context always go first; a larger chunk never costs tensor parallel). Larger chunks read long prompts faster. Its start line says which; `--chunk N` (Prompt chunk on the Models page) sets one by hand, and a card of 8 GB keeps its own small chunk. See [docs/SETTINGS.md](docs/SETTINGS.md).
- **Long prompts on NVIDIA:** on prompts beyond 8,192 tokens, twelve of the model's layers keep their attention on the tensor cores up to 16,384 or 24,576 tokens where that is the faster way. The engine picks the span at every start by what the VRAM holds beside everything else (0.1-0.3 GB a card; it never costs a start, the layout, the context, the pictures or an expert its place in VRAM). It applies where NVIDIA GPUs hold the whole model; a single card that shares the experts with the CPU, and AMD, keep 8,192 unless `HY4_DENSE_MAX` names a span. The model looks at the same positions either way.
- **Tencent's own Q4_K_M, with drafting:** the same setup also offers Tencent's own Q4_K_M (AngelSlim's GGUF) after Maya's sizes, or directly with `--model hy4-flash-q4_k_m`: it carries the model's MTP block, so it drafts (`--drafting off` turns that off). It needs about 170 GB of RAM + VRAM and was run on Linux with NVIDIA RTX 30 / A100 and newer cards.
- **The model's own defaults:** Tencent's sampling (temperature 0.9, top-p 1.0), the release's own chat template, and its two thinking levels: High (the default) and Off; any other level asked for runs at High. Tool calls work, and the loop guard is on as for every model.
- **Pictures, and a 256K context for the Q4_K_M:** Hy4-Flash reads pictures with its own vision tower, run in the engine a picture at a time. The setup downloads the vision file with the model (Maya's sizes: Maya's own, 0.8 GB; `--no-vision` skips it), and Images on the Models page turns pictures on or off. The tower's weights stay in the file; a picture takes up to 0.8 GB of VRAM while it is read, kept free on the main GPU - a card with less room beside the model (8 GB cards) reads smaller pictures: big ones are scaled down to what fits. Tencent's own Q4_K_M is offered up to a 256K context (its cache in 8-bit rows where tensor parallel needs them to hold it).
- **Dashboard:** Hy4-Flash has its entry on the Models page (load, unload, delete; context, GPUs, tensor parallel, prompt chunk, CPU threads, VRAM kept free), the chat offers its thinking levels High and Off, and the Monitor shows the experts on the GPU against those computed on the CPU and the n-gram table's read time.
- **Engine work for our files and small cards:** the engine reads the token embeddings and matrices in the types Maya's files use, keeps the n-gram table on the disk instead of mapping it into memory in the background (`HY4_EG_POPULATE=1` restores that), and the pack ignores the model's other files. The CPU threads that compute the experts outside VRAM stay busy through an answer instead of sleeping between layers: decoding is faster, and the CPU runs hotter while the model answers (`HY4_LANE_WAITS=0` turns that off; docs/SETTINGS.md).
- **Hy4-Flash on AMD (Linux), Strix Halo and Gorgon Halo first:** the engine builds for AMD GPUs too (`./maya.sh --setup --backend hip --model hy4-flash-maya-xs`). On a Strix Halo / Gorgon Halo the whole model sits in the GPU's memory where the PC's memory holds it (64 GB: Maya-XS, 96 GB: Maya-M, 128 GB: Maya-L), with pictures, tool calls and both thinking levels; the setup says what fits. Run on a Gorgon Halo with the Radeon alone. With an AMD GPU on Windows it has not been tested yet.
- **Known limits:** NVIDIA on Linux and Windows, AMD on Linux (not AMD on Windows yet, not Mac); pictures need about 0.8 GB of VRAM beside the model for the largest ones, so 8 GB cards read them scaled down; one request at a time (no `--parallel`): concurrency is coming soon.
- **Docs:** Hy4-Flash in the README (all four languages), docs/MODELS.md, docs/SETUP.md, docs/MEMORY.md and docs/SETTINGS.md.
- **Credits:** the base NVIDIA engine for Hy4-Flash (`maya-hy4`) and vision support were contributed by @needmorevram (#1040, #1051). The AMD device code is from @Cass67. The Maya quants, the setup and model picker, drafting for Maya's sizes, small-card and Windows support, AMD and Halo support, the prompt-reading work and the dashboard integration are by @mw00 (peasantsmith).

## v1.1.67 - 2026-11-18

A correctness fix for GLM on PCs where the experts do not all fit in VRAM, GLM now starts on a small graphics card instead of refusing, a fix for fresh installs on Windows, a little more GLM speed on the AMD + NVIDIA pair, and more exact wording about drafting.

- **Fix: GLM could compute an expert with another expert's weights:** on a PC where some of GLM's experts sit in RAM, Maya moves experts between RAM and VRAM while it writes. An expert could be moved into VRAM twice at the same moment; once both copies had left again, Maya could still look for it in a place in RAM that by then held a different expert, and used that one's weights under its name. There was no error, only answers that were slightly off, and how often it happened grew with the share of the experts kept in RAM. An expert is now in VRAM only once, and a place in RAM is never reused while anything still points at it. Who is affected: GLM (GLM-5.3-Flash and GLM-5.3) on PCs where part of the experts sit in RAM; a PC whose VRAM holds every expert is not. On an affected PC answers can differ from v1.1.66, because they are now correct. Speed is unchanged.
- **GLM decode on the AMD APU + NVIDIA GPU pair, about 4% more:** about +4% decode on top of v1.1.66 with a Tesla V100 beside the APU, measured as an A/B on the same PC (GLM-5.3-Flash Maya-S), with the same answers. Between the NVIDIA card's calls the integrated GPU had nothing to do and its clock dropped; Maya now keeps the integrated GPU busy with a tiny task while an answer is written, so its clock stays up. This costs power while an answer is written: measured about 2 W more on the APU and about 2 W more on the NVIDIA card (it waits less), about 4 W for the pair. It stops when the answer ends, and the energy per token is about 2% lower, because the answer is finished sooner. Maya times both ways during the first answers and keeps the integrated GPU busy only where that is faster on your PC. `MAYA_GLM_HELPER_WARM=0` turns it off.
- **What drafting guarantees, said exactly:** with drafting (the MTP block or a DFlash2 drafter) the model checks every drafted token, so Maya only writes tokens the model itself would pick. The docs and the setup text said "the same answers" as without drafting, which was too strong: a drafter takes VRAM, so on a PC where the experts do not all fit, other experts sit in VRAM, and answers can differ from a run without the drafter. The docs and the setup text now say this.
- **Fix: the setup on Windows could stop while unpacking llama.cpp:** from a folder such as `C:\Users\<name>\project-maya` with a name of six letters or more, one file's path passed Windows' limit of 260 characters during the unpack, and the setup ended with "No such file or directory". The unpack no longer depends on that limit, so a fresh install works whether or not Windows' long paths are switched on.
- **Setup: the model menu:** GLM-5.3 (744B) has a row of its own, after GLM-5.3-Flash, and each of the two rows then lists that model's files only. The MiniMax and Qwen rows no longer say "new", and the Qwen row is the model's name alone (Qwen-3.8-Flash-Next); its files are named on the next screen as before.
- **GLM starts on a small graphics card instead of refusing:** on a card with too little VRAM left for GLM's experts (for example GLM-5.3-Flash on an 8 GB card that also drives the desktop), Maya stopped at start with "no room for the expert pool". It now starts anyway: the experts stay in RAM and are computed on the CPU, or sent to the card just for the token that needs them. The answers are the model's as before; writing and reading prompts are much slower than on a card that holds the experts, drafting is off there, and the start's log says so. One GPU only; PCs that started before start and run exactly as before.
- **Setup: said before the download when GLM-5.3-Flash will be slow on your card:** on a PC with one NVIDIA card, the setup now works out whether the card can hold the quant you pick: the weights the card always holds, the context, the engine's working memory and the smallest expert pool, against the card's VRAM less what the desktop and other programs use on it now. Where the experts do not fit (an 8 GB card that also drives the desktop), the model menu marks the row "runs slowly on this PC's 8 GB card (experts on the CPU)", the setup says so before the download and names the quants that do fit, and it goes on. Where the card is too small even for the weights it always holds, the row says "does not fit" and the setup stops before any download (`--force-fit` sets it up anyway). Two GPUs or more, AMD and Mac are not judged, as before.
- **For developers:** `MAYA_GLM_TIER_VERIFY=1` (off by default, a diagnostic) checks GLM's expert tables after every token and reports an entry that points at the wrong place. It only reports.

## v1.1.66 - 2026-11-17

GLM decodes about 19% faster on an AMD APU + NVIDIA GPU pair with the same answers, two DeepSeek sizes can be installed side by side, DeepSeek's drafter experts are placed by how much they are used, and the idle sleeps are settings.

- **Faster GLM decode on the AMD APU + NVIDIA GPU pair:** about +19% decode with a Tesla V100 beside the APU, measured as an A/B on the same PC (GLM-5.3-Flash Maya-S). The NVIDIA card reads each weight once per layer instead of twice while it checks drafted tokens, and the pair exchanges a whole layer of that check in one call instead of one call per token. Maya times both ways on your PC during the first answers and keeps the faster one, and it only makes that choice where both ways give the same answers (every expert in VRAM or on the helper GPU); everywhere else it keeps the order used so far. Every answer is bit for bit the same as before.
- **Fix: two DeepSeek sizes side by side:** setting up a second DeepSeek size (for example Maya-S beside Maya-XS) replaced the first one's config, so the Models page showed only one of them and listed the other's files under "Files no model uses". Each size now gets its own config and both stay on the Models page. If you already hit this: after updating, click Download once on the missing size - Maya finds its files complete, downloads nothing again and only writes its config.
- **DeepSeek: the drafter's experts count in the expert profile (#501, @noonghunna):** experts used by DeepSeek's drafter were never counted, so they were placed wherever room was left, and VRAM could stay unused on a second GPU. They are now counted like all the others. The profile fills in as you use the model: once a start uses the new profile, which experts sit in VRAM can change, and with that DeepSeek's answers can differ slightly from v1.1.65.
- **Idle CPU use: the idle sleeps are settings (#951, @vbooka1):** how long an idle engine sleeps between looks for work can now be set at run time: `MAYA_GLM_SERVICE_NAP_US` and `MAYA_GLM_SERVICE_SLEEP_MS` for GLM, `MAYA_DS4_SERVICE_NAP_US` and `MAYA_DS4_SERVICE_SLEEP_MS` for DeepSeek. Longer sleeps lower the CPU use of a waiting server; the first token after a pause can wait up to one sleep. The defaults are the lengths used so far, so nothing changes unless you set one (docs/SETTINGS.md).
- **Finding a GLM prompt fault on many GPUs (#1004, @GravelRashNZ):** when a GPU fault stops GLM while it reads a prompt, the error now names the GPU and the layer. `MAYA_GLM_PREFILL_CHECK=1` (off by default, a diagnostic that slows prompts down) also names the step that failed. It only reports.
- **Community fixes:**
  - Web chat: Enter that confirms a Japanese or Chinese input conversion in Safari no longer sends the message (#927, @takahiro-blab).
  - Setup: the vision files of a DeepSeek GGUF placed directly in the models folder stay inside that folder (#973, fixes #972, @mercant1982).
  - Setup: AMD cards count in the model recommendation, and a card reporting 19.98 GB is treated as a 20 GB card (#923, @Mqrius).
  - DeepSeek: stopping an answer during a shared start no longer disturbs the next request (#906, @markrussi).
  - Server: `MAYA_PAR_MAX` caps a config's `--parallel` before the engine starts, opt-in (#880, @pietroMastro92).
  - DeepSeek EXL3: `tools/ds4/reorder.py` reorders third-party shards into the order Maya reads fastest (#929, @gopinath87607).
  - Docs: uneven GGUF splitting over PCIe can make prompt reading much slower (#940, @mercant1982).
  - Tests: one test no longer leaves a global setting changed (#982, @mercant1982).
- **README:** new speed rows from community reports (#938 @oscarlius, #978 @wairentiun, #997 @atollerus-tm, #999 @kai-r, #1005 @Andrey0710) and bench results for `--parallel` on three V100s (#989, @noahark), in all four languages.

## v1.1.65 - 2026-11-16

A stability release: fixes for start-up and loading failures on AMD and Windows, a steadier AMD + NVIDIA pairing, clearer errors when the engine fails, and a test suite where a red test always means something.

- **Fix: GLM on two 16 GB AMD cards found no room for the experts (#899, @bob-u):** on Linux with AMD GPUs, the free VRAM read right after Maya's budget check could still count the checked memory as used, so the expert pool got 0 slots and the engine stopped at start. Maya now waits until the freed memory reads as free again (`MAYA_GLM_POOL_CHECK_WAIT_MS`, Linux HIP only). The automatic layer split works again; the manual split is no longer needed.
- **Fix: DeepSeek on Windows with several NVIDIA GPUs failed with "0 MiB free" (#794, @wolfwoof88, @benjaminfphillips and @KuroNekoMaid):** pinning the RAM copy of the experts could leave every GPU without usable VRAM on Windows. Maya now reads each GPU's free VRAM before and after the pin, and undoes the pin by itself when it leaves a GPU nearly empty, so `DS4_COPY_PIN=0` is no longer needed. When the free VRAM cannot be read, the load line now says why instead of "0 MiB free".
- **Steadier AMD + NVIDIA pairing:** the APU side now imports the shared expert memory in a way the AMD driver does not track, so Linux moving memory around no longer pauses it for seconds at a time. GLM-5.3 (744B) still starts on the APU alone unless you use `--mixed-gpus on`.
- **The same answers on every install of the AMD + NVIDIA pairing:** how the pair splits prompt work between the CPU and the GPUs no longer depends on a few percent of difference in each build's measured CPU timing, so two installs of the same model on the same GPUs give the same answers (`MAYA_GLM_LANE_STEPS=0` restores the old behaviour). EXL3 answers on the pair can differ slightly from v1.1.64.
- **Clearer errors when the engine fails (#827, @anbow1):** an answer the engine stops because of a GPU fault is now reported as an error, not as "length". Streamed answers keep the text already sent and end with the API's own error event; other requests get HTTP 422 with type `engine_error` (not retried automatically by the OpenAI and Anthropic SDKs), the reason, the position and the partial text. The console line now names the failed step, the position and the context size.
- **Finding a GLM drafting stall (#860, @githug2024):** if one drafting step takes longer than 20 s, the log now prints a `glm stall:` line saying where each GPU is stuck (`MAYA_GLM_STALL_S`). It only reports.
- **Smaller fixes:**
  - The "use a smaller `--vram-reserve-mib`" hint now only appears when it can help, and says that setting the reserve by hand turns off its automatic shrinking.
  - The help says which flags a start of an existing config ignores.
  - A speed calibration you ask for by name now runs when a GPU only holds a display's memory, with a warning; it still refuses while another Maya model is loaded.
  - AMD install docs: what to do when Ubuntu's rocWMMA package lacks headers.
  - `strata-device` accepts GPUs from compute capability 6.0, like the rest of Maya.
- **Tests:** every known failing or flaky test now has its cause fixed: tests that need model files skip with the reason instead of failing, slow GPU tests are 5-8 times faster, tests that clashed in parallel runs no longer do, and the Windows and `nohup` runs pass.

## v1.1.64 - 2026-11-15

EXL3 models now pair an AMD Strix Halo or Gorgon Halo APU with an NVIDIA GPU too, GLM-5.3-Flash EXL3 prefills up to 2.5 times faster on the pair, and DeepSeek on several GPUs decodes as fast as before v1.1.58 again.

- **New: EXL3 on an AMD Halo APU + NVIDIA GPU (Linux, experimental):** GLM-5.3-Flash's EXL3 quants now run on both GPUs at once, like the GGUF quants since v1.1.62. Maya tunes itself: the first start measures the APU alone and the pair, and keeps the pair only where it is faster. `--mixed-gpus off` turns it off.

  A/B on the same PC (tokens per second; A = the APU alone, B = the APU and the NVIDIA GPU together; GLM-5.3-Flash EXL3 3.05 bpw):

  | | A | B | Change |
  |---|---|---|---|
  | Decode, question 1 | 21.3 | 24.7 | +16% |
  | Decode, question 2 | 20.7 | 21.7 | +5% |
  | Prefill, 512 tokens | 40 | 91 | +128% |
  | Prefill, 1K tokens | 62 | 116 | +87% |
  | Prefill, 2K tokens | 92 | 146 | +59% |
  | Prefill, 8K tokens | 134 | 333 | +149% |

  A short chat message now gets its first token in about 1 s instead of about 3 s on the pair.

- **Steadier AMD + NVIDIA pairing:** the APU side now shares the model's memory with the NVIDIA card in 1 GB pieces. The AMD driver's pauses of the APU side (seconds to minutes when Linux moved memory) became much rarer. GLM-5.3 (744B) still stays on the APU alone unless you start it with `--mixed-gpus on`.
- **Where the model lives on the pair:** the experts the NVIDIA card does not hold stay in ordinary system RAM, shared by both GPUs, not in the APU's BIOS VRAM carve-out. There is one copy of the model, only activations cross between the GPUs, and no large BIOS VRAM reserve is needed (now in docs/SETTINGS.md).
- **Fix: DeepSeek decode on several GPUs (#956, @speja969 and @mgabor3141):** since v1.1.58, DeepSeek on a layer split or `--tp` could keep its PCIe expert lane on when it gained nothing, which cost about 4-5% decode on the reporters' PCs. On several GPUs the lane now turns off again unless it measures faster, as in v1.1.57; one GPU is unchanged. `DS4_STREAM_TIE=keep|off` forces either rule. The first start after the update measures again.
- **Qwen GGUFs with mixed expert formats:** Maya now runs Qwen GGUF quants whose expert gate and up weights use different formats in a layer (for example unsloth's UD-IQ1_S of Qwen3.8-Flash-Next). Every other quant packs and answers exactly as before.
- **MiniMax: damaged model files are caught (#672, @tanutanu56):** the setup now checks MiniMax GGUF files already in your model folder by their checksum, once, and says which file to download again if one does not match. Before, it checked their size only. If the router still meets broken numbers, the error now says where they come from instead of naming an impossible expert.

## v1.1.63 - 2026-11-14

Fixes for v1.1.62: the DeepSeek engine builds on Windows again, and GLM on an AMD APU paired with an NVIDIA GPU no longer restarts its engine before every request.

- **Fix: DeepSeek on Windows with an NVIDIA GPU (#983, @pietroMastro92):** v1.1.62's DeepSeek engine did not compile on Windows, so the setup could not update it. The new two-GPU code used Linux-only calls; it compiles on Windows again, and nothing else changes there.
- **Fix: GLM on an AMD APU + NVIDIA GPU (Linux):** after a context change, an engine restart or an idle unload, Maya started the engine again before every request, about a minute each. It now starts once and stays running.

## v1.1.62 - 2026-11-13

AMD Strix Halo and Gorgon Halo APUs (Ryzen AI Max) can now be paired with an NVIDIA GPU: Maya runs one model on both at once, with GLM-5.3-Flash prefilling up to 3 times faster and DeepSeek-V4.1-Flash decoding up to 18% faster than on the APU alone.

- **New: an AMD Halo APU and an NVIDIA GPU sharing one model (Linux, experimental):** the AMD side runs on ROCm (HIP) and the NVIDIA side on CUDA, both drivers loaded side by side in one PC. The NVIDIA card can sit in a USB4/PCIe dock. The two GPUs share one copy of the model in the APU's system memory: each computes its own part of every layer, and while it runs only activations cross between them, not the model's weights. For GLM-5.3-Flash the NVIDIA card runs attention, the KV cache, drafting and the most-used experts, and the APU computes every other expert in place from its own memory. For DeepSeek-V4.1-Flash the APU runs the whole model and the NVIDIA card computes its most-used experts for it.
  - **Maya tunes itself:** when it finds both GPUs, the setup builds both engines and the first start measures each model on the APU alone and on both. It keeps both only where that is more than 3% faster; the Models page then shows "AMD + NVIDIA". `--mixed-gpus off` (or `"mixed_gpus": "off"`) turns it off.
  - **Answers** repeat run to run, and can differ slightly from the APU alone.
  - **GLM-5.3 (744B)** stays on the APU alone unless you start it with `--mixed-gpus on`: on some starts it stalls for a while on this setup.
  - **Tested on** a Gorgon Halo APU (Radeon 8065S) with a Tesla V100 32 GB in a USB4 dock, ROCm 7.14 and CUDA 12.4. Strix Halo uses the same AMD code.

  **Biggest gains, A/B on the same PC** (tokens per second; A = the APU alone, B = the APU and the NVIDIA GPU together)

  | | A | B | Change |
  |---|---|---|---|
  | GLM-5.3-Flash prefill, 32K tokens | 293 | 901 | +208% |
  | GLM-5.3-Flash prefill, 8K tokens | 315 | 837 | +166% |
  | GLM-5.3-Flash prefill, 2K tokens | 310 | 591 | +91% |
  | GLM-5.3-Flash decode | 26.6 | 32.1 | +21% |
  | DeepSeek-V4.1-Flash decode | 36.8 | 43.5 | +18% |
  | DeepSeek-V4.1-Flash prefill, 32K tokens, `--mixed-gpus split` | 615 | 1,062 | +73% |

  **All measurements**

  GLM-5.3-Flash (Maya-S)

  | | A | B | Change |
  |---|---|---|---|
  | Decode, question 1 | 30.2 | 34.4 | +14% |
  | Decode, question 2 | 26.6 | 32.1 | +21% |
  | Prefill, 2K tokens | 310 | 591 | +91% |
  | Prefill, 8K tokens | 315 | 837 | +166% |
  | Prefill, 32K tokens | 293 | 901 | +208% |

  DeepSeek-V4.1-Flash (Maya-XS)

  | | A | B | Change |
  |---|---|---|---|
  | Decode, question 1 | 36.8 | 43.5 | +18% |
  | Decode, question 2 | 29.6 | 31.4 | +6% |
  | Decode, question 3 | 44.7 | 49.6 | +11% |
  | Prefill, 2K tokens | 283 | 322 | +14% |
  | Prefill, 8K tokens | 475 | 528 | +11% |
  | Prefill, 32K tokens | 615 | 696 | +13% |

  DeepSeek-V4.1-Flash (Maya-XS) with `--mixed-gpus split`, for long documents: the NVIDIA card runs the first layers instead (decode is 1-4% slower than the APU alone)

  | | A | B | Change |
  |---|---|---|---|
  | Prefill, 2K tokens | 283 | 348 | +23% |
  | Prefill, 8K tokens | 475 | 674 | +42% |
  | Prefill, 32K tokens | 615 | 1,062 | +73% |

  With DeepSeek, requests with pictures, log-probabilities or refusal ablation run on the APU alone.

- **Faster: GLM decode after a prefill on AMD APUs under Linux:** GLM-5.3-Flash (Maya-S) on the APU alone, v1.1.61 against v1.1.62. The answers now repeat run to run. Prefill and decode in a fresh chat are unchanged.

  | Decode right after | v1.1.61 | v1.1.62 | Change |
  |---|---|---|---|
  | a 2K-token prefill | 20.9 | 29.2 | +40% |
  | an 8K-token prefill | 19.7 | 20.7 | +5% |
  | a 32K-token prefill | 16.6 | 21.0 | +27% |

## v1.1.61 - 2026-11-12

DeepSeek reads prompts up to 17% faster on AMD Ryzen AI Max APUs with the same answers, a fast prompt reading switch, faster EXL3 decode on AMD, and prompt lookup for MiniMax on one GPU.

- **Faster: DeepSeek prompt reading on AMD Ryzen AI Max APUs:** Maya-XS reads prompts 14-17% faster than in v1.1.60 at every length from 2K to 128K tokens, and Maya-S 8-9% faster at 8K-32K, with identical answers. Each expert's weights are now unpacked once for more prompt rows, and the sparse attention handles all head groups of a token together without memory bank clashes. Measured on a Ryzen AI Max APU; other RDNA3 GPUs (Radeon RX 7000) use the same code.
- **Faster: DeepSeek EXL3 decode on AMD:** EXL3 quants decode 5-8% faster than in v1.1.60 on a Ryzen AI Max APU, with identical answers (thanks @pepuscz for #945).
- **DeepSeek: fast prompt reading (opt-in):** Models page > Speed > Fast prompt reading (or `"fast_prefill": true`, `--fast-prefill on`). For shorter prompts, the later layers also skip the rows that cannot affect the answer: on a Ryzen AI Max APU Maya-XS reads prompts about 14% faster at 2K and 12% faster at 8K than with it off. The answers can shift slightly, so it is off until you switch it on.
- **MiniMax: prompt lookup on one GPU:** where an answer repeats earlier text (code edits, tool-call arguments, quoted text), the tokens that followed it earlier are checked in one step. On one GPU it is on: code and tool calls decoded about 6% faster than in v1.1.60 on our test PC, with the DSpark draft on. On several GPUs it is your choice (`--suffix-draft 3`).
- **Setup: the speed calibration now measures code and tool calls too:** DeepSeek's and MiniMax's draft (DSpark) is kept or turned off by its speed on chat, code and tool calls together, not chat alone, so it stays on where it speeds up coding work. It applies the next time you run the setup.

## v1.1.60 - 2026-11-11

GLM-5.3-Flash decodes faster again on AMD Ryzen AI Max APUs (up to ~0.8% vs v1.1.59, back to v1.1.56's speed), turboderp's 2.25 bpw EXL3 quant of DeepSeek in the setup, DFlash2 drafting for GLM-5.3 (744B) as an opt-in, and fixes.

- **Faster: GLM-5.3-Flash on AMD Ryzen AI Max APUs:** drafting decode is up to ~0.8% faster than in v1.1.59, back to v1.1.56's speed, with identical answers (how much depends on the system's state; sometimes there is no difference). Since v1.1.57 a routing buffer sized for GLM-5.3 (744B) slowed it; AMD builds now size it for the model. NVIDIA is unchanged.
- **turboderp's DeepSeek-V4.1-Flash EXL3 at 2.25 bpw in the setup:** [turboderp's 2.25 bpw EXL3 quant](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw) of DeepSeek-V4.1-Flash-1017 is now in the setup's DeepSeek list (`--ds4-quant exl3-2.25`), the smallest of its EXL3 options: 158.6 GB of weights, about 160 GB of VRAM and RAM added together (192 GB recommended); 362 GB on disk with its Engram tables (an install of another EXL3 quant shares them). Every file is pinned and checked by size and sha256. Pictures work: the setup uses DeepSeek's own vision tower, shared with a GGUF install. DeepSeek's sampling and effort, DSpark drafting (chosen by the speed calibration) and the refusal ablation switch work as with the other EXL3 quants. It is listed, never recommended over Maya's own quants. Thanks to turboderp for the quant.
- **GLM-5.3 (744B): DFlash2 drafting as an opt-in:** `--dflash GGUF` in a GLM-5.3 config's `"args"` is no longer refused: it drafts with Anbeeld's [GLM-5.3-DFlash2-GGUF](https://huggingface.co/Anbeeld/GLM-5.3-DFlash2-GGUF) (CC BY-NC-ND 4.0: non-commercial use only) in place of the model's MTP block, and the engine checks that the drafter was made for GLM-5.3. The setup does not offer it: GLM-5.3 keeps drafting with its MTP block by default, which was faster at the default sampling everywhere we measured.
- **README:** speed rows from community reports (#890 thanks @imaginitivename, #895 thanks @digitalhomesteader, #905 and #908 thanks @pepuscz, #934 thanks @bob-u, #939 thanks @scranst, #942 thanks @rim-jaynor), in all four languages.
- **Fixes:**
  - GLM-5.3 (744B) on AMD Ryzen AI Max APUs: the setup's context recommendation now keeps 4 GB more free for the engine's own buffers, so with GLM-5.3-Maya-XS on a 192 GB APU it recommends 32K instead of 64K, where a few experts were still read from the SSD. A longer context given with `--context` or kept from an earlier setup stays, with the warning.

## v1.1.59 - 2026-11-11

Refusal ablation for DeepSeek, MiniMax and GLM-5.3-Flash, Turbo for GLM-5.3 (744B), a setup that recommends the quant and context your PC's memory holds, and fixes.

- **The setup recommends the quant your PC holds:** every model's list (GLM-5.3-Flash, GLM-5.3 (744B), DeepSeek and MiniMax) now recommends the largest quant, no larger than the model's usual pick, whose files plus the default context's cache fit in your VRAM and RAM together (with 6 GB left for the system), so no expert has to be read from the SSD while it answers. When less than a fifth of it would be in GPU memory, the next smaller one is recommended; when none fits, the smallest. An AMD Ryzen AI Max APU (Strix / Gorgon Halo) and a Mac count their shared memory once. Every quant stays in the list, and ids, names and downloads are unchanged. For GLM-5.3 (744B) the recommendation is at most GLM-5.3-Maya-XS; the larger quants stay listed.
- **GLM-5.3 (744B) on unified-memory APUs: a context that keeps the whole model in memory:** on an AMD Ryzen AI Max APU the setup recommends the largest context whose cache still leaves room for all of the model in memory, and says so in one line. A longer context, given with `--context` or chosen by an earlier setup, is kept, with a warning that some experts are then read from the SSD.
- **Turbo for GLM-5.3 (744B):** the Turbo button is now offered for GLM-5.3 too, with its own setting: when a token's experts are chosen, the ones already in VRAM are preferred (`MAYA_GLM_ROUTE_AFFINITY=0.2`), and the context is set to 32K. With GLM-5.3-Maya-XS, part of it outside VRAM, this decoded about 22-25% faster than without it on our test PC. Like every Turbo setting it changes the answers; it stays off until you switch it on, and switching it off restores your settings exactly. GLM-5.3-Flash's Turbo is unchanged.
- **Dashboard: "Saved" for chat defaults:** Settings > Chat defaults shows a small "Saved" tick beside its title after every change.
- **Refusal ablation for DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash and GLM-5.3-Flash:** Maya's own direction files are now in each model's repo; the setup downloads the model's file and the Models page shows its switch. It is off until you switch it on (the Models page, or a request's `"ablate"`), and with it off the answers are the same as before. On our held-out test prompts the share of refused requests went from 98% to 1% (DeepSeek), 100% to 7% (MiniMax) and 100% to 4% (GLM-5.3-Flash), with no more refusals of ordinary requests than without it. Fitting your own direction with `tools/ablate_fit.py` now works on MiniMax (it stopped with an error before) and gives a usable direction on GLM-5.3.
- **Fixes:**
  - GLM-5.3 (744B) and GLM-5.3-Flash keep their own chat defaults on the dashboard: changing one no longer changes the other. GLM-5.3 starts once from the values you saved before.
  - `--parallel` with fair slices (`MAYA_FAIR_SLICE_S`): one waiting request now pauses one running answer instead of every running answer, so the others keep going (thanks to @HTsulfuric, #883).
  - DeepSeek with `DS4_LENT_RAM_GB`: a failed copy into the RAM copies no longer makes every request fail with HTTP 400; the copies turn themselves off and prompts run as they do without the setting, with the same answers (#884).
  - DeepSeek on NVIDIA tensor-parallel pairs: `MAYA_DS4_HIP_PEER_AR=auto` / `1` reaches the direct GPU-to-GPU prompt all-reduce again, as in v1.1.54 (since v1.1.55 it was skipped whenever `MAYA_DS4_AR2` was not set); `auto` compares the transports at startup as before. The answers are the same.

## v1.1.58 - 2026-11-10

GLM-5.3-Maya-XS, Maya's own quant of GLM-5.3 (744B) at 170 GB, faster GLM-5.3 decode and drafting, DeepSeek's one-GPU decode back to speed (#920), and fixes.

- **GLM-5.3-Maya-XS:** Maya's own quant of [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) (744B), the routed experts in ~1.6 bits: 170.0 GB in 4 files, and as close to the original as unsloth's UD-IQ1_S (the same mean KL divergence, 0.506; the same top token 81.8% of the time) at 78% of its size.
  - **The files:** [peasantsmith/GLM-5.3-Maya-GGUF](https://huggingface.co/peasantsmith/GLM-5.3-Maya-GGUF), pinned and checked shard by shard: `./maya.sh --setup --model glm-5.3-maya-xs` (Windows: `START-MAYA.bat --setup --model glm-5.3-maya-xs`), or pick it in the setup's list or on the dashboard's Models page (among Maya's quants). It is shown as "GLM-5.3 (744B) · Maya-XS".
  - **Memory:** about 176 GB of VRAM and RAM together keeps every expert in memory (192 GB recommended, [docs/MEMORY.md](docs/MEMORY.md)); with less, the rest is read from the SSD while it answers. The setup counts its own dense weights when it offers the contexts that fit your GPUs.
  - NVIDIA from the Tesla V100 on and AMD (the Strix and Gorgon Halo included), Linux and Windows; text only, as GLM-5.3 itself; drafting with its own NextN block.
- **GLM-5.3: the GGUF's Q8_0 attention weights as they are:** the pack keeps GLM-5.3's Q8_0 attention weights (k_b / v_b) in Q8_0 instead of converting them to BF16 - the GGUF's own values, so answers can differ slightly from v1.1.57's. Fewer bytes are read per token, which helps most on a Gorgon Halo. An existing GLM-5.3 pack is rebuilt once by the next setup; `MAYA_PACK_NATIVE32=0` keeps the conversion.
- **Faster CPU part of the decode, on by default:** where experts are computed on the CPU (x86-64 CPUs with AVX2, FMA and F16C), four rows of an expert's matrix are now computed at once - the same answers bit for bit. `MAYA_GLM_LANE_ROW4=0` turns it off.
- **GLM-5.3 on an AMD Ryzen AI Max APU (Strix / Gorgon Halo):**
  - **Drafting on one GPU, chosen by measurement:** drafting with the model's MTP block is now set by the speed calibration: the setup measures decode with drafting and without it on four short chats (code, an explanation, an email and a thinking answer) and keeps the faster. (Before, one-GPU drafting was always off for GLM-5.3.) Your own `MAYA_GLM_MTP_DECODE`, DFlash2, discrete GPUs and two GPUs are not touched.
- **Reproducible GLM prompt reads (opt-in):** `MAYA_GLM_PREFILL_STABLE=1` computes every expert product of a prompt the same way whatever the expert cache holds at that moment, so the same prompt read again after other requests gives the same numbers (useful for A/B checks). It costs about 2-5% prompt speed; off by default (the launches of v1.1.57).
- **GLM-5.3 and GLM-5.3-Flash drafting:**
  - The multi-token GEMV now covers Q5_K weights too: draft verification and draft blocks read each weight once for all their tokens; the answers are unchanged.
  - GLM-5.3 on several GPUs: the prompt's hand-over between GPUs copies a quarter of the bytes it did, and `"spec": 1` in a request now turns drafting off for it, as on one GPU.
  - GLM-5.3 on three or more GPUs: answers in Chinese, Japanese, Korean and other scripts are drafted again (the drafts return to the whole vocabulary while the answer is outside the Latin/code one); on one GPU the same rule works again.
  - GLM-5.3: `MAYA_GLM_SPEC_LOG` / `MAYA_GLM_SPEC_TRACE` now report the drafts' acceptance, and the n-gram drafts (`MAYA_GLM_NGRAM_DRAFT=1`) are chosen at every step. On three or more GPUs, `MAYA_GLM_SPEC_TUNE_PLAIN=1` (experimental) lets the speed tuner also try decoding without drafts and keep it where that is faster.
- **DeepSeek on one NVIDIA GPU: decode as fast as v1.1.54 again where the CPU beats the GPU's link** (#920): the one-GPU decode path now stays on only where experts in RAM actually stream faster over PCIe. On a PC whose CPU lane is faster for every expert in RAM it turns itself off after one start, and the next start places the experts as v1.1.54 did (the reporter's RTX PRO 5000 eGPU + Ryzen AI Max+ 395: `--bench` decode 30.2 tokens/s on v1.1.57 against 47.8 on v1.1.54). On our test PC (DeepSeek on one GPU, RAM too small for every expert) decode was about 75% faster than v1.1.57 from the second start on; the first start after the update still runs the old layout once while it measures. PCs where streaming was measured faster keep it. `DS4_STREAM_ONE_WARM=0` keeps the old rule.
- **GLM-5.3-Flash's quants are named with the model first** on screen: "GLM-5.3-Flash · Maya-S", "GLM-5.3-Flash · Maya-XS" and so on, apart from GLM-5.3 (744B) - the setup ids (`glm-maya-s` ...) are unchanged. GLM-5.3 (744B) is now named in every model list (READMEs, setup, models, Docker, issue forms).
- **Refusal ablation per request, groundwork (off):** DeepSeek, MiniMax, GLM-5.3-Flash and GLM-5.3 can switch a refusal direction on and off per request, with no restart (`"ablate": true` / `false` on the OpenAI, Anthropic and Maya's model API requests), once the engine has a direction file (`--ablate FILE`). Maya's own direction files are not published yet: until a model has one, the dashboard shows no switch and its answers are the same as before. [docs/SETTINGS.md](docs/SETTINGS.md#refusal-ablation-per-request-ablate)
- **Fixes:**
  - Codex and other Responses API clients: pictures sent with any `detail` value (low, high, original) are accepted; it is a hint, handled like auto, and no longer fails the request (#914).
  - Windows with an AMD Radeon graphics card: GLM's automatic RAM tier now leaves a tenth of the memory Windows lets a program pin free above it (at least 512 MB), so the start no longer fails with "the warmed expert tables did not upload"; `MAYA_GLM_PIN_ROOM_MB` sets that room on any PC (#924). On a Ryzen AI Max APU under Windows the tier keeps an eighth of the shared GPU memory limit free (1-4 GB) instead of 1 GB, for the same reason.
  - DeepSeek EXL3 quants that ship their own vision tower in F16: the pack tool takes the BF16 tower from DeepSeek's shard 1 (model-00001-of-00048.safetensors) when it is in the model's folder, or from the vision folder a GGUF install made, so pictures turn on by themselves; without either it says what to add (#886).
  - The loop guard no longer keeps a finished answer to the user going (a short reply such as "Loud and clear." in a long chat), and when it does keep an agent's answer going the continuation starts a new paragraph instead of being glued to the last sentence (#921, thanks to @TacoTakumi for #925).
  - DeepSeek on one NVIDIA GPU: the PCIe lane's decode check no longer turns streaming off when it measures a tie, so a tie is no longer saved in lane-times.txt and later starts keep the faster one-GPU decode path; only a measured slowdown turns streaming off (#697).
  - Setup: on a PC with a very small extra card (e.g. a 2 GB display card beside large ones), the automatic GPU choice leaves it out instead of splitting the model onto it, which stopped the engine with "pack: out of memory"; `--gpus` still uses any card.

## v1.1.57 - 2026-11-09

GLM-5.3 (744B) joins Maya: Z.ai's full GLM-5.3 on Maya's GLM engine, with a new look for the project and fixes.

- **GLM-5.3 (744B):** Z.ai's [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) (744 B parameters, about 40 B active per token) runs on the same engine, server and dashboard as GLM-5.3-Flash. It is shown as "GLM-5.3 (744B) · UD-IQ2_M".
  - **The files:** unsloth's [UD-IQ2_M GGUF](https://huggingface.co/unsloth/GLM-5.3-GGUF) (238.6 GB), pinned and checked shard by shard: `./maya.sh --setup --model GLM-5.3-UD-IQ2_M` (Windows: `START-MAYA.bat --setup --model GLM-5.3-UD-IQ2_M`), or `--gguf-dir <folder>` for the GGUF files you already have. The dashboard's model list offers it too.
  - **Where it runs:** NVIDIA from the Tesla V100 on (CUDA, Linux and Windows) and AMD (HIP, the Strix and Gorgon Halo included). Not on Mac or on Pascal cards. About 256 GB of VRAM and RAM together keeps every expert in memory; with less, the rest is read from the SSD while it answers (keep it on an NVMe SSD).
  - **Text only** (the model has no vision tower; a picture gets a clear message), **up to 1M context** - the setup offers the contexts that fit your GPUs.
  - **Its own defaults** from the model card: temperature 1.0, top-p 0.95, thinking at Max with a 32K-token thinking budget (a request that asks for Max itself may think longer when the context has room), Low and High and thinking off too; Z.ai's own chat template.
  - Everything GLM-5.3-Flash has: drafting with the model's own MTP block, the expert tiers and the CPU lane, speed calibration, tool calls, reasoning in every API (OpenAI, Responses, Anthropic and Maya's model API), the loop guard. Details: [docs/GLM53.md](docs/GLM53.md).
- **A new look (#881):** the new Maya logo in the README, the web page's tab and home-screen icons and the sidebar; issue forms, a docs index and SECURITY.md.
- **Which model fits your PC:** [docs/MEMORY.md](docs/MEMORY.md) gives each model's recommended memory, VRAM and RAM together, with examples.
- **Fixes:**
  - Server: a SIGTERM or Ctrl+C right as the server was waiting could hang it for good; it now stops.
  - Maya's model API (/api/chat, /api/generate): `"think": false` now turns thinking off (it stayed on for every model).
  - DeepSeek: a video sent in a request now gets a clear 400 ("reads pictures, not videos") instead of an encoder error, or being dropped beside a picture.
  - Setup: the line under the logo names the model being set up (it said GLM-5.3-Flash whichever model was picked).

## v1.1.56 - 2026-11-06

Attach any file in the chat - PDFs, Word, Excel, PowerPoint and more - with every model, and community pull requests: fixes, and opt-in speed-ups for AMD and multi-GPU PCs.

- **Files in the chat (#837):** the attach button (and drag and drop) now takes any file, for every model:
  - **PDFs** come in as their text. A scanned PDF with no text in it comes in as its first pages as pictures, for a model with images on. This works on every PC: Maya reads PDFs itself, and uses poppler first when it is installed.
  - **Word, Excel, PowerPoint, OpenDocument, EPUB and RTF** files come in as their text (a spreadsheet as its sheets' rows).
  - **Text and code** in any encoding come in as they are, whatever the file's name.
  - **Videos** attach for the models that read them.
  - A file Maya can't read (an old .doc, an archive, audio, a program) is not attached, and a message says what it is and what to send instead. A file over the model's context limit is cut, and the message says so.
  - **APIs:** the same files work through OpenAI `file` / Responses `input_file` parts and Anthropic `document` blocks, sent inline.
  - Built on the PDF work in #842 (thanks @org-tekeli-borisp).
- **Fixes:**
  - GLM on two GPUs: since v1.1.52 the drafting decode could crash ("illegal memory access") or slow to a crawl on some two-GPU PCs. A two-GPU split now drafts exactly as in v1.1.51, and a draft with no valid token can no longer read past its table on any setup (#860).
  - `MAYA_GLM_NO_SPEC`, `MAYA_GLM_NO_MTP` and `MAYA_GLM_NO_PREFILL` set to `0`, `false`, `off` or `no` now mean off; before, any value turned them on (#860).
  - GLM: a sampled request without a `seed` now gets a fresh random seed, so asking again gives a different answer; a `seed` in the request (or `--seed`) still repeats exactly (#845).
  - GLM EXL3 packs: `MAYA_GLM_SPEC_WIN` no longer stops the load (#857).
  - The pack tool keeps GLM-5.3-Flash's expert selection bias in full precision (F32) instead of rounding it (packs built from now on) (#861).
  - DeepSeek on AMD: the VRAM BAR size is read correctly for the GPU-to-GPU all-reduce check (#809).
  - The Engram RAM lock error now names the current memory-lock limit and how to raise it (#836).
  - GLM: a saved conversation whose slot failed to load now tries the next saved slot and then the checkpoint, instead of reading the whole conversation again (#840, fixes #838, thanks @tragicwinds).
  - DeepSeek: the loop guard now catches DeepSeek's repeated tool calls too; before, it never fired on DeepSeek (#844, thanks @oscarlius).
  - DeepSeek EXL3 quants that name the drafter's head differently (turboderp's) now pack and draft with DSpark on (#835, thanks @pepuscz).
  - `MAYA_DS4_LANE_PARITY` is honoured everywhere it applies (#852, thanks @pattalkslaw-del).
  - The `DS4_HELPER_CHECK` diagnostic no longer fails at random on AMD (it read back through pageable memory) (#868, thanks @pepuscz).
- **Speed-ups, AMD, EXL3 quants (the same answers, bit for bit):** on RDNA 3 / 3.5 (Strix / Gorgon Halo included) the prompt's expert kernels pick their block size by how many tokens an expert takes - about 39% less kernel time on the contributor's RX 7900 XTX (#864); and the decode kernels' inner product is inlined on every AMD GPU (#834) (thanks @pepuscz). Together, on a Gorgon Halo with DeepSeek-V4.1-Flash EXL3 2.25 bpw, against v1.1.55: decode **+4%** (32.3 -> 33.6 tok/s), prompt reading (prefill) **+3%** at 2K and 8K tokens, the same answers.
- **Opt-in speed-ups** (off by default; each one in [docs/SETTINGS.md](docs/SETTINGS.md)):
  - DeepSeek EXL3 read from the model's files, with a helper GPU: prompt experts the helper already holds are not read from the disk again - prompts about 2x faster on the contributor's two RX 7900 XTX plus an iGPU helper; the decode's look-ahead reads EXL3 experts too (`MAYA_DS4_FLOW_HELPER=1`, `MAYA_DS4_AHEAD_EXL3=1`; the same answers; #865, #866, thanks @pepuscz).
  - DeepSeek on RDNA 2 (RX 6000) and on AMD with Maya-XS: two prompt settings, +18-33% prompt speed on the contributor's two RX 6900 XT (`MAYA_DS4_PROMPT_F16=1`, `MAYA_DS4_EXPERT_MMQ=1`; they change the answers slightly; #869, #870, thanks @danexpo).
  - GLM's expert helper: EXL3 packs too, and the helper's work overlapped with the CPU's (+11% decode on the contributor's PC, the same bits); EXL3 decode on Pascal cards (`MAYA_GLM_HELPER_EXL3=1`, `MAYA_GLM_HELPER_OVERLAP=1`, `MAYA_GLM_EXL3_DECODE=legacy-f32`; #849, #850, #851, thanks @arpleasa).
  - DeepSeek: lane parity for MXFP4 experts and tensor-parallel groups (#858, thanks @markrussi).
  - GLM across several GPUs: direct GPU-to-GPU copies on any pair that supports it, not only the MI50 (`MAYA_GLM_P2P=1`, the same answers; #853, thanks @izabera).

## v1.1.55 - 2026-11-05

Codex CLI works with Maya, web-chat answers always run to their end and survive a restart, and a few speed settings now on by default.

- **Codex CLI (#726):** Maya's Responses API (`/v1/responses`) now accepts what Codex CLI sends: its grouped tools (`namespace`, shown to the model as `namespace::name` and returned with their namespace), built-in tools Maya cannot run (`web_search`, `local_shell`, ...) left out instead of failing the request, `reasoning.summary`, and `include: ["reasoning.encrypted_content"]` - the reasoning comes back as an opaque blob that Codex sends with the next turn. Tested end to end with Codex CLI 0.160.0 on GLM-5.3-Flash, DeepSeek-V4.1-Flash and Qwen-3.8-Flash-Next (a shell command run and a file written correctly on each).
- **Web chat: an answer runs to its end unless you press Stop.** Before, the server stopped an answer that no page had read for 5 minutes - a phone whose screen locked during a long thinking answer lost it. Now it always finishes, and the page takes the whole answer up whenever it is opened again; the page also reconnects once a waking phone's Wi-Fi is back. Finished answers are kept for a day (was 15 minutes) and saved in `answers/` next to the config, so a server restart keeps them too; one that a restart cut off comes back with what it had written and a note saying so.
- **Speed settings now on by default** (measured with this release against v1.1.54 on the same PC, quant and prompts):
  - **DeepSeek, prompt reading (prefill):** the indexer's buffers are sized by the prompt instead of the whole context (`DS4_AI_RUN`), and on NVIDIA a two-GPU group's prompt sums run in one pipelined launch, bit for bit the same (`MAYA_DS4_AR2=1`). On 3x V100 with the EXL3 2.9 bpw quant and `--tp 2`: **+1.3%** at 2K tokens, **+3%** at 8K, **+4%** at 32K. Decode is unchanged.
  - **DeepSeek, loading:** the model's files are read in turn instead of one after another (`MAYA_DS4_LOAD_INTERLEAVE`): the EXL3 2.9 bpw quant loads **31% faster** on a Gorgon Halo; the same on 3x V100.
  - **Every model, long agent chats:** the server prepares a re-sent conversation by increment (`MAYA_PROMPT_MEMO`, the same token ids): a follow-up turn after a 115K-token history takes about **6% less time** (measured on GLM-5.3-Flash, 3x V100).
  - **GLM, memory:** the attention's cache in 8 bits by default (`MAYA_GLM_KV_INT8`, as the setup already set it for new installs): half the cache's VRAM (one V100 at 128K context: 1.78 -> 1.13 GB, room for 84 more experts). Checked against the full model: the same quality as 16 bits (within its own run-to-run spread) and no looping. `--kv fp16` keeps 16 bits.
  - `0` turns each one off, in the config's `"env"` block or with `--env`.
- **Docs:** `MAYA_GLM_PREFILL_FUSED` and `MAYA_GLM_MV_RDNA` are listed as on for RDNA4 (gfx12) too, as the code has them.

## v1.1.54 - 2026-11-05

DeepSeek reads prompts (prefill) much faster on AMD Strix / Gorgon Halo and faster on multi-GPU NVIDIA PCs, Qwen-3.8-Flash-Next itself as unsloth's UD-IQ2_XS GGUF, and four community pull requests.

- **Speed-ups, DeepSeek-V4.1-Flash prompt reading (prefill).** Every figure is prompt-reading speed, this release against v1.1.53 on the same PC with the same quant and the same prompts. Decode (writing the answer) is unchanged.
  - **AMD, experts read in place from the model's files** (a quant larger than the GPU's memory, such as the EXL3 2.9 bpw on a 128 GB Strix / Gorgon Halo): a prompt's chunk reads only the experts its tokens use instead of all of them. On a Gorgon Halo (Radeon 8065S) with the EXL3 2.9 bpw quant: **+250%** at ~2K tokens, **+178%** at ~9K tokens. The same answers.
  - **AMD Radeon RDNA 3 / 3.5 (gfx11, Strix / Gorgon Halo included):** the indexer's scores run on the matrix cores by default. On a Gorgon Halo with the EXL3 2.25 bpw quant: **+3%** at 8K tokens, **+6%** at 32K, **+10%** at 64K. Changes the answers slightly (the quality against the full-precision model is the same); `DS4_INDEX_TC=0` turns it off.
  - **NVIDIA, several GPUs, EXL3 quants whose experts are streamed from RAM:** two placement settings are now on by default - the prompt path copies experts in larger batches over fast links, and DSpark's draft blocks spread over a tensor-parallel pair. On 3x V100 with the EXL3 2.9 bpw quant: **+14%** at ~2K tokens, **+7%** at ~9K, **+4%** at ~35K. They change which experts sit in VRAM, so the answers change slightly (the quality against the full-precision model is the same); `MAYA_DS4_RING_FAST_LINK=0` and `MAYA_DS4_DRAFT_SPREAD=0` turn them off.
  - The off switches go in the config's `"env"` block, or on the command line with `--env`.
- **Qwen-3.8-Flash-Next (the base model), unsloth's UD-IQ2_XS GGUF:** the setup and the Models page's Add a model offer it beside the other models (NVIDIA from the V100 on, and AMD), with pictures, its MTP drafter, the model's own sampling and the n-gram table from Maya's Hugging Face repo (`./setup.sh --model qwen-ud-iq2_xs`). unsloth's other UD quants of it run on the same code but are not listed.
- **Qwen, Monitor:** "Where the experts live" names its figure for what the engine counts - experts read from the model file, through the page cache or the SSD - and advises more RAM only when experts really live on the SSD alone.
- **Fix, Qwen chats:** a follow-up message read the whole conversation again; it now reads only the new part. Tools reach the model in the format of Qwen's official template.
- **Fix, Pascal cards (compute capability 6.x):** the engine's build stopped at a compile error; it compiles again.
- **Community pull requests:**
  - AMD on Linux with a distribution's own ROCm 6.x packages (Debian / Ubuntu layout): the setup finds them, and goes on with a warning when you set `MAYA_HIP_ALLOW_ROCM6=1` (ROCm 7 stays the default requirement); CPUs without AVX2 no longer stop the AMD setup - the CPU lane uses ggml's kernels, as on NVIDIA (#832, thanks @Huskynarr).
  - Opt-in: `maya-mm3 --ablate` projects a direction out of MiniMax's residual stream (refusal ablation with a control vector), as `maya-ds4 --ablate` does for DeepSeek. Off by default; it changes the answers when used (#826, thanks @JoshBolding).
  - Windows with several AMD cards: the Monitor reads the card the engine runs on, matched by its PCI bus, instead of going by Windows' adapter order (#825, fixes #780, thanks @Meistertech-JP).
  - AMD Instinct MI50 (gfx906): native Wave64 reductions in the DeepSeek, GLM, MiniMax and prompt kernels; other GPUs are unchanged (#822, thanks @nicholas631).

## v1.1.53 - 2026-11-04

A new look for the web UI's Models, Monitor and Settings pages, MiniMax on Apple Silicon (experimental), fixes for third-party DeepSeek quants and failed updates, and many community pull requests.

- **Web UI:**
  - **Models:** each model's details, engine settings and storage are in one sheet with three tabs (Overview, Engine, Storage). The delete dialog now lists each folder and file with its size, and keeps what another model still uses (a shared folder, the image encoder, a DFlash2 drafter other configs draft with - they no longer fall back to MTP). Maya deletes only inside the models folders it knows, by real path, and not while a model downloads.
  - **Models, Add a model:** lists the other quants the setup offers on this PC (LibertAIDAI's DeepSeek EXL3, unsloth's GGUFs, orcarouter's abliterated quants, Mia-AiLab's MiniMax EXL3, turboderp's GLM EXL3), each downloaded through the setup. An EXL3 quant set up by hand is named by its own bits, from its folder's name.
  - **Context size:** one setting, in Settings > Chat defaults and in a model's Engine tab; a change to the running model's context reloads it in place.
  - **Monitor:** prefill shows the prompt read's peak (this request's, then the last one's) instead of its latest figure; the stats as a 2 x 2 grid; figures and labels lined up on phones.
  - **Settings:** five groups (General, Integrations, Usage, Privacy, About), a list then a page on a phone; "Appearance"; the running model's port beside it in Chat defaults; Connect your tools as before. Cards, buttons and fields as fills instead of outlines; the thinking chip says "Thinking · <level>".
  - **Support:** a small heart beside the model's name in the sidebar and a line on About (and under an update's button) link to GitHub Sponsors. No popups.
- **MiniMax-M3.1-Flash on Apple Silicon (experimental):** a Metal engine of its own, `maya-metal-mm3`, runs Maya's MiniMax GGUF quants with every expert resident (Maya-XS fits a 128 GB Mac), text only, with parity tests against the reference forward. The setup does not offer it yet: docs/METAL.md says how to build and start it by hand. Nothing else in the engines changes (#778, thanks @Franzferdinan51).
- **DeepSeek, other EXL3 quants from Hugging Face (#806):**
  - `tools/ds4/pack.py` accepts a head kept as BF16 (`head.weight`); the engine already reads it.
  - Shards that write their tensors grouped by type instead of expert by expert stop the pack with that reason and the fix (rewrite them in expert order); the engine's own message says the same instead of "split across files".
  - Engram tables a quant stored in its own INT4 layout stop the pack with a message that points to DeepSeek's FP8 shards 47 / 48; docs/MODELS.md says so too.
- **Updates on NVIDIA and Apple Silicon (as on AMD in v1.1.52):** an update whose engine rebuild fails, or whose compiler or llama.cpp source is gone, stops with the reason and how to rebuild instead of starting the engine from before under the new server and config.
- **Monitor, tensor-parallel pairs:** "What fills the GPUs" no longer says a restart gives more experts for free VRAM that the GPU's tensor-parallel partner cannot match (the members of a `--tp` group hold the same expert slots). That room is shown as idle, and with DeepSeek's DSpark drafter it points to `MAYA_DS4_DRAFT_DEV`, which can place drafter blocks there.
- **DeepSeek, a GPU fault:** a request that leaves a GPU in a fault ends the engine with an error, and the next request starts a fresh one; before, every later request failed until a restart by hand (#688, thanks @sociolog).
- **Community pull requests** (every setting below is opt-in and off by default; unset, the engines run as in v1.1.52):
  - Opt-in: DeepSeek decode runs Q8_0 GEMVs of 3-16 columns on the tensor cores of sm_80 and newer, with the same bits (`MAYA_DS4_Q8MV_TC=1`, #810, thanks @alesha-pro).
  - Opt-in: DeepSeek prompts on a layer split - DMA from pinned RAM copies of any format (`DS4_FLOW_COPY_DMA`), the indexer's slabs sized by the prompt (`DS4_AI_RUN`), both with the same answers; chunks sized by the prompt's length (`DS4_CHUNK_AUTO`) and the YOCO skip on the flow (`DS4_YOCO_FLOW`), which change the answers slightly. On the author's 4x RTX 3090 they read prompts 29-72% faster (#811, thanks @alesha-pro).
  - Opt-in: DeepSeek long conversations - experts lent to a prompt's buffers come back from pinned RAM copies instead of the disk (`DS4_LENT_RAM_GB`), and the server builds a turn's token ids by increment from the last prompt's, the same ids (`MAYA_PROMPT_MEMO=1`, every model) (#813, thanks @alesha-pro).
  - Opt-in: DeepSeek's CPU lane gives an expert the same bits as in VRAM (`MAYA_DS4_LANE_PARITY=1`, #741, thanks @cresslank).
  - Opt-in, the same bits: the DeepSeek CPU lane cuts a small EXL3 call's pieces by columns too (`DS4_CPU_SPLIT_COLS`, #758); the AVX2 EXL3 CPU kernels work in 16-bit lanes for calls of 1-3 activations (`DS4_CPU_W16`, #759) and cut byte-aligned trellis windows with byte shuffles (`MAYA_EXL3_AVX2_SHUF`, #760); DeepSeek expert placement keeps recent slots that survive per-byte placement (`DS4_RECENT_FIT`), and `DS4_PPL_STEP` is a test aid (#761) - thanks @bitaccesscomau.
  - Opt-in: AMD Instinct MI350 / MI355 (gfx950) read EXL3 prompts on their matrix cores (`EXL3_WMMA_GFX950=1`, #692, thanks @yagop).
  - Linux on POWER9 (ppc64le, IBM AC922): Maya builds and runs there; docs/IBM_AC922.md (#753, thanks @jefflaichunyin).
  - `tools/agent_bench.py`: a benchmark shaped like coding agents - several long conversations at once against a running server, fixed by a seed (#406, thanks @somnergy).
  - docs/DOCKER.md and `docker/`: a recipe to build a Docker image of a release; there is no official image (#808, thanks @noonghunna).
  - README: a 4x RTX 4090 DeepSeek row in the speed table (#814, thanks @oscarlius).

## v1.1.52 - 2026-11-03

Faster GLM decode, fixes for AMD PCs on Windows (setup, updates and start errors), a DeepSeek config check, and community pull requests.

- **GLM decode:** the DSA layers' feed-forward runs in CUDA graphs by default. On the PCs it was measured on, decode is about 8-9% faster, with the same greedy answers (#795, thanks @saatvik-viniak).
- **AMD PCs on Windows (#805):**
  - A first setup without `--backend hip` finds an AMD-only PC (every card the HIP check accepts, named by an installed ROCm's `hipInfo`) instead of stopping at `nvidia-smi`.
  - An update whose engine rebuild fails stops with the reason and how to rebuild (`build-maya-hip.bat > build-hip.txt 2>&1`, or `START-MAYA.bat --setup --rebuild`) instead of starting the engine from before under the new server and config.
  - An engine error in the middle of an answer ends that request with an error instead of stopping the server.
  - A failed GPU buffer zeroing at start names its size and the driver's reason.
- **DeepSeek, `reasoning_effort` in the config (#807):** it is checked before the model loads, so a bad value stops the start at once instead of after the load. A number above 100 (DeepSeek's effort is a level from 1 to 100) gets a message that points to `"thinking_budget"`, the cap on the thinking in tokens. docs/SETTINGS.md says which setting is which.
- **DeepSeek on Linux:** the n-gram table readers use twice the CPU's hardware threads (between 16 and 64) instead of a fixed 8, so cold prompts read faster on larger CPUs (#716, thanks @SeriousRising).
- **Models page:** a folder that another model reads files from is no longer listed under "Files no model uses".
- **Community pull requests:**
  - GLM on several GPUs: an opt-in RAM tier that keeps each expert's halves on both CPU sockets (`MAYA_GLM_ROW_HALVES=1`), plus CPU-lane pinning and profiling settings (#795, thanks @saatvik-viniak).
  - CPU lane: IQ1_S rows decode in vectors, with the same results (#695, thanks @sociolog).
  - Opt-in: GLM decode defers the CPU's experts on every part of a split (`MAYA_GLM_DEFER_CPU=2`, #722, thanks @oisee).
  - DeepSeek EXL3 packs: an F16 dense matrix loads as BF16 (#802, thanks @pepuscz).
  - Opt-in: DeepSeek on RDNA 3 runs the indexer's scores on WMMA (`DS4_INDEX_TC=1`, #801, thanks @pepuscz).
  - Experimental AMD MI50 (gfx906) support: the wave64 check, opt-in peer-to-peer split hops (`MAYA_GLM_P2P`, #397), and MiniMax wave64 attention kernels (#800), thanks @nicholas631.
  - Opt-in: DeepSeek `--tp 2` on NVIDIA reads prompts with an exact peer-VRAM all-reduce (`MAYA_DS4_HIP_PEER_AR`, #773, thanks @olobarius).

## v1.1.51 - 2026-11-03

DeepSeek fills every GPU in tensor parallel and reads long prompts faster when most experts live in RAM, a round of issue fixes, the README in Japanese, Simplified Chinese and Brazilian Portuguese, and community pull requests.

- **DeepSeek tensor parallel fills every GPU:** each GPU's part of the experts now follows the room it has left (after the drafter, the head and buffers), so no GPU keeps VRAM unused. On the PCs it was measured on, about 10% more experts sit in VRAM and decode is up to 10% faster. `DS4_TP_SHARES=off` keeps the even split (#766).
- **DeepSeek long prompts with most experts in RAM:** on several GPUs, the prompt path borrows the experts' room and reads long prompts in larger pieces, and the borrowed experts are read back from the page cache instead of the disk. Prompts from about 10K tokens read up to about 12% faster, depending on the setup, and about 7% more experts stay in VRAM; prompts around 8K are about 3% slower on those setups. Setups whose experts are mostly in VRAM are unchanged.
- **Several conversations at once:** stopping one answer no longer disturbs the others (#791, thanks @nicholas631).
- **GLM engine watchdog:** many short requests back to back (the zero-shot suite) no longer trip the "no progress" watchdog on a healthy engine.
- **Qwen engine:** a prompt read the client abandoned no longer makes every later request fail with "cancelled" (#703).
- **CYBER-FROST:** the dashboard has a thinking Off button.
- **Dashboard:** while the model thinks, its thoughts follow the newest line down, as the answer does (scroll them up to read and they stay put).
- **Dashboard, long answers:** a page that lost its connection to an answer for a long time (a sleeping phone, a background tab) no longer gives the answer up for good: it tries again when it is shown, and if it has stopped trying, coming back to the page or reloading it takes the answer up again while the server still holds it.
- **DeepSeek:** a failed GPU allocation says its size, the driver's reason and the free VRAM (#794); a numeric `reasoning_effort` in the config (`"42"`) is the model's effort level from 1 to 100, not an unknown word (#768; the cap on the thinking in tokens is `"thinking_budget"`); `DS4_AR_P2P` reads the real BAR size, so it engages on large-BAR cards (#798); `DS4_RAM_MARGIN_GB` sets the system-RAM headroom the memory planning leaves, default 8 GiB (#739).
- **MiniMax:** the "prefill not calibrated" note says when the saved calibration is for another GPU list, runtime or driver (#721).
- **Savings ledger:** `MAYA_SAVINGS_PATH` chooses its file (`off` keeps none), and a file that cannot be written is logged once (#724).
- **Responses API:** the rejections name the tool type or include value the client sent (#726).
- **Text dashboard:** the GPU table's columns keep their width (#793).
- **README:** the Models page and API, Turbo, the thinking budget, the loop guard, GLM and DeepSeek Maya-XS, Mac state, users' speed reports, and Japanese, Simplified Chinese and Brazilian Portuguese translations.
- **Community pull requests:**
  - DeepSeek `--parallel`: when the engine ends, every conversation is set aside, not only the bound one (#732, thanks @hajekt2).
  - DeepSeek `--parallel`: the read scheduler settings also work under their older aliases (#682, thanks @handmade0octopus).
  - A GLM setup run again keeps the config's host, API key, CORS origins and MCP servers (#720, thanks @tobitege).
  - Opt-in: GLM `--parallel` keeps conversation checkpoints for each conversation (`MAYA_GLM_MULTI_CKPTS=1`, #714, thanks @coco-famihiro).
  - Opt-in: DeepSeek tensor-parallel layers with every expert in VRAM can leave the host out (`MAYA_DS4_HOST_FREE_TP=1`, #701, thanks @loktar00).
  - DeepSeek warns when another program holds a GPU's memory, and retries an expert allocation a few times before it fails (#700, thanks @loktar00).
  - Opt-in: DeepSeek prepares its CPU row checks while the model loads (`MAYA_DS4_CPU_PREPARE_ROWS=1`, #781, thanks @oscarlius).

## v1.1.50 - 2026-11-02

Models you can download, swap and delete from the Models page or the API, a Turbo button, a thinking budget you can set, GLM Maya-XS, faster long prompts on DeepSeek, and a round of community pull requests.

- **Models page:** the catalog lists every Maya model with its size. Download one with a progress bar, load it, unload the running one, or delete one (a file that another model's folder links to stays). Nothing needs a command line.
- **Model API:** `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/pull` and `/api/delete` list, load, download and delete models from any app or script. A request for a model that is not loaded swaps to it, and `keep_alive` unloads it when idle. `/api/ps` shows "loading" while the weights load.
- **Turbo:** one button beside the model's parameters sets the fastest settings for the model (greedy sampling, no thinking, 32K context on GLM and MiniMax, expert skipping, the fastest drafting). It says "Turbo ON" with a flame while it is on, and switching it off restores your settings exactly. It trades some quality for speed; on the smallest quants (GLM and DeepSeek Maya-XS) it keeps every expert, so their answers stay sound.
- **Thinking budget:** a field in the settings sets how many tokens the model may think before it answers, and applies at once. The default stays 32768; GLM Maya-XS defaults to 8192.
- **GLM-5.3-Flash Maya-XS:** a new, smaller GLM quant (about 73 GB) for PCs with 64 GB of RAM and a 24 GB card at 128K context. The setup offers it as `glm-maya-xs`, with the int8 KV cache, a thinking budget of 8192 and sampling of temperature 0.7, top-p 0.95, min-p 0.05.
- **DeepSeek long prompts:** the prompt chunk now follows how many experts live in RAM. Where RAM holds most of them, a long prompt reads up to about 19% faster; where the VRAM holds them, nothing changes.
- **DeepSeek thinking budget 0:** the reasoning closes again, so answers and tool calls no longer land in `reasoning_content` (#786).
- **Maya-S n-gram tables:** Maya-S reuses Maya-XS's tables instead of downloading a second pair (#776).
- **Log timestamps:** every `[maya]` log line starts with the time, in the terminal and in the log file (#783).
- **Gentoo:** the HIP check finds versioned LLVM folders (#787, thanks @Wilsonfabozi).
- **Community pull requests:**
  - `/tokenize` and `/detokenize` endpoints (#764, thanks @cresslank).
  - A chat request's `response_format` reaches the model (#763, thanks @cresslank).
  - `ignore_eos`, and `logit_bias` on DeepSeek (#772, thanks @cresslank).
  - GLM prompts: the CPU lane takes a share where PCIe is not much slower than the CPU, with `MAYA_GLM_PREFILL_CPU_GATE` (#752, thanks @hugou74130).
  - DeepSeek on AMD keeps the router's weights in BF16 (#745, thanks @mrsirg97-rgb).
  - DeepSeek flow prompt chunks: an opt-in DMA/host all-reduce (#736, thanks @hajekt2).
  - Metal: no free-block exhaustion on long-context prefill (#742, thanks @appleguy).
  - Opt-in, off by default: peer-to-peer all-reduce over ReBAR for DeepSeek on 2+ GPUs, up to 29% faster prompts on the PCs it was measured on (`DS4_AR_P2P=1`, #762, thanks @486DX4-100). It was a little slower on V100s, so Maya does not turn it on.
  - Speed table and AMD docs (#756 thanks @Cayaf, #749 thanks @Diudid).

## v1.1.49 - 2026-11-02

A fix release: Maya-XS updates start cleanly and give back their disk space, and Qwen CYBER-FROST runs on 8 GB cards again.

- **DeepSeek Maya-XS v1 -> v2 update:** a start could stop with "changed after the pack was built" even after `--setup --repack`, because the old copy of the n-gram tables was checked instead of the shared one the model reads (#777, thanks @waxinz). Running the setup once also turns that old copy into a link to the shared one, giving back about 161 GB.
- **Qwen CYBER-FROST on 8 GB cards:** v1.1.48 could run out of GPU memory on the first request or during the speed calibration. Maya now keeps room for the first request's buffers on small cards; bigger cards are unchanged. On an RTX 3050 8 GB it writes about as fast as before or faster, and the speed calibration completes.

## v1.1.48 - 2026-11-01

Faster prompt reading for DeepSeek on several GPUs, no more re-reading after the thinking budget, and fixes.

- **DeepSeek on several GPUs, with some experts read from the disk or RAM:** prompts are read in 4K-token pieces by default, which reads an 8K prompt about 24-30% faster on 3x V100 and leaves room for about 3.5% more experts on the GPUs. `--prefill-chunk` still sets it by hand.
- **DeepSeek's thinking budget:** when the budget closes the thinking, the next turn no longer reads the whole thinking again (59 s at 32K tokens before); it continues from the cache (#746).
- **`MAYA_DS4_READ_ORDER=arrival`:** a running answer keeps writing while another long prompt is read, instead of stopping until the read ends (#751).
- **Setup screen:** no longer stuck at "Loading the model" when the model is already serving (#729).
- **`--engine strata`** (the old name in older run scripts) starts the real engine again; v1.1.47 started the test engine instead (#770, thanks @cresslank, #771).
- `tools/ds4/slot_keep_test.py` runs on Windows (#743).

## v1.1.47 - 2026-11-01

A better and faster DeepSeek-V4.1-Flash Maya-XS, smaller downloads for unsloth's DeepSeek quants, and a cleaner Monitor.

- **DeepSeek Maya-XS v2:** about 12% closer to the original model (KLD 0.251 against 0.284) and about 20% faster at writing, at almost the same size (117 GB). The weights every token uses are now stored more compactly, which leaves room for more experts on the GPU, and 12 layers get a higher-quality format. Running the setup again asks whether to update an existing Maya-XS or keep it: the update downloads only the new model files (117 GB), keeps the n-gram tables, and removes the old files once the new ones are complete.
- **One set of n-gram tables for every DeepSeek quant:** unsloth's quants now use Maya's Q6_K n-gram tables, shared with Maya's own quants on disk. Measured with the same scorer, they lose nothing against the larger MXFP8 tables, and the Q8 download drops from 508 to 467 GB.
- **Monitor:** the peak decode speed sits small beside the live Decode figure, Decode and Prefill sit side by side on a phone, and Speculation shows the share of drafts kept as the main figure, with the drafter below it.
- **Load and unload models from any API client or command:** the `/models/load`, `/models/unload` and `/models/sse` endpoints are now on by default (`"model_management": false` turns them off).
- **`--engine maya`** for the server (the old name still works), and Maya introduces itself as Maya to MCP servers.

## v1.1.46 - 2026-10-31

DeepSeek reads long prompts about 5% faster on AMD Strix / Gorgon Halo, and three fixes.

- **Strix / Gorgon Halo:** DeepSeek reads a 16K prompt about 5% faster (the prompt is read in 4K-token pieces on these GPUs, with the same answers).
- **Long agent sessions:** a request whose messages carry their content as parts no longer fails with an error (#717).
- **Tool calls:** a tool call with an unclosed parameter tag is handled as a malformed call instead of failing the request (#706).
- **DeepSeek on Windows:** the in-place memory trim settings given in a config now reach the engine (#728).

## v1.1.45 - 2026-10-31

A fix for DeepSeek-V4.1-Flash on one GPU.

- **DeepSeek on one GPU: no more illegal memory access after a few long prompts.** After several requests of different lengths, a long prompt on one GPU could overlap experts the engine was still loading in the background, and the next step failed with an illegal memory access (often reported later as an error in an unrelated call). The background loads are now finished before a prompt uses that memory. Prompts of 32K, 64K and 128K on one GPU run, with the same answers and the same speed as before. The problem had been there since at least v1.1.41; setups with two or more GPUs were not affected.

## v1.1.44 - 2026-10-31

DeepSeek-V4.1-Flash's setup lists one more of unsloth's quants, UD-IQ1_M, for PCs with about 150 GB of VRAM + RAM, and the Q8 now says in the setup how close it is to the original.

- **UD-IQ1_M in the setup's list** (`--ds4-quant gguf-iq1_m`): unsloth's UD-IQ1_M, about 140 GB of VRAM + RAM plus 110 GB of n-gram tables read from the SSD (a 250 GB download). It sits after Maya's own quants, before UD-IQ3_S.
- **The Q8 (UD-Q8_K_XL) in the setup:** its line now gives its quality next to the others' (the closest to the original model), and it and UD-Q4_K_XL are pinned to unsloth's current revision. The files are the same, so an existing install downloads nothing again.
- **docs/MODELS.md:** the unsloth rows say in short who each is for.

## v1.1.43 - 2026-10-31

DeepSeek-V4.1-Flash now runs unsloth's DeepSeek GGUF quants, and the setup lists UD-IQ3_S: close to Q8's quality for PCs
with about 270 GB of VRAM + RAM. Long agent conversations are no longer read again from the start when the loop guard
steps in (the next turn came back about 15x sooner in our tests), answers that write a turn-end marker inside their
thinking now finish, and the Monitor shows which drafter runs and how many of its drafts the model keeps, live. Maya
started as a service skips the speed calibration instead of looping, and experts read from the SSD use as many reads at
once as the drive serves fastest. Against v1.1.42 on our test PCs, decode and prompt speeds
are unchanged for every model.

- **DeepSeek: unsloth's GGUF quants** (thanks to unsloth for the quants):
  - **UD-IQ3_S** is in the setup's list, between Maya-S and the Q8 (`--ds4-quant gguf-iq3_s`). It measures close to
    Q8: a KLD of 0.061 against the original model, where Q8 has 0.047 and Maya-S 0.119 (KLD: how far the quant's
    next-token choices drift from the original's; lower is better). About 262 GB of VRAM + RAM hold it, plus the
    161 GB of n-gram tables read from the SSD.
  - The other unsloth quants can be set up by hand: `--ds4-quant gguf-iq1_s`, `gguf-iq1_m`, `gguf-iq2_xxs`,
    `gguf-q2_k_xl`, `gguf-iq3_xxs` and `gguf-q3_k_xl`, pinned to unsloth's 2026-10-28 upload; UD-Q4_K_XL and
    UD-Q8_K_XL work as before.
  - Pictures with every unsloth quant, from the picture encoder file in unsloth's own repo (a 0.97 GB download).
  - One copy of the n-gram tables: UD-IQ3_S and Maya's quants hold the same 161 GB of tables, so with one of them on
    the disk the setup of the other reuses that copy instead of downloading it again.
  - The setup's free-space check counts each file against the disk it actually lands on.
- **Agents and the loop guard:**
  - A long conversation's prompt is kept whole when the loop guard steps in, so the conversation cache is still used:
    on a 150K-token agent conversation the next turn took about 15x less time with GLM and with DeepSeek (#704, thanks
    @tonykee; fixes #702). `MAYA_LOOP_GUARD_COLLAPSE_MAX` sets the size from which a prompt is left whole.
  - The loop guard's follow-up call always fits the context: an answer it lets go on, or a request without
    `max_tokens`, no longer ends in an engine error (a v1.1.41 regression; #696, thanks @Jellepepe).
  - A turn-end marker written inside the thinking is now read as the model's text: the answer goes on and finishes
    instead of stopping mid-thinking, with DeepSeek and GLM, and a client's own stop strings work inside code again
    (#709, thanks @markrussi).
- **Monitor:** the Speculation card shows the drafter that runs (DSpark, DFlash2, MTP, prompt lookup) and the share of
  its drafts the model keeps, live while an answer is written, for GLM, DeepSeek, MiniMax and Qwen. "SSD only" in
  "Where the experts live" now shows its GB, and the Throughput card has no blank space on a phone any more.
- **Running Maya as a service:** a start with no terminal (systemd, a script, or `--yes`) begins with the default
  settings instead of measuring first, and prints the one command to run the calibration later. A service no longer
  loops for ever when its start timeout ends the calibration. docs/SETUP.md has a systemd section (#690, thanks
  @ZackO2o for the report).
- **Experts read from the SSD (Linux):** how many reads run at once is now measured for each drive at its first start (about
  a second, then remembered), instead of guessed from the CPU. On an NVMe beside an 8 GB card, Qwen CYBER-FROST
  decoded up to 5% faster with its experts read from the SSD.

## v1.1.42 - 2026-10-30

Pictures on every model and every build: GLM-5.3-Flash now reads pictures on AMD GPUs too, Qwen-3.8-Flash-Next
(CYBER-FROST) reads pictures for the first time, and DeepSeek and MiniMax read them on every setup again. DeepSeek reads
long first prompts 16-24% faster and its two-GPU tensor-parallel prompts about 1.5x faster on PCs with few CPU cores,
GLM's automatic prompt chunk is up to 3.4x faster on cards where it chose too small a chunk, and an idle Maya no longer
keeps a CPU core busy. Against v1.1.41 on our test PCs, an 8K-token DeepSeek prompt
read about 1.27x faster on one GPU and 1.1x faster with `--tp 2`; decode, and the other models' speeds, are unchanged.

- **Pictures on every model and every build:**
  - GLM-5.3-Flash reads pictures on AMD GPUs - Linux and Windows, discrete cards and Ryzen AI Max APUs (#345, thanks
    @Ehco). The encoder's matmuls and attention now add up in float32 on the GPU, so its answers about a picture match
    the CPU encoder's on AMD (they drifted on a few image patches before) and on NVIDIA's newer cards too.
  - Qwen-3.8-Flash-Next (CYBER-FROST) reads pictures. The setup downloads its 0.9 GB image encoder (it asks first),
    and the encoder runs on the GPU in memory the engine lends it while a picture is read: on an 8 GB card the expert
    cache and, if need be, the draft layer's experts are lent and read back afterwards. On an 8 GB card a picture is
    read about 3.6x faster than with the CPU encoder; text answers before and after a picture are the same.
  - DeepSeek reads pictures with the EXL3 quants on V100s too, and the setup says why a PC short of RAM reads text
    only. A MiniMax setup run again turns pictures on (it kept an earlier "off" before). `--no-vision` keeps them off
    for every model.
- **DeepSeek:**
  - Long prompts (#691, thanks @needmorevram): the restore points near the end of a prompt are kept in one read, and
    a chunk streams only the experts it picks. A fresh 20-30K-token prompt read 16-24% faster on one and on two GPUs
    in our tests, with the same output. Lending EXL3 chunk buffers from the expert cache and reading host-summed
    pieces back by DMA are opt-in for now (`MAYA_DS4_EXL3_LEND=1`, `DS4_AR_BACK_DMA=1`).
  - GGUF `--tp 2`: each GPU of a tensor-parallel pair reads only its own part of an expert from the files - on a PC
    with few CPU cores its prompts took about two thirds of the time (#670, thanks @speja969 for the measurements).
  - A slow PCIe link (one expert takes 1 ms or more) streams one expert at a time, and the link is measured on the
    same stream as the loads, which gave back the decode speed lost on such a PC (#609, thanks @SeriousRising, who
    found the cause).
  - A GPU too small for the model's dense weights stops at the start with what it needs, instead of a memory error
    part way into the load.
- **GLM:** `--prefill auto` no longer falls back to 768-token chunks when the prestage buffer does not fit whole beside
  a bigger chunk; on such a card a 19K-token prompt read about 3.4x faster (#673, thanks @pietroMastro92).
- **An idle Maya stays idle** (#685, thanks @vbooka1 for the measurements): after a minute without a request the
  engines' CPU-lane threads sleep until the next request wakes them (DeepSeek's used up to 12% of a core doing
  nothing, now none), and the setup screen and the hardware sampler slow down when nothing runs. The first answer
  after a quiet spell comes as fast as before.
- **Settings:** a `MAYA_...` setting in a config's `"env"` now reaches the engine under either of its names (#686,
  thanks @mgabor3141).
- **Setup:** a discrete NVIDIA card without Resizable BAR is no longer called "shared with the system" (#671, thanks
  @speja969).
- **MiniMax:** a routing id outside the experts ends the request with an error that says where, instead of a crash.

## v1.1.41 - 2026-10-30

A community release: 36 contributions. DeepSeek reads the first long prompt after a start about 1.3x faster on
multi-GPU PCs and is faster on PCs short of RAM, agents get a loop guard that works across turns and a cancelled
prompt read that is resumed, Open WebUI can manage the model, and AMD GPUs get faster GLM prompts on Strix Halo, the
DFlash2 drafter on one Ryzen AI Max APU and early Instinct support. Against v1.1.40 on our test PCs, decode and
prompt speeds are otherwise unchanged (GLM, DeepSeek on one and on three GPUs, MiniMax, Qwen).

- **DeepSeek: the first long prompt after a start is read about 1.3x faster** on a multi-GPU PC (#612, thanks
  @Whamp): a short warm-up's timing no longer misleads the engine's choice of how to read a long prompt. On three
  V100s (`--tp 2`) the first 8K-token prompt now reads as fast as the ones after it.
- **DeepSeek on a PC short of RAM** (#669, thanks @xiongqiyang): with `--mmap-experts off`, the experts copied to RAM
  are now shared fairly between the layers, so no layer is left with none. On our RAM-limited test (32 GB, one GPU)
  a long answer took about 20% less time, with the later part about 2x faster, and the same tokens.
  `--mmap-experts auto` (the default) is unchanged. `DS4_COPY_FAIR=0` restores the old order.
- **Agents:**
  - The loop guard now works across turns (#640, thanks @merbanan): an agent that makes the same tool call with the
    same result a third time gets a short note in its prompt, and one that keeps going is steered off it. Normal
    agent conversations, and a call repeated after an edit, get exactly the same prompt as before. On by default.
  - GLM: a cancelled prompt read keeps its last checkpoint, so an agent that times out and retries goes on from there
    instead of reading the whole prompt again (#573, thanks @rushisan). Keeping the snapshot before the generation
    prompt, so a cancelled answer's next prompt continues it, is opt-in for now (`MAYA_GLM_SNAP_GEN=1`, #572, thanks
    @rushisan).
  - Very long streamed tool arguments no longer slow down as they grow, and streamed replies are sent without delay
    (#626, thanks @SeriousRising).
- **Server and clients:**
  - Open WebUI's Models page can load the model, free its GPU memory and watch its state through llama.cpp's
    `/models/load`, `/models/unload` and `/models/sse` - off unless `"model_management": true` is in the config
    (#678, thanks @rilken-star).
  - `/v1/models` lists each model's `context_length` for clients that size their requests by it (#649, thanks
    @NorwinYu).
  - `/status` asks for the API key when one is set, and a request during an engine start gets a retryable 503
    (#677, thanks @rilken-star). A reply that ends or is cancelled keeps its final statistics (#652, thanks
    @LostVector).
- **AMD GPUs:**
  - Strix Halo: GLM's prompt experts run with a better occupancy for GLM's shape - about 11% less time for that step
    on our Halo, the same results bit for bit (#634, thanks @mrsirg97-rgb).
  - One Ryzen AI Max APU (Strix / Gorgon Halo) is offered the DFlash2 drafter for GLM in the setup; MTP stays the
    default and the speed calibration keeps DFlash2 only where it is faster (#628, thanks @mrsirg97-rgb).
  - A hipBLASLt tuning preset for GLM's prompt GEMMs, and a warning when a shape is not in the table (#582, thanks
    @precisionailabsllc-collab).
  - EXL3: a specialised one-row decode kernel by default (#470), configurable prompt tiles on RDNA4 (#593) and RDNA4
    matrix prefill, opt-in with `EXL3_WMMA_GFX12=1` until we can measure it (#365) - thanks @LostVector.
  - Experimental Instinct MI300X / MI325X (gfx942) and MI350X / MI355X (gfx950) support, compile-checked (#468, #581,
    thanks @yagop).
  - DeepSeek on two AMD GPUs: an exact peer-VRAM transport for prompts, opt-in (`MAYA_DS4_HIP_PEER_AR=auto`) until a
    two-GPU AMD PC has measured it (#592, thanks @LostVector). The PCIe lane's timing uses the GPU clock on RDNA3 /
    RDNA4, and `DS4_IQ1S_ROWS` chooses IQ1_S's own CPU rows (#563, thanks @Cass67).
- **GLM:**
  - The expert pool keeps at least one route's experts of every size class, so mixed-recipe GGUFs no longer evict
    their own route (#660, thanks @Cass67).
  - IQ1_S / IQ2_S / IQ3_S prompts no longer read garbage on Windows with CUDA 13.2 (#487, thanks @Fringe210).
  - Prompt GEMVs over IQ weights read each weight block once per batch of columns, bit for bit as before (#560,
    thanks @precisionailabsllc-collab), and two small route-kernel optimisations (#451, #486, thanks @merbanan).
  - Windows + NVIDIA, one GPU: a balanced RAM-resident expert plan, opt-in with `MAYA_GLM_RAM_BALANCED=1` (#153,
    thanks @PhysicistLeon).
- **DeepSeek:**
  - Pictures: the vision tower no longer comes out zero when built with C++20 and CUDA 12.1 (#676, thanks
    @rilken-star).
  - DSpark's drafter skips the rows a round cannot keep, with the same drafts (#622, thanks @SeriousRising).
  - `--experts N`: a token takes the router's top N experts (lossy; an engine flag for experiments, #564, thanks
    @Cass67).
  - Drafter and verification timings in the STAT line and `/metrics/prometheus` (#647), and opt-in placements for
    a helper GPU with EXL3 experts and for DSpark's blocks (#527), with the helper's experts shown on their own in
    the Monitor (#599) - thanks @LostVector.
- **CPU lane:** IQ1_M and IQ2_XS rows that are faster on AVX2 CPUs (#623, thanks @SeriousRising) and an AVX-512 VNNI tier for EXL3 rows on
  CPUs that have it (#596, thanks @sbleschke), both bit for bit.
- **MiniMax:** reports include the engine's load summary and image setting (#667, thanks @tobitege).
- **Docs:** the Intel Arc page is up to date with stock llama.cpp (#674, thanks @Jumbomuffin777).
- The README's download badges are served from this repository, so they no longer time out.

## v1.1.40 - 2026-10-30

Experimental Mac support: GLM-5.3-Flash on Apple silicon, from a community contribution. DeepSeek's restore point
near a prompt's tail is now judged by its real cost on multi-GPU layer splits, and the dashboard got a few fixes.

- **Mac with Apple silicon, experimental (GLM-5.3-Flash only)** (#334, thanks @hotocoo): a new engine, `maya-metal`,
  runs GLM-5.3-Flash on the GPU of an M1 or newer Mac through Metal, with the same dashboard and the same OpenAI- and
  Anthropic-compatible API as on Linux and Windows (streamed answers, tool calls, thinking levels, pictures).
  `./maya.sh --backend metal --setup` builds it and downloads the model; on a Mac, `./maya.sh` picks Metal by itself.
  See [docs/METAL.md](docs/METAL.md).
  **This is experimental.** Every change is built and unit-tested on GitHub's Apple silicon runners, but we have no
  Mac and have not run it with the real model, so expect rough edges. If you try it, please tell us how it went in an
  issue: the chip and its memory, the model, the speed `./maya.sh --bench` prints, and anything that went wrong
  (`./maya.sh --report` collects the details). DeepSeek, MiniMax and Qwen stay NVIDIA / AMD only for now, and a Mac
  GPU without Apple silicon's matrix support (a virtual machine's, for example) gets a clear message instead of a
  crash. The Mac engine is only built on a Mac; for NVIDIA and AMD users the only changes from #334 are the
  server and download points at the end of these notes.
- **DeepSeek: the restore point near a prompt's tail is judged by its measured time per token** (#668, thanks
  @creslinux for the measurements): on a layer split (`--tp 1`) whose experts mostly stay outside VRAM, v1.1.39 kept
  that point although its short run cost several times more per token than the rest of the read - a few seconds
  added to every fresh prompt. The engine now compares the two runs' wall time per token and, after its first two
  measured reads, leaves the point out wherever it costs more than reading its tokens again. On three V100s fresh
  prompts then read about 1.3-1.4x faster with 10% of the experts in VRAM (4-8K tokens), and took 7-17% less time
  with the default placement, about three quarters of the experts in VRAM (4-16K tokens), where the point is now
  left out too. Editing the last message
  still restarts from the last user message, and the system-prompt reuse from v1.1.39 is unchanged. One GPU and the
  CPU lane decide as before. `MAYA_DS4_RESTORE_TAIL_AUTO=0` keeps the point on every read.
- **Dashboard:**
  - Monitor: the peak decode speed now follows the live Decode figure, so the live number no longer sits above the
    peak.
  - Monitor: the Context card says clearly what the VRAM window is (with KV streaming, how much of a chat's cache
    stays in GPU memory) and where it is set.
  - Models page: Engine settings > Context size is now the same slider as Settings > Model, up to each model's own
    trained context (1M for GLM, DeepSeek and MiniMax), with the same memory line under it.
  - Chat: the thinking-level picker highlights only the level that is chosen (Low no longer lit Off as well).
  - Models page: GLM on an AMD GPU says why Images is off (the setup does not build GLM's image encoder for AMD GPUs
    yet).
- Also from #334, for every platform: the server refuses requests that a web page of another site sends to it
  unless the config's `cors_origins` lists that page (curl, SDKs and apps like Open WebUI are not affected), a
  connection that stalls in the middle of a request is closed after 5 minutes (a long answer is not cut), and a
  downloaded model file whose checksum does not match is removed so the next setup fetches it again.

## v1.1.39 - 2026-10-29

DeepSeek reuses a shared system prompt across conversations (a new conversation's first token about 19x sooner),
GLM decodes about 22% faster when it reads experts from the SSD, more Strix Halo builds read GLM prompts with a tuned
table, and model files downloaded some other way can be imported.

- **DeepSeek: a new conversation behind the same system prompt and tools answers about 19x sooner** (#607): the
  engine keeps the state at the end of a system prompt and its tools apart from any one conversation (in RAM, about
  20 MB for an 11K-token prompt with 12 tools), so a new chat, a sub-agent or another `--parallel` conversation reads
  only its own part instead of the whole system prompt again. On one V100 with Maya-XS the first token came about 19x
  sooner after an unrelated chat, and about 25x sooner with `--parallel 2` while another conversation was answering.
- **GLM: decode about 22% faster when experts are read from the SSD** (#570, thanks @pschaub for the idea): an expert
  read from the SSD now goes to the GPU piece by piece as it arrives instead of after the whole read. Measured on a
  V100 PC whose RAM holds only part of the experts; a PC that holds every expert in RAM is unchanged.
  `MAYA_GLM_STREAM_FETCH=0` turns it off.
- **Strix Halo: GLM prompts about 1.9x faster on hipBLASLt 1.4.1 builds that rejected the shipped table** (#631,
  thanks @mrsirg97-rgb): a second tuned table ships beside the first, and the engine now uses, for each prompt shape,
  the first table the installed hipBLASLt accepts, so both AMD's Windows wheels and Linux ROCm 7.15 builds get a
  tuned table. On Windows a table on another drive than the engine now loads too.
- **Import model files downloaded some other way** (#666): `./maya.sh --import-model FOLDER` finds Maya's published
  model files in a folder (any names, subfolders, a Hugging Face cache) by size and sha256, moves them into place
  (`--copy` copies them instead) and says what is still missing. Files that do not match are never touched.
- **Chat: the text-file limit follows the context** (#635): instead of a fixed 512 KB it goes from 512 KB to 16 MB
  with the context; a file over it gets a message that names the context and where to raise it.
- **DeepSeek: the prompt ring is sized by each GPU's link** (#609), measured at load: a slow PCIe link gets a smaller
  ring and waits less for each batch, a fast link keeps the 400 MB it had.
- **MiniMax setup: the recommended context counts where its KV cache lives** (#663): on a Windows APU with about
  32 GB of RAM beside its GPU memory, and on a 24 GB card with 128 GB of RAM, it now suggests 128K instead of the 256K
  that about halved the speed there. Other PCs, GLM, DeepSeek and Qwen are unchanged; `--context` still wins.
- **Monitor on Windows + AMD** (#102): GPU load and memory are now shown, from Windows' own GPU counters.
- Every prompt read logs one line for GLM and DeepSeek with the tokens read, the time and the free VRAM before and
  after, per GPU (#648).
- A stopped request is now drained to its end with one conversation (#603, thanks @merbanan; #536): a client that
  went away during a long prompt read could make every later request get the answer of the one before.
- DeepSeek: the restore point near a prompt's tail now leaves itself out where it costs more than it saves, so a fresh
  long prompt on a PC with most experts outside VRAM is no longer about 13% slower than before v1.1.37; an edited last
  message still restarts from the last user message (#668).
- The thinking budget closes the reasoning at a sentence or line end instead of mid-word, and a malformed tool call
  no longer fails the whole answer (#613).
- DeepSeek on Radeon PRO V620 (gfx1030, 2 or 4 cards): short prompts no longer hang (#621).
- DeepSeek on Windows with NVIDIA: a PC with a lot of RAM for copied experts no longer fails to start with
  "cudaHostAlloc failed" (#589).
- Qwen on 2 GPUs: no more "illegal memory access" on the first long prompt (#645); GLM's prompt path got the same
  safety margin.
- `--dump-logits` writes every row with a native (IQ) pack too (#658).
- After an update, a shared build compiles the other model's engine before it starts (#665, thanks @tobitege; #664).
- Windows ROCm wheels: the GPU library links a long folder path left out are made after setup (#574).
- `CMAKE_CUDA_ARCHITECTURES=native` builds for the PC's compute GPUs, not a display card beside them (#56).
- The GLM engine names the GLM settings set in the environment in one start-up line, with the value used where one
  is clamped (#6).
- Docs: running the Maya-XS DeepSeek GGUFs on Intel Arc with llama.cpp's SYCL backend (#401, thanks @Jumbomuffin777).
- README: speed rows from community reports (#566 #577 #585 #586 #594 #614 #653 #659 #663) and a Sponsors section.

## v1.1.38 - 2026-10-29

Qwen CYBER-FROST runs faster on PCs with little RAM, a new chat shows the model that answers it, and the web app's
home-screen icon opens the page.

- **Qwen CYBER-FROST on RAM-short PCs: decode +26%** (#654): on Linux, the experts that neither the VRAM nor the RAM
  holds are now read straight from the model file, without the system's file cache, which such a PC cannot spare.
  Maya checks a sample of experts against the file when it opens it and keeps the old path on a file system that does
  not allow these reads (`MAYA_EXPERT_DIRECT=0` turns them off). On a PC where VRAM and RAM together cannot hold every
  expert, the setup now suggests a context that leaves more of the VRAM to experts (a 32 GB card with 30 GB of RAM:
  128K instead of 256K). Measured on a V100 32 GB with 30 GB of RAM; PCs that hold every expert are unchanged.
- **New chat** (#662, thanks @needmorevram): a card shows the model that answers it (ready or busy, its context, the
  last answer's speed, images, what it saved) with Switch model, and the ideas to start from stay below the message
  box. On a phone the card is one row that opens the Models page. An answer's numbers (tokens, speed) are now behind
  an info button next to Copy and Regenerate.
- **Web app on a phone's home screen** (#656, thanks @needmorevram): the saved icon opens the page instead of a
  not-found error; icons saved with an older version are sent to the page too.

## v1.1.37 - 2026-10-29

DeepSeek keeps restore points so an edited long chat answers about 50x sooner (#639), `--parallel` reads prompts
a piece at a time (#587), faster prompts on Strix Halo and less memory on Windows, and the loop guard never cuts a
tool call.

- **DeepSeek: editing the last message of a long chat gives the first token about 50x sooner** (#639, thanks @needmorevram):
  the engine now keeps restore points in a conversation (the start of the last user message, a point near the
  prompt's tail, the end of the system prompt and tools), so a chat edited at its end or a request that went away
  mid-read no longer reads the whole conversation again. On a 20K-token chat on our 3 V100s the first token after an
  edit came in 0.3 s instead of 18 s. A long cold prompt now takes a slightly different (equally valid) path
  through the last tokens, so its exact words can differ from v1.1.36 on long chats, as they already do after any
  cache hit; `MAYA_DS4_RESTORE_POINTS=0` turns the points off.
- **DeepSeek `--parallel` is faster and DeepSeek can answer with log-probabilities** (#639): a step's attention for all
  its requests runs in one launch (up to ~8% more total speed at four conversations; with DSpark 2 requests together
  +7% and 4 requests +8-12% on our 3 V100s; one request +4%); `logprobs` / `top_logprobs` work on the OpenAI API;
  faster IQ1/IQ2 GPU kernels (the persistent form is on by default for compute capability 8.0 and up) and AVX-512
  CPU rows; IQ4_NL experts; a RAM expert store (`--ssd-cache`, opt-in); `--pack-info`, `--version`, `--profile-run`
  and `tools/ds4/concurrent_check.py` (conversations at once must not see each other's state). Every exactness
  check (together vs alone, `--multi-check`) came out bit for bit. We fixed its Windows and AMD builds and kept the
  RAM copy of the CPU lane's experts on AMD APUs.
- **Web UI follow-ups** (#632, thanks @needmorevram): on a phone the chats slide in beside the page and push it aside,
  and Saved opens as a bottom sheet; the thinking chip opens a thick bar with a segment per level; the Models page
  can delete a model (and its downloaded files if asked, never a file another model runs from), delete the running
  model after a switch, list the files in the models folders that no model uses, and sets more DeepSeek and
  MiniMax engine options; the Monitor shows the peak decode speed since Maya started.
- **The loop guard never cuts inside a tool call:** repeated identical tool calls stay whole and are all delivered; a
  loop inside a single call only gets the repetition penalty.
- **Open WebUI streaming** (#605): the stream is at most 64 tokens behind the model (a block the model copies from its
  own draft streams as it is written, where it used to go silent for 10-20 s and then arrive in a burst); the guard
  closes the thinking far more rarely (more copies are needed inside the thinking, the first two loops only get the
  penalty, the output is never stopped while still thinking, and a stop before any answer says so in one line instead
  of ending empty); a client's `max_tokens` above 1024 no longer shortens the thinking budget; and MiniMax's second
  thinking block after an answer part or tool call is shown as thinking.
- DeepSeek `--tp 3`: new opt-in `DS4_TP_SHARES` gives each tensor-parallel member its own share of a group's expert
  FFN (for example `2,3,4`), so a member that also holds the DSpark drafter and has less free VRAM can hold a smaller
  part and the other members use their room; unset changes nothing (#591, thanks @NenadSteric).
- DeepSeek: a client that sends the same tools in a different order (an MCP hub's server order, plugins registered
  late) no longer makes the engine read the whole conversation again; the tools keep their first-seen order, as on
  the other models. In our test a reordered request went from 15.7 s to 0.3 s (#625, thanks @SeriousRising).
- DeepSeek `--parallel`: prompts are read a piece at a time on an event-driven scheduler, so answers keep writing
  and short questions no longer wait behind a long read. A mixed four-agent run's first token came 16% sooner on
  average and 1.4x sooner at the 95th percentile on our 3 V100s, total time unchanged (#587, thanks @mrsirg97-rgb).
- DeepSeek: a recent-slot fill that fails no longer publishes its slot, so a failed copy can never be used as an
  expert's weights; the expert is read over the RAM lane instead (#646, thanks @handmade0octopus).
- **DeepSeek prompts faster on Strix Halo** (#643, @mrsirg97-rgb): on gfx1151 the prompt's routed experts now go through the
  fused int8 experts GLM already uses (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS gate/up; where a layer's
  formats are not covered the old path stays): prompt speed up ~8% at 2K and 8K on Maya-S, decode unchanged, perplexity
  unchanged (the exact words of a greedy answer can differ, as the prompt's experts now use int8 activations); Maya-XS does not use it. `MAYA_DS4_PREFILL_FUSED=0` turns it off.
- **DeepSeek on Windows: the one-GPU decode path for NVIDIA** (#567, @TheSmokeDev): the single-GPU path that reads streamed
  experts in place now runs on Windows too, with the experts' copies pinned layer by layer as far as Windows allows
  (`MAYA_DS4_PIN_BY_NEED=0` turns that off). Measured by the author on an RTX 3090.
- **DeepSeek on Windows: far less memory held by the experts in the files** (#588, @handmade0octopus): the copied source pages
  leave the process's working set as soon as they are copied, and the in-place experts the CPU lane reads are trimmed back
  to the standby list past a ceiling (`MAYA_DS4_INPLACE_TRIM_GB`, default 6): the peak working set on a 32 GB Halo box fell
  by 42% on Maya-S and the lowest free RAM went from about 1-3 GB to about 9-10 GB, decode unchanged, prompts ~2% slower.

## v1.1.36 - 2026-10-28

DeepSeek drafting now works with `--parallel` (#611), MiniMax keeps its experts once in RAM instead of twice, the same
DeepSeek text whatever ran before, and a round of fixes from reports and pull requests.

- **DeepSeek `--parallel` with the drafter** (#611, @needmorevram): with two or more requests running, each request's
  DSpark drafter now proposes its tokens inside the shared step, and every request's token and drafts are checked in one
  pass, with a rollback of only that request's rejected rows; two or three requests' drafts share one drafter pass. One
  request alone is unchanged, token for token. Our fixes are part of it: on several GPUs a batched verify window of many rows
  took a different rounding path, and one pinned buffer was shared between requests' cache rows (a later request could
  overwrite rows another GPU had not copied yet), so answers could drift from the same request alone; both are fixed, and
  answers at `--parallel` 2 and 4 are the same as alone. With four requests the drafters do not fit one pass, so each
  round drafts only where they do and otherwise decodes a plain token of each as before. On three V100s two requests at
  once finished about 1.1x faster in all and four at the speed of before; on one V100 the gain is smaller.
- **MiniMax keeps its experts once in RAM** (#568, #578; reported by @talisp and @noahark): after an expert is copied
  to the pinned pool or a GPU, its pages in the mapped model files are dropped (Linux: `madvise`, Windows:
  `VirtualUnlock`). Resident memory after load went from 95 GB to 13 GB on a 3-GPU test with identical answers; the
  Windows pool is no longer under-sized by pages that were not "available". `MM3_LOAD_DROP_PAGES=0` keeps the old
  behaviour.
- **MiniMax single-conversation server reads prompts in the calibrated chunk** (#602, @talisp): `prefill-tune.txt`
  was applied to the model but the server kept the command line's chunk.
- **DeepSeek: the same text whatever ran before** (#608, @SeriousRising): windows of 9-16 rows (prompt lookup) took
  another rounding path than windows of 1-8, so a temperature-0 answer could change with earlier requests. All
  window sizes now use one path (`DS4_ASYNC_T` default 16). Logits of 48 prompt positions are bit-identical
  between window sizes 2 and 12; decode and prefill times unchanged or slightly better.
- **DeepSeek: a warning when `--dspark on` finds no drafter** in the pack (#590, @handmade0octopus), instead of
  silently decoding with prompt lookup only.
- **Windows AMD build** (#575, @sakugetu): a failed first configure no longer leaves the HIP Release flags empty
  (unoptimised kernels).
- **Server: a malformed tool call is logged whole** (#613, @NenadSteric), so the cut-off call can be seen; the call
  is carried on the error.
- **DeepSeek CPU lane** (@SeriousRising, #618, #619, #620): the worker pool fences its generation store before the
  sleeper load, so a batch could no longer be left unrun (#618); a sampler CUDA error ends the request instead of
  sending token -1 (#619); a pack whose layer the CPU lane cannot compute is refused at load instead of answering
  zeros (#620; every shipped pack loads as before).
- **CPU lane small calls** (#561, @Cass67): the down jobs read each token's activations from a stack copy
  (`DS4_ACT_COPY=0` is the old way); decode times unchanged here, the reported gain is on 2-socket machines.
- **Linux NUMA** (#562, @Cass67): maya-ds4 stays out of the kernel's NUMA balancing, and a failed `mbind` is said
  once (`DS4_NUMA_BALANCE=1` as before; an existing memory policy is left alone).
- **Windows** (#601, @pschaub): Ctrl+C and Ctrl+Break make the engine wait for QUIT, so stopping keeps the
  conversation.
- **Tests** (#526, @DailyDisco): the HIP report tests work with a home-local `TMPDIR`.

## v1.1.35 - 2026-10-28

GLM keeps every expert in VRAM on NVIDIA where they fit, tuned speed settings are measured again after a driver
change, GLM conversations with pictures keep their slots, faster long prompts for Qwen-3.8-Flash-Next (CYBER-FROST) on
three or more GPUs, and a MiniMax `--parallel` fix.

- **GLM: every expert stays in VRAM on NVIDIA where it fits** (#474, @walker2kk): where the GPUs' memory holds every
  expert, NVIDIA now gets the same complete expert pool as AMD, so a long prompt no longer pushes experts out of VRAM
  and the decode after it stays at full speed (the reporter's 4x A100 split: 2.5x decode). Where the experts do not all
  fit, nothing changes. `MAYA_GLM_COMPLETE_POOL=0` keeps the old pool.
- **A tuned speed setting is measured again after a driver or P2P change** (#419, @catonooka): the CPU-lane tuning
  (`MAYA_GLM_PCIE_SHARE`, `MAYA_GLM_CPU_LANE`, `MAYA_GLM_READ_CHUNKS`) now remembers the NVIDIA driver, the GPUs' slots
  and which GPUs reach each other directly (P2P). When one of them changes, Maya says what changed, drops the old values
  and the engine measures again at its start (the reporter's 2x RTX 3090 after a P2P driver: 1.6x decode back);
  `./maya.sh --calibrate` tunes it again. A setup no longer re-applies a stale stored tuning.
- **GLM: a conversation with pictures keeps its slot** (#331, @Cass67; also reported in #418 by @CoolJohn-lab): a chat
  with pictures is set aside in a conversation slot like a text chat, so a chat with one screenshot no longer reads its
  whole history again each time another chat pushed it out. Kept slots from an older version are removed once at start
  (the slot format changed).
- **GLM: an edited last message after switching chats** (#400, @Zcg2021): A -> B -> back to A with the last message
  edited no longer reads the whole conversation again (that step's prompt read about 10x faster on a 2K-token chat).
- **GLM calibration with more CPU-lane threads** (#178, @Jw88888): on one GPU whose CPUs show no SMT siblings (a VM's
  vCPUs) `--calibrate` also measures more CPU-lane threads than the engine's own count, and lower counts are no longer
  measured slower than they run; new setting `MAYA_GLM_CPU_LANE_MAX`.
- **MiniMax `--parallel`: a short question no longer evicts a long picture conversation:** the picture was read again
  at that conversation's next turn. A new request now takes an empty conversation (or the least recently used one);
  continued conversations are reused as before (that next turn 2.9x faster on 3x V100, its answer the same).
- **Qwen-3.8-Flash-Next (CYBER-FROST) on three or more GPUs reads long prompts with every GPU at once:** with the model
  split across GPUs, the second and third GPU used to take turns on each piece of the prompt; each now works on a
  different piece at the same time. On three V100s with most experts in VRAM, prompts of 4K, 8K and 16K tokens read
  about 1.14x, 1.35x and 1.5x faster (a 2K prompt is one piece: no change); with experts streamed from RAM the gain is
  small. Answers are the same; one GPU and two GPUs are unchanged.
- **Chat:** the attach menu's item reads "Select file".

## v1.1.34 - 2026-10-27

DeepSeek and MiniMax answer several requests at once, fixes for one-GPU and tensor-parallel speed, Qwen-3.8-Flash-Next
(CYBER-FROST) in the setup, each model's own defaults in the chat, your own EXL3 folders in the setup, and a new README.

- **DeepSeek-V4.1-Flash and MiniMax-M3.1-Flash answer several requests at once** (#332): `./maya.sh --parallel 4`
  (Windows: `START-MAYA.bat --parallel 4`; up to 8), or the Models page's Answers at once, as for GLM-5.3-Flash - for
  agents that run several sessions, or several people on one PC. Each conversation keeps its own state; two at once
  write about 1.6x the tokens per second of one after another on a V100 with most of DeepSeek Maya-XS's experts in
  RAM. MiniMax keeps every conversation's cache in VRAM, so KV streaming and its drafter
  are off while more than one runs, and the setup recommends a context that leaves them room.
- **DeepSeek on one GPU with every expert in RAM** (#551, @talisp): the one-GPU decode path now turns itself off where
  nothing would ever stream from the disk (`--mmap-experts off`, or auto with all of them copied); it cost 4-9% of
  decode on the reporter's L40S, and decode was 2.2x faster without it on a V100 test PC. Nothing to set.
- **MiniMax CPU lane** (#552, @talisp): `--cpu-threads N` now means N threads in all, as for DeepSeek (it started
  N + 1: about 1.3x faster decode with N = the cores); by default 2 cores stay free for the engine's other work on a
  CPU without SMT (a VM's vCPUs), and decode times the CPU lane again when the start-up timing was off.
- **MiniMax prompts on one GPU** (#552): the prompt calibration also tries larger chunks where most experts stay in
  RAM and keeps one only when it reads prompts clearly faster without slowing decode: 1.9x faster prompts on a V100
  with a quarter of the experts in VRAM.
- **MiniMax tensor parallel with DSpark** (#556, @bandito1): the VRAM the drafter's GPU uses alone was left empty on
  the other GPU of its group; that GPU now fills it with more experts (about 1.2x decode on a two-GPU test with half
  of the experts outside VRAM).
- **Qwen-3.8-Flash-Next (CYBER-FROST) in the setup:** its Q5_K_M GGUF, pinned and checked, with its MTP drafter built
  from the GGUF's own block (no second download), its experts read straight from the GGUF where RAM cannot hold them
  all, INT8 KV cache, and the model card's settings (temperature 1.0, top-p 0.95, top-k 20; reasoning efforts low,
  medium and xhigh). Text only.
- **Each model's own defaults:** the setup writes each model's card sampling and thinking level into its config every
  time, the chat uses them until you choose something, and switching models starts at the new model's own. GLM gets
  its Max level and penalty fields; Top-k and Min-p "off" take effect; a chat continued on another model takes its
  nearest thinking level; the same seed gives the same answer on DeepSeek and MiniMax. The chat follows a streaming
  answer until you scroll, and notifications get a close button.
- **Your own quants in the setup** (#545 @sebastian-burlacu, #547 @misty-soverin, #528 @woodsonl): `--model-dir`
  takes an EXL3 folder of GLM-5.3-Flash or MiniMax-M3.1-Flash at any bit rate, checked file by file, with the
  folder's own sampling and chat template; a GLM GGUF with another expert count (a pruned model) no longer gets the
  shipped 288-expert profile. The model list is shorter: unsloth's DeepSeek UD-Q4_K_XL and turboderp's GLM
  EXL3 sc_4.10bpw are no longer offered (named by hand, or set up before, they work as before).
- **DeepSeek expert tables** (#550, @handmade0octopus): two races closed - a streamed expert no longer lands in a
  recent slot while its swap is pending, and a table update waits for the device's earlier one.
- **DeepSeek tensor parallel: a stopped prompt no longer wedges the pair** (#539, @zhangxiaoxing): one GPU spinning
  and the other idle until a restart. A request that stops moving for 10 minutes now ends the engine with a report and
  the server starts it again; an engine stopped by a signal is no longer reported as out of RAM (#494).
- **More fixes:** DeepSeek on a 2-socket PC no longer gets killed for memory at load with RAM free (#507,
  @zhangxiaoxing); `--calibrate` measures the layer split too on two to four equal GPUs (#502, @noonghunna); one busy
  moment at MiniMax's start no longer moves every expert to the GPU for the session (#548, @noonghunna); `--bench`
  uses MiniMax's own chat format and engine on AMD and works with a `--parallel` config (#549 @noonghunna, #420
  @oscarlius, #509 @knoodrake); Linux setups warn when systemd-oomd could end the session during a large load (#497,
  @HansStrupat); the CPU expert kernel builds with an assembler without AVX512-VNNI (#535, @biochem-fan); a Windows
  AMD build with only Visual Studio 2026's Build Tools says what to install (#544, @wonder-sound).
- **README:** a shorter front page - quick start, one "pick your model" table with each quant under its own model
  (#554, @AutisticPancake), quality, and every user speed report back in a closed section per model; each model's
  files and options in [docs/MODELS.md](docs/MODELS.md).

## v1.1.33 - 2026-10-27

A quick fix for setting up MiniMax-M3.1-Flash from our GGUFs.

- **Fix: a new MiniMax GGUF setup finishes again** (#555, @GoKu-Gear6): the setup's pack step now finds the
  `-maya-indexers.bin` file beside the shards. Since v1.1.31 it stopped with "the sparse-attention indexer of layers
  0, 1, 2 is not in the set". A MiniMax already set up was not affected.

## v1.1.32 - 2026-10-27

A quick fix for the new web UI.

- **Fix: the "Saved" popover is whole again** (#553, @needmorevram): the glass sidebar sits above the main column,
  so the popover at the bottom of the sidebar is no longer cut off at its edge.

## v1.1.31 - 2026-10-27

MiniMax answers faster, DeepSeek reads copied text faster and keeps its pictures off the GPU, orcarouter's
abliterated DeepSeek in the setup, and a new web UI.

- **MiniMax-M3.1-Flash much faster:** decoding with the DSpark drafter is about 1.5x as fast as in v1.1.30 on
  three V100s and on a Strix Halo, plain decoding about 1.2x. A bug since v1.1.29 left the drafter guessing
  without the prompt, so it rarely helped; it now drafts from the whole conversation. Faster dense kernels too,
  with the same answers as before.
- **DeepSeek: copied text up to ~1.6x faster** (#540, #543, @needmorevram): when the answer repeats earlier text -
  a file sent back with small edits, quoted text - the engine checks the tokens that followed that text instead of
  only the drafter's guesses, with and without DSpark. On by default on NVIDIA and AMD (about +27% on an edit on
  a Strix Halo); `--suffix-draft 0` turns it off.
- **DeepSeek pictures take no VRAM between pictures:** the vision tower borrows its working memory only while a
  picture is read and gives it back, so about 320 MB more of the model stays on the GPU - as GLM and MiniMax.
- **orcarouter's abliterated DeepSeek-V4.1-Flash** (#520, @needmorevram): `--model deepseek` offers
  "orcarouter Abliterated Mix-128G" and "Mix-256G" below Maya's quants, the one that fits the PC recommended. They
  use Maya's own n-gram tables (their table is DeepSeek's own, so the higher-precision copy is shared with Maya's
  DeepSeek quants and their 110 GB table file is not downloaded). A gated repo: the setup uses your Hugging Face
  login. Also from #520: a tensor-parallel group reads long prompts much faster (~7x at `--tp 8` in his runs).
- **A new web UI** (#538, @needmorevram): a new chat, Settings, Monitor, a Models page to switch models and edit
  each one's engine settings, and "Saved" - what the model's own API would have charged. The new look is the
  default; the violet colours are a choice in Settings › General. Works offline: every library and font is in the
  repo.

From the community, thank you:

- **DeepSeek decode latency** (#495, @needmorevram): the CPU lane works in one batch per node, kernels launch
  dependent on the one before (newest GPUs), and the CPU answers its own requests - the same answers.
- **DeepSeek on more PCs and setups, all opt-in:** a series for tensor-parallel groups and a helper GPU - fused
  decode stages, exact trims checked at load, a pipelined all-reduce for two GPUs, uneven groups and the helper GPU in
  the prompt path, long prompts' exact skip and borrowed expert slots, a VRAM cap for the drafter's experts (#511-#519,
  @pepuscz); tensor parallel with uneven heads (#411, @NenadSteric); full zero-copy routes (#530) and a
  cache-budgeted Engram read-ahead (#524, @handmade0octopus); re-quantized attention matrices at load (#473) and RAM
  copies that follow the routes (#449, @cryptedy); direct I/O for the RAM copies (#421, @tctiger); packed cache
  transfers for EXL3 tensor parallel 2 (#493) and a refresh of the startup expert profiles (#399, @LostVector); a
  direction projection before each residual write, `--ablate` (#469, @JoshBolding).
- **Loading DeepSeek:** the experts' pages are dropped as they are copied, with the load's threads and file order set
  (#434, @Ross-Yang-94).
- **AMD:** RDNA 4 attention acceleration (#529, @nicholas631), MI50 / gfx906 as a build target (#505, @0c33), and
  opt-in prompt-path options: transfer pruning (#297, @LostVector) and int8 MMQ for routed experts (#354,
  @boxwrench).
- **NVIDIA DGX Spark (GB10) and Grace** on CUDA, and the prompt path recovers from a failed allocation (#471,
  @xcpatr9231975).

Fixes:

- **DeepSeek GGUF experts uploaded from NUMA-split RAM copies** are right again (#533, @tctiger).
- **Calibration** respects the effective tensor parallel (#435, @Whamp).
- **`--parallel` is refused for DeepSeek and MiniMax** before it is written into their configs (#525, @DailyDisco).
- **MiniMax quants on the Hub:** the dense layers' indexers file is now `<name>-maya-indexers.bin` (the same bytes;
  the Hub read the lone `.gguf` as the model). The setup renames a v1.1.30 download in place.

## v1.1.30 - 2026-10-27

MiniMax-M3.1-Flash in Project Maya's own quants: the whole model in a 128 GB PC.

- **MiniMax-M3.1-Flash-Maya-XS and -Maya-S on Maya:** `./setup.sh --model minimax-maya-xs` (or `minimax-maya-s`)
  runs our GGUF quants on `maya-mm3`: Maya-XS (~93 GB, the experts in about 1.6 bits) fits a 128 GB
  PC's memory, Maya-S (~122 GB, about 2.1 bits) is closer to the original. Run on Maya, both score as
  measured for their model card (the quality table there).
- **NVIDIA from V100 on and AMD, Linux and Windows**, with the experts VRAM cannot hold computed on the CPU from RAM,
  the INT8 K/V cache and the context fitted to the PC's memory, as for the EXL3 quant.
- **Pictures and DSpark drafting with the GGUFs**, on NVIDIA and AMD: the vision tower and the drafter come from the
  EXL3 repo's own files (about 4 GB), downloaded once beside the model.
- **MiniMax's EXL3 quant on AMD, experimental**, as GLM's EXL3 quants there: `maya-mm3` builds for AMD GPUs with its
  EXL3 kernels, and the setup offers the quant there too.
- **The same files work in llama.cpp:** the three dense layers' indexers are kept in a small file of their own, which
  Maya loads to run MiniMax's sparse attention in every layer.
- **One naming scheme for every model's quants:** the model first, then the tier by the experts' bits - XS (~1.6),
  S (~2-2.5), M (~3-3.5), L (4+). The setup and the dashboard show "GLM-5.3 · Maya-S24", "DeepSeek V4.1 · Maya-XS",
  "MiniMax M3.1 · Maya-XS (93 GB)", and `--model` takes setup ids: `glm-maya-s`, `deepseek-maya-xs`,
  `minimax-maya-xs` and so on. Every name used before (`--model Maya-S24`, `--ds4-quant maya-xs`, ...) still works,
  and installed models and their configs carry on as they are.
- **DeepSeek: a 256K context by default** wherever the PC's VRAM and RAM hold the model; PCs with less keep 64K. A
  setup again keeps the context you chose before.
- **A loop guard for every model:** an answer that falls into repeating one block over and over, in the thinking or
  the answer, is caught as it starts and steered out of it; on by default (`MAYA_LOOP_GUARD=0` turns it off).
- **MiniMax answers faster, on NVIDIA and AMD:** a token's attention keeps the whole GPU busy, the layers are shared
  out over the GPUs by what each one needs (more experts in VRAM), and where the experts fit in the GPU a token no
  longer waits for the host at every layer. On three V100s Maya-XS answers about twice as fast as the EXL3 quant with
  its drafter did in v1.1.29, and the EXL3 quant itself decodes about 13% faster.
- **MiniMax reads prompts faster, tuned to each PC:** a prefill calibration measures the best way to read prompts on
  this PC once (the setup, `./maya.sh --calibrate`, or the first start of an earlier setup) and the engine keeps it;
  on the Gorgon Halo Maya-XS reads a 1K-token prompt about 1.4x and 4K-16K-token prompts about 1.75x as fast, with the
  same quality on the reference prompts.
- **DeepSeek's EXL3 quants on AMD, experimental:** the setup offers them there with a warning, as GLM's and
  MiniMax's EXL3 quants.

From the community, thank you:

- **EXL3 faster on V100, T4 and RTX 20** (#461, #484, #485, @merbanan): decode cuts its trellis windows together and
  splits a routed expert's gate and up, prompts use the tensor cores for the light experts - the same results.
- **turboderp's self-calibrated GLM EXL3 quant at 4.10 bits in the setup** (#256, @needmorevram).
- **DeepSeek kept conversations hold pictures too** (#462, @markrussi), and **can be capped in RAM**
  (`MAYA_DS4_SLOT_RAM_GB`, the least recently used spilling to disk; #523, @handmade0octopus).
- **DeepSeek's Engram cache in the engine stats and `/metrics`** (#522, @handmade0octopus).
- **DeepSeek on more PCs:** the RAM budget counts ZFS's reclaimable cache (#492, @saltacc), the CPU lane uses up to
  four NUMA parts (#463, @geoffreybyers), the IQ1_S CPU lane runs fast on AMD Zen to Zen 2 (#489, from a post by
  @superalesha), the drafter can go on another GPU group (experimental, opt-in; #464, @LostVector), and
  `ds4_gguf_test` builds on Windows again (#465, @OscarSheng).
- **DeepSeek EXL3 packs** read the mixed-precision quant map as the quant made it (#481, @cgi-yf; closes #430).
- **DSML tool calls:** a value ending in part of a closing tag no longer swallows the rest of the call (#482,
  @catonooka).
- **GLM's thinking budget with a small `max_tokens`** keeps room for the reasoning (#488, @Fringe210).
- **The live decode rate is per request** in the Monitor with `--parallel` (#472, @asdacap).

Fixes:

- **EXL3 builds for Pascal again** (#479).
- **DeepSeek on Windows starts even when the OS will not pin all its RAM** - the same answers, with a warning (#521).
- **`--tp` follows the GPUs you choose now** when the setup runs again (#436).
- **DeepSeek's one-GPU decode path only where experts actually stream from RAM** (#496).
- **A DeepSeek GGUF drafter without its DSpark settings** gets them filled in, or is left out with a warning, instead
  of loading and never drafting (#500).
- **A streamed request waiting in the queue sends keep-alives**, so clients with an idle timeout wait for their turn
  (#483).
- **A request too long for the context gets OpenAI's context-overflow error**, so agents compact and retry (#432).

## v1.1.29 - 2026-10-26

MiniMax-M3.1-Flash joins GLM and DeepSeek as Maya's third model, on an engine of its own, with MiniMax's own
settings and fitted to each PC from the first release.

- **MiniMax-M3.1-Flash on its own engine** (#477, @needmorevram): `./setup.sh --model MiniMax-M3.1-Flash` downloads
  Mia-AiLab's EXL3 3.5 bpw quant (197 GB, every file checked) and runs it on `maya-mm3`, the engine @needmorevram
  built for this model: tensor parallel over groups of GPUs, the DSpark drafter (about 1.5x decode in his runs),
  pictures, a streamed K/V cache, and the experts VRAM cannot hold computed on the CPU from RAM. On an RTX 3090 with
  eight RTX 5060 Ti he measured 38.2 tokens/s writing code.
- **Prompts about 4.5x faster, decode up to 13% faster** (#490, @needmorevram, his figures): with tensor parallel the
  GPU groups now read a long prompt together, with the same perplexity. Also from him: a rotation that cuts the INT8
  K/V cache's quality loss by about three quarters (now on by default), and MiniMax tool calls keep a value that may
  be a string as a string.
- **Windows and V100-class GPUs:** MiniMax runs wherever DeepSeek's EXL3 does: NVIDIA from V100 up, on Linux and
  Windows (Windows is new: tell us how it goes), with the V100, T4 and RTX 20 tensor cores in use.
- **A compact K/V cache by default:** INT8 takes half of BF16's memory, so a longer context or more experts fit;
  `fp8`, `fp4` and mixes are options (`--kv-cache`).
- **Pictures on, never parked in VRAM:** the vision tower stays in RAM or on the SSD and comes to the GPU only while
  a picture is read, so the VRAM goes to the model.
- **Fitted to each PC:** the setup recommends the context (up to the model's 1M) by the PC's memory, the engine plans
  VRAM and RAM at start and steps down with a note instead of failing, the DSpark drafter stays only where it measures
  faster, and the CPU lane uses the PC's own cores.
- **MiniMax's own settings:** the model card's sampling (temperature 1.0, top-p 0.95), MiniMax's official prompt
  format, and its thinking levels in the chat: Auto (the default, the model decides whether to think), Low to Max,
  and Off.
- **Fix: an empty answer after an engine error** (DeepSeek and MiniMax): the request after a failed one (an
  unreadable picture, for example) now gets its own answer.
- **New setting:** `"reasoning_effort": "auto"` (any model) asks for the model's own default level.

**MiniMax runs on** NVIDIA V100 / RTX 20 and newer, Linux and Windows, with about 250 GB of VRAM and RAM together. Its license,
the MiniMax Community License (`LICENSE.minimax-m31`), allows non-commercial use freely; commercial use has conditions.

## v1.1.28 - 2026-10-25

DeepSeek decodes faster on a single NVIDIA GPU and reaches its full 1M context, the chat stays steady while it writes
long code, and AMD and multi-GPU setups get new opt-in options.

- **Faster DeepSeek decode on one NVIDIA GPU** (#476, @RubenTorney): when the PC's RAM holds the experts, the GPU now
  gets the experts it needs much more efficiently and keeps more of them close at hand. Up to about 2x decode reported
  on an RTX 3090, +14% on a V100 here and +35% with less VRAM free; prompts read at the same speed. It is on for Linux
  with one NVIDIA GPU; Windows, AMD and multi-GPU setups keep the previous path, and the start's log says which runs.
- **DeepSeek 512K and 1M contexts** (#442, @needmorevram): the setup and the dashboard now offer the model's full
  context. A longer context takes VRAM from the experts, and a prompt that long takes a while to read.
- **A steadier chat while it streams** (#478, @needmorevram): long code answers no longer flash or jump, scrolling up
  stops the chat following the answer, and the sidebar shows the model's logo and name.
- **GLM on AMD, opt-in** (#454, #455, #456, #457, @pepuscz): the expert helper now works beside a layer split, Maya-M's
  experts can run on a tuned RDNA kernel, the profiler shows attention in more detail, and alternative decode
  attention kernels give the same results to the bit. With these settings off nothing changes (`docs/SETTINGS.md`).
- **DeepSeek on several GPUs, opt-in** (#412, #415, @pepuscz): the DSpark drafter can be spread over a tensor-parallel
  group to free room on the first GPU, and a helper GPU can take the experts VRAM cannot hold (Linux). Off by default.

## v1.1.27 - 2026-10-24

DeepSeek decodes up to twice as fast on PCs whose RAM holds its experts, GLM reads whole videos, and fixes for a
Windows server that froze on the first picture and for DeepSeek's calibration.

- **DeepSeek decode where the RAM holds the experts:** `--mmap-experts auto` (the default) now copies a GGUF's CPU-lane
  experts into RAM when all of them fit with room to spare, instead of reading them from the model's files at every
  token. Reported on #339 and #441: +22% on four V100s with 504 GB, about 2x on a 20 GB card with 255 GB, +23% on four
  RTX 3090s with 126 GB; +23% on three V100s here. With less RAM nothing changes (a part copied was measured slower);
  `--mmap-experts on` keeps them in the files.
- **GLM reads whole videos** (#248, @kabachuha): send a video like a picture (OpenAI `video_url`, Anthropic `video`);
  its frames, 4 a second, go through the picture encoder. Needs ffmpeg and ffprobe on the PC (Linux: `sudo apt install
  ffmpeg`; Windows: `winget install Gyan.FFmpeg`). Only real video files reach ffmpeg (MP4, MOV, WebM, MKV, AVI), and a
  video longer than `MAYA_VIDEO_MAX_FRAMES` frames (240, a minute) is refused before it is decoded.
- **Windows: the server froze on the first picture** (#444, @DikiyLifter): the thread that watches the starting program
  held stdin's lock in a blocking read, and the first picture's `import numpy` waited on it forever. The pipe is now
  polled. Every version since v1.1.18 was affected.
- **GLM decode on Volta** (#459, @merbanan): the decode's sparse attention on the V100's tensor cores - its attention
  ~4x faster, decode a few percent. `MAYA_GLM_MLA_V70=0` turns it off.
- **DeepSeek calibration** tests the CPU-lane thread counts whenever the lane has threads, fewer than every CPU first
  (#433, @talisp: one GPU went from 15 to 41 tok/s with fewer threads, and `--calibrate` had skipped the test).
- **Fixes:** with `MAYA_DS4_TP_GGUF_UNEVEN` the busy experts' buffers are sized for the widest layer, so a 2-GPU tensor
  parallel no longer fails on the first request (#446, @pepuscz; #439); the busy experts' FP16 path takes only the
  experts already in VRAM; IQ1_M experts on the CPU lane up to 14x faster, the same results to the bit (#452, @Whamp);
  DeepSeek GGUFs with IQ2_XS experts (from #357, @OscarSheng), Q5_K dense weights or IQ4_NL Engram tables load, and
  an Engram table in a format the engine cannot read stops the load with a message instead of crashing.

## v1.1.26 - 2026-10-23

DeepSeek reads prompts up to 1.5x faster on NVIDIA V100s and faster on every NVIDIA GPU, its long tool calls stream,
and fixes for two-GPU Windows setups and the benchmark.

- **DeepSeek prompts on Volta and Turing** (V100, RTX 20): the sparse attention now runs on their FP16 tensor cores,
  like RTX 30 and newer since v1.1.24 - twice as fast as before on a V100, as exact as the old path (the held-out
  KL against the original model the same). `DS4_ATTN_V7=0` turns it off.
- **DeepSeek prompts on every NVIDIA GPU:** a prompt's busiest experts are decoded to FP16 once and multiplied by the
  library's GEMM instead of being decoded again for every 64 rows (`DS4_FAT_ROWS`, 64 rows by default; 0: off), and
  cards of 16-32 GB get wider attention slabs (fewer FP16 decodes of the same weights). Together on three V100s:
  2K-token prompts ~1.3x, 8K and 32K ~1.5x faster; decode the same.
- **DeepSeek prompts, more:** the expert copies keep going while the host waits for the routing (#360, @OscarSheng);
  prompt skip across a 2-GPU layer split (#343, @Gazelle221B); `--tp 1` on one GPU takes the chunked prompt path
  (#320, @pietroMastro92); tensor parallel 2 on Maya's quants, opt-in `MAYA_DS4_TP_GGUF_UNEVEN` (#408, @pepuscz).
- **DeepSeek decode:** two cores left free beside the CPU lane where it would take every logical CPU (#359,
  @OscarSheng; with SMT only where it helps, settable with `MAYA_DS4_LANE_FREE`); the CPU lane prefetches only the
  expert pages not already in RAM - Windows decode +6-7% (#425, @cryptedy).
- **GLM prompts on Volta:** the prompt attention in one pass (#335, @merbanan) - long prompts ~8% faster on a V100.
- **DeepSeek tool calls:** a long string argument (a file's content) streams as it is written, so clients with a
  stream-idle timeout no longer give up while the model is still writing (#403).
- **Windows, GLM on two GPUs:** the RAM tier is pinned in pieces of at most 1 GB, so the second GPU gets its share of
  Windows' pinning budget instead of 0 GB and the start no longer fails (#417). `MAYA_GLM_PIN_PIECE_MB=0`: one block.
- **Fixes:** the server's queue no longer stays blocked after an engine restart handed out a request number still in
  use (#330, @jettoblack); `--bench` sends DeepSeek its own chat format and `--report` shows DeepSeek's placement and
  speed lines and its pictures setting (#416); `--mmap-experts` is a setup option kept by later setups (#422).

## v1.1.25 - 2026-10-23

Several conversations at once on GLM get faster, DeepSeek keeps conversations across switches and restarts, and a
batch of fixes - among them DeepSeek's EXL3 setup and its thinking budget.

- **DeepSeek EXL3 setup** no longer stops at the pack step ("keeps dense weights in FP8", #376): since v1.1.21 every
  fresh EXL3 setup did. A download already made carries on from the pack step.
- **DeepSeek keeps conversations** across switches and restarts, so agents with sub-agents stop re-reading their
  prompts: opt-in, `MAYA_DS4_SLOT_KEEP=1` (#356, @mrsirg97-rgb). A retried prompt or a re-rendered turn is taken back at
  the conversation's checkpoints (#394, @mgabor3141).
- **DeepSeek's thinking budget** (`thinking_budget` in the config) is kept: the reasoning ends there and the answer
  follows (#363). A 1..100 `reasoning_effort` shows as itself at the start.
- **DeepSeek decode:** the PCIe lane is now judged over whole decode steps too, and streams only where the token gets
  faster (#329). `DS4_STREAM_TOKEN_AB=0` keeps the earlier check alone.
- **GLM, several conversations at once** (`--parallel`, @somnergy): MTP drafting in the batched steps
  (`MAYA_GLM_MULTI_MTP`, #385) and the rows' attention and small kernels in one launch (`MAYA_GLM_ROWS_ATTN` /
  `_ROWS_SMALL`, #391); running requests keep decoding while a new prompt is read (`MAYA_GLM_PREFILL_INTERLEAVE` /
  `_GAPS`, #386; `MAYA_GLM_PREFILL_MIN_CHUNKS`, #392); a conversation's system prompt is kept in a slot, so new
  conversations restore it instead of reading it again (#387). All opt-in except #387's, which is on with the slots.
- **GLM EXL3 prompts:** short chunks on the tensor cores, `MAYA_GLM_EXL3_MMA_ROWS_SHORT` - 2K-token prompts 28% faster
  on the contributor's PC (#388, @somnergy).
- **Fixes:** the server no longer answers "exceeds the context (0)" to every request after an engine that died could
  not start again - each request tries again, or says why it cannot (#351); `--speed-calibration` measures DeepSeek's
  DSpark drafter again (#393); the Monitor finds an engine started through a launcher (#398, @somnergy); the pack's MTP
  message no longer reads as drafting off (#327); docs on the CPU lane's threads (#390, @somnergy).

## v1.1.24 - 2026-10-22

A fix for DeepSeek on two NVIDIA GPUs under Windows, faster DeepSeek prompts on NVIDIA RTX 30 and newer and on RDNA 4,
and new options for large-RAM servers.

- **DeepSeek on two or more NVIDIA GPUs on Windows** no longer hangs on the first prompt (#384, #303): one GPU waited
  for a hand-off the other GPU's queued work had not yet sent. `DS4_WIN_SUBMIT=0` restores the old behaviour for
  comparison. Linux and one-GPU setups are unchanged.
- **Monitor: DeepSeek's "Where the experts live" card** shows VRAM, RAM and SSD apart again, each with its experts and
  GB, and the experts a token from RAM, from the SSD and promoted to VRAM - as GLM's - with the n-gram memory beside
  them (from the SSD: measured on Linux).
- **Prompt attention on NVIDIA tensor cores** (RTX 30 and newer, sm_80+; #369, @jinsoojinsoo) and **on RDNA 4's
  matrix cores** (#370, @Gazelle221B), like RDNA 3's since v1.1.21. `DS4_ATTN_MMA=0` / `DS4_ATTN_WMMA=0` turn them off.
- **Tensor parallel:** a GPU group member reads only its own expert rows from the RAM copy (#377, @NenadSteric).
- **Large-RAM Linux servers:** opt-in locked Engram tables (`DS4_ENGRAM_RAM=1`) and every CPU-lane expert held in RAM
  with no fallback to the SSD (`DS4_REQUIRE_ALL_RAM=1`) (#368, @tctiger). [docs/SETTINGS.md](docs/SETTINGS.md).
- **Options** (@pepuscz): `MAYA_DS4_Q8_BATCH=1` rounds a GEMV call's inputs in one launch, with the same bits (#382);
  `MAYA_DS4_LT_STORE` keeps AMD's measured hipBLASLt picks outside the pack (#381); `DS4_PROF` prints its line for each
  served request (#380); the kernel test fails on a NaN or Inf (#379).

## v1.1.23 - 2026-10-22

A fix for DeepSeek conversations past 32,768 tokens on AMD GPUs and NVIDIA RTX 20 cards.

- **DeepSeek past 32K tokens on AMD (Strix Halo, Radeon) and RTX 20:** since v1.1.22, once a conversation passed
  32,768 tokens the engine stopped (`ds4 gguf mv: invalid argument`). The long-context top-k now sizes its buffer from
  each GPU's shared memory - the same picks, the same speed. NVIDIA V100, RTX 30 and newer were not affected.
- **Maya-XS** is no longer labelled experimental in the setup.

## v1.1.22 - 2026-10-22

DeepSeek-V4.1-Flash gets Maya-XS - the whole model in a 128 GB PC's memory - tensor parallel on several GPUs, and much
faster drafting on one GPU.

- **Maya-XS (experimental): DeepSeek-V4.1-Flash in 120.6 GB of memory**, its own 2-bit DSpark drafter included - every
  one of its 384 experts a layer kept, in ~1.6 bits (IQ1_S), rounded with error feedback layer by layer on the
  quantized model itself, from three times Maya-S's calibration text (code, three.js and front-end, tool calls and
  agent traces, long reasoning). The Engram tables (161 GB, Q6_K) stay on the SSD as with Maya-S. On a 128 GB Ryzen AI
  Max every expert sits in GPU memory. `./setup.sh --setup --model DeepSeek-V4.1-Flash-1017 --ds4-quant maya-xs`.
  The engine now runs IQ1_S and IQ1_M experts on NVIDIA, on AMD and in the CPU lane.
- **DeepSeek tensor parallel on several GPUs** (#344, @needmorevram): prompts ~1.9x and answers ~1.55x faster at
  `--tp 8` than v1.1.21 on 9 GPUs, the same perplexity; `./maya.sh --calibrate` tunes `--tp`. On one GPU, drafting
  decodes **~1.85x faster** (Maya-S with DSpark on a Ryzen AI Max, the same drafts kept: each verify round about half
  the time).
- **AMD:** a 2-GPU DeepSeek hang on the first long prompt with hipBLASLt fixed (#367, @Gazelle221B; #366); the packed
  sparse attention's LDS swizzle, opt-in `DS4_HIP_ATTN_SWIZZLE=1` (#348, @LostVector); `--bench` takes the DeepSeek
  engine on HIP (#350, @GravLabs).
- **DeepSeek on Windows** (@OscarSheng): a 1 ms timer while the engine runs (#358; `MAYA_DS4_TIMER_MS=0` leaves it),
  64 Engram readers (#361) and unbuffered Engram reads (#362; `DS4_EG_DIRECT=0` = before) - faster prompts.
- **DeepSeek prompt report:** which experts a prompt found resident and the bytes it streamed, `DS4_PREFILL_STATS=1`
  (#364, @LostVector).
- **GLM:** a prompt's lending keeps the more recently used experts in RAM - 40% fewer disk reads after a fresh prompt
  (#352, @merbanan).
- **Fixes:** maya-ds4 builds with CUDA 12.0 / 12.1 (#336); the HIP build's test programs link (#355); `VERSION` holds
  the version again (v1.1.21's was empty).

## v1.1.21 - 2026-10-21

DeepSeek-V4.1-Flash reads prompts about 2.4x faster on AMD Strix Halo and Radeon RDNA 3 / 4, decodes faster where its
experts sit in GPU memory, and EXL3 runs faster on AMD.

- **DeepSeek prompts on AMD: about 2.4x faster** (Maya-S on a Ryzen AI Max through the server, 4K-18K-token prompts,
  2.35-2.53x), the answers the same within rounding:
  - the sparse attention and the low-bit experts run on the matrix cores (RDNA 3 / 4);
  - the dense projections run on hipBLASLt with the fastest kernel for each shape measured on your GPU, kept in the
    pack (`lt-picks.txt`) so only the first start pays the tuning;
  - larger attention slabs where the GPU has the memory (sized from it: 32 GB and smaller cards as before), leaner
    expert tiles, the router 8 tokens at a time, the experts reading the prompt's FP16 rows - the same results bit
    for bit.
  `DS4_LT=0`, `DS4_ATTN_WMMA=0`, `MAYA_DS4_NO_TC=1` and `DS4_ROUTER_ROWS=0` turn parts off.
- **DeepSeek on NVIDIA:** the same leaner expert tiles - a prompt's expert sets 5-11% faster on a V100.
- **DeepSeek decode: layers whose experts are all in GPU memory skip the host** (no mailbox, no wait) - about 9% more
  tokens a second with Maya-S on a Ryzen AI Max, the same tokens. `DS4_HOST_FREE=0` = before.
- **EXL3 on AMD: the experts about 30% faster**, and every EXL3 kernel rounds alike on AMD (drafting no longer changes
  answers there).
- **Tests:** the DeepSeek-V4.1 encoding fixtures stay byte for byte on Windows clones; DeepSeek's chat encoding checked
  against DeepSeek's official repository: identical.

## v1.1.20 - 2026-10-21

Stop now stops at once, DeepSeek-V4.1-Flash decodes ~6.5% faster on a Strix Halo and fits its GPU memory by itself,
Windows starts Maya again from `START-MAYA.bat`, the port can be changed from the dashboard, and a round of community
work.

- **Stop stops, even while a long prompt is read.** Pressing Stop while DeepSeek-V4.1-Flash read a long prompt let it
  read to the end first (a minute or more on a 28K prompt). It now stops within seconds, and the conversation before
  it stays loaded, so your next message does not read it again.
- **DeepSeek: faster drafting, ~6.5% more tokens a second** with the DSpark drafter on a Strix Halo, the same answers:
  a draft whose earlier drafts would likely be rejected is no longer verified (`MAYA_DS4_DSPARK_CUM`, 0.5; `0` = off).
- **DeepSeek on a Strix Halo / Windows APU: the GPU's memory, measured.** Windows' HIP counts an APU's GPU memory plus
  shared system memory (172 GB on a 160 GB Gorgon Halo); DeepSeek now keeps the model within the dedicated part, as
  GLM already did - no `--vram-experts` needed, the full speed by itself.
- **Windows: `START-MAYA.bat` works again** (#315, #322): since v1.1.18 its screen showed the setup and then did
  nothing; thanks to @kelheor for pinning down the cause.
- **Dashboard: Settings > Port** moves Maya to another port; it starts again there and the page follows.
- **Setup: you choose the drafter, or skip the speed test.** Before the 10-30 minute measurement the setup asks:
  measure, use the drafter, or no drafter (`--drafting measure|on|off`); the choice is kept.
- **Server:** a request whose client went away leaves the queue at once (#314, thanks @jettoblack); with `--parallel`
  each request reports its own timings and cached tokens (#310, thanks @pepuscz).
- **DeepSeek's EXL3 quants on the Tesla V100.** The setup now offers the EXL3 quants from the V100 on (text; pictures
  from the RTX 30 / A100 on): the prompt path runs portable kernels there, and the experts take the newer kernels
  where the older ones did not cover DeepSeek's width.
- **EXL3 on AMD GPUs:** the prompt path's expert kernels (#298 by @LostVector) - the groundwork for running EXL3 quants
  on a Strix Halo.
- **GLM:** fused prompt experts on the RX 7900 XT / XTX, +5-13% prompt speed (#304 by @Cass67); experimental AMD
  Instinct MI100 support (#245 by @nsaxploit); batched decode settings for several conversations, opt-in (#323, #324,
  #325 by @somnergy); prompt-path tools and the MMQ scratch's room counted (#284, #286, #289 by @gopinath87607); and
  `.gitignore` (#308 by @rkarp).

## v1.1.19 - 2026-10-20

DeepSeek-V4.1-Flash reads long prompts up to ~1.5x faster with the same answers, its prompts follow DeepSeek's own
format for agents and tools, and a round of community work.

- **DeepSeek: long prompts up to ~1.5x faster, same answers.** DeepSeek-V4.1-Flash's layers 20-39 see a prompt's
  earlier tokens only through what layer 20 keeps of them, so they need their full work only on the last ~2,700 tokens
  of a prompt. A long prompt now skips the rest: on one GPU, prompts of ~3,700 new tokens or more are read faster -
  the longer the prompt, the more it saves (+30% on a 32K prompt on one GPU, +43-54% on 8-16K prompts on a Strix
  Halo) - with the same answers. `MAYA_DS4_PROMPT_SKIP=2` goes further, as
  DeepSeek's own serving does (the last 128 tokens only; the answers shift a little); `0` turns it off. Learned from
  DeepSeek's DeepInfer.
- **DeepSeek: prompts in DeepSeek's reference format** (#300 by @Gazelle221B, fixes #299). Conversations are rendered
  with DeepSeek's own encoder: later system messages, message-local tools, parallel tool results and their call ids
  are kept, so agent sessions see what they sent.
- **DeepSeek: the engine ends at QUIT** (#306 by @loktar00), so stopping or swapping models no longer waits out a
  timeout; profiling (`DS4_PROF`) on several GPUs no longer disturbs inference (#307 by @cosmicnag).
- **EXL3: exllamav3 1.6's half-integer bitrates** (K 1.5 / 2.5 / 3.5) for self-calibrated community quants, every
  decoder bit for bit exllamav3's (#265 by @sociolog).
- **GLM:** the recurrent-state backup for drafting on a multi-GPU NextN split (#290), a warm-up prompt before READY,
  opt-in (`MAYA_GLM_WARM_PROMPT`, #285), and a docs fix (#287), all by @gopinath87607; the gfx1100 hipBLASLt table for
  ROCm 10 - faster prompts on RX 7900 cards with ROCm 10 (#292 by @Cass67).
- **README:** the community's speed reports since v1.1.12 in the speed table.

## v1.1.18 - 2026-10-20

DeepSeek-V4.1-Flash-1017 adapts to each PC (faster long prompts on one GPU, decode that uses the GPU's PCIe link when
it pays, a faster first answer), GLM-5.3-Flash on the Tesla P100, the Responses API, and a round of fixes - among them
the slower decode on Windows laptops with an AMD Strix Halo since v1.1.17.

- **Windows + AMD Strix Halo: decode back to its speed.** Since v1.1.17 the engines keep an integrated GPU's experts
  within what Windows can commit (RAM + page file), but they counted only what the page file holds now. Windows grows
  a page file it manages (its default) as more is committed, so on a laptop giving its GPU 96 GB, most experts stayed
  off the GPU (decode 17-22 -> 10-15 tokens/s, reported by a user). Both engines now count what the page file may still
  grow by.
- **DeepSeek: long prompts on one GPU borrow the experts' VRAM.** While a prompt runs, its buffers take room from the
  experts' slots, and the experts go back after it, so the decode keeps more experts in VRAM than v1.1.17 did. Prompt
  chunks grow to 16K or 32K tokens where the room allows, a short prompt's reads stay in the page cache for the answer
  after it, and after a long prompt the experts its last rows used are read ahead while the first tokens decode. On one
  GPU by default; several GPUs work as in v1.1.17.
- **DeepSeek: the PCIe lane.** Of a decoded token's experts that VRAM doesn't hold, some are streamed to the GPU and
  computed there while the CPU computes the rest, split by this PC's measured costs. Decode checks that streaming pays
  and turns it off where the CPU alone is faster (`MAYA_DS4_STREAM=0`: off). A low-bit expert now gives the same sums
  on the CPU and the GPU, so Maya-S's answers depend much less on where its experts are placed.
- **DeepSeek: tuned to the PC at start.** The CPU lane's way of running (cores, performance cores, one socket) is
  measured at load, a core's second thread stays with the readers unless asked for (`MAYA_DS4_CPU_LANE`), AMD desktop
  GPUs keep a VRAM reserve, and a new install starts from a shipped expert profile, so its first answers are faster.
- **DeepSeek: repetition, frequency and presence penalties**, drafting included, and `repeat_last_n` /
  `penalty_last_n` as in llama.cpp (0 = off, -1 = the whole context).
- **DeepSeek: repeatable answers with `--no-expert-cache`**: a request's answer no longer depends on what the process
  answered before. `MAYA_DS4_DISK_SKIP_AUTO=1` (experimental, with `MAYA_DS4_DISK_SKIP_W`) skips light experts only
  while the model is cold.
- **GLM on the Tesla P100** (#261 by @ruibeikaa). The engine builds for compute capability 6.0, and four GP100 decode
  kernels: Maya-M on four GP100 dies 21.0 -> 28.3 tokens/s, the same answers. Other cards run exactly as before.
- **The Responses API** (#217 by @Micro-ATP). `POST /v1/responses` with stored conversations, background jobs and
  structured output, each API key seeing only its own records (`docs/RESPONSES.md`).
- **GLM: prompts on two GPUs without NVLink, opt-in** (#270 by @sociolog, `MAYA_GLM_PREFILL_CALC=1`): the waiting GPU
  computes a share of the working one's experts over its own PCIe link (EXL3 experts; +25-48% prompt speed on an
  RTX 3090 + 3060).
- **Fixes:** `--calibrate` keeps the config's own CPU-lane settings unless it measures something clearly faster (#277,
  reported by @klvnblst); MSVC builds (#278, reported by @suprekt) and the Windows test build (#296, reported by
  @jerem91150); the setup finds ROCm installed from Fedora's own packages (#301, reported by @paxsali); the Monitor's
  and the CLI dashboard's live tokens/s no longer jump around with drafting (reported on X by @gabu3d_pl); stopping
  `maya.py` in any way stops the server and the engine too.
- **Smaller changes:** `--spec-follow` decodes a given continuation, for fair speed A/Bs (#266 by @sociolog);
  `--check` names the DeepSeek quant it checks (#294 by @boxwrench); the README shows each model's Hugging Face
  downloads.

## v1.1.17 - 2026-10-20

DeepSeek-V4.1-Flash-1017's prompts many times faster with Maya's quant, all of its files from Maya's repo, and for
GLM-5.3-Flash the repetition penalties, faster long prompts on Volta and a round of community work.

- **DeepSeek: prompts in chunks with Maya's quant** (#279 by @waxinz). The engine now gives Maya's quant 8192-token
  prompt chunks by itself. Before, the setup's tensor parallel fell back to one GPU per layer group (the experts'
  blocks don't split), which also turned the chunks off, so every prompt ran in windows of 16 tokens. On a 7x RTX 3090
  rig with Maya-S, a 32K-token prompt went from 99 to 1010 tokens/s. A warning at start says when chunks are off and
  why. The choice between the chunks and the windows for a prompt now follows what each actually took.
- **DeepSeek: Maya-S as one set of files from Maya's repo.** The model and its Engram tables in one GGUF split of 6
  files, 339.5 GB (was 381 GB): the Engram tables in Q6_K, made from DeepSeek's released ones, at no measurable cost in
  quality. Nothing comes from unsloth's repo any more. An install of v1.1.16 keeps its files and works as it is, and so
  does unsloth's GGUF in its earlier 10 files.
- **DeepSeek: long prompts read each expert once.** On one GPU, a prompt of several chunks takes each layer through all
  its chunks before the next layer, and keeps what that layer read from the files in RAM for its later chunks: a
  16K-token prompt reads 264 GB from the files instead of 736 GB.
- **DeepSeek: the 3.5-bit EXL3 quant, tensor parallel over 4 / 8 GPUs, cache swaps on threads** (#276 by
  @needmorevram). `--ds4-quant exl3-3.5` (LibertAIDAI's, 258 GB; RTX 30 / A100 or newer), the tensor parallel groups
  up to 8 GPUs, and the expert cache's swaps prepared on threads of their own (`DS4_CACHE_THREADS`, 1 by default).
- **DeepSeek: skipping light experts, opt-in.** `MAYA_DS4_DISK_SKIP_W` / `_FROM` leave out a routed expert that is
  not in RAM and carries little of the route's weight - faster on PCs whose RAM can't hold the experts, but it changes
  the answers, so it is off by default (experimental).
- **GLM: repetition, frequency and presence penalties** (#273, reported by @eliaskg). `repeat_penalty` /
  `repetition_penalty`, `frequency_penalty` and `presence_penalty` now apply on every GLM decode path, drafting
  included, and with `temperature` 0 too; requests without them give the same tokens as before.
- **GLM: long prompts faster on Volta** (#254, #233, #215, #199 by @merbanan). The heavily routed prompt experts as FP16
  cuBLAS GEMMs (a 27K prompt 41.3 -> 33.4 s), the DSA indexer's scores on the tensor cores, the shared expert in
  sub-batches, the KDA recurrence over 4 blocks a head.
- **GLM: short turns faster** (#232 and #253 by @merbanan). Prompts from 8 tokens take the batched path on one GPU
  (was 32), and the snapshot is kept as a checkpoint when the next turn starts right after it, so an edit of a short
  reply doesn't read the conversation again.
- **GLM: opt-ins** - CPU-expert deferral and routing affinity (#252 by @merbanan; +21-26% decode on one V100, changes
  the answers), conversation slots parked in RAM (#236 by @handmade0octopus), Volta grouped-WMMA prompt experts
  (#262 by @chenyb999-zhcn, `MAYA_PF_WMMA`), the DFlash verify window on one NUMA node (#197 by @merbanan).
- **Fixes:** the Monitor's NVML calls run in a reader process of their own, so a crashing call no longer ends the
  server (#136, reported by @cosmicnag); DFlash2's BF16 drafter no longer faults at its first draft (#173, reported by
  @waxinz); Windows builds work with a quoted `Path` entry such as `"C:\Program Files (x86)\..."` (#251, reported by
  @rizh42); GLM on a Windows APU keeps its expert pool within Windows' commit, as DeepSeek's engine does.
- **Smaller changes:** the server unloads the model after an idle time, opt-in (#250 by @cryptedy); AMD GPU readings
  from the amdgpu driver on Linux (#269 by @eugenrepp); Visual Studio Build Tools 2026 when the CUDA release supports
  it (#249 by @rkarp); more than 2 GPUs with HIP (#183 by @izabera); the HIP build only for the chosen cards' archs
  (#255 by @andrewprock); EXL3 tests against exllamav3 itself (#264 by @sociolog).

## v1.1.16 - 2026-10-19

DeepSeek-V4.1-Flash-1017 on Maya: Project Maya's own quant of the 748B model, on NVIDIA and AMD, Linux and Windows,
with any amount of memory.

- **DeepSeek-V4.1-Flash-1017.** The setup now asks which model to run: GLM-5.3-Flash as before, or DeepSeek's 748B
  model on an engine of its own (`maya-ds4`): its sliding-window and compressed sparse attention with the two-level
  indexer, hyper-connections, the Engram n-gram tables, the DSpark drafter and the vision tower.
- **Maya-S, Project Maya's own quant of it** (the default, `--ds4-quant maya-s`): the routed experts in 2-3 bits with
  error-feedback rounding, the attention, shared experts and dense weights in 8-bit - 178 GB, plus DeepSeek's Engram
  tables (203 GB, read a few rows a token from the SSD). It picks the same next token as the original model 92.6% of
  the time. [On Hugging Face](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF).
- **Or unsloth's GGUFs** (`--ds4-quant gguf-q8` / `gguf-q4`: DeepSeek's own formats, 508 / 501 GB), **or LibertAIDAI's
  EXL3 quant** at 2.9 bits (`--ds4-quant exl3`; RTX 30 / A100 or newer; its basic path: #271 by @needmorevram).
- **Big models, little memory:** the most-used experts go to the GPUs, the others are read in place from the model's
  files - from RAM where they fit, from the SSD otherwise. Keep the files on an NVMe SSD. Runs from NVIDIA Volta
  (V100) on and on AMD (RX 7900, Radeon AI PRO R9700 / RX 9070, Strix Halo / Gorgon Halo).
- **The DSpark drafter:** the setup fetches the model's drafter (8 GB, from Maya's repo: DeepSeek's FP4 experts, its
  dense weights in 8-bit) and a speed calibration keeps it only on PCs where drafting makes answers faster.
- **Pictures:** with the GGUFs the setup fetches DeepSeek's vision tower (1 GB of its checkpoint); it runs on the
  first GPU in about 320 MB, on NVIDIA and AMD.
- **Several GPUs:** the layers are split across them; pairs of equal GPUs also split each layer where the files'
  formats allow.
- **Fast prompts:** a prompt streams only the experts it picks, read from the SSD side by side, and short prompts take
  whichever path is faster on the PC.
- **The attention caches as DeepSeek stores them:** the compressed cache and the index keys in FP4, the sliding window
  in FP8 - 3.5x smaller, the same answers, faster prompts, and more experts fit in VRAM at long contexts.
- **A faster CPU lane:** the experts the CPU computes use 8-bit integer dot products (AVX2, AVX-VNNI, AVX-512), each
  CPU picking its fastest; the results are the same on every one.
- **Windows on a Strix Halo / Gorgon Halo:** Windows counts the GPU's share of the memory against its page file. The
  setup asks for a page file big enough to keep every expert on the GPU and says the size; without it the engine keeps
  fewer experts there and never starves other programs (docs/AMD_MAYA.md).
- **The dashboard and the Chat per model:** with DeepSeek, the Monitor shows its own numbers (experts on the GPU and
  the CPU, SSD reads, the cache's moves, the n-gram memory), the Chat's thinking levels are DeepSeek's (Off, Low,
  High, Max) with its recommended settings, and each model keeps its own saved settings.
- **Model downloads that keep going:** four files at a time, each resumed where it stopped, and run again on its own
  when the connection drops or stalls.
- **GLM-5.3-Flash:** the expert usage record is saved on Windows again (it stopped updating after the first save
  there).
- **Name scope adjustments:** the programs and settings follow Maya's name; existing installs and settings keep
  working and are carried over at their next start.

## v1.1.15 - 2026-10-16

Faster EXL3 drafting across many GPUs, faster long prompts on V100s, a faster CPU lane on Zen 5, and EXL3 on AMD
(experimental).

- **EXL3 with DFlash2 on many GPUs, faster** (#225 by @needmorevram). Pipelined verify rounds, decode's attention on
  the tensor cores (RTX 30 series and newer) and a shorter drafter chain. On an RTX 3090 + 8x RTX 5060 Ti with
  EXL3-4.05bpw and DFlash2: decode 71 -> 81 tokens/s greedy, 69 -> 79 sampled, 46 -> 59 on 32K-token documents - the
  same tokens with drafts as without. Every part has a setting to turn it off (docs/SETTINGS.md).
- **Long prompts faster on Tesla V100 and RTX 20** (#196 by @merbanan). Their prompt attention runs in two passes with
  32 heads a block: on one V100, a 27K-token prompt's attention went from 22.5 to 11.8 s and the whole prompt from 78.4
  to 67.9 s. `STRATA_GLM_PREFILL_ATTN=tc` keeps the previous kernel.
- **A faster CPU lane on CPUs with AVX-512 VBMI** (#227 by @cryptedy). Where the CPU computes Maya-S / Maya-S24's
  experts, CPUs with AVX-512 VBMI (Zen 4, Zen 5, Xeons from Ice Lake on) use new rows that give exactly the same
  results: decode +6-8% on a Zen 5. Other CPUs are unchanged.
- **EXL3 on AMD GPUs, experimental** (#186 by @izabera). The setup offers turboderp's EXL3 quants with AMD GPUs too;
  the EXL3 kernels pass their tests on an RX 7900 XTX and a Radeon 8065S. Their speed on AMD is not tuned yet.
- **DFlash2 on a V100 with little free VRAM** (#195 by @merbanan). The drafting windows failed with "out of memory"
  once the expert pool had taken the VRAM down to a few hundred MB; they run now.
- **Skipping light experts, opt-in** (#228 by @cryptedy). `STRATA_GLM_MISS_SKIP_W` / `_FROM` leave out a routed expert
  that is not in VRAM and carries little of the route's weight - faster on RAM-bound PCs, but it changes the answers,
  so it is off by default.
- **Smaller changes:** the setup picks AMD on a first run on a PC with only supported AMD GPUs (#190 by @thomas9120);
  the image encoder skips its warm-up when it runs on the CPU (#184 by @izabera); docs/SETTINGS.md explains how to get
  the same answers after a restart with the CPU lane on (#224 by @hiroki-abe-58).

NVIDIA GPUs give v1.1.14's tokens with `STRATA_GLM_PREFILL_ATTN=tc`, `STRATA_GLM_DSA_ALL=0` and `STRATA_GLM_MLA_MMA=0`.
As shipped, three faster paths add the same numbers up in another order, so an answer can differ from v1.1.14's in
places: prompts on V100 and RTX 20 (#196), decode on RTX 30 and newer (#225), and conversations under 2048 tokens on
any GPU (#225; `STRATA_GLM_DSA_ALL=0` on AMD too). Otherwise AMD GPUs give v1.1.14's tokens.

## v1.1.14 - 2026-10-16

NVIDIA Pascal cards as experimental, and unsloth's Q6_K_XL / Q8_0 GGUFs of GLM-5.3-Flash.

- **NVIDIA Pascal, experimental** (#214 by @Jw88888, #212). The engine builds for compute capability 6.x - Tesla P40
  / P100, GTX 10 - and the setup accepts these cards, with a note that Maya has not been validated on them yet. On
  Pascal the engine caches global loads in L1 (`-Xptxas -dlcm=ca`), which its decode needs there: two Tesla P40s
  decode Maya-S24 at 28 tokens/s, with the same answers. Like the V100, Pascal needs CUDA 12.x.
- **unsloth's Q6_K_XL and Q8_0 GGUFs** (#216 by @Xar1c). unsloth's UD-Q6_K_XL and Q8_0 quants of GLM-5.3-Flash keep
  some layers' routed experts at Q8_0, and the engine stopped at start with `unresolved weights`. They run now.

NVIDIA GPUs of compute capability 7.0 and newer give v1.1.13's tokens.

## v1.1.13 - 2026-10-16

Faster decode where experts are fetched, a fix for long prompts on a Windows Strix Halo, a new chat with the same system
prompt reusing it, two kinds of AMD GPU together, AMD RDNA 2 builds and the current GLM-5.3-Flash chat template.

- **The expert spares keep what you used last** (#210 by @saatvik-viniak). With one conversation, when the GPU makes
  room for a fetched expert it now evicts the one used least recently, instead of the least used by the aged counts -
  those keep experts that were busy earlier in the chat. On 3x Tesla V100 16 GB with Maya-S at 128K: decode 24.8 ->
  26.5 tokens/s. With several conversations at once (`--parallel`) the old rule stays: there the recency let the latest
  conversation's experts push out what all of them use. `STRATA_GLM_VRAM_EVICT=lru` / `least` chooses either.
- **Long prompts on a Windows Strix Halo with a smaller GPU share** (#206). Under Windows, HIP counts a Ryzen AI Max's
  GPU memory as its dedicated share plus ~12 GB of shared system memory, and since v1.1.10 the expert pool could fill
  past the dedicated share into the shared part, which Windows pages - on a 96 GB share, 8K-token prompts were read at
  62 tokens/s instead of v1.1.9's 159. The pool now stays within the dedicated memory Windows reports for the GPU, and
  the engine's log says so at start. A share the model fits in (160 GB on a Radeon 8065S) is unchanged.
- **A new chat with the same system prompt reuses it** (#179). With the conversation slots on (the default), the end of
  a long system prompt is also set aside on disk, so another chat that starts with it - even after an unrelated
  conversation in between - reads only its own part instead of the whole system prompt again.
- **Two AMD GPUs of different kinds, and an experimental expert helper** (#201 by @zhedang). The setup accepts a
  discrete AMD GPU together with a Ryzen AI Max APU (the discrete one first). `STRATA_GLM_EXPERT_HELPER=1` makes the
  second GPU a helper that holds a share of the experts and computes them, instead of splitting the layers - see
  [the AMD guide](docs/AMD_MAYA.md#experimental-expert-helper).
- **Faster prompts on Strix Halo with ROCm 10** (#203 by @boxwrench). A tuning table for hipBLASLt 100500 (TheRock /
  ROCm 10): on a Radeon 8060S under Linux, prefill 204 -> 341 tokens/s at 2K tokens, 217 -> 373 at 8K.
- **AMD RDNA 2 builds** (#205). v1.1.12's experimental RX 6800 / 6900 and Radeon PRO V620 / W6800 (`gfx1030`) support
  now compiles: AMD's rocWMMA library, which knows only newer GPUs, is left out there.
- **The current GLM-5.3-Flash chat template.** zai-org updated it on 15 October: tool results are matched to their
  calls far faster. The server now renders with it instead of the older copy inside the model files - the same prompts
  (288 test conversations, byte for byte), and a chat with many tool calls is prepared up to ~15x faster. Nothing is
  downloaded again.

NVIDIA GPUs give v1.1.12's tokens with `STRATA_GLM_VRAM_EVICT=least` and with several conversations at once.
With one, the new rule keeps other experts in VRAM, and where the CPU computes the rest an answer can differ
from v1.1.12's in places.

## v1.1.12 - 2026-10-15

EXL3 on one GPU with the CPU's help, batched answers across a layer split (opt-in), the VRAM tier following the
conversation while DFlash2 drafts, and AMD RDNA 2 cards as experimental.

- **EXL3 on one GPU: the CPU takes more of the experts, faster** (#188 by @needmorevram). On one GPU most of an EXL3
  model's experts run on the CPU. The CPU now reads each expert in memory order (split-K pieces) and runs a route's
  experts as one batch of jobs, and CPUs without AVX-512 (Intel desktop chips, Zen 2 and 3) get an AVX2 tier of their
  own. Prompts give their least-used experts to the CPU too, as GGUF prompts already did. On an RTX 3090 alone:
  EXL3-3.05bpw decode 14.3-16.8 -> 20.9-22.1 tokens/s, 22.4 -> 29.2 with DFlash2; EXL3-4.05bpw 14.4-15.1 -> 18.9-19.6;
  an 8K prompt 384-396 -> 422-489 tokens/s. The answers are the same tokens as before.
- **Batched answers across a layer split, opt-in** (#204 by @zetlaw). With `STRATA_GLM_SPLIT_ROWS=k` (1-8) and several
  requests at once, each GPU of a split takes up to k requests in one step, reading the shared weights once for all of
  them. On four RTX 4000 Ada GPUs with Maya-M and eight requests, `k=2` gave 94.5 tokens/s in all against 74.4 (+27%);
  larger groups were slower there, so it stays off by default. See
  [several requests at once](docs/SETTINGS.md#several-requests-at-once).
- **The VRAM tier keeps following the conversation while DFlash2 drafts** (#198 by @merbanan). With the drafter's
  verify window on two CPU lanes, the background swaps that move the experts you use into VRAM had stopped. They run
  again: on a V100 with a Ryzen 9 7950X, the share of experts found in VRAM went from 49-62% to 54-67%.
- **AMD RDNA 2, experimental** (#205). The setup accepts the RX 6800 / 6900 series and the Radeon PRO V620 / W6800
  (`gfx1030`), and compiles for them only when one is chosen. Maya has not been validated on such a card yet: please
  tell us how it goes in an issue.

NVIDIA GPUs give v1.1.11's tokens.

## v1.1.11 - 2026-10-15

What fills each GPU, in the Monitor, and the expert pool's size as a setting in the config.

- **The Monitor shows what fills each GPU** (#191 by @needmorevram). The GPUs table becomes a card with a bar for each
  GPU: the model's weights, the KV cache, the activations, a drafter and its verify window, the expert pool, CUDA and
  the rest, other programs and the free memory, with that GPU's load, power, temperature and PCIe link under its bar.
  Pointing at a part picks it out in every bar; a click opens a GPU's row with a sentence for each part, and the advice
  names the GPU (other programs holding memory that a restart would give to the expert pool, say). On two Tesla V100s
  the parts add up to what the NVIDIA driver reports for each card; on AMD, where the driver does not list the memory a
  process holds, the card shows the engine's own measurement at its start.
- **The expert pool's size in the config** (#192 by @needmorevram). `--expert-cache auto`, the default the setup now
  writes, sizes the pool from the free VRAM less a reserve as before, and then checks that budget once it is written:
  under Windows the free figure read before an allocation can run about a gigabyte high, and a card filled past it
  pages GPU memory to system RAM, where decode runs several times slower. Short of the reserve, the pool gives back the
  difference. `--expert-cache N` caps the first GPU's pool at N experts; `--vram-reserve-mib N` (and
  `--vram-reserve-later-mib N` for a split's later GPUs) sets the reserve. At start the log says how much VRAM each GPU
  has free with everything loaded, and warns when it is low. The check is left out on the Ryzen AI Max APUs and where
  the free VRAM is far beyond what the pool can take.

NVIDIA GPUs give v1.1.10's tokens, and the Ryzen AI Max APUs keep v1.1.10's speed.

## v1.1.10 - 2026-10-14

The Strix Halo and Gorgon Halo release: faster answers and faster prompts on the Ryzen AI Max APUs, a faster cold start
from a hard disk, and prompts through both links of an NVLink pair.

- **Strix Halo and Gorgon Halo: faster answers.** On the Ryzen AI Max APUs (Radeon 8050S / 8060S / 8065S, `gfx115x`),
  answers come faster with the same text. On a Gorgon Halo (Radeon 8065S, Ryzen AI Max+ PRO 495 with 192 GB, 160 GB of
  it for the GPU, which holds all of Maya-S; Windows 11), 256-token answers to short prompts run at 28.4-29.6 tokens/s
  instead of 19.7, and at 23.2-23.5 instead of 18.4-18.5 after 3K- and 8K-token prompts; longer answers (about 600
  tokens) hold 26.3 and 23.4. It is on by default on these APUs only; every other GPU decodes as in v1.1.9. A 128 GB
  Strix Halo, whose GPU holds less of the model, is not measured yet. `STRATA_GLM_MTP_DECODE=0` turns it off, `1` tries
  it on one GPU elsewhere (usually slower where experts stream from RAM); it stays off with `--parallel` or a DFlash2
  drafter. Thanks to @boxwrench for testing on a Strix Halo.
- **Every expert stays in GPU memory where it fits** (#101). Where the GPU's budget holds every expert plus the room a
  prompt borrows (a 192 GB Gorgon Halo under Windows), the start loads all of them, and a long prompt no longer moves
  experts out to read them back from the SSD: answers after an 8K-token prompt +7%. On by default on AMD
  (`STRATA_GLM_COMPLETE_POOL`, `STRATA_GLM_RESIDENT_SKIP`); NVIDIA keeps its pool unless they are set to `1`.
- **Faster prompts on Strix Halo and Gorgon Halo** (#98 and #113 by @boxwrench). A prompt's routed experts run in one
  fused int8 pass, and the wave32 WMMA attention is the default on `gfx1151`: on the Radeon 8065S, 3K- and 8K-token
  prompts read at 271 and 278 tokens/s instead of 233 and 253. `STRATA_GLM_PREFILL_FUSED=0` and
  `STRATA_GLM_PREFILL_ATTN=f16q` give the old paths.
- **A faster cold start from a hard disk** (#182 by @hmartiniano). The start reads a GGUF pack's experts in the order
  they lie in its files, as it already did for EXL3, instead of the order the routes rank them, so a hard disk reads
  them in one pass instead of seeking from one to the next; how much faster depends on the disk. Which experts go to
  VRAM and RAM is unchanged.
- **Two GPUs over NVLink: prompts through both links** (#121 by @q8atnight). With `STRATA_GLM_DUAL_PREFILL=1`, in a
  prompt of one chunk the waiting GPU stages every second expert over its own PCIe link and NVLink (Maya-M on two RTX
  3090 with NVLink: 1K- and 4K-token prompts +28% and +24%). The start checks that peer copies arrive intact and keeps
  it off on a machine whose GPUs report peer access but deliver wrong bytes.

## v1.1.9 - 2026-10-14

EXL3 decodes on the tensor cores of RTX 30 and newer, EXL3 prompts are faster, and turboderp's 4.05-bit EXL3 quant is
in the setup.

- **EXL3 decode on the tensor cores** (#180 by @needmorevram). On RTX 30 and newer each 16 x 16 tile of an EXL3
  weight is decoded straight into a tensor-core product, up to 8 tokens at once: the expert kernels run about 1.8x as
  fast on an RTX 3090 and an RTX 5060 Ti, and decode is 14-30% faster on an RTX 3090 + eight RTX 5060 Ti
  (EXL3-4.05bpw, with the MTP block and with DFlash2). The answers are not bit for bit v1.1.8's there: the sums run in
  the tensor cores' order. NVIDIA GPUs before RTX 30 (V100, T4, RTX 20) keep v1.1.8's decode kernels, which are faster
  there - the same speed and output as v1.1.8. `STRATA_GLM_EXL3_DECODE=legacy` or `new` picks one on any GPU.
- **EXL3 prompts rotate the rows, not the weights** (#180). An expert that goes through cuBLAS has its rows of tokens
  rotated instead of its whole weight, so the weight is only decoded: an 8K prompt +6% on the nine GPUs above, +3% on
  a V100. `STRATA_GLM_EXL3_ROT=0` gives the old path.
- **EXL3-4.05bpw in the setup** (#180). turboderp's quant at 4.05 bits per weight (`--model EXL3-4.05bpw`, 165.2 GB
  with the MTP block): 4-bit routed experts and mostly 6-bit dense weights. Experimental and NVIDIA only, like the
  3.05-bit one; every file is checked against its sha256.
- **The layer split for EXL3 packs** (#180). `--layer-split auto` assumes flatter routes for an EXL3 pack (its experts
  are bigger, so a card holds fewer of a layer's): over an RTX 3090 and eight RTX 5060 Ti with DFlash2, the 3090 takes
  9 layers instead of 7 and decode is 24-27% faster. GGUF packs split as before.

## v1.1.8 - 2026-10-14

Contributors' fixes and additions: speculative sampling on Turing cards, AMD's tuning table for the installed library,
prompt-reading progress on the stream, and tool calls with templates that open thinking only when asked.

- **Speculative sampling on Turing cards** (#161 by @sociolog). With `STRATA_GLM_SPEC_SAMPLE=1`, its draft kernel
  needed more registers than a Turing card (RTX 20, T4) has for a block of 1024 threads, and the launch failed wherever
  the MTP block sat on such a card. The kernel is now bounded to fit; other cards run it as before.
- **AMD: the tuning table for the installed hipBLASLt** (#162 by @Tsury, #158). The setup passes every prompt tuning
  table made for the card's architecture, and the engine takes the one made for the installed hipBLASLt version.
  Before, it passed only the newest, and a PC with another library version fell back to plain hipBLAS. A Strix Halo
  (gfx1151) table for hipBLASLt 100401 is added: on @Tsury's Linux PC with that library, a tool-calling session's
  prompts took 29 s instead of 52 s.
- **Prompt progress on the stream** (#163 by @eliaskg). A streamed chat request with `"return_progress": true` gets
  `prompt_progress` chunks (`total`, `cache`, `processed`, `time_ms`) while a long prompt is read, so a client can draw
  a progress bar. Nothing changes unless a request asks; non-streamed requests and the Anthropic API are as before.
- **Tool calls with templates that open thinking only when asked** (#148 by @beverm2391). With Max thinking, a model
  whose chat template opens `<think>` only when `enable_thinking` is true returned its tool calls inside the reasoning
  text. The template now gets the thinking default the reply parser assumes. Maya's GLM template renders as before.
- **Docs:** the CPU image encoder with the AMD engine on Linux, set up by hand (#159 by @Tsury); what to install when
  the CUDA profiler or NVTX headers are missing (#160 by @Tsury).

## v1.1.7 - 2026-10-13

Faster prompts with the INT8 cache, Windows fixes for speed in the background and for the RAM tier, and a guard
against model files that change after setup.

- **Windows: full speed with Maya's window in the background.** The engine opts out of Windows' power throttling
  (EcoQoS) itself, which moved its CPU lane onto a hybrid Intel CPU's efficiency cores whenever every Maya window was
  in the background - decode dropped to a fraction of its focused speed (#114, thanks to @githug2024 for testing
  `powercfg`).
- **Windows: the RAM tier fills the pinning limit.** Where Windows refuses to pin a planned tier, the engine now
  measures how much still pins and sizes the tier to it, instead of stepping down 3% at a time - those steps left a
  128 GB PC's tier 2.5 GB under its limit, and the SSD served those experts (#129, measured by @anbow1). With several
  expert sizes each takes its planned share. The log's "RAM tier sits on node X of N seen" line now appears only on
  PCs with two NUMA nodes or more, where it means something (#114, #129, #147).
- **A guard against model files that change after setup** (#155, traced by @zhanghuqqqq). Before the setup builds a pack from a Maya model's
  files, it checks them against their published sha256 - files it downloaded were always checked, files already in the
  folder now are too, once each. The pack records the files it was built from, and a start refuses it if they changed
  afterwards (`./maya.sh --setup --repack` builds it again): a pack built while a download manager was still filling
  files it had created at full size answered garbage.
- **Prompts with the INT8 cache** (`--kv int8`). The prompt attention converts the cache's INT8 records to FP16 for
  less (a byte permute and FP16 arithmetic instead of int-to-float conversions), with the same bits as before - checked
  for every code and every scale on NVIDIA and AMD. On two V100s the attention's extra time over FP16 went from +18% to
  +11%, and INT8 prompts are now within about 2% of FP16's (8K-32K).

## v1.1.6 - 2026-10-13

Long contexts with the attention's cache in RAM, EXL3 with the DFlash2 drafter up to twice as fast, and faster experts
on the CPU and in prompts.

- **KV streaming for long contexts** (#86 by @needmorevram). Each attention layer's cache can live in pinned RAM with a
  window of it in VRAM (`--kv-streaming on`, `--kv-resident N`, 32,768 positions by default), so the VRAM it frees
  holds experts. It pays off where the cache is large beside the cards: at 512K on an RTX 3090, 1,176 expert slots
  instead of 714, prompts 4-9x faster and decode +5%; 1M context starts on one 3090; four conversations at 128K on two
  GPUs (`--parallel 4`) decode 37% faster together. New setups turn it on; an existing config gets it from
  `./maya.sh --setup` (Windows: `START-MAYA.bat --setup`). Decoding gives the same tokens as without it.
- **EXL3 with the DFlash2 drafter decodes each weight once per window** (#164 by @needmorevram). A verify window
  decoded every EXL3 weight once for each of its tokens; now once for all of them, with the same bits. On an RTX 3090 +
  5060 Ti, DFlash2 with EXL3 decodes about twice as fast and is now 15-29% ahead of the MTP block (which itself gains
  4-7%); on one RTX 3090 it is 13-30% faster than plain decode in chats.
- **Faster CPU experts for IQ3 quants** (#166 by @needmorevram). The CPU lane's one-token IQ3_S / IQ3_XXS rows - all
  of Maya-L's gate/up weights - decode 10-13% faster on a few cores, bit-identical to before (checked against ggml's
  own dot at first use; `STRATA_GLM_CPU_1T=0` turns it off).
- **Prompts: the experts' SwiGLU inside the MMQ product** (#166). On RTX 20 and newer, the prompt path's gate/up
  product writes the SwiGLU directly instead of handing a buffer twice its size to a separate kernel: that step -17% on
  an RTX 5060 Ti, -3.4% on an RTX 3090, the same values (`STRATA_GLM_MMQ_GLU=0` turns it off). It is applied to the
  pinned ggml when the engine is built; without git (a source zip) the engine builds as before.
- **Docs:** pages inherited from the code Maya grew out of, about other models, are gone; the README has five more
  machines measured by users.

## v1.1.5 - 2026-10-13

Conversations that share their start read only what is new, safer serving for agents, faster CPU experts, and opt-in
faster sampled answers on two GPUs.

- **Conversation checkpoints** (#146 by @needmorevram). A prompt that shares its start with an earlier one - the same
  system prompt and tools in another chat, or a chat whose last message was edited - now reads only what is new. The
  conversation's state is kept in RAM (about 150 MB each, four by default) at the end of the system prompt, at the
  start of the last turn and every 16K fresh tokens (`STRATA_GLM_CKPTS`, `STRATA_GLM_CKPT_EVERY`).
- **Special tags in messages stay text** (#146). A user quoting `</think>`, a file an agent reads that holds
  `<|user|>`, or a tool result printing `</tool_response>` no longer hands the model a real end of thinking, a new turn
  or the end of the result. A tool set sent in another order keeps the order it was first seen in, so the conversation
  is not read again from the system prompt.
- **Request API** (#146): OpenAI's `logit_bias` (-100 bans a token); sampling fields sent as numeric strings are read,
  and one that can't be read is a 400 naming the field; llama.cpp's `repeat_penalty` / `repeat_last_n`;
  `GET /metrics/prometheus` with llama-server's metric names and Maya's own.
- **Recovery and tuning** (#146): a conversation whose state turns non-finite is dropped and the request read again
  from the start; the CPU lane's split is timed again during decode (`STRATA_GLM_CPU_RETIME`), so a start that timed
  the CPU at a busy moment no longer keeps a skewed split; `STRATA_GLM_TRUNK_KEEP` applies in the DFlash2 windows too.
- **CPU experts shared by several tokens are decoded once** (#154 by @needmorevram). A prompt's CPU experts and a
  DFlash2 window's CPU pass read each weight row once for all the tokens that share it instead of once per token, with
  results bit-identical to before (checked against ggml's own dot at first use; `STRATA_GLM_CPU_MT=0` turns it off).
  Where the CPU computes a large share of the experts: decode +3.5-4.5% and prompts up to +15% on an RTX 3090 + RTX
  5060 Ti with 2x Xeon. For prompts with images, the MTP block's cache now reads the image's rows, as the model does.
- **Speculative sampling and cancelled wrong drafts for the two-GPU MTP decode** (#145 by @sociolog; opt-in:
  `STRATA_GLM_SPEC_SAMPLE=1`, `STRATA_GLM_SPEC_CANCEL=1`). Sampled answers keep exactly the same distribution of
  tokens and decode faster: +5% on an RTX 3090 + 3060.

## v1.1.4 - 2026-10-12

The EXL3 quant works with the DFlash2 drafter, and on Windows + AMD a conversation taken back from a slot answers its
own question again.

- **EXL3 with the DFlash2 drafter** (#141 by @needmorevram). The drafter's verify window read each token's embedding
  at the wrong row size for EXL3's BF16 table, so the answers turned to noise (#129, #140, #142), and on one and two
  GPUs the window had no kernels for EXL3's experts. Both are fixed. A prompt asked again no longer drafts from the
  previous answer, with every model. On two GPUs EXL3 decodes faster with the MTP block for now, and the speed
  calibration keeps it there.
- **Windows + AMD: a conversation taken back from a slot answered the other conversation's question, then looped**
  (#133). A new conversation's state was zeroed on the GPU's default queue, which nothing made the engine's own queues
  wait for, and Windows' HIP runtime holds queued work until the program waits on the GPU: the next conversation
  started from the previous one's state. The state is now zeroed on the engine's compute queue and waited for.

## v1.1.3 - 2026-10-12

DFlash2 kept only where it is faster (a speed calibration on your PC), an expert profile that fills VRAM well from
the first answer, an opt-in skip of the experts that would come from the SSD, and the EXL3 quant back in the Windows
setup.

- **The speed calibration** (DFlash2). DFlash2 makes some PCs faster and others slower: it depends on how much of the
  model fits in the GPUs' memory, and on the CPU and the RAM. When the setup drafts with DFlash2 - and once, at the
  first start after this update, for a config that already does - Maya measures it on your PC against the MTP block
  (one GPU: against no drafting) and keeps the faster. It loads the model twice; each time it reads a long document,
  writes about 1,500 tokens of answers after a warm-up (sampled as the dashboard samples, the same questions both
  times) and compares the sustained speeds; DFlash2 stays only when it is more than 5% faster. 5-20 minutes, every
  step shown. `./maya.sh --speed-calibration` measures again; `--draft dflash2 --no-speed-calibration` keeps DFlash2
  without measuring.
- **An expert profile for every GLM pack** (#88 by @needmorevram). A start fills VRAM by a profile built from
  Maya-L's routing - code, math, eight languages, long documents and tool calls, with MTP drafting on - instead of
  expert order or one machine's usage file: on 9 GPUs a fresh start decodes 35.4 -> 40.7 tok/s. The draft layer keeps
  at least its card's equal share of slots. Learning across starts is opt-in (`--expert-profile-save FILE`), and the
  usage file is read only when `STRATA_GLM_USAGE` names it. An installed config gets the profile at its next start.
- **Skip the experts that would come from the SSD** (#109 by @Ajay9o9; opt-in, changes the answers).
  `STRATA_GLM_DISK_SKIP_W=0.12`: where the model does not fit in VRAM + RAM, a routed expert held by neither and with
  less than 12% of the route's weight is left out of the token instead of read from the SSD - an RTX 3090 with 60 GB
  of RAM decoded 62% faster, an RX 7900 XTX 54%. The answers move away from the full model's, more the less RAM there
  is: KL 0.12 with 60 GB of RAM (the top token the same 88% of the time), 0.19-0.23 with 24-40 GB (75-78%). Unset,
  nothing changes.
- **The experimental EXL3 quant is offered on Windows again**, as v1.1.0 released it; v1.1.1 had hidden it there
  after one crash report (#129), which we are still looking into with its reporter.
- The setup's DFlash2 choice says what it gives again - the same answers, faster - now that the speed calibration
  checks it on every PC.

## v1.1.2 - 2026-10-12

Faster sampled answers, pictures in Claude Code's tool results, and a build fix for PCs with two CUDA toolkits.

- **Sampled answers decode faster** (#92 by @0xPreDa). The sampler now picks the top_k tokens in one pass instead of
  k scans of the vocabulary, and runs the draw chain on one thread: a sample takes about 0.07 ms instead of 1.5 ms at
  top_k 20 on an RTX 4090 (11 ms at top_k 64, which `top_k` 0 also means). Sampled decode on 4x RTX 4090: +13%. The
  picks are the same, token for token - checked on NVIDIA and AMD.
- **Pictures in tool results reach the model** (#120 by @CoolJohn-lab, fixes #119). A picture inside an Anthropic
  `tool_result` - how Claude Code's Read tool returns an image - was dropped before the image encoder; now the model
  sees it.
- **A second CUDA toolkit** (#124 by @fuad00): with `--nvcc` pointing at a toolkit other than the system's, the engine
  and the image encoder now link that toolkit's runtime and cuBLAS; they took the system's before. A build that
  already linked the wrong ones needs its `build/` folder removed once.
- README: a 2x RTX 4090 row (#123 by @fuad00).

## v1.1.1 - 2026-10-12

A guard for a crash reported on v1.1.0, and clearer advice on the DFlash2 drafter.

- **The setup no longer offers the experimental EXL3 quant on Windows** (#129). There an EXL3 model stopped at its
  first prompt with an illegal memory access, after a 125 GB download. `--model EXL3-3.05bpw` still asks for it, with a
  warning, while we look into it. Linux: nothing changes. Maya's own models are not affected.
- **DFlash2: measure yours.** Where most experts come from RAM, the MTP block can stay faster than the drafter: an
  RTX 3090 + 3060 with Maya-M decoded faster without it (#127). The setup and the docs say so; `--bench` tells.

## v1.1.0 - 2026-10-12

Three big additions at once: Maya answers several requests together, drafts with a DFlash2 drafter, and runs EXL3
quants. Also: web pages on another address can call the API (opt-in), and a clearer Windows start line.

- **Several requests at once** (`--parallel N`, up to 8; #115). `./maya.sh --parallel 4` (Windows:
  `START-MAYA.bat --parallel 4`) keeps it in the config. Maya then answers up to N requests at the same time instead of
  one after another.
  - **One GPU:** a token of each request goes through the model together. The dense weights (attention projections,
    shared experts, dense layers, the output head) are read once for all of them; the attention and the routed experts
    run per request. Each request gets exactly the tokens it would get alone.
  - Real chat questions on a V100 that streams most of Maya-S's experts from RAM: x1.41 in all for two at once, x1.35
    for four. With every expert in GPU memory (a Strix Halo with Maya-S): x1.67 for two and x2.02 for four. Each
    conversation brings its own experts, so the more of the model VRAM holds, the more it gains.
  - **Two GPUs or more:** each card works on a different request, one behind the other.
  - A request alone decodes as fast as before. Each extra request keeps its own context state in VRAM, taken from the
    expert pool at the start.
- **Faster answers with a DFlash2 drafter** (#106 by @needmorevram; NVIDIA RTX 30 / A100 and newer).
  `./maya.sh --setup --draft dflash2` downloads a small drafter (0.7 GB) that drafts up to 7 tokens a round; the model
  checks them and keeps the right ones, so the answers are the same. Maya-L: +44% on nine GPUs and +12% on two against
  the MTP block, +19% on one RTX 3090. The MTP block stays the default; older cards keep it (on Tesla V100s the drafter
  was slower). The drafter's license is CC BY-NC-ND 4.0: non-commercial use only. With `--parallel` above 1 the engine
  decodes without it.
- **EXL3 quants** (#75 by @needmorevram; experimental, NVIDIA). The engine reads EXL3 quants in place from their
  safetensors, with their own kernels for decode, prompts and the CPU lane. The setup can download one at 3.05 bits
  per weight (`./maya.sh --setup --model EXL3-3.05bpw`, 125.3 GB, with the MTP block). Tested on Linux; not measured
  against the FP8 model yet.
- **Web pages on another address can call the API** (#116 by @sociolog, opt-in). `"cors_origins":
  ["http://127.0.0.1:8090"]` in the config lets a browser page served elsewhere (a local chat client, say) use `/v1/*`;
  `["*"]` lets every page in - only with an `api_key`. Settings and tools stay for Maya's own page. Without it nothing
  changes.
- **Windows: which NUMA node the RAM tier landed on** (#112 by @noahark, from #56). On a two-socket PC the RAM tier
  lands on one socket or the other from start to start, and the far one is slower. The start now says
  `glm fast: CUDA0 the RAM tier sits on node 1 of 2 seen`, so you (or a launcher) can restart when it drew the far side.
  It replaces v1.0.34's longer NUMA line.
- **Fixed:** a rare crash in the CPU lane's thread pool when one batch of work started while a straggler of the
  previous one was still finishing (#75).

## v1.0.34 - 2026-10-11

Fixes from your reports: a two-GPU Windows PC whose RAM tier came out smaller in v1.0.33, and builds on CUDA 12.0-12.2.
Also two new opt-in settings for machines that read experts from the SSD.

- **A split's RAM tiers near Windows' pinning cap** (#110, from #105). A two-GPU Windows PC pinned 35.6 GB of its
  44 GB RAM budget on v1.0.33 against 42.6 on v1.0.32, so more experts came from the SSD. The fix:
  - the GPUs pin their tiers one after another, so only the one that reaches the cap gives way;
  - a tier leaves 512 MB of room under the cap;
  - the expert tables upload through the engine's own pinned buffer, so reaching the cap no longer stops the start with
    `the warmed expert tables did not upload`.
- **Windows with two NUMA nodes or more** (#110, from #56): the engine log says which processor group and node the
  engine runs in, and where the RAM tier's pages are, to find why some starts decode slower than others.
- **Builds on CUDA 12.0-12.2** (#107 by @Ajay9o9), the version Ubuntu's `nvidia-cuda-toolkit` installs.
- **New, opt-in: `STRATA_GLM_DISK_READERS=<n>`** (#108 by @Ajay9o9). Prompts read the experts that come from the SSD
  with n threads, each expert whole, handed on as soon as it lands. On a DRAM-less NVMe, prompts read 25-50% faster; an
  NVMe with its own DRAM can lose instead, so measure yours. The answers stay the same.
- **New, opt-in, it changes the answers: `STRATA_GLM_TRUNK_KEEP` / `_MAP`** (#103 by @sociolog), for a RAM-bound split
  that would rather be faster. The model's own layers leave out their lowest-ranked experts that aren't in VRAM, as the
  MTP draft does, layer by layer with the map. On an RTX 3090 + 3060, Maya-M decoded 23% faster with the map in the
  README's row, KL 0.018 from the full model.

## v1.0.33 - 2026-10-11

Several conversations at once on a layer split, a short request no longer waits for a long answer, `--calibrate` also
tunes the disk reads, and fixes from your reports: a start that failed on Windows, a speed that changed between
restarts, and ZFS.

- **Several conversations at once on a layer split** (#94 by @0xPreDa): with `STRATA_GLM_SEQS=<n>` on two GPUs or more,
  n conversations decode together, each card of the split working on a different one instead of waiting for the
  others. On 4x RTX 4090, four conversations at once give 225 tok/s in total. It's off by default; one GPU gains
  nothing from it. With it on, every conversation writes the same tokens as it would alone.
- **A short request no longer waits for a whole long answer** (#93 by @0xPreDa):
  - requests are served in arrival order;
  - with `STRATA_FAIR_SLICE_S=<s>`, a long answer that has been decoding for s seconds while another request waits
    lets it in, then continues from where it was.

  On 2x V100, a short question asked during a 700-token answer got its first word after 10 s instead of 60.
- **`--calibrate` tunes the disk reads too** (#99, from #67): when part of the model is read from the SSD while it
  answers, the tuning also tries reading each expert in fewer, larger pieces (`STRATA_GLM_READ_CHUNKS`), and keeps a
  size only when it is more than 3% faster. A Windows laptop on an Intel RST RAID decoded 15% faster with 4 pieces than
  with the default 8; a Linux NVMe stays fastest at 8.
- **Fixes from your reports** (#99):
  - **A start that failed right after the RAM tier** on Windows (`pinned disk staging did not allocate`, #67): the
    small pinned buffers are now set up before the tier, so a cap on pinned memory makes the tier slightly smaller
    instead of stopping the start.
  - **A speed that changed between restarts** (#56): the CPU lane's timing at start is now taken over half a second,
    and keeps the fastest round, so a burst of other work at that moment no longer slows the whole session.
  - **ZFS:** the memory ZFS's cache can give back now counts as free RAM when the RAM tier is sized (#89).
  - **The prefetch** says its settings in the engine log when it is on (#6).
- The README has rows for the new settings.

## v1.0.32 - 2026-10-11

A new model to download, Maya-M-Derisked. A split's GPUs now load at once, a split of three or more GPUs no longer
pins more RAM than the PC has, the Ryzen AI Max APUs decode faster, and the setup takes a first shard that holds
metadata only.

- **Maya-M-Derisked** (#97): Maya-M with a directional weight modification by Blackfrost_AI that reduces blanket
  refusals. It is not a new quant: the same IQ2_S files, tensors, MTP draft block and size as Maya-M (116 GB), with
  some of its weights changed. It is experimental, and it has a repo of its own on Hugging Face. `./setup.sh --setup
  --model Maya-M-Derisked` (Windows: `START-MAYA.bat --setup --model Maya-M-Derisked`); the setup's model menu offers
  it too. It reads pictures with Maya's vision files, like the other models.
- **A split's GPUs load at once** (#80 by @ksanislo): a thread per GPU instead of one GPU after another. On 4x Tesla T4
  with Maya-L, start to the first token went from 142 to 96 s. The GPUs plan their RAM tiers in turn, in GPU order, so
  each gets the same tier as before; then they pin and warm them at the same time. `STRATA_GLM_PARALLEL_LOAD=0` keeps
  the old order.
- **The CPU lane's timing, kept across starts** (#81 by @ksanislo): with `STRATA_GLM_CPU_CAL=<file>`, the CPU lane's
  timing at start (~1.7 s a GPU) is written once and read by later starts. A new build, another card or thread count
  times again, and a timing that decode finds off is dropped. Unset, nothing changes.
- **Three GPUs or more on Linux no longer freeze the desktop at start** (#85, issue #77): the later GPUs' prompt buffers
  are now set aside when the RAM tier is sized, each later GPU measures the free RAM again, and a warning says when
  what is left is short. A pinned split's CPU lane runs a thread a physical core.
- **Faster decode on Ryzen AI Max APUs** (#95, from the Gorgon Halo work): the decode's dense projections run in one
  RDNA3 kernel that keeps two blocks' loads in flight, bit for bit the original kernels' results. Radeon 8065S with
  Maya-S: decode +3.1%. On by default on gfx115x; `STRATA_GLM_MV_RDNA=1` on other gfx11 cards, `0` = off.
- **The setup accepts a first shard of metadata only** (#85, issue #83): a GGUF whose first shard holds only the
  tokenizer and settings (as unsloth's do) stopped the setup as incomplete.
- **For cache studies** (by @sociolog):
  - `STRATA_GLM_VRAM_EVICT=lru` refills a layer's spares by evicting its least recently used expert (#78);
  - `STRATA_GLM_ROUTE_LOG` writes each route's 16 near misses (#90);
  - `tools/glm_tier_replay.py` replays a route log through a model of the VRAM tier's rules and alternatives (#91).
- The README has rows for the new settings.

## v1.0.31 - 2026-10-10

The expert prefetch can now pay on a RAM-bound split: three settings choose when its copy starts, how many GPU blocks it
takes and which predictions it copies.

- **The expert prefetch, tunable** (#84 by @sociolog): `STRATA_GLM_PREFETCH_N` copies the next layer's predicted
  experts that are not in VRAM into that layer's spares while a layer computes. As it was, it cost more than it saved
  on a RAM-bound split. Three settings for it; the prefetch stays off by default and nothing else changes:
  - `STRATA_GLM_PREFETCH_AT=route|fetch|cpu`: when the copy starts - at once (as before), after this layer's own
    fetch, or after its CPU-lane answer;
  - `STRATA_GLM_PREFETCH_BLOCKS=<n>`: the copy's GPU blocks (half the SMs before);
  - `STRATA_GLM_PREFETCH_RANK=<n>`: copy only the prediction's first n ranks. Its first guesses are right almost
    always, its 5th-8th mostly not.

  Maya-M on an RTX 3090 + 3060 at 21K context: decode (writing the answer) 19.64 tok/s without the prefetch, 20.22
  with `N=1 AT=fetch BLOCKS=4 RANK=2`, and +4.7% over a 40-turn agent-like conversation. The README has a row for it.

## v1.0.30 - 2026-10-10

AMD GPUs set up on Windows too, Windows reads its experts from the SSD much faster, the CPU lane times itself
correctly at start, and the logs say Maya.

- **AMD on Windows, Strix Halo / Gorgon Halo included (experimental)** (#69): `START-MAYA.bat --backend hip` sets
  Maya up on Windows 10/11 as `./maya.sh --backend hip` does on Linux, for Ryzen AI Max 300 / 400 (Radeon 8050S /
  8060S / 8065S) and the RX 7900 XT / XTX and RX 9070 / R9700.
  - **Setup:**
    - finds the GPUs with ROCm's hipInfo, else Windows' display adapters;
    - uses AMD's HIP SDK for Windows, or offers AMD's ROCm SDK wheels in `.venv` when there is none;
    - compiles the engine with ROCm's clang and Ninja in Visual Studio's environment (2022 or 2026).

    The SDK's HIP runtime goes next to `strata.exe`, so the driver's own copy in System32 is not loaded instead.
  - **The engine on a Windows APU:**
    - The GPU's memory is a fixed carve-out that Windows does not count as RAM, so the engine sizes it like a
      discrete card.
    - An expert pool larger than one allocation goes into several.
    - The engine submits queued GPU work when no route has come for 1 ms, because Windows' HIP runtime holds
      launches until the host waits.

    Linux and NVIDIA are unchanged.
  - **Two HIP checks were wrong on every platform:** `hip_glm_handoff` passed a removed argument, and
    `hip_prefill_mmq_parity` raced its output sentinel.
  - **Checked on a Ryzen AI Max+ PRO 495 / Radeon 8065S under Windows 11:** setup builds and packs Maya-L, every
    expert stays in the GPU pool, answers, long prompts and thinking come out right, and all 15 HIP checks pass.
- **Windows reads experts from the SSD much faster** (#73 by @klvnblst, for #65 and #67):
  - **Unmapping:** while a model file stays mapped, Windows sends every direct read of it down a slower path. The
    engine now unmaps the files once they are loaded, moving the token table (~0.7 GB) to RAM. On the RTX 5090
    Laptop of #67, decode is about 3.5x as fast. `STRATA_GLM_KEEP_MAP=1` keeps the old behaviour.
  - **CPUs without SMT** (Intel Core Ultra 200 and others): the CPU lane uses two thirds of the cores, leaving the
    rest for the disk readers and the service thread.
  - **`--calibrate`:** the CPU lane threads it leaves out sleep instead of spinning.
- **The CPU lane times itself on experts read from RAM** (#70 by @merbanan): its start-up timing reused 4 experts
  that stayed in the CPU's cache, so it took the CPU for faster than it is during decode. It now goes through up to
  64. That gave +6% decode on a Ryzen 9 7950X with a Tesla V100, and the same plan at every start.
- **Maya's name in the logs** (#74):
  - the engine's lines say `maya generate:` / `maya serve:` / `maya:`, and the server's say `[maya]`;
  - the installer no longer shows Strata's name;
  - the Windows stall dump is `maya-stall-<pid>.dmp`.

  Settings (`STRATA_*`), flags, the API, file and binary names are unchanged, and the README keeps the credit.
- **A restart no longer mistakes the dashboard's saved settings for a model's config** (#69). After a settings
  change, `./maya.sh` / `START-MAYA.bat` could pick `maya-<model>.shared-settings.json` and fail.
- **The README's Windows setup, step by step** (#71 by @handmade0octopus):
  - the Visual Studio 2022 Build Tools components, and the difference between `nvidia-smi`'s CUDA version and an
    installed toolkit;
  - copy-paste commands for checking the PC, setting up on an NVMe drive and calibrating;
  - page-file advice that matches what `--check` asks for (about VRAM + 9 GB, since "System managed" can stay too
    small).
- The README has no speed figure under 12 tokens/s.
- Checked:
  - on 1x and 2x Tesla V100: the builds and the parity tests; identical greedy tokens with the CPU lane off, on one
    GPU and on two; decode and prefill (reading the prompt) the same within run-to-run variation (#70 picks a
    different CPU-lane plan at some starts); the CPU thread count changed per request, as `--calibrate` does; the
    server end to end; the setup screen in a real terminal; the logs saying `[maya]` and `maya ...`;
  - on Windows: the engine compiles (MSVC with CUDA 12.8);
  - AMD on Windows: on the author's Ryzen AI Max+ PRO 495;
  - the GitHub checks.

## v1.0.29 - 2026-10-09

Documentation: the README and v1.0.28's entry below describe the model files' new architecture name more plainly.

## v1.0.28 - 2026-10-09

The model files name their architecture with the standard GGUF name, `glm5-next`.

- **The model files say `glm5-next`.** Maya's quants had copied `glm5next`, an early spelling, from the file they
  were made from. Standard GGUF tools don't recognize that spelling.
  - On Hugging Face, the first file of each model is published again with only its header changed. Every byte of
    the model stays where it was, so installed models and their packs keep working, and nothing has to be
    downloaded again. Setup accepts both versions of that file.
  - `tools/gguf_fix_arch.py` renames a file downloaded earlier, in place (only the header).
  - The quantizer writes `glm5-next` from now on, and Maya reads either name.
- Checked:
  - Maya's greedy tokens are the same with the new header (Tesla V100, CPU lane off);
  - the four new files are the old ones byte for byte after the header;
  - the GitHub checks.

## v1.0.27 - 2026-10-09

The setup and Maya get a screen of their own in the terminal, the crash after a long prompt is fixed, a stuck prompt
ends with an error instead of waiting forever, and Maya builds on Windows again.

- **A screen of its own** (#58 by @needmorevram): in a terminal, the setup's 8 steps are tabs, the questions are
  arrow-key menus, and the compile and the download show their progress. Maya then runs on the same screen, with
  a loading view while the experts warm up, a dashboard of the Monitor's numbers and its log.
  - `./setup.sh`, `./maya.sh`, `START-MAYA.bat` and `run-maya-<model>.sh` all open it.
  - Its library (Textual) ships with Maya as 9 pure-Python wheels in `third_party/wheels`, byte-identical to
    PyPI's, and goes into `.venv` with nothing downloaded.
  - `--plain`, a pipe or a service keeps the plain text exactly as before, and `--yes` keeps a plain setup.
- **No more "illegal memory access" after a long prompt, and no more 0xC0000005 on Windows / AMD** (#39 by
  @boxwrench). Three races in the expert tiers, shared by NVIDIA and AMD:
  - the pinned buffers of the expert tables' updates were rewritten while their copy to the GPU was still in
    flight;
  - a background move of an expert could land in a VRAM slot that a prompt was borrowing at the same moment;
  - a route of NaN scores indexed the expert tables. It now fails that request with an error, and the engine
    goes on.
  - Confirmed on an RTX 3090 + 3060 with every RAM-tier expert on the CPU (#50: the 8K prompt after decoding
    crashed, now it runs), and on Windows with an RX 7900 XTX (#53: 5 crashes in 8 sessions, now 0 in 8).
- **A stuck prompt ends** (#40): the engine's watchdog now watches Maya's GLM engine too. A request that finishes
  no prompt layer and no token for 3 minutes ends the engine with an error that names where it stopped (on Windows
  also `strata-stall-<pid>.dmp`, every thread's stack), and the next request starts it again. Before, a prompt that
  stalled with the GPU idle waited forever. `STRATA_WATCHDOG_S` sets the time; `0` turns it off.
- **Windows builds again** (#54 by @jerem91150, the same fix as #55 by @noahark): `--kv int8` called `setenv`,
  which Windows' C library doesn't have.
- **Thinking off stays off** (#54): GLM-5.3's template opens a thinking block even when thinking is off, so the
  answer could land inside it. The server now closes it. This applies to every GPU.
- **AMD**:
  - Windows: `tools\hip\build_maya_windows.bat` builds the engine with TheRock's ROCm wheels (#54).
  - RDNA4 prompts +8-10% (#38 by @boxwrench): a wave32 WMMA attention kernel, the default on R9700 / RX 9070.
  - `STRATA_GLM_DISK_QD` goes up to 32 reads in flight (#54). The default stays 2.
- **One GPU skips the last layer's unused outputs in a prompt** (#61 by @boxwrench): +1% prefill (reading the
  prompt), the same output. `STRATA_GLM_PREFILL_TAIL_SKIP=0` turns it off.
- **Robustness** (#62 by @needmorevram):
  - The embedding rows of F16, BF16, Q2_K, Q4_1 and Q5_1 GGUFs are found (every token read row 0 before). The
    published Maya models are unaffected.
  - A prompt whose staging events cannot be created runs token by token instead of failing.
  - Damaged image-embedding files and vision measurements are refused instead of ending the engine or the
    server.
- **Switch chats while an answer is written** (#66 by @needmorevram): another chat, or a new one, opens; the
  answer goes on in its own chat and shows again when that chat is opened. Esc stops it only in its own chat.
- **A setup for another context keeps your tuning** (#57): it used the engine's defaults until `--calibrate` ran
  again. It now takes the settings tuned at the nearest context.
- Checked on 1x and 2x Tesla V100, and on Windows:
  - the builds and the parity tests, and the engine's Windows build (MSVC with CUDA 12.8);
  - identical greedy tokens with the CPU lane off, on one GPU and on two, and with the KDA graphs on;
  - #62's and #59's tests;
  - #50's sequence (every RAM-tier expert on the CPU, answers, then 2K and 8K prompts) on one GPU and on two;
  - the watchdog: a forced stall ends with an error that names its stage, and the next request is answered. A
    10-second watchdog never fired over long prompts and decode;
  - decode and prefill (reading the prompt) the same at the defaults, prefill +1% on one GPU (#61);
  - the server end to end: answers, a picture, thinking, context reloads, a graceful stop;
  - #58's screen in a real terminal, with its tests on Linux and Windows, and #66 in a browser against the
    running model;
  - the GitHub checks.

## v1.0.26 - 2026-10-09

Documentation.

- **A speed report in the README** (#63 by @npc97): Maya-L on an RTX 4090 24 GB with 192 GB of DDR5 under
  Windows 11. It holds every expert in VRAM or RAM and decodes at 16.4 tokens/s, with prefill at 1371 tokens/s
  on an 8K-token prompt. The Windows section no longer says Maya has not run on a Windows PC with an NVIDIA GPU,
  and notes that CUDA 13 works for RTX 20 and newer.
- **`STRATA_GLM_CPU_PIN` is Linux-only** (#64 by @needmorevram): on Windows the engine pins nothing, and one GPU is
  never pinned anywhere, so `0` changes nothing there. A two-socket Windows PC whose decode differs between starts
  differs in something else; compare the starts' `CPU lane:` log lines.

## v1.0.25 - 2026-10-09

Splits of three GPUs or more use all of the CPU; `--calibrate` measures realistic text and leaves your usage
profile alone; opt-in CUDA graphs for one GPU.

- **One CPU pool for a split of 3+ GPUs** (#60 by @needmorevram):
  - A decode token visits the cards in turn, so a pool per card (`cores / GPUs` threads each) left most of the
    CPU idle. One pool now serves them all, sized as one GPU's.
  - Maya-L on 9 GPUs (8x RTX 5060 Ti + RTX 3090, 2x Xeon Gold 6152): decode 25.7 -> 30.7 tokens/s, an 8K prompt
    1265 -> 1466 tokens/s.
  - One and two GPUs are unchanged. `STRATA_GLM_CPU_SHARED=1` shares the pool on two GPUs too; on 2x Tesla V100
    with one CPU socket it measured 30.0 against 28.5 tokens/s. `0` gives every GPU its own pool.
- **`--calibrate` on realistic text** (#60):
  - Every measurement answers prompts it has not seen before (60 of them). Repeating three prompts had left the
    experts in VRAM fitted to just those answers, so the CPU lane's settings were measured with almost nothing
    on the CPU.
  - The tuning's engine reads and writes a copy of your expert usage file, so its answers no longer change the
    order the next start warms up in.
- **Opt-in CUDA graphs for one GPU** (#59 by @handmade0octopus): `STRATA_GLM_KDA_GRAPH=1` replays the recurrent
  (KDA) decode layers as CUDA graphs. The output is bit-identical.
  - RTX 4090D: +2.35% decode.
  - Tesla V100: the same speed.
  - Off by default; two GPUs, MTP, profiling, prefetch and lookahead keep the direct path.
- Checked on 1x and 2x Tesla V100:
  - the builds and the parity tests;
  - identical greedy tokens with each change at its default, and with the graphs on (CPU lane on and off);
  - #59's two tests: 192 bitwise comparisons on the real model;
  - decode and prefill unchanged at the defaults;
  - a full `--calibrate` run (380 s) that left the usage file byte-for-byte unchanged;
  - the GitHub checks.

## v1.0.24 - 2026-10-09

Better drafts for speculative decode on two GPUs or more.

- **Better drafts** (#48 by @sociolog): the MTP draft block used to skip every expert it found missing from
  VRAM. It now computes the missing ones among its route's 2 best-scored experts and skips the rest. It is the
  default, set with `STRATA_GLM_MTP_KEEP=<n>`: `0` restores the old behaviour, `STRATA_GLM_MTP_MISS=1` fetches
  every missing expert.
  - On 2x Tesla V100: 82-83% of drafts accepted against 76-81%, decode at 128K 28.0-28.2 against
    27.0-28.1 tokens/s, and never slower.
  - On an RTX 3090 + 3060 split: 19.5 -> 20.6 tokens/s.
  - The output stays the model's own: greedy tokens are identical with the CPU lane off.
- Checked on 2x V100: the build, the tokens above, five draft settings over two rounds, and the GitHub checks.

## v1.0.23 - 2026-10-09

- **The AMD build can no longer break unseen.** `tools/check_hip_compat.py` lists every CUDA runtime and cuBLAS
  name the AMD (HIP) build compiles, and fails on one without a mapping in `include/strata/hip_compat/`. It
  flags v1.0.21's three.
- **Checks on every push and pull request:** a GitHub Actions workflow runs that check, the server tests and the
  installer and tools tests. No GPU is needed.
- **Every AMD target builds:** the debug tool `peer_probe` gets its three peer-copy mappings. The installer never
  built it.

## v1.0.22 - 2026-10-09

- **AMD builds again (#52 by @boxwrench):** v1.0.21 did not compile with HIP: #44's split search and CPU pinning use
  three device queries (`cudaDeviceGetPCIBusId`, the memory clock and the memory bus width) that had no HIP mapping.
  NVIDIA builds are unchanged. Built for gfx1100, gfx1201 and gfx1151 (ROCm 7.2.1) and run end to end on a Strix Halo.

## v1.0.21 - 2026-10-09

Eight community pull requests, with every default fitted to the machine it runs on:

- a split search and prompt chunks sized from the expert pool;
- a smaller KV cache at long context (decode 6-8% faster at 128K);
- pictures from the web app read again;
- a loop guard, and a thinking budget that leaves room for the answer;
- speculative decode on three GPUs or more;
- CPUs without AVX2;
- conversations that outlive a restart.

- **The layer split and prompt chunks (#44 by @needmorevram):**
  - `--layer-split auto` prices every placement on 2-4 GPUs before loading (each card's room for experts, the share
    of routes they cover, its memory bandwidth, the host's RAM speed) and takes the fastest.
  - `--prefill auto | N | 0` sizes the prompt chunk from what each card's expert pool can lend: up to 32768 tokens on
    one GPU and 8192 on a split, each the faster there. One V100 reads 26K-token prompts at 562 tok/s; two V100s at
    719.
  - On hosts with two NUMA nodes or more, each GPU's CPU lane runs on CPUs of its own (2x Xeon Gold 6152: decode
    15.4 -> 19.8 tok/s). On one node it stays off, which measured faster there. `STRATA_GLM_CPU_PIN=1/0` forces it.
  - The RAM tier takes huge pages only when free 2 MB blocks cover it, so a second card's tier no longer waits over
    10 minutes in kernel compaction.
- **A smaller KV cache (#41 by @merbanan):**
  - The attention indexer keeps its keys for the last 8,256 positions instead of the whole context, with the same
    output. At 128K that is 1.28 GB more VRAM for experts. Decode: one V100 with Maya-S24 18.2 -> 19.4 tok/s; two
    V100s with Maya-S 26.3 -> 28.2.
  - `STRATA_GLM_KV_INT8=1` (opt-in) stores the attention latents in INT8: another 0.65 GB, 19.6 tok/s on the same V100.
    Its KL divergence from the FP8 model is the same as without it (0.436 against 0.431).
  - Conversation slots saved by earlier versions are read again once.
- **Pictures from the web app (#42 by @tanutanu56):** the engine received them without their image data, so the model
  answered about a black picture. Fixed.
- **Loop guard (#33 by @ksanislo):** a reply that repeats one short pattern for 256 tokens while thinking (1024 while
  answering) is closed: the thinking ends, a tool call's argument ends, or else the turn. `STRATA_GLM_LOOP_THINK` /
  `_ANSWER` set the lengths; `0` = off.
- **Thinking budget (#34 by @ksanislo):** the budget leaves the answer at least a quarter of the request's `max_tokens`
  (and at least 1024 tokens), so a small `max_tokens` no longer ends in thinking with no answer.
- **Speculative decode on three GPUs or more (#31 by @ksanislo):** the parts split into a head and a tail group (4x
  Tesla T4: decode 15.0 -> 22.6 tok/s). Two GPUs: the same as before.
- **CPUs without AVX2 (#32 by @ksanislo):** the engine runs there; its CPU lane uses ggml's kernels. The setup warns
  instead of refusing.
- **Conversations that outlive a restart (#35 by @ksanislo):** `STRATA_GLM_SLOT_KEEP=1` (opt-in) keeps the saved
  conversations across starts. A stop (SIGTERM, Ctrl+C) lets the running answer finish its thinking and answer first.
- **Reloads wait for the GPUs:** a context reload, or a restart after a crash, starts the new engine only once the GPUs
  have freed the old one's memory. The driver releases it a few seconds after the process ends, and the split search
  measures the cards before anything loads. The server waits until no GPU lists the old engine (NVML), or 5 s where it
  can't tell.
- **INT8 shown as such:** with `STRATA_GLM_KV_INT8=1`, the engine reports `kv=int8` and About says "8-bit (INT8)
  attention cache".
- **Housekeeping:**
  - No third-party quant names in the tree.
  - `setup.py` keeps only the helpers Maya's installer uses.
  - The start line names the thinking level GLM gets.
- Checked on 1x and 2x Tesla V100:
  - the 239 Python tests and the CUDA parity tests;
  - greedy tokens, identical with and without the new KV cache;
  - prompts, decode, and KL against FP8;
  - the server end to end: an exact answer, a picture through the web app's path, a small `max_tokens` with
    thinking, the context reload 128K -> 16K -> 128K, and a graceful stop.

## v1.0.20 - 2026-10-09

- Housekeeping: Maya-S24's files on Hugging Face are labelled IQ2_XXS_S, apart from Maya-S; the files themselves are
  unchanged. A Maya-S24 already downloaded keeps its names; older setups need this update to download it.

## v1.0.19 - 2026-10-09

- Housekeeping: Maya-M's and Maya-L's files on Hugging Face are named with their quant label (IQ2_S, IQ3_S); the files
  themselves are unchanged. Models already downloaded keep their names; older setups need this update to download
  them.

## v1.0.18 - 2026-10-09

Maya-L, the closest quant yet to the full FP8 model; GLM's own thinking levels; an exact context meter; and an Update
button in the dashboard.

- **Maya-L** (156.3 GB, `./setup.sh --setup --model Maya-L`): Maya-M's recipe one step up - IQ3_S gate/up experts,
  IQ4_XS down projections, Q5_K in the most sensitive MoE layers, Q6_K attention and shared experts. It keeps 99.2% of
  the FP8 model's zero-shot accuracy (the same score on HellaSwag and PIQA), its KL divergence is 35% below Maya-M's on
  the same engine (0.188 vs 0.291), it picks the FP8 model's next token 90% of the time, and it wrote two
  14,000-token answers without a loop. The most demanding of the four: fastest when VRAM and RAM hold most of its
  156 GB. It is the setup's fourth download, in place of the 3.5-bit community file offered before.
  ([bench/results/MAYA-L.md](bench/results/MAYA-L.md))
- **Thinking levels are GLM's own:** Off / Low / High (the default) / Max in the dashboard, `none` / `low` / `high` /
  `max` in the API (OpenAI's `medium` is High and `xhigh` Max; Anthropic budgets under 2K tokens Low, under 8K High,
  else Max). The page's old "High" asked GLM for Max, its longest thinking; settings saved by the old page are
  translated once.
- **The context meter counts exactly:** while it answers, the request's prompt plus the tokens written so far (the
  server's live count); otherwise the chat and the draft through the model's own template and tokenizer
  (`POST /api/tokens`, nothing run; approximate only with pictures). Both numbers in the same K.
- **Updates from the dashboard:** About says when a new release is out, and its **Update** button downloads the new
  code (git), compiles only the engine files that changed and loads the same model with the same settings - the
  model is not downloaded again. A folder that can't update itself (not a git checkout, files changed by hand, a
  server not started by `./setup.sh` or `START-MAYA.bat`) says why and gives the steps by hand. The check asks GitHub
  for the latest release at most every six hours; `MAYA_UPDATE_CHECK=0` turns it off. (`GET`/`POST /api/update`)
- **Monitor shows each GPU figure once:** with two to four GPUs, every hardware card lists each GPU's own value under
  the total (the GPUs table repeated them); from five GPUs the table comes back and the cards keep their totals.
- **Fixed:** saving the Chat settings for other apps failed with a Min-p above 0 (the Creative preset), so nothing
  was shared.
- Checked: Maya-L against the FP8 model on one Tesla V100 (KL, zero-shot, loop test); the thinking levels rendered
  with GLM's own template; the update against a throwaway git origin (a real fast-forward, then the exit maya.py
  starts the new version on) and every case that blocks it; the dashboard in the browser at desktop and phone widths;
  the Python tests (82, 16 of them new) pass.

## v1.0.17 - 2026-10-09

A new dashboard: many chats, the context size from the settings (the model reloads with it), editing and regenerating,
code previews, and a Monitor and About that say what the server runs.

- **Chats:** every chat is kept in the browser (IndexedDB, with its pictures and attached files) and listed in the
  sidebar with search, rename and delete; "New chat" no longer wipes the last one. On a phone the list slides in from
  the left. A user message can be edited and sent again (the answers after it are replaced), the last answer
  regenerated, and an answer that was streaming when the page reloaded is taken back up from the server.
- **Context size in Settings:** a slider from 4K to the model's trained 1M tokens. It shows what the size costs here,
  from the engine's own measurement (2x V100: 3.3 GB at 128K; "about 249 more experts in VRAM" at 64K), warns past
  256K (untested) and asks before it reloads the model (about a minute on 2x V100). Requests from other apps get a
  503 with Retry-After meanwhile; a size that does not start puts the old one back; the new size is saved in the run
  config. (`GET`/`POST /api/context`, from the page itself only.)
- **Instructions per chat** (a system prompt, optionally for new chats too), sampling presets (Precise, Balanced,
  Creative), min-p, and a guard against closing Settings with unsaved changes.
- **While it answers:** a context meter for the chat, the prompt it read and reused under each answer, a "Latest"
  button, Esc to stop, Ctrl+Shift+O for a new chat.
- **Code:** syntax highlighting (bundled, no CDN), wrap, download, and a sandboxed preview for HTML pages.
- **Monitor:** a reading from the last answer is marked as such (it looked live), idle charts say so instead of a flat
  line, a GPUs table on multi-GPU PCs, the request's source (Chat / OpenAI / Anthropic) and prompt speed per row,
  banners for a reload or a hot GPU, tips from the expert tiers, and **Copy report** (versions, PC, engine settings,
  the engine log's telling lines; no API key).
- **About:** the version (it was missing), the trained context, the KV cache as it is (16-bit; it showed "32-bit"),
  each GPU's PCIe link, the model folder and its free disk, and copy-ready snippets for Claude Code, OpenAI-style
  apps and curl.
- **Phones and access:** no zoom into the message box on iOS, 44 px buttons, safe areas, a status word in the header,
  installable as an app (manifest); focus stays in Settings and dialogs, the arrow keys move the thinking level, and
  reduced motion is honoured. Removed: the Qwen-only speed-projection switch.
- Checked: on 2x Tesla V100 with Maya-S, the context changed 128K -> 96K -> 128K through the page's endpoint (about a
  minute each, chat requests answered 503 meanwhile, the run config's other keys unchanged), then answered exactly;
  the page tried in the browser at desktop and phone widths; the server's tests (102 + 9 new) pass.

## v1.0.16 - 2026-10-08

README: the users' speed table keeps the measurements on current versions.

- The 2x TITAN RTX row (v1.0.6, before the prefill and CPU-lane fixes since) is out of the users' table; the GPU
  requirements list 2x CMP 170HX among the users' machines instead.
- The RAM requirement names the machine it refers to (the 2x V100 in the speed table, 30 GB of RAM).

## v1.0.15 - 2026-10-08

Numbers in long prompts are read correctly, and Maya is faster on consumer GPUs: it measures the PCIe link the way
decode uses it and stops re-reading experts from the SSD that are already on their way to RAM; Maya-S24 for 24 GB
cards; Strix Halo; an idle engine no longer holds a CPU core per GPU.

- **Numbers in prompts are read the way GLM reads them (#27, found by @mab776):** the server split every number in a
  prompt into single digits (Qwen's pre-tokenizer) where GLM groups up to three (`504` is `50|4`, not `5|0|4`), so
  in long prompts numbers came back wrong (`504` -> `5504` from ~12K tokens on, every quant). The server now uses the
  pre-tokenizer the model's tokenizer names; numbers in a 32K and a 128K prompt came back exact (6 of 6, measured by
  @mab776). Nothing to redo: the setup already stored it.
- **Maya-S24 (94.7 GB), for cards of 24 GB or less:** Maya-S with its attention and shared experts in 4-bit (Q4_K)
  instead of 6-bit, so about 1.5 GB more of the card holds experts. One Tesla V100 limited to 24 GB: decode (writing
  the answer) 11.8 -> 13.5 tokens/s (+14%); on the full 32 GB 17.2 -> 19.1 (+11%); prefill the same. It keeps 97.7%
  of the FP8 model's zero-shot accuracy (Maya-S: 97.9%). The setup recommends it when every card has 24 GB or less;
  `--model Maya-S24` picks it anywhere. Details: bench/results/MAYA-S24.md.

- **The CPU / PCIe split on consumer GPUs (#24 by @tanutanu56, found in #13):** at start the engine times expert
  copies over PCIe to decide how many RAM-tier experts the CPU computes. It timed them on an idle GPU, and GeForce
  cards hold the link at Gen1 when idle, so the copies measured a link 3-8x slower than decode sees and the CPU took
  experts PCIe moves faster. The timing now runs with the GPU kept busy. (Tesla cards like the V100 keep the link up:
  unchanged there.)
- **Experts leaving VRAM are no longer read again from the SSD (#24):** an expert moved down to RAM at the end of one
  token, and needed again before its copy had landed, was read from the SSD; it now waits for the copy and reads RAM.
  2x Tesla V100 with Maya-S: decode (writing the answer) 28.4 / 28.9 -> 29.8 / 29.7 tokens/s, SSD reads per token
  3.0 -> 2.2.
- **CPU-lane threads per GPU (#24):** `STRATA_GLM_CPU_LANE<n>` sets GPU n's own (a card in a narrow slot wants more
  than one on a wide link). @tanutanu56's RTX 4070 Ti SUPER (PCIe 3.0 x4) + 5070 Ti, Maya-S: decode 8.1 -> 9.1
  tokens/s with the defaults, 14.6 with the threads and the split tuned for that pair.
- **An idle engine no longer holds a CPU core per GPU:** its tier threads spun waiting for work; they now sleep when
  nothing runs (2x V100: 200% -> 2% of a core idle, one V100: 100% -> 1%). Decode and prefill (reading the prompt)
  are unchanged (`STRATA_GLM_SERVICE_IDLE_MS`; 0 = spin always).
- **Sampled answers (temperature > 0)** draw their token on the engine's own GPU stream instead of syncing the whole
  GPU every token (which also waited for the tier copies in flight): 2x V100, temperature 1.0: 26.7 / 26.6 ->
  26.8 / 27.6 tokens/s. On Windows with an AMD GPU this also fixes answers that lost the prompt after their first
  token (#6, found by jerem91150).
- **The MTP draft block from a file:** `STRATA_GLM_MTP_GGUF=<file>` now also replaces a model's own draft block, and
  `tools/maya_quant/mtp_gguf.py` writes a model's draft block alone as a small GGUF - for quants published without
  one, on two GPUs.
- **RAM-resident tier (#25 by @handmade0octopus, opt-in):** `STRATA_GLM_RAM_RESIDENT=1` sizes the pinned RAM tier to
  hold every expert that isn't in VRAM, so nothing is ever evicted to the SSD (the start refuses if RAM can't hold
  them). On an RTX 4090 D with 128 GB RAM, Maya-S at 256K context, a 38K-token prompt: decode 11.8 -> 22.1 tokens/s
  (with #26's `STRATA_GLM_PROMOTE_MIN=6`), no SSD reads.
- **Fewer one-off promotions (#26 by @handmade0octopus, opt-in):** `STRATA_GLM_PROMOTE_MIN=N` keeps a fetched expert
  in VRAM only when it has been routed at least N times lately, so an expert used once no longer evicts a resident
  one. 4090 D: 49.8 -> 40.9 ms a token warm with N=6. On one AMD R9700 (measured by @boxwrench): decode 23.4 ->
  24.5 tokens/s with N=6, 25.1 with the RAM-resident tier too (no SSD reads), 25.55 with #24 as well (+9%).
- **AMD (experimental, by @boxwrench):** faster decode expert kernels on RDNA3 / RDNA3.5 (#19: RX 7900 XT +8.6%, the
  same tokens), the attention's prompt products in FP16 with a matrix-core attention kernel (#16: Strix Halo +16%
  prefill, RX 7900 XT +4% on 4K-token prompts), and `--bench` / `--report` on AMD (#18; `--config FILE` picks one
  installed setup). #24's PCIe timing runs with the GPU awake on AMD too.
- **Strix Halo (#17 by @boxwrench, experimental):** the Ryzen AI Max+ 395's GPU (gfx1151) shares the PC's memory, so
  the engine sizes its expert pool from the free RAM (MemAvailable less 16 GB) instead of the GPU's reported share.
  When the pool holds every expert it keeps them all and the RAM tier only stages reads, instead of holding a second
  copy. The setup finds a versioned ROCm (`/opt/rocm-X.Y.Z`); an APU runs as one GPU. Measured on a Strix Halo with
  Maya-S: prefill (reading the prompt) ~221 tokens/s on 3.5K-token prompts, decode (writing the answer) 17.4
  tokens/s. A HIP build configured by hand without `-DSTRATA_PREFILL_MMQ=ON` now stops at configure and says so,
  instead of failing to link.
- **Windows: the page file the RAM tier needs (#20, reported by @anbow1):** under Windows the card's memory and the
  pinned RAM tier are both charged to RAM + page file, so a small page file capped the RAM tier while RAM sat free
  (an RTX 5090 with 128 GB RAM: 2.4-4.1 tokens/s with an 8 GB page file, 8.4-11 with a 64 GB one). `--check` now
  asks for at least your VRAM + 8 GB and says what a smaller one costs, and the engine warns at start when the
  commit limit, not the free RAM, caps its RAM tier. (Built and run on Linux here; the Windows part is not compiled
  on Windows yet.)
- **API (from Strata 0.1.40):** the client's stop strings end the answer (OpenAI `stop`, Anthropic `stop_sequences`
  with `stop_reason: stop_sequence`; not inside the reasoning); `tool_choice` works - `none` offers no tools, and
  `required` or a named function (Anthropic `any` / `tool`) starts the answer with the call; `response_format:
  json_object` returns the JSON alone; an empty assistant turn is no longer put back into the prompt. The engine's
  start-up warnings show in the server window.
- **Activations can't turn into NaN in the quantizers (from Strata #1448):** the FP16 scale of an activation block
  overflowed to infinity past ~8.3 million; it is clamped at all four places it is written. Below that the output
  is bit-identical.
- **CONTRIBUTING.md:** what makes a useful speed report, bug report or pull request (#21). The README's table of
  speeds measured by users has 2x CMP 170HX with Maya-M at 61.3 tokens/s (#22, @ZackO2o).
- Checked on 2x Tesla V100: the engine's parity tests pass, the prompt attention matches F32 (1.5e-4), the server's
  102 tests and the 40 setup / tokenizer tests pass, tool calls work end to end; decode and prefill unchanged or faster. NVIDIA code is unchanged by the
  AMD pull requests.

## v1.0.14 - 2026-10-08

Maya runs on two AMD GPUs (experimental), with MTP drafting on the second card, contributed by @boxwrench.

- **Two AMD GPUs (#14 by @boxwrench):** `./maya.sh --backend hip --gpus 0,1` splits the layers across two supported
  cards (RX 7900 XT / XTX, Radeon AI PRO R9700 / RX 9070; they may be different models), and the second card runs
  the MTP block that drafts the next token. Setup puts the card with more VRAM first and writes one hipBLASLt tuning
  table per card's architecture (`STRATA_HIPBLASLT_TUNING` takes a `:`-separated list). Measured by @boxwrench with
  Maya-S on an R9700 + RX 7900 XT: decode (writing the answer) about 33 tokens/s against about 15 on the RX 7900 XT
  alone, prefill (reading the prompt) about 490 tokens/s on a 4K-token prompt against about 414. docs/AMD_MAYA.md has
  the details.
- NVIDIA: unchanged - the change is in the AMD setup and the AMD-only prompt GEMM code; every NVIDIA target builds.
- We have no AMD hardware; these results are the contributor's.

## v1.0.13 - 2026-10-08

Tool calls work: GLM-5.3-Flash's function calls reach your apps and coding agents instead of ending the request.

- **Tool calls (issue #5, reported by @xldistance):** GLM-5.x writes its calls in its own form
  (`<tool_call>NAME<arg_key>...</arg_key><arg_value>...</arg_value></tool_call>`), and the server read only another
  model family's form, so every tool call ended the request with "malformed tool call" - in the chat's tools, MCP,
  and every OpenAI or Anthropic client (Claude Code, agents). Both forms are read now, whole and streamed (the call's
  name as soon as it is written, then its arguments piece by piece), and checked end to end: the call, its result
  in the next turn, both APIs.
- **A call only quoted in the answer stays text:** a `<tool_call>` inside a code block or inline code (an example the
  model shows) is never run - an example `rm -rf` must not reach your shell (from Strata #1058).
- **A stuck engine is restarted:** an engine that says nothing for 90 s and in that time uses no CPU, disk or GPU is
  ended, the request gets an error, and the next request starts it again; a silent engine that is working (a long
  prompt on a slow PC) is never ended (`STRATA_ENGINE_STALL_S`, `0` = off; from Strata #1317).
- **The server, from Strata 0.1.41:** up to 256 connections wait to be accepted (an agent opening many at once got
  "connection reset"; `STRATA_HTTP_BACKLOG`); a request body is checked before it is read (a bad Content-Length is a
  400, one over 256 MiB a 413 - `STRATA_MAX_BODY_MIB`), relays' chunked bodies are read, and a malformed request is
  a 400 with its traceback in the server log instead of a dropped connection; `--api-key` takes several keys
  (`KEY1,KEY2`, or a list in the config).
- `--env` now also reaches these server settings (the rest still go to the engine).
- Checked: 92 server tests (12 new for tool calls, 10 for the rest); the engine is unchanged from v1.0.12.

## v1.0.12 - 2026-10-08

Maya runs on up to 16 GPUs and reads long prompts much faster on one GPU, contributed by @needmorevram.

- **Up to 16 GPUs (#12 by @needmorevram):** `--gpus 0,1,2,...` takes up to 16 GPUs (two before). Two GPUs split the
  layers in the middle as before; with more, each GPU takes a share sized to its free VRAM (`STRATA_GLM_SPLIT` or the
  config's `"layer_split"` pin it). Measured by @needmorevram on nine GPUs (8x RTX 5060 Ti 16 GB + an RTX 3090):
  decode (writing the answer) about 28 tokens/s, prefill (reading the prompt) 1,150-1,210 tokens/s on 8K-token
  prompts.
- **Prefill on one GPU:** bigger prompt chunks (up to 32,768 tokens, sized from the free VRAM); each expert's output
  added in as soon as it's computed, so a chunk holds about twice the tokens; the least-used RAM-tier experts computed
  on the CPU while the GPU loads the rest; experts copied to the GPU while the attention runs; faster sparse-attention
  scoring; a tensor-core attention kernel for Ampere and newer. 1x Tesla V100 with Maya-S: 2K / 8K / 16K-token prompts
  267 / 373 / 362 -> 263 / 578 / 620 tokens/s. 2x V100: 293 / 485 / 553 -> 313 / 541 / 674 tokens/s.
- **Decode with most experts in RAM:** hot RAM-tier experts move into VRAM in the background while it answers
  (`STRATA_GLM_PROMOTE`), and on two-socket machines the RAM tier is spread over both sockets' memory. On
  @needmorevram's RTX 3090: 15.3 -> 18.7-19.9 tokens/s. 1x and 2x V100 with Maya-S: unchanged
  (17.1 and about 27.6 tokens/s).
- **`./maya.sh --calibrate`:** measures decode with a few CPU-lane settings (how many RAM-tier experts go over PCIe
  instead of to the CPU, and how many CPU threads) and keeps one only if it is more than 3% faster (README > Tuning).
- **`--models-dir`** names the folder downloaded models go to (`--data-dir` before; older configs still work).
- **Our follow-ups to #12:**
  - Builds for Volta / Turing (V100, RTX 20) and Windows again: the new attention kernel compiles only for Ampere and
    newer, the page-cache drop is Linux-only, and the AVX-512 kernel converts FP16 in a way MSVC accepts.
  - One GPU beside a 6-core CPU kept its decode speed: the CPU's share of each token is cut into about 48 pieces in
    all (`STRATA_GLM_CPU_SPLIT`). One piece per thread, as submitted, took 1x V100 from 17.0 to 14.3 tokens/s; now
    17.1. Machines with 40 or more threads still stream one piece each.
  - The tokenizer remembers what it has read: a 220K-token agent prompt is tokenized in 0.23 s instead of 0.89 s, and
    in 0.013 s when it is sent again with a new turn (the same token ids).
- **Checked:** the engine's parity tests pass on 1x and 2x V100. On held-out text the model's loss stays within
  v1.0.11's run-to-run noise; on one GPU it now varies a little more from run to run.

## v1.0.11 - 2026-10-08

Maya runs on AMD GPUs (experimental): RX 7900 XT / XTX and Radeon AI PRO R9700 / RX 9070 on Linux, contributed by
@boxwrench.

- **AMD (experimental, #7 by @boxwrench):** `./maya.sh --backend hip` builds Maya's engine with ROCm 7 for RX 7900
  XT / XTX (gfx1100) and Radeon AI PRO R9700 / RX 9070 (gfx1201) - Linux, one GPU, text only. Measured by
  @boxwrench with Maya-S: on the R9700, decode (writing the answer) about 20 tokens/s and prefill (reading the
  prompt) up to 490-560 tokens/s; on the RX 7900 XT, prefill up to about 410 tokens/s. Setup and measurements:
  docs/AMD_MAYA.md.
- **Prefill on AMD:** the prompt projections go through hipBLASLt with tuning tables for each card, and the prompt
  runs in bigger sub-batches on cards with room (`STRATA_GLM_PREFILL_SUB`; NVIDIA keeps 256).
- The groundwork, the GPU-to-CPU signal fix, came in v1.0.7 (#2).
- NVIDIA: unchanged - the same tokens as v1.0.10 on 2x Tesla V100, every target builds.
- We have no AMD hardware ourselves; these results are the contributor's. Tell us how it runs on yours (`--bench`
  and `--report` learn AMD in a follow-up).

## v1.0.10 - 2026-10-08

RTX 20-series cards now read prompts on their tensor cores too.

- **Prefill on Turing (RTX 20-series, Titan RTX, Quadro RTX):** the tensor-core prompt attention now keeps its context
  in registers on these cards, so it fits their 64 KB of shared memory. They had been using the slower F32 kernel.
  2x TITAN RTX, an 18,476-token prompt: 62 s -> 58 s of prefill (reading the prompt). By @dummerjindabin (#10).
  Other cards keep the kernel they had; that variant's arithmetic is only correct on Turing and newer (a V100 got the
  attention wrong with it), so it is used only where the other one doesn't fit. A V100 gives the same tokens as
  before.
- **Prefill for 4-bit (Q4_K) weights:** they are converted for the tensor cores the fast way, as 5- and 6-bit ones
  already were - the same values. A test quant with 4-bit attention, 1x V100: 224 / 291 / 285 ->
  268 / 368 / 358 tokens/s at 2k / 8k / 16k, the same tokens. Maya-S and Maya-M are unchanged.

## v1.0.9 - 2026-10-08

Switching between conversations no longer re-reads them: Maya keeps the last few on the SSD.

- **Conversation slots:** when a request doesn't continue the conversation the engine holds - another chat, or an
  agent tool's side request (a title, a sub-task) - that conversation is first set aside in a file on the SSD (its
  attention caches and recurrent state, about 0.15 GB plus 21 KB a token: 0.2 GB at 3K tokens, 0.8 GB at 30K), and a
  later request that continues it takes it back instead of reading its whole prompt again. On 1x Tesla V100 with
  Maya-S, going back to a 3,500-token conversation after another one: prefill (reading the prompt) 10.2 s -> 2.2 s;
  setting it aside 0.09 s, taking it back 0.06 s. A conversation taken back from its file continues token for token as
  it would from memory, and each one still recalls its own details after others ran in between (one GPU, and the
  two-GPU split with the MTP block). Requests still run one at a time. Up to 4 conversations of 1,024 tokens or more, 16 GB on disk, never
  below 8 GB free; `STRATA_GLM_SLOTS=0` turns it off (README > Tuning).
- **Prefill:** the disk read-ahead buffer grows to 3% of free RAM, up to 96 experts (was 2%, up to 64): on two GPUs
  the second one no longer waits on the SSD between layers (2x Tesla V100 with 30 GB RAM: +1% prefill; with 64 GB RAM,
  which reads the SSD less, unchanged).
- README: a table of speeds measured by users (`--bench`), starting with 2x TITAN RTX.
- `--bench` / `--report`: a prompt-only request's engine line no longer shows a decode speed in every case it has
  none.

## v1.0.8 - 2026-10-08

`--bench` warms up before it measures prefill, so speed reports compare fairly.

- **`--bench`:** one unmeasured prompt is read before the 2k and 8k prefill measurements. The 2k figure used to be
  the first prompt after start-up, with the caches still cold, and could read lower than the 8k one (152 vs 238
  tokens/s on a Titan RTX pair). Reported by @dummerjindabin (#8).
- **`--bench` and `--report`:** a request that only read a prompt shows just its prefill time in the engine lines,
  not a meaningless decode speed (it read "96,000 tokens/s").

## v1.0.7 - 2026-10-08

RTX 20-series cards (Turing) no longer crash on long prompts.

- **Fix (RTX 20-series, Titan RTX, Quadro RTX):** any prompt longer than about a thousand tokens stopped the engine, and
  the server restarted it with the conversation lost. The prefill attention asked for 66 KB of shared memory, more
  than the 64 KB Turing GPUs have, and the failure went unnoticed until the engine crashed. Both attention kernels
  now keep the cached rows in shared memory in their 16-bit form - the same values and arithmetic in half the space
  (34 KB, which every NVIDIA card gives without asking). On Turing, decode at long context also gets the faster
  attention it was silently skipping. Other cards: the same answers token for token, the same speed. Found and
  diagnosed by @dummerjindabin (#8).
- **AMD groundwork (#2, by @boxwrench):** the signals the GPU sends the CPU (the expert requests the CPU lane answers,
  the doorbells) are published past AMD's GPU cache, as in Strata #697, and a new HIP test replays the real routing
  handoff. The Linux AMD setup itself is in review (#7). NVIDIA: unchanged.

## v1.0.6 - 2026-10-08

A standard speed test: `./maya.sh --bench` (Windows: `START-MAYA.bat --bench`).

- **`--bench`** measures the installed model on your machine in a few minutes, with Maya stopped: decode on the same
  three questions everywhere (after a warm-up answer) and prefill at 2k and 8k tokens, through the engine the way the
  dashboard starts it. It writes `maya-bench.txt` with the results and the engine's per-token breakdown; `--report`
  includes it - so speed reports from different machines can be compared.
- README: single-GPU speeds (1x Tesla V100 32 GB, 64 GB RAM: decode up to 19 tokens/s, prefill up to 370 tokens/s).

## v1.0.5 - 2026-10-08

Maya-M is out: the larger quant (116 GB), closer to the full model token by token.

- **Maya-M** on Hugging Face (`Maya-M/`): IQ2_S gate/up experts with error-feedback rounding, IQ3_XXS down
  projections, IQ3_S in the most sensitive layers, from Z.ai's FP8 release with the FP8 model's own statistics,
  calibrated toward tool calls and front-end code. Against the FP8 model: 23% lower KL divergence than Maya-S
  (0.329 vs 0.428), the same next token 86.2% of the time (Maya-S 83.3%), and 97.9% of its zero-shot accuracy - the
  same as Maya-S (multiple-choice tasks do not separate the two). Set it up with
  `./setup.sh --setup --model Maya-M` (Windows: `START-MAYA.bat --setup --model Maya-M`); downloads are checked
  against their published sha256. Maya-S stays the default. Results: `bench/results/MAYA-M.md`.
- **Decode:** the dense matrix-vector products run in kernels compiled for their weight type (Q6_K, Q8_0, Q4_K,
  Q5_K) - 10% faster per product, bit-identical results; it shows on cards that hold most experts in VRAM.
- `--model` now takes that download even when an earlier setup used `--gguf-dir`.

## v1.0.4 - 2026-10-08

Faster prefill again (how fast Maya reads your prompt), and more room for experts at long context.

- **Prefill attention on the tensor cores:** the prompt's attention (the absorbed MLA over each token's selected
  positions) now runs on the GPU's tensor cores, with the next positions loaded while the current ones compute - FP16
  operands with F32 accumulation, as flash attention (within ~1e-3 of before). RTX 20-series cards keep the previous
  kernel automatically. Prefill on 2x Tesla V100 32 GB, prompts of 2k / 8k / 16k / 30k tokens: 273 / 428 / 487 / 506
  -> 286 / 469 / 538 / 561 tokens/s (since v1.0.1: +19% / +42% / +56%). On one of those GPUs: 8k-token prompt 226 ->
  243 tokens/s.
- **The attention cache in FP16:** half the memory, so more of the GPU holds experts - at the default 32K context
  0.66 -> 0.47 GB a GPU, at 128K about 0.8 GB more for experts on each GPU (faster decode at long context).
- Quality: the same long texts scored before and after (6,000 tokens read, the next 400 scored) differ by +0.8% in
  likelihood, less than two runs of the same engine differ from each other (+1.4%) - no measurable change.

## v1.0.3 - 2026-10-07

A one-command report for problems and speeds: `./maya.sh --report` (Windows: `START-MAYA.bat --report`).

- **`--report`** writes `maya-report.txt` in the Maya folder: your GPUs (VRAM, driver, PCIe link), CPU, RAM, disks,
  your Maya setup (model, context, GPUs) and the engine log's speed lines - how the model is split across VRAM, RAM and
  the SSD, and where each token's time goes. Attach it when you report a problem or a speed, so the engine can be
  tuned for your machine. Nothing is sent anywhere; your home folder shows as `~` and no API key is included.

## v1.0.2 - 2026-10-07

Faster prefill (how fast Maya reads your prompt): up to 46% on two GPUs and up to 2x on one.

- **Prefill speed:** the experts a prompt needs that are neither in VRAM nor in RAM are read from the SSD ahead of
  time into a deeper buffer (the reader was keeping the NVMe at about a quarter of its speed), the next layer's
  experts are read while the current one computes, and the prompt is cut into bigger pieces on bigger cards (fewer
  times every expert is fetched). Prefill measured on 2x Tesla V100 32 GB with 30 GB RAM, prompts of 2k / 8k / 16k /
  30k tokens: 240 / 331 / 345 / - -> 273 / 428 / 487 / 506 tokens/s. On one of those GPUs: prefill of an 8k-token
  prompt 115 -> 226 tokens/s. Answers are unchanged in quality (the same text, up to rounding).
- **Support Project Maya:** [buymeacoffee.com/peasantsmith](https://buymeacoffee.com/peasantsmith) (README, and the
  Sponsor button on GitHub).
- README: how Maya grew out of Strata; exported chats are named `maya-chat-*.md`.

## v1.0.1 - 2026-10-07

- **Windows (experimental):** `START-MAYA.bat` sets Maya up the way `./maya.sh` does on Linux - Python, the
  engine and the image encoder compiled with Visual Studio 2022 Build Tools and CUDA 12.8, the model download, the
  dashboard. The engine reads the model's experts with unbuffered parallel reads and sizes its pinned RAM to what
  Windows allows (RAM + page file). It compiles on Windows; it has not been run on a Windows PC with an NVIDIA GPU
  yet - tell us how it runs. See README > Windows.
- **Fix:** a second GPU big enough to hold all of its experts (e.g. 64 GB cards) stopped the start with "the pinned
  RAM tier did not allocate".
- **Fix:** temperature 0 is greedy and deterministic again.

## v1.0.0 - 2026-10-07

The first release.

- **Maya-S** (96.5 GB): Project Maya's compact quant of GLM-5.3-Flash, made from Z.ai's FP8 release. It keeps
  97.9% of the FP8 model's zero-shot accuracy (ARC-Easy, ARC-Challenge, HellaSwag, WinoGrande, PIQA).
- The engine: the model's experts tiered across VRAM, pinned RAM and the SSD, one GPU or two that share the layers,
  MTP speculative decoding, a thinking budget, images on demand.
- The installer (`./setup.sh`), the dashboard and the OpenAI / Anthropic compatible API.
