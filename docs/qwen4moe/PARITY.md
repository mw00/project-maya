# Project Maya - qwen4moe

**PARITY.md - the parity inventory of maya-qwen4moe (docs/QWEN4MOE_PLAN.md, section 3C).** Generated: do not edit it by hand. `tools/qwen4/parity_inventory.py` reads the six engines' sources (maya, ds4, mm3, hy4, ik2, ling), `docs/SETTINGS.md` and the branches of `maya.py`, `serve/server.py`, `serve/models.py`, and the rows come from `tools/qwen4/parity_map.json`. After a change to any of them run

    python3 tools/qwen4/parity_inventory.py --write

`--check` (CI runs it through `tools/test_qwen4_parity.py`) fails when an item has no row, a `done` or `partial` row fails its check, or this file is not what `--write` writes.

Statuses: `done` (maya-qwen4moe has it: its flag, key or setting is in `src/qwen4moe` - or the named server file - and its test file exists; the tool checks both), `partial` (part of it, checked the same way), `planned` (in the plan, not built: the plan item), `open` (another engine has it, the plan does not say: the owner decides), `n/a` (not for maya-qwen4moe, with the reason). CUDA, HIP, SYCL and OS say where it is built; "tested on" names the PC (jupiter, sun, uranus: plan section 8) or CI.

## 1. Counts

| | maya | ds4 | mm3 | hy4 | ik2 | ling | distinct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| flags (this tool) | 129 | 56 | 57 | 59 | 24 | 63 | 270 |
| flags (plan 3C) | 129 | 54 | 57 | 48 | 24 | 63 | 264 |
| INFO / STAT keys | 46 | 84 | 39 | 49 | 42 | 48 | 143 |
| GEN keys | 24 | 30 | 18 | 16 | 16 | 18 | 42 |

- ds4: 56 flags here, 54 in the plan.
- hy4: 59 flags here, 48 in the plan.
- distinct flags: 270 here, 264 in the plan.
- docs/SETTINGS.md: 957 rows of its setting tables name a setting (ds4 286, hy4 146, ik2 85, ling 1, maya 258, mm3 45, shared 136); 1 more names none and is not an item (`Models page: Refusal ablation`). 848 of the rows name an environment variable, 98 a flag (both: 5), 16 only a config, request or GEN key. The plan says about 600 engine-setting rows: that is the rows naming a variable (848).
- Branches on a family, an engine_kind or an engine's program name: maya.py 181, serve/server.py 21, serve/models.py 60.

Rows: 131 (done 32, partial 23, planned 35, open 2, n/a 39).

## 2. The rows

| Row | Feature | Engines | Status | maya-qwen4moe | Test | CUDA | HIP | SYCL | OS | Tested on |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ablation` | Refusal ablation: a direction projected out (--ablate, --ablate-default, --ablate-layer, --ablate-scale), per request (GEN ablate), INFO ablate / ablate_default; the server's ABLATE_FAMILIES | maya, ds4, mm3, hy4, ik2 | done | `--ablate`, `--ablate-default`, `--ablate-layer`, `--ablate-scale`, `key:ablate`, `key:ablate_default`, `gen:ablate` | `tests/qwen4moe/test_steer.cpp`, `tests/qwen4moe/gpu/test_steer_dev.cpp`, `serve/test_qwen4moe_models.py`, `tools/test_setup_ablate.py`, `tools/test_setup_qwen4moe.py` | q4_dev_ops::steer (gpu/q4k_elem.h q4k_steer): both writes of every layer, every path (token, verify windows, prompt chunks, --parallel rows) | the same kernels as CUDA (gpu/q4k_elem.h, built for HIP) | sycl/q4s_elem.cpp: the same projection | Linux and Windows (the SYCL backend on Windows 11) | 7 Dec 2026, the shipped direction file: Jupiter V100 32 GB (CUDA sm_70) UD-Q4_K_XL and UD-IQ1_S, Sun Radeon 8065S (HIP gfx1151) UD-IQ1_S, Uranus Arc B580 (SYCL, Windows 11) UD-IQ1_S - tools/ablate_fit.py eval (refusals 99-100% -> 1-2%, verdict ok), the loop check 0/5, and a request without ablate gives the same token ids as no direction file (drafting off on all three, MTP drafting too on Jupiter and Sun) |
| `amd-hip-setup` | The AMD setup with a ROCm older than 7 | - | planned: GPU backend (G12), 3A (AMD HIP: Linux and Windows) and 3B (maya.py: backends, the setup) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `arena-mib` | INFO arena_mib: the RAM pinned for the GPU, for the server's low-RAM warning | maya | planned: GPU backend (G12), 3A (INFO arena_mib) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `bench-lane` | Benchmarks of the CPU lane and the experts (--bench-lane, hy4 --bench-experts, --bench-tokens) | hy4, ling | planned: 3A (Checks and measurements: --bench-lane); the CPU lane's bench exists as its own program (tests/qwen4moe/bench_cpu_lane.cpp, built by cmake/qwen4moe.cmake, run by hand), not as the engines' switch | `file:tests/qwen4moe/bench_cpu_lane.cpp` | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `calibration` | Calibration: the PCIe/CPU split, CPU threads, the draft floor, drafting on/off and the prompt chunk measured per PC and kept in the cal-file; maya.py --calibrate and --speed-calibration per family | maya, ds4, mm3, hy4, ik2, ling | planned: 3A (Calibration: tools/calibrate_qwen4moe.py, without a restart) and 3B (maya.py: calibration reset, --calibrate and --speed-calibration); --cal-file holds today only the --drafting auto record (each choice measured on --draft-ids requests, PROTOCOL.md 8); nothing else is measured | `--cal-file` | - | planned | planned | planned | planned | planned |
| `check-modes` | Engine check modes: --multi-check, --parts-check, --marks-check, --rows-check, --spec-eval, GEN cold=1 | ds4, mm3 | partial: --check-file reads a GGUF file set against tools/qwen4/spec_manifest.json (with --ple, --headers-only, --manifest, --template) and is tested (tests/qwen4moe/test_check_file.cpp); --multi-check, --parts-check, --marks-check, --rows-check, --spec-eval and GEN cold=1 are 3A (Checks and measurements, engine modes), GPU backend (G12) where they read the GPU | `--check-file` | `tests/qwen4moe/test_check_file.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `checkpoints` | Conversation checkpoints of the state, kept with the KV: N kept (--prompt-cache), one every M prompt tokens, one every K written tokens, a root one, the turn token (--turn-token); hy4 --snap-every | maya, hy4 | done | `--prompt-cache`, `env:MAYA_Q4_SNAPSHOTS`, `env:MAYA_Q4_SNAPSHOT_EVERY`, `env:MAYA_Q4_SNAPSHOT_WRITTEN` | `tests/qwen4moe/test_convo.cpp`, `tests/qwen4moe/test_serve.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `control-vectors` | Control vectors on the residual stream, switched per request (--control-vector*, --cvec-*; GEN cvec; INFO cvec) | maya | planned: 3A (control vectors, cvec) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `cpu-lane` | The CPU expert lane: experts the GPUs do not hold computed on the CPU by the engine's own threads (ds4 --threads on\|off, ik2 --threads N, maya's pool); its timings | maya, ds4, mm3, hy4, ik2 | partial: the engine's own CPU compute lane is built (AVX2 / AVX-512 / portable under src/qwen4moe/cpu/, docs/qwen4moe/CPU_LANE.md) and every lane gives the generic lane's bits and q4_ref's, per weight type, for vec_dot, matvec, matmul and the MoE FFN (tests/qwen4moe/test_cpu_lane.cpp, ctest's q4_test_cpu_lane_<type> and its --override runs); experts the GPUs do not hold, computed by the CPU while the GPU runs the rest, and its timings are GPU backend (G12), 3A | `file:src/qwen4moe/q4_backend_cpu.cpp` | `tests/qwen4moe/test_cpu_lane.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `cpu-threads` | The CPU threads the engine computes with (--cpu-threads); INFO cpu_threads | maya, ds4, mm3, hy4, ling | done | `--cpu-threads`, `key:cpu_threads` | `tests/qwen4moe/test_serve.cpp`, `tests/qwen4moe/test_ref.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `cuda-graphs` | CUDA graphs for decode (ling --no-graph; STAT graphs, launches) | maya, ds4, mm3, ik2, ling | planned: GPU backend (G12), 3A (CUDA graphs for decode) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `debug-dumps` | Internal dumps and traces for bisection (maya --dump-layers / --dump-halves / --dump-residual / --dump-final-r / --dump-mixed / --dump-routing, hy4 --trace / --top, ik2 --dump-*) | maya, ds4, mm3, hy4 | n/a: one engine's debug switches; maya-qwen4moe's bisection tools are its oracle tests (Step 1, 3.2) and its log | - | - | - | - | - | - | - |
| `direct-io` | Reading experts from the SSD: direct (unbuffered) reads (ling --direct), the reads in flight | maya, ds4, ling | planned: GPU backend (G12), 3A (direct I/O) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `draft-length` | How long a draft runs: a confidence floor, a cumulative cut, more drafts after a kept streak (--spec, --spec-min-p, --spec-k, hy4 --draft / --draft-floor / --draft-more / --draft-sure / --draft-streak / --draft-trial, ling --draft-cum); INFO spec_min_p | maya, hy4, ik2, ling | partial: the confidence floor (--spec-min-p, GEN spec_min_p, INFO spec_min_p), the joint cut (GEN spec_cum), the drafts offered whatever their confidence (GEN spec_n_min), the inputs one round checks (GEN spec) and an adaptive length are built (test_draft.cpp); the floor learned per PC by calibration: 3A (Draft length adapts, Calibration) | `--spec-min-p`, `key:spec_min_p`, `gen:spec_min_p`, `gen:spec_cum`, `gen:spec_n_min` | `tests/qwen4moe/test_draft.cpp` | CPU reference only: the GPU backends draft nothing yet (backend::draft, 4.1-4.6) | CPU reference only: the GPU backends draft nothing yet (backend::draft, 4.1-4.6) | CPU reference only: the SYCL backend drafts nothing yet (backend::draft, 4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); the hardware harness's row f on a CPU; no test PC yet (Step 9) |
| `draft-stats` | What drafting did, per request (STAT / DONE: drafts kept and offered, rounds, verify time; DP lines) | maya, ds4, mm3, hy4, ik2, ling | partial: per request the DONE's drafts kept / offered and a DP line (ds_* MTP, lk_* lookup, pos=), and STAT draft_rounds, draft_ms, verify_ms with drafting on (test_draft.cpp, the harness's row f); with --parallel above 1 (DP <rid>): 3A (Drafting with --parallel above 1) | `key:draft_rounds`, `key:draft_ms`, `key:verify_ms`, `code:src/qwen4moe/q4_draft.cpp:DP ` | `tests/qwen4moe/test_draft.cpp`, `tools/test_qwen4moe_hw_validate.py` | CPU reference only: the GPU backends draft nothing yet (backend::draft, 4.1-4.6) | CPU reference only: the GPU backends draft nothing yet (backend::draft, 4.1-4.6) | CPU reference only: the SYCL backend drafts nothing yet (backend::draft, 4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); the hardware harness's row f on a CPU; no test PC yet (Step 9) |
| `drafting-mode` | Drafting chosen at the start: --drafting auto\|on\|off (measured on the model's own request ids and kept in the cal-file); INFO spec, drafting, draft | maya, ds4, mm3, hy4, ik2, ling | partial: --drafting auto\|on\|off\|mtp\|lookup\|mtp+lookup is built (INFO spec, mtp, lookup; the stderr line drafting: <choice> - <why>); auto measures every choice on --draft-ids / MAYA_Q4_DRAFT_IDS and keeps the winner in the cal-file. The server does not send draft ids yet, so auto without them is off on the CPU reference: 3A (--drafting auto measured on Qwen4 request ids; PROTOCOL.md 8.1) | `--drafting`, `--draft-ids`, `--cal-file`, `env:MAYA_Q4_DRAFT_IDS`, `key:spec` | `tests/qwen4moe/test_draft.cpp`, `tools/test_qwen4moe_hw_validate.py` | CPU reference only: the GPU backends draft nothing yet (backend::draft, 4.1-4.6) | CPU reference only: the GPU backends draft nothing yet (backend::draft, 4.1-4.6) | CPU reference only: the SYCL backend drafts nothing yet (backend::draft, 4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); the hardware harness's row f on a CPU; no test PC yet (Step 9) |
| `ds4-internals` | maya-ds4's own switches: kernels, launches, streams, tensor-parallel internals, loading, traces | ds4 | n/a: maya-ds4's own kernel, launch, lane and I/O switches (A/B arms, traces, fusions); maya-qwen4moe's kernels are its own (4.1-4.5) and take their own MAYA_Q4_* switches | - | - | - | - | - | - | - |
| `dump-logits` | Logits written to a file (--dump-logits, ling --dump-decode-logits) | maya, ds4, mm3, ik2, ling | done | `--dump-logits` | `tests/qwen4moe/test_serve.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `encode-image` | A picture encoded alone, for its check (--encode-image, --dump-image, --size, ling --vision-dump-emb), and pictures given to a run on the command line (--images) | ds4, mm3, hy4, ling | partial: a picture is encoded and its tensors dumped through the tower's own API (q4_vision.h vision_tower and vision_dump_fn; tests/qwen4moe/test_vision.cpp) and mmi1 picture files are read (vision_read_mmi1); the command-line switches --encode-image, --dump-image, --size and --images are 4.9 | `file:src/qwen4moe/q4_vision.h`, `file:tests/qwen4moe/test_vision.cpp` | `tests/qwen4moe/test_vision.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `end-ids` | The end ids: --eos replaces the set, INFO eos lists it, the answer ends at one | maya, ds4, mm3, hy4, ik2 | done | `--eos`, `key:eos` | `tests/qwen4moe/test_serve.cpp`, `serve/test_qwen4moe_contract.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `engine-name-info` | INFO model=: the model's name sent by the engine | mm3, hy4, ik2, ling | n/a: an INFO model= replaces the server's own model name (PROTOCOL.md section 2); maya-qwen4moe does not send the server's names | - | - | - | - | - | - | - |
| `exl3-internals` | The EXL3 quants' kernel switches (GLM, DeepSeek and MiniMax EXL3 packs) | ds4 | n/a: the EXL3 format's own kernels; maya-qwen4moe reads the GGUF quants (4.1) | - | - | - | - | - | - | - |
| `expert-hot-cache` | The hot cache: experts promoted into VRAM as routing shows them hot, swaps between tiers (--adapt-every, --adapt-swaps, mm3 --no-promote / --promote-lag, ling --no-promo) | maya, ds4, mm3, hy4, ik2, ling | planned: GPU backend (G12), 3A (a hot cache) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `expert-in-place` | Experts read in place from the mmap'd GGUF (--mmap-experts on\|off\|auto, maya's --experts-from-gguf, --resident-cpu-experts) | maya, ds4 | partial: every weight, the experts included, is read in place from the GGUF's mapping on the CPU path (src/qwen4moe/q4_gguf.h mapped_file; tests/qwen4moe/test_gguf.cpp, test_files.cpp); --mmap-experts on\|off\|auto and the choice of what stays resident belong to the expert tiers: GPU backend (G12), 3A | `file:src/qwen4moe/q4_gguf.h` | `tests/qwen4moe/test_gguf.cpp`, `tests/qwen4moe/test_files.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `expert-parallel` | Expert-parallel prefill (ling --ep / --no-ep) | ik2, ling | planned: GPU backend (G12), 3A (Multi-GPU: expert-parallel prefill --ep, as maya-ling) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `expert-profile` | The expert profile: the hot seed loaded at the start, saved as it learns (--expert-profile-save[-every]) and made from a corpus (--profile-run / --profile-out) | maya, ds4, mm3, hy4, ik2, ling | planned: GPU backend (G12), 3A (an expert profile / hot seed; data/expert-profile-qwen4moe.bin from --profile-run / --profile-out, Step 9 row k); --profile is accepted and ignored on the CPU path | `--profile` | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `expert-ram-tier` | The RAM tier: pinned RAM for experts and its caps (--pin-ram-gib, --ram-cap-gib, GLM's --glm-ram-resident / --glm-ram-slack), RAM residency | maya, ds4, mm3, hy4, ik2, ling | planned: GPU backend (G12), 3A (RAM-tier caps --pin-ram-gib, --ram-cap-gib, --expert-vram-gib); the CPU path holds every expert in RAM (INFO ram_slots=experts) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `expert-skip` | Skipping light experts that the SSD or a miss would read (experimental), tuned per request (GEN miss_skip_w, miss_skip_from) | maya, ds4 | planned: GPU backend (G12), 3A (GEN keys: the per-request tuning keys miss_skip_w, miss_skip_from) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `expert-split-gpus` | Experts split across GPUs (maya --expert-cache-device1..3, its placement; ik2 --gpus N); INFO gpus | maya, ik2 | planned: GPU backend (G12), 3A (Multi-GPU: experts split across GPUs, as maya-ik2 does with --gpus N) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `expert-tier-stats` | The expert tiers per request on STAT and DONE: VRAM hits, RAM fetches, disk reads, promotions, the tiers' use (vram_hit ram_fetch disk promo vram_used ram_used ram_gb vram_gb ...) | maya, ds4, mm3, hy4, ik2, ling | partial: DONE's fields 9 and 10 carry the expert-cache hits and lookups and are tested (tests/qwen4moe/test_serve.cpp); STAT's vram_hit, ram_fetch, disk, promo, vram_used and ram_used come with the expert tiers: GPU backend (G12), 3A | `code:src/qwen4moe/q4_serve.cpp:expert_hits` | `tests/qwen4moe/test_serve.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `expert-vram-tier` | Experts in VRAM: how many or what share (--vram-experts, --expert-vram-gib, --expert-cache, --cache-gb, --resident-cap, --staging), placement modes (ling --offload, --mix-k-gpu), the GPU fetch; INFO vram_slots, experts_vram, expert_cache_mib | maya, ds4, mm3, hy4, ik2, ling | planned: GPU backend (G12), 3A (Experts in three tiers, VRAM / RAM / SSD, with a hot cache); --expert-cache is accepted and ignored on the CPU path | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `experts-info` | The expert tiers on INFO: experts, expert_slots (the GPUs'), ram_slots | maya, ds4, mm3, hy4, ik2, ling | done | `key:experts`, `key:expert_slots`, `key:ram_slots` | `tests/qwen4moe/test_serve.cpp` | CPU reference only; CUDA: 4.1-4.6 | CPU reference only; HIP: 4.1-4.6 | CPU reference only; SYCL: 4.7 | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `experts-top-n` | Fewer routed experts than the model's (ds4 --experts N: the router's top N, lossy; mm3's debugging MM3_TOPK) | ds4, mm3 | open: a lossy speed switch of maya-ds4 (a debugging one in maya-mm3); the plan does not say whether maya-qwen4moe offers one | - | - | - | - | - | - | - |
| `fast-prefill-config` | DeepSeek's config switch for its fast prefill ("fast_prefill" / --fast-prefill) | ds4 | n/a: DeepSeek V4's own prompt path (its second half's work skipped); Qwen4 has no such layout | - | - | - | - | - | - | - |
| `glm-pack` | The maya binary's GLM-5.3-Flash pack and its GLM-only switches | maya | n/a: another model (GLM-5.3-Flash) | - | - | - | - | - | - | - |
| `gpu-auto-sort` | GPUs sorted by speed at the start (ling --auto-sort-gpus) | ling | planned: GPU backend (G12), 3A (Multi-GPU: GPU auto-sort) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `gpus` | The GPUs the engine uses (--gpus, ling --device); maya.py's GPU choice per family | ds4, mm3, hy4, ik2, ling | planned: GPU backend (G12), 3A (Multi-GPU: qwen4moe's own --gpus takes the list the setup writes) and 3B; --gpus is accepted and ignored on the CPU path | `--gpus` | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `helper-gpu` | A helper GPU for the experts VRAM leaves over (ds4 MAYA_DS4_HELPER*, GLM's expert helper); its INFO / STAT keys | maya, ds4 | planned: GPU backend (G12), 3A (Mixed vendors: a helper GPU for the experts VRAM leaves over); D3 lets it follow the merge as "not yet" in docs/QWEN4.md | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `hy4-internals` | maya-hy4's own switches | ds4, hy4 | n/a: maya-hy4's own kernel, launch, lane and I/O switches (A/B arms, traces, fusions); maya-qwen4moe's kernels are its own (4.1-4.5) and take their own MAYA_Q4_* switches | - | - | - | - | - | - | - |
| `identity` | Who the engine is on its INFO lines: engine (its version), engine_kind, arch | maya, ds4, mm3, hy4, ik2, ling | done | `key:engine`, `key:engine_kind`, `key:arch` | `tests/qwen4moe/test_serve.cpp`, `serve/test_qwen4moe_contract.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `ik2-internals` | maya-ik2's own switches | ik2 | n/a: maya-ik2's own kernel, launch, lane and I/O switches (A/B arms, traces, fusions); maya-qwen4moe's kernels are its own (4.1-4.5) and take their own MAYA_Q4_* switches | - | - | - | - | - | - | - |
| `ik2-path-info` | ik2's INFO path= key | ik2 | open: ik2 sends INFO path=; neither the plan nor PROTOCOL.md section 2 names it. The owner decides whether maya-qwen4moe sends one | - | - | - | - | - | - | - |
| `ik2-thinking` | Inkling 2's thinking segments (GEN think_after, think_hard, think_open; INFO think) | ik2 | n/a: another model's thinking tokens (Inkling 2) | - | - | - | - | - | - | - |
| `intel-sycl` | Intel Arc (SYCL): the Level Zero runtime, allocations under the 4 GiB limit, the Intel gates and builds in maya.py | maya, ds4, hy4, ik2 | planned: GPU backend (G12), 3A (Intel SYCL), 4.7 (the SYCL builds) and 3B (maya.py, Intel) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `kept-conversations` | Kept conversations: an agent's parent and workers on one model, PAUSE keep, kept on disk at QUIT (size-capped, model-keyed), new conversations behind the same system prompt (prefix keep) | maya, ds4, hy4, ik2, ling | partial: PAUSE keep, conversations set aside in RAM (a count and byte cap, the least recently used given up first) and on disk (a model-keyed file, written at QUIT and read at the next start, a damaged one skipped), and a worker forked from the parent's shared system prompt are built and tested (tests/qwen4moe/test_convo.cpp test_kept / test_pause_keep / test_file); the other engines' knob names (--restore-dir, --restore-dir-max-mb, INFO slot_ram / slot_disk / slot_ram_cap) are not taken - MAYA_Q4_SLOT_KEEP / _CAP / _MIN / _MIB / _FILE / _FILE_MIB are (q4_main.cpp) | `env:MAYA_Q4_SLOT_KEEP`, `env:MAYA_Q4_SLOT_FILE`, `--prompt-cache` | `tests/qwen4moe/test_convo.cpp`, `tests/qwen4moe/test_serve.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `kv-format` | The KV cache format: FP16 / Q8 / FP8 / Q4, rotation, separate K and V formats, auto (--kv, --kv-cache, --kv-rot); INFO kv | maya, ds4, mm3, hy4, ik2, ling | partial: --kv f16\|q8 is accepted and reported (INFO kv, tests/qwen4moe/test_serve.cpp); the CPU reference keeps F32 K/V. The formats themselves (FP16, Q8, FP8, Q4 with rotation, k8v4) and --kv auto need the GPU kernels: GPU backend (G12), 3A (KV and context), 4.1-4.5 | `--kv`, `key:kv` | `tests/qwen4moe/test_serve.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `kv-spill` | The K/V spilled to disk (--kv-spill, --kv-spill-dir) | hy4 | planned: GPU backend (G12), 3A (KV spill to disk) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `kv-streaming` | KV streaming for long contexts: a window of the K/V in VRAM, the rest in pinned RAM (--kv-streaming, --kv-resident); INFO kv_resident, kv_streaming, kv_host_gb | maya, ds4, mm3, hy4, ik2 | planned: GPU backend (G12), 3A (KV streaming for long context); --kv-streaming and --kv-resident are accepted and ignored on the CPU path (q4_main.cpp) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `kv-usage` | The KV cache's size and use per request on STAT / DONE (kv_gb, kv_cap, kv_used) | ik2, ling | partial: STAT kv_used and kv_cap are sent, INFO kv_cap too, and tested (tests/qwen4moe/test_serve.cpp test_watchdog); the server's kv_gb and kv_ctx come from the GPU VRAM log line (PROTOCOL.md 9.3): GPU backend (G12) | `code:src/qwen4moe/q4_serve.cpp:kv_used=`, `key:kv_cap` | `tests/qwen4moe/test_serve.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `late-reserve` | The late reserve: the least free VRAM measured after the memory plan and kept per GPU (MAYA_VRAM_LATE_MB); INFO reserve_short, vram_free_mib | maya, ds4, mm3, hy4 | planned: GPU backend (G12), 3A (Late reserve, in our own code: INFO reserve_short) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `launcher-bench` | maya.py's bench and report per family: the exe, the chat, the model's name, the report | maya, ds4, mm3, hy4, ik2, ling | done | `code:maya.py:bench_chat`, `code:maya.py:bench_model_name` | `tools/test_setup_qwen4moe.py` | n/a (server side) | n/a (server side) | n/a (server side) | Linux: in CI (python job); Windows: not run for Qwen4 yet | Sun (CPU, x86-64) and CI (ubuntu-latest) |
| `launcher-check-pc` | maya.py's check_pc per family (what the PC must have) | maya, ds4, mm3, hy4, ik2, ling | done | `code:maya.py:QWEN4_MIN_CC`, `file:tools/test_setup_qwen4moe.py` | `tools/test_setup_qwen4moe.py` | n/a (server side) | n/a (server side) | n/a (server side) | Linux: in CI (python job); Windows: not run for Qwen4 yet | Sun (CPU, x86-64) and CI (ubuntu-latest) |
| `launcher-other-families` | maya.py's helpers for one other family's setup (hy4, ik2, ling, Qwen3.8, MiniMax quants and places) | maya, mm3, hy4, ik2, ling | n/a: another family's setup detail; maya-qwen4moe's setup is tools/qwen4moe_setup.py (3B) | - | - | - | - | - | - | - |
| `launcher-server-command` | maya.py's server command per family: the model flag, the missing-file check, the drafter named, the start's loading lines | maya, ds4, mm3, hy4, ik2, ling | done | `code:maya.py:q4 = config_family(cfg) ==`, `file:tools/qwen4moe_setup.py` | `tools/test_setup_qwen4moe.py` | n/a (server side) | n/a (server side) | n/a (server side) | Linux: in CI (python job); Windows: not run for Qwen4 yet | Sun (CPU, x86-64) and CI (ubuntu-latest) |
| `launcher-setup` | maya.py's setup per family: the family chosen, its title, set_up_<family>, the Intel gates in the setup, the model option | maya, ds4, mm3, hy4, ik2, ling | done | `code:maya.py:set_up_qwen4moe`, `file:tools/qwen4moe_setup.py` | `tools/test_setup_qwen4moe.py`, `tools/test_maya_models.py` | n/a (server side) | n/a (server side) | n/a (server side) | Linux: in CI (python job); Windows: not run for Qwen4 yet | Sun (CPU, x86-64) and CI (ubuntu-latest) |
| `layer-split` | Layer split across GPUs (--layer-split auto\|<first layers>), a split search, P2P token states; the server adds --layer-split for every family but ik2 and ling | maya, ds4, mm3, hy4, ik2, ling | planned: GPU backend (G12), 3A (Multi-GPU: layer split, the split search, P2P token states); --layer-split is accepted (the server may add it) and unused on the CPU backend | `--layer-split` | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `ling-ab` | ling's start switches (--no-cache-warm) | ling | n/a: one engine's start-up switch (a cache warm-up of its own kernels) | - | - | - | - | - | - | - |
| `logit-bias` | logit_bias per request (also how the server's ignore_eos works); INFO logit_bias | maya, ds4 | done | `gen:logit_bias`, `key:logit_bias` | `tests/qwen4moe/test_sampler.cpp`, `tests/qwen4moe/test_serve.cpp`, `serve/test_qwen4moe_contract.py` | CPU sampler; the GPU sampler: 4.5 | CPU sampler; the GPU sampler: 4.5 | CPU sampler; the GPU sampler: 4.5 / 4.7 | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `logprobs` | Log-probabilities: LP lines with up to N alternatives (GEN logprobs; INFO logprobs) | ds4 | done | `gen:logprobs`, `key:logprobs` | `tests/qwen4moe/test_sampler.cpp`, `tests/qwen4moe/test_serve.cpp` | CPU sampler; the GPU sampler: 4.5 | CPU sampler; the GPU sampler: 4.5 | CPU sampler; the GPU sampler: 4.5 / 4.7 | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `lookup-drafting` | Prompt-lookup / suffix n-gram drafting (--suffix-draft, ling --lookup / --lookahead); INFO lookup | maya, ds4, mm3, hy4, ik2, ling | partial: prompt-lookup drafting (--drafting lookup or mtp+lookup; GEN suffix_draft, lookup_trust; INFO lookup; DP lk_*) on the CPU reference, the same greedy tokens as without drafts (test_draft.cpp); the GPU backends: 3A in 4.1-4.7 | `key:lookup`, `gen:suffix_draft`, `gen:lookup_trust` | `tests/qwen4moe/test_draft.cpp` | CPU reference only: the GPU backends draft nothing yet (backend::draft, 4.1-4.6) | CPU reference only: the GPU backends draft nothing yet (backend::draft, 4.1-4.6) | CPU reference only: the SYCL backend drafts nothing yet (backend::draft, 4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `max-context` | The positions one conversation holds (--max-context, also --ctx); INFO context / ctx | maya, ds4, mm3, hy4, ik2, ling | done | `--max-context`, `--ctx`, `key:context` | `tests/qwen4moe/test_serve.cpp`, `serve/test_qwen4moe_contract.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `maya-internals` | The maya binary's own switches (GLM-5.3 and Qwen3.8 paths): kernels, launches, lanes, prefill paths, I/O, traces | maya | n/a: maya's own kernel, launch, lane and I/O switches (A/B arms, traces, fusions); maya-qwen4moe's kernels are its own (4.1-4.5) and take their own MAYA_Q4_* switches | - | - | - | - | - | - | - |
| `maya-measure` | maya's measurement and A/B switches (--stage-timing, --graph-only, --gpu-only-full, --gpu-stages, --stats, --no-capture, --no-token-graph, --shared-late, --keep-canonical ...) | maya | n/a: one engine's measurement and A/B switches (maya's Qwen3.8 path); maya-qwen4moe's own come with its kernels (Step 4) and its bench (8.3) | - | - | - | - | - | - | - |
| `maya-native` | maya's experimental native CUDA paths for Qwen3.8 (--native, --native-*, --gr-*, --cpu-oracle-q8-0) | maya | n/a: one engine's experimental A/B paths; maya-qwen4moe is written from scratch (plan section 4) | - | - | - | - | - | - | - |
| `mixed-vendors` | Mixed AMD + NVIDIA GPUs (Linux): the HIP build with a CUDA twin, the plan of layers per GPU | maya, ds4 | planned: GPU backend (G12), 3A (Mixed vendors, AMD + NVIDIA, Linux only) and 3B (serve/mixed_gpus.py, mixed_builds); maya.py already names qwen4moe in mixed_family and refuses a mixed build while its two-GPU run is not in | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `mm3-ab` | mm3's A/B switches (--no-fast-decode) | mm3 | n/a: one engine's A/B switch | - | - | - | - | - | - | - |
| `mm3-internals` | maya-mm3's own switches | mm3 | n/a: maya-mm3's own kernel, launch, lane and I/O switches (A/B arms, traces, fusions); maya-qwen4moe's kernels are its own (4.1-4.5) and take their own MAYA_Q4_* switches | - | - | - | - | - | - | - |
| `model-file` | The model read in place from its GGUF (a split model from its first part) | ik2, ling | done | `--model`, `--gguf` | `tests/qwen4moe/test_gguf.cpp`, `tests/qwen4moe/test_model.cpp`, `serve/test_qwen4moe_contract.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `model-info` | Describe the model and the pack without running it (ds4 --pack-info) | ds4 | partial: --info prints what the loader sees and exits (q4_main.cpp); the loader is tested (tests/qwen4moe/test_gguf.cpp, tests/qwen4moe/test_model.cpp) but no test runs --info itself, and the expert profile that --pack-info also shows is the expert-profile row (3A) | `--info` | `tests/qwen4moe/test_model.cpp`, `tests/qwen4moe/test_gguf.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `model-pack` | A converted pack directory as the model (--pack) | maya, ds4, mm3, hy4 | n/a: maya-qwen4moe reads the GGUF in place with --model (plan 5.2); serve/models.py's pack_of takes the in-place GGUF as for ik2 and ling (3B) | - | - | - | - | - | - | - |
| `models-family` | serve/models.py per family: the settings shown and applied, the choices, the description, the trained context, the pack, CONTEXT_TESTED | maya, ds4, mm3, hy4, ik2, ling | done | `code:serve/models.py:qwen4moe`, `file:serve/test_qwen4moe_models.py` | `serve/test_qwen4moe_models.py` | n/a (server side) | n/a (server side) | n/a (server side) | Linux: in CI (python job); Windows: not run for Qwen4 yet | Sun (CPU, x86-64) and CI (ubuntu-latest) |
| `mtp-drafting` | MTP speculative decoding with the model's own head, a verify window of N drafts in one pass (--mtp, --mtp-max-t, --mtp-window, --mtp-check); INFO mtp, mtp_max | maya, hy4, ling | partial: MTP drafting with the model's own block and a verify window (GEN spec, spec_mtp; INFO mtp; DONE / DP drafts), the same greedy tokens as without drafts (test_draft.cpp; the harness's row f, MTP on vs off); on the CPU reference only - the GPU backends: 3A (MTP speculative decoding) in 4.1-4.7; a --mtp-check mode comes with 3A's check modes | `key:mtp`, `gen:spec_mtp`, `gen:spec` | `tests/qwen4moe/test_draft.cpp`, `tools/test_qwen4moe_hw_validate.py` | CPU reference only: the GPU backends draft nothing yet (backend::draft, 4.1-4.6) | CPU reference only: the GPU backends draft nothing yet (backend::draft, 4.1-4.6) | CPU reference only: the SYCL backend drafts nothing yet (backend::draft, 4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); the hardware harness's row f on a CPU; no test PC yet (Step 9) |
| `nc-idx-fast` | NemoChonk Nano's fused index scoring with exact top-k, and the adaptive index stripe across GPUs | - | n/a: maya-nemochonk's own engine path (opt-ins); maya-qwen4moe has its own memory planning | - | - | - | - | - | - | - |
| `nc-idx-pool` | NemoChonk Nano's index pool with host spill, index owner per conversation, load-time KV-stage buffers, workspace sizing, graph cap | - | n/a: maya-nemochonk's own engine path (opt-ins); maya-qwen4moe has its own memory planning | - | - | - | - | - | - | - |
| `nc-iq-dense-tc` | NemoChonk Nano's IQ / K-quant dense matrices on the tensor cores in prompt reading | - | n/a: maya-nemochonk's own engine path (CUDA); maya-qwen4moe has its own | - | - | - | - | - | - | - |
| `nc-kv-host-shared` | NemoChonk Nano's one pinned host K/V copy shared by every TP GPU, fast pinned buffers | - | n/a: maya-nemochonk's own engine path (opt-ins); maya-qwen4moe has its own memory planning | - | - | - | - | - | - | - |
| `nc-kv-stage` | NemoChonk Nano's KV staging: a long prompt chunk's streamed K/V history staged in VRAM (MAYA_NC_KV_STAGE, MAYA_NC_KV_STAGE_ROWS, MAYA_NC_KV_PIECES, MAYA_NC_KV_IDX_HOST) | - | n/a: maya-nemochonk's own prompt path for its sparse attention (a CUDA-only opt-in); maya-qwen4moe has its own KV streaming (kv-streaming) | - | - | - | - | - | - | - |
| `nc-mtp-draft-vocab` | NemoChonk Nano's short output head for the tensor-parallel MTP drafts | - | n/a: maya-nemochonk's own engine path (opt-in, CUDA); maya-qwen4moe has its own | - | - | - | - | - | - | - |
| `nc-parallel-batch` | NemoChonk Nano's --parallel extras: batched TP decode steps, prefill interleave, states before READY, a cap on drafting conversations | - | n/a: maya-nemochonk's own multi-conversation serve loop and TP step (opt-ins); maya-qwen4moe has its own --parallel path | - | - | - | - | - | - | - |
| `nc-prefix-share` | NemoChonk Nano's prefix share across conversations | - | n/a: maya-nemochonk's own engine path (opt-ins); maya-qwen4moe has its own memory planning | - | - | - | - | - | - | - |
| `nc-q8-float` | NemoChonk Nano's Q8_0 dense matrices read with FP32 activations at 1 to 8 rows | - | n/a: maya-nemochonk's own engine path (opt-in, CUDA); maya-qwen4moe has its own | - | - | - | - | - | - | - |
| `nc-reserve-external` | NemoChonk Nano: other programs' VRAM counted inside the load reserve | - | n/a: maya-nemochonk's own engine path (opt-in, CUDA); maya-qwen4moe has its own | - | - | - | - | - | - | - |
| `nc-small-step-kernels` | NemoChonk Nano's decode kernels for steps of 3 to 8 rows (BF16 row groups, routed MXFP4 experts) | - | n/a: maya-nemochonk's own engine path (opt-in, CUDA); maya-qwen4moe has its own | - | - | - | - | - | - | - |
| `nc-ssd-prefill` | NemoChonk Nano SSD-tier prefill acceleration (MAYA_NC_SSD_THREADS, MAYA_NC_SSD_HOST_MOE, MAYA_NC_SSD_PREFETCH) | - | n/a: maya-nemochonk's own SSD-tier expert staging and opt-in prefill acceleration | - | - | - | - | - | - | - |
| `nc-startup` | NemoChonk Nano's faster start: per-GPU upload threads, prefault, background unmap, states while idle, slot check at take-back | - | n/a: maya-nemochonk's own engine path (opt-ins); maya-qwen4moe has its own memory planning | - | - | - | - | - | - | - |
| `nc-think-off` | NemoChonk Nano's opt-in thinking-off prefill for Mistral 5 Nano (MAYA_NC_THINK_OFF) | - | n/a: server-side opt-in for Mistral 5 Nano's chat template (which has no off level); maya-qwen4moe's template has native enable_thinking=false | - | - | - | - | - | - | - |
| `nc-tp-idx0` | NemoChonk Nano's TP sparse index on GPU 0 only, selections broadcast over P2P (MAYA_NC_TP_IDX0) | - | n/a: maya-nemochonk's own sparse indexer under tensor parallel (a CUDA-only opt-in) | - | - | - | - | - | - | - |
| `nc-vision-gpu` | NemoChonk Nano's vision tower GPU choice and picture cache budget (MAYA_NC_VISION_GPU, MAYA_NC_VISION_CACHE_MIB) | - | n/a: maya-nemochonk's own on-demand vision tower and host picture cache | - | - | - | - | - | - | - |
| `numa` | NUMA placement of the CPU lane and its memory | maya, ds4, ik2 | partial: the OS layer reads the host's NUMA nodes, CPU groups and affinity and is tested (tests/qwen4moe/test_os.cpp test_numa / test_groups / test_affinity); nothing places the CPU lane or its memory yet - the layer is not linked into the engine: GPU backend (G12), 3A (NUMA placement) | `file:src/qwen4moe/q4_os.h` | `tests/qwen4moe/test_os.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `other-drafters` | Drafters with their own trained weights: DFlash / DFlash2 (maya), DSpark (ds4, mm3), DFly2 (hy4), ik2's drafter | maya, ds4, mm3, hy4, ik2, ling | n/a: each needs drafter weights trained for its model and none exists for Qwen4 (3A); maya-qwen4moe has the drafting rounds, the DP line's ds_* source and the layer tap (backend::tap_layers / tap_read, on the CPU backend) so that one can be added; INFO dspark, dflash, dfly2 are never written (PROTOCOL.md 8.1); --dflash is taken and ignored (a Models-page config) | - | - | - | - | - | - | - |
| `parallel` | Several conversations at once (--parallel N, READY multi=, GEN rid=); batched rows per part; the server's MAYA_PAR_MAX; maya.py's parallel checks; INFO / STAT active, parallel | maya, ds4, mm3, hy4, ik2, ling | planned: GPU backend (G12), 3A (--parallel, several requests at once; batched rows per part) and 3B (maya.py: parallel); --parallel N is accepted today and runs one conversation (a NOTE says so) | `--parallel` | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `part-server` | A networked part server: layers served by another PC (ds4 --remote-part, --part-from, --part-serve) | ds4 | planned: GPU backend (G12), 3A (Mixed vendors: a networked part server); D3 lets it follow the merge as "not yet" | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `pcie-cpu-split` | The PCIe/CPU split: the share of a missed expert's work the CPU takes, reported (INFO pcie_frac, pcie_share, cpu_experts) and tunable per request | maya, ds4, mm3, ling | planned: GPU backend (G12), 3A (The PCIe/CPU split reported, INFO pcie_frac, and tunable per request) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `ple-ab` | maya's A/B arms and fault injection for its PLE reads | maya | n/a: maya's debug switches (an A/B arm, a fault injection, an ablation) | - | - | - | - | - | - | - |
| `ple-table` | A large per-token table read lazily from the SSD / mmap with a row cache and read-ahead: Qwen4's PLE table (maya --ple-gguf, --ple-io, --ple-row-cache, --ple-inflight); ds4's and hy4's Engram tables are the same kind of table | maya, ds4, hy4 | partial: the PLE (n-gram) table is read from the model's file set - the mapped GGUF, its own file found beside the model or one of its parts - and gives the same logits bit for bit (src/qwen4moe/q4_model.cpp, tests/qwen4moe/test_files.cpp find / good); a lazy row cache with read-ahead over the SSD (--ple-io, --ple-row-cache, --ple-inflight) is GPU backend (G12), 3A | `file:src/qwen4moe/q4_model.cpp` | `tests/qwen4moe/test_files.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `prefill-chunk` | Chunked prefill: prompt tokens per step (--prefill-chunk, --chunk), a PP progress line each, STOP looked at between chunks | maya, ds4, mm3, hy4, ik2, ling | done | `--prefill-chunk`, `--prefill` | `tests/qwen4moe/test_serve.cpp`, `serve/test_qwen4moe_contract.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `prefill-gemm` | The prompt's GEMM backend and its tuning (mm3 --prefill-gemm blas\|hipblaslt\|auto, --prefill-tune; ling --prefill-block) | mm3, ling | planned: GPU backend (G12), 4.1 (our own quantised GEMM / GEMM kernels for the prompt) and 3B (HIP with hipBLASLt, optional) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `prefill-lend` | The prompt path borrows expert-pool room (--prefill auto, MAYA_PREFILL_LEND_PCT); INFO prefill_batched | maya, ds4, hy4, ling | planned: GPU backend (G12), 3A (The prompt path borrows expert-pool room); --prefill here is the chunk size (row prefill-chunk), not GLM's room borrowing | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `prefix-reuse` | Prefix reuse between requests: the positions a prompt shares with the conversation's cache are not read again (DONE reused); maya's switch that turns reuse off so that every prompt is read from token 0 (MAYA_GLM_NO_REUSE) | maya, ds4, mm3, hy4, ik2, ling | partial: prefix reuse is built and reported (DONE reused; tests/qwen4moe/test_serve.cpp test_cache and the contract test) on the restore points of tests/qwen4moe/test_convo.cpp; a switch that turns reuse off for a cold measurement (GEN cold=1) is not built: 3A (Checks and measurements) | `code:src/qwen4moe/q4_serve.cpp:reused` | `tests/qwen4moe/test_serve.cpp`, `serve/test_qwen4moe_contract.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `quality-modes` | Quality measurements against a reference: --ppl, --kld (--kld-save, --kld-topk, --chunks), --score / --write-ref | ds4, mm3, hy4 | planned: GPU backend (G12) where the model is; 3A (--ppl and --kld on the real model in Step 8, against llama.cpp c1ba741d); D3: check modes may follow the merge | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `qwen4-tokenizer` | The tokenizer on the server's side: the qwen4 pre-tokenizer, the prompt memo (MAYA_PROMPT_MEMO) | ds4 | done | `file:serve/qwen4_tokenizer.py`, `code:serve/server.py:load_qwen4_tokenizer` | `serve/test_qwen4_tokenizer.py`, `serve/test_qwen4_tokenizer_load.py` | n/a (server side) | n/a (server side) | n/a (server side) | Linux: in CI (python job); Windows: not run for Qwen4 yet | Sun (CPU, x86-64) and CI (ubuntu-latest) |
| `repeatable` | Repeatable greedy across requests and starts: lane parity (--lane-parity, --repeatable) | maya, ds4, ling | partial: --repeatable is accepted (q4_main.cpp says the CPU backend has one canonical path) and every CPU lane gives the same bits (tests/qwen4moe/test_cpu_lane.cpp, tests/qwen4moe/test_ref.cpp); lane parity between the CPU and the GPU lanes (--lane-parity) is GPU backend (G12), 3A | `--repeatable` | `tests/qwen4moe/test_cpu_lane.cpp`, `tests/qwen4moe/test_ref.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `request-tuning-keys` | The per-request tuning keys calibration measures with (GEN pcie_frac spec_min_p spec_cum suffix_draft lookup_trust cpu_threads read_chunks miss_skip_w miss_skip_from spec spec_n_min) | maya, ds4, mm3, hy4, ik2, ling | partial: the drafting keys spec, spec_n_min, spec_min_p, spec_cum, suffix_draft and lookup_trust are read and checked (a bad value refused; test_draft.cpp); pcie_frac, cpu_threads, read_chunks, miss_skip_w and miss_skip_from are taken and ignored until calibration and the GPU tiers use them: 3A (GEN keys: the per-request tuning keys that calibration measures with) | `gen:spec`, `gen:spec_n_min`, `gen:spec_min_p`, `gen:spec_cum`, `gen:suffix_draft`, `gen:lookup_trust` | `tests/qwen4moe/test_draft.cpp` | CPU reference only: the GPU backends draft nothing yet (backend::draft, 4.1-4.6) | CPU reference only: the GPU backends draft nothing yet (backend::draft, 4.1-4.6) | CPU reference only: the SYCL backend drafts nothing yet (backend::draft, 4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `restore-points` | Restore points inside a prompt and the restore positions the server sends (marks, tail, shared) | ds4, ling | done | `gen:marks`, `gen:tail`, `gen:shared` | `tests/qwen4moe/test_convo.cpp`, `tests/qwen4moe/test_serve.cpp`, `serve/test_qwen4moe_shared.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `room-report` | A room report: where the memory goes (hy4 --room-report; INFO room_*) | hy4 | planned: GPU backend (G12), 3A (Windows: a room report, --room-report) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `sampling` | Sampling per request: temperature, top_p, top_k, min_p, the repeat / frequency / presence penalties over penalty_last_n, seed | maya, ds4, mm3, hy4, ik2, ling | done | `gen:temperature`, `gen:top_p`, `gen:top_k`, `gen:min_p`, `gen:penalty_repeat`, `gen:penalty_freq`, `gen:penalty_present`, `gen:penalty_last_n`, `gen:seed` | `tests/qwen4moe/test_sampler.cpp`, `tests/qwen4moe/test_serve.cpp` | CPU sampler; the GPU sampler: 4.5 | CPU sampler; the GPU sampler: 4.5 | CPU sampler; the GPU sampler: 4.5 / 4.7 | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `serve-own-protocol` | maya-ik2's second serve mode, its own protocol beside the server's | ik2 | n/a: maya-qwen4moe speaks only the server's protocol (docs/qwen4moe/PROTOCOL.md) | - | - | - | - | - | - | - |
| `serve-protocol` | The server's stdio protocol (--serve): INFO, READY, GEN, PP, T, STAT, DONE, ERR, STOP, PAUSE, WRAP and QUIT | maya, ds4, mm3, hy4, ik2, ling | done | `--serve` | `tests/qwen4moe/test_serve.cpp`, `serve/test_qwen4moe_contract.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `server-apis` | The model APIs (OpenAI, Anthropic, Responses, Maya) with streaming, tool calls, stop and the loop guard | maya | done | `file:serve/qwen4moe_chat.py`, `file:serve/qwen4moe_fake_engine.py` | `serve/test_qwen4moe_api.py`, `serve/test_qwen4moe_api_engine.py`, `serve/test_qwen4moe_fragments.py` | n/a (server side) | n/a (server side) | n/a (server side) | Linux: in CI (python job); Windows: not run for Qwen4 yet | Sun (CPU, x86-64) and CI (ubuntu-latest) |
| `server-engine-timing` | The server's timing of an engine: a stalled engine, QUIT's wait, WRAP's, fair slices between conversations (PAUSE) | - | done | `code:serve/server.py:MAYA_ENGINE_QUIT_S`, `code:serve/server.py:MAYA_FAIR_SLICE_S`, `--serve` | `tests/qwen4moe/test_serve.cpp`, `serve/test_qwen4moe_contract.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `server-family` | serve/server.py per family: the hot file of hy4, the --ctx rewrite of ling, child_env's measured files | maya, hy4, ik2, ling | partial: set_context rewrites --max-context, the flag a Qwen4 config carries, so a context change restarts the engine with it, and the dashboard's reload is tested with a fake engine (serve/test_qwen4moe_restart.py); child_env passes no Qwen4 measured files yet and there is no hot file to read: 3B (serve/server.py: child_env with the measured files of 3A's calibration, ctx) | `code:serve/server.py:--max-context` | `serve/test_qwen4moe_restart.py` | n/a (server side) | n/a (server side) | n/a (server side) | Linux: in CI (python job); Windows: not run for Qwen4 yet | Sun (CPU, x86-64) and CI (ubuntu-latest) |
| `server-own` | The server's own settings, the same for every engine: HTTP, the web UI, model management, sensors | maya | n/a: the server's own setting; it does not depend on the engine | - | - | - | - | - | - | - |
| `spec-follow` | Speed A/B of drafting: every request decodes a fixed continuation (maya --spec-follow, --spec-follow-save, --spec-oracle, --spec-corrupt) | maya | n/a: maya's measurement and A/B switches for its own drafting path | - | - | - | - | - | - | - |
| `spec-sampling` | Speculative sampling for sampled requests, and its check (ds4 --sampler-test, ik2 --check-sampling) | maya, ds4, ik2 | done | `--sampler-test` | `tests/qwen4moe/test_draft.cpp` | CPU sampler and CPU drafting only; the GPU backends draft nothing yet (4.1-4.6) | CPU sampler and CPU drafting only; the GPU backends draft nothing yet (4.1-4.6) | CPU sampler and CPU drafting only; the SYCL backend drafts nothing yet (4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `speed-stat` | Decode speed on STAT lines (tok_s, ms_tok) | maya, ds4, mm3, hy4, ik2, ling | done | `key:tok_s`, `key:ms_tok` | `tests/qwen4moe/test_serve.cpp`, `serve/test_qwen4moe_contract.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `ssd-cache` | An SSD cache in RAM for the experts read from the SSD, LRU or LFU (--ssd-cache, --ssd-policy); its hit / miss counts | ds4 | planned: GPU backend (G12), 3A (an SSD cache in RAM with LRU or LFU) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `standalone-run` | A run without the server: a prompt from the command line or a file (--ids, --tokens, --prompt-ids ...), N tokens written, the sampler set by flags | maya, ds4, mm3, hy4, ik2, ling | partial: a one-shot greedy run without the server is built - --ids / --prompt-ids / --tokens, -n / --n-predict, --dump-logits, --repeatable (src/qwen4moe/q4_modes.cpp, q4::run_ids) - and tested through it (tests/qwen4moe/test_serve.cpp test_modes); the other engines' command-line sampler (--temperature, --top-k, --greedy, --seed), --print-text, --no-stop and a text prompt (--prompt) are not, no test runs the binary with --ids, and no plan item names such a run: the owner decides the rest | `--ids`, `--prompt-ids`, `--tokens`, `--n-predict`, `--dump-logits` | `tests/qwen4moe/test_serve.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `starts` | GEN starts=: the answer opens with one of these sequences (the server's required tool call); INFO starts | ik2 | done | `gen:starts`, `key:starts` | `tests/qwen4moe/test_serve.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `stop-ids` | More stop tokens than the end set: GLM's role tokens (MAYA_GLM_ROLE_STOP); for Qwen4 the FIM pad, repo and file-separator ids | maya | done | `gen:stop_ids`, `key:eos` | `tests/qwen4moe/test_serve.cpp`, `serve/test_qwen4moe_think_budget.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `tensor-parallel` | Tensor parallel (--tp N) with a main GPU (--main-gpu) | ds4, mm3, hy4, ik2 | planned: GPU backend (G12), 3A (Multi-GPU: tensor parallel --tp N with --main-gpu) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `thinking-budget` | The thinking budget: think_budget closes the thinking with think_end | maya, ds4, mm3, hy4, ik2, ling | done | `gen:think_budget`, `gen:think_end` | `tests/qwen4moe/test_serve.cpp`, `serve/test_qwen4moe_contract.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: CPU path in CI; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI only (ubuntu-latest, CPU, tiny GGUFs); no test PC yet (Step 9) |
| `thinking-config` | The config's thinking budget and the server's answer reserve ("thinking_budget", MAYA_GLM_THINK_RESERVE, MAYA_GLM_ANSWER_RESERVE) | maya | done | `code:tools/maya_quants.py:default_thinking_budget`, `file:serve/test_glm_answer_reserve.py` | `serve/test_glm_answer_reserve.py`, `serve/test_qwen4moe_api.py` | n/a (server side) | n/a (server side) | n/a (server side) | Linux: in CI (python job); Windows: not run for Qwen4 yet | Sun (CPU, x86-64) and CI (ubuntu-latest) |
| `thinking-levels` | Thinking levels per request ("reasoning_effort": none / low / high / max for Qwen4) | - | done | `file:serve/qwen4moe_chat.py`, `code:serve/web/state.js:qwen4` | `serve/test_qwen4moe_frontend.py`, `serve/test_qwen4moe_think_budget.py` | n/a (server side) | n/a (server side) | n/a (server side) | Linux: in CI (python job); Windows: not run for Qwen4 yet | Sun (CPU, x86-64) and CI (ubuntu-latest) |
| `thinking-soft` | The thinking budget's soft close and the server's stop tables (think_soft, think_stop, think_weak, think_dig); the server's late close of the thinking (MAYA_LATE_CLOSE) | ds4, ik2 | planned: 3A (Thinking budget: think_soft; GEN keys, the union the server writes) - the Qwen4 template joins the server's condition for the stop tables; the server's side is ready (serve/qwen4moe_chat.py engine_soft_closes reads INFO think_soft, serve/test_qwen4moe_think_budget.py) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `unified-memory` | Unified memory (integrated GPUs, Strix Halo, DGX Spark): one pool for experts and system | ds4 | planned: GPU backend (G12), 3A (Unified memory, sized from MemAvailable) | - | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `version-help` | --version and --help | maya, ds4, ling | done | `--version`, `--help` | `serve/test_qwen4moe_contract.py` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64) |
| `vision` | Pictures read by the engine's own tower (--vision, --mmproj, ling --image / --mmi1); INFO vision and the picture geometry; the tower's VRAM lent while a picture is read (vision_room, --vision-gpu) | maya, ds4, mm3, hy4, ik2, ling | partial: the Qwen3-VL tower and the mmproj reader are built on the CPU (src/qwen4moe/q4_vision.cpp, q4_mmproj.cpp) and oracle-tested against libmtmd (tests/qwen4moe/test_vision.cpp); the engine takes no --vision / --mmproj, INFO sends vision=none and GENI is refused (q4_serve.cpp), and the tower's VRAM (vision_room, --vision-gpu) and video are 3A (Vision), 4.9 | `code:src/qwen4moe/q4_vision.h:class vision_tower`, `file:src/qwen4moe/q4_mmproj.cpp` | `tests/qwen4moe/test_vision.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `vision-lend` | VRAM lent to the external maya-vision encoder (INFO vision_lend, VLEND / VRECLAIM) | maya, ling | n/a: maya-qwen4moe's tower is its own (3A Vision); it lends nothing to an external encoder and answers VLEND with ERR (PROTOCOL.md section 2) | - | - | - | - | - | - | - |
| `vram-reserve` | VRAM kept free beside the engine (--reserve-gb, --reserve-mib, --vram-reserve-mib, --vram-reserve-later-mib); maya.py's set_vram_reserve | maya, ds4, mm3, hy4, ling | planned: GPU backend (G12), 3A (VRAM reserve --reserve-gb, set by hand) and 3B (set_vram_reserve); --reserve-gb is accepted and ignored on the CPU path, and maya.py's set_vram_reserve writes it | `--reserve-gb` | - | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | - |
| `watchdog` | A watchdog: a stalled step ends the request instead of hanging (INFO watchdog_s) | maya, ds4, ik2 | done | `key:watchdog_s` | `tests/qwen4moe/test_serve.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |
| `windows-commit` | Windows: the pinned and commit caps reported (INFO gpu_commit_capped_gb, pagefile_hint_gb) | maya, ds4 | partial: the OS layer computes Windows' commit cap and page-file hint and is tested (tests/qwen4moe/test_os.cpp test_commit); the engine sends neither INFO gpu_commit_capped_gb nor pagefile_hint_gb yet (the layer is not linked into it): GPU backend (G12) and the Windows path, 3A | `file:src/qwen4moe/q4_os.cpp` | `tests/qwen4moe/test_os.cpp` | shared code; the CUDA backend is not built yet (4.1-4.6) | shared code; the HIP backend is not built yet (4.1-4.6) | shared code; the SYCL backend is not built yet (4.7) | Linux: the CPU path; Windows: not built yet (2.5 OS layer, 4.8 compile gate) | CI (ubuntu-latest) and Sun (CPU, x86-64); no GPU test yet (Step 9) |

## 3. What each row covers

### ablation

Refusal ablation: a direction projected out (--ablate, --ablate-default, --ablate-layer, --ablate-scale), per request (GEN ablate), INFO ablate / ablate_default; the server's ABLATE_FAMILIES - the direction file: Qwen4-35B-A3B-refusal-direction.gguf (tools/qwen4/download.json "ablate"; fitted on UD-Q4_K_XL at layer 26, maya.ablate.scale 1.75)

- Flags: `--ablate` (maya, ds4, mm3, hy4, ik2), `--ablate-default` (maya, ds4, mm3, hy4, ik2), `--ablate-layer` (maya, ds4, mm3, hy4, ik2), `--ablate-scale` (maya, ds4, mm3, hy4, ik2)
- INFO / STAT keys: `ablate` (maya, ds4, mm3, hy4, ik2), `ablate_default` (maya, ds4, mm3, hy4, ik2)
- GEN keys: `ablate` (maya, ds4, mm3, hy4, ik2)
- docs/SETTINGS.md: 8 rows: `--ablate`, `--ablate, args`, `--ablate-default`, `--ablate-layer`, `--ablate-layer, --ablate`, `--ablate-scale`, `--ablate-scale, --ablate`, `ablate`
- Branches: 4 in `serve/models.py:ablate_args`, `serve/models.py:ablate_choice`

### amd-hip-setup

The AMD setup with a ROCm older than 7

- docs/SETTINGS.md: 1 row: `MAYA_HIP_ALLOW_ROCM6`

### arena-mib

INFO arena_mib: the RAM pinned for the GPU, for the server's low-RAM warning

- INFO / STAT keys: `arena_mib` (maya)

### bench-lane

Benchmarks of the CPU lane and the experts (--bench-lane, hy4 --bench-experts, --bench-tokens)

- Flags: `--bench-experts` (hy4), `--bench-lane` (hy4, ling), `--bench-tokens` (hy4)

### calibration

Calibration: the PCIe/CPU split, CPU threads, the draft floor, drafting on/off and the prompt chunk measured per PC and kept in the cal-file; maya.py --calibrate and --speed-calibration per family

- Flags: `--cal-file` (ling), `--calibrate-decode` (mm3), `--calibrate-prefill` (mm3), `--recalibrate` (ling)
- docs/SETTINGS.md: 1 row: `MAYA_GLM_CPU_CAL`
- Branches: 18 in `maya.py:calibrate_config`, `maya.py:needs_prefill_calibration`, `maya.py:needs_speed_calibration`, `maya.py:speed_calibration_ds4`, `maya.py:speed_calibration`

### check-modes

Engine check modes: --multi-check, --parts-check, --marks-check, --rows-check, --spec-eval, GEN cold=1

- Flags: `--marks-check` (ds4), `--multi-check` (ds4), `--parts-check` (ds4), `--rows-check` (mm3), `--spec-eval` (ds4)
- GEN keys: `cold` (ds4)
- docs/SETTINGS.md: 2 rows: `--spec-eval, --n`, `DS4_ROUND_LOG`

### checkpoints

Conversation checkpoints of the state, kept with the KV: N kept (--prompt-cache), one every M prompt tokens, one every K written tokens, a root one, the turn token (--turn-token); hy4 --snap-every - the knobs are --prompt-cache N and MAYA_Q4_SNAPSHOTS / _MIB / _EVERY / _WRITTEN (q4_main.cpp), not the other engines' flag spellings; the root point and the turn token come from the model (q4_convo.h turn_id) rather than --turn-token

- Flags: `--decode-cache-every` (maya), `--prompt-cache` (maya), `--prompt-cache-every` (maya), `--prompt-cache-root` (maya), `--snap-every` (hy4), `--turn-token` (maya)
- docs/SETTINGS.md: 4 rows: `--snap-every`, `MAYA_GLM_CKPTS, MAYA_GLM_CKPT_EVERY`, `MAYA_GLM_MULTI_CKPTS`, `MAYA_GLM_SNAP_GEN`

### control-vectors

Control vectors on the residual stream, switched per request (--control-vector*, --cvec-*; GEN cvec; INFO cvec)

- Flags: `--control-vector` (maya), `--control-vector-layer-range` (maya), `--control-vector-scaled` (maya), `--cvec-dir` (maya), `--cvec-mode` (maya)
- INFO / STAT keys: `cvec` (maya)
- GEN keys: `cvec` (maya)

### cpu-lane

The CPU expert lane: experts the GPUs do not hold computed on the CPU by the engine's own threads (ds4 --threads on\|off, ik2 --threads N, maya's pool); its timings

- Flags: `--no-host-worker` (maya), `--no-pool` (maya), `--pool-workers` (maya), `--threads` (ds4, ik2)
- INFO / STAT keys: `cpu` (ds4, mm3, hy4, ik2), `cpu_n` (ds4), `lane` (ik2), `pool_workers` (maya)
- docs/SETTINGS.md: 29 rows: `HY4_LANE_NT`, `HY4_LANE_PIN_CALLER`, `HY4_LANE_RESERVE, HY4_LANE_RESERVE_CORES`, `HY4_LANE_SMALL_FAST`, `HY4_LANE_SPIN_US`, `HY4_LANE_WAITS`, `HY4_LANE_WARM`, `HY4_LANE_WAVE`, `IK2_CPU`, `IK2_LANE`, `IK2_LANE_ROWS`, `IK2_LANE_TUNE`, `IK2_LANE_WAIT`, `MAYA_DS4_CPU_LANE`, `MAYA_DS4_CPU_LANE_CPUS`, `MAYA_DS4_CPU_PREPARE_ROWS`, `MAYA_DS4_CPU_W16`, `MAYA_DS4_LANE_SPIN_US`, `MAYA_EXL3_AVX2_SHUF`, `MAYA_EXL3_NO_VBMI2`, `MAYA_GLM_CPU_CONCURRENT`, `MAYA_GLM_CPU_LANE`, `MAYA_GLM_CPU_LANE<n>`, `MAYA_GLM_CPU_LANE_MAX`, `MAYA_GLM_CPU_PIN`, `MAYA_GLM_CPU_PIN_1S`, `MAYA_GLM_CPU_SHARED`, `MAYA_GLM_LANE_CPUS<n>`, `MAYA_GLM_POOL_CPUS, MAYA_GLM_SVC_CPUS<n>`

### cpu-threads

The CPU threads the engine computes with (--cpu-threads); INFO cpu_threads - the thread count reaches the CPU path from the options and INFO cpu_threads is checked (tests/qwen4moe/test_serve.cpp), the same logits at any thread count by tests/qwen4moe/test_ref.cpp; --cpu-threads itself is run by no test

- Flags: `--cpu-threads` (ds4, mm3, hy4, ling)
- INFO / STAT keys: `cpu_threads` (maya, ds4, mm3, ling)
- docs/SETTINGS.md: 4 rows: `--cpu-threads`, `--cpu-threads`, `--cpu-threads, args`, `MAYA_Q4_POOL_SPIN_US`

### cuda-graphs

CUDA graphs for decode (ling --no-graph; STAT graphs, launches)

- Flags: `--graphs-check` (ds4), `--no-graph` (ling)
- INFO / STAT keys: `graphs` (ling), `launches` (ling)
- docs/SETTINGS.md: 3 rows: `IK2_GRAPH`, `MAYA_MM3_GRAPH`, `graphs`

### debug-dumps

Internal dumps and traces for bisection (maya --dump-layers / --dump-halves / --dump-residual / --dump-final-r / --dump-mixed / --dump-routing, hy4 --trace / --top, ik2 --dump-*)

- Flags: `--dump-final-r` (maya), `--dump-halves` (maya), `--dump-layers` (maya), `--dump-mixed` (maya), `--dump-residual` (maya), `--dump-routing` (maya), `--top` (hy4), `--trace` (hy4), `--verbose` (ds4, mm3, hy4)
- docs/SETTINGS.md: 1 row: `--dump-routing`

### direct-io

Reading experts from the SSD: direct (unbuffered) reads (ling --direct), the reads in flight

- Flags: `--direct` (ling), `--no-direct` (ling)
- docs/SETTINGS.md: 6 rows: `DS4_COPY_DIRECT`, `DS4_COPY_DROP_CACHE`, `MAYA_DS4_LOAD_DROP_CACHE`, `MAYA_EXPERT_STAGERS`, `MAYA_GLM_DISK_READERS`, `MAYA_GLM_DROP_CACHE`

### draft-length

How long a draft runs: a confidence floor, a cumulative cut, more drafts after a kept streak (--spec, --spec-min-p, --spec-k, hy4 --draft / --draft-floor / --draft-more / --draft-sure / --draft-streak / --draft-trial, ling --draft-cum); INFO spec_min_p

- Flags: `--draft` (hy4), `--draft-cum` (ling), `--draft-floor` (hy4, ling), `--draft-more` (hy4), `--draft-streak` (hy4), `--draft-sure` (hy4), `--draft-trial` (hy4), `--spec` (maya), `--spec-k` (ling), `--spec-min-p` (maya)
- INFO / STAT keys: `spec_min_p` (maya)
- docs/SETTINGS.md: 12 rows: `--draft`, `--draft-floor`, `--draft-more`, `--draft-streak`, `--draft-sure`, `--spec`, `--spec`, `--spec-min-p`, `IK2_DRAFT_ADAPT, IK2_DRAFT_PROBE, IK2_DRAFT_PROBE_W, IK2_DRAFT_DECAY, IK2_DRAFT_POS_DECAY, IK2_DRAFT_POLICY`, `IK2_DRAFT_CONF, IK2_DRAFT_REST`, `IK2_DRAFT_WIDTH`, `MAYA_NC_DRAFT_PROG_CONF`

### draft-stats

What drafting did, per request (STAT / DONE: drafts kept and offered, rounds, verify time; DP lines)

- INFO / STAT keys: `draft_acc` (maya, ds4, mm3, hy4, ik2, ling), `draft_ms` (ds4, ik2, ling), `draft_off` (maya, ds4, mm3, hy4, ik2, ling), `draft_rounds` (ds4, ik2, ling), `drafts` (ds4, mm3, hy4), `verify_ms` (ds4, ik2, ling)

### drafting-mode

Drafting chosen at the start: --drafting auto\|on\|off (measured on the model's own request ids and kept in the cal-file); INFO spec, drafting, draft

- Flags: `--drafting` (hy4, ik2, ling)
- INFO / STAT keys: `draft` (hy4), `drafting` (ik2), `spec` (maya, ling)
- Branches: 14 in `maya.py:hy4_both_drafters`, `maya.py:hy4_engine_drafting`, `maya.py:keep_drafting`, `maya.py:set_drafting`, `serve/server.py:speculation_modes`

### ds4-internals

maya-ds4's own switches: kernels, launches, streams, tensor-parallel internals, loading, traces

- docs/SETTINGS.md: 156 rows: `DS4_AI_RUN`, `DS4_AR_F16`, `DS4_AR_HOST_PIN`, `DS4_AR_P2P`, `DS4_AR_ZC_BLOCKS`, `DS4_ATTN_SM120A`, `DS4_CHUNK_AUTO`, `DS4_CHUNK_AUTO_MIN`, `DS4_CHUNK_GFX11`, `DS4_CHUNK_PER_GROUP`, `DS4_COPY_FAIR`, `DS4_COPY_HOST`, `DS4_COPY_PIN`, `DS4_DUMP_ACC`, `DS4_EG_Q8`, `DS4_EG_TP`, `DS4_FAST_IQ1S, DS4_FAST_IQ1M, DS4_FAST_IQ2XXS`, `DS4_FLOW_COPY_DMA`, `DS4_FUSED_MOE_ACC`, `DS4_GATE_BLAS`, `DS4_HC_BF16`, `DS4_HC_INV_REUSE`, `DS4_INDEX_SM120A`, `DS4_INDEX_TC`, `DS4_INDEX_TC_GFX12`, `DS4_IO_IOCP`, `DS4_IO_QD`, `DS4_IO_QD_PRE`, `DS4_IQ1M_PDEP`, `DS4_IQ1_PDEP`, `DS4_IQ512`, `DS4_LAND`, `DS4_MOE_SLAB_AR`, `DS4_MOE_T1_OL`, `DS4_MTP_GRAPH`, `DS4_MX_FAST_FMA`, `DS4_MX_FMA_UNGUARDED`, `DS4_MX_FMA_VERIFY`, `DS4_MX_SSSE3`, `DS4_PEER_AR_PROBE_MS`, `DS4_PIN_HEADROOM_GB`, `DS4_PREFILL_CPU_EXPERTS`, `DS4_PREROT_DOWN`, `DS4_PUB_FOLD`, `DS4_RHELPER_OVERLAP`, `DS4_RHELPER_PMIN`, `DS4_RING_MB`, `DS4_ROUTER_ROWS`, `DS4_ROUTE_WARP`, `DS4_RUN_POLL_MS`, `DS4_SFX_EXT`, `DS4_STREAM_ONE_WARM`, `DS4_STREAM_PRIO`, `DS4_STREAM_SLOTS`, `DS4_STREAM_TIE`, `DS4_STREAM_TOKEN_AB`, `DS4_STREAM_WIN`, `DS4_STREAM_ZC`, `DS4_STREAM_ZC_ALL`, `DS4_STREAM_ZC_NOWAIT`, `DS4_TP_ROT_BAL`, `DS4_TP_SHARES`, `DS4_TP_UNEVEN_HEADS`, `DS4_TREE_SPEC`, `DS4_TURN_TRACE`, `DS4_UNPACK_SM120A`, `DS4_XFER_TIMEOUT_S`, `DS4_YOCO_CACHE`, `MAYA_DS4_AR2`, `MAYA_DS4_AR2_DECODE`, `MAYA_DS4_ARENA_THP`, `MAYA_DS4_AR_POST`, `MAYA_DS4_ATTN_PF`, `MAYA_DS4_BAR1_GB`, `MAYA_DS4_BATCH_MARKED_TAIL`, `MAYA_DS4_BF16_ROWS`, `MAYA_DS4_BF16_TC`, `MAYA_DS4_COPY_HUGETLB`, `MAYA_DS4_COPY_PART_MIN`, `MAYA_DS4_COPY_PIN_RO`, `MAYA_DS4_COPY_ROOM`, `MAYA_DS4_DECODE_TRIM`, `MAYA_DS4_DENSE_REQ`, `MAYA_DS4_DENSE_REQ_MATCH`, `MAYA_DS4_DSPARK_AUTO_YIELD`, `MAYA_DS4_ENGRAM_PIN_THREADS`, `MAYA_DS4_EXL3_LEND`, `MAYA_DS4_EXPERT_MMQ`, `MAYA_DS4_EXPERT_MMQ_MIN`, `MAYA_DS4_FAT_MXFP4`, `MAYA_DS4_FIN_FOLD`, `MAYA_DS4_FLOW_AR_DMA`, `MAYA_DS4_FLOW_DOWN_PART`, `MAYA_DS4_FLOW_DOWN_SHARE`, `MAYA_DS4_FLY_MIN_P`, `MAYA_DS4_FLY_STATS`, `MAYA_DS4_FLY_TOPK`, `MAYA_DS4_FLY_WINDOW`, `MAYA_DS4_GRAPHS`, `MAYA_DS4_GRAPHS_DEBUG`, `MAYA_DS4_GRAPHS_FUSE`, `MAYA_DS4_HC_FUSE`, `MAYA_DS4_HC_MIX_SPLIT`, `MAYA_DS4_HC_MSN`, `MAYA_DS4_HEAD_COLS`, `MAYA_DS4_HIP_PEER_AR`, `MAYA_DS4_HIP_PEER_AR_DECODE`, `MAYA_DS4_HOST_FREE_TP`, `MAYA_DS4_INDEX_TC_MIN_N`, `MAYA_DS4_INTEL_MV_Q6K`, `MAYA_DS4_IQ_PERSIST`, `MAYA_DS4_IQ_PERSIST_PER`, `MAYA_DS4_KV_ONE`, `MAYA_DS4_LANE_PAR_QUANT`, `MAYA_DS4_LAST_WINDOW`, `MAYA_DS4_LATE_POST`, `MAYA_DS4_LOAD_INTERLEAVE`, `MAYA_DS4_LOAD_THREADS`, `MAYA_DS4_LT_STORE`, `MAYA_DS4_MOE_LATE_PART`, `MAYA_DS4_MTP_QUANT, DS4_MTP_QUANT`, `MAYA_DS4_MULTI_ATTN`, `MAYA_DS4_PARALLEL_LOOKUP`, `MAYA_DS4_PEER_VMM`, `MAYA_DS4_PREFILL_FUSED`, `MAYA_DS4_PROMPT_F16`, `MAYA_DS4_PROMPT_F16_CHECK`, `MAYA_DS4_PROMPT_PICK`, `MAYA_DS4_PROMPT_WARM`, `MAYA_DS4_Q8MV_TC`, `MAYA_DS4_Q8_BATCH`, `MAYA_DS4_Q8_CHECK`, `MAYA_DS4_Q8_SHARE`, `MAYA_DS4_READAHEAD_PICKED`, `MAYA_DS4_REUSE_CHECK`, `MAYA_DS4_RHELPER_TP`, `MAYA_DS4_ROUTER_BF16`, `MAYA_DS4_ROUTER_CHECK`, `MAYA_DS4_ROUTE_FUSE`, `MAYA_DS4_ROUTE_PRIOR, DS4_ROUTE_PRIOR`, `MAYA_DS4_SERVICE_DEEP_S`, `MAYA_DS4_SERVICE_IDLE_MS`, `MAYA_DS4_SERVICE_NAP_US`, `MAYA_DS4_SERVICE_SLEEP_MS`, `MAYA_DS4_SETTLE_MS`, `MAYA_DS4_SKIP_KEEP_MIN`, `MAYA_DS4_SKIP_TOPP`, `MAYA_DS4_SPEC_HEAD`, `MAYA_DS4_STREAM`, `MAYA_DS4_TP_BORROW`, `MAYA_DS4_TP_CHECK`, `MAYA_DS4_TP_ERROR`, `MAYA_DS4_TP_GGUF_UNEVEN`, `MAYA_DS4_TRUNK_HOST_TIMING`, `MAYA_DS4_X_EARLY`, `MAYA_TURN_TRACE`

### dump-logits

Logits written to a file (--dump-logits, ling --dump-decode-logits) - a one-shot run writes every logit row it picks from (an 8-byte header, then int32 rows), tested through q4::run_ids (tests/qwen4moe/test_serve.cpp test_modes); the binary's --dump-logits is run by no test

- Flags: `--dump` (ik2), `--dump-decode-logits` (ling), `--dump-logits` (maya, ds4, mm3)
- docs/SETTINGS.md: 1 row: `MAYA_GLM_DUMP_LOGITS`

### encode-image

A picture encoded alone, for its check (--encode-image, --dump-image, --size, ling --vision-dump-emb), and pictures given to a run on the command line (--images)

- Flags: `--dump-image` (ds4, mm3, hy4), `--encode-image` (ds4, mm3, hy4), `--images` (ds4, mm3, hy4), `--size` (ds4, mm3, hy4), `--vision-dump-emb` (ling)
- docs/SETTINGS.md: 1 row: `--images`

### end-ids

The end ids: --eos replaces the set, INFO eos lists it, the answer ends at one - CI checks the end set and INFO eos through serve_options (test_serve.cpp); --eos itself is run only by the opt-in contract test

- Flags: `--eos` (ds4, mm3, hy4, ik2), `--eos-ids` (maya), `--stop-eos` (maya)
- docs/SETTINGS.md: 1 row: `--eos`

### engine-name-info

INFO model=: the model's name sent by the engine

- INFO / STAT keys: `model` (mm3, hy4, ik2, ling)

### exl3-internals

The EXL3 quants' kernel switches (GLM, DeepSeek and MiniMax EXL3 packs)

- docs/SETTINGS.md: 25 rows: `EXL3_WMMA`, `EXL3_WMMA_GEMM`, `EXL3_WMMA_GEMM_NR`, `EXL3_WMMA_GFX12`, `EXL3_WMMA_GFX950`, `EXL3_WMMA_MV`, `EXL3_WMMA_MV_MIN_BLOCKS`, `EXL3_WMMA_ROWS`, `EXL3_WMMA_SHAPE`, `MAYA_EXL3_GU_SPLIT`, `MAYA_EXL3_GU_X16`, `MAYA_EXL3_HIP_SCALAR_DOWN_MIN_ROWS`, `MAYA_EXL3_HIP_SCALAR_GU_MIN_ROWS`, `MAYA_EXL3_HIP_SCALAR_ROWS`, `MAYA_EXL3_K6_KCOOP`, `MAYA_EXL3_MV12_MINB5`, `MAYA_EXL3_MV12_OCC`, `MAYA_EXL3_MV12_OPT`, `MAYA_EXL3_MV8_ZB`, `MAYA_EXL3_TC_COMPACT`, `MAYA_EXL3_TC_F16_ACC`, `MAYA_EXL3_TC_GU_BM64_F16`, `MAYA_EXL3_TC_GU_MAX_BM, MAYA_EXL3_TC_DOWN_MAX_BM, MAYA_EXL3_TC_BM`, `MAYA_EXL3_WIN_TOK`, `MAYA_EXL3_WMMA`

### expert-hot-cache

The hot cache: experts promoted into VRAM as routing shows them hot, swaps between tiers (--adapt-every, --adapt-swaps, mm3 --no-promote / --promote-lag, ling --no-promo)

- Flags: `--adapt-every` (maya), `--adapt-swaps` (maya), `--no-promo` (ling), `--no-promote` (mm3), `--promote-lag` (mm3)
- docs/SETTINGS.md: 17 rows: `DS4_RECENT`, `HY4_HOT, HY4_HOT_SWAPS, HY4_HOT_FILE, HY4_HOT_LEARN`, `IK2_HOT, IK2_HOT_FILE, IK2_HOT_HORIZON, IK2_HOT_SWAPS, IK2_HOT_MIN_MS, IK2_HOT_LOG`, `IK2_HOT_POOL`, `IK2_RECENT`, `IK2_RECENT_PCT`, `MAYA_DS4_COPY_SWAP`, `MAYA_DS4_COPY_SWAP_EVERY`, `MAYA_DS4_COPY_SWAP_MARGIN`, `MAYA_DS4_RECENT_FIT`, `MAYA_GLM_PROMOTE`, `MAYA_GLM_PROMOTE_FILL`, `MAYA_GLM_PROMOTE_MIN`, `MAYA_GLM_VRAM_EVICT`, `MM3_PROMOTE`, `promote_min`, `vram_evict`

### expert-in-place

Experts read in place from the mmap'd GGUF (--mmap-experts on\|off\|auto, maya's --experts-from-gguf, --resident-cpu-experts)

- Flags: `--experts-from-gguf` (maya), `--mmap-experts` (maya, ds4), `--resident-cpu-experts` (maya)
- docs/SETTINGS.md: 3 rows: `--experts-from-gguf`, `MAYA_DS4_INPLACE_TRIM_GB`, `MAYA_DS4_INPLACE_TRIM_MS`

### expert-parallel

Expert-parallel prefill (ling --ep / --no-ep)

- Flags: `--ep` (ling), `--no-ep` (ling)
- docs/SETTINGS.md: 2 rows: `IK2_EP`, `IK2_EP_SPLIT`

### expert-profile

The expert profile: the hot seed loaded at the start, saved as it learns (--expert-profile-save[-every]) and made from a corpus (--profile-run / --profile-out)

- Flags: `--expert-profile` (maya, ds4, mm3), `--expert-profile-save` (maya), `--expert-profile-save-every` (maya), `--no-profile` (ling), `--profile` (mm3, hy4, ling), `--profile-out` (ds4, mm3, hy4, ling), `--profile-readonly` (ds4), `--profile-run` (ds4)
- docs/SETTINGS.md: 12 rows: `--expert-profile`, `--expert-profile`, `--expert-profile-save`, `--profile`, `--profile`, `--profile-out`, `--profile-out`, `--profile-readonly`, `--profile-run`, `IK2_WARM`, `MAYA_GLM_PROFILE_WEIGHT`, `MAYA_GLM_USAGE`
- Branches: 1 in `maya.py:add_profile`

### expert-ram-tier

The RAM tier: pinned RAM for experts and its caps (--pin-ram-gib, --ram-cap-gib, GLM's --glm-ram-resident / --glm-ram-slack), RAM residency

- Flags: `--glm-ram-resident` (maya), `--glm-ram-slack` (maya), `--no-pin-pool` (mm3), `--pin-ram-gib` (ling), `--ram-cap-gib` (ling)
- INFO / STAT keys: `ram_experts` (ds4)
- docs/SETTINGS.md: 16 rows: `DS4_RAM_MARGIN_GB`, `DS4_REQUIRE_ALL_RAM`, `HY4_RAM_HEADROOM_GB`, `IK2_HEADROOM_MB`, `IK2_PIN_CAP_GB, IK2_PIN_CHUNK_MB, IK2_PIN_ROOM_MB`, `MAYA_DS4_PIN_BY_NEED`, `MAYA_DS4_PIN_GB`, `MAYA_DS4_PIN_LAST`, `MAYA_DS4_PIN_ROOM_GB`, `MAYA_EXPERT_HEADROOM_GB`, `MAYA_EXPERT_RAM_GB`, `MAYA_GLM_PIN_ROOM_MB`, `MAYA_GLM_RAM_BALANCED`, `MAYA_GLM_RAM_GB`, `MAYA_GLM_RAM_HEADROOM_GB`, `MAYA_GLM_RAM_RESIDENT`

### expert-skip

Skipping light experts that the SSD or a miss would read (experimental), tuned per request (GEN miss_skip_w, miss_skip_from)

- INFO / STAT keys: `skip_on` (ds4), `skipped` (ds4)
- docs/SETTINGS.md: 11 rows: `MAYA_DS4_DISK_SKIP_AUTO`, `MAYA_DS4_DISK_SKIP_FROM`, `MAYA_DS4_DISK_SKIP_TO`, `MAYA_DS4_DISK_SKIP_W`, `MAYA_DS4_RAM_SKIP_W`, `MAYA_DS4_RESIDENT_TOPK, MAYA_DS4_RESIDENT_SKIP_W`, `MAYA_GLM_DISK_SKIP_W, MAYA_GLM_DISK_SKIP_FROM`, `MAYA_GLM_MISS_SKIP_W, MAYA_GLM_MISS_SKIP_FROM`, `MAYA_GLM_RESIDENT_SKIP`, `MAYA_GLM_RESIDENT_TOPK, MAYA_GLM_RESIDENT_SKIP_W`, `MAYA_GLM_SKIP_EMPTY`

### expert-split-gpus

Experts split across GPUs (maya --expert-cache-device1..3, its placement; ik2 --gpus N); INFO gpus

- Flags: `--expert-cache-device1` (maya), `--expert-cache-device2` (maya), `--expert-cache-device3` (maya), `--expert-cache-remote-placement` (maya)
- INFO / STAT keys: `gpus` (ik2)

### expert-tier-stats

The expert tiers per request on STAT and DONE: VRAM hits, RAM fetches, disk reads, promotions, the tiers' use (vram_hit ram_fetch disk promo vram_used ram_used ram_gb vram_gb ...) - PROTOCOL.md 10.3 lists the STAT tier keys

- INFO / STAT keys: `ahead_hit` (ds4), `ahead_pf` (ds4), `disk` (maya, ds4, ik2, ling), `disk_gb` (maya, ds4, mm3), `disk_mb` (ds4), `promo` (maya, ds4, mm3, ik2, ling), `ram` (ds4), `ram_fetch` (maya, ds4, ik2, ling), `ram_gb` (maya, ds4, mm3, ik2, ling), `ram_kind` (ds4), `ram_used` (maya, ds4, mm3, ik2, ling), `ssd_gb` (ling), `ssd_slots` (ling), `vram_gb` (maya, ds4, mm3, hy4, ik2, ling), `vram_hit` (maya, ds4, mm3, hy4, ik2, ling), `vram_used` (maya, ds4, mm3, ik2, ling)

### expert-vram-tier

Experts in VRAM: how many or what share (--vram-experts, --expert-vram-gib, --expert-cache, --cache-gb, --resident-cap, --staging), placement modes (ling --offload, --mix-k-gpu), the GPU fetch; INFO vram_slots, experts_vram, expert_cache_mib

- Flags: `--cache-gb` (mm3, ik2), `--expert-cache` (maya), `--expert-cache-per-layer` (maya), `--expert-vram-gib` (ling), `--gpu-fetch` (hy4), `--mix-k-gpu` (ling), `--no-expert-cache` (ds4), `--offload` (ling), `--resident-cap` (mm3), `--staging` (mm3), `--vram-experts` (ds4, hy4)
- INFO / STAT keys: `expert_cache_mib` (maya, ling), `experts_vram` (mm3), `vram_slots` (maya, hy4, ling)
- docs/SETTINGS.md: 10 rows: `--cache-gb`, `--expert-cache`, `--expert-cache`, `--expert-cache`, `--resident-cap`, `--staging`, `--vram-experts`, `HY4_FETCH, --gpu-fetch`, `IK2_TIER_ORDER`, `IK2_VRAM_GB`

### experts-info

The expert tiers on INFO: experts, expert_slots (the GPUs'), ram_slots - the CPU path holds every expert in RAM: expert_slots=0 ram_slots=experts

- INFO / STAT keys: `expert_slots` (maya, ds4, mm3, hy4, ling), `experts` (maya, mm3, hy4, ik2, ling), `ram_slots` (maya, mm3, ling)

### experts-top-n

Fewer routed experts than the model's (ds4 --experts N: the router's top N, lossy; mm3's debugging MM3_TOPK)

- Flags: `--experts` (ds4)
- docs/SETTINGS.md: 1 row: `MM3_TOPK`

### fast-prefill-config

DeepSeek's config switch for its fast prefill ("fast_prefill" / --fast-prefill)

- docs/SETTINGS.md: 4 rows: `"fast_prefill", --fast-prefill`, `DS4_YOCO_FLOW`, `MAYA_DS4_PROMPT_SKIP`, `MAYA_DS4_YOCO_TP`

### glm-pack

The maya binary's GLM-5.3-Flash pack and its GLM-only switches

- Flags: `--glm-pack` (maya)

### gpu-auto-sort

GPUs sorted by speed at the start (ling --auto-sort-gpus)

- Flags: `--auto-sort-gpus` (ling), `--no-auto-sort-gpus` (ling)

### gpus

The GPUs the engine uses (--gpus, ling --device); maya.py's GPU choice per family

- Flags: `--device` (ling), `--gpus` (ds4, mm3, hy4, ik2, ling)
- docs/SETTINGS.md: 1 row: `--gpus`
- Branches: 5 in `maya.py:choose_gpus`

### helper-gpu

A helper GPU for the experts VRAM leaves over (ds4 MAYA_DS4_HELPER*, GLM's expert helper); its INFO / STAT keys

- INFO / STAT keys: `helper` (ds4), `helper_allocated_bytes` (ds4), `helper_dead` (ds4), `helper_fb` (ds4), `helper_gpu` (ds4), `helper_held` (ds4), `helper_ms` (ds4), `helper_slots` (ds4)
- docs/SETTINGS.md: 26 rows: `MAYA_DS4_FLOW_HELPER`, `MAYA_DS4_FLOW_HELPER_CHECK`, `MAYA_DS4_HELPER`, `MAYA_DS4_HELPER_CHECK`, `MAYA_DS4_HELPER_DRAFT`, `MAYA_DS4_HELPER_EXL3`, `MAYA_DS4_HELPER_GB`, `MAYA_DS4_HELPER_RECENT`, `MAYA_DS4_HELPER_RECENT_FILLS`, `MAYA_DS4_HELPER_RECENT_NEED`, `MAYA_DS4_HELPER_RECENT_WIN`, `MAYA_DS4_HELPER_SHARED`, `MAYA_DS4_WARM_CAP_GB`, `MAYA_GLM_EXPERT_HELPER`, `MAYA_GLM_EXPERT_HELPER, MAYA_GLM_HELPER_EXE, MAYA_GLM_HELPER_DEVICE`, `MAYA_GLM_HELPER_CHECK`, `MAYA_GLM_HELPER_COVER`, `MAYA_GLM_HELPER_DMABUF`, `MAYA_GLM_HELPER_EXL3`, `MAYA_GLM_HELPER_OVERLAP`, `MAYA_GLM_HELPER_PROMPT`, `MAYA_GLM_HELPER_REG_DISCRETE`, `MAYA_GLM_HELPER_STAGED`, `MAYA_GLM_HELPER_WARM`, `MAYA_GLM_HELPER_ZEROCOPY`, `MAYA_GLM_LINK_MULTI, MAYA_GLM_HELPER_WIN, MAYA_GLM_HELPER_WIN_CHECK`

### hy4-internals

maya-hy4's own switches

- Flags: `--pin-engram` (hy4), `--pin-experts` (hy4)
- INFO / STAT keys: `cap_bytes` (hy4), `rank_layers` (hy4), `selected_bytes` (hy4)
- docs/SETTINGS.md: 79 rows: `--lookup, HY4_LOOKUP`, `HY4_ATTN_4BIT_FAST`, `HY4_ATTN_FLASH_4BIT`, `HY4_ATTN_TC, HY4_ATTN_FLASH, HY4_SOFTMAX_WARP, HY4_ATTN_PAD8`, `HY4_ATTN_WIN_WMMA, HY4_ATTN_WIN_F16, HY4_ATTN_WMMA_G`, `HY4_ATTN_WMMA, HY4_IX_WMMA`, `HY4_CREW_SPIN_MS`, `HY4_DENSE_MAX`, `HY4_DUMP`, `HY4_EG_THREADS`, `HY4_EV_POLL_US`, `HY4_FAT_ROWS`, `HY4_GEMV_OLD, HY4_GROUP_SERIAL, HY4_TOP1_ONE, HY4_HC_ONE, HY4_ROUTER_WARP, HY4_TP_SUM_EACH, HY4_TP_HAND0, HY4_MTP_EAGER, HY4_EG_SERIAL, HY4_ATTN_OLD, HY4_HC_ROWS`, `HY4_INJECT, HY4_INJECT_FROM, HY4_SAVE`, `HY4_IX_FORK, HY4_ATTN_FORK`, `HY4_IX_GEMM, HY4_IX_GEMM_FROM`, `HY4_IX_SPLIT, HY4_IX_SPLIT_FROM`, `HY4_LAST_ALONE`, `HY4_LAT16`, `HY4_LEND`, `HY4_LEND_ASYNC`, `HY4_LEND_LOG`, `HY4_LEND_MTP`, `HY4_LEND_NOSTAGE`, `HY4_LEND_THREADS`, `HY4_LOGIT_HASH`, `HY4_LT`, `HY4_LT_STORE`, `HY4_MEASURE, HY4_MEASURE_IDS, HY4_MEASURE_S`, `HY4_NARROW`, `HY4_NO_WARMUP`, `HY4_PF_ATTN_EARLY, HY4_PF_SMALL`, `HY4_PF_BLOCKS`, `HY4_PP`, `HY4_PP_KEEP_MB`, `HY4_PREFETCH`, `HY4_PROF`, `HY4_PSTREAM`, `HY4_PULL_BLOCKS, HY4_PUB_BLOCKS`, `HY4_Q4X`, `HY4_Q4X_GB`, `HY4_Q8_FUSE, HY4_FFN_FORK, HY4_EG_EARLY, HY4_GEMV56, HY4_GEMV_AHEAD, HY4_GROUP_PAR2, HY4_RMS_AHEAD, MAYA_IQ_MV56, MAYA_IQ_NE56, MAYA_IQ_DN_RW4, MAYA_IQ_Q8_WIDE`, `HY4_RDNA_FUSED, HY4_FUSED_MIN_T`, `HY4_ROUTE`, `HY4_ROUTER_SORT`, `HY4_ROW_TOP_HOST`, `HY4_SPARSE, HY4_SPARSE_SUB, HY4_SPARSE_FRAC`, `HY4_STREAM_PIPE`, `HY4_SUM_PER`, `HY4_TP_CHECK`, `HY4_TP_DOWN`, `HY4_TP_EV, HY4_TP_EV_M`, `HY4_TP_EXPERTS`, `HY4_TP_F32`, `HY4_TP_FFN0_FAST`, `HY4_TP_HAND_INLINE`, `HY4_TP_HEAD`, `HY4_TP_HEAD_UNITS`, `HY4_TP_HELPER`, `HY4_TP_HOT`, `HY4_TP_LANE`, `HY4_TP_LATENT_SUM`, `HY4_TP_MIXED`, `HY4_TP_NO_STAGGER, HY4_TP_ONE_BLOCK, HY4_TP_PULL_MAIN`, `HY4_TP_PROF`, `HY4_TP_PSTREAM`, `HY4_TP_PSTREAM_ASYNC`, `HY4_TP_PSTREAM_MAX_GB`, `HY4_TP_RESPECT_AFFINITY`, `HY4_TP_SKIP_SUM, HY4_TP_SKIP_COPY`, `HY4_TP_STAGE_REUSE`, `HY4_TP_STAGE_SLOTS`, `HY4_TP_SUM_STREAM`, `MAYA_IQ_DN_PAIR`, `MAYA_IQ_MV8`, `MAYA_IQ_MV_REG`, `MAYA_IQ_MV_REG_MIN, MAYA_IQ_MV_REG_THREADS`, `MAYA_IQ_MV_RW`, `MAYA_IQ_MV_SPLIT16, HY4_GROUP_CAP, HY4_WARM_WINDOWS`

### identity

Who the engine is on its INFO lines: engine (its version), engine_kind, arch

- INFO / STAT keys: `arch` (ling), `engine` (maya, ds4, mm3, hy4, ik2, ling), `engine_kind` (maya, ds4, mm3, hy4, ik2, ling)

### ik2-internals

maya-ik2's own switches

- docs/SETTINGS.md: 46 rows: `IK2_AHEAD`, `IK2_ALLOC`, `IK2_ARCH`, `IK2_ARC_TUNE`, `IK2_ATTN_MMA`, `IK2_ATTN_RDNA`, `IK2_ATTN_S8`, `IK2_BATCH_PREFILL`, `IK2_BLOCK, IK2_BLOCK_CHECK`, `IK2_CAND`, `IK2_CAPE_POOL`, `IK2_CASE_SKIP`, `IK2_COLS_AHEAD, IK2_ATTN_TOKS, IK2_ATTN_SHARE, IK2_GATE_TOKS, IK2_BLOCK_FUSE`, `IK2_DENSE`, `IK2_EXPERT_MMA, IK2_EXPERT_MMA_SPLIT, IK2_EXPERT_MMA_SPLIT_DOWN`, `IK2_FAST`, `IK2_FLASH, IK2_MV, IK2_GROUP, IK2_OVERLAP, IK2_PREFETCH, IK2_SCAN, IK2_RELB, IK2_BORROW`, `IK2_HFETCH`, `IK2_HOST`, `IK2_HOST_STAGE`, `IK2_IQ_FAST`, `IK2_KEEP_EST`, `IK2_OFF`, `IK2_PART`, `IK2_PART_WIN`, `IK2_PEER_DIRECT_SIGNAL`, `IK2_PF_P`, `IK2_PROF, IK2_STATS`, `IK2_Q6_COLS`, `IK2_Q6_ONE`, `IK2_RG_SLOTS`, `IK2_ROOM1_MB`, `IK2_SPEC_PROF, IK2_BLOCK_WARM, IK2_WINDOW_CHECK`, `IK2_SPLIT_EARLY`, `IK2_SPLIT_PIN`, `IK2_SPLIT_TP`, `IK2_SUP`, `IK2_TRACE, IK2_POP_OUT, IK2_FORCE, IK2_LOGITS_OUT, IK2_MARGIN, IK2_VERIFY_CHECK, IK2_UP_MS, IK2_ALLOC_THREADS`, `IK2_TWO`, `IK2_TWO_GRAPH`, `IK2_UNSUPPORTED`, `IK2_VRAM_TRACE`, `IK2_WGMMA`, `IK2_WIN_PICKS`, `IK2_WLEND, IK2_WLEND_CHECK`, `IK2_XE_ATTN`

### ik2-path-info

ik2's INFO path= key

- INFO / STAT keys: `path` (ik2)

### ik2-thinking

Inkling 2's thinking segments (GEN think_after, think_hard, think_open; INFO think)

- INFO / STAT keys: `think` (ik2)
- GEN keys: `think_after` (ik2), `think_hard` (ik2), `think_open` (ik2)

### intel-sycl

Intel Arc (SYCL): the Level Zero runtime, allocations under the 4 GiB limit, the Intel gates and builds in maya.py

- docs/SETTINGS.md: 2 rows: `MAYA_SYCL_MAX_ALLOC_MB`, `MAYA_SYCL_MULTI_DEVICE`
- Branches: 16 in `maya.py:check_intel_pc`, `maya.py:choose_intel_model`, `maya.py:compile_engine_intel`, `maya.py:intel_glm_asked`, `maya.py:intel_glm_cfg`, `maya.py:intel_runs`

### kept-conversations

Kept conversations: an agent's parent and workers on one model, PAUSE keep, kept on disk at QUIT (size-capped, model-keyed), new conversations behind the same system prompt (prefix keep)

- Flags: `--restore-dir` (ling), `--restore-dir-max-mb` (ling)
- INFO / STAT keys: `slot_disk` (ds4), `slot_ram` (ds4), `slot_ram_bytes` (ds4), `slot_ram_cap` (ds4)
- docs/SETTINGS.md: 30 rows: `IK2_PFX`, `IK2_PFX_LOG`, `IK2_PFX_STAGE`, `IK2_SESSION_CACHE_GB, IK2_SESSION_CACHE_MIN`, `MAYA_DS4_KEEP_THINKING`, `MAYA_DS4_PREFIX_GB`, `MAYA_DS4_PREFIX_KEEP`, `MAYA_DS4_PREFIX_MIN`, `MAYA_DS4_SLOT_CAP`, `MAYA_DS4_SLOT_DAYS`, `MAYA_DS4_SLOT_DIR`, `MAYA_DS4_SLOT_GB`, `MAYA_DS4_SLOT_KEEP`, `MAYA_DS4_SLOT_MIN`, `MAYA_DS4_SLOT_PREFAULT`, `MAYA_DS4_SLOT_RAM_GB`, `MAYA_GLM_KEEP_CANCELLED`, `MAYA_GLM_PREFIX_CUT`, `MAYA_GLM_PROMPT_CACHE_DIR`, `MAYA_GLM_SLOTS`, `MAYA_GLM_SLOT_KEEP, MAYA_GLM_SLOT_DAYS`, `MAYA_GLM_SLOT_MIN, MAYA_GLM_SLOT_GB, MAYA_GLM_SLOT_DIR`, `MAYA_HY4_SLOT_CAP`, `MAYA_HY4_SLOT_DAYS`, `MAYA_HY4_SLOT_DIR`, `MAYA_HY4_SLOT_GB`, `MAYA_HY4_SLOT_KEEP`, `MAYA_HY4_SLOT_MIN`, `MAYA_HY4_SLOT_RAM_GB`, `MAYA_HY4_SLOT_RING`

### kv-format

The KV cache format: FP16 / Q8 / FP8 / Q4, rotation, separate K and V formats, auto (--kv, --kv-cache, --kv-rot); INFO kv

- Flags: `--kv` (maya, hy4, ling), `--kv-cache` (mm3), `--kv-rot` (mm3), `--kv-rotate` (mm3)
- INFO / STAT keys: `kv` (maya, ds4, mm3, ik2, ling)
- docs/SETTINGS.md: 7 rows: `--kv`, `--kv`, `--kv-cache`, `--kv-rot`, `IK2_KV`, `MAYA_GLM_KV_INT8`, `MAYA_GLM_KV_INT8`

### kv-spill

The K/V spilled to disk (--kv-spill, --kv-spill-dir)

- Flags: `--kv-spill` (hy4), `--kv-spill-dir` (hy4)
- docs/SETTINGS.md: 1 row: `HY4_KV_SPILL_RES, HY4_KV_SPILL_SLOTS, HY4_KV_SPILL_MIN_MBS`

### kv-streaming

KV streaming for long contexts: a window of the K/V in VRAM, the rest in pinned RAM (--kv-streaming, --kv-resident); INFO kv_resident, kv_streaming, kv_host_gb

- Flags: `--kv-resident` (maya, mm3, hy4, ik2), `--kv-streaming` (maya, mm3, hy4, ik2)
- INFO / STAT keys: `kv_host_gb` (hy4, ik2), `kv_resident` (maya, ds4, mm3, hy4, ik2), `kv_streaming` (hy4, ik2)
- docs/SETTINGS.md: 6 rows: `--kv-resident`, `--kv-streaming`, `--kv-streaming, --kv-resident`, `--kv-streaming, --kv-resident`, `HY4_KV_GROW`, `HY4_KV_MORE`

### kv-usage

The KV cache's size and use per request on STAT / DONE (kv_gb, kv_cap, kv_used)

- INFO / STAT keys: `kv_cap` (ik2), `kv_gb` (ik2, ling), `kv_used` (ik2)

### late-reserve

The late reserve: the least free VRAM measured after the memory plan and kept per GPU (MAYA_VRAM_LATE_MB); INFO reserve_short, vram_free_mib

- INFO / STAT keys: `reserve_short` (maya, ds4, mm3, hy4), `vram_free_mib` (maya)
- docs/SETTINGS.md: 1 row: `MAYA_VRAM_LATE_MB`

### launcher-bench

maya.py's bench and report per family: the exe, the chat, the model's name, the report - bench_exe, bench_model_name (qwen4-35b-a3b UD-Q4_K_XL) and bench_chat (the template with thinking off) are tested for the family

- Branches: 13 in `maya.py:bench_chat`, `maya.py:bench_exe`, `maya.py:bench_model_name`, `maya.py:report`

### launcher-check-pc

maya.py's check_pc per family (what the PC must have) - check_pc's qwen4moe branches: V100 and up for NVIDIA, the text-only HIP rule, the Arc gates and the Intel refusal said out loud

- Branches: 21 in `maya.py:check_pc`

### launcher-other-families

maya.py's helpers for one other family's setup (hy4, ik2, ling, Qwen3.8, MiniMax quants and places)

- Branches: 10 in `maya.py:compile_engine_qwen4moe_cpu`, `maya.py:glm_draft_length_candidate`, `maya.py:hy4_places`, `maya.py:ik2_dir`, `maya.py:ik2_quant_pick`, `maya.py:ik2_small_pick`, `maya.py:ling_choose_quant`, `maya.py:mm3_own_dir`, `maya.py:q4x_config_migrate`, `maya.py:qwen_places`

### launcher-server-command

maya.py's server command per family: the model flag, the missing-file check, the drafter named, the start's loading lines - server_command reads the model with --model for the family, checks every file it runs from (Q4S.model_files) and exe_for_target returns maya-qwen4moe

- Branches: 14 in `maya.py:exe_for_target`, `maya.py:server_command`

### launcher-setup

maya.py's setup per family: the family chosen, its title, set_up_<family>, the Intel gates in the setup, the model option - the qwen4moe family: choose_family (--model qwen4, --qwen4moe-quant, a folder or GGUF through tools/qwen4moe_detect.py), its title, set_up_qwen4moe's steps, the Intel gates and the model option

- Branches: 38 in `maya.py:_set_up`, `maya.py:choose_model`, `maya.py:main`, `maya.py:model_option`, `maya.py:set_up_ds4`, `maya.py:set_up_ik2`, `maya.py:set_up_ling`, `maya.py:set_up_nemochonk`, `maya.py:set_up_qwen4moe`, `maya.py:set_up_qwen`, `maya.py:setup_title`

### layer-split

Layer split across GPUs (--layer-split auto\|<first layers>), a split search, P2P token states; the server adds --layer-split for every family but ik2 and ling

- Flags: `--layer-split` (maya, ds4, mm3, hy4, ling), `--split-device` (maya)
- docs/SETTINGS.md: 7 rows: `--layer-split`, `MAYA_GLM_P2P`, `MAYA_GLM_PARALLEL_LOAD`, `MAYA_GLM_SPLIT`, `MAYA_GLM_SPLIT_CARDS`, `MAYA_LINK_PICK`, `MAYA_Q4_GPU_PEER`
- Branches: 8 in `serve/server.py:engine_args`, `serve/server.py:main`

### ling-ab

ling's start switches (--no-cache-warm)

- Flags: `--no-cache-warm` (ling)

### logit-bias

logit_bias per request (also how the server's ignore_eos works); INFO logit_bias

- INFO / STAT keys: `logit_bias` (maya, ds4)
- GEN keys: `logit_bias` (maya, ds4)

### logprobs

Log-probabilities: LP lines with up to N alternatives (GEN logprobs; INFO logprobs)

- INFO / STAT keys: `logprobs` (ds4)
- GEN keys: `logprobs` (ds4)

### lookup-drafting

Prompt-lookup / suffix n-gram drafting (--suffix-draft, ling --lookup / --lookahead); INFO lookup

- Flags: `--lookahead` (ling), `--lookup` (hy4, ling), `--lookup-hot` (hy4), `--lookup-match` (hy4), `--lookup-max` (hy4), `--suffix-draft` (maya, ds4, mm3)
- INFO / STAT keys: `lookup` (maya, ik2)
- GEN keys: `lookup` (ling)
- docs/SETTINGS.md: 8 rows: `--lookup-max`, `--suffix-draft`, `--suffix-draft`, `MAYA_DS4_LOOKUP_TRUST`, `MAYA_GLM_NGRAM_DRAFT`, `MAYA_MM3_LOOKUP_TRUST`, `MAYA_NC_LOOKUP_JSON`, `ngram`

### max-context

The positions one conversation holds (--max-context, also --ctx); INFO context / ctx - the server rewrites --max-context on a context change and the later flag wins (PROTOCOL.md 1.1); READY's context and INFO context are checked through serve_options (tests/qwen4moe/test_serve.cpp), --max-context is run by the opt-in contract test and --ctx is the same branch, run by no test

- Flags: `--ctx` (ik2, ling), `--max-context` (maya, ds4, mm3, hy4, ik2, ling)
- INFO / STAT keys: `context` (maya, ds4, ling), `ctx` (mm3, hy4, ik2, ling)
- docs/SETTINGS.md: 3 rows: `--max-context`, `--max-context`, `--max-context`

### maya-internals

The maya binary's own switches (GLM-5.3 and Qwen3.8 paths): kernels, launches, lanes, prefill paths, I/O, traces

- docs/SETTINGS.md: 130 rows: `MAYA_GLM_COMPLETE_POOL`, `MAYA_GLM_CPU_1T`, `MAYA_GLM_CPU_MT`, `MAYA_GLM_DEFER_CPU`, `MAYA_GLM_DRAIN_WAIT`, `MAYA_GLM_DSA_ALL`, `MAYA_GLM_DSA_FFN_GRAPH`, `MAYA_GLM_DSA_GRAPHS`, `MAYA_GLM_DSA_INDEXER`, `MAYA_GLM_DSA_SCORE`, `MAYA_GLM_DSA_SCORE2`, `MAYA_GLM_DSA_SCORE_TC`, `MAYA_GLM_DSA_SELECT_MB`, `MAYA_GLM_DUAL_PREFILL`, `MAYA_GLM_EVEN_GROUPS`, `MAYA_GLM_EXL3_DECODE`, `MAYA_GLM_EXL3_MMA_ROWS`, `MAYA_GLM_EXL3_MMA_ROWS_SHORT`, `MAYA_GLM_EXL3_ROT`, `MAYA_GLM_FETCH_SMS`, `MAYA_GLM_FLUSH, MAYA_GLM_PREFILL_FLUSH`, `MAYA_GLM_GROUP_EXPERTS`, `MAYA_GLM_GU22_TUNED`, `MAYA_GLM_GU_STAGE`, `MAYA_GLM_HC_COOP_GRAPH`, `MAYA_GLM_HEAD_SPLIT, MAYA_GLM_HEAD_SPLIT_CHECK`, `MAYA_GLM_IDX_FP16`, `MAYA_GLM_INTEL_ATTN_XMX`, `MAYA_GLM_INTEL_COPY_RECORDS`, `MAYA_GLM_INTEL_DEVICES`, `MAYA_GLM_INTEL_HC_WIDE`, `MAYA_GLM_INTEL_HELD`, `MAYA_GLM_INTEL_KERNEL_WAITS`, `MAYA_GLM_INTEL_MV_Q4K`, `MAYA_GLM_INTEL_MV_Q6K`, `MAYA_GLM_INTEL_PLAIN_RAM`, `MAYA_GLM_INTEL_WHOLE`, `MAYA_GLM_KDA_BAK_PARALLEL`, `MAYA_GLM_KDA_GRAPH`, `MAYA_GLM_KDA_WY`, `MAYA_GLM_KQ`, `MAYA_GLM_LANE_PROF`, `MAYA_GLM_LANE_ROW4`, `MAYA_GLM_LINK_PF_ROWS16`, `MAYA_GLM_LINK_SPLIT`, `MAYA_GLM_MLA_ATTN2`, `MAYA_GLM_MLA_MMA`, `MAYA_GLM_MLA_V70`, `MAYA_GLM_MMQ_GLU`, `MAYA_GLM_MMQ_RESERVE_MB`, `MAYA_GLM_MULTI_BENCH`, `MAYA_GLM_MULTI_HOST_SNAP`, `MAYA_GLM_MV_BF16_W1`, `MAYA_GLM_MV_EXACT_COLS, MAYA_GLM_WIN_HC_ROWS`, `MAYA_GLM_MV_P100, MAYA_GLM_MV_P100_R`, `MAYA_GLM_MV_RDNA`, `MAYA_GLM_PF_CE`, `MAYA_GLM_PF_DOT`, `MAYA_GLM_PF_STREAMS`, `MAYA_GLM_PIN_MEASURE_FIRST`, `MAYA_GLM_POOL_CHECK_WAIT_MS`, `MAYA_GLM_PREFETCH_N`, `MAYA_GLM_PREFILL_ATTN`, `MAYA_GLM_PREFILL_BF16_TC`, `MAYA_GLM_PREFILL_BLAS`, `MAYA_GLM_PREFILL_CALC`, `MAYA_GLM_PREFILL_CPU_MIN_T`, `MAYA_GLM_PREFILL_FUSED`, `MAYA_GLM_PREFILL_GAPS`, `MAYA_GLM_PREFILL_KEEP`, `MAYA_GLM_PREFILL_MIN_CHUNKS`, `MAYA_GLM_PREFILL_STABLE`, `MAYA_GLM_PREFILL_STAGES`, `MAYA_GLM_PREFILL_SUB`, `MAYA_GLM_PREFILL_TAIL_SKIP`, `MAYA_GLM_PREFILL_TRACE`, `MAYA_GLM_PREFILL_W16_CACHE`, `MAYA_GLM_PREFILL_WINDOW`, `MAYA_GLM_PRESTAGE`, `MAYA_GLM_PRESTAGE_PROP`, `MAYA_GLM_PROMPT_DSA`, `MAYA_GLM_PROMPT_DSA_CHECK`, `MAYA_GLM_PROMPT_DSA_HALF`, `MAYA_GLM_ROUTE_AFFINITY`, `MAYA_GLM_ROUTE_FAST`, `MAYA_GLM_ROUTE_LOG`, `MAYA_GLM_ROUTE_PROF`, `MAYA_GLM_ROUTE_RANK`, `MAYA_GLM_SCORE_PREFILL`, `MAYA_GLM_SERVICE_DEEP_S`, `MAYA_GLM_SERVICE_IDLE_MS`, `MAYA_GLM_SERVICE_NAP_US`, `MAYA_GLM_SERVICE_SLEEP_MS`, `MAYA_GLM_SGEMM_TF32`, `MAYA_GLM_STREAM_FETCH`, `MAYA_GLM_TIMING, MAYA_GLM_POOL_STATS`, `MAYA_GLM_TP`, `MAYA_GLM_TP_SLICE_READ`, `MAYA_GLM_TRUNK_KEEP, MAYA_GLM_TRUNK_KEEP_MAP`, `MAYA_GLM_WARM_PROMPT`, `MAYA_GLM_WIN_ALLCPU_MAX_T`, `MAYA_GLM_WIN_BATCH`, `MAYA_GLM_WIN_COMMIT_WAIT`, `MAYA_GLM_WIN_CPU_MERGE`, `MAYA_GLM_WIN_DSA_PREP_BATCH`, `MAYA_GLM_WIN_FETCH_BATCH`, `MAYA_GLM_WIN_FETCH_OVERLAP, MAYA_GLM_WIN_FETCH_SMS`, `MAYA_GLM_WIN_FUSE_COMBINE`, `MAYA_GLM_WIN_KDA_FUSED`, `MAYA_GLM_WIN_LANES, MAYA_GLM_WIN_CPU, MAYA_GLM_WIN_STAGGER, MAYA_GLM_WIN_ALLCPU`, `MAYA_GLM_WIN_MULTI`, `MAYA_GLM_WIN_ONCE`, `MAYA_GLM_WIN_PIPE`, `MAYA_GLM_WIN_PROV`, `MAYA_GLM_WIN_REPLAY`, `MAYA_GLM_WIN_SCRATCH_16`, `MAYA_GLM_WIN_STAGGER_MIN_T`, `MAYA_GLM_WIN_SUBMIT`, `MAYA_GLM_WIN_THREADS, MAYA_GLM_WIN_SKIP`, `MAYA_GLM_WIN_WAIT_ROWS`, `MAYA_GLM_WIN_X3, MAYA_GLM_WIN_X3_POOLS`, `MAYA_GLM_X3_OVERSUB`, `MAYA_IQ2XXS_1T`, `MAYA_PF_WMMA`, `MAYA_PREFILL_FAST_DEQUANT`, `lane_row4`, `prefetch_at`, `prefetch_blocks`, `prefetch_n`, `prefetch_rank`

### maya-measure

maya's measurement and A/B switches (--stage-timing, --graph-only, --gpu-only-full, --gpu-stages, --stats, --no-capture, --no-token-graph, --shared-late, --keep-canonical ...)

- Flags: `--check-logits` (maya), `--expert-cache-cpu-order` (maya), `--gpu-only-full` (maya), `--gpu-stages` (maya), `--graph-only` (maya), `--keep-canonical` (maya), `--no-capture` (maya), `--no-fast-attn` (maya), `--no-fast-select` (maya), `--no-fused-gdn` (maya), `--no-fused-gr` (maya), `--no-hit-poke` (maya), `--no-publish-kernel` (maya), `--no-split-rows` (maya), `--no-token-graph` (maya), `--prefill-until` (maya), `--shared-late` (maya), `--short-read` (maya), `--stage-timing` (maya), `--stats` (maya), `--stream-token` (maya), `--sync-every-layer` (maya)

### maya-native

maya's experimental native CUDA paths for Qwen3.8 (--native, --native-*, --gr-*, --cpu-oracle-q8-0)

- Flags: `--cpu-oracle-q8-0` (maya), `--gr-fp32-activations` (maya), `--gr-native-mmvf` (maya), `--native` (maya), `--native-bf16` (maya), `--native-bf16-extra` (maya), `--native-dense-gguf` (maya), `--native-flash-attn-short` (maya), `--native-gdn` (maya), `--native-head-gguf` (maya), `--native-moe-combine` (maya), `--native-ple-key` (maya), `--native-ple-postops` (maya), `--native-qsa` (maya), `--native-qsa-indexer` (maya), `--native-rope` (maya), `--native-router` (maya)

### mixed-vendors

Mixed AMD + NVIDIA GPUs (Linux): the HIP build with a CUDA twin, the plan of layers per GPU

- Flags: `--mixed-plan` (ds4)
- docs/SETTINGS.md: 2 rows: `"mixed_gpus", --mixed-gpus`, `"mixed_helper_experts", "mixed_helper_cpus"`
- Branches: 15 in `maya.py:link_calibration`, `maya.py:mixed_family`, `maya.py:mixed_why_not`, `maya.py:needs_link_calibration`, `maya.py:refresh_mixed_builds`, `maya.py:set_mixed_gpus`, `serve/server.py:ds4_one_gpu_switch_note`

### mm3-ab

mm3's A/B switches (--no-fast-decode)

- Flags: `--no-fast-decode` (mm3)

### mm3-internals

maya-mm3's own switches

- docs/SETTINGS.md: 13 rows: `MAYA_MM3_ATTN_WIDE, MAYA_MM3_MSA_WIDE`, `MAYA_MM3_HOST_FREE`, `MAYA_MM3_HOST_STAGE`, `MAYA_MM3_IQ_Q8K`, `MAYA_MM3_LANE_FREE`, `MAYA_MM3_LT_STORE`, `MAYA_MM3_MIN_CC`, `MAYA_MM3_PIPE`, `MAYA_MM3_PROF`, `MAYA_MM3_WIN_SUBMIT`, `MM3_DUMP_KEPT, MM3_DUMP_HS`, `MM3_STRESS, MM3_STRESS_T`, `MM3_TIMING, MM3_CONF, MM3_LANE_PROF, MM3_MISS_STATS, MM3_TP_PROF, MM3_TP_TRACE, MM3_NSYS`

### model-file

The model read in place from its GGUF (a split model from its first part) - test_gguf.cpp and test_model.cpp load the files in CI; the binary's --model is run only by the opt-in contract test, its alias --gguf by no test

- Flags: `--gguf` (ling), `--model` (ik2, ling)

### model-info

Describe the model and the pack without running it (ds4 --pack-info)

- Flags: `--pack-info` (ds4)
- docs/SETTINGS.md: 1 row: `--pack-info, --pack`

### model-pack

A converted pack directory as the model (--pack)

- Flags: `--pack` (maya, ds4, mm3, hy4)
- docs/SETTINGS.md: 1 row: `--pack`

### models-family

serve/models.py per family: the settings shown and applied, the choices, the description, the trained context, the pack, CONTEXT_TESTED - the GGUF read in place (pack_of), the trained context from its header with CONTEXT_TESTED and the contexts offered, the settings shown and applied as the engine's own flags, the choices, the description, what it runs from and what deleting it deletes, the drafting the config allows, and its catalog rows

- Branches: 56 in `serve/models.py:_choices`, `serve/models.py:apply`, `serve/models.py:context_range`, `serve/models.py:delete_plan`, `serve/models.py:describe`, `serve/models.py:folder_size`, `serve/models.py:pack_of`, `serve/models.py:runs_from`, `serve/models.py:settings_of`, `serve/models.py:shown_settings`, `serve/models.py:trained_context_of`, `serve/models.py:vision_files`

### mtp-drafting

MTP speculative decoding with the model's own head, a verify window of N drafts in one pass (--mtp, --mtp-max-t, --mtp-window, --mtp-check); INFO mtp, mtp_max

- Flags: `--mtp` (maya, hy4, ling), `--mtp-check` (ling), `--mtp-max-t` (maya), `--mtp-window` (maya)
- INFO / STAT keys: `mtp` (maya, hy4, ling), `mtp_max` (maya)
- docs/SETTINGS.md: 17 rows: `--mtp`, `--mtp`, `--mtp-max-t`, `HY4_MTP_FULL`, `HY4_MTP_Q4K`, `HY4_MTP_SYNC`, `MAYA_GLM_MTP_DECODE`, `MAYA_GLM_MTP_GGUF`, `MAYA_GLM_MTP_HEAD_SPLIT, MAYA_GLM_MTP_HEAD_SPLIT_CHECK`, `MAYA_GLM_MTP_KEEP`, `MAYA_GLM_MULTI_MTP`, `MAYA_GLM_MULTI_MTP_MAX`, `MAYA_GLM_MULTI_MTP_ROWS`, `MAYA_GLM_MULTI_MTP_VOCAB`, `MAYA_GLM_SPEC_HEAD`, `MAYA_GLM_SPEC_WIN`, `mtp_keep`

### nc-idx-fast

NemoChonk Nano's fused index scoring with exact top-k, and the adaptive index stripe across GPUs

- docs/SETTINGS.md: 10 rows: `MAYA_NC_IDX_FAST`, `MAYA_NC_IDX_FAST_ROWS`, `MAYA_NC_IDX_FAST_TPC`, `MAYA_NC_IDX_POOL_FOCUS`, `MAYA_NC_IDX_POOL_FOCUS_GPU`, `MAYA_NC_IDX_SEL_DUMP`, `MAYA_NC_IDX_STRIPE`, `MAYA_NC_IDX_STRIPE_AT`, `MAYA_NC_IDX_STRIPE_XROWS`, `MAYA_NC_IDX_TIMING`

### nc-idx-pool

NemoChonk Nano's index pool with host spill, index owner per conversation, load-time KV-stage buffers, workspace sizing, graph cap

- docs/SETTINGS.md: 12 rows: `MAYA_NC_BATCH_3072`, `MAYA_NC_GRAPH_MAX_PER_SEQ`, `MAYA_NC_IDX_OWNERS`, `MAYA_NC_IDX_POOL`, `MAYA_NC_IDX_POOL_FLOOR_TOKENS`, `MAYA_NC_IDX_POOL_MIB`, `MAYA_NC_IDX_POOL_MIN_TOKENS`, `MAYA_NC_KV_RESIDENT_CLAMP`, `MAYA_NC_KV_STAGE_EAGER`, `MAYA_NC_KV_STAGE_SHRINK`, `MAYA_NC_MTP_IDX_OWN`, `MAYA_NC_WS_ALIAS`

### nc-iq-dense-tc

NemoChonk Nano's IQ / K-quant dense matrices on the tensor cores in prompt reading

- docs/SETTINGS.md: 1 row: `MAYA_NC_IQ_DENSE_TC`

### nc-kv-host-shared

NemoChonk Nano's one pinned host K/V copy shared by every TP GPU, fast pinned buffers

- docs/SETTINGS.md: 3 rows: `MAYA_NC_HOST_ALLOC`, `MAYA_NC_KV_HOST_CHECK`, `MAYA_NC_KV_HOST_SHARED`

### nc-kv-stage

NemoChonk Nano's KV staging: a long prompt chunk's streamed K/V history staged in VRAM (MAYA_NC_KV_STAGE, MAYA_NC_KV_STAGE_ROWS, MAYA_NC_KV_PIECES, MAYA_NC_KV_IDX_HOST)

- docs/SETTINGS.md: 4 rows: `MAYA_NC_KV_IDX_HOST`, `MAYA_NC_KV_PIECES`, `MAYA_NC_KV_STAGE`, `MAYA_NC_KV_STAGE_ROWS`

### nc-mtp-draft-vocab

NemoChonk Nano's short output head for the tensor-parallel MTP drafts

- docs/SETTINGS.md: 4 rows: `MAYA_NC_MTP_DRAFT_VOCAB`, `MAYA_NC_MTP_DRAFT_VOCAB_DYN`, `MAYA_NC_MTP_DRAFT_VOCAB_FILE`, `MAYA_NC_MTP_DRAFT_VOCAB_SAMPLED`

### nc-parallel-batch

NemoChonk Nano's --parallel extras: batched TP decode steps, prefill interleave, states before READY, a cap on drafting conversations

- docs/SETTINGS.md: 14 rows: `MAYA_NC_BATCH`, `MAYA_NC_BATCH_DRAFT`, `MAYA_NC_BATCH_DRAFT_STATS`, `MAYA_NC_BATCH_FIT_CONVS`, `MAYA_NC_BATCH_GRAPH`, `MAYA_NC_BATCH_GRAPH_LOG`, `MAYA_NC_BATCH_GRAPH_MAX`, `MAYA_NC_BATCH_GRAPH_WIN`, `MAYA_NC_BATCH_MERGE`, `MAYA_NC_BATCH_NUCLEUS`, `MAYA_NC_GDP_MERGE`, `MAYA_NC_PAR_DRAFT_MAX`, `MAYA_NC_PREFILL_INTERLEAVE`, `MAYA_NC_SEQ_PREALLOC`

### nc-prefix-share

NemoChonk Nano's prefix share across conversations

- docs/SETTINGS.md: 2 rows: `MAYA_NC_PREFIX_SHARE`, `MAYA_NC_PREFIX_WAIT`

### nc-q8-float

NemoChonk Nano's Q8_0 dense matrices read with FP32 activations at 1 to 8 rows

- docs/SETTINGS.md: 1 row: `MAYA_NC_Q8_FLOAT`

### nc-reserve-external

NemoChonk Nano: other programs' VRAM counted inside the load reserve

- docs/SETTINGS.md: 2 rows: `MAYA_NC_EXTERNAL_MIB_PER_GPU`, `MAYA_NC_RESERVE_COVERS_EXTERNAL`

### nc-small-step-kernels

NemoChonk Nano's decode kernels for steps of 3 to 8 rows (BF16 row groups, routed MXFP4 experts)

- docs/SETTINGS.md: 2 rows: `MAYA_NC_BF16_TC_ROWS`, `MAYA_NC_MOE_FAST`

### nc-ssd-prefill

NemoChonk Nano SSD-tier prefill acceleration (MAYA_NC_SSD_THREADS, MAYA_NC_SSD_HOST_MOE, MAYA_NC_SSD_PREFETCH)

- docs/SETTINGS.md: 3 rows: `MAYA_NC_SSD_HOST_MOE`, `MAYA_NC_SSD_PREFETCH`, `MAYA_NC_SSD_THREADS`

### nc-startup

NemoChonk Nano's faster start: per-GPU upload threads, prefault, background unmap, states while idle, slot check at take-back

- docs/SETTINGS.md: 5 rows: `MAYA_NC_PREFAULT`, `MAYA_NC_SEQ_PREALLOC_BG`, `MAYA_NC_SLOT_CHECK_AT_LOAD`, `MAYA_NC_UNMAP_BG`, `MAYA_NC_UPLOAD_THREADS`

### nc-think-off

NemoChonk Nano's opt-in thinking-off prefill for Mistral 5 Nano (MAYA_NC_THINK_OFF)

- docs/SETTINGS.md: 1 row: `MAYA_NC_THINK_OFF`

### nc-tp-idx0

NemoChonk Nano's TP sparse index on GPU 0 only, selections broadcast over P2P (MAYA_NC_TP_IDX0)

- docs/SETTINGS.md: 1 row: `MAYA_NC_TP_IDX0`

### nc-vision-gpu

NemoChonk Nano's vision tower GPU choice and picture cache budget (MAYA_NC_VISION_GPU, MAYA_NC_VISION_CACHE_MIB)

- docs/SETTINGS.md: 2 rows: `MAYA_NC_VISION_CACHE_MIB`, `MAYA_NC_VISION_GPU`

### numa

NUMA placement of the CPU lane and its memory

- docs/SETTINGS.md: 4 rows: `DS4_COPY_NUMA, "env"`, `IK2_LANE_NUMA`, `MAYA_GLM_NUMA`, `MAYA_GLM_ROW_HALVES`

### other-drafters

Drafters with their own trained weights: DFlash / DFlash2 (maya), DSpark (ds4, mm3), DFly2 (hy4), ik2's drafter

- Flags: `--dflash` (maya), `--dfly2` (hy4), `--draft` (ik2), `--dspark` (ds4, mm3), `--dspark-conf` (ds4, mm3), `--dspark-cost` (mm3)
- INFO / STAT keys: `dflash` (maya), `dfly2` (hy4), `dspark` (mm3, hy4, ik2, ling)
- GEN keys: `dspark_conf` (ds4, mm3, hy4), `dspark_cum` (ds4)
- docs/SETTINGS.md: 34 rows: `--dflash`, `--dfly2`, `--dspark`, `--dspark-conf`, `--dspark-cost`, `DS4_DSPARK_LAZY`, `HY4_DRAFT_FILE, HY4_DRAFT_MEASURE`, `HY4_DRAFT_HEAD`, `HY4_DRAFT_PROF`, `HY4_TP_DRAFT_HEAD`, `IK2_DRAFT_COUPLE`, `IK2_DRAFT_CTX`, `IK2_DRAFT_GRAPH, IK2_DRAFT_FOLD, IK2_DRAFT_ATTN`, `IK2_DRAFT_KV`, `IK2_DRAFT_START, IK2_DRAFT_LEARN`, `IK2_DRAFT_VOCAB, IK2_DRAFT_VOCAB_N, IK2_DRAFT_VOCAB_DYN`, `IK2_SPEC_LOG`, `MAYA_DS4_DRAFT_COST`, `MAYA_DS4_DRAFT_DEV`, `MAYA_DS4_DRAFT_GPU`, `MAYA_DS4_DRAFT_MAX`, `MAYA_DS4_DRAFT_SPREAD`, `MAYA_DS4_DRAFT_VRAM`, `MAYA_DS4_DSPARK_CUM`, `MAYA_DS4_MARKOV_Q8`, `MAYA_GLM_DFLASH_AHEAD`, `MAYA_GLM_DFLASH_FUSED`, `MAYA_GLM_DFLASH_GPU_STAGE`, `MAYA_GLM_DFLASH_GRAPH`, `MAYA_GLM_DFLASH_HEAD_SPLIT`, `MAYA_GLM_DFLASH_INJ_OVERLAP`, `MAYA_GLM_DFLASH_PRIO`, `MAYA_GLM_DFLASH_STATS, MAYA_GLM_DFLASH_PROF`, `MAYA_GLM_DFLASH_TL`

### parallel

Several conversations at once (--parallel N, READY multi=, GEN rid=); batched rows per part; the server's MAYA_PAR_MAX; maya.py's parallel checks; INFO / STAT active, parallel

- Flags: `--parallel` (maya, ds4, mm3, hy4, ik2)
- INFO / STAT keys: `active` (maya, ds4, mm3, ik2), `parallel` (hy4, ik2), `rid` (hy4)
- GEN keys: `rid` (maya, ds4, mm3, hy4, ik2)
- docs/SETTINGS.md: 10 rows: `--parallel`, `IK2_PAR_DECODE_PCT`, `MAYA_GLM_MULTI_ROOM, MAYA_GLM_MULTI_BOUNDARY, MAYA_GLM_MULTI_SPEC`, `MAYA_GLM_PREFILL_INTERLEAVE`, `MAYA_GLM_ROWS_ATTN`, `MAYA_GLM_ROWS_BATCH`, `MAYA_GLM_ROWS_SMALL`, `MAYA_GLM_SEQS, MAYA_GLM_SEQ_CTX`, `MAYA_GLM_SPLIT_ROWS`, `MAYA_PAR_MAX`
- Branches: 10 in `maya.py:check_parallel`, `maya.py:parallel_ok`

### part-server

A networked part server: layers served by another PC (ds4 --remote-part, --part-from, --part-serve)

- Flags: `--part-from` (ds4), `--part-serve` (ds4), `--remote-part` (ds4)
- docs/SETTINGS.md: 2 rows: `MAYA_POOL_BIND`, `MAYA_POOL_PEER`

### pcie-cpu-split

The PCIe/CPU split: the share of a missed expert's work the CPU takes, reported (INFO pcie_frac, pcie_share, cpu_experts) and tunable per request

- Flags: `--pcie-frac` (maya), `--pcie-mode` (maya)
- INFO / STAT keys: `cpu_experts` (ds4, mm3), `cpu_threads_max` (maya), `pcie` (ds4, mm3), `pcie_frac` (maya), `pcie_share` (maya, ling)
- docs/SETTINGS.md: 10 rows: `MAYA_DS4_CPU_SPLIT_COLS`, `MAYA_GLM_CPU_RETIME`, `MAYA_GLM_CPU_SPLIT`, `MAYA_GLM_LANE_STEPS`, `MAYA_GLM_PCIE_SHARE`, `MAYA_GLM_PREFILL_CPU`, `MAYA_GLM_PREFILL_CPU_BASE`, `MAYA_GLM_PREFILL_CPU_GATE`, `cpu_split`, `pcie_frac_head`

### ple-ab

maya's A/B arms and fault injection for its PLE reads

- Flags: `--no-ple` (maya), `--no-ple-prefetch` (maya), `--ple-delay-us` (maya), `--ple-sync-submit` (maya)

### ple-table

A large per-token table read lazily from the SSD / mmap with a row cache and read-ahead: Qwen4's PLE table (maya --ple-gguf, --ple-io, --ple-row-cache, --ple-inflight); ds4's and hy4's Engram tables are the same kind of table

- Flags: `--ple-gguf` (maya), `--ple-inflight` (maya), `--ple-io` (maya), `--ple-row-cache` (maya)
- INFO / STAT keys: `eg_cache_cap` (ds4), `eg_cache_row_bytes` (ds4), `eg_cache_rows` (ds4), `eg_lookup_hits` (ds4), `eg_lookup_reads` (ds4), `eg_lookup_rows` (ds4), `eg_prefetch_hits` (ds4), `eg_prefetch_io_ms` (ds4), `eg_prefetch_reads` (ds4), `eg_prefetch_rows` (ds4), `eg_prefetch_wait_ms` (ds4), `engram_layers` (ds4), `engram_lookups` (ds4), `engram_ms` (ds4, hy4)
- docs/SETTINGS.md: 13 rows: `DS4_EG_ZONE_KB`, `DS4_ENGRAM_PREFETCH`, `DS4_ENGRAM_PREFETCH_CHUNKS`, `DS4_ENGRAM_RAM`, `HY4_EG_ASYNC`, `HY4_EG_POPULATE`, `HY4_EG_RANDOM`, `HY4_EG_WILLNEED`, `HY4_ENGRAM_EPS`, `HY4_ENGRAM_LRU_MB`, `HY4_ENGRAM_ODIRECT`, `HY4_ENGRAM_SCALES`, `MAYA_DS4_EG_RANDOM`

### prefill-chunk

Chunked prefill: prompt tokens per step (--prefill-chunk, --chunk), a PP progress line each, STOP looked at between chunks - chunked prefill and its one PP line per chunk are checked through serve_options (tests/qwen4moe/test_serve.cpp); the flags are run only by the opt-in contract test (--prefill-chunk 16, --prefill auto)

- Flags: `--chunk` (mm3, hy4, ik2), `--prefill-chunk` (ds4, ling)
- INFO / STAT keys: `attn_sub` (hy4)
- docs/SETTINGS.md: 4 rows: `--chunk`, `--chunk`, `--prefill-chunk`, `MAYA_GLM_PREFILL_CHUNK`

### prefill-gemm

The prompt's GEMM backend and its tuning (mm3 --prefill-gemm blas\|hipblaslt\|auto, --prefill-tune; ling --prefill-block)

- Flags: `--no-prefill-tune` (mm3), `--prefill-block` (ling), `--prefill-gemm` (mm3), `--prefill-tune` (mm3)
- docs/SETTINGS.md: 3 rows: `--no-prefill-tune`, `--prefill-gemm`, `MAYA_Q4_RES16`

### prefill-lend

The prompt path borrows expert-pool room (--prefill auto, MAYA_PREFILL_LEND_PCT); INFO prefill_batched

- Flags: `--no-prefill-borrow` (maya), `--prefill` (maya, ling)
- INFO / STAT keys: `prefill_batched` (maya)
- docs/SETTINGS.md: 8 rows: `--prefill`, `--prefill`, `--prefill`, `DS4_CHECK_LEND`, `DS4_LENT_RAM_GB`, `MAYA_GLM_LEND_PARK_LRU`, `MAYA_HY4_LEND_FAULT`, `MAYA_PREFILL_LEND_PCT, MAYA_GLM_PREFILL_MB`

### prefix-reuse

Prefix reuse between requests: the positions a prompt shares with the conversation's cache are not read again (DONE reused); maya's switch that turns reuse off so that every prompt is read from token 0 (MAYA_GLM_NO_REUSE) - PROTOCOL.md 7.2: exact reuse of the recurrent state through restore points

- docs/SETTINGS.md: 9 rows: `MAYA_DS4_REPLY_REUSE`, `MAYA_GLM_NO_REUSE`, `MAYA_GLM_REPLY_REUSE`, `MAYA_HY4_REPLY_REUSE`, `MAYA_IK2_REPLY_REUSE`, `MAYA_LING_REPLY_REUSE`, `MAYA_MM3_REPLY_REUSE`, `MAYA_REPLY_REUSE_DEBUG`, `MAYA_REUSE_CHECK`

### quality-modes

Quality measurements against a reference: --ppl, --kld (--kld-save, --kld-topk, --chunks), --score / --write-ref

- Flags: `--chunks` (hy4), `--kld` (hy4), `--kld-save` (hy4), `--kld-topk` (hy4), `--ppl` (ds4, mm3), `--score` (mm3), `--write-ref` (mm3)

### qwen4-tokenizer

The tokenizer on the server's side: the qwen4 pre-tokenizer, the prompt memo (MAYA_PROMPT_MEMO) - loaded where the server loads a tokenizer (serve/server.py), by maya.py's bench and by tools/ci/t1.py, and written by the setup (tools/qwen4moe_setup.py qwen4_tokenizer_step); MAYA_PROMPT_MEMO is the server's own and family-agnostic

- docs/SETTINGS.md: 1 row: `MAYA_PROMPT_MEMO`

### repeatable

Repeatable greedy across requests and starts: lane parity (--lane-parity, --repeatable)

- Flags: `--lane-parity` (ling), `--repeatable` (ds4, ling)
- docs/SETTINGS.md: 6 rows: `--repeatable`, `--repeatable, MAYA_NC_REPEATABLE`, `DS4_LANE_PARITY_DEBUG`, `MAYA_DS4_LANE_PARITY`, `MAYA_DS4_LANE_PARITY_SCALAR`, `MAYA_GLM_SAME_ANSWERS`

### request-tuning-keys

The per-request tuning keys calibration measures with (GEN pcie_frac spec_min_p spec_cum suffix_draft lookup_trust cpu_threads read_chunks miss_skip_w miss_skip_from spec spec_n_min)

- GEN keys: `cpu_threads` (maya), `lookup_trust` (ds4, mm3), `miss_skip_from` (maya), `miss_skip_w` (maya), `pcie_frac` (maya), `read_chunks` (maya), `spec` (maya, ds4, mm3, hy4, ik2, ling), `spec_cum` (maya, ds4, ling), `spec_min_p` (maya, ds4, mm3, hy4), `spec_n_min` (maya), `suffix_draft` (ds4, mm3, ling)
- docs/SETTINGS.md: 1 row: `MAYA_GLM_READ_CHUNKS`

### restore-points

Restore points inside a prompt and the restore positions the server sends (marks, tail, shared) - GEN marks= / tail= / shared= are parsed (q4_serve.cpp) and planned into restore points (q4_convo.cpp); the server derives them with qwen4moe_chat.Turns (serve/test_qwen4moe_shared.py)

- GEN keys: `marks` (ds4, ling), `shared` (ds4, ling), `tail` (ds4, ling)
- docs/SETTINGS.md: 4 rows: `MAYA_DS4_MARKS_INSIDE`, `MAYA_DS4_RESTORE_POINTS`, `MAYA_DS4_RESTORE_TAIL`, `MAYA_DS4_RESTORE_TAIL_AUTO`

### room-report

A room report: where the memory goes (hy4 --room-report; INFO room_*)

- Flags: `--room-report` (hy4)
- INFO / STAT keys: `room_drafter` (hy4), `room_gpus` (hy4), `room_joint` (hy4), `room_mtp` (hy4), `room_rows` (hy4), `room_streamed` (hy4), `room_tp` (hy4)
- Branches: 1 in `maya.py:hy4_room_due`

### sampling

Sampling per request: temperature, top_p, top_k, min_p, the repeat / frequency / presence penalties over penalty_last_n, seed

- GEN keys: `min_p` (maya, ds4, mm3, hy4, ling), `penalty_freq` (maya, ds4, mm3, hy4, ling), `penalty_last_n` (maya, ds4, mm3, hy4, ling), `penalty_present` (maya, ds4, mm3, hy4, ling), `penalty_repeat` (maya, ds4, mm3, hy4, ling), `seed` (maya, ds4, mm3, hy4, ik2, ling), `temperature` (maya, ds4, mm3, hy4, ik2, ling), `top_k` (maya, ds4, mm3, hy4, ik2, ling), `top_p` (maya, ds4, mm3, hy4, ik2, ling)

### serve-own-protocol

maya-ik2's second serve mode, its own protocol beside the server's

- Flags: `--serve-ik2` (ik2)

### serve-protocol

The server's stdio protocol (--serve): INFO, READY, GEN, PP, T, STAT, DONE, ERR, STOP, PAUSE, WRAP and QUIT - docs/qwen4moe/PROTOCOL.md; the contract test is opt-in (MAYA_TEST_Q4_ENGINE, MAYA_TEST_Q4_GGUF)

- Flags: `--serve` (maya, ds4, mm3, hy4, ik2, ling)

### server-apis

The model APIs (OpenAI, Anthropic, Responses, Maya) with streaming, tool calls, stop and the loop guard - all four APIs, streaming, tools, stop and the loop guard against the fake engine (serve/test_qwen4moe_api.py) and, opt-in, against maya-qwen4moe itself (serve/test_qwen4moe_api_engine.py: MAYA_TEST_Q4_ENGINE, MAYA_TEST_Q4_GGUF); the loop guard's one divergence - the fragment-storm detector and the answer-salad guard, only for an engine whose INFO engine_kind is qwen4moe (Service._qwen4moe_guard) - is serve/test_qwen4moe_fragments.py

- docs/SETTINGS.md: 4 rows: `MAYA_GLM_LOOP_THINK, MAYA_GLM_LOOP_ANSWER`, `MAYA_LOOP_GUARD, MAYA_LOOP_P_MAX`, `MAYA_LOOP_GUARD_COLLAPSE_MAX`, `MAYA_LOOP_GUARD_MEMO`
- Branches: 1 in `serve/server.py:Service._qwen4moe_guard`

### server-engine-timing

The server's timing of an engine: a stalled engine, QUIT's wait, WRAP's, fair slices between conversations (PAUSE) - server side: maya-qwen4moe answers STOP, PAUSE, WRAP and QUIT at the next step (PROTOCOL.md 5.3)

- docs/SETTINGS.md: 5 rows: `MAYA_ENGINE_QUIT_S`, `MAYA_ENGINE_STALL_S`, `MAYA_ENGINE_WRAP_S`, `MAYA_FAIR_SLICE_S`, `MAYA_START_TIMEOUT_S`

### server-family

serve/server.py per family: the hot file of hy4, the --ctx rewrite of ling, child_env's measured files

- Branches: 9 in `serve/server.py:<masked>Engine.__init__`, `serve/server.py:<masked>Engine.set_context`, `serve/server.py:Service._save_context`, `serve/server.py:Service.metrics`, `serve/server.py:child_env`, `serve/server.py:hy4_hot_file`

### server-own

The server's own settings, the same for every engine: HTTP, the web UI, model management, sensors

- docs/SETTINGS.md: 6 rows: `MAYA_CPU_SENSOR_ROOT`, `MAYA_HTTP_BACKLOG, MAYA_MAX_BODY_MIB`, `MAYA_IDLE_UNLOAD_S`, `MAYA_MODEL_MANAGEMENT`, `MAYA_NO_OPEN`, `MAYA_WEB_UI`

### spec-follow

Speed A/B of drafting: every request decodes a fixed continuation (maya --spec-follow, --spec-follow-save, --spec-oracle, --spec-corrupt)

- Flags: `--no-spec-split` (maya), `--spec-corrupt` (maya), `--spec-follow` (maya), `--spec-follow-save` (maya), `--spec-oracle` (maya), `--spec-split` (maya)
- docs/SETTINGS.md: 3 rows: `MAYA_GLM_SPEC_CANCEL`, `MAYA_GLM_SPEC_FOLLOW`, `MAYA_GLM_SPEC_FOLLOW_SAVE`

### spec-sampling

Speculative sampling for sampled requests, and its check (ds4 --sampler-test, ik2 --check-sampling)

- Flags: `--check-sampling` (ik2), `--sampler-test` (ds4)
- docs/SETTINGS.md: 2 rows: `--sampler-test, --ids`, `MAYA_GLM_SPEC_SAMPLE`

### speed-stat

Decode speed on STAT lines (tok_s, ms_tok)

- INFO / STAT keys: `ms_tok` (maya, ds4, mm3, hy4, ik2, ling), `tok_s` (maya, ds4, mm3, hy4, ik2, ling)

### ssd-cache

An SSD cache in RAM for the experts read from the SSD, LRU or LFU (--ssd-cache, --ssd-policy); its hit / miss counts

- Flags: `--ssd-cache` (ds4), `--ssd-policy` (ds4)
- INFO / STAT keys: `store_hit` (ds4), `store_miss` (ds4), `store_wait_ms` (ds4)
- docs/SETTINGS.md: 16 rows: `--ssd-cache, DS4_STORE_GB`, `--ssd-policy, DS4_STORE_POLICY`, `DS4_STORE_AHEAD`, `DS4_STORE_FLOOR_GB`, `DS4_STORE_FLOW`, `DS4_STORE_GROW_GB`, `DS4_STORE_PIN`, `DS4_STORE_PIN_GB`, `DS4_STORE_PRELOAD`, `DS4_STORE_PUT`, `DS4_STORE_ROOM_GB`, `DS4_STORE_SPARE`, `DS4_STORE_SPLIT`, `DS4_STORE_THREADS`, `DS4_STORE_UNBUFFERED`, `MAYA_DS4_AHEAD_EXL3`

### standalone-run

A run without the server: a prompt from the command line or a file (--ids, --tokens, --prompt-ids ...), N tokens written, the sampler set by flags

- Flags: `--batch` (mm3), `--gen` (mm3, hy4, ik2), `--greedy` (maya), `--ids` (ds4, mm3, hy4), `--last` (mm3), `--logits-stride` (maya), `--max-new` (maya), `--n` (ds4), `--n-predict` (ling), `--no-stop` (ling), `--print-text` (ling), `--prompt` (ling), `--prompt-ids` (ling), `--seed` (maya, ds4, ling), `--temp` (ling), `--temperature` (maya, ds4), `--tokenize-bin` (ling), `--tokens` (maya, ik2), `--tokens-file` (maya), `--top-k` (maya, ling), `--top-p` (maya, ling), `--window` (ds4)

### starts

GEN starts=: the answer opens with one of these sequences (the server's required tool call); INFO starts - GEN starts= (one or more sequences, the greedy pick among their first tokens) and INFO starts=1 are checked case by case: tests/qwen4moe/test_serve.cpp test_starts

- INFO / STAT keys: `starts` (ik2)
- GEN keys: `starts` (ik2)

### stop-ids

More stop tokens than the end set: GLM's role tokens (MAYA_GLM_ROLE_STOP); for Qwen4 the FIM pad, repo and file-separator ids - GEN stop_ids is parsed and honoured and INFO eos lists the end set (tests/qwen4moe/test_serve.cpp); the server takes eos_ids from INFO eos and joins the FIM pad, repo and file-separator ids to the stop ids (serve/qwen4moe_chat.py stop_sets, serve/test_qwen4moe_think_budget.py). GLM's role tokens are GLM's own setting

- docs/SETTINGS.md: 1 row: `MAYA_GLM_ROLE_STOP`

### tensor-parallel

Tensor parallel (--tp N) with a main GPU (--main-gpu)

- Flags: `--main-gpu` (hy4), `--tp` (ds4, mm3, hy4), `--tp-chunk` (mm3), `--tp-ffn-rows` (mm3)
- INFO / STAT keys: `split_tp` (ik2)
- docs/SETTINGS.md: 6 rows: `--main-gpu`, `--tp`, `--tp`, `--tp-chunk`, `--tp-ffn-rows`, `IK2_TP`

### thinking-budget

The thinking budget: think_budget closes the thinking with think_end

- GEN keys: `think_budget` (maya, ds4, mm3, hy4, ling), `think_end` (maya, ds4, mm3, hy4, ik2, ling)

### thinking-config

The config's thinking budget and the server's answer reserve ("thinking_budget", MAYA_GLM_THINK_RESERVE, MAYA_GLM_ANSWER_RESERVE) - the config's thinking_budget and the dashboard's field are every family's (tools/maya_quants.py, THINK_BUDGET_MAX 262144 for Qwen4's card) and the server's MAYA_GLM_THINK_RESERVE / MAYA_GLM_ANSWER_RESERVE floors are read in lowered_think_budget for every family (serve/test_glm_answer_reserve.py); a small max_tokens lowers a Qwen4 budget (serve/test_qwen4moe_api.py)

- docs/SETTINGS.md: 3 rows: `"thinking_budget"`, `MAYA_GLM_ANSWER_RESERVE`, `MAYA_GLM_THINK_RESERVE`

### thinking-levels

Thinking levels per request ("reasoning_effort": none / low / high / max for Qwen4) - the effort map (none / low / high / max, xhigh read too) in the template branch and the output parser, the stop ids and state.js's qwen4 family are tested against the goldens of tests/qwen4moe/chat/; tools/maya_quants.py's thinking budget is the row thinking-config

- docs/SETTINGS.md: 1 row: `"reasoning_effort"`

### thinking-soft

The thinking budget's soft close and the server's stop tables (think_soft, think_stop, think_weak, think_dig); the server's late close of the thinking (MAYA_LATE_CLOSE)

- GEN keys: `think_dig` (ds4, ik2), `think_soft` (ds4, ik2), `think_stop` (ds4, ik2), `think_weak` (ds4, ik2)
- docs/SETTINGS.md: 1 row: `MAYA_LATE_CLOSE`

### unified-memory

Unified memory (integrated GPUs, Strix Halo, DGX Spark): one pool for experts and system

- docs/SETTINGS.md: 4 rows: `MAYA_DS4_COPY_ALL`, `MAYA_DS4_UMA_CAP`, `MAYA_DS4_UMA_FREE`, `MAYA_DS4_UMA_HEADROOM_GIB`

### version-help

--version and --help - --version prints `maya-qwen4moe <version>`, --help the usage, each exit code 0 (q4_main.cpp); serve/test_qwen4moe_contract.py's test_29 runs them

- Flags: `--help` (maya, ds4, ling), `--version` (ds4)
- docs/SETTINGS.md: 1 row: `--version`

### vision

Pictures read by the engine's own tower (--vision, --mmproj, ling --image / --mmi1); INFO vision and the picture geometry; the tower's VRAM lent while a picture is read (vision_room, --vision-gpu) - video goes through the same tower (3A); vision_lend is the row vision-lend

- Flags: `--image` (ling), `--image-token` (ik2), `--mmi1` (ling), `--mmproj` (ling), `--vision` (maya, ds4, mm3, hy4, ling), `--vision-gpu` (mm3)
- INFO / STAT keys: `image_end` (mm3, hy4, ling), `image_start` (mm3, hy4, ling), `image_token` (ds4, mm3, hy4, ling), `vision` (ds4, mm3, hy4, ling), `vision_gpu` (ds4), `vision_max_pixels` (mm3, hy4, ling), `vision_max_tokens` (ds4), `vision_max_wh_ratio` (ds4), `vision_merge` (ds4, mm3, hy4, ling), `vision_mib` (ds4), `vision_min_pixels` (ds4, mm3, hy4, ling), `vision_patch` (ds4, mm3, hy4, ling), `vision_room` (ds4, hy4, ling), `vision_room_mib` (ds4, hy4, ling)
- docs/SETTINGS.md: 8 rows: `--vision`, `--vision`, `--vision-gpu`, `HY4_VISION_F32`, `HY4_VISION_FP16`, `HY4_VISION_LEND`, `MAYA_DS4_VISION_RESIDENT`, `MAYA_VIDEO_MAX_FRAMES`
- Branches: 1 in `serve/server.py:vision_plan`

### vision-lend

VRAM lent to the external maya-vision encoder (INFO vision_lend, VLEND / VRECLAIM)

- INFO / STAT keys: `vision_lend` (maya, ling)

### vram-reserve

VRAM kept free beside the engine (--reserve-gb, --reserve-mib, --vram-reserve-mib, --vram-reserve-later-mib); maya.py's set_vram_reserve

- Flags: `--reserve-gb` (mm3, hy4, ling), `--reserve-mib` (ds4), `--vram-reserve-later-mib` (maya), `--vram-reserve-mib` (maya)
- docs/SETTINGS.md: 5 rows: `--reserve-gb`, `--reserve-gb`, `--vram-reserve-later-mib`, `--vram-reserve-mib`, `--vram-reserve-mib`
- Branches: 5 in `maya.py:set_vram_reserve`

### watchdog

A watchdog: a stalled step ends the request instead of hanging (INFO watchdog_s) - a request that makes no progress for watchdog_s ends as a hang (q4_serve.cpp's watchdog thread); INFO watchdog_s and MAYA_Q4_WATCHDOG_S set it: tests/qwen4moe/test_serve.cpp test_watchdog

- INFO / STAT keys: `watchdog_s` (ik2)
- docs/SETTINGS.md: 3 rows: `MAYA_DS4_WATCHDOG_S`, `MAYA_GLM_STALL_S`, `MAYA_WATCHDOG_S`

### windows-commit

Windows: the pinned and commit caps reported (INFO gpu_commit_capped_gb, pagefile_hint_gb)

- INFO / STAT keys: `gpu_commit_capped_gb` (maya, ds4), `pagefile_hint_gb` (maya, ds4)

## 4. The items

### 4.1 Flags

| Flag | Engines | Row |
| --- | --- | --- |
| `--ablate` | maya, ds4, mm3, hy4, ik2 | ablation |
| `--ablate-default` | maya, ds4, mm3, hy4, ik2 | ablation |
| `--ablate-layer` | maya, ds4, mm3, hy4, ik2 | ablation |
| `--ablate-scale` | maya, ds4, mm3, hy4, ik2 | ablation |
| `--adapt-every` | maya | expert-hot-cache |
| `--adapt-swaps` | maya | expert-hot-cache |
| `--auto-sort-gpus` | ling | gpu-auto-sort |
| `--batch` | mm3 | standalone-run |
| `--bench-experts` | hy4 | bench-lane |
| `--bench-lane` | hy4, ling | bench-lane |
| `--bench-tokens` | hy4 | bench-lane |
| `--cache-gb` | mm3, ik2 | expert-vram-tier |
| `--cal-file` | ling | calibration |
| `--calibrate-decode` | mm3 | calibration |
| `--calibrate-prefill` | mm3 | calibration |
| `--check-logits` | maya | maya-measure |
| `--check-sampling` | ik2 | spec-sampling |
| `--chunk` | mm3, hy4, ik2 | prefill-chunk |
| `--chunks` | hy4 | quality-modes |
| `--control-vector` | maya | control-vectors |
| `--control-vector-layer-range` | maya | control-vectors |
| `--control-vector-scaled` | maya | control-vectors |
| `--cpu-oracle-q8-0` | maya | maya-native |
| `--cpu-threads` | ds4, mm3, hy4, ling | cpu-threads |
| `--ctx` | ik2 (alias of --max-context), ling (alias of --max-context) | max-context |
| `--cvec-dir` | maya | control-vectors |
| `--cvec-mode` | maya | control-vectors |
| `--decode-cache-every` | maya | checkpoints |
| `--device` | ling (alias of --gpus) | gpus |
| `--dflash` | maya | other-drafters |
| `--dfly2` | hy4 | other-drafters |
| `--direct` | ling | direct-io |
| `--draft` | hy4, ik2 | draft-length, other-drafters |
| `--draft-cum` | ling | draft-length |
| `--draft-floor` | hy4, ling | draft-length |
| `--draft-more` | hy4 | draft-length |
| `--draft-streak` | hy4 | draft-length |
| `--draft-sure` | hy4 | draft-length |
| `--draft-trial` | hy4 | draft-length |
| `--drafting` | hy4, ik2, ling | drafting-mode |
| `--dspark` | ds4, mm3 | other-drafters |
| `--dspark-conf` | ds4, mm3 | other-drafters |
| `--dspark-cost` | mm3 | other-drafters |
| `--dump` | ik2 | dump-logits |
| `--dump-decode-logits` | ling | dump-logits |
| `--dump-final-r` | maya | debug-dumps |
| `--dump-halves` | maya | debug-dumps |
| `--dump-image` | ds4, mm3, hy4 | encode-image |
| `--dump-layers` | maya | debug-dumps |
| `--dump-logits` | maya, ds4, mm3 | dump-logits |
| `--dump-mixed` | maya | debug-dumps |
| `--dump-residual` | maya | debug-dumps |
| `--dump-routing` | maya | debug-dumps |
| `--encode-image` | ds4, mm3, hy4 | encode-image |
| `--eos` | ds4, mm3, hy4, ik2 | end-ids |
| `--eos-ids` | maya | end-ids |
| `--ep` | ling | expert-parallel |
| `--expert-cache` | maya | expert-vram-tier |
| `--expert-cache-cpu-order` | maya | maya-measure |
| `--expert-cache-device1` | maya | expert-split-gpus |
| `--expert-cache-device2` | maya | expert-split-gpus |
| `--expert-cache-device3` | maya | expert-split-gpus |
| `--expert-cache-per-layer` | maya | expert-vram-tier |
| `--expert-cache-remote-placement` | maya | expert-split-gpus |
| `--expert-profile` | maya, ds4, mm3 | expert-profile |
| `--expert-profile-save` | maya | expert-profile |
| `--expert-profile-save-every` | maya | expert-profile |
| `--expert-vram-gib` | ling | expert-vram-tier |
| `--experts` | ds4 | experts-top-n |
| `--experts-from-gguf` | maya | expert-in-place |
| `--gen` | mm3, hy4, ik2 | standalone-run |
| `--gguf` | ling (alias of --model, -m) | model-file |
| `--glm-pack` | maya | glm-pack |
| `--glm-ram-resident` | maya | expert-ram-tier |
| `--glm-ram-slack` | maya | expert-ram-tier |
| `--gpu-fetch` | hy4 | expert-vram-tier |
| `--gpu-only-full` | maya | maya-measure |
| `--gpu-stages` | maya | maya-measure |
| `--gpus` | ds4, mm3, hy4, ik2, ling (alias of --device) | gpus |
| `--gr-fp32-activations` | maya | maya-native |
| `--gr-native-mmvf` | maya | maya-native |
| `--graph-only` | maya | maya-measure |
| `--graphs-check` | ds4 | cuda-graphs |
| `--greedy` | maya | standalone-run |
| `--help` | maya (alias of -h), ds4 (alias of -h), ling (alias of -h) | version-help |
| `--ids` | ds4, mm3, hy4 | standalone-run |
| `--image` | ling | vision |
| `--image-token` | ik2 | vision |
| `--images` | ds4, mm3, hy4 | encode-image |
| `--keep-canonical` | maya | maya-measure |
| `--kld` | hy4 | quality-modes |
| `--kld-save` | hy4 | quality-modes |
| `--kld-topk` | hy4 | quality-modes |
| `--kv` | maya, hy4, ling | kv-format |
| `--kv-cache` | mm3 | kv-format |
| `--kv-resident` | maya, mm3, hy4, ik2 | kv-streaming |
| `--kv-rot` | mm3 (alias of --kv-rotate) | kv-format |
| `--kv-rotate` | mm3 (alias of --kv-rot) | kv-format |
| `--kv-spill` | hy4 | kv-spill |
| `--kv-spill-dir` | hy4 | kv-spill |
| `--kv-streaming` | maya, mm3, hy4, ik2 | kv-streaming |
| `--lane-parity` | ling | repeatable |
| `--last` | mm3 | standalone-run |
| `--layer-split` | maya, ds4, mm3, hy4, ling | layer-split |
| `--logits-stride` | maya | standalone-run |
| `--lookahead` | ling | lookup-drafting |
| `--lookup` | hy4, ling | lookup-drafting |
| `--lookup-hot` | hy4 | lookup-drafting |
| `--lookup-match` | hy4 | lookup-drafting |
| `--lookup-max` | hy4 | lookup-drafting |
| `--main-gpu` | hy4 | tensor-parallel |
| `--marks-check` | ds4 | check-modes |
| `--max-context` | maya, ds4, mm3, hy4, ik2 (alias of --ctx), ling (alias of --ctx) | max-context |
| `--max-new` | maya | standalone-run |
| `--mix-k-gpu` | ling | expert-vram-tier |
| `--mixed-plan` | ds4 | mixed-vendors |
| `--mmap-experts` | maya, ds4 | expert-in-place |
| `--mmi1` | ling | vision |
| `--mmproj` | ling | vision |
| `--model` | ik2, ling (alias of --gguf, -m) | model-file |
| `--mtp` | maya, hy4, ling | mtp-drafting |
| `--mtp-check` | ling | mtp-drafting |
| `--mtp-max-t` | maya | mtp-drafting |
| `--mtp-window` | maya | mtp-drafting |
| `--multi-check` | ds4 | check-modes |
| `--n` | ds4 | standalone-run |
| `--n-predict` | ling | standalone-run |
| `--native` | maya | maya-native |
| `--native-bf16` | maya | maya-native |
| `--native-bf16-extra` | maya | maya-native |
| `--native-dense-gguf` | maya | maya-native |
| `--native-flash-attn-short` | maya | maya-native |
| `--native-gdn` | maya | maya-native |
| `--native-head-gguf` | maya | maya-native |
| `--native-moe-combine` | maya | maya-native |
| `--native-ple-key` | maya | maya-native |
| `--native-ple-postops` | maya | maya-native |
| `--native-qsa` | maya | maya-native |
| `--native-qsa-indexer` | maya | maya-native |
| `--native-rope` | maya | maya-native |
| `--native-router` | maya | maya-native |
| `--no-auto-sort-gpus` | ling | gpu-auto-sort |
| `--no-cache-warm` | ling | ling-ab |
| `--no-capture` | maya | maya-measure |
| `--no-direct` | ling | direct-io |
| `--no-ep` | ling | expert-parallel |
| `--no-expert-cache` | ds4 | expert-vram-tier |
| `--no-fast-attn` | maya | maya-measure |
| `--no-fast-decode` | mm3 | mm3-ab |
| `--no-fast-select` | maya | maya-measure |
| `--no-fused-gdn` | maya | maya-measure |
| `--no-fused-gr` | maya | maya-measure |
| `--no-graph` | ling | cuda-graphs |
| `--no-hit-poke` | maya | maya-measure |
| `--no-host-worker` | maya | cpu-lane |
| `--no-pin-pool` | mm3 | expert-ram-tier |
| `--no-ple` | maya | ple-ab |
| `--no-ple-prefetch` | maya | ple-ab |
| `--no-pool` | maya | cpu-lane |
| `--no-prefill-borrow` | maya | prefill-lend |
| `--no-prefill-tune` | mm3 | prefill-gemm |
| `--no-profile` | ling | expert-profile |
| `--no-promo` | ling | expert-hot-cache |
| `--no-promote` | mm3 | expert-hot-cache |
| `--no-publish-kernel` | maya | maya-measure |
| `--no-spec-split` | maya | spec-follow |
| `--no-split-rows` | maya | maya-measure |
| `--no-stop` | ling | standalone-run |
| `--no-token-graph` | maya | maya-measure |
| `--offload` | ling | expert-vram-tier |
| `--pack` | maya, ds4, mm3, hy4 | model-pack |
| `--pack-info` | ds4 | model-info |
| `--parallel` | maya, ds4, mm3, hy4, ik2 | parallel |
| `--part-from` | ds4 | part-server |
| `--part-serve` | ds4 | part-server |
| `--parts-check` | ds4 | check-modes |
| `--pcie-frac` | maya | pcie-cpu-split |
| `--pcie-mode` | maya | pcie-cpu-split |
| `--pin-engram` | hy4 | hy4-internals |
| `--pin-experts` | hy4 | hy4-internals |
| `--pin-ram-gib` | ling | expert-ram-tier |
| `--ple-delay-us` | maya | ple-ab |
| `--ple-gguf` | maya | ple-table |
| `--ple-inflight` | maya | ple-table |
| `--ple-io` | maya | ple-table |
| `--ple-row-cache` | maya | ple-table |
| `--ple-sync-submit` | maya | ple-ab |
| `--pool-workers` | maya | cpu-lane |
| `--ppl` | ds4, mm3 | quality-modes |
| `--prefill` | maya, ling | prefill-lend |
| `--prefill-block` | ling | prefill-gemm |
| `--prefill-chunk` | ds4, ling | prefill-chunk |
| `--prefill-gemm` | mm3 | prefill-gemm |
| `--prefill-tune` | mm3 | prefill-gemm |
| `--prefill-until` | maya | maya-measure |
| `--print-text` | ling | standalone-run |
| `--profile` | mm3, hy4, ling | expert-profile |
| `--profile-out` | ds4, mm3, hy4, ling | expert-profile |
| `--profile-readonly` | ds4 | expert-profile |
| `--profile-run` | ds4 | expert-profile |
| `--promote-lag` | mm3 | expert-hot-cache |
| `--prompt` | ling | standalone-run |
| `--prompt-cache` | maya | checkpoints |
| `--prompt-cache-every` | maya | checkpoints |
| `--prompt-cache-root` | maya | checkpoints |
| `--prompt-ids` | ling | standalone-run |
| `--ram-cap-gib` | ling | expert-ram-tier |
| `--recalibrate` | ling | calibration |
| `--remote-part` | ds4 | part-server |
| `--repeatable` | ds4, ling | repeatable |
| `--reserve-gb` | mm3, hy4, ling | vram-reserve |
| `--reserve-mib` | ds4 | vram-reserve |
| `--resident-cap` | mm3 | expert-vram-tier |
| `--resident-cpu-experts` | maya | expert-in-place |
| `--restore-dir` | ling | kept-conversations |
| `--restore-dir-max-mb` | ling | kept-conversations |
| `--room-report` | hy4 | room-report |
| `--rows-check` | mm3 | check-modes |
| `--sampler-test` | ds4 | spec-sampling |
| `--score` | mm3 | quality-modes |
| `--seed` | maya, ds4, ling | standalone-run |
| `--serve` | maya, ds4, mm3, hy4, ik2, ling | serve-protocol |
| `--serve-ik2` | ik2 | serve-own-protocol |
| `--shared-late` | maya | maya-measure |
| `--short-read` | maya | maya-measure |
| `--size` | ds4, mm3, hy4 | encode-image |
| `--snap-every` | hy4 | checkpoints |
| `--spec` | maya | draft-length |
| `--spec-corrupt` | maya | spec-follow |
| `--spec-eval` | ds4 | check-modes |
| `--spec-follow` | maya | spec-follow |
| `--spec-follow-save` | maya | spec-follow |
| `--spec-k` | ling | draft-length |
| `--spec-min-p` | maya | draft-length |
| `--spec-oracle` | maya | spec-follow |
| `--spec-split` | maya | spec-follow |
| `--split-device` | maya | layer-split |
| `--ssd-cache` | ds4 | ssd-cache |
| `--ssd-policy` | ds4 | ssd-cache |
| `--stage-timing` | maya | maya-measure |
| `--staging` | mm3 | expert-vram-tier |
| `--stats` | maya | maya-measure |
| `--stop-eos` | maya | end-ids |
| `--stream-token` | maya | maya-measure |
| `--suffix-draft` | maya, ds4, mm3 | lookup-drafting |
| `--sync-every-layer` | maya | maya-measure |
| `--temp` | ling | standalone-run |
| `--temperature` | maya, ds4 | standalone-run |
| `--threads` | ds4, ik2 | cpu-lane |
| `--tokenize-bin` | ling | standalone-run |
| `--tokens` | maya, ik2 | standalone-run |
| `--tokens-file` | maya | standalone-run |
| `--top` | hy4 | debug-dumps |
| `--top-k` | maya, ling | standalone-run |
| `--top-p` | maya, ling | standalone-run |
| `--tp` | ds4, mm3, hy4 | tensor-parallel |
| `--tp-chunk` | mm3 | tensor-parallel |
| `--tp-ffn-rows` | mm3 | tensor-parallel |
| `--trace` | hy4 | debug-dumps |
| `--turn-token` | maya | checkpoints |
| `--verbose` | ds4 (alias of -v), mm3, hy4 (alias of -v) | debug-dumps |
| `--version` | ds4 | version-help |
| `--vision` | maya, ds4, mm3, hy4, ling | vision |
| `--vision-dump-emb` | ling | encode-image |
| `--vision-gpu` | mm3 | vision |
| `--vram-experts` | ds4, hy4 | expert-vram-tier |
| `--vram-reserve-later-mib` | maya | vram-reserve |
| `--vram-reserve-mib` | maya | vram-reserve |
| `--window` | ds4 | standalone-run |
| `--write-ref` | mm3 | quality-modes |

### 4.2 INFO and STAT keys

A key's kind: INFO or STAT (a line that starts with the word), fragment (a piece the same function adds to one).

| Key | Engines (kind) | Row |
| --- | --- | --- |
| `ablate` | maya (INFO), ds4 (INFO), mm3 (INFO), hy4 (INFO), ik2 (INFO) | ablation |
| `ablate_default` | maya (INFO), ds4 (INFO), mm3 (INFO), hy4 (INFO), ik2 (INFO) | ablation |
| `active` | maya (STAT), ds4 (fragment), mm3 (STAT), ik2 (STAT) | parallel |
| `ahead_hit` | ds4 (fragment) | expert-tier-stats |
| `ahead_pf` | ds4 (fragment) | expert-tier-stats |
| `arch` | ling (INFO) | identity |
| `arena_mib` | maya (INFO) | arena-mib |
| `attn_sub` | hy4 (INFO) | prefill-chunk |
| `cap_bytes` | hy4 (fragment) | hy4-internals |
| `context` | maya (INFO), ds4 (INFO), ling (INFO) | max-context |
| `cpu` | ds4 (fragment), mm3 (STAT), hy4 (STAT), ik2 (fragment) | cpu-lane |
| `cpu_experts` | ds4 (INFO), mm3 (INFO) | pcie-cpu-split |
| `cpu_n` | ds4 (fragment) | cpu-lane |
| `cpu_threads` | maya (INFO), ds4 (INFO), mm3 (INFO), ling (INFO) | cpu-threads |
| `cpu_threads_max` | maya (INFO) | pcie-cpu-split |
| `ctx` | mm3 (INFO), hy4 (INFO), ik2 (INFO), ling (INFO) | max-context |
| `cvec` | maya (INFO) | control-vectors |
| `dflash` | maya (INFO) | other-drafters |
| `dfly2` | hy4 (INFO) | other-drafters |
| `disk` | maya (STAT), ds4 (fragment), ik2 (fragment), ling (STAT) | expert-tier-stats |
| `disk_gb` | maya (STAT), ds4 (fragment), mm3 (STAT) | expert-tier-stats |
| `disk_mb` | ds4 (fragment) | expert-tier-stats |
| `draft` | hy4 (INFO) | drafting-mode |
| `draft_acc` | maya (STAT), ds4 (fragment), mm3 (fragment), hy4 (fragment), ik2 (fragment), ling (STAT) | draft-stats |
| `draft_ms` | ds4 (fragment), ik2 (fragment), ling (STAT) | draft-stats |
| `draft_off` | maya (STAT), ds4 (fragment), mm3 (fragment), hy4 (fragment), ik2 (fragment), ling (STAT) | draft-stats |
| `draft_rounds` | ds4 (fragment), ik2 (fragment), ling (STAT) | draft-stats |
| `drafting` | ik2 (INFO) | drafting-mode |
| `drafts` | ds4 (fragment), mm3 (fragment), hy4 (fragment) | draft-stats |
| `dspark` | mm3 (INFO), hy4 (INFO), ik2 (INFO), ling (INFO) | other-drafters |
| `eg_cache_cap` | ds4 (fragment) | ple-table |
| `eg_cache_row_bytes` | ds4 (fragment) | ple-table |
| `eg_cache_rows` | ds4 (fragment) | ple-table |
| `eg_lookup_hits` | ds4 (fragment) | ple-table |
| `eg_lookup_reads` | ds4 (fragment) | ple-table |
| `eg_lookup_rows` | ds4 (fragment) | ple-table |
| `eg_prefetch_hits` | ds4 (fragment) | ple-table |
| `eg_prefetch_io_ms` | ds4 (fragment) | ple-table |
| `eg_prefetch_reads` | ds4 (fragment) | ple-table |
| `eg_prefetch_rows` | ds4 (fragment) | ple-table |
| `eg_prefetch_wait_ms` | ds4 (fragment) | ple-table |
| `engine` | maya (INFO), ds4 (INFO), mm3 (INFO), hy4 (INFO), ik2 (INFO), ling (INFO) | identity |
| `engine_kind` | maya (INFO), ds4 (INFO), mm3 (INFO), hy4 (INFO), ik2 (INFO), ling (INFO) | identity |
| `engram_layers` | ds4 (INFO) | ple-table |
| `engram_lookups` | ds4 (INFO) | ple-table |
| `engram_ms` | ds4 (fragment), hy4 (STAT/fragment) | ple-table |
| `expert_cache_mib` | maya (INFO), ling (INFO) | expert-vram-tier |
| `expert_slots` | maya (INFO), ds4 (INFO), mm3 (INFO), hy4 (INFO), ling (INFO) | experts-info |
| `experts` | maya (INFO), mm3 (INFO), hy4 (INFO), ik2 (INFO), ling (INFO) | experts-info |
| `experts_vram` | mm3 (INFO) | expert-vram-tier |
| `gpu_commit_capped_gb` | maya (INFO), ds4 (INFO) | windows-commit |
| `gpus` | ik2 (INFO) | expert-split-gpus |
| `graphs` | ling (STAT) | cuda-graphs |
| `helper` | ds4 (fragment) | helper-gpu |
| `helper_allocated_bytes` | ds4 (INFO) | helper-gpu |
| `helper_dead` | ds4 (fragment) | helper-gpu |
| `helper_fb` | ds4 (fragment) | helper-gpu |
| `helper_gpu` | ds4 (INFO) | helper-gpu |
| `helper_held` | ds4 (fragment) | helper-gpu |
| `helper_ms` | ds4 (fragment) | helper-gpu |
| `helper_slots` | ds4 (INFO) | helper-gpu |
| `image_end` | mm3 (INFO), hy4 (INFO), ling (INFO) | vision |
| `image_start` | mm3 (INFO), hy4 (INFO), ling (INFO) | vision |
| `image_token` | ds4 (INFO), mm3 (INFO), hy4 (INFO), ling (INFO) | vision |
| `kv` | maya (INFO), ds4 (INFO), mm3 (INFO), ik2 (INFO), ling (INFO) | kv-format |
| `kv_cap` | ik2 (fragment) | kv-usage |
| `kv_gb` | ik2 (fragment), ling (STAT) | kv-usage |
| `kv_host_gb` | hy4 (INFO), ik2 (INFO) | kv-streaming |
| `kv_resident` | maya (INFO), ds4 (INFO), mm3 (fragment), hy4 (INFO), ik2 (INFO) | kv-streaming |
| `kv_streaming` | hy4 (INFO), ik2 (INFO) | kv-streaming |
| `kv_used` | ik2 (fragment) | kv-usage |
| `lane` | ik2 (INFO) | cpu-lane |
| `launches` | ling (STAT) | cuda-graphs |
| `logit_bias` | maya (INFO), ds4 (INFO) | logit-bias |
| `logprobs` | ds4 (INFO) | logprobs |
| `lookup` | maya (INFO), ik2 (INFO) | lookup-drafting |
| `model` | mm3 (INFO), hy4 (INFO), ik2 (INFO), ling (INFO) | engine-name-info |
| `ms_tok` | maya (STAT), ds4 (fragment), mm3 (STAT), hy4 (STAT), ik2 (STAT), ling (STAT) | speed-stat |
| `mtp` | maya (INFO/fragment), hy4 (INFO), ling (INFO) | mtp-drafting |
| `mtp_max` | maya (INFO) | mtp-drafting |
| `pagefile_hint_gb` | maya (INFO), ds4 (INFO) | windows-commit |
| `parallel` | hy4 (INFO), ik2 (INFO) | parallel |
| `path` | ik2 (INFO) | ik2-path-info |
| `pcie` | ds4 (fragment), mm3 (fragment) | pcie-cpu-split |
| `pcie_frac` | maya (INFO) | pcie-cpu-split |
| `pcie_share` | maya (INFO), ling (INFO) | pcie-cpu-split |
| `pool_workers` | maya (INFO) | cpu-lane |
| `prefill_batched` | maya (INFO) | prefill-lend |
| `promo` | maya (STAT), ds4 (fragment), mm3 (STAT), ik2 (fragment), ling (STAT) | expert-tier-stats |
| `ram` | ds4 (fragment) | expert-tier-stats |
| `ram_experts` | ds4 (INFO) | expert-ram-tier |
| `ram_fetch` | maya (STAT), ds4 (fragment), ik2 (fragment), ling (STAT) | expert-tier-stats |
| `ram_gb` | maya (INFO/STAT), ds4 (fragment), mm3 (STAT), ik2 (fragment), ling (INFO/STAT) | expert-tier-stats |
| `ram_kind` | ds4 (fragment) | expert-tier-stats |
| `ram_slots` | maya (INFO/STAT), mm3 (INFO), ling (INFO/STAT) | experts-info |
| `ram_used` | maya (STAT), ds4 (fragment), mm3 (STAT), ik2 (fragment), ling (STAT) | expert-tier-stats |
| `rank_layers` | hy4 (fragment) | hy4-internals |
| `reserve_short` | maya (INFO), ds4 (INFO), mm3 (INFO), hy4 (INFO) | late-reserve |
| `rid` | hy4 (fragment) | parallel |
| `room_drafter` | hy4 (fragment) | room-report |
| `room_gpus` | hy4 (fragment) | room-report |
| `room_joint` | hy4 (fragment) | room-report |
| `room_mtp` | hy4 (fragment) | room-report |
| `room_rows` | hy4 (fragment) | room-report |
| `room_streamed` | hy4 (fragment) | room-report |
| `room_tp` | hy4 (fragment) | room-report |
| `selected_bytes` | hy4 (INFO) | hy4-internals |
| `skip_on` | ds4 (fragment) | expert-skip |
| `skipped` | ds4 (fragment) | expert-skip |
| `slot_disk` | ds4 (fragment) | kept-conversations |
| `slot_ram` | ds4 (fragment) | kept-conversations |
| `slot_ram_bytes` | ds4 (fragment) | kept-conversations |
| `slot_ram_cap` | ds4 (fragment) | kept-conversations |
| `spec` | maya (INFO), ling (INFO) | drafting-mode |
| `spec_min_p` | maya (INFO) | draft-length |
| `split_tp` | ik2 (INFO) | tensor-parallel |
| `ssd_gb` | ling (INFO/STAT) | expert-tier-stats |
| `ssd_slots` | ling (INFO/STAT) | expert-tier-stats |
| `starts` | ik2 (INFO) | starts |
| `store_hit` | ds4 (fragment) | ssd-cache |
| `store_miss` | ds4 (fragment) | ssd-cache |
| `store_wait_ms` | ds4 (fragment) | ssd-cache |
| `think` | ik2 (INFO) | ik2-thinking |
| `tok_s` | maya (STAT), ds4 (fragment), mm3 (STAT), hy4 (STAT), ik2 (STAT), ling (STAT) | speed-stat |
| `verify_ms` | ds4 (fragment), ik2 (fragment), ling (STAT) | draft-stats |
| `vision` | ds4 (INFO), mm3 (INFO), hy4 (INFO), ling (INFO) | vision |
| `vision_gpu` | ds4 (INFO) | vision |
| `vision_lend` | maya (INFO), ling (INFO) | vision-lend |
| `vision_max_pixels` | mm3 (INFO), hy4 (INFO), ling (INFO) | vision |
| `vision_max_tokens` | ds4 (INFO) | vision |
| `vision_max_wh_ratio` | ds4 (INFO) | vision |
| `vision_merge` | ds4 (INFO), mm3 (INFO), hy4 (INFO), ling (INFO) | vision |
| `vision_mib` | ds4 (INFO) | vision |
| `vision_min_pixels` | ds4 (INFO), mm3 (INFO), hy4 (INFO), ling (INFO) | vision |
| `vision_patch` | ds4 (INFO), mm3 (INFO), hy4 (INFO), ling (INFO) | vision |
| `vision_room` | ds4 (INFO), hy4 (INFO), ling (INFO/STAT) | vision |
| `vision_room_mib` | ds4 (INFO), hy4 (INFO), ling (INFO) | vision |
| `vram_free_mib` | maya (INFO) | late-reserve |
| `vram_gb` | maya (INFO/STAT), ds4 (fragment), mm3 (STAT), hy4 (INFO), ik2 (fragment), ling (INFO/STAT) | expert-tier-stats |
| `vram_hit` | maya (STAT), ds4 (fragment), mm3 (STAT), hy4 (STAT), ik2 (fragment), ling (STAT) | expert-tier-stats |
| `vram_slots` | maya (INFO/STAT), hy4 (INFO), ling (INFO/STAT) | expert-vram-tier |
| `vram_used` | maya (STAT), ds4 (fragment), mm3 (STAT), ik2 (fragment), ling (STAT) | expert-tier-stats |
| `watchdog_s` | ik2 (INFO) | watchdog |

Keys whose name the engine fills in at run time (checked by hand; the rows of the keys they write cover them):

- mm3, `src/mm3/mm3_main.cpp`: `STAT %s=`

### 4.3 GEN keys

| GEN key | Engines | Row |
| --- | --- | --- |
| `ablate` | maya, ds4, mm3, hy4, ik2 | ablation |
| `cold` | ds4 | check-modes |
| `cpu_threads` | maya | request-tuning-keys |
| `cvec` | maya | control-vectors |
| `dspark_conf` | ds4, mm3, hy4 | other-drafters |
| `dspark_cum` | ds4 | other-drafters |
| `logit_bias` | maya, ds4 | logit-bias |
| `logprobs` | ds4 | logprobs |
| `lookup` | ling | lookup-drafting |
| `lookup_trust` | ds4, mm3 | request-tuning-keys |
| `marks` | ds4, ling | restore-points |
| `min_p` | maya, ds4, mm3, hy4, ling | sampling |
| `miss_skip_from` | maya | request-tuning-keys |
| `miss_skip_w` | maya | request-tuning-keys |
| `pcie_frac` | maya | request-tuning-keys |
| `penalty_freq` | maya, ds4, mm3, hy4, ling | sampling |
| `penalty_last_n` | maya, ds4, mm3, hy4, ling | sampling |
| `penalty_present` | maya, ds4, mm3, hy4, ling | sampling |
| `penalty_repeat` | maya, ds4, mm3, hy4, ling | sampling |
| `read_chunks` | maya | request-tuning-keys |
| `rid` | maya, ds4, mm3, hy4, ik2 | parallel |
| `seed` | maya, ds4, mm3, hy4, ik2, ling | sampling |
| `shared` | ds4, ling | restore-points |
| `spec` | maya, ds4, mm3, hy4, ik2, ling | request-tuning-keys |
| `spec_cum` | maya, ds4, ling | request-tuning-keys |
| `spec_min_p` | maya, ds4, mm3, hy4 | request-tuning-keys |
| `spec_n_min` | maya | request-tuning-keys |
| `starts` | ik2 | starts |
| `suffix_draft` | ds4, mm3, ling | request-tuning-keys |
| `tail` | ds4, ling | restore-points |
| `temperature` | maya, ds4, mm3, hy4, ik2, ling | sampling |
| `think_after` | ik2 | ik2-thinking |
| `think_budget` | maya, ds4, mm3, hy4, ling | thinking-budget |
| `think_dig` | ds4, ik2 | thinking-soft |
| `think_end` | maya, ds4, mm3, hy4, ik2, ling | thinking-budget |
| `think_hard` | ik2 | ik2-thinking |
| `think_open` | ik2 | ik2-thinking |
| `think_soft` | ds4, ik2 | thinking-soft |
| `think_stop` | ds4, ik2 | thinking-soft |
| `think_weak` | ds4, ik2 | thinking-soft |
| `top_k` | maya, ds4, mm3, hy4, ik2, ling | sampling |
| `top_p` | maya, ds4, mm3, hy4, ik2, ling | sampling |

### 4.4 docs/SETTINGS.md rows

Each row of a setting table, by section: the names in its first cell, whose setting it is, and its row here.


#### Tuning and settings

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_GLM_EXPERT_HELPER` | maya | helper-gpu |
| `MAYA_GLM_EXPERT_HELPER, MAYA_GLM_HELPER_EXE, MAYA_GLM_HELPER_DEVICE` | maya | helper-gpu |
| `MAYA_GLM_HELPER_PROMPT` | maya | helper-gpu |
| `MAYA_GLM_HELPER_STAGED` | maya | helper-gpu |
| `MAYA_GLM_PF_STREAMS` | maya | maya-internals |
| `MAYA_GLM_PF_DOT` | maya | maya-internals |
| `MAYA_GLM_LINK_PF_ROWS16` | maya | maya-internals |
| `MAYA_GLM_LINK_SPLIT` | maya | maya-internals |
| `MAYA_GLM_HELPER_DMABUF` | maya | helper-gpu |
| `MAYA_GLM_HELPER_REG_DISCRETE` | maya | helper-gpu |
| `MAYA_GLM_HELPER_EXL3` | maya | helper-gpu |
| `MAYA_GLM_HELPER_OVERLAP` | maya | helper-gpu |
| `MAYA_GLM_HELPER_COVER` | maya | helper-gpu |
| `MAYA_GLM_HELPER_CHECK` | maya | helper-gpu |
| `MAYA_GLM_HELPER_ZEROCOPY` | maya | helper-gpu |
| `MAYA_GLM_LINK_MULTI, MAYA_GLM_HELPER_WIN, MAYA_GLM_HELPER_WIN_CHECK` | maya | helper-gpu |
| `MAYA_GLM_HELPER_WARM` | maya | helper-gpu |
| `MAYA_GLM_WIN_ONCE` | maya | maya-internals |
| `MAYA_GLM_WIN_WAIT_ROWS` | maya | maya-internals |
| `MAYA_GLM_RAM_HEADROOM_GB` | maya | expert-ram-tier |
| `MAYA_GLM_RAM_GB` | maya | expert-ram-tier |
| `MAYA_GLM_PIN_ROOM_MB` | maya | expert-ram-tier |
| `MAYA_GLM_PIN_MEASURE_FIRST` | maya | maya-internals |
| `MAYA_GLM_POOL_CHECK_WAIT_MS` | maya | maya-internals |
| `MAYA_GLM_COMPLETE_POOL` | maya | maya-internals |
| `MAYA_GLM_RESIDENT_SKIP` | maya | expert-skip |
| `MAYA_GLM_FLUSH, MAYA_GLM_PREFILL_FLUSH` | maya | maya-internals |
| `MAYA_GLM_RAM_RESIDENT` | maya | expert-ram-tier |
| `MAYA_GLM_RAM_BALANCED` | maya | expert-ram-tier |
| `MAYA_GLM_SPLIT` | maya | layer-split |
| `MAYA_GLM_TP` | maya | maya-internals |
| `MAYA_GLM_TP_SLICE_READ` | maya | maya-internals |
| `MAYA_GLM_PARALLEL_LOAD` | maya | layer-split |
| `MAYA_GLM_CPU_LANE` | maya | cpu-lane |
| `MAYA_GLM_CPU_LANE_MAX` | maya | cpu-lane |
| `MAYA_GLM_ROW_HALVES` | maya | numa |
| `MAYA_GLM_LANE_CPUS<n>` | maya | cpu-lane |
| `MAYA_GLM_POOL_CPUS, MAYA_GLM_SVC_CPUS<n>` | maya | cpu-lane |
| `MAYA_GLM_LANE_PROF` | maya | maya-internals |
| `MAYA_GLM_PF_CE` | maya | maya-internals |
| `MAYA_GLM_CPU_LANE<n>` | maya | cpu-lane |
| `MAYA_GLM_CPU_PIN` | maya | cpu-lane |
| `MAYA_GLM_CPU_SHARED` | maya | cpu-lane |
| `MAYA_GLM_CPU_CONCURRENT` | maya | cpu-lane |
| `MAYA_GLM_SAME_ANSWERS` | maya | repeatable |
| `MAYA_GLM_CPU_CAL` | maya | calibration |
| `MAYA_GLM_LANE_STEPS` | maya | pcie-cpu-split |
| `MAYA_GLM_KDA_GRAPH` | maya | maya-internals |
| `MAYA_GLM_KDA_WY` | maya | maya-internals |
| `MAYA_GLM_DSA_FFN_GRAPH` | maya | maya-internals |
| `MAYA_GLM_HC_COOP_GRAPH` | maya | maya-internals |
| `MAYA_GLM_CPU_SPLIT` | maya | pcie-cpu-split |
| `MAYA_GLM_PCIE_SHARE` | maya | pcie-cpu-split |
| `MAYA_GLM_CPU_RETIME` | maya | pcie-cpu-split |
| `MAYA_GLM_P2P` | maya | layer-split |
| `MAYA_GLM_DUAL_PREFILL` | maya | maya-internals |
| `MAYA_GLM_PREFILL_CALC` | maya | maya-internals |
| `MAYA_GLM_PREFETCH_N` | maya | maya-internals |
| `MAYA_GLM_ROUTE_RANK` | maya | maya-internals |
| `MAYA_GLM_ROUTE_FAST` | maya | maya-internals |
| `MAYA_GLM_ROUTE_PROF` | maya | maya-internals |
| `MAYA_GLM_NUMA` | maya | numa |
| `MAYA_GLM_READ_CHUNKS` | maya | request-tuning-keys |
| `MAYA_GLM_STREAM_FETCH` | maya | maya-internals |
| `MAYA_GLM_PREFILL_W16_CACHE` | maya | maya-internals |
| `MAYA_GLM_PREFILL_CHUNK` | maya | prefill-chunk |
| `MAYA_PREFILL_LEND_PCT, MAYA_GLM_PREFILL_MB` | maya | prefill-lend |
| `MAYA_PREFILL_FAST_DEQUANT` | shared | maya-internals |
| `MAYA_GLM_LEND_PARK_LRU` | maya | prefill-lend |
| `MAYA_GLM_PREFILL_STABLE` | maya | maya-internals |
| `MAYA_GLM_PREFILL_BLAS` | maya | maya-internals |
| `MAYA_GLM_PROMPT_DSA` | maya | maya-internals |
| `MAYA_GLM_PROMPT_DSA_CHECK` | maya | maya-internals |
| `MAYA_GLM_PROMPT_DSA_HALF` | maya | maya-internals |
| `MAYA_GLM_PREFILL_TAIL_SKIP` | maya | maya-internals |
| `MAYA_GLM_PREFILL_WINDOW` | maya | maya-internals |
| `MAYA_GLM_PREFILL_FUSED` | maya | maya-internals |
| `MAYA_PF_WMMA` | shared | maya-internals |
| `MAYA_GLM_USAGE` | maya | expert-profile |
| `MAYA_GLM_SLOTS` | maya | kept-conversations |
| `MAYA_GLM_NO_REUSE` | maya | prefix-reuse |
| `MAYA_GLM_PREFIX_CUT` | maya | kept-conversations |
| `MAYA_GLM_SNAP_GEN` | maya | checkpoints |
| `MAYA_GLM_KEEP_CANCELLED` | maya | kept-conversations |
| `MAYA_GLM_CKPTS, MAYA_GLM_CKPT_EVERY` | maya | checkpoints |
| `MAYA_GLM_MULTI_CKPTS` | maya | checkpoints |
| `MAYA_GLM_SLOT_MIN, MAYA_GLM_SLOT_GB, MAYA_GLM_SLOT_DIR` | maya | kept-conversations |
| `MAYA_GLM_SLOT_KEEP, MAYA_GLM_SLOT_DAYS` | maya | kept-conversations |
| `MAYA_GLM_SEQS, MAYA_GLM_SEQ_CTX` | maya | parallel |
| `MAYA_GLM_SPLIT_ROWS` | maya | parallel |
| `MAYA_GLM_EVEN_GROUPS` | maya | maya-internals |
| `MAYA_GLM_SKIP_EMPTY` | maya | expert-skip |
| `MAYA_GLM_GROUP_EXPERTS` | maya | maya-internals |
| `MAYA_GLM_ROWS_BATCH` | maya | parallel |
| `MAYA_GLM_ROWS_ATTN` | maya | parallel |
| `MAYA_GLM_ROWS_SMALL` | maya | parallel |
| `MAYA_GLM_MULTI_MTP` | maya | mtp-drafting |
| `MAYA_GLM_MULTI_MTP_ROWS` | maya | mtp-drafting |
| `MAYA_GLM_MULTI_MTP_MAX` | maya | mtp-drafting |
| `MAYA_GLM_MULTI_MTP_VOCAB` | maya | mtp-drafting |
| `MAYA_GLM_PREFILL_INTERLEAVE` | maya | parallel |
| `MAYA_GLM_PREFILL_GAPS` | maya | maya-internals |
| `MAYA_GLM_PREFILL_MIN_CHUNKS` | maya | maya-internals |
| `MAYA_GLM_MULTI_ROOM, MAYA_GLM_MULTI_BOUNDARY, MAYA_GLM_MULTI_SPEC` | maya | parallel |
| `MAYA_GLM_PROMOTE` | maya | expert-hot-cache |
| `MAYA_GLM_PROMOTE_MIN` | maya | expert-hot-cache |
| `MAYA_GLM_PROMOTE_FILL` | maya | expert-hot-cache |
| `MAYA_GLM_VRAM_EVICT` | maya | expert-hot-cache |
| `MAYA_GLM_MV_RDNA` | maya | maya-internals |
| `MAYA_GLM_MTP_GGUF` | maya | mtp-drafting |
| `MAYA_GLM_MTP_KEEP` | maya | mtp-drafting |
| `MAYA_GLM_MTP_DECODE` | maya | mtp-drafting |
| `MAYA_GLM_TRUNK_KEEP, MAYA_GLM_TRUNK_KEEP_MAP` | maya | maya-internals |
| `MAYA_GLM_DISK_SKIP_W, MAYA_GLM_DISK_SKIP_FROM` | maya | expert-skip |
| `MAYA_GLM_MISS_SKIP_W, MAYA_GLM_MISS_SKIP_FROM` | maya | expert-skip |
| `MAYA_GLM_RESIDENT_TOPK, MAYA_GLM_RESIDENT_SKIP_W` | maya | expert-skip |
| `MAYA_GLM_ROUTE_AFFINITY` | maya | maya-internals |
| `MAYA_GLM_DEFER_CPU` | maya | maya-internals |
| `MAYA_GLM_SPEC_HEAD` | maya | mtp-drafting |
| `MAYA_GLM_SPEC_WIN` | maya | mtp-drafting |
| `MAYA_GLM_SPEC_CANCEL` | maya | spec-follow |
| `MAYA_GLM_SPEC_SAMPLE` | maya | spec-sampling |
| `MAYA_GLM_SPEC_FOLLOW` | maya | spec-follow |
| `MAYA_GLM_SPEC_FOLLOW_SAVE` | maya | spec-follow |
| `MAYA_GLM_STALL_S` | maya | watchdog |
| `MAYA_GLM_DRAIN_WAIT` | maya | maya-internals |
| `MAYA_GLM_WIN_SUBMIT` | maya | maya-internals |
| `MAYA_GLM_SERVICE_IDLE_MS` | maya | maya-internals |
| `MAYA_GLM_SERVICE_DEEP_S` | maya | maya-internals |
| `MAYA_GLM_SERVICE_NAP_US` | maya | maya-internals |
| `MAYA_GLM_SERVICE_SLEEP_MS` | maya | maya-internals |
| `MAYA_DS4_CPU_PREPARE_ROWS` | ds4 | cpu-lane |
| `MAYA_DS4_SERVICE_IDLE_MS` | ds4 | ds4-internals |
| `MAYA_DS4_SERVICE_DEEP_S` | ds4 | ds4-internals |
| `MAYA_DS4_SERVICE_NAP_US` | ds4 | ds4-internals |
| `MAYA_DS4_SERVICE_SLEEP_MS` | ds4 | ds4-internals |
| `MAYA_GLM_PREFILL_CPU` | maya | pcie-cpu-split |
| `MAYA_GLM_PREFILL_CPU_GATE` | maya | pcie-cpu-split |
| `MAYA_GLM_PREFILL_CPU_MIN_T` | maya | maya-internals |
| `MAYA_GLM_PRESTAGE_PROP` | maya | maya-internals |
| `MAYA_GLM_PREFILL_CPU_BASE` | maya | pcie-cpu-split |
| `MAYA_GLM_PRESTAGE` | maya | maya-internals |
| `MAYA_GLM_DISK_READERS` | maya | direct-io |
| `MAYA_GLM_PREFILL_TRACE` | maya | maya-internals |
| `MAYA_GLM_PREFILL_STAGES` | maya | maya-internals |
| `MAYA_GLM_PREFILL_KEEP` | maya | maya-internals |
| `MAYA_GLM_MMQ_RESERVE_MB` | maya | maya-internals |
| `MAYA_GLM_WARM_PROMPT` | maya | maya-internals |
| `MAYA_GLM_SGEMM_TF32` | maya | maya-internals |
| `MAYA_GLM_PREFILL_BF16_TC` | maya | maya-internals |
| `MAYA_GLM_KQ` | maya | maya-internals |
| `MAYA_GLM_CPU_MT` | maya | maya-internals |
| `MAYA_GLM_CPU_1T` | maya | maya-internals |
| `MAYA_IQ2XXS_1T` | shared | maya-internals |
| `MAYA_GLM_PREFILL_SUB` | maya | maya-internals |
| `MAYA_GLM_KV_INT8` | maya | kv-format |
| `--kv-streaming, --kv-resident` | shared | kv-streaming |
| `MAYA_GLM_DSA_SCORE` | maya | maya-internals |
| `MAYA_GLM_DSA_ALL` | maya | maya-internals |
| `MAYA_GLM_MLA_MMA` | maya | maya-internals |
| `MAYA_GLM_MLA_V70` | maya | maya-internals |
| `MAYA_GLM_INTEL_ATTN_XMX` | maya | maya-internals |
| `MAYA_GLM_INTEL_COPY_RECORDS` | maya | maya-internals |
| `MAYA_GLM_INTEL_PLAIN_RAM` | maya | maya-internals |
| `MAYA_GLM_INTEL_HELD` | maya | maya-internals |
| `MAYA_GLM_INTEL_WHOLE` | maya | maya-internals |
| `MAYA_GLM_INTEL_KERNEL_WAITS` | maya | maya-internals |
| `MAYA_GLM_INTEL_MV_Q4K` | maya | maya-internals |
| `MAYA_GLM_INTEL_MV_Q6K` | maya | maya-internals |
| `MAYA_DS4_INTEL_MV_Q6K` | ds4 | ds4-internals |
| `MAYA_GLM_INTEL_HC_WIDE` | maya | maya-internals |
| `MAYA_GLM_INTEL_DEVICES` | maya | maya-internals |
| `MAYA_GLM_MV_P100, MAYA_GLM_MV_P100_R` | maya | maya-internals |
| `MAYA_GLM_MTP_HEAD_SPLIT, MAYA_GLM_MTP_HEAD_SPLIT_CHECK` | maya | mtp-drafting |
| `MAYA_GLM_GU_STAGE` | maya | maya-internals |
| `MAYA_GLM_PREFILL_ATTN` | maya | maya-internals |
| `MAYA_GLM_EXL3_MMA_ROWS` | maya | maya-internals |
| `MAYA_EXL3_WMMA` | shared | exl3-internals |
| `MAYA_GLM_EXL3_MMA_ROWS_SHORT` | maya | maya-internals |
| `MAYA_GLM_EXL3_DECODE` | maya | maya-internals |
| `MAYA_EXL3_GU_SPLIT` | shared | exl3-internals |
| `MAYA_EXL3_WIN_TOK` | shared | exl3-internals |
| `MAYA_GLM_EXL3_ROT` | maya | maya-internals |
| `MAYA_GLM_MMQ_GLU` | maya | maya-internals |
| `MAYA_GLM_DROP_CACHE` | maya | direct-io |
| `MAYA_GLM_PROFILE_WEIGHT` | maya | expert-profile |
| `MAYA_GLM_LOOP_THINK, MAYA_GLM_LOOP_ANSWER` | maya | server-apis |
| `MAYA_GLM_WIN_PIPE` | maya | maya-internals |
| `MAYA_GLM_WIN_THREADS, MAYA_GLM_WIN_SKIP` | maya | maya-internals |
| `MAYA_GLM_KDA_BAK_PARALLEL` | maya | maya-internals |
| `MAYA_GLM_WIN_PROV` | maya | maya-internals |
| `MAYA_GLM_HEAD_SPLIT, MAYA_GLM_HEAD_SPLIT_CHECK` | maya | maya-internals |
| `MAYA_GLM_DUMP_LOGITS` | maya | dump-logits |
| `MAYA_GLM_DFLASH_HEAD_SPLIT` | maya | other-drafters |
| `MAYA_GLM_DFLASH_AHEAD` | maya | other-drafters |
| `MAYA_GLM_DFLASH_INJ_OVERLAP` | maya | other-drafters |
| `MAYA_GLM_WIN_COMMIT_WAIT` | maya | maya-internals |
| `MAYA_GLM_WIN_REPLAY` | maya | maya-internals |
| `MAYA_GLM_WIN_KDA_FUSED` | maya | maya-internals |
| `MAYA_GLM_WIN_LANES, MAYA_GLM_WIN_CPU, MAYA_GLM_WIN_STAGGER, MAYA_GLM_WIN_ALLCPU` | maya | maya-internals |
| `MAYA_GLM_CPU_PIN_1S` | maya | cpu-lane |
| `MAYA_GLM_X3_OVERSUB` | maya | maya-internals |
| `MAYA_GLM_WIN_CPU_MERGE` | maya | maya-internals |
| `MAYA_GLM_WIN_ALLCPU_MAX_T` | maya | maya-internals |
| `MAYA_GLM_WIN_STAGGER_MIN_T` | maya | maya-internals |
| `MAYA_GLM_WIN_BATCH` | maya | maya-internals |
| `MAYA_GLM_WIN_SCRATCH_16` | maya | maya-internals |
| `MAYA_GLM_WIN_FETCH_BATCH` | maya | maya-internals |
| `MAYA_GLM_WIN_FETCH_OVERLAP, MAYA_GLM_WIN_FETCH_SMS` | maya | maya-internals |
| `MAYA_GLM_WIN_FUSE_COMBINE` | maya | maya-internals |
| `MAYA_GLM_MV_BF16_W1` | maya | maya-internals |
| `MAYA_GLM_FETCH_SMS` | maya | maya-internals |
| `MAYA_GLM_WIN_DSA_PREP_BATCH` | maya | maya-internals |
| `MAYA_GLM_MV_EXACT_COLS, MAYA_GLM_WIN_HC_ROWS` | maya | maya-internals |
| `MAYA_GLM_WIN_MULTI` | maya | maya-internals |
| `MAYA_EXL3_MV12_OPT` | shared | exl3-internals |
| `MAYA_EXL3_K6_KCOOP` | shared | exl3-internals |
| `MAYA_EXL3_MV8_ZB` | shared | exl3-internals |
| `MAYA_EXL3_TC_COMPACT` | shared | exl3-internals |
| `MAYA_EXL3_TC_F16_ACC` | shared | exl3-internals |
| `MAYA_EXL3_TC_GU_MAX_BM, MAYA_EXL3_TC_DOWN_MAX_BM, MAYA_EXL3_TC_BM` | shared | exl3-internals |
| `MAYA_EXL3_TC_GU_BM64_F16` | shared | exl3-internals |
| `MAYA_EXL3_GU_X16` | shared | exl3-internals |
| `MAYA_GLM_GU22_TUNED` | maya | maya-internals |
| `MAYA_GLM_DSA_SCORE2` | maya | maya-internals |
| `MAYA_GLM_DSA_SELECT_MB` | maya | maya-internals |
| `MAYA_GLM_DSA_SCORE_TC` | maya | maya-internals |
| `MAYA_GLM_DSA_INDEXER` | maya | maya-internals |
| `MAYA_GLM_MLA_ATTN2` | maya | maya-internals |
| `MAYA_GLM_WIN_X3, MAYA_GLM_WIN_X3_POOLS` | maya | maya-internals |
| `MAYA_GLM_DFLASH_STATS, MAYA_GLM_DFLASH_PROF` | maya | other-drafters |
| `MAYA_GLM_DFLASH_TL` | maya | other-drafters |
| `MAYA_GLM_DFLASH_PRIO` | maya | other-drafters |
| `MAYA_GLM_DFLASH_FUSED` | maya | other-drafters |
| `MAYA_GLM_DFLASH_GRAPH` | maya | other-drafters |
| `MAYA_GLM_DFLASH_GPU_STAGE` | maya | other-drafters |
| `MAYA_GLM_TIMING, MAYA_GLM_POOL_STATS` | maya | maya-internals |
| `MAYA_GLM_ROUTE_LOG` | maya | maya-internals |
| `MAYA_GLM_SCORE_PREFILL` | maya | maya-internals |
| `MAYA_GLM_MULTI_BENCH` | maya | maya-internals |
| `MAYA_GLM_MULTI_HOST_SNAP` | maya | maya-internals |
| `MAYA_GLM_THINK_RESERVE` | maya | thinking-config |
| `MAYA_GLM_ANSWER_RESERVE` | maya | thinking-config |
| `MAYA_GLM_ROLE_STOP` | maya | stop-ids |
| `MAYA_ENGINE_STALL_S` | shared | server-engine-timing |
| `MAYA_WATCHDOG_S` | shared | watchdog |
| `MAYA_DS4_WATCHDOG_S` | ds4 | watchdog |
| `MAYA_HTTP_BACKLOG, MAYA_MAX_BODY_MIB` | shared | server-own |
| `MAYA_ENGINE_QUIT_S` | shared | server-engine-timing |
| `MAYA_ENGINE_WRAP_S` | shared | server-engine-timing |
| `MAYA_FAIR_SLICE_S` | shared | server-engine-timing |
| `MAYA_START_TIMEOUT_S` | shared | server-engine-timing |
| `MAYA_LATE_CLOSE` | shared | thinking-soft |
| `MAYA_LOOP_GUARD, MAYA_LOOP_P_MAX` | shared | server-apis |
| `MAYA_LOOP_GUARD_COLLAPSE_MAX` | shared | server-apis |
| `MAYA_LOOP_GUARD_MEMO` | shared | server-apis |
| `MAYA_PAR_MAX` | shared | parallel |
| `MAYA_MODEL_MANAGEMENT` | shared | server-own |
| `MAYA_IDLE_UNLOAD_S` | shared | server-own |
| `MAYA_WEB_UI` | shared | server-own |
| `MAYA_NO_OPEN` | shared | server-own |
| `MAYA_VIDEO_MAX_FRAMES` | shared | vision |
| `--expert-profile` | shared | expert-profile |
| `--expert-profile-save` | shared | expert-profile |
| `--dump-routing` | shared | debug-dumps |
| `--prefill` | shared | prefill-lend |
| `--prefill` | shared | prefill-lend |

#### The expert pool's size

| Setting | Engine | Row |
| --- | --- | --- |
| `--expert-cache` | shared | expert-vram-tier |
| `--expert-cache` | shared | expert-vram-tier |
| `--vram-reserve-mib` | shared | vram-reserve |
| `--vram-reserve-later-mib` | shared | vram-reserve |
| `MAYA_VRAM_LATE_MB` | shared | late-reserve |

#### DeepSeek: an expert's bits wherever it sits

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_LANE_PARITY` | ds4 | repeatable |
| `MAYA_DS4_LAST_WINDOW` | ds4 | ds4-internals |
| `--repeatable` | ds4 | repeatable |
| `MAYA_DS4_LANE_PARITY_SCALAR` | ds4 | repeatable |
| `DS4_LANE_PARITY_DEBUG` | ds4 | repeatable |
| `DS4_DUMP_ACC` | ds4 | ds4-internals |

#### The thinking level and the thinking budget

| Setting | Engine | Row |
| --- | --- | --- |
| `"thinking_budget"` | shared | thinking-config |
| `"reasoning_effort"` | shared | thinking-levels |

#### A step's attention in one launch

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_MULTI_ATTN` | ds4 | ds4-internals |
| `MAYA_DS4_TRUNK_HOST_TIMING` | ds4 | ds4-internals |

#### Drafting with DFlash2

| Setting | Engine | Row |
| --- | --- | --- |
| `--dflash` | shared | other-drafters |
| `--spec` | shared | draft-length |
| `--spec-min-p` | shared | draft-length |

#### DeepSeek: the PCIe lane

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_STREAM` | ds4 | ds4-internals |
| `DS4_STREAM_TOKEN_AB` | ds4 | ds4-internals |
| `DS4_STREAM_TIE` | ds4 | ds4-internals |
| `DS4_STREAM_ZC` | ds4 | ds4-internals |
| `DS4_STREAM_ZC_ALL` | ds4 | ds4-internals |
| `DS4_STREAM_ZC_NOWAIT` | ds4 | ds4-internals |
| `DS4_STREAM_WIN` | ds4 | ds4-internals |
| `DS4_STREAM_SLOTS` | ds4 | ds4-internals |
| `DS4_LAND` | ds4 | ds4-internals |
| `DS4_STREAM_ONE_WARM` | ds4 | ds4-internals |
| `DS4_RECENT` | ds4 | expert-hot-cache |
| `MAYA_DS4_RECENT_FIT` | ds4 | expert-hot-cache |
| `MAYA_DS4_PIN_BY_NEED` | ds4 | expert-ram-tier |
| `MAYA_DS4_PIN_GB` | ds4 | expert-ram-tier |
| `DS4_COPY_PIN` | ds4 | ds4-internals |
| `MAYA_DS4_PIN_LAST` | ds4 | expert-ram-tier |
| `MAYA_DS4_PIN_ROOM_GB` | ds4 | expert-ram-tier |
| `DS4_COPY_FAIR` | ds4 | ds4-internals |

#### DeepSeek: long prompts read without the second half's work

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_PROMPT_SKIP` | ds4 | fast-prefill-config |
| `"fast_prefill", --fast-prefill` | ds4 | fast-prefill-config |
| `"mixed_gpus", --mixed-gpus` | ds4 | mixed-vendors |
| `"mixed_helper_experts", "mixed_helper_cpus"` | ds4 | mixed-vendors |
| `MAYA_DS4_RHELPER_TP` | ds4 | ds4-internals |
| `MAYA_DS4_YOCO_TP` | ds4 | fast-prefill-config |
| `MAYA_DS4_DSPARK_CUM` | ds4 | other-drafters |
| `MAYA_DS4_FLY_WINDOW` | ds4 | ds4-internals |
| `MAYA_DS4_FLY_TOPK` | ds4 | ds4-internals |
| `MAYA_DS4_FLY_MIN_P` | ds4 | ds4-internals |
| `MAYA_DS4_FLY_STATS` | ds4 | ds4-internals |
| `MAYA_DS4_LOOKUP_TRUST` | ds4 | lookup-drafting |
| `MAYA_DS4_PARALLEL_LOOKUP` | ds4 | ds4-internals |
| `MAYA_DS4_DRAFT_COST` | ds4 | other-drafters |
| `DS4_DSPARK_LAZY` | ds4 | other-drafters |
| `MAYA_DS4_DRAFT_MAX` | ds4 | other-drafters |
| `--suffix-draft` | ds4 | lookup-drafting |

#### DeepSeek: the link between two engines

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_POOL_BIND` | ds4 | part-server |
| `MAYA_POOL_PEER` | ds4 | part-server |

#### DeepSeek: which way a prompt goes, and its buffers

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_PROMPT_PICK` | ds4 | ds4-internals |
| `MAYA_DS4_PROMPT_WARM` | ds4 | ds4-internals |
| `DS4_RING_MB` | ds4 | ds4-internals |
| `MAYA_DS4_SPEC_HEAD` | ds4 | ds4-internals |
| `MAYA_DS4_READAHEAD_PICKED` | ds4 | ds4-internals |
| `MAYA_DS4_DRAFT_SPREAD` | ds4 | other-drafters |
| `MAYA_DS4_SETTLE_MS` | ds4 | ds4-internals |

#### DeepSeek: long prompts on a layer split (`DS4_SPLIT`, several GPUs)

| Setting | Engine | Row |
| --- | --- | --- |
| `DS4_FLOW_COPY_DMA` | ds4 | ds4-internals |
| `DS4_YOCO_FLOW` | ds4 | fast-prefill-config |
| `DS4_CHUNK_GFX11` | ds4 | ds4-internals |
| `DS4_CHUNK_AUTO` | ds4 | ds4-internals |
| `DS4_CHUNK_PER_GROUP` | ds4 | ds4-internals |
| `DS4_CHUNK_AUTO_MIN` | ds4 | ds4-internals |
| `DS4_AI_RUN` | ds4 | ds4-internals |
| `DS4_IO_IOCP` | ds4 | ds4-internals |
| `DS4_IO_QD` | ds4 | ds4-internals |
| `DS4_IO_QD_PRE` | ds4 | ds4-internals |

#### DeepSeek: a long conversation's next turn (lent experts in RAM, prompt preparation by increment)

| Setting | Engine | Row |
| --- | --- | --- |
| `DS4_LENT_RAM_GB` | ds4 | prefill-lend |
| `DS4_CHECK_LEND` | ds4 | prefill-lend |
| `MAYA_PROMPT_MEMO` | ds4 | qwen4-tokenizer |
| `MAYA_TURN_TRACE` | ds4 | ds4-internals |
| `DS4_TURN_TRACE` | ds4 | ds4-internals |
| `DS4_RUN_POLL_MS` | ds4 | ds4-internals |

#### DeepSeek: skipping light experts the SSD would read (experimental)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_DISK_SKIP_W` | ds4 | expert-skip |
| `MAYA_DS4_DISK_SKIP_FROM` | ds4 | expert-skip |
| `MAYA_DS4_DISK_SKIP_TO` | ds4 | expert-skip |
| `MAYA_DS4_SKIP_KEEP_MIN` | ds4 | ds4-internals |
| `MAYA_DS4_SKIP_TOPP` | ds4 | ds4-internals |
| `MAYA_DS4_RAM_SKIP_W` | ds4 | expert-skip |
| `MAYA_DS4_RESIDENT_TOPK, MAYA_DS4_RESIDENT_SKIP_W` | ds4 | expert-skip |
| `MAYA_DS4_ROUTE_PRIOR, DS4_ROUTE_PRIOR` | ds4 | ds4-internals |
| `MAYA_DS4_DISK_SKIP_AUTO` | ds4 | expert-skip |
| `MAYA_DS4_COPY_SWAP` | ds4 | expert-hot-cache |
| `MAYA_DS4_COPY_SWAP_MARGIN` | ds4 | expert-hot-cache |
| `MAYA_DS4_COPY_SWAP_EVERY` | ds4 | expert-hot-cache |

#### DeepSeek: a RAM store for the experts read from the SSD (opt-in until measured)

| Setting | Engine | Row |
| --- | --- | --- |
| `--ssd-cache, DS4_STORE_GB` | ds4 | ssd-cache |
| `--ssd-policy, DS4_STORE_POLICY` | ds4 | ssd-cache |
| `DS4_STORE_ROOM_GB` | ds4 | ssd-cache |
| `DS4_STORE_FLOOR_GB` | ds4 | ssd-cache |
| `DS4_STORE_GROW_GB` | ds4 | ssd-cache |
| `DS4_STORE_THREADS` | ds4 | ssd-cache |
| `DS4_STORE_PRELOAD` | ds4 | ssd-cache |
| `DS4_STORE_SPARE` | ds4 | ssd-cache |
| `DS4_STORE_PUT` | ds4 | ssd-cache |
| `DS4_STORE_SPLIT` | ds4 | ssd-cache |
| `DS4_STORE_FLOW` | ds4 | ssd-cache |
| `DS4_STORE_AHEAD` | ds4 | ssd-cache |
| `DS4_STORE_PIN` | ds4 | ssd-cache |
| `DS4_STORE_PIN_GB` | ds4 | ssd-cache |
| `DS4_PIN_HEADROOM_GB` | ds4 | ds4-internals |
| `DS4_STORE_UNBUFFERED` | ds4 | ssd-cache |
| `MAYA_DS4_AHEAD_EXL3` | ds4 | ssd-cache |

#### DeepSeek: explicit RAM residency

| Setting | Engine | Row |
| --- | --- | --- |
| `DS4_ENGRAM_RAM` | ds4 | ple-table |
| `MAYA_DS4_ENGRAM_PIN_THREADS` | ds4 | ds4-internals |
| `DS4_RAM_MARGIN_GB` | ds4 | expert-ram-tier |
| `DS4_REQUIRE_ALL_RAM` | ds4 | expert-ram-tier |

#### DeepSeek: MXFP4 on pre-AVX2 CPUs

| Setting | Engine | Row |
| --- | --- | --- |
| `DS4_MX_SSSE3` | ds4 | ds4-internals |
| `DS4_MX_FAST_FMA` | ds4 | ds4-internals |
| `DS4_MX_FMA_UNGUARDED` | ds4 | ds4-internals |
| `DS4_MX_FMA_VERIFY` | ds4 | ds4-internals |

#### DeepSeek: the CPU lane's threads

| Setting | Engine | Row |
| --- | --- | --- |
| `--cpu-threads, args` | ds4 | cpu-threads |
| `MAYA_DS4_CPU_LANE` | ds4 | cpu-lane |
| `MAYA_DS4_CPU_LANE_CPUS` | ds4 | cpu-lane |
| `DS4_COPY_NUMA, "env"` | ds4 | numa |
| `MAYA_DS4_COPY_ROOM` | ds4 | ds4-internals |
| `MAYA_DS4_LANE_SPIN_US` | ds4 | cpu-lane |
| `MAYA_DS4_LANE_PAR_QUANT` | ds4 | ds4-internals |
| `MAYA_DS4_CPU_SPLIT_COLS` | ds4 | pcie-cpu-split |
| `MAYA_DS4_CPU_W16` | ds4 | cpu-lane |
| `MAYA_EXL3_AVX2_SHUF` | ds4 | cpu-lane |
| `MAYA_EXL3_NO_VBMI2` | ds4 | cpu-lane |

#### DeepSeek: IQ1_S experts on AMD Zen, Zen+ and Zen 2 CPUs

| Setting | Engine | Row |
| --- | --- | --- |
| `DS4_IQ1_PDEP` | ds4 | ds4-internals |
| `DS4_IQ1M_PDEP` | ds4 | ds4-internals |

#### DeepSeek: IQ1_S, IQ1_M and IQ2_S experts on the GPU

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_IQ_PERSIST` | ds4 | ds4-internals |
| `MAYA_DS4_IQ_PERSIST_PER` | ds4 | ds4-internals |
| `MAYA_IQ_DN_PAIR` | ds4 | hy4-internals |
| `MAYA_DS4_FAT_MXFP4` | ds4 | ds4-internals |

#### DeepSeek: AVX-512 rows for IQ2_XS and IQ1_M experts

| Setting | Engine | Row |
| --- | --- | --- |
| `DS4_IQ512` | ds4 | ds4-internals |
| `DS4_FAST_IQ1S, DS4_FAST_IQ1M, DS4_FAST_IQ2XXS` | ds4 | ds4-internals |

#### DeepSeek: a GEMV call's int8 inputs rounded in one launch

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_Q8_BATCH` | ds4 | ds4-internals |
| `MAYA_DS4_Q8_SHARE` | ds4 | ds4-internals |
| `MAYA_DS4_Q8_CHECK` | ds4 | ds4-internals |

#### DeepSeek: Q8_0 GEMVs on the tensor cores

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_Q8MV_TC` | ds4 | ds4-internals |

#### DeepSeek: BF16 GEMVs - rows a warp, and the tensor cores

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_BF16_ROWS` | ds4 | ds4-internals |
| `MAYA_DS4_BF16_TC` | ds4 | ds4-internals |

#### DeepSeek: tensor-parallel layers without the host

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_HOST_FREE_TP` | ds4 | ds4-internals |

#### DeepSeek: a decoded token's small launches fused

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_HC_FUSE` | ds4 | ds4-internals |
| `MAYA_DS4_ROUTE_FUSE` | ds4 | ds4-internals |
| `MAYA_DS4_HC_MSN` | ds4 | ds4-internals |
| `DS4_ROUTE_WARP` | ds4 | ds4-internals |
| `MAYA_DS4_X_EARLY` | ds4 | ds4-internals |
| `DS4_PUB_FOLD` | ds4 | ds4-internals |
| `MAYA_DS4_KV_ONE` | ds4 | ds4-internals |
| `MAYA_DS4_FIN_FOLD` | ds4 | ds4-internals |
| `MAYA_DS4_GRAPHS` | ds4 | ds4-internals |
| `MAYA_DS4_GRAPHS_DEBUG` | ds4 | ds4-internals |
| `MAYA_DS4_GRAPHS_FUSE` | ds4 | ds4-internals |

#### DeepSeek: the router's weights in BF16

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_ROUTER_BF16` | ds4 | ds4-internals |
| `MAYA_DS4_ROUTER_CHECK` | ds4 | ds4-internals |
| `MAYA_DS4_HC_MIX_SPLIT` | ds4 | ds4-internals |
| `MAYA_DS4_HEAD_COLS` | ds4 | ds4-internals |
| `MAYA_DS4_DECODE_TRIM` | ds4 | ds4-internals |

#### DeepSeek: the attention's dense matrices re-quantized at load (opt-in, changes the answers)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_DENSE_REQ` | ds4 | ds4-internals |
| `MAYA_DS4_DENSE_REQ_MATCH` | ds4 | ds4-internals |

#### DeepSeek: projecting a direction out (`--ablate`)

| Setting | Engine | Row |
| --- | --- | --- |
| `--ablate, args` | ds4 | ablation |
| `--ablate-layer` | ds4 | ablation |
| `--ablate-scale` | ds4 | ablation |

#### Refusal ablation per request (`ablate`)

| Setting | Engine | Row |
| --- | --- | --- |
| `ablate` | shared | ablation |
| `--ablate-default` | shared | ablation |

#### DeepSeek: tensor parallel 2 on Maya's own quants

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_TP_GGUF_UNEVEN` | ds4 | ds4-internals |
| `MAYA_DS4_TP_ERROR` | ds4 | ds4-internals |
| `MAYA_DS4_TP_CHECK` | ds4 | ds4-internals |
| `DS4_TP_SHARES` | ds4 | ds4-internals |
| `MAYA_DS4_FLOW_DOWN_SHARE` | ds4 | ds4-internals |
| `MAYA_DS4_FLOW_AR_DMA` | ds4 | ds4-internals |
| `MAYA_DS4_FLOW_DOWN_PART` | ds4 | ds4-internals |
| `MAYA_DS4_TP_BORROW` | ds4 | ds4-internals |
| `MAYA_DS4_EXL3_LEND` | ds4 | ds4-internals |
| `MAYA_DS4_AR2` | ds4 | ds4-internals |
| `DS4_XFER_TIMEOUT_S` | ds4 | ds4-internals |
| `DS4_STREAM_PRIO` | ds4 | ds4-internals |
| `DS4_AR_F16` | ds4 | ds4-internals |
| `DS4_AR_ZC_BLOCKS` | ds4 | ds4-internals |
| `MAYA_DS4_MOE_LATE_PART` | ds4 | ds4-internals |
| `MAYA_DS4_ATTN_PF` | ds4 | ds4-internals |
| `MAYA_DS4_LATE_POST` | ds4 | ds4-internals |
| `MAYA_DS4_AR2_DECODE` | ds4 | ds4-internals |
| `MAYA_DS4_AR_POST` | ds4 | ds4-internals |
| `DS4_AR_P2P` | ds4 | ds4-internals |
| `--prefill-chunk` | ds4 | prefill-chunk |
| `MAYA_DS4_HIP_PEER_AR` | ds4 | ds4-internals |
| `MAYA_DS4_PEER_VMM` | ds4 | ds4-internals |
| `MAYA_DS4_BAR1_GB` | ds4 | ds4-internals |
| `DS4_PEER_AR_PROBE_MS` | ds4 | ds4-internals |
| `MAYA_DS4_HIP_PEER_AR_DECODE` | ds4 | ds4-internals |

#### DeepSeek: the DSpark drafter's blocks on a group's members

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_DRAFT_DEV` | ds4 | other-drafters |
| `MAYA_DS4_DRAFT_VRAM` | ds4 | other-drafters |
| `MAYA_DS4_DSPARK_AUTO_YIELD` | ds4 | ds4-internals |
| `MAYA_DS4_MARKOV_Q8` | ds4 | other-drafters |
| `MAYA_DS4_MTP_QUANT, DS4_MTP_QUANT` | ds4 | ds4-internals |
| `MAYA_DS4_DRAFT_GPU` | ds4 | other-drafters |

#### RDNA4 EXL3 matrix prefill

| Setting | Engine | Row |
| --- | --- | --- |
| `EXL3_WMMA_GFX12` | shared | exl3-internals |
| `EXL3_WMMA_GFX950` | shared | exl3-internals |
| `EXL3_WMMA_ROWS` | shared | exl3-internals |
| `EXL3_WMMA_SHAPE` | shared | exl3-internals |
| `EXL3_WMMA_GEMM` | shared | exl3-internals |
| `EXL3_WMMA_GEMM_NR` | shared | exl3-internals |
| `EXL3_WMMA_MV` | shared | exl3-internals |
| `EXL3_WMMA_MV_MIN_BLOCKS` | shared | exl3-internals |
| `EXL3_WMMA` | shared | exl3-internals |

#### DeepSeek: a helper GPU for the experts VRAM leaves over

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_HELPER` | ds4 | helper-gpu |
| `MAYA_DS4_HELPER_GB` | ds4 | helper-gpu |
| `MAYA_DS4_WARM_CAP_GB` | ds4 | helper-gpu |
| `MAYA_DS4_HELPER_CHECK` | ds4 | helper-gpu |
| `MAYA_DS4_HELPER_EXL3` | ds4 | helper-gpu |
| `MAYA_DS4_HELPER_DRAFT` | ds4 | helper-gpu |
| `MAYA_DS4_HELPER_SHARED` | ds4 | helper-gpu |
| `MAYA_DS4_FLOW_HELPER` | ds4 | helper-gpu |
| `MAYA_DS4_FLOW_HELPER_CHECK` | ds4 | helper-gpu |
| `MAYA_DS4_HELPER_RECENT` | ds4 | helper-gpu |
| `MAYA_DS4_HELPER_RECENT_NEED` | ds4 | helper-gpu |
| `MAYA_DS4_HELPER_RECENT_WIN` | ds4 | helper-gpu |
| `MAYA_DS4_HELPER_RECENT_FILLS` | ds4 | helper-gpu |

#### DeepSeek: where the measured hipBLASLt picks are kept (AMD)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_LT_STORE` | ds4 | ds4-internals |

#### EXL3: optional scalar prompt tiles on RDNA4

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_EXL3_HIP_SCALAR_ROWS` | shared | exl3-internals |
| `MAYA_EXL3_HIP_SCALAR_GU_MIN_ROWS` | shared | exl3-internals |
| `MAYA_EXL3_HIP_SCALAR_DOWN_MIN_ROWS` | shared | exl3-internals |

#### DeepSeek: tools for a pack, a build and the drafter

| Setting | Engine | Row |
| --- | --- | --- |
| `--pack-info, --pack` | ds4 | model-info |
| `--version` | ds4 | version-help |
| `--profile-run` | ds4 | expert-profile |
| `--profile-readonly` | ds4 | expert-profile |
| `--profile-out` | ds4 | expert-profile |
| `--spec-eval, --n` | ds4 | check-modes |
| `DS4_ROUND_LOG` | ds4 | check-modes |
| `--sampler-test, --ids` | ds4 | spec-sampling |

#### DeepSeek: loading the experts

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_LOAD_DROP_CACHE` | ds4 | direct-io |
| `MAYA_DS4_LOAD_THREADS` | ds4 | ds4-internals |
| `MAYA_DS4_LOAD_INTERLEAVE` | ds4 | ds4-internals |
| `MAYA_DS4_INPLACE_TRIM_GB` | ds4 | expert-in-place |
| `MAYA_DS4_INPLACE_TRIM_MS` | ds4 | expert-in-place |
| `MAYA_DS4_ARENA_THP` | ds4 | ds4-internals |

#### DeepSeek expert-copy I/O

| Setting | Engine | Row |
| --- | --- | --- |
| `DS4_COPY_DROP_CACHE` | ds4 | direct-io |
| `DS4_COPY_DIRECT` | ds4 | direct-io |

#### Beside a helper engine nothing is read ahead

| Setting | Engine | Row |
| --- | --- | --- |
| `DS4_COPY_HOST` | ds4 | ds4-internals |
| `DS4_RHELPER_OVERLAP` | ds4 | ds4-internals |
| `DS4_RHELPER_PMIN` | ds4 | ds4-internals |

#### DeepSeek: the experts' RAM copies on 2 MB huge pages

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_COPY_HUGETLB` | ds4 | ds4-internals |
| `MAYA_DS4_COPY_PIN_RO` | ds4 | ds4-internals |

#### DeepSeek: integrated GPUs

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_COPY_ALL` | ds4 | unified-memory |
| `MAYA_DS4_COPY_PART_MIN` | ds4 | ds4-internals |
| `MAYA_DS4_UMA_FREE` | ds4 | unified-memory |
| `MAYA_DS4_UMA_HEADROOM_GIB` | ds4 | unified-memory |
| `MAYA_DS4_UMA_CAP` | ds4 | unified-memory |

#### DeepSeek: Engram prompt read-ahead

| Setting | Engine | Row |
| --- | --- | --- |
| `DS4_ENGRAM_PREFETCH` | ds4 | ple-table |
| `DS4_ENGRAM_PREFETCH_CHUNKS` | ds4 | ple-table |
| `MAYA_DS4_EG_RANDOM` | ds4 | ple-table |
| `DS4_EG_ZONE_KB` | ds4 | ple-table |

#### DeepSeek: conversations kept (an agent's parent and workers on one model)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_SLOT_KEEP` | ds4 | kept-conversations |
| `MAYA_DS4_KEEP_THINKING` | ds4 | kept-conversations |
| `MAYA_DS4_SLOT_CAP` | ds4 | kept-conversations |
| `MAYA_DS4_SLOT_RAM_GB` | ds4 | kept-conversations |
| `MAYA_DS4_SLOT_GB` | ds4 | kept-conversations |
| `MAYA_DS4_SLOT_DIR` | ds4 | kept-conversations |
| `MAYA_DS4_SLOT_MIN` | ds4 | kept-conversations |
| `MAYA_DS4_SLOT_PREFAULT` | ds4 | kept-conversations |
| `MAYA_DS4_SLOT_DAYS` | ds4 | kept-conversations |

#### DeepSeek: restore points inside a prompt (opt-in until measured)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_RESTORE_POINTS` | ds4 | restore-points |
| `MAYA_DS4_RESTORE_TAIL` | ds4 | restore-points |
| `MAYA_DS4_RESTORE_TAIL_AUTO` | ds4 | restore-points |
| `MAYA_DS4_MARKS_INSIDE` | ds4 | restore-points |
| `MAYA_DS4_BATCH_MARKED_TAIL` | ds4 | ds4-internals |

#### New conversations behind the same system prompt and tools

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_PREFIX_KEEP` | ds4 | kept-conversations |
| `MAYA_DS4_PREFIX_GB` | ds4 | kept-conversations |
| `MAYA_DS4_PREFIX_MIN` | ds4 | kept-conversations |

#### Where a prompt leaves the states held (`MAYA_DS4_REUSE_CHECK`)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_REUSE_CHECK` | ds4 | ds4-internals |
| `MAYA_REUSE_CHECK` | shared | prefix-reuse |

#### DeepSeek: tensor parallel groups of 3 with a GGUF pack (experimental)

| Setting | Engine | Row |
| --- | --- | --- |
| `DS4_TP_UNEVEN_HEADS` | ds4 | ds4-internals |

#### DeepSeek: pictures without VRAM between them

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_VISION_RESIDENT` | ds4 | vision |

#### MiniMax-M3.1-Flash

| Setting | Engine | Row |
| --- | --- | --- |
| `--max-context` | mm3 | max-context |
| `--kv-streaming` | mm3 | kv-streaming |
| `--kv-resident` | mm3 | kv-streaming |
| `--kv-cache` | mm3 | kv-format |
| `--kv-rot` | mm3 | kv-format |
| `--vision` | mm3 | vision |
| `--vision-gpu` | mm3 | vision |
| `--dspark` | mm3 | other-drafters |
| `--dspark-conf` | mm3 | other-drafters |
| `--tp` | mm3 | tensor-parallel |
| `--cache-gb` | mm3 | expert-vram-tier |
| `--tp-chunk` | mm3 | tensor-parallel |
| `--tp-ffn-rows` | mm3 | tensor-parallel |
| `--dspark-cost` | mm3 | other-drafters |
| `--suffix-draft` | mm3 | lookup-drafting |
| `MAYA_MM3_LOOKUP_TRUST` | mm3 | lookup-drafting |
| `--cpu-threads` | mm3 | cpu-threads |
| `--reserve-gb` | mm3 | vram-reserve |
| `--resident-cap` | mm3 | expert-vram-tier |
| `--chunk` | mm3 | prefill-chunk |
| `--prefill-gemm` | mm3 | prefill-gemm |
| `--no-prefill-tune` | mm3 | prefill-gemm |
| `--staging` | mm3 | expert-vram-tier |
| `--profile` | mm3 | expert-profile |
| `--parallel` | mm3 | parallel |
| `--ablate` | mm3 | ablation |
| `--ablate-layer, --ablate` | mm3 | ablation |
| `--ablate-scale, --ablate` | mm3 | ablation |
| `MAYA_MM3_HOST_FREE` | mm3 | mm3-internals |
| `MAYA_MM3_PIPE` | mm3 | mm3-internals |
| `MAYA_MM3_GRAPH` | mm3 | cuda-graphs |
| `MAYA_MM3_HOST_STAGE` | mm3 | mm3-internals |
| `MAYA_MM3_WIN_SUBMIT` | mm3 | mm3-internals |
| `MAYA_MM3_ATTN_WIDE, MAYA_MM3_MSA_WIDE` | mm3 | mm3-internals |
| `MAYA_MM3_LT_STORE` | mm3 | mm3-internals |
| `MAYA_MM3_LANE_FREE` | mm3 | mm3-internals |
| `MAYA_MM3_PROF` | mm3 | mm3-internals |
| `MAYA_MM3_MIN_CC` | mm3 | mm3-internals |
| `MAYA_MM3_IQ_Q8K` | mm3 | mm3-internals |
| `MM3_TIMING, MM3_CONF, MM3_LANE_PROF, MM3_MISS_STATS, MM3_TP_PROF, MM3_TP_TRACE, MM3_NSYS` | mm3 | mm3-internals |
| `MM3_PROMOTE` | mm3 | expert-hot-cache |
| `MM3_STRESS, MM3_STRESS_T` | mm3 | mm3-internals |
| `MM3_DUMP_KEPT, MM3_DUMP_HS` | mm3 | mm3-internals |
| `MM3_TOPK` | mm3 | experts-top-n |

#### DeepSeek: routed prompt experts on AMD

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_EXPERT_MMQ` | ds4 | ds4-internals |
| `MAYA_DS4_EXPERT_MMQ_MIN` | ds4 | ds4-internals |
| `MAYA_DS4_PREFILL_FUSED` | ds4 | ds4-internals |

#### DeepSeek: the prompt's dense GEMMs on RDNA 2

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_DS4_PROMPT_F16` | ds4 | ds4-internals |
| `MAYA_DS4_PROMPT_F16_CHECK` | ds4 | ds4-internals |

#### DeepSeek: the indexer's scores on the matrix cores

| Setting | Engine | Row |
| --- | --- | --- |
| `DS4_INDEX_TC` | ds4 | ds4-internals |
| `MAYA_DS4_INDEX_TC_MIN_N` | ds4 | ds4-internals |
| `DS4_INDEX_TC_GFX12` | ds4 | ds4-internals |
| `DS4_INDEX_SM120A` | ds4 | ds4-internals |
| `DS4_UNPACK_SM120A` | ds4 | ds4-internals |
| `DS4_ATTN_SM120A` | ds4 | ds4-internals |
| `DS4_FUSED_MOE_ACC` | ds4 | ds4-internals |
| `DS4_PREROT_DOWN` | ds4 | ds4-internals |
| `DS4_MOE_SLAB_AR` | ds4 | ds4-internals |
| `DS4_EG_Q8` | ds4 | ds4-internals |
| `DS4_HC_BF16` | ds4 | ds4-internals |
| `DS4_HC_INV_REUSE` | ds4 | ds4-internals |
| `DS4_EG_TP` | ds4 | ds4-internals |
| `DS4_GATE_BLAS` | ds4 | ds4-internals |
| `DS4_PREFILL_CPU_EXPERTS` | ds4 | ds4-internals |
| `DS4_AR_HOST_PIN` | ds4 | ds4-internals |
| `DS4_YOCO_CACHE` | ds4 | ds4-internals |
| `DS4_TREE_SPEC` | ds4 | ds4-internals |
| `DS4_SFX_EXT` | ds4 | ds4-internals |
| `DS4_MTP_GRAPH` | ds4 | ds4-internals |
| `DS4_MOE_T1_OL` | ds4 | ds4-internals |
| `DS4_TP_ROT_BAL` | ds4 | ds4-internals |
| `MAYA_EXL3_MV12_MINB5` | ds4 | exl3-internals |
| `MAYA_EXL3_MV12_OCC` | ds4 | exl3-internals |
| `DS4_ROUTER_ROWS` | ds4 | ds4-internals |

#### Qwen-3.8-Flash-Next (CYBER-FROST)

| Setting | Engine | Row |
| --- | --- | --- |
| `--max-context` | maya | max-context |
| `--expert-cache` | maya | expert-vram-tier |
| `--vram-reserve-mib` | maya | vram-reserve |
| `--expert-profile` | maya | expert-profile |
| `--experts-from-gguf` | maya | expert-in-place |
| `--mtp` | maya | mtp-drafting |
| `--mtp-max-t` | maya | mtp-drafting |
| `--spec` | maya | draft-length |
| `--prefill` | maya | prefill-lend |
| `--kv` | maya | kv-format |
| `MAYA_CPU_SENSOR_ROOT` | maya | server-own |
| `MAYA_EXPERT_RAM_GB` | maya | expert-ram-tier |
| `MAYA_EXPERT_HEADROOM_GB` | maya | expert-ram-tier |
| `MAYA_EXPERT_STAGERS` | maya | direct-io |

#### Hy4-Flash

| Setting | Engine | Row |
| --- | --- | --- |
| `--pack` | hy4 | model-pack |
| `--max-context` | hy4 | max-context |
| `--gpus` | hy4 | gpus |
| `--tp` | hy4 | tensor-parallel |
| `--main-gpu` | hy4 | tensor-parallel |
| `--layer-split` | hy4 | layer-split |
| `--reserve-gb` | hy4 | vram-reserve |
| `--chunk` | hy4 | prefill-chunk |
| `--vram-experts` | hy4 | expert-vram-tier |
| `--cpu-threads` | hy4 | cpu-threads |
| `--profile` | hy4 | expert-profile |
| `--profile-out` | hy4 | expert-profile |
| `--mtp` | hy4 | mtp-drafting |
| `--dfly2` | hy4 | other-drafters |
| `--draft` | hy4 | draft-length |
| `--draft-floor` | hy4 | draft-length |
| `--draft-more` | hy4 | draft-length |
| `--draft-sure` | hy4 | draft-length |
| `--draft-streak` | hy4 | draft-length |
| `--eos` | hy4 | end-ids |
| `--kv` | hy4 | kv-format |
| `--snap-every` | hy4 | checkpoints |
| `--vision` | hy4 | vision |
| `--images` | hy4 | encode-image |
| `HY4_LANE_WAITS` | hy4 | cpu-lane |
| `HY4_LANE_SPIN_US` | hy4 | cpu-lane |
| `HY4_LANE_WARM` | hy4 | cpu-lane |
| `HY4_LANE_PIN_CALLER` | hy4 | cpu-lane |
| `HY4_EV_POLL_US` | hy4 | hy4-internals |
| `HY4_Q4X` | hy4 | hy4-internals |
| `HY4_Q4X_GB` | hy4 | hy4-internals |
| `HY4_LANE_NT` | hy4 | cpu-lane |
| `HY4_LANE_SMALL_FAST` | hy4 | cpu-lane |
| `HY4_RAM_HEADROOM_GB` | hy4 | expert-ram-tier |
| `HY4_LANE_WAVE` | hy4 | cpu-lane |
| `HY4_VISION_F32` | hy4 | vision |
| `HY4_TP_HELPER` | hy4 | hy4-internals |
| `HY4_TP_EXPERTS` | hy4 | hy4-internals |
| `HY4_TP_LANE` | hy4 | hy4-internals |
| `HY4_TP_MIXED` | hy4 | hy4-internals |
| `HY4_TP_DOWN` | hy4 | hy4-internals |
| `HY4_DENSE_MAX` | hy4 | hy4-internals |
| `HY4_VISION_LEND` | hy4 | vision |
| `HY4_KV_MORE` | hy4 | kv-streaming |
| `HY4_KV_SPILL_RES, HY4_KV_SPILL_SLOTS, HY4_KV_SPILL_MIN_MBS` | hy4 | kv-spill |
| `HY4_PSTREAM` | hy4 | hy4-internals |
| `HY4_TP_PSTREAM` | hy4 | hy4-internals |
| `HY4_TP_PSTREAM_MAX_GB` | hy4 | hy4-internals |
| `HY4_TP_PSTREAM_ASYNC` | hy4 | hy4-internals |
| `HY4_ROUTE` | hy4 | hy4-internals |
| `HY4_MEASURE, HY4_MEASURE_IDS, HY4_MEASURE_S` | hy4 | hy4-internals |
| `HY4_LAST_ALONE` | hy4 | hy4-internals |
| `HY4_PP` | hy4 | hy4-internals |
| `HY4_PP_KEEP_MB` | hy4 | hy4-internals |
| `HY4_LEND` | hy4 | hy4-internals |
| `HY4_LEND_MTP` | hy4 | hy4-internals |
| `HY4_LEND_NOSTAGE` | hy4 | hy4-internals |
| `HY4_LEND_THREADS` | hy4 | hy4-internals |
| `HY4_LEND_ASYNC` | hy4 | hy4-internals |
| `HY4_LEND_LOG` | hy4 | hy4-internals |
| `MAYA_HY4_LEND_FAULT` | hy4 | prefill-lend |
| `HY4_DRAFT_FILE, HY4_DRAFT_MEASURE` | hy4 | other-drafters |
| `HY4_FETCH, --gpu-fetch` | hy4 | expert-vram-tier |
| `HY4_LANE_RESERVE, HY4_LANE_RESERVE_CORES` | hy4 | cpu-lane |
| `HY4_ATTN_WMMA, HY4_IX_WMMA` | hy4 | hy4-internals |
| `HY4_RDNA_FUSED, HY4_FUSED_MIN_T` | hy4 | hy4-internals |
| `HY4_ATTN_WIN_WMMA, HY4_ATTN_WIN_F16, HY4_ATTN_WMMA_G` | hy4 | hy4-internals |
| `HY4_IX_GEMM, HY4_IX_GEMM_FROM` | hy4 | hy4-internals |
| `HY4_SPARSE, HY4_SPARSE_SUB, HY4_SPARSE_FRAC` | hy4 | hy4-internals |
| `HY4_IX_SPLIT, HY4_IX_SPLIT_FROM` | hy4 | hy4-internals |
| `HY4_LAT16` | hy4 | hy4-internals |
| `HY4_EG_RANDOM` | hy4 | ple-table |
| `HY4_EG_THREADS` | hy4 | hy4-internals |
| `HY4_EG_WILLNEED` | hy4 | ple-table |
| `HY4_ATTN_TC, HY4_ATTN_FLASH, HY4_SOFTMAX_WARP, HY4_ATTN_PAD8` | hy4 | hy4-internals |
| `HY4_ATTN_4BIT_FAST` | hy4 | hy4-internals |
| `HY4_ATTN_FLASH_4BIT` | hy4 | hy4-internals |
| `HY4_KV_GROW` | hy4 | kv-streaming |
| `HY4_STREAM_PIPE` | hy4 | hy4-internals |
| `HY4_FAT_ROWS` | hy4 | hy4-internals |
| `HY4_HOT, HY4_HOT_SWAPS, HY4_HOT_FILE, HY4_HOT_LEARN` | hy4 | expert-hot-cache |
| `HY4_TP_HOT` | hy4 | hy4-internals |
| `HY4_LT` | hy4 | hy4-internals |
| `HY4_LT_STORE` | hy4 | hy4-internals |
| `HY4_TP_CHECK` | hy4 | hy4-internals |
| `HY4_TP_HEAD` | hy4 | hy4-internals |
| `HY4_TP_HEAD_UNITS` | hy4 | hy4-internals |
| `HY4_TP_DRAFT_HEAD` | hy4 | other-drafters |
| `HY4_TP_RESPECT_AFFINITY` | hy4 | hy4-internals |
| `HY4_TP_STAGE_SLOTS` | hy4 | hy4-internals |
| `HY4_TP_STAGE_REUSE` | hy4 | hy4-internals |
| `HY4_MTP_FULL` | hy4 | mtp-drafting |
| `HY4_IX_FORK, HY4_ATTN_FORK` | hy4 | hy4-internals |
| `HY4_TP_HAND_INLINE` | hy4 | hy4-internals |
| `HY4_NARROW` | hy4 | hy4-internals |
| `HY4_EG_ASYNC` | hy4 | ple-table |
| `HY4_ROW_TOP_HOST` | hy4 | hy4-internals |
| `HY4_CREW_SPIN_MS` | hy4 | hy4-internals |
| `HY4_SUM_PER` | hy4 | hy4-internals |
| `MAYA_IQ_MV8` | hy4 | hy4-internals |
| `HY4_PREFETCH` | hy4 | hy4-internals |
| `HY4_PF_BLOCKS` | hy4 | hy4-internals |
| `HY4_PF_ATTN_EARLY, HY4_PF_SMALL` | hy4 | hy4-internals |
| `HY4_PULL_BLOCKS, HY4_PUB_BLOCKS` | hy4 | hy4-internals |
| `HY4_TP_SUM_STREAM` | hy4 | hy4-internals |
| `--lookup, HY4_LOOKUP` | hy4 | hy4-internals |
| `--lookup-max` | hy4 | lookup-drafting |
| `MAYA_IQ_MV_SPLIT16, HY4_GROUP_CAP, HY4_WARM_WINDOWS` | hy4 | hy4-internals |
| `MAYA_IQ_MV_REG` | hy4 | hy4-internals |
| `MAYA_IQ_MV_REG_MIN, MAYA_IQ_MV_REG_THREADS` | hy4 | hy4-internals |
| `HY4_Q8_FUSE, HY4_FFN_FORK, HY4_EG_EARLY, HY4_GEMV56, HY4_GEMV_AHEAD, HY4_GROUP_PAR2, HY4_RMS_AHEAD, MAYA_IQ_MV56, MAYA_IQ_NE56, MAYA_IQ_DN_RW4, MAYA_IQ_Q8_WIDE` | hy4 | hy4-internals |
| `HY4_MTP_Q4K` | hy4 | mtp-drafting |
| `HY4_LOGIT_HASH` | hy4 | hy4-internals |
| `MAYA_HY4_REPLY_REUSE` | hy4 | prefix-reuse |
| `MAYA_GLM_REPLY_REUSE` | maya | prefix-reuse |
| `MAYA_IK2_REPLY_REUSE` | ik2 | prefix-reuse |
| `MAYA_LING_REPLY_REUSE` | ling | prefix-reuse |
| `MAYA_DS4_REPLY_REUSE` | ds4 | prefix-reuse |
| `MAYA_MM3_REPLY_REUSE` | mm3 | prefix-reuse |
| `MAYA_REPLY_REUSE_DEBUG` | hy4 | prefix-reuse |
| `MAYA_IQ_MV_RW` | hy4 | hy4-internals |
| `HY4_TP_PROF` | hy4 | hy4-internals |
| `HY4_TP_LATENT_SUM` | hy4 | hy4-internals |
| `HY4_TP_FFN0_FAST` | hy4 | hy4-internals |
| `HY4_TP_EV, HY4_TP_EV_M` | hy4 | hy4-internals |
| `HY4_DRAFT_PROF` | hy4 | other-drafters |
| `HY4_TP_F32` | hy4 | hy4-internals |
| `HY4_MTP_SYNC` | hy4 | mtp-drafting |
| `HY4_NO_WARMUP` | hy4 | hy4-internals |
| `HY4_TP_NO_STAGGER, HY4_TP_ONE_BLOCK, HY4_TP_PULL_MAIN` | hy4 | hy4-internals |
| `HY4_TP_SKIP_SUM, HY4_TP_SKIP_COPY` | hy4 | hy4-internals |
| `HY4_ENGRAM_EPS` | hy4 | ple-table |
| `HY4_ENGRAM_SCALES` | hy4 | ple-table |
| `HY4_ENGRAM_ODIRECT` | hy4 | ple-table |
| `HY4_ENGRAM_LRU_MB` | hy4 | ple-table |
| `HY4_EG_POPULATE` | hy4 | ple-table |
| `HY4_DRAFT_HEAD` | hy4 | other-drafters |
| `HY4_GEMV_OLD, HY4_GROUP_SERIAL, HY4_TOP1_ONE, HY4_HC_ONE, HY4_ROUTER_WARP, HY4_TP_SUM_EACH, HY4_TP_HAND0, HY4_MTP_EAGER, HY4_EG_SERIAL, HY4_ATTN_OLD, HY4_HC_ROWS` | hy4 | hy4-internals |
| `HY4_ROUTER_SORT` | hy4 | hy4-internals |
| `HY4_PROF` | hy4 | hy4-internals |
| `HY4_DUMP` | hy4 | hy4-internals |
| `HY4_INJECT, HY4_INJECT_FROM, HY4_SAVE` | hy4 | hy4-internals |
| `HY4_VISION_FP16` | hy4 | vision |

#### Hy4-Flash: conversations kept (an agent's parent and workers on one model)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_HY4_SLOT_KEEP` | hy4 | kept-conversations |
| `MAYA_HY4_SLOT_CAP` | hy4 | kept-conversations |
| `MAYA_HY4_SLOT_RAM_GB` | hy4 | kept-conversations |
| `MAYA_HY4_SLOT_GB` | hy4 | kept-conversations |
| `MAYA_HY4_SLOT_DIR` | hy4 | kept-conversations |
| `MAYA_HY4_SLOT_MIN` | hy4 | kept-conversations |
| `MAYA_HY4_SLOT_RING` | hy4 | kept-conversations |
| `MAYA_HY4_SLOT_DAYS` | hy4 | kept-conversations |

#### Inkling-2-Small

| Setting | Engine | Row |
| --- | --- | --- |
| `IK2_KV` | ik2 | kv-format |
| `IK2_WARM` | ik2 | expert-profile |
| `IK2_HOT, IK2_HOT_FILE, IK2_HOT_HORIZON, IK2_HOT_SWAPS, IK2_HOT_MIN_MS, IK2_HOT_LOG` | ik2 | expert-hot-cache |
| `IK2_UNSUPPORTED` | ik2 | ik2-internals |
| `IK2_EP` | ik2 | expert-parallel |
| `IK2_EP_SPLIT` | ik2 | expert-parallel |
| `IK2_TP` | ik2 | tensor-parallel |
| `IK2_CPU` | ik2 | cpu-lane |
| `IK2_VRAM_TRACE` | ik2 | ik2-internals |
| `IK2_RECENT` | ik2 | expert-hot-cache |
| `IK2_RECENT_PCT` | ik2 | expert-hot-cache |
| `IK2_WLEND, IK2_WLEND_CHECK` | ik2 | ik2-internals |
| `IK2_HEADROOM_MB` | ik2 | expert-ram-tier |
| `IK2_HOT_POOL` | ik2 | expert-hot-cache |
| `IK2_KEEP_EST` | ik2 | ik2-internals |
| `IK2_CAPE_POOL` | ik2 | ik2-internals |
| `IK2_CASE_SKIP` | ik2 | ik2-internals |
| `IK2_OFF` | ik2 | ik2-internals |
| `IK2_PIN_CAP_GB, IK2_PIN_CHUNK_MB, IK2_PIN_ROOM_MB` | ik2 | expert-ram-tier |
| `IK2_LANE` | ik2 | cpu-lane |
| `IK2_LANE_NUMA` | ik2 | numa |
| `IK2_LANE_ROWS` | ik2 | cpu-lane |
| `IK2_LANE_TUNE` | ik2 | cpu-lane |
| `IK2_SPLIT_EARLY` | ik2 | ik2-internals |
| `IK2_ARC_TUNE` | ik2 | ik2-internals |
| `MAYA_SYCL_MAX_ALLOC_MB` | ik2 | intel-sycl |
| `MAYA_SYCL_MULTI_DEVICE` | ik2 | intel-sycl |
| `IK2_LANE_WAIT` | ik2 | cpu-lane |
| `IK2_AHEAD` | ik2 | ik2-internals |
| `IK2_HFETCH` | ik2 | ik2-internals |
| `IK2_Q6_ONE` | ik2 | ik2-internals |
| `IK2_IQ_FAST` | ik2 | ik2-internals |
| `IK2_Q6_COLS` | ik2 | ik2-internals |
| `IK2_TIER_ORDER` | ik2 | expert-vram-tier |
| `IK2_VRAM_GB` | ik2 | expert-vram-tier |
| `IK2_TWO` | ik2 | ik2-internals |
| `IK2_HOST_STAGE` | ik2 | ik2-internals |
| `IK2_TWO_GRAPH` | ik2 | ik2-internals |
| `IK2_PART` | ik2 | ik2-internals |
| `IK2_PART_WIN` | ik2 | ik2-internals |
| `IK2_SPLIT_TP` | ik2 | ik2-internals |
| `IK2_SPLIT_PIN` | ik2 | ik2-internals |
| `IK2_WIN_PICKS` | ik2 | ik2-internals |
| `MAYA_LINK_PICK` | ik2 | layer-split |
| `IK2_PEER_DIRECT_SIGNAL` | ik2 | ik2-internals |
| `IK2_ROOM1_MB` | ik2 | ik2-internals |
| `IK2_SUP` | ik2 | ik2-internals |
| `IK2_PFX` | ik2 | kept-conversations |
| `IK2_PFX_LOG` | ik2 | kept-conversations |
| `IK2_PFX_STAGE` | ik2 | kept-conversations |
| `IK2_PF_P` | ik2 | ik2-internals |
| `IK2_WGMMA` | ik2 | ik2-internals |
| `IK2_ALLOC` | ik2 | ik2-internals |
| `IK2_HOST` | ik2 | ik2-internals |
| `IK2_FAST` | ik2 | ik2-internals |
| `IK2_GRAPH` | ik2 | cuda-graphs |
| `IK2_ATTN_MMA` | ik2 | ik2-internals |
| `IK2_ATTN_S8` | ik2 | ik2-internals |
| `IK2_ATTN_RDNA` | ik2 | ik2-internals |
| `IK2_XE_ATTN` | ik2 | ik2-internals |
| `IK2_EXPERT_MMA, IK2_EXPERT_MMA_SPLIT, IK2_EXPERT_MMA_SPLIT_DOWN` | ik2 | ik2-internals |
| `IK2_ARCH` | ik2 | ik2-internals |
| `IK2_DRAFT_WIDTH` | ik2 | draft-length |
| `IK2_DRAFT_ADAPT, IK2_DRAFT_PROBE, IK2_DRAFT_PROBE_W, IK2_DRAFT_DECAY, IK2_DRAFT_POS_DECAY, IK2_DRAFT_POLICY` | ik2 | draft-length |
| `IK2_DRAFT_CTX` | ik2 | other-drafters |
| `IK2_DRAFT_KV` | ik2 | other-drafters |
| `IK2_DRAFT_GRAPH, IK2_DRAFT_FOLD, IK2_DRAFT_ATTN` | ik2 | other-drafters |
| `IK2_DRAFT_COUPLE` | ik2 | other-drafters |
| `IK2_DRAFT_CONF, IK2_DRAFT_REST` | ik2 | draft-length |
| `IK2_DRAFT_START, IK2_DRAFT_LEARN` | ik2 | other-drafters |
| `IK2_DRAFT_VOCAB, IK2_DRAFT_VOCAB_N, IK2_DRAFT_VOCAB_DYN` | ik2 | other-drafters |
| `IK2_SPEC_LOG` | ik2 | other-drafters |
| `IK2_COLS_AHEAD, IK2_ATTN_TOKS, IK2_ATTN_SHARE, IK2_GATE_TOKS, IK2_BLOCK_FUSE` | ik2 | ik2-internals |
| `IK2_SPEC_PROF, IK2_BLOCK_WARM, IK2_WINDOW_CHECK` | ik2 | ik2-internals |
| `IK2_BLOCK, IK2_BLOCK_CHECK` | ik2 | ik2-internals |
| `IK2_RG_SLOTS` | ik2 | ik2-internals |
| `IK2_CAND` | ik2 | ik2-internals |
| `IK2_BATCH_PREFILL` | ik2 | ik2-internals |
| `IK2_SESSION_CACHE_GB, IK2_SESSION_CACHE_MIN` | ik2 | kept-conversations |
| `IK2_PAR_DECODE_PCT` | ik2 | parallel |
| `IK2_FLASH, IK2_MV, IK2_GROUP, IK2_OVERLAP, IK2_PREFETCH, IK2_SCAN, IK2_RELB, IK2_BORROW` | ik2 | ik2-internals |
| `IK2_DENSE` | ik2 | ik2-internals |
| `IK2_PROF, IK2_STATS` | ik2 | ik2-internals |
| `IK2_TRACE, IK2_POP_OUT, IK2_FORCE, IK2_LOGITS_OUT, IK2_MARGIN, IK2_VERIFY_CHECK, IK2_UP_MS, IK2_ALLOC_THREADS` | ik2 | ik2-internals |

#### GLM-5.3 (744B)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_GLM_KV_INT8` | maya | kv-format |
| `--kv-streaming, --kv-resident` | maya | kv-streaming |
| `MAYA_GLM_IDX_FP16` | maya | maya-internals |
| `MAYA_GLM_DSA_GRAPHS` | maya | maya-internals |
| `MAYA_GLM_LANE_ROW4` | maya | maya-internals |
| `MAYA_GLM_NGRAM_DRAFT` | maya | lookup-drafting |
| `MAYA_GLM_PROMPT_CACHE_DIR` | maya | kept-conversations |
| `MAYA_GLM_SPLIT_CARDS` | maya | layer-split |
| `promote_min` | maya | expert-hot-cache |
| `prefetch_n` | maya | maya-internals |
| `prefetch_at` | maya | maya-internals |
| `prefetch_rank` | maya | maya-internals |
| `prefetch_blocks` | maya | maya-internals |
| `mtp_keep` | maya | mtp-drafting |
| `cpu_split` | maya | pcie-cpu-split |
| `vram_evict` | maya | expert-hot-cache |
| `ngram` | maya | lookup-drafting |
| `lane_row4` | maya | maya-internals |
| `graphs` | maya | cuda-graphs |
| `pcie_frac_head` | maya | pcie-cpu-split |

#### AMD: setting up with a ROCm older than 7

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_HIP_ALLOW_ROCM6` | shared | amd-hip-setup |

#### Qwen4-35B-A3B

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_Q4_GPU_PEER` | shared | layer-split |
| `MAYA_Q4_RES16` | shared | prefill-gemm |
| `MAYA_Q4_POOL_SPIN_US` | shared | cpu-threads |

#### NemoChonk Nano: thinking off (`MAYA_NC_THINK_OFF`)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_THINK_OFF` | shared | nc-think-off |

#### NemoChonk Nano: repeatable mode (`--repeatable` / `MAYA_NC_REPEATABLE`)

| Setting | Engine | Row |
| --- | --- | --- |
| `--repeatable, MAYA_NC_REPEATABLE` | shared | repeatable |
| `MAYA_NC_DRAFT_PROG_CONF` | shared | draft-length |

#### NemoChonk Nano: the vision tower's GPU (`MAYA_NC_VISION_GPU`, opt-in)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_VISION_GPU` | shared | nc-vision-gpu |
| `MAYA_NC_VISION_CACHE_MIB` | shared | nc-vision-gpu |

#### NemoChonk Nano: SSD-tier prefill acceleration (`MAYA_NC_SSD_*`)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_SSD_THREADS` | shared | nc-ssd-prefill |
| `MAYA_NC_SSD_HOST_MOE` | shared | nc-ssd-prefill |
| `MAYA_NC_SSD_PREFETCH` | shared | nc-ssd-prefill |

#### NemoChonk Nano: KV staging for long prompts (`MAYA_NC_KV_STAGE`, CUDA, opt-in)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_KV_STAGE` | shared | nc-kv-stage |
| `MAYA_NC_KV_STAGE_ROWS` | shared | nc-kv-stage |
| `MAYA_NC_KV_PIECES` | shared | nc-kv-stage |
| `MAYA_NC_KV_IDX_HOST` | shared | nc-kv-stage |

#### NemoChonk Nano: the TP index on GPU 0 only (`MAYA_NC_TP_IDX0`, CUDA, opt-in)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_TP_IDX0` | shared | nc-tp-idx0 |

#### NemoChonk Nano: several conversations at once (`--parallel`, opt-in extras)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_BATCH` | shared | nc-parallel-batch |
| `MAYA_NC_BATCH_NUCLEUS` | shared | nc-parallel-batch |
| `MAYA_NC_BATCH_MERGE` | shared | nc-parallel-batch |
| `MAYA_NC_GDP_MERGE` | shared | nc-parallel-batch |
| `MAYA_NC_BATCH_GRAPH` | shared | nc-parallel-batch |
| `MAYA_NC_BATCH_GRAPH_MAX` | shared | nc-parallel-batch |
| `MAYA_NC_BATCH_GRAPH_LOG` | shared | nc-parallel-batch |
| `MAYA_NC_BATCH_GRAPH_WIN` | shared | nc-parallel-batch |
| `MAYA_NC_PREFILL_INTERLEAVE` | shared | nc-parallel-batch |
| `MAYA_NC_SEQ_PREALLOC` | shared | nc-parallel-batch |
| `MAYA_NC_PAR_DRAFT_MAX` | shared | nc-parallel-batch |
| `MAYA_NC_BATCH_DRAFT` | shared | nc-parallel-batch |
| `MAYA_NC_BATCH_FIT_CONVS` | shared | nc-parallel-batch |
| `MAYA_NC_BATCH_DRAFT_STATS` | shared | nc-parallel-batch |

#### NemoChonk Nano: index pool, index owner per conversation, load-time buffers (with `MAYA_NC_TP_IDX0=1`)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_IDX_OWNERS` | shared | nc-idx-pool |
| `MAYA_NC_MTP_IDX_OWN` | shared | nc-idx-pool |
| `MAYA_NC_IDX_POOL` | shared | nc-idx-pool |
| `MAYA_NC_IDX_POOL_MIB` | shared | nc-idx-pool |
| `MAYA_NC_IDX_POOL_FLOOR_TOKENS` | shared | nc-idx-pool |
| `MAYA_NC_IDX_POOL_MIN_TOKENS` | shared | nc-idx-pool |
| `MAYA_NC_KV_RESIDENT_CLAMP` | shared | nc-idx-pool |
| `MAYA_NC_KV_STAGE_EAGER` | shared | nc-idx-pool |
| `MAYA_NC_KV_STAGE_SHRINK` | shared | nc-idx-pool |
| `MAYA_NC_WS_ALIAS` | shared | nc-idx-pool |
| `MAYA_NC_BATCH_3072` | shared | nc-idx-pool |
| `MAYA_NC_GRAPH_MAX_PER_SEQ` | shared | nc-idx-pool |

#### NemoChonk Nano: one shared host K/V copy for every TP GPU (`MAYA_NC_KV_HOST_SHARED`, opt-in)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_KV_HOST_SHARED` | shared | nc-kv-host-shared |
| `MAYA_NC_KV_HOST_CHECK` | shared | nc-kv-host-shared |
| `MAYA_NC_HOST_ALLOC` | shared | nc-kv-host-shared |

#### NemoChonk Nano: faster start and slot-file restore

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_UPLOAD_THREADS` | shared | nc-startup |
| `MAYA_NC_PREFAULT` | shared | nc-startup |
| `MAYA_NC_UNMAP_BG` | shared | nc-startup |
| `MAYA_NC_SEQ_PREALLOC_BG` | shared | nc-startup |
| `MAYA_NC_SLOT_CHECK_AT_LOAD` | shared | nc-startup |

#### NemoChonk Nano: prefix share across conversations (`MAYA_NC_PREFIX_SHARE`, opt-in)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_PREFIX_SHARE` | shared | nc-prefix-share |
| `MAYA_NC_PREFIX_WAIT` | shared | nc-prefix-share |
| `MAYA_NC_BF16_TC_ROWS` | shared | nc-small-step-kernels |
| `MAYA_NC_MOE_FAST` | shared | nc-small-step-kernels |
| `MAYA_NC_Q8_FLOAT` | shared | nc-q8-float |
| `MAYA_NC_IQ_DENSE_TC` | shared | nc-iq-dense-tc |

#### NemoChonk Nano: a short output head for the drafts (`MAYA_NC_MTP_DRAFT_VOCAB`)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_MTP_DRAFT_VOCAB` | shared | nc-mtp-draft-vocab |
| `MAYA_NC_MTP_DRAFT_VOCAB_FILE` | shared | nc-mtp-draft-vocab |
| `MAYA_NC_MTP_DRAFT_VOCAB_DYN` | shared | nc-mtp-draft-vocab |
| `MAYA_NC_MTP_DRAFT_VOCAB_SAMPLED` | shared | nc-mtp-draft-vocab |

#### NemoChonk Nano: other programs' VRAM inside the reserve (`MAYA_NC_RESERVE_COVERS_EXTERNAL`, opt-in)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_RESERVE_COVERS_EXTERNAL` | shared | nc-reserve-external |
| `MAYA_NC_EXTERNAL_MIB_PER_GPU` | shared | nc-reserve-external |

#### NemoChonk Nano: fused index scoring and the index stripe (`MAYA_NC_IDX_FAST`, `MAYA_NC_IDX_STRIPE`, opt-in)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_IDX_FAST` | shared | nc-idx-fast |
| `MAYA_NC_IDX_FAST_ROWS` | shared | nc-idx-fast |
| `MAYA_NC_IDX_FAST_TPC` | shared | nc-idx-fast |
| `MAYA_NC_IDX_STRIPE` | shared | nc-idx-fast |
| `MAYA_NC_IDX_STRIPE_AT` | shared | nc-idx-fast |
| `MAYA_NC_IDX_STRIPE_XROWS` | shared | nc-idx-fast |
| `MAYA_NC_IDX_POOL_FOCUS` | shared | nc-idx-fast |
| `MAYA_NC_IDX_POOL_FOCUS_GPU` | shared | nc-idx-fast |
| `MAYA_NC_IDX_TIMING` | shared | nc-idx-fast |
| `MAYA_NC_IDX_SEL_DUMP` | shared | nc-idx-fast |

#### NemoChonk Nano: the prompt lookup through JSON escaping (`MAYA_NC_LOOKUP_JSON`)

| Setting | Engine | Row |
| --- | --- | --- |
| `MAYA_NC_LOOKUP_JSON` | shared | lookup-drafting |

### 4.5 Branches on a family, an engine_kind or a program name

Each test in `maya.py`, `serve/server.py`, `serve/models.py`, in the order of the file: the function, the condition (what it tests in brackets) and its row. Line numbers stay out of this file, so that an edit elsewhere in the file does not make it stale; `--json` gives them.

| File | Function | Condition | Engines named | Row |
| --- | --- | --- | --- | --- |
| `maya.py` | `exe_for_target` | `target == "maya-ling" [program]` | ling | launcher-server-command |
| `maya.py` | `exe_for_target` | `target == "maya-qwen4moe" [program]` | qwen4moe | launcher-server-command |
| `maya.py` | `intel_runs` | `family == "ik2" [family]` | ik2 | intel-sycl |
| `maya.py` | `intel_runs` | `family in ("qwen4moe", "nemochonk", "hy4", "deepseek") [family]` | ds4, hy4, qwen4moe | intel-sycl |
| `maya.py` | `intel_glm_asked` | `family == "glm" [family]` | maya | intel-sycl |
| `maya.py` | `intel_glm_cfg` | `config_family(cfg) == "glm" [family]` | maya | intel-sycl |
| `maya.py` | `choose_intel_model` | `config_family(prev) == "nemochonk" and NEMOCHONK in picks [family]` | - | intel-sycl |
| `maya.py` | `choose_intel_model` | `len(picks) > 2 and config_family(prev) == "qwen4moe" [family]` | qwen4moe | intel-sycl |
| `maya.py` | `choose_intel_model` | `config_family(prev) == "qwen4moe" or (runs and not prev) [family]` | qwen4moe | intel-sycl |
| `maya.py` | `choose_intel_model` | `config_family(prev) == "deepseek" and DS4 in picks [family]` | ds4 | intel-sycl |
| `maya.py` | `check_intel_pc` | `family in ("qwen4moe", "nemochonk", "deepseek", "glm") [family]` | ds4, maya, qwen4moe | intel-sycl |
| `maya.py` | `compile_engine_intel` | `not WIN and target == "maya-qwen4moe" [program]` | qwen4moe | intel-sycl |
| `maya.py` | `compile_engine_intel` | `target == "maya-ds4" [program]` | ds4 | intel-sycl |
| `maya.py` | `compile_engine_intel` | `target == "maya-ds4" and aot [program]` | ds4 | intel-sycl |
| `maya.py` | `compile_engine_intel` | `target == "maya-ds4" [program]` | ds4 | intel-sycl |
| `maya.py` | `compile_engine_intel` | `target == "maya-hy4" [program]` | hy4 | intel-sycl |
| `maya.py` | `compile_engine_intel` | `t != target and t in ("maya", "maya-ik2", "maya-hy4", "maya-qwen4moe", "maya-ds4", "maya-nemochonk") and was.get("backend") == "intel" and was.get("src") == src and exe_for_target(t).exists() [program]` | ds4, hy4, ik2, maya, qwen4moe | intel-sycl |
| `maya.py` | `compile_engine_intel` | `not WIN and target == "maya-qwen4moe" [program]` | qwen4moe | intel-sycl |
| `maya.py` | `choose_gpus` | `family == "ik2" [family]` | ik2 | gpus |
| `maya.py` | `choose_gpus` | `family == "qwen4moe" [family]` | qwen4moe | gpus |
| `maya.py` | `choose_gpus` | `family == "qwen4moe" [family]` | qwen4moe | gpus |
| `maya.py` | `choose_gpus` | `family == "minimax" [family]` | mm3 | gpus |
| `maya.py` | `choose_gpus` | `family == "hy4" [family]` | hy4 | gpus |
| `maya.py` | `check_pc` | `family == "deepseek" [family]` | ds4 | launcher-check-pc |
| `maya.py` | `check_pc` | `family == "minimax" [family]` | mm3 | launcher-check-pc |
| `maya.py` | `check_pc` | `family == "ik2" [family]` | ik2 | launcher-check-pc |
| `maya.py` | `check_pc` | `family == "hy4" [family]` | hy4 | launcher-check-pc |
| `maya.py` | `check_pc` | `family == "nemochonk" [family]` | - | launcher-check-pc |
| `maya.py` | `check_pc` | `family == "qwen4moe" [family]` | qwen4moe | launcher-check-pc |
| `maya.py` | `check_pc` | `family not in ("qwen4moe", "nemochonk") [family]` | qwen4moe | launcher-check-pc |
| `maya.py` | `check_pc` | `family == 'nemochonk' [family]` | - | launcher-check-pc |
| `maya.py` | `check_pc` | `family in ("ling", "qwen4moe", "nemochonk") [family]` | ling, qwen4moe | launcher-check-pc |
| `maya.py` | `check_pc` | `family == "deepseek" [family]` | ds4 | launcher-check-pc |
| `maya.py` | `check_pc` | `family != "glm" [family]` | maya | launcher-check-pc |
| `maya.py` | `check_pc` | `family == 'nemochonk' [family]` | - | launcher-check-pc |
| `maya.py` | `check_pc` | `family == 'qwen4moe' [family]` | qwen4moe | launcher-check-pc |
| `maya.py` | `check_pc` | `family == "qwen" [family]` | maya | launcher-check-pc |
| `maya.py` | `check_pc` | `family == "qwen4moe" [family]` | qwen4moe | launcher-check-pc |
| `maya.py` | `check_pc` | `family == "nemochonk" [family]` | - | launcher-check-pc |
| `maya.py` | `check_pc` | `family in ("qwen4moe", "nemochonk") [family]` | qwen4moe | launcher-check-pc |
| `maya.py` | `check_pc` | `family == "nemochonk" [family]` | - | launcher-check-pc |
| `maya.py` | `check_pc` | `family == "hy4" [family]` | hy4 | launcher-check-pc |
| `maya.py` | `check_pc` | `vram < 23 and not ds4 and not mm3 and family not in ("qwen", "qwen4moe", "hy4", "ik2", "nemochonk") [family]` | hy4, ik2, maya, qwen4moe | launcher-check-pc |
| `maya.py` | `check_pc` | `hy4 or ik2 or family == "qwen4moe" [family]` | qwen4moe | launcher-check-pc |
| `maya.py` | `setup_title` | `FAMILY_TITLE.get(fam, Q.MODEL.get(fam, "")) [lookup]` | - | launcher-setup |
| `maya.py` | `setup_title` | `Q.MODEL.get(fam, "") [lookup]` | - | launcher-setup |
| `maya.py` | `parallel_ok` | `family == "ik2" [family]` | ik2 | parallel |
| `maya.py` | `parallel_ok` | `family in PARALLEL_FAMILIES [family]` | ds4, hy4, maya, mm3, qwen4moe | parallel |
| `maya.py` | `check_parallel` | `family == "ik2" [family]` | ik2 | parallel |
| `maya.py` | `check_parallel` | `family == "deepseek" [family]` | ds4 | parallel |
| `maya.py` | `check_parallel` | `family == "hy4" [family]` | hy4 | parallel |
| `maya.py` | `check_parallel` | `family == "minimax" [family]` | mm3 | parallel |
| `maya.py` | `check_parallel` | `family == "ik2" [family]` | ik2 | parallel |
| `maya.py` | `check_parallel` | `family == "ling" [family]` | ling | parallel |
| `maya.py` | `check_parallel` | `family == "qwen4moe" [family]` | qwen4moe | parallel |
| `maya.py` | `check_parallel` | `family == "nemochonk" [family]` | - | parallel |
| `maya.py` | `choose_model` | `getattr(a, "model_dir", None) and exl3_folder_family(a.model_dir) == "glm" [family]` | maya | launcher-setup |
| `maya.py` | `compile_engine_qwen4moe_cpu` | `t != target and t in ("maya-qwen4moe", "maya-nemochonk") and was.get("backend") == "cpu" and was.get("src") == src and exe_for_target(t).exists() [program]` | qwen4moe | launcher-other-families |
| `maya.py` | `refresh_mixed_builds` | `WIN or mixed_gpus_is_off(cfg.get("mixed_gpus")) or fam is None or cfg.get("mixed_exe") [family]` | - | mixed-vendors |
| `maya.py` | `refresh_mixed_builds` | `fam != "nemochonk" [family]` | - | mixed-vendors |
| `maya.py` | `refresh_mixed_builds` | `{"deepseek": "maya-ds4", "qwen4moe": "maya-qwen4moe", "nemochonk": "maya-nemochonk"}.get(fam, "maya") [lookup]` | ds4, maya, qwen4moe | mixed-vendors |
| `maya.py` | `set_drafting` | `value in NEMOCHONK_DRAFT_CHOICES and fam != "nemochonk" [family]` | - | drafting-mode |
| `maya.py` | `set_drafting` | `fam == "nemochonk" [family]` | - | drafting-mode |
| `maya.py` | `set_drafting` | `fam == "qwen4moe" [family]` | qwen4moe | drafting-mode |
| `maya.py` | `set_drafting` | `fam == "ling" [family]` | ling | drafting-mode |
| `maya.py` | `set_drafting` | `fam == "ik2" [family]` | ik2 | drafting-mode |
| `maya.py` | `set_drafting` | `fam == "hy4" [family]` | hy4 | drafting-mode |
| `maya.py` | `set_drafting` | `fam in ("deepseek", "minimax") [family]` | ds4, mm3 | drafting-mode |
| `maya.py` | `set_drafting` | `fam == "minimax" [family]` | mm3 | drafting-mode |
| `maya.py` | `set_drafting` | `fam == "qwen" [family]` | maya | drafting-mode |
| `maya.py` | `set_vram_reserve` | `family in ("glm", "qwen") and backend != "metal" [family]` | maya | vram-reserve |
| `maya.py` | `set_vram_reserve` | `family == "deepseek" [family]` | ds4 | vram-reserve |
| `maya.py` | `set_vram_reserve` | `family in ("minimax", "ling", "nemochonk") [family]` | ling, mm3 | vram-reserve |
| `maya.py` | `set_vram_reserve` | `family == "hy4" [family]` | hy4 | vram-reserve |
| `maya.py` | `set_vram_reserve` | `family == "qwen4moe" [family]` | qwen4moe | vram-reserve |
| `maya.py` | `add_profile` | `config_family(cfg) != "glm" [family]` | maya | expert-profile |
| `maya.py` | `calibrate_config` | `config_family(cfg) == "deepseek" [family]` | ds4 | calibration |
| `maya.py` | `calibrate_config` | `config_family(cfg) == "minimax" [family]` | mm3 | calibration |
| `maya.py` | `calibrate_config` | `config_family(cfg) == "qwen" [family]` | maya | calibration |
| `maya.py` | `calibrate_config` | `config_family(cfg) == "ling" [family]` | ling | calibration |
| `maya.py` | `calibrate_config` | `config_family(cfg) == "qwen4moe" [family]` | qwen4moe | calibration |
| `maya.py` | `calibrate_config` | `config_family(cfg) == "hy4" [family]` | hy4 | calibration |
| `maya.py` | `calibrate_config` | `config_family(cfg) == "ik2" [family]` | ik2 | calibration |
| `maya.py` | `q4x_config_migrate` | `config_family(cfg) != "hy4" or res not in ("on", "off") or \ str(env.get(HY4_Q4X_ENV)) != ("1" if res == "on" else "0") [family]` | hy4 | launcher-other-families |
| `maya.py` | `hy4_engine_drafting` | `config_family(cfg) == "hy4" [family]` | hy4 | drafting-mode |
| `maya.py` | `needs_speed_calibration` | `config_family(cfg) == "hy4" [family]` | hy4 | calibration |
| `maya.py` | `needs_speed_calibration` | `config_family(cfg) in ("qwen", "ik2", "qwen4moe") [family]` | ik2, maya, qwen4moe | calibration |
| `maya.py` | `needs_speed_calibration` | `config_family(cfg) in ("deepseek", "minimax") [family]` | ds4, mm3 | calibration |
| `maya.py` | `needs_speed_calibration` | `config_family(cfg) == "minimax" [family]` | mm3 | calibration |
| `maya.py` | `speed_calibration` | `config_family(cfg) == "qwen" [family]` | maya | calibration |
| `maya.py` | `speed_calibration` | `config_family(cfg) == "qwen4moe" [family]` | qwen4moe | calibration |
| `maya.py` | `speed_calibration` | `config_family(cfg) == "ik2" [family]` | ik2 | calibration |
| `maya.py` | `speed_calibration` | `config_family(cfg) == "hy4" [family]` | hy4 | calibration |
| `maya.py` | `speed_calibration` | `config_family(cfg) in ("deepseek", "minimax") [family]` | ds4, mm3 | calibration |
| `maya.py` | `hy4_both_drafters` | `config_family(cfg) == "hy4" [family]` | hy4 | drafting-mode |
| `maya.py` | `glm_draft_length_candidate` | `config_family(cfg) != "glm" or cfg.get("backend") != "cuda" or parallel_of(cfg) > 1 [family]` | maya | launcher-other-families |
| `maya.py` | `mixed_family` | `fam in ("deepseek", "qwen4moe", "nemochonk") [family]` | ds4, qwen4moe | mixed-vendors |
| `maya.py` | `mixed_why_not` | `fam == "glm" [family]` | maya | mixed-vendors |
| `maya.py` | `mixed_why_not` | `fam in ("deepseek", "qwen4moe", "nemochonk") [family]` | ds4, qwen4moe | mixed-vendors |
| `maya.py` | `set_mixed_gpus` | `fam == "qwen4moe" [family]` | qwen4moe | mixed-vendors |
| `maya.py` | `set_mixed_gpus` | `fam == "glm" [family]` | maya | mixed-vendors |
| `maya.py` | `set_mixed_gpus` | `fam == "nemochonk" [family]` | - | mixed-vendors |
| `maya.py` | `needs_link_calibration` | `fam == "nemochonk" [family]` | - | mixed-vendors |
| `maya.py` | `needs_link_calibration` | `not G53_BOTH_AUTO and fam == "glm" and G53.config_is_glm_dsa(cfg) [family]` | maya | mixed-vendors |
| `maya.py` | `needs_link_calibration` | `fam is not None [family]` | - | mixed-vendors |
| `maya.py` | `link_calibration` | `mixed_family(cfg) == "nemochonk" [family]` | - | mixed-vendors |
| `maya.py` | `link_calibration` | `mixed_family(cfg) == "glm" [family]` | maya | mixed-vendors |
| `maya.py` | `needs_prefill_calibration` | `config_family(cfg) == "minimax" [family]` | mm3 | calibration |
| `maya.py` | `speed_calibration_ds4` | `config_family(cfg) == "minimax" and parallel_of(cfg) > 1 [family]` | mm3 | calibration |
| `maya.py` | `keep_drafting` | `config_family(cfg) in ("deepseek", "minimax") [family]` | ds4, mm3 | drafting-mode |
| `maya.py` | `keep_drafting` | `config_family(cfg) == "qwen" [family]` | maya | drafting-mode |
| `maya.py` | `server_command` | `config_family(cfg) == "deepseek" [family]` | ds4 | launcher-server-command |
| `maya.py` | `server_command` | `config_family(cfg) == "ik2" [family]` | ik2 | launcher-server-command |
| `maya.py` | `server_command` | `config_family(cfg) == "ling" [family]` | ling | launcher-server-command |
| `maya.py` | `server_command` | `config_family(cfg) == "qwen4moe" [family]` | qwen4moe | launcher-server-command |
| `maya.py` | `server_command` | `config_family(cfg) == "nemochonk" [family]` | - | launcher-server-command |
| `maya.py` | `server_command` | `config_family(cfg) == "glm" [family]` | maya | launcher-server-command |
| `maya.py` | `server_command` | `(ds4 or config_family(cfg) == "hy4") and pack is not None and (pack / PACK_SOURCES).exists() [family]` | hy4 | launcher-server-command |
| `maya.py` | `server_command` | `{"deepseek": "DeepSeek's DSpark drafter", "minimax": "MiniMax's DSpark drafter", "hy4": "the MTP block or the DFly2 drafter"}.get( config_family(cfg), "DFlash2") [lookup]` | ds4, hy4, mm3 | launcher-server-command |
| `maya.py` | `server_command` | `config_family(cfg) == "minimax" [family]` | mm3 | launcher-server-command |
| `maya.py` | `server_command` | `config_family(cfg) == "hy4" [family]` | hy4 | launcher-server-command |
| `maya.py` | `server_command` | `config_family(cfg) == "ik2" [family]` | ik2 | launcher-server-command |
| `maya.py` | `server_command` | `config_family(cfg) == "qwen" [family]` | maya | launcher-server-command |
| `maya.py` | `report` | `config_family(cfg) == "deepseek" [family]` | ds4 | launcher-bench |
| `maya.py` | `report` | `config_family(cfg) == "minimax" [family]` | mm3 | launcher-bench |
| `maya.py` | `report` | `config_family(cfg) == "hy4" [family]` | hy4 | launcher-bench |
| `maya.py` | `report` | `config_family(cfg) == "ik2" [family]` | ik2 | launcher-bench |
| `maya.py` | `bench_exe` | `{"deepseek": "maya-ds4", "minimax": "maya-mm3", "hy4": "maya-hy4", "ik2": "maya-ik2", "ling": "maya-ling", "qwen4moe": "maya-qwen4moe", "nemochonk": "maya-nemochonk"}.get(config_family(cfg), "maya") [lookup]` | ds4, hy4, ik2, ling, maya, mm3, qwen4moe | launcher-bench |
| `maya.py` | `bench_chat` | `family == "deepseek" [family]` | ds4 | launcher-bench |
| `maya.py` | `bench_chat` | `family == "minimax" [family]` | mm3 | launcher-bench |
| `maya.py` | `bench_chat` | `family == "hy4" [family]` | hy4 | launcher-bench |
| `maya.py` | `bench_chat` | `family == "ik2" [family]` | ik2 | launcher-bench |
| `maya.py` | `bench_chat` | `family == "ling" [family]` | ling | launcher-bench |
| `maya.py` | `bench_chat` | `family == "qwen" [family]` | maya | launcher-bench |
| `maya.py` | `bench_chat` | `family == "qwen4moe" [family]` | qwen4moe | launcher-bench |
| `maya.py` | `bench_model_name` | `p.name in ("pack", "maya-hy4", "maya-ik2") or p.suffix == ".gguf" [program]` | hy4, ik2 | launcher-bench |
| `maya.py` | `_set_up` | `intel and family == "glm" [family]` | maya | launcher-setup |
| `maya.py` | `_set_up` | `FAMILY_TITLE.get(family, Q.MODEL.get(family, family)) [lookup]` | - | launcher-setup |
| `maya.py` | `_set_up` | `Q.MODEL.get(family, family) [lookup]` | - | launcher-setup |
| `maya.py` | `_set_up` | `family != "nemochonk" and getattr(a, "drafting", None) in NEMOCHONK_DRAFT_CHOICES [family]` | - | launcher-setup |
| `maya.py` | `_set_up` | `family == "deepseek" [family]` | ds4 | launcher-setup |
| `maya.py` | `_set_up` | `family == "minimax" [family]` | mm3 | launcher-setup |
| `maya.py` | `_set_up` | `family == "qwen" [family]` | maya | launcher-setup |
| `maya.py` | `_set_up` | `family == "hy4" [family]` | hy4 | launcher-setup |
| `maya.py` | `_set_up` | `family == "ik2" [family]` | ik2 | launcher-setup |
| `maya.py` | `_set_up` | `family == "ling" [family]` | ling | launcher-setup |
| `maya.py` | `_set_up` | `family == "qwen4moe" [family]` | qwen4moe | launcher-setup |
| `maya.py` | `_set_up` | `family == "nemochonk" [family]` | - | launcher-setup |
| `maya.py` | `set_up_ds4` | `config_family(c) == "deepseek" and c.get("backend", "cuda") == prev.get("backend", "cuda") and Q.config_key(c) == quant [family]` | ds4 | launcher-setup |
| `maya.py` | `mm3_own_dir` | `quant != "exl3" or not model_dir or exl3_folder_family(model_dir) != "minimax" [family]` | mm3 | launcher-other-families |
| `maya.py` | `hy4_room_due` | `not WIN or (cfg.get("backend") or "cuda") != "cuda" or Path(str(cfg.get("exe") or "")).stem.lower() != "maya-hy4" [program]` | hy4 | room-report |
| `maya.py` | `hy4_places` | `config_family(cfg) == "hy4" and (cfg.get("installer") or {}).get("model_dir") [family]` | hy4 | launcher-other-families |
| `maya.py` | `qwen_places` | `config_family(cfg) == "qwen" and (cfg.get("installer") or {}).get("model_dir") [family]` | maya | launcher-other-families |
| `maya.py` | `set_up_qwen` | `config_family(c) == "qwen" and ((c.get("installer") or {}).get("qwen_quant") or "q5_k_m") == quant [family]` | maya | launcher-setup |
| `maya.py` | `ik2_small_pick` | `config_family(prev) == "ik2" and Q.ik2_small_key(Q.config_key(prev)) [family]` | ik2 | launcher-other-families |
| `maya.py` | `ik2_quant_pick` | `config_family(prev) == "ik2" and (prev.get("installer") or {}).get("ik2_quant") [family]` | ik2 | launcher-other-families |
| `maya.py` | `ik2_dir` | `d and Path(d).is_dir() and config_family(prev) == "ik2" and Q.is_ik2_mini(prev) != small [family]` | ik2 | launcher-other-families |
| `maya.py` | `set_up_ik2` | `config_family(prev) == "ik2" [family]` | ik2 | launcher-setup |
| `maya.py` | `ling_choose_quant` | `not key and not getattr(a, "model_dir", None) and config_family(prev) == "ling" [family]` | ling | launcher-other-families |
| `maya.py` | `set_up_ling` | `config_family(prev) != "ling" [family]` | ling | launcher-setup |
| `maya.py` | `set_up_qwen4moe` | `config_family(prev) != "qwen4moe" [family]` | qwen4moe | launcher-setup |
| `maya.py` | `set_up_qwen4moe` | `config_family(prev) == "qwen4moe" [family]` | qwen4moe | launcher-setup |
| `maya.py` | `_latest_family_config` | `prev and config_family(prev) == family and prev.get("backend", "cuda") == backend [family]` | - | **none** |
| `maya.py` | `_latest_family_config` | `config_family(c) == family and c.get("backend", "cuda") == backend [family]` | - | **none** |
| `maya.py` | `set_up_nemochonk` | `config_family(prev) != "nemochonk" [family]` | - | launcher-setup |
| `maya.py` | `set_up_nemochonk` | `config_family(c) == "nemochonk" and (c.get("installer") or {}).get("nemochonk_quant") == key [family]` | - | launcher-setup |
| `maya.py` | `model_option` | `family != "nemochonk" and getattr(a, "nemochonk_quant", None) [family]` | - | launcher-setup |
| `maya.py` | `model_option` | `family == "glm" [family]` | maya | launcher-setup |
| `maya.py` | `model_option` | `family == "qwen" [family]` | maya | launcher-setup |
| `maya.py` | `model_option` | `family == "ik2" [family]` | ik2 | launcher-setup |
| `maya.py` | `model_option` | `family == "qwen4moe" [family]` | qwen4moe | launcher-setup |
| `maya.py` | `model_option` | `family == "ling" [family]` | ling | launcher-setup |
| `maya.py` | `model_option` | `family == "nemochonk" [family]` | - | launcher-setup |
| `maya.py` | `model_option` | `family == "deepseek" and key == Q.DS4_1214_MODEL_KEY [family]` | ds4 | launcher-setup |
| `maya.py` | `model_option` | `{"deepseek": (DS4, "ds4_quant"), "hy4": (HY4, "hy4_quant")}.get(family, (MM3, "mm3_quant")) [lookup]` | ds4, hy4 | launcher-setup |
| `maya.py` | `main` | `config_family(cfg) != "deepseek" [family]` | ds4 | launcher-setup |
| `maya.py` | `main` | `mixed_family(cfg) is None [family]` | - | launcher-setup |
| `maya.py` | `main` | `config_family(cfg) != "deepseek" [family]` | ds4 | launcher-setup |
| `maya.py` | `main` | `exl3_folder_family(a.model_dir) is None [family]` | - | launcher-setup |
| `maya.py` | `main` | `config_family(prev) == "hy4" [family]` | hy4 | launcher-setup |
| `maya.py` | `main` | `config_family(prev) == "hy4" [family]` | hy4 | launcher-setup |
| `serve/server.py` | `hy4_hot_file` | `pack.name == "maya-hy4" [program]` | hy4 | server-family |
| `serve/server.py` | `<masked>Engine.__init__` | `Path(str(exe)).stem.lower() == "maya-hy4" [program]` | hy4 | server-family |
| `serve/server.py` | `<masked>Engine.set_context` | `"--ctx" in args[:-1] and Path(str(exe)).name.startswith("maya-ling") [program]` | ling | server-family |
| `serve/server.py` | `vision_plan` | `models.family(cfg) != "ik2" [family]` | ik2 | vision |
| `serve/server.py` | `engine_args` | `len(gl) > 1 and models.family(cfg) in ("qwen4moe", "nemochonk") and cfg.get("backend") not in ("metal", "intel") [family]` | qwen4moe | layer-split |
| `serve/server.py` | `engine_args` | `len(gl) > 1 and "--layer-split" not in args and models.family(cfg) not in ("ik2", "ling") [family]` | ik2, ling | layer-split |
| `serve/server.py` | `child_env` | `models.family(cfg) == "glm" [family]` | maya | server-family |
| `serve/server.py` | `child_env` | `models.family(cfg) == "hy4" [family]` | hy4 | server-family |
| `serve/server.py` | `child_env` | `models.family(cfg) == "ik2" and "--drafting" in (cfg.get("args") or []) [family]` | ik2 | server-family |
| `serve/server.py` | `child_env` | `models.family(cfg) == "qwen4moe" and "MAYA_Q4_DRAFT_IDS" not in env [family]` | qwen4moe | server-family |
| `serve/server.py` | `speculation_modes` | `info.get("engine_kind") in ("ling", "nemochonk", "qwen4moe") and "spec" in info [engine_kind]` | ling, qwen4moe | drafting-mode |
| `serve/server.py` | `Service._save_context` | `"--ctx" in args[:-1] and models.family(cfg) == "ling" [family]` | ling | server-family |
| `serve/server.py` | `Service.metrics` | `engine.get("engine_kind") == "nemochonk" [engine_kind]` | - | server-family |
| `serve/server.py` | `Service._qwen4moe_guard` | `info.get("engine_kind") == "qwen4moe" [engine_kind]` | qwen4moe | server-apis |
| `serve/server.py` | `ds4_one_gpu_switch_note` | `models.family(cfg) != "deepseek" or cfg.get("backend") != "hip" or len(gpu_list(cfg)) > 1 [family]` | ds4 | mixed-vendors |
| `serve/server.py` | `main` | `len(gpu_list(cfg)) > 1 and models.family(cfg) != "ik2" [family]` | ik2 | layer-split |
| `serve/server.py` | `main` | `models.family(cfg) == "ik2" [family]` | ik2 | layer-split |
| `serve/server.py` | `main` | `models.family(cfg) == "ling" [family]` | ling | layer-split |
| `serve/server.py` | `main` | `models.family(cfg) == "ling" and target_p.is_file() [family]` | ling | layer-split |
| `serve/server.py` | `main` | `models.family(cfg) in ("qwen4moe", "nemochonk") [family]` | qwen4moe | layer-split |
| `serve/server.py` | `main` | `models.family(cfg) == "deepseek" [family]` | ds4 | layer-split |
| `serve/models.py` | `pack_of` | `family(cfg) in ("ling", "qwen4moe", "nemochonk") [family]` | ling, qwen4moe | models-family |
| `serve/models.py` | `pack_of` | `not p and family(cfg) in ("ik2", "ling", "qwen4moe", "nemochonk") and own_gguf and cfg.get("tokenizer") [family]` | ik2, ling, qwen4moe | models-family |
| `serve/models.py` | `trained_context_of` | `family(cfg) in ("ling", "qwen4moe", "nemochonk") and any(f in args[:-1] for f in ("--gguf", "--model", "-m")) [family]` | ling, qwen4moe | models-family |
| `serve/models.py` | `context_range` | `CONTEXT_TESTED.get(engine_kind, CONTEXT_TESTED_DEFAULT) [lookup]` | - | models-family |
| `serve/models.py` | `ablate_choice` | `fam not in ABLATE_FAMILIES or (fam == "glm" and cfg.get("backend") == "metal") or ( fam == "qwen4moe" and (cfg.get("backend") or "cuda") not in QWEN4MOE_ABLATE_BACKENDS) [family]` | ds4, hy4, ik2, maya, mm3, qwen4moe | ablation |
| `serve/models.py` | `ablate_choice` | `fam == "qwen4moe" [family]` | qwen4moe | ablation |
| `serve/models.py` | `ablate_choice` | `fam == "minimax" and (_int(flag(cfg.get("args") or [], "--tp"), 0) or 0) > 0 [family]` | mm3 | ablation |
| `serve/models.py` | `ablate_args` | `p is None or family(cfg) not in ABLATE_FAMILIES or (family(cfg) == "glm" and cfg.get("backend") == "metal") or ( family(cfg) == "qwen4moe" and (cfg.get("backend") or "cuda") not in QWEN4MOE_ABLATE_... [family]` | ds4, hy4, ik2, maya, mm3, qwen4moe | ablation |
| `serve/models.py` | `_choices` | `family(cfg) == "minimax" [family]` | mm3 | models-family |
| `serve/models.py` | `_choices` | `family(cfg) == "deepseek" [family]` | ds4 | models-family |
| `serve/models.py` | `_choices` | `family(cfg) == "hy4" [family]` | hy4 | models-family |
| `serve/models.py` | `_choices` | `family(cfg) == "ling" [family]` | ling | models-family |
| `serve/models.py` | `_choices` | `family(cfg) == "qwen4moe" [family]` | qwen4moe | models-family |
| `serve/models.py` | `_choices` | `family(cfg) == "nemochonk" [family]` | - | models-family |
| `serve/models.py` | `_choices` | `family(cfg) == "ik2" and cfg.get("backend") == "intel" [family]` | ik2 | models-family |
| `serve/models.py` | `_choices` | `family(cfg) == "ik2" [family]` | ik2 | models-family |
| `serve/models.py` | `_choices` | `family(cfg) == "qwen" [family]` | maya | models-family |
| `serve/models.py` | `settings_of` | `family(cfg) in ("ling", "qwen4moe", "nemochonk") [family]` | ling, qwen4moe | models-family |
| `serve/models.py` | `settings_of` | `family(cfg) == "minimax" [family]` | mm3 | models-family |
| `serve/models.py` | `settings_of` | `family(cfg) == "hy4" [family]` | hy4 | models-family |
| `serve/models.py` | `settings_of` | `family(cfg) == "ling" [family]` | ling | models-family |
| `serve/models.py` | `settings_of` | `family(cfg) == "qwen4moe" [family]` | qwen4moe | models-family |
| `serve/models.py` | `settings_of` | `family(cfg) == "nemochonk" [family]` | - | models-family |
| `serve/models.py` | `settings_of` | `family(cfg) == "ik2" [family]` | ik2 | models-family |
| `serve/models.py` | `settings_of` | `family(cfg) == "qwen" [family]` | maya | models-family |
| `serve/models.py` | `settings_of` | `family(cfg) == "deepseek" [family]` | ds4 | models-family |
| `serve/models.py` | `apply` | `fam == "deepseek" [family]` | ds4 | models-family |
| `serve/models.py` | `apply` | `{"minimax": MM3_KEYS, "deepseek": DS4_KEYS, "qwen": QWEN_KEYS, "hy4": HY4_KEYS, "ik2": IK2_KEYS, "ling": LING_KEYS, "qwen4moe": QWEN4MOE_KEYS, "nemochonk": NEMOCHONK_KEYS}.get(fam, GLM_KEYS) [lookup]` | ds4, hy4, ik2, ling, maya, mm3, qwen4moe | models-family |
| `serve/models.py` | `apply` | `fam == "qwen4moe" [family]` | qwen4moe | models-family |
| `serve/models.py` | `apply` | `fam == "nemochonk" [family]` | - | models-family |
| `serve/models.py` | `apply` | `fam == "hy4" [family]` | hy4 | models-family |
| `serve/models.py` | `apply` | `fam == "ik2" [family]` | ik2 | models-family |
| `serve/models.py` | `apply` | `fam == "ling" [family]` | ling | models-family |
| `serve/models.py` | `apply` | `not isinstance(gpus, list) or not all(isinstance(g, int) and not isinstance(g, bool) and 0 <= g < 64 for g in gpus) or (not gpus and (fam not in ("qwen4moe", "nemochonk") or gpus_of(cfg))) [family]` | qwen4moe | models-family |
| `serve/models.py` | `apply` | `fam not in ("minimax", "hy4", "ik2", "qwen4moe", "nemochonk", "ling") [family]` | hy4, ik2, ling, mm3, qwen4moe | models-family |
| `serve/models.py` | `apply` | `fam == "qwen4moe" [family]` | qwen4moe | models-family |
| `serve/models.py` | `apply` | `fam == "nemochonk" [family]` | - | models-family |
| `serve/models.py` | `apply` | `fam == "qwen" [family]` | maya | models-family |
| `serve/models.py` | `apply` | `fam == "hy4" [family]` | hy4 | models-family |
| `serve/models.py` | `apply` | `fam == "ling" [family]` | ling | models-family |
| `serve/models.py` | `apply` | `fam == "ik2" [family]` | ik2 | models-family |
| `serve/models.py` | `apply` | `fam == "minimax" [family]` | mm3 | models-family |
| `serve/models.py` | `shown_settings` | `family(cfg) == "ik2" [family]` | ik2 | models-family |
| `serve/models.py` | `folder_size` | `cfg is not None and family(cfg) == "nemochonk" [family]` | - | models-family |
| `serve/models.py` | `describe` | `{"deepseek": "ds4", "minimax": "mm3", "ik2": "ik2", "ling": "ling", "qwen4moe": "qwen4moe", "nemochonk": "nemochonk", "hy4": "hy4-q4" if hy4_plain(cfg) else "hy4"}.get(family(cfg), "") [lookup]` | ds4, hy4, ik2, ling, mm3, qwen4moe | models-family |
| `serve/models.py` | `describe` | `family(cfg) == "hy4" [family]` | hy4 | models-family |
| `serve/models.py` | `describe` | `family(cfg) == "ik2" [family]` | ik2 | models-family |
| `serve/models.py` | `describe` | `family(cfg) == "hy4" and not hy4_plain(cfg) [family]` | hy4 | models-family |
| `serve/models.py` | `describe` | `family(cfg) == "hy4" [family]` | hy4 | models-family |
| `serve/models.py` | `describe` | `family(cfg) == "ling" [family]` | ling | models-family |
| `serve/models.py` | `describe` | `{"deepseek": DS4_CONTEXTS, "minimax": MM3_CONTEXTS, "qwen": QWEN_CONTEXTS, "hy4": hy4_fits, "ik2": IK2F.CONTEXTS, "ling": LING_CONTEXTS, "qwen4moe": QWEN4MOE_CONTEXTS, "nemochonk": NEMOCHONK_CONTEX... [lookup]` | ds4, hy4, ik2, ling, maya, mm3, qwen4moe | models-family |
| `serve/models.py` | `vision_files` | `family(cfg) in ("qwen4moe", "nemochonk") [family]` | qwen4moe | models-family |
| `serve/models.py` | `vision_files` | `family(cfg) == "nemochonk" [family]` | - | models-family |
| `serve/models.py` | `runs_from` | `family(cfg) == "qwen4moe" [family]` | qwen4moe | models-family |
| `serve/models.py` | `runs_from` | `family(cfg) == "nemochonk" [family]` | - | models-family |
| `serve/models.py` | `delete_plan` | `family(cfg) == "qwen4moe" [family]` | qwen4moe | models-family |
| `serve/models.py` | `delete_plan` | `family(cfg) == "nemochonk" [family]` | - | models-family |
| `serve/models.py` | `delete_plan` | `family(cfg) == "qwen4moe" [family]` | qwen4moe | models-family |
| `serve/models.py` | `delete_plan` | `family(cfg) == "qwen4moe" [family]` | qwen4moe | models-family |
| `serve/models.py` | `delete_plan` | `family(cfg) != "qwen4moe" [family]` | qwen4moe | models-family |

## 5. maya-qwen4moe today

What `src/qwen4moe` has now, found with the same patterns (a `done` row's names are looked up the same way).

- Flags (91): `--ablate`, `--ablate-default`, `--ablate-layer`, `--ablate-scale`, `--backend`, `--backends`, `--bench-lane`, `--cal-file`, `--check-file`, `--chunks`, `--control-vector`, `--control-vector-layer-range`, `--control-vector-scaled`, `--cpu-threads`, `--ctx`, `--cvec-dir`, `--cvec-mode`, `--dflash`, `--dflash-tree`, `--draft`, `--draft-ids`, `--draft-model`, `--drafting`, `--dump-image`, `--dump-logits`, `--encode-image`, `--eos`, `--expert-cache`, `--gguf`, `--gpus`, `--greedy`, `--headers-only`, `--help`, `--ids`, `--ignore-cal`, `--info`, `--k`, `--kld`, `--kld-save`, `--kld-tokens`, `--kld-topk`, `--kv`, `--kv-capabilities`, `--kv-host-dma`, `--kv-host-register`, `--kv-kvarn-iters`, `--kv-prefetch`, `--kv-resident`, `--kv-streaming`, `--kv-tail`, `--kv-tail-tokens`, `--layer-split`, `--licence`, `--license`, `--manifest`, `--max-context`, `--min-p`, `--mmproj`, `--model`, `--mtp`, `--n-predict`, `--no-stop`, `--parallel`, `--parts`, `--parts-check`, `--ple`, `--ppl`, `--prefill`, `--prefill-chunk`, `--print-text`, `--profile`, `--prompt-cache`, `--prompt-ids`, `--recalibrate`, `--repeatable`, `--reserve-gb`, `--sampler-test`, `--seed`, `--serve`, `--shard`, `--size`, `--spec`, `--spec-min-p`, `--temperature`, `--template`, `--tokens`, `--top-k`, `--top-p`, `--v`, `--version`, `--vram-reserve-mib`
- INFO / STAT keys (45): `ablate`, `ablate_default`, `arch`, `backend`, `context`, `cpu_threads`, `cvec`, `disk_gb`, `draft_acc`, `draft_ms`, `draft_off`, `draft_rounds`, `engine`, `engine_kind`, `eos`, `expert_slots`, `experts`, `gpus`, `image_end`, `image_start`, `image_token`, `kv`, `kv_cap`, `logit_bias`, `logprobs`, `lookup`, `ms_tok`, `mtp`, `path`, `ram_gb`, `ram_slots`, `spec`, `spec_min_p`, `starts`, `think_soft`, `tok_s`, `verify_ms`, `vision`, `vision_max_pixels`, `vision_merge`, `vision_min_pixels`, `vision_patch`, `vram_gb`, `vram_slots`, `watchdog_s`
- GEN keys (38): `ablate`, `backend`, `cold`, `cvec`, `engine`, `host`, `logit_bias`, `logprobs`, `lookup_trust`, `marks`, `min_p`, `model`, `penalty_freq`, `penalty_last_n`, `penalty_present`, `penalty_repeat`, `seed`, `shared`, `spec`, `spec_adapt`, `spec_cum`, `spec_min_p`, `spec_mtp`, `spec_n_min`, `starts`, `stop_ids`, `suffix_draft`, `tail`, `temperature`, `think_budget`, `think_dig`, `think_end`, `think_end_also`, `think_soft`, `think_stop`, `think_weak`, `top_k`, `top_p`

## 6. Plan section 3A against the rows

75 rows that are not n/a hold another engine's flag, INFO / STAT key or GEN key; section 3A writes one of a row's names (or maya-qwen4moe's) in backticks for 48 of them.

Rows section 3A has in words only - the status names the 3A item, and 3A writes none of the row's names (the other engines' names in brackets):

- `calibration` (`--cal-file`, `--calibrate-decode`, `--calibrate-prefill`, `--recalibrate`): planned: 3A (Calibration: tools/calibrate_qwen4moe.py, without a restart) and 3B (maya.py: calibration reset, --calibrate and --speed-calibration); --cal-file holds today only the --drafting auto record (each choice measured on --draft-ids requests, PROTOCOL.md 8); nothing else is measured
- `cpu-lane` (`--no-host-worker`, `--no-pool`, `--pool-workers`, `--threads`, `cpu`, `cpu_n`, `lane`, `pool_workers`): partial: the engine's own CPU compute lane is built (AVX2 / AVX-512 / portable under src/qwen4moe/cpu/, docs/qwen4moe/CPU_LANE.md) and every lane gives the generic lane's bits and q4_ref's, per weight type, for vec_dot, matvec, matmul and the MoE FFN (tests/qwen4moe/test_cpu_lane.cpp, ctest's q4_test_cpu_lane_<type> and its --override runs); experts the GPUs do not hold, computed by the CPU while the GPU runs the rest, and its timings are GPU backend (G12), 3A
- `cuda-graphs` (`--graphs-check`, `--no-graph`, `graphs`, `launches`): planned: GPU backend (G12), 3A (CUDA graphs for decode)
- `direct-io` (`--direct`, `--no-direct`): planned: GPU backend (G12), 3A (direct I/O)
- `draft-stats` (`draft_acc`, `draft_ms`, `draft_off`, `draft_rounds`, `drafts`, `verify_ms`): partial: per request the DONE's drafts kept / offered and a DP line (ds_* MTP, lk_* lookup, pos=), and STAT draft_rounds, draft_ms, verify_ms with drafting on (test_draft.cpp, the harness's row f); with --parallel above 1 (DP <rid>): 3A (Drafting with --parallel above 1)
- `expert-hot-cache` (`--adapt-every`, `--adapt-swaps`, `--no-promo`, `--no-promote`, `--promote-lag`): planned: GPU backend (G12), 3A (a hot cache)
- `expert-skip` (`skip_on`, `skipped`): planned: GPU backend (G12), 3A (GEN keys: the per-request tuning keys miss_skip_w, miss_skip_from)
- `expert-split-gpus` (`--expert-cache-device1`, `--expert-cache-device2`, `--expert-cache-device3`, `--expert-cache-remote-placement`, `gpus`): planned: GPU backend (G12), 3A (Multi-GPU: experts split across GPUs, as maya-ik2 does with --gpus N)
- `expert-tier-stats` (`ahead_hit`, `ahead_pf`, `disk`, `disk_gb`, `disk_mb`, `promo`, `ram`, `ram_fetch`, ... (16 in all)): partial: DONE's fields 9 and 10 carry the expert-cache hits and lookups and are tested (tests/qwen4moe/test_serve.cpp); STAT's vram_hit, ram_fetch, disk, promo, vram_used and ram_used come with the expert tiers: GPU backend (G12), 3A
- `gpu-auto-sort` (`--auto-sort-gpus`, `--no-auto-sort-gpus`): planned: GPU backend (G12), 3A (Multi-GPU: GPU auto-sort)
- `helper-gpu` (`helper`, `helper_allocated_bytes`, `helper_dead`, `helper_fb`, `helper_gpu`, `helper_held`, `helper_ms`, `helper_slots`): planned: GPU backend (G12), 3A (Mixed vendors: a helper GPU for the experts VRAM leaves over); D3 lets it follow the merge as "not yet" in docs/QWEN4.md
- `kv-streaming` (`--kv-resident`, `--kv-streaming`, `kv_host_gb`, `kv_resident`, `kv_streaming`): planned: GPU backend (G12), 3A (KV streaming for long context); --kv-streaming and --kv-resident are accepted and ignored on the CPU path (q4_main.cpp)
- `mixed-vendors` (`--mixed-plan`): planned: GPU backend (G12), 3A (Mixed vendors, AMD + NVIDIA, Linux only) and 3B (serve/mixed_gpus.py, mixed_builds); maya.py already names qwen4moe in mixed_family and refuses a mixed build while its two-GPU run is not in
- `ple-table` (`--ple-gguf`, `--ple-inflight`, `--ple-io`, `--ple-row-cache`, `eg_cache_cap`, `eg_cache_row_bytes`, `eg_cache_rows`, `eg_lookup_hits`, ... (18 in all)): partial: the PLE (n-gram) table is read from the model's file set - the mapped GGUF, its own file found beside the model or one of its parts - and gives the same logits bit for bit (src/qwen4moe/q4_model.cpp, tests/qwen4moe/test_files.cpp find / good); a lazy row cache with read-ahead over the SSD (--ple-io, --ple-row-cache, --ple-inflight) is GPU backend (G12), 3A

Rows section 3A lacks - the status names no 3A item (built in Step 5, planned elsewhere, or open):

- `encode-image`: A picture encoded alone, for its check (--encode-image, --dump-image, --size, ling --vision-dump-emb), and pictures given to a run on the command line (--images) (partial: a picture is encoded and its tensors dumped through the tower's own API (q4_vision.h vision_tower and vision_dump_fn; tests/qwen4moe/test_vision.cpp) and mmi1 picture files are read (vision_read_mmi1); the command-line switches --encode-image, --dump-image, --size and --images are 4.9)
- `experts-info`: The expert tiers on INFO: experts, expert_slots (the GPUs'), ram_slots (done)
- `experts-top-n`: Fewer routed experts than the model's (ds4 --experts N: the router's top N, lossy; mm3's debugging MM3_TOPK) (open: a lossy speed switch of maya-ds4 (a debugging one in maya-mm3); the plan does not say whether maya-qwen4moe offers one)
- `identity`: Who the engine is on its INFO lines: engine (its version), engine_kind, arch (done)
- `ik2-path-info`: ik2's INFO path= key (open: ik2 sends INFO path=; neither the plan nor PROTOCOL.md section 2 names it. The owner decides whether maya-qwen4moe sends one)
- `kv-usage`: The KV cache's size and use per request on STAT / DONE (kv_gb, kv_cap, kv_used) (partial: STAT kv_used and kv_cap are sent, INFO kv_cap too, and tested (tests/qwen4moe/test_serve.cpp test_watchdog); the server's kv_gb and kv_ctx come from the GPU VRAM log line (PROTOCOL.md 9.3): GPU backend (G12))
- `max-context`: The positions one conversation holds (--max-context, also --ctx); INFO context / ctx (done)
- `model-file`: The model read in place from its GGUF (a split model from its first part) (done)
- `prefill-gemm`: The prompt's GEMM backend and its tuning (mm3 --prefill-gemm blas\|hipblaslt\|auto, --prefill-tune; ling --prefill-block) (planned: GPU backend (G12), 4.1 (our own quantised GEMM / GEMM kernels for the prompt) and 3B (HIP with hipBLASLt, optional))
- `serve-protocol`: The server's stdio protocol (--serve): INFO, READY, GEN, PP, T, STAT, DONE, ERR, STOP, PAUSE, WRAP and QUIT (done)
- `speed-stat`: Decode speed on STAT lines (tok_s, ms_tok) (done)
- `version-help`: --version and --help (done)
- `watchdog`: A watchdog: a stalled step ends the request instead of hanging (INFO watchdog_s) (done)

Flags section 3A writes that no engine's parser has and no row provides or covers:

- `--bench`: a flag of `maya.py`; no row's text names it
- `--calibrate`: a flag of `maya.py`; named in the text of `calibration`
- `--speed-calibration`: a flag of `maya.py`; named in the text of `calibration`

Items of section 3A that no row cites - neither a backticked name nor the item's label appears in a row (the other direction from the lists above; such an item is planned in 3A, not in this map):

- NVIDIA CUDA sm70+: Linux · Windows (not WSL2, which Maya does not support for NVIDIA). Pascal (sm...
- CPU: AVX2 / AVX-512 expert lane, with a portable fallback for x86 without AVX2, aarch64 (DGX Spar...
- Windows on all three backends: the OS layer and the HIP-on-Windows rules of 2.5, and the Windows...
- fit planner `tools/qwen4moe_fit.py`
- PLE table read lazily from the SSD/mmap with a row cache (it is large; possibly FP8 with a scalar...
- Keep the `t_layer_inp` tap and a drafter interface, so a drafter can be added when one is published.
- KV formats FP16 / Q8 / FP8 / Q4, with rotation where it helps; separate K and V formats (`--kv k8...
- Context up to the model's maximum
- kept conversations / slot keep
- One per-sequence state record, used by MTP rollback, restore points, prefix reuse, kept conversat...
- Conversation checkpoints of that state, kept with the KV:
- Kept conversations on disk: written at QUIT, model-keyed, size-capped, validated on load, with pi...
- PAUSE / resume
- context reload, all through the state record
- One loader, `load_tokenizer(dir)`, in that module. It returns the new tokenizer when tokenizer.js...
