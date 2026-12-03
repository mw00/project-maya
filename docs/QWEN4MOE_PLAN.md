# qwen4moe: a new engine for Qwen4, written from scratch (plan)

Status: **approved on 2026-12-03 and in progress on this PR.** The decisions are in section 6, the test machines in section 8.

## 0. Ground rules

1. **Written from scratch, no legacy code.** `maya-qwen4moe` (`src/qwen4moe/`) holds no code copied or adapted
   from Maya's existing engine code: the shared libraries, kernels and tools, and the Qwen3.8 engine (section 4).
   It does not link or include any of it. Its file headers credit only Project Maya and, where the architecture is
   described, the llama.cpp PR (MIT), which is used as the specification, not as copied code.
2. **No `qwen4next`.** The engine does not touch or link the `maya` binary's qwen4exp path (`src/program/generate.cpp`,
   `src/core/*`), which will be deprecated. Nothing in the repo is literally named `qwen4next`; that path is the only
   thing that runs this architecture today.
3. **The specification is llama.cpp PR #33626, commit `c1ba741d`** ("add qwen4"): `src/models/qwen4exp.cpp`,
   `conversion/qwen4exp.py`, `src/llama-vocab.cpp` (`qwen4` pre-tokenizer), `common/parsers/qwen3-coder.cpp`,
   `models/templates/Qwen4-35B-A3B.jinja`, `tests/test-chat.cpp`.
4. **Day-one feature parity** with the union of what Maya's other engines do (section 3).
5. **No model until tomorrow.** Correctness is proved before then against llama.cpp built at `c1ba741d`, running
   small GGUFs with random weights that we generate in every shape Qwen4 can take (section 5). When the real
   model arrives, step 8 runs on it.

## 1. What Qwen4 is (from the PR)

In llama.cpp, Qwen4 is not a new architecture. It runs through **`qwen4exp`**, the architecture of
Qwen3.8-Flash-Next, with these differences:

| | Qwen3.8 (qwen4exp) | Qwen4 (PR #33626) |
| --- | --- | --- |
| HF class | Qwen4ExpFor* | Qwen4MoeFor* (in scope); Qwen4For* (dense, out of scope) |
| GGUF `general.architecture` | `qwen4exp` | `qwen4exp` (same) |
| Layers | 48 | 40 (`35B_A3B`); others read from the file |
| FFN | MoE + shared expert | MoE + shared expert (the PR also adds a dense SwiGLU variant; **out of scope**, see section 6) |
| PLE n-gram embeddings | always | **optional** (`ple_layer_ids` may be empty: no PLE keys or tensors) |
| QSA compress ratio | on `full_attention` layers | on every layer that is not `linear_attention` (other layer types are possible) |
| Tokenizer | `qwen35` pre-tokenizer | **`qwen4`**: the qwen35 regex + `ignore_merges` (tiktoken-style); `tokenizer-compat/` dir |
| Chat template | `<think>\n…\n</think>\n\n` | compact `<think>…</think>` with no separators; `<think></think>` when off |
| Tool results | `<|im_start|>user\n<tool_response>` | `<|im_start|>tool\n` |
| Reasoning effort | low / medium / xhigh | `off`, `low`, `high` (default), `xhigh`; system line "Reasoning effort is set to X." |
| Tool calls | Qwen3-Coder XML | Qwen3-Coder XML (same) |

The building blocks the engine has to implement, all read from GGUF metadata (nothing hard-coded):

- **Hyper-connections (HC):** `hc` parallel residual streams with low-rank down/up, a grouped RMSNorm and
  `2·sigmoid` scatter (`hc_attn_*`, `hc_ffn_*`, `hc_head_*`). The final mixer is the output norm.
- **Gated DeltaNet linear attention:** conv1d + SiLU, l2-norm, beta/alpha, delta-rule state,
  gated RMSNorm with a **sigmoid** output gate. Merged `attn_qkv_gate` and `ssm_beta_alpha` weights, or the
  separate ones.
- **QSA full attention:** q+gate interleaved per head, q/k norm, IMRoPE (sections from the file), GQA. The
  lightning-style indexer scores pooled keys (mean of `compress_ratio` raw keys, normed and rotated), picks the
  top `top_k / ratio` blocks plus the incomplete tail, and runs dense attention only over the cells it keeps.
- **PLE (optional):** a host-side 64-bit n-gram hash into a large shared table (lazy, possibly FP8 with a
  scale), a per-stream key/query norm, a signed-sqrt sigmoid gate, and a depthwise causal conv dilated by the
  n-gram size whose history lives in the recurrent state. The window resets at EOS, and pictures hash as the
  image token.
- **FFN:** softmax router over `n_expert`, top `n_expert_used`, renormalised; a shared expert with a scalar
  sigmoid gate.
- **MTP head:** `nextn_predict_layers` extra QSA blocks: `eh_proj([enorm(e); hnorm(h)])` for each HC stream.
- **Vision:** a Qwen3-VL ViT tower (mmproj), with MRoPE positions for the picture tokens.

## 2. Plan, step by step

Each step ends with tests that pass before the next one starts. One PR (**Qwen4 Support**); each step is one or
more commits on it.

### Step 1: Specification and oracles (no GPU)
- [x] 1.1 Vendor the PR's reference files under `ref/llama.cpp-qwen4/` (MIT, with the commit pinned).
- [ ] 1.2 `tools/qwen4/make_tiny_gguf.py`: write random-weight `qwen4exp` GGUFs with Qwen4 metadata (written from scratch with
      the `gguf` Python package) in these shapes: MoE+PLE+MTP, MoE without PLE, MoE+MTP, HC 2/4, odd
      layer patterns, ratio 4/8, F32/BF16/Q8_0/Q4_K/IQ4_XS, plus one dense file that must be refused.
- [ ] 1.3 Build llama.cpp at `c1ba741d` (CPU) in CI and dump per-layer activations and final logits for fixed
      prompts, including prompts longer than `top_k` so QSA selects blocks, prompts with EOS mid-sequence, and chunked prefill vs
      one-shot. These are `tests/qwen4moe/oracle_*.bin`.
- [ ] 1.4 `tools/check_qwen4moe_clean.py` (the provenance guard in section 4), run in CI
- [ ] 1.5 Chat oracles: render `Qwen4-35B-A3B.jinja` for every case in the PR's `test-chat.cpp`, stored as
      golden JSON.

### Step 2: Loader and geometry
- [x] 2.1 `src/qwen4moe/q4_gguf.*`: a new GGUF reader (mmap, every key and tensor, all quant type ids).
- [x] 2.2 `q4_model.*`: every hparam from the file, with the same validity checks as the PR (compress ratio
      shared and >1 and divides top_k, PLE only on linear layers, hc > 1, array lengths) and clear errors.
- [ ] 2.3 Detection: `qwen4exp` + (`tokenizer.ggml.pre == "qwen4"` or the layer count ≠ 48) → qwen4moe; Qwen3.8 stays
      on its engine; `expert_count == 0` (dense) is refused with a clear error. A unit test covers all three.

### Step 3: CPU reference engine (the correctness baseline)
- [ ] 3.1 A scalar FP32 forward pass of every block in section 1, plus MTP, written from the PR's maths.
- [ ] 3.2 Matches the Step 1 oracles (logits rel. err ≤ 1e-4 in FP32; top-1 identical on every test prompt).
- [ ] 3.3 It is also the lane-parity reference for repeatable greedy (`-ffp-contract=off`).

### Step 4: GPU kernels (CUDA, HIP and SYCL, all three from day one)
- [ ] 4.1 Quantised GEMV/GEMM for the GGUF types we ship (Q4_K, Q5_K, Q6_K, Q8_0, IQ2–IQ4, BF16, F16), with our own
      block decoders
- [ ] 4.2 GDN: conv+preprocess, delta step for decode, a chunked scan for prefill, gated norm (sigmoid)
- [ ] 4.3 QSA: indexer projection, k-pool, block scores, top-k, sparse attention for decode (split-K) and prefill
      (tensor cores), with FP16/Q8/FP8 KV
- [ ] 4.4 HC mix/combine, IMRoPE, RMSNorm variants, PLE gather/gate/conv, router softmax top-k, MoE grouped
      expert kernels, shared expert
- [ ] 4.5 The sampler: temperature, top_p, top_k, min_p, penalties, seed, logit_bias, logprobs
- [ ] 4.6 A parity test for each kernel against the Step 3 CPU reference, run on each backend
- [ ] 4.7 SYCL (Intel Arc / Xe) versions of 4.1–4.5 with our own compat layer (not `include/maya/sycl_compat`)
- [ ] 4.8 Hardware validation on jupiter, sun and uranus (section 8). Until then every kernel is compile-checked here for
      each architecture (`tools/qwen4/gpu_compile_check.sh`).

### Step 5: The engine process and the serve protocol
- [ ] 5.1 `maya-qwen4moe --serve` speaks the server's stdio protocol, written fresh: `READY`, `INFO`, `PP`, `T`,
      `STAT`, `DONE` (10 fields), `ERR`, `LP`; GEN/GENI with every key, `STOP`, `PAUSE`, `WRAP`, `VLEND`,
      `QUIT`. It passes `serve/test_engine_contract.py` and a new `test_qwen4moe_contract.py`
- [ ] 5.2 Flag names follow the agreed set: `--serve --max-context --kv --drafting auto|off --gpus --cpu-threads
      --prefill-chunk --reserve-gb --profile --cal-file`

### Step 6: Every optimisation and feature (section 3), each with a test or a bench line

### Step 7: Maya integration (section 3, part B: the 32 places an engine is wired in)

### Step 8: When the model arrives
- [ ] 8.1 Pin the download (revision, sha256, licence), write `tools/qwen4/download.json` and add a `LICENSE.qwen4`
      if the licence needs it.
- [ ] 8.2 Check the first 64 tokens greedy against llama.cpp `c1ba741d` on the real file. Golden capture.
- [ ] 8.3 `--bench` on our cards; calibrate drafting, fit and contexts; fill in the docs' numbers.

## 3. Feature checklist (day-one parity)

### A. Engine features (the union of maya, ds4, mm3, hy4, ik2, ling)

Platforms
- [ ] NVIDIA CUDA sm70+: Linux · Windows
- [ ] AMD HIP (RDNA3/3.5/4, gfx9 where others run): Linux · Windows
- [ ] Intel SYCL (Arc / Xe): Linux · Windows
- Apple Metal: out of scope
- [ ] CPU: AVX2 / AVX-512 expert lane

Memory and placement
- [ ] Experts in three tiers, VRAM / RAM / SSD, with a hot cache and an expert profile / hot seed
- [ ] CPU expert lane (our own threads, not hy4_lane)
- [ ] Multi-GPU: layer split, expert parallel (`--gpus`, `--ep`), tensor parallel, mixed AMD+NV
- [ ] NUMA placement · [ ] watchdog · [ ] late VRAM reserve (`--reserve-gb`) · [ ] fit planner `tools/qwen4moe_fit.py`
- [ ] PLE table read lazily from the SSD/mmap with a row cache (it is large)

Speed
- [ ] CUDA graphs for decode · [ ] chunked prefill (`--prefill-chunk`) with PP progress lines
- [ ] MTP speculative decoding (the model's own head) · [ ] prompt-lookup / suffix n-gram drafting
- [ ] `--drafting auto`, measured once per PC and remembered (cal-file)
- [ ] DFlash-style batched verify · [ ] DSpark-style drafting (where it measures faster)
- [ ] `--parallel` (several requests at once)

KV and context
- [ ] KV formats FP16 / Q8 / FP8 / Q4, with rotation where it helps · [ ] KV streaming for long context
- [ ] Context up to the model's maximum · [ ] prefix reuse (DONE `reused`) · [ ] kept conversations / slot keep
- [ ] Restore points (the recurrent state is snapshotted with the KV) · [ ] PAUSE / resume · [ ] context reload

Answers and control
- [ ] Repeatable greedy across requests and starts (lane parity, `--repeatable`)
- [ ] Thinking budget: think_budget / think_end / think_soft
- [ ] Sampling: temperature, top_p, top_k, min_p, repeat/freq/presence penalties, seed, logit_bias
- [ ] logprobs (LP lines) · [ ] refusal ablation (`--ablate`) · [ ] control vectors (cvec)
- [ ] Vision: our own Qwen3-VL tower in the engine plus `serve/qwen4moe_vision.py` (pictures, MRoPE positions,
      the PLE image-token hash)

Server side (shared, but needs a Qwen4 branch)
- [ ] `qwen4` tokenizer mode (qwen35 regex + ignore_merges, `tokenizer-compat/` fallback), new code
- [ ] Template branch: compact thinking, `<|im_start|>tool`, effort `off/low/high/xhigh` (default high),
      `preserve_thinking`, developer→system
- [ ] Output parser: `<think>…</think>` with no separators and Qwen3-Coder XML tool calls, including parallel calls and JSON-schema output
- [ ] `reasoning_effort: "off"` accepted like `"none"`
- [ ] OpenAI, Anthropic, Responses and Maya model APIs, with streaming, tool calls, stop and the loop guard

### B. Maya integration (from the checklist of existing engines)
- [ ] CMake target `maya-qwen4moe` in `cmake/qwen4moe.cmake` (CUDA, HIP + hipBLASLt, SYCL; Windows and Linux; tests)
- [ ] docker (Dockerfile, build.sh)
- [ ] maya.py: EXE, backends, `exe_for_target`, `ENGINE_TARGETS`, refresh, `ENGINE_PROCESSES`, bench exe, families,
      `choose_family`, dispatch, `check_pc`, parallel, constants, `set_up_qwen4moe`, `write_config_qwen4moe`,
      calibration reset, bench chat/name/config/REPORT_LINES, `--qwen4moe-quant`, `--model` ids, `--drafting`
- [ ] tools/maya_quants.py: FAMILIES/MODEL/SHOWN, MODEL_DEFAULTS (with the source), QUANTS, resolve, family_of,
      config_key, thinking budget
- [ ] tools/qwen4/: download.json, chat_template.jinja, pack/convert scripts; tools/qwen4moe_fit.py; data expert profile
- [ ] tools/ci/t1.py, tools/maya_changed.py, maya_golden.py, maya_nightly.py, setup_dash.py, setup_bridge.py, maya_bench.py
- [ ] serve/frontend.py (detection, render, effort, levels, parser); serve/server.py (args, child_env, speculation,
      restore points, vision, thinking, ctx, token counts, gguf); serve/models.py; serve/model_pull.py
- [ ] serve/web: models.js, settings.js, monitor.js, server.js, lib.js (+ logo), state.js, turbo.js
- [ ] Tests: serve/test_qwen4moe_{frontend,vision,contract,shared,think_budget}.py and fixture updates;
      tools/test_setup_qwen4moe.py, test_qwen4moe_fit.py, test_tokenizer_qwen4.py and list updates;
      tests/qwen4moe_unit_test.cpp (CPU, in CI) and qwen4moe_kernels_test.cu
- [ ] Docs: docs/QWEN4.md, MODELS.md, SETTINGS.md (QWEN4MOE_* rows), MEMORY.md, AMD_MAYA.md, SETUP.md, WINDOWS.md,
      DOCKER.md, RELEASE-CHECKS.md row; README.md + ja / zh-CN / pt-BR (table, intro, badge, speed, credits);
      CHANGELOG.md; licence file if needed

## 4. Clean-room rules: what qwen4moe may use

Maya's existing Qwen-shaped code is legacy code, and qwen4moe reuses none of it. That covers the qwen4exp kernels
(QSA, GDN, HC, PLE/n-gram, router, M-RoPE), the GGUF reader, the CPU expert pool, the drafters, the pack tools and
the tokenizer. The table says what is off-limits and what replaces it.

| Component | qwen4moe |
| --- | --- |
| Maya's libraries `maya_kernels`, `maya_core`, `maya_engine`, `maya_prefill`, `maya_spec`, `maya_kernels_cpu`, `maya_mmq`, `maya_artifact`, `maya_plan` | **not linked**: our own GGUF reader, kernels, CPU lane, drafters, sampler and planner |
| `include/maya/**` | **not included**: `include/` is not on the target's include path |
| `include/maya/hip_compat` (force-included by `maya_hip_runtime`) | **not used**: the HIP build links plain `hip::host` with our own `src/qwen4moe/q4_hip.h` |
| `include/maya/sycl_compat` | **not used**: our own SYCL layer |
| The server's existing tokenizer module | **new** `serve/qwen4_tokenizer.py`, written fresh from the tokenizer spec and checked against llama.cpp `c1ba741d` |
| The existing vision helper (`maya-vision`) | **not used**: our own Qwen3-VL tower inside the engine |
| The existing pack tools (`iq_pack.py`, `mtp_pack.py`, `gguf_writer.py`, `gguf_reader.py`, the pack builder) | **not used**: the engine reads upstream GGUFs directly, MTP included |
| The engine stdio protocol (`serve/server.py`) | **reimplemented** from the protocol description; no code taken |
| `third_party/ggml` (MIT, the ggml authors) | allowed for its public quant-block layout headers only, if we need them |
| `CMakeLists.txt` | the target lives in its own `cmake/qwen4moe.cmake`; CMakeLists.txt gets one `include()` line |

**What stays shared:** wiring the engine into Maya means editing Maya's own launcher and server files (`maya.py`,
`serve/server.py`, `serve/frontend.py`, `serve/models.py`, `serve/web/*`, `tools/maya_quants.py`). Those edits only
wire the engine in. The engine binary and its own tree (`src/qwen4moe/`, `cmake/qwen4moe.cmake`, `tests/qwen4moe/`,
`tools/qwen4/`, `serve/qwen4_tokenizer.py`, `serve/qwen4moe_vision.py`) contain no legacy code.

A CI guard, `tools/check_qwen4moe_clean.py`, fails the build if any of these is true:
- a qwen4moe file includes `maya/…`;
- the target links a `maya_*` library or `maya_hip_runtime`;
- a qwen4moe file shares a block of 8 or more lines with the legacy tree (a copy check).

## 5. How it is tested without the model

| Layer | Oracle | Bar |
| --- | --- | --- |
| Template / parser / tokenizer | the PR's test-chat cases, rendered with Jinja; llama.cpp tokenizer at c1ba741d | byte-identical |
| CPU reference | llama.cpp c1ba741d on tiny random GGUFs | logits rel. err ≤ 1e-4, top-1 equal |
| GPU kernels | the CPU reference | per-kernel tolerance per dtype |
| Engine end-to-end | llama.cpp greedy on tiny GGUFs | identical greedy tokens for 256 steps |
| Chunked = one-shot, MTP on = off, restore = fresh | itself | identical greedy tokens |
| Server | contract tests, golden JSON | pass |

## 6. Decisions (answered 2026-12-03)

1. **Clean-room scope:** the engine and its own files hold no legacy code. Maya's launcher and server files are
   edited only where the engine has to be wired in.
2. **Day-one platforms:** NVIDIA, AMD and Intel, each on **Windows and Linux** (CUDA, HIP, SYCL). Apple Metal is not in
   scope.
3. **MoE only.** The dense Qwen4 (`Qwen4ForCausalLM`, `expert_count == 0`) is not supported; the engine refuses such a
   file with a one-line error.
4. **"qwen4next"** is the legacy engine that runs Qwen3.8-Flash-Next today (the `maya` binary's qwen4exp path,
   `src/program/generate.cpp` + `src/core`). qwen4moe does not touch it, link it or copy from it.

## 7. Risks

- **Size.** The other engines are 13k to 56k lines each. Parity with all of them is weeks of work, not a day. Steps 1 to 5 plus
  the server pieces are what lets the model run tomorrow; step 6 follows feature by feature.
- **Three GPU backends × two OSes on day one.** The workspace where the code is written has no GPU, so kernels are proved
  there against the CPU reference, and each backend has to be built and run on real NVIDIA, AMD and Intel cards (Windows and Linux)
  before merge. CI compiles what it can.
- **Speed tuning needs the real model.** Kernel speed can be measured on tiny GGUFs only roughly; the numbers come in step 8.
- **The download format is unknown** (official GGUF? unsloth? FP8 PLE table?). Step 8.1 adapts.
- **Hardware coverage.** The test machines cover NVIDIA Volta on Linux, one AMD APU on Linux and one Intel Arc card on Windows and
  WSL2 (section 8). Everything else is compile-checked only and is marked untested until someone runs it.

## 8. Test machines and hardware validation

The workspace that writes the code has no GPU and no route to the local network. Every GPU run therefore happens on the
owner's PCs, which are reached over SSH from venus. On the night of 3 Dec they run the v1.1.94 release checks: sun until about
23:45 UTC, jupiter until about 01:30 and uranus until about 01:45 on 4 Dec. **Nothing touches them until the owner says they are
free.** Until then the GPU code is compile-checked here for every architecture: CUDA with the PyPI `nvcc`, HIP with Ubuntu's
`hipcc`, and SYCL with the toolchain in `tools/qwen4/sycl_toolchain.sh`.

| Machine | Hardware | OS | Covers |
| --- | --- | --- | --- |
| jupiter (.85) | 3× Tesla V100-PCIE-32GB (sm_70, PCIe Gen3, no NVLink); 2× Xeon Gold 6138 (AVX-512), 183 GB RAM | Ubuntu 26.04 | NVIDIA on Linux: 1, 2 and 3 GPUs |
| sun (.76) | Radeon 8065S iGPU (gfx1151, RDNA 3.5), 192 GB unified LPDDR5X (Ryzen AI Max+ PRO 495) | Linux, ROCm 7.14 | AMD on Linux, one GPU |
| uranus (.55 as given; the release scripts use .77, to be confirmed) | Intel Arc B580 12 GB (Xe2); i5-12600T, 64 GB RAM | Windows 11 + WSL2 (Ubuntu) | Intel on Windows (icx) and WSL2 (icpx) |
| venus | the owner's PC | Windows 11 | **nothing heavy**: only ssh, scp and git archive |

**Not covered by any machine.** These are compile-checked only and listed as untested in the release notes:
- NVIDIA newer than Volta (sm_75 to sm_120), and NVIDIA on Windows. Uranus gains an RTX 3050 (sm_86, Windows) once the owner puts it
  back.
- AMD discrete cards (gfx1030, gfx1100, gfx1201, gfx9 wave64), AMD multi-GPU and AMD on Windows. Sun ran Windows 11 with the HIP SDK
  until mid-November; booting it again needs the owner.
- Intel on native Linux and Intel multi-GPU.
- The AMD + NVIDIA mixed mode. It needs a V100 in a USB4 dock on sun, and whether that is still attached is unverified.

**Rules per machine** (from the owner's working rules):
- **jupiter:**
  - Hold the lane lock of each GPU used, and only while running. Select GPUs with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
    `CUDA_VISIBLE_DEVICES=0`, `0,1` or `0,1,2`.
  - **Never use GPU index 3**, a 2 GB Quadro P400.
  - Stop at once if a V100 reaches 80 °C.
  - Keep 40 to 60 GB of disk free. Build in our own folder and delete it afterwards.
  - Kill by PID only. No reboots. CUDA stays 12.x, which sm_70 needs.
- **sun:**
  - The owner's dashboard (port 8080) holds about 136 GB of the unified memory. Stop it only by PID and only when allowed, and
    always restart it.
  - Keep under 10 GB of our own files; about 26 GB is free.
  - One task at a time. The hardware is expensive, so run nothing risky.
- **uranus:**
  - Take the GPU lock on uranus before any GPU run.
  - Check the dashboard for clients before stopping it, and restore it afterwards.
  - Restore `.wslconfig` and run `wsl --shutdown` at the end.
  - The first start after a build compiles kernels for about 10 minutes.
  - It can drop offline.

**The validation run (step 4.8).** On each machine, from a `git archive` of the PR head copied into our own folder:
1. Build `maya-qwen4moe` and its tests with that machine's backend: CUDA sm_70 on jupiter, HIP gfx1151 on sun, and on uranus SYCL with
   icx on Windows and icpx in WSL2.
2. `ctest`: the CPU tests, then each GPU kernel's parity test against the CPU reference.
3. End to end on the tiny GGUFs:
   - 256 greedy tokens identical to the llama.cpp goldens, which are stored in the repo, so llama.cpp is not built on the PCs;
   - chunked prefill gives the same tokens as one-shot, MTP on the same as off, and a restored state the same as a fresh one.
4. `serve/test_qwen4moe_contract.py` against a tiny model on the GPU.
5. On jupiter only: steps 3 and 4 again on 2 and 3 GPUs (layer split).
6. When the model arrives: step 8 on every machine that can hold it.

**How the workspace reaches the PCs.** The owner shares a Remote Control folder on venus, used only for the light commands above.
Otherwise the owner runs the steps.
