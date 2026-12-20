# CLI Flags & Key Settings Reference

A complete reference for command-line flags and key environment variables across Project Maya's launcher (`./maya.sh` / `START-MAYA.bat` / `maya.py`), HTTP server (`serve/server.py`), and every Maya engine binary.

For the exhaustive list of low-level `MAYA_*` tuning variables and JSON config keys, see [docs/SETTINGS.md](SETTINGS.md). For first-time setup walkthroughs, see [docs/SETUP.md](SETUP.md).

## Contents

- [How Maya's CLI layers work](#how-mayas-cli-layers-work)
- [Cross-Engine Support Matrix](#cross-engine-support-matrix)
- [Launcher CLI Flags (`maya.sh` / `maya.py`)](#launcher-cli-flags-mayash--mayapy)
  - [Model & Setup](#model--setup)
  - [Context & KV Cache](#context--kv-cache)
  - [Memory, GPUs & Offloading](#memory-gpus--offloading)
  - [Server & Concurrency](#server--concurrency)
  - [Speed, Drafting & Calibration](#speed-drafting--calibration)
  - [Building & Packaging](#building--packaging)
  - [Benchmarking & Diagnostics](#benchmarking--diagnostics)
- [HTTP Server Flags (`serve/server.py`) & API Options](#http-server-flags-serveserverpy--api-options)
- [Engine-Specific Flags & Key Environment Variables](#engine-specific-flags--key-environment-variables)
  - [`maya-nemochonk` (Mistral 5 Nano)](#maya-nemochonk-mistral-5-nano)
  - [`maya-qwen4moe` (Qwen4-35B-A3B)](#maya-qwen4moe-qwen4-35b-a3b)
  - [`maya-ds4` (DeepSeek-V4.1-Flash)](#maya-ds4-deepseek-v41-flash)
  - [`maya-hy4` (Hy4-Flash)](#maya-hy4-hy4-flash)
  - [`maya-ik2` (Inkling 2 Mini & Small)](#maya-ik2-inkling-2-mini--small)
  - [`maya-ling` (Ling-3.2-air)](#maya-ling-ling-32-air)
  - [`maya-mm3` (MiniMax-M3.1-Flash)](#maya-mm3-minimax-m31-flash)
  - [`maya` (GLM-5.3-Flash & GLM-5.3)](#maya-glm-53-flash--glm-53)
  - [`maya-metal` & `maya-mm3-metal` (Apple Silicon, experimental)](#maya-metal--maya-mm3-metal-apple-silicon-experimental)
- [Known Current Limitations](#known-current-limitations)

---

## How Maya's CLI layers work

1. **Launcher (`./maya.sh` on Linux/macOS, `START-MAYA.bat` on Windows, both running `maya.py`):** Sets up models, compiles engines, writes `maya-<model>.json`, and launches the dashboard and API server.
   - **Setup flags** (such as `--model`, `--context`, `--kv`, `--ablation`, `--fast-drafting`) are saved into `maya-<model>.json`. When starting an already-installed config, setup flags are ignored unless you also pass `--setup`.
   - **Start flags** (such as `--port`, `--host`, `--api-key`, `--gpus`, `--config`) apply directly on start. A few runtime flags (`--parallel`, `--vram-reserve-mib`, `--drafting`, `--mmap-experts`, `--fast-prefill`, `--mixed-gpus`) also update the active config when passed on start.
2. **HTTP Server (`serve/server.py`):** Exposes the web dashboard, OpenAI-compatible `/v1/*` API, Anthropic-compatible `/v1/messages`, `/v1/responses`, and Maya's model API (`/api/*`). Normally started automatically by `maya.py`.
3. **Engine binaries (`maya`, `maya-ds4`, `maya-mm3`, `maya-hy4`, `maya-ik2`, `maya-ling`, `maya-qwen4moe`, `maya-nemochonk`, `maya-metal`):** Speak Maya's stdio protocol (`--serve`) or run one-shot generation, perplexity/KLD scoring, and diagnostics directly.

---

## Cross-Engine Support Matrix

| Feature / Flag | `maya` (GLM) | `maya-ds4` (DeepSeek) | `maya-mm3` (MiniMax) | `maya-hy4` (Hy4) | `maya-ik2` (Inkling 2) | `maya-ling` (Ling 3.2) | `maya-qwen4moe` (Qwen4) | `maya-nemochonk` (Mistral 5 Nano) | `maya-metal` (Apple Silicon) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--serve`** (server protocol) | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| **`--parallel N`** (concurrent requests) | 1–8 | 1–8 | 1–8 | No (1) | 1–8 (Mini only) | No (1) | Yes | Yes | No (1) |
| **`id_slot`** (API slot pinning, v1.2.31+) | No | No | No | No | No | No | No | Yes | No |
| **Context flag** | `--max-context` | `--max-context` | `--max-context` | `--max-context` | `--max-context` / `--ctx` | `--max-context` / `--ctx` | `--max-context` / `--ctx` | `--max-context` / `--ctx` | `--max-context` |
| **KV cache precision** | `--kv` (`fp16`, `int8`, `q4_0`, `k8v4`) | Env / auto | `--kv-cache` (`bf16`, `int8`, `fp8`, `fp4`, `K,V`) | `--kv` (`auto`, `f16`, `q8`) | Env (`IK2_KV_*`) | `--kv` (`fp16`, `q8`) | `--kv` (`f16`, `q8`) | `--kv` (`auto`, `f16`, `q8`, `f32`) | `--kv-f16`, `--kv-f32` |
| **KV streaming** (`--kv-streaming` / `--kv-resident`) | Yes | No | Yes | Yes (+ `--kv-spill`) | Yes | No | Ignored (compat) | Yes | No |
| **RAM cap / budget flag** | Env (`MAYA_GLM_RAM_GB`) | `--ssd-cache` / `--mmap-experts` | `--cache-gb` | `--pin-experts` / `--pin-engram` | `--cache-gb` | `--pin-ram-gib`, `--ram-cap-gib` | Env | `--ram-gb` | `--expert-gb` |
| **VRAM reserve flag** | `--vram-reserve-mib` | `--reserve-mib` | `--reserve-gb` | `--reserve-gb` | Env | `--reserve-gb` | `--reserve-gb` | `--reserve-gb` | `--expert-gb` |
| **Drafting** | MTP, DFlash2 (`--dflash`), suffix | DSpark (`--dspark`), suffix | DSpark (`--dspark`), suffix | MTP, DFly2 (`--drafting`), lookup | MTP / DSpark (`--draft`) | MTP (`--drafting`, `--spec-k`), lookup | MTP + lookup (`--drafting`) | MTP + lookup (`--drafting`) | MTP, DFlash2 (`--dflash`) |
| **`--repeatable`** (deterministic parity) | Env / seed | Yes (v1.2.31+) | Deterministic cuBLAS | No | No | Yes | Yes | Yes (v1.2.32+) | No |
| **Session parking (`*_SLOT_KEEP`)** | `MAYA_GLM_SLOT_KEEP` | `MAYA_DS4_SLOT_KEEP` | No | `MAYA_HY4_SLOT_KEEP` | No | `--restore-dir` | `MAYA_Q4_SLOT_KEEP` | `MAYA_NC_SLOT_KEEP` (CPU + GPU) | No |
| **Refusal ablation (`--ablate`)** | Yes | Yes | Yes | No | Yes | No | Yes | Yes | No |
| **Vision (images)** | `--vision` (5.3-Flash) | `--vision` | `--vision` | `--vision` | `--image-token` | `--mmproj` / `--vision` | `--mmproj` | `--mmproj` | No (text only) |
| **Backends** | CUDA, HIP, Intel (exp.) | CUDA, HIP, Intel (1214 exp.) | CUDA, HIP | CUDA, HIP, Intel (exp.) | CUDA, HIP, Intel | CUDA, HIP | CUDA, HIP, Intel, CPU | CUDA, HIP, Intel, CPU | Metal, CPU |

---

## Launcher CLI Flags (`maya.sh` / `maya.py`)

Run `./maya.sh <flags>` on Linux/macOS or `START-MAYA.bat <flags>` on Windows.

### Model & Setup

| Flag | Values / Type | Default | What it does |
| --- | --- | --- | --- |
| `--setup` | flag | off | Re-run setup instead of starting the currently installed model. Required to apply setup-time flags (`--context`, `--model`, `--kv`, `--ablation`, etc.) to an existing install. |
| `--model MODEL` | setup id | asked interactively | Select a model and quant directly (e.g. `glm-maya-s`, `deepseek-1214-maya-xs`, `minimax-maya-xs`, `hy4-flash-maya-xs`, `ling-3.2-air-maya-s`, `nemochonk-maya-l`, `qwen4-fitq-4.0bpw`, `inkling-2-mini`, `inkling-2-small`). See [docs/MODELS.md](MODELS.md) for all IDs. |
| `--backend BACKEND` | `cuda`, `hip`, `metal`, `intel`, `cpu` | auto-detected | Choose the compute backend. `metal` is experimental (Apple Silicon, text only). `intel` targets discrete Intel Arc GPUs (A/B-series, >=8 GB). `cpu` builds CPU-only for Qwen4 or Mistral 5 Nano. |
| `--config FILE` | path to JSON | most recently used | Start, benchmark (`--bench`), or report (`--report`) using a specific installed `maya-<model>.json` config. |
| `--models-dir DIR` | directory path | `../Maya-data/models` | Base directory where downloaded models are stored (one subfolder per model). Use a fast NVMe SSD. |
| `--model-dir DIR` | directory path | unset | Use existing local model files for DeepSeek, MiniMax, Hy4, Qwen-3.8, or EXL3 folders. Must be writable so the pack can be written inside it. |
| `--gguf-dir DIR\|FILE` | path | auto-scanned in `~/models*` | Use existing local GLM-5.3-Flash GGUF files (folder or first shard). Must be writable. |
| `--import-model FOLDER` | directory path | unset | Scan `FOLDER` (any filenames or subfolders) for Maya's published files by size and SHA-256, and move them into the models directory. |
| `--copy` | flag | off | Used with `--import-model`: copy files across drives instead of moving them, leaving originals intact. |
| `--download-model` | flag | off (prompts `y/N`) | Download model files automatically without asking for confirmation. |
| `--no-vision` | flag | off (vision enabled) | Text-only setup: skip downloading and building the image encoder (saves ~1.1 GB+ depending on model). |
| `--ablation MODE` | `on`, `off` | `on` (new config) | Setup flag for GLM, DeepSeek, MiniMax, and Inkling 2 Mini: `on` loads the refusal direction (each API request still opts in via `ablate`, off by default); `off` leaves it out completely. |
| `--yes` | flag | off | Accept all recommended interactive prompts automatically. Model downloads still require `--download-model`. |
| `--plain` | flag | off | Run setup in plain text (line-by-line prompts) instead of the full-screen TUI. |
| `--check` | flag | off | Check hardware, drivers, and toolchain on this machine, then exit without building or starting. |
| `--no-start` | flag | off | Complete setup (or calibration), then exit without starting the server/dashboard. |

#### Model-Specific Quant & Component Selectors

| Flag | Values | Model / Notes |
| --- | --- | --- |
| `--ds4-quant QUANT` | `maya-s`, `maya-m`, `maya-xs`, `exl3-2.25`, `1214-maya-xs`, `1214-maya-s`, `1214-maya-m`, `1214-gguf-q4`, `1214-gguf-q8`, `1214-exl3`, `1214-exl3-3.5` | DeepSeek-V4.1-Flash quant selection (equivalent to `--model deepseek-*`). Retired 1017 keys (`exl3`, `exl3-3.5`, etc.) still work when passed explicitly. |
| `--mm3-quant QUANT` | `maya-xs` (`gguf-xs`), `maya-s` (`gguf-s`), `exl3` | MiniMax-M3.1-Flash quant selection. |
| `--hy4-quant QUANT` | `maya-xs`, `maya-s`, `maya-m`, `maya-l`, `q4_k_m` | Hy4-Flash quant selection (`q4_k_m` is Tencent's AngelSlim GGUF). |
| `--qwen-quant QUANT` | `q5_k_m`, `ud-iq2_xs` | Qwen-3.8-Flash-Next quant selection. |
| `--qwen4moe-quant QUANT` | Any offered Qwen4 GGUF/FITQ quant name | Qwen4-35B-A3B quant selection (default: largest that fits GPU + context). |
| `--qwen4moe-engram TABLE` | `Q8_0`, `Q4_K_M`, ..., `own` | Qwen4 n-gram (PLE) table source; `own` uses the quant's own table shard. |
| `--qwen4moe-mtp CHOICE` | `q8`, `builtin` | Qwen4 MTP drafter: `q8` (2.0 GB Q8_0 file, default for GGUFs and all-VRAM FITQ) or `builtin` (embedded MTP block). |
| `--qwen4moe-vision CHOICE` | `BF16`, `F32`, `off`, etc. | Qwen4 vision projector (`mmproj`) precision or `off` for text-only. |
| `--nemochonk-quant QUANT` | `maya-s`, `maya-m`, `maya-l` | Mistral 5 Nano quant selection (`maya-l` lossless ~60 GB, `maya-m` IQ3_S ~46 GB, `maya-s` IQ2_M ~39 GB). |

### Context & KV Cache

| Flag | Values / Type | Default | What it does |
| --- | --- | --- | --- |
| `--context N` | integer (tokens) | `32768` (GLM, Mistral 5 Nano) / `65536` (DeepSeek, MiniMax, Hy4, Qwen-3.8) | Context window size in tokens. Setup flag: saved into `maya-<model>.json` (use `--setup --context N` to change an existing install). |
| `--kv FORMAT` | `auto`, `f16`, `q8` | `auto` | Mistral 5 Nano (`maya-nemochonk`) KV cache format: `auto` uses F16 up to 512K then switches in-place to Q8; `f16` or `q8` pins that precision. |
| `--qwen4moe-kv FORMAT` | `q8` (`int8`), `f16` | `q8` | Qwen4-35B-A3B KV cache format: `q8` (~half the VRAM of F16) or `f16`. |

### Memory, GPUs & Offloading

| Flag | Values / Type | Default | What it does |
| --- | --- | --- | --- |
| `--gpu ID` | integer | auto | Run on a single specific GPU (CUDA: `nvidia-smi` index; HIP: KFD topology order on Linux, `hipInfo` order on Windows). |
| `--gpus LIST` | comma-separated IDs (e.g. `0,1,2`) | auto | Split model layers across up to 16 GPUs. |
| `--vram-reserve-mib N` | integer (MiB, `>= 0`) | `700` (GLM), `600` (DeepSeek), `1024` (MiniMax), `715` (Hy4) | VRAM left free per GPU for the driver, desktop, and other apps. Saved into the config even when passed on start. Increase on Windows (e.g. `2048`) if the driver spills VRAM to system RAM. |
| `--mmap-experts MODE` | `auto`, `on`, `off` | `auto` | DeepSeek: `auto`/`on` reads non-VRAM experts in place from files via mmap; `off` copies them into RAM (with `DS4_REQUIRE_ALL_RAM=1` for all experts). Updates the config on start. |
| `--mixed-gpus MODE` | `on`, `off`, `helper`, `split`, or `LAYERS` | auto-measured on first start | Experimental (Linux, DeepSeek & GLM): combine an AMD GPU and an NVIDIA card. `on` uses both in the model's preferred layout; `split` or a layer count puts the first layers on the discrete card; `off` uses the AMD GPU alone. |
| `--force-fit` | flag | off | GLM-5.3-Flash: proceed with setup even when the fit check estimates the quant will not fit on a single NVIDIA card (warns instead of stopping). |

### Server & Concurrency

| Flag | Values / Type | Default | What it does |
| --- | --- | --- | --- |
| `--host ADDR` | IP / hostname | `127.0.0.1` | Bind address for the dashboard and API. Use `0.0.0.0` to allow LAN/remote access (always pair with `--api-key`). |
| `--port N` | integer | `8080` | TCP port for the web dashboard and API. |
| `--api-key KEY` | string | unset | Require `Authorization: Bearer <KEY>` or `x-api-key: <KEY>` on API endpoints and the dashboard. |
| `--parallel N` | `1`–`8` | `1` | Decode up to `N` concurrent requests together (GLM-5.3-Flash, DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, Inkling 2 Mini; also supported on `maya-qwen4moe` and `maya-nemochonk`). Each extra slot takes context VRAM from the expert cache. MiniMax disables KV streaming and DSpark when `N > 1`; Inkling 2 Mini disables drafting when `N > 1`. |
| `--env KEY=VALUE` | repeatable | none | Persist an engine environment variable into `maya-<model>.json` (e.g. `--env MAYA_GLM_RAM_HEADROOM_GB=4`). Can be passed multiple times. |

### Speed, Drafting & Calibration

| Flag | Values / Type | Default | What it does |
| --- | --- | --- | --- |
| `--draft TYPE` | `mtp`, `dflash2` | `mtp` | GLM drafter choice: `mtp` uses the model's built-in MTP block; `dflash2` downloads and uses the DFlash2 block drafter (NVIDIA RTX 30/A100+, Apple Silicon, or single AMD Ryzen AI Max APU). |
| `--drafting MODE` | `measure`, `on`, `off`, `mtp`, `dfly2` | `measure` (with `--yes`) / asked | Control speculative drafting. `measure` benchmarks on your hardware and keeps drafting only if faster; `on`/`off` forces it without measuring. On Hy4-Flash, `mtp`/`dfly2` selects a specific drafter; on Qwen4, `on`/`mtp` enables MTP. Updates config on start. |
| `--fast-drafting MODE` | `on`, `off` | `off` (asked where applicable) | Hy4-Flash setup flag for small GPUs: `on` switches KV cache to 8-bit so the DFly2 drafter fits alongside the requested context (faster decode, slight wording difference). |
| `--fast-prefill MODE` | `on`, `off` | `off` | DeepSeek: enable per-layer cone prefill skipping (`DS4_YOCO_CONE=1`) for faster long-prompt reading (answers can shift slightly). Updates config on start. |
| `--calibrate` | flag | off | Measure and save optimal CPU-lane settings (PCIe share, CPU threads; on DeepSeek also tensor-parallel groups), then start the model (add `--no-start` to tune only). |
| `--speed-calibration` | flag | off | Measure sustained decode speed with vs. without the drafter (DFlash2 or DSpark), keep the faster choice, then start the model. |
| `--no-speed-calibration` | flag | off | Alias for `--drafting on`: enable drafting without running the speed calibration. |
| `--ds4-calibrate-layout` | flag | off | With `--setup` on Linux AMD DeepSeek GGUF: benchmark single, split, and helper layouts and keep the fastest confirmed layout (`--gpu`/`--gpus` take priority). |

### Building & Packaging

| Flag | Values / Type | Default | What it does |
| --- | --- | --- | --- |
| `--nvcc PATH` | path to `nvcc` | newest compatible | Specify which CUDA `nvcc` compiler to use when building engines. |
| `--host-compiler PATH` | compiler binary | system default | C++ host compiler passed to `nvcc` (e.g. `g++-12` when the system `g++` is newer than CUDA supports). |
| `--llama-dir DIR` | directory path | auto-fetched | Use a local `llama.cpp` checkout at the pinned commit instead of downloading its source. |
| `--rebuild` | flag | off | Force recompiling the engine binary. |
| `--full-build-output` | flag | off | Print full compiler output to the terminal instead of one progress line per step (same as `MAYA_BUILD_OUTPUT=full`). |
| `--repack` | flag | off | Rebuild the engine's model pack from the source GGUF/EXL3 files. |

### Benchmarking & Diagnostics

| Flag | Values / Type | Default | What it does |
| --- | --- | --- | --- |
| `--bench` | flag | off | Run the standard benchmark on the installed model (3 greedy 256-token decode prompts + 2K/8K prefill) and write `maya-bench.txt`. Stop any running server first. |
| `--compare BUILD` | folder or git ref | unset | With `--bench`: run an alternated A/B benchmark against another Maya folder or git ref (checks exactness first, then speed). |
| `--bench-rounds N` | integer | `2` | With `--bench --compare`: number of alternated rounds per build. |
| `--bench-smoke` | flag | off | With `--bench`: quick smoke check (2 short answers, no 2K/8K prefill) to verify loading and output. |
| `--bench-wait MIN` | float (minutes) | `10.0` | With `--bench`: minutes to wait for a quiet machine before aborting (`0` refuses immediately). |
| `--bench-lock-ok` | flag | off | With `--bench`: allow running when a manual GPU lock is already held (same as `MAYA_BENCH_LOCK_OK=1`). |
| `--bench-tokens FILE` | path | unset | With `--bench`: save each request's greedy token IDs to a JSON file for parity comparisons. |
| `--bench-text-ref REF` | git ref | current tree | With `--bench`: slice the 2K/8K prefill prompts from a fixed git ref's docs so prompts stay identical across commits. |
| `--bench-export PATH` | path | unset | With `--bench` (or `--export-bench`): write a privacy-sanitized local JSON (`schema_version: 1`) and Markdown (`.md`) benchmark export to local `PATH` (directory, file stem, `.json`, or `.md`; refuses to overwrite existing files). No automatic submission; local paths only; strips paths, usernames, hostnames, IPs, GPU UUIDs/serials, PCI addresses, prompts, outputs, and raw logs. |
| `--export-bench [PATH]` | optional path | `maya-bench.txt` | Export an existing local `maya-bench.txt` (or `maya-bench-results.txt`) to privacy-sanitized local JSON + Markdown without re-running the benchmark. Optional `PATH` may be an existing local result `.txt` file or a local output path; combine with `--bench-export OUT` to specify both. No automatic submission; local paths only. |
| `--report` | flag | off | Write `maya-report.txt` (hardware, setup config, recent speed lines) for attaching to GitHub issues. Sends nothing over the network. |

---

## HTTP Server Flags (`serve/server.py`) & API Options

`maya.py` launches `serve/server.py` automatically, but you can invoke it directly for custom automation or systemd services:

```sh
.venv/bin/python serve/server.py --engine maya --config maya-<model>.json --port 8080
```

| Flag | Values / Type | Default | What it does |
| --- | --- | --- | --- |
| `--engine TYPE` | `maya`, `mock` | `mock` | Engine backend (`maya` runs the real binary from `--config`; `mock` serves scripted replies for UI/API testing). |
| `--config FILE` | JSON path | required for `maya` | Engine config JSON written by setup (`exe`, `args`, `cwd`, `tokenizer`, `model_name`, `env`, etc.). |
| `--host ADDR` | IP / hostname | config `host` or `127.0.0.1` | Listen address (`0.0.0.0` for network access; pair with `--api-key`). |
| `--port N` | integer | `8095` | HTTP listen port (`maya.py` passes `8080` by default). |
| `--gpu SPEC` | `0` or `0,2` | config `gpu` | Override GPU index or comma-separated multi-GPU list. |
| `--tokenizer DIR` | directory path | config `tokenizer` or `pack/full/tokenizer` | Tokenizer directory (falls back to a byte tokenizer in `mock` mode). |
| `--open` | flag | off | Open the local web dashboard in the default browser once the model is ready. |
| `--idle-unload SECONDS` | float (`0` = never) | config `idle_unload_s` or `0` | Unload the engine after `SECONDS` of inactivity to free VRAM and RAM; the next request reloads it automatically. |
| `--fit-max-tokens` | flag | off (returns HTTP 400) | Clamp `max_tokens` to remaining context instead of rejecting with 400 (also `"fit_max_tokens": true` in config). |
| `--api-key KEYS` | comma-separated keys | `$MAYA_API_KEY` | Require authentication on `/v1/*` (`Authorization: Bearer ...` or `x-api-key`). |
| `--mcp-config FILE` | JSON path | config `mcp_servers` | Load MCP servers in Claude Desktop's `{"mcpServers": {...}}` format for web chat tool calling. |
| `--script TEXT` | repeatable string | short greeting | For `--engine mock`: canned responses returned in order (last one repeats). |
| `--parent-pipe` | flag | off | Internal flag used by `maya.py`: stop the server cleanly when stdin closes or the parent exits. |

### Key Server Environment Variables & Request Fields

- **`id_slot` (API request field, v1.2.31+):** Optional integer in OpenAI/chat completion requests to pin a request to a specific `--parallel` conversation slot (`0..N-1`), or `-1` for automatic prefix matching. Prevents unrelated short requests from evicting a long active conversation's KV cache. Supported on **`maya-nemochonk`** (which advertises `INFO slot=1`); cleanly rejected with HTTP 400 on engines without slot pinning.
- **`UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` (Intel Arc on Linux/WSL2):** Automatically defaulted to `1` (along with `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1`) by both `maya.py` and `serve/server.py` on Linux/WSL2 Intel Arc SYCL spawns unless explicitly set in your shell or config `env`. Windows is left untouched. Set `0` to revert to batched command lists.
- **`MAYA_API_KEY`:** Default value for `--api-key`.
- **`MAYA_SERVER_LOG`:** Path to tee server stdout/stderr (defaults to the config's `log` field; set `0` for terminal only).
- **`MAYA_ENGINE_QUIT_S`:** Grace period in seconds (default `50`) for the engine to flush parked sessions on shutdown before force-stopping.

---

## Engine-Specific Flags & Key Environment Variables

All engine binaries accept `--help` for their built-in flag summary and `--serve` for Maya's stdio server protocol. For the complete environment-variable catalog, see [docs/SETTINGS.md](SETTINGS.md).

### `maya-nemochonk` (Mistral 5 Nano)

**Binary:** `maya-nemochonk` (`src/nemochonk/nc_main.cpp`) · **Backends:** `cpu`, `cuda`, `hip`, `sycl`

- **Model & hardware:** `--model` / `--gguf` / `-m FILE`, `--backend cpu|cuda|hip|sycl`, `--gpus 0,1`, `--discrete-only` (ignore iGPU/APU when discrete GPUs are present), `--layer-split auto|N0,N1`, `--reserve-gb G`, `--ram-gb N` (RAM cap in GiB for offloaded experts), `--expert-cache auto|MIB`, `--cpu-threads N`.
- **Context & KV cache:** `--max-context` / `--ctx N`, `--kv auto|f16|q8|f32` (`auto` keeps F16 up to 512K, then switches in-place to Q8), `--kv-streaming auto|on|off`, `--kv-resident N`, `--prefill-chunk N` / `--prefill auto|N`, `--parallel N`, `--prompt-cache N` (0–64 restore points).
- **Drafting & vision:** `--drafting auto|on|off|mtp|lookup|mtp+lookup`, `--mtp FILE`, `--spec-min-p P`, `--mmproj FILE`, `--vision-cpu`, `--vision-threads N`.
- **Ablation & one-shot:** `--ablate FILE`, `--ablate-default on|off`, `--ablate-layer N`, `--ablate-scale F`, `--ids` / `--prompt-ids` / `--tokens`, `-n` / `--n-predict N`, `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--seed`, `--greedy`, `--print-text`, `--no-stop`, `--repeatable` (**v1.2.32+**: deterministic across starts — fixed `draft_policy` curve + fixed prefill seeds + no startup BW probe/runtime promotion), `--info`, `--backends`, `--version`, `--license`.
- **Key environment variables:**
  - `MAYA_NC_REPEATABLE=1` (**v1.2.32+**): Same as `--repeatable` (off by default, zero speed cost to default runs). Freezes `draft_policy` to its fixed cost curve, uses fixed prefill stage cost seeds, skips `MAYA_NC_BW_PROBE`, and disables runtime expert promotion/rebalancing/hot-swapping.
  - `MAYA_NC_CPU_FLOW=0` (**v1.2.31+**): Use the two-pass CPU-lane path (all up bands, then all down bands) instead of the default single-socket flow pipeline (`1`). Useful on multi-core CPUs where the flow pipeline decodes slowly; outputs match the default.
  - `MAYA_NC_KV_AUTO_THRESHOLD`: Token threshold for `--kv auto` F16 → Q8 conversion (default `524288`).
  - `MAYA_NC_KV_IDX_HOST=1` (opt-in, with `--kv-streaming on`): the sparse blocks' indexer keys of the whole context go to pinned RAM too (VRAM-resident by default: Id x 2 B a position a sparse layer with `--kv auto|f16`, on every tensor-parallel card - 256 B at Id 128, 3 GiB a card for 12 blocks at 1M). Every decode step then scores all positions' keys over the card's PCIe link.
  - `MAYA_NC_KV_IDX_RESIDENT=N` (opt-in, with `MAYA_NC_KV_IDX_HOST=1`): the indexer keys of the last N positions also stay in a VRAM ring, as `--kv-resident` keeps K/V (position p in slot p mod N while it is among the last N stored; RAM keeps every position, so a sequence cut back refills the ring from it). The scoring kernels read a position from VRAM when it is in the ring and from RAM otherwise; the values are the same bytes, so the logits are bit-identical to `MAYA_NC_KV_IDX_HOST=1` alone. Costs N x 256 B a sparse layer (and the MTP layer) a card and a sequence slot (N = 131072: 32 MiB a layer, 384 MiB a card for 12 blocks); the planner counts it, and the start-up line says `idx=ram+vram N`. Without the indexer keys in RAM the knob is not used (said on stderr).
  - `MAYA_NC_KV_RING_GROW=MIN,MAX` (opt-in, positions, with `--kv-streaming on`, one sequence: ignored with `--parallel` above 1): the VRAM ring of K/V (and of the indexer keys with `MAYA_NC_KV_IDX_RESIDENT`, which then takes the same size) starts at MIN and grows with the sequence up to MAX: before an append makes the sequence longer than the ring (with a margin of n/16, at least 1024), it doubles until it fits; when a request starts below MIN (a new conversation, one cut back) it goes back to the size for it. The planner counts the ring at MIN. In the tensor-parallel leads + helper layout (`MAYA_NC_TP_MIXED=1`) the growth room (the ring at MAX less the ring at MIN, every card) holds experts until a grow needs it: each block's coldest experts on a card sit in a slab of their own, and a grow frees the slabs of the least used ones (after free VRAM beyond 256 MiB a card), their experts demoted to the helper (where it reads the file mapping) or to the NVMe tier; a shrink promotes them back. A resize runs between steps with every queue empty, refills the ring from RAM and says one stderr line (`kv ring: A -> B positions, N experts demoted ..., X MiB a card, Y ms`). The ring is only where the rows are read from: the logits are bit-identical to a fixed ring with the same expert placement (a demoted expert is summed on another device, so after demotions the sums can differ in the last bits). A grow that the cards cannot hold stops at the largest size they can, and none goes above it until a shrink.
  - `MAYA_NC_KV_HOST_LAZY=<chunk MiB>` (opt-in; Linux, HIP/CUDA, with kv streaming - the host keeps every position's K/V, and with `MAYA_NC_KV_IDX_HOST=1` the indexer keys): the host KV of a sequence is no longer allocated pinned and zeroed for the whole context at its first request. It is one anonymous reservation (`mmap` `MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE`, every buffer's room 2 MiB aligned, nothing written: untouched pages hold no RAM), so every address stays where it is, and each buffer is registered with the runtime (`hipHostRegister` mapped + portable, fine-grained as the old `hipHostMalloc ... Coherent`) for the rows the sequence reaches, in whole chunks: before an append, a draft or a state upload needs rows past the registered ones (plus 1,024 rows), with every queue empty, the buffer is unregistered and registered again at the new length - one registration a buffer, from its start, so a runtime copy from any of its rows lies inside one registered range and row r stays at base + r x row bytes. A cleared sequence, a restore point or a state load that cuts it back unregisters past its chunks and gives the pages back (`MADV_DONTNEED`; unregistered first - the driver would fault a registered range back in). A chunk is the RAM of all the sequence's host buffers together, in f16 rows: `1` .. `63` = the default 1024 MiB, larger values MiB (up to 65536); with `--kv auto` the rows below the switch are f16, about twice the q8 bytes the full-context figure averages, so 1 GiB is about 30K positions when the host KV is 18.75 GiB at 1M. The load says `host kv lazy: reserved X GiB, registered Y GiB, chunk Z MiB (N positions; S host KV states a sequence, Q sequences)`, the first registration whether the device pointer is the host pointer, and every change `host kv lazy: A -> B positions registered, R of X GiB, T ms`. If a re-registration ever gives a buffer another device address, the sequence's captured graphs are dropped and the whole context is registered from then on (said once). The planner: beside a helper that shares RAM, the helper's pool gives up only the first chunk when its RAM at the budget + the full context's KV + `MAYA_NC_UMA_HEADROOM_GIB` fit `MemAvailable`, else what that sum needs - the full context stays possible without the page cache, it is only not taken before the rows are there; line `host kv lazy: helper pool gives up X GiB for the KV (eager: Y GiB; ...)`. On the box where the budget is MemAvailable less the headroom that is the whole KV again (`no pool gain, the RAM goes to the page cache`): the pool, the placement and the logits are those of the knob off, and the RAM between the registered chunks and the full context is free for the page cache (`MAYA_NC_SSD_CACHED=1`) until the context needs it. Risk: registered host memory is user memory the driver mirrors, not driver-owned pages - the kernel may migrate it (compaction), which evicts the process's GPU queues until the pages are mapped again (see `evicted_ms` in `/sys/class/kfd/kfd/proc/<pid>/`). Unset or `0`: as before.
  - `MAYA_NC_SPARSE_ROWS=N` (opt-in, 8..1024; suggested 256): a prompt step's sparse blocks score, select and attend up to N rows a launch. Without it a model whose indexer has heads other than 4 (Mistral 5 Flash: 8 x 128) and no WMMA indexer takes 8 rows a launch - all the scalar indexer's shared memory holds - so a 2048-row sub-batch at 40K positions ran 256 rounds of indexer + top-k + attention, the attention (`attn_mqa_256_wmma_f16`, one 128-thread block a row) on 8 of the card's 96 CUs. The score rows are laid out at the step's own width (positions so far, not the context), so the scores buffer of `idx_batch_cap` context-wide rows holds many more (at 1M context with 32 rows of 4 MiB: about 800 rows at 40K); sel and the top-k scratch are sized for N (N x 16 KiB, a card). The scalar indexer runs the rows in groups of 8, one a grid row. Every row gets the same scores (the same kernel and sum order), the same selection (both top-k kernels give the ascending-index set) and the same attention kernel: logits bit-identical to the knob off. Only the launch count drops; the scalar indexer's work stays (it already fills the card), so the gain is the attention's (about 120 of 300 ms a sub-batch at 40K). Unset or `0`: as before.
  - `MAYA_NC_IDX_WMMA8=1` (opt-in, HIP with WMMA, prompt steps of 9+ rows, indexer 8 heads x 128 with F16 indexer keys - `--kv auto|f16`): the indexer's scores on the WMMA kernel the 4-head models use (64 keys x 8 rows x 8 heads a block, the 8 heads' ReLU-weighted sum in head order), not the scalar `indexer_scores_fast_128` (about 670 us for 8 rows at 40K, ~1 TFLOPS); prompt batches of `idx_batch_cap` rows, or `MAYA_NC_SPARSE_ROWS`. Also the single-card HIP prompt path. The queries are rounded to F16 for the WMMA (as with 4 heads), so scores differ in the last bits and a position at the top-k boundary can swap: not bit-identical, check KL. Decode and verify windows (8 rows or fewer) keep the scalar kernels. Unset or `0`: as before.
  - `MAYA_NC_TP`: Control tensor parallelism on multi-GPU setups (`0` forces layer split, `1` enables TP).
  - `MAYA_NC_TP_MIXED=1` (opt-in): Two or more lead cards run the dense tensors tensor-parallel and a helper GPU joins for the routed experts, which stay whole: each lead card holds its share of the hot ones (dealt by rank from the expert profile), the helper's pool the next, RAM and NVMe the rest. Needs a lead + helper setup (as the default lead + helper layout picks the roles); host-mapped all-reduce; no graphs, no expert rebalance.
  - `MAYA_NC_TP_IDS_CHECK=N` (debug, with `MAYA_NC_TP_MIXED=1`): For the first N MoE-block executions, read the routed expert ids back from every lead card and print a line when they differ from the first card's.
  - `MAYA_NC_SETTLE_IDLE_MS=N` (opt-in, milliseconds, with `MAYA_NC_TP_MIXED=1`; ignored with `--repeatable`): the expert placement follows the work while the server is idle. Each block's experts keep a decode heat (every decode pick +1, x0.9 every 256 decode rows; it starts from the expert profile) and a prompt heat (a request's prompt picks scaled to `MAYA_NC_SETTLE_PROMPT` a block, default `1024`, `0` off; halved at each request). After N ms without a request the worker makes exchanges, the largest heat gain first, one at a time: a block's hottest expert off the cards (the helper's pool or the NVMe tier; not the RAM tier) takes the card slot of the coldest card expert - on the card whose experts of the block are the less used - and the cold one goes where the hot one was (by decode heat only: prompt heat on the cards made DS4's decode slower); and the hottest NVMe-tier expert takes the pool slot of the coldest pool expert, which goes to the NVMe tier (decode + prompt heat; only when the helper's pool has slots of its own, not the file mapping). An exchange happens only when the hot heat beats the cold one's x 1.25 + 1. An exchange copies the expert's bytes from the model file into the slot and then updates the host and device pointer tables, with every queue empty; a request that comes stops the spell between two exchanges (`MAYA_NC_SETTLE_BATCH`, default `32`: how many exchanges at most before the server checks again). The counts per card, on the helper and on the NVMe tier stay the same. One stderr line a spell that moved something (`idle settle: A experts onto the cards, B into the helper's pool, X ms (C / D in all)`, with `; a request stopped it` when one did). With the settle on, the expert profile file (saved at a clean exit, every `MAYA_NC_PROFILE_SAVE_S` seconds, and after each spell when that is set) gets each block's hit counts dealt again in placement order (cards, pool, RAM, NVMe; hotter first) so that the next load places the experts as settled; the counts per block stay the same. An expert's sums differ in the last bits by the device that computes it. Unset or `0`: the placement stays where the load put it.
  - `MAYA_NC_MOE_LATE_PART=1` (opt-in, with `MAYA_NC_TP_MIXED=1`): in a round of at most 8 rows (decode, drafter rows) a MoE block's pair all-reduce sums the cards' routed partials without the helper's answer, and every card adds that answer after the all-reduce, in the launch of its routed norm (the answer read where the card maps the exchange slot's host memory). Before, the first card waited for the helper and added its answer to its own partial before joining the all-reduce, and the second card spun at the all-reduce meanwhile; now the cards' exchange no longer follows the helper's answer. The sum is the same three parts added in another order (cards first, then the helper), so the logits differ from the default in the last bits. Prompt batches keep the old order. Unset or `0`: as before.
  - `MAYA_NC_TP_FLAG_SYNC=1` (opt-in, with `MAYA_NC_TP_MIXED=1`; needs the zero-copy exchange, the default with an integrated helper): in a round of at most 8 rows a MoE block's helper exchange goes through flag words in host-mapped memory instead of events and host waits. The first card packs the request (latent, ids, weights) straight into the exchange slot and raises the block's request flag in the same launch; the helper's queue gets, at once, a kernel that waits for that flag, its table pass and the done flag; the cards wait for the done flag in a kernel - with `MAYA_NC_MOE_LATE_PART=1` inside the routed norm's launch on every card, else before the first card adds the answer to its partial. A flag carries the exchange slot's own count, so a block may be exchanged any number of times between two host syncs. Neither the host nor a stream waits for an event, so the host no longer stops at every MoE block for the first card's router (`MAYA_NC_HELPER_SYNC=host`) or queues cross-device event waits. A block with NVMe-tier experts goes by flag only with `MAYA_NC_SSD_LATE=1`: the host reads its ids after the request flag (polling host memory) where the late check reads them, and the done flag follows a second pass if one was needed (`MAYA_NC_SSD_AHEAD=1` works here); other NVMe blocks, prompt batches and the drafter block when it lives elsewhere keep the event path. The same kernels on the same inputs: the logits are bit-identical to the knob off. A start line says it is on (or why it is ignored); `MAYA_NC_HOST_CALLS` counts the blocks that went by flag and by event. Unset or `0`: events as before.
  - `MAYA_NC_HOST_CALLS=N` (diagnostics, with `MAYA_NC_TP_MIXED=1`): count the runtime calls the host makes in decode rounds (at most 8 rows) - `cudaSetDevice`, the launch error checks (`cudaGetLastError`; kernel launches themselves cannot be counted from the engine, use `rocprofv3 --kernel-trace` for them), `cudaMemcpyAsync`, `cudaMemcpy`, `cudaMemsetAsync`, `cudaEventRecord`, `cudaStreamWaitEvent`, `cudaEventSynchronize`, `cudaStreamSynchronize` - and print one stderr line every N rows: `host calls: R rounds, N rows; a row: set-device X (skipped Y), error checks ..., stream-sync ...; a round: C calls; helper exchange: F blocks by flag, E by event`. A round counts from the end of the round before (the drafter's calls between two rounds count with the next round); prompt rounds are left out. Unset or `0`: nothing is counted.
  - `MAYA_NC_SETDEV_CACHE=1` (opt-in, with `MAYA_NC_TP_MIXED=1`): inside a decode round (at most 8 rows) the host thread remembers its current device and skips a `cudaSetDevice` to the device that is current already (the per-card loops of a block end on one card and the next often starts there). The device is forgotten at the round's start and end. Nothing on the GPUs changes. `MAYA_NC_HOST_CALLS` shows the skipped calls. Unset or `0`: every call is made.
  - `MAYA_NC_DECODE_NOSYNC=1` (opt-in, with `MAYA_NC_TP_MIXED=1`): a decode round (at most 8 rows) makes fewer blocking host calls. The NVMe check of a MoE block reads the routed ids through host-mapped memory: the first card raises a word in host memory once the ids are there (the early check: one launch copies them behind the router; `MAYA_NC_SSD_LATE=1`: the launch that packs the request) and the host polls it instead of `cudaStreamSynchronize` / `cudaEventSynchronize`. After a ring miss the helper's pointer tables (and the second pass's delta tables) go up with `cudaMemcpyAsync` on the helper's stream from pinned copies instead of `cudaMemcpy`; the drain of the helper's queue before the ring changes stays. The launch checks (`cudaGetLastError` after every launch) become one check a block, so a launch error is reported at the end of its block. The compute kernels and their inputs are the same: the logits are bit-identical to the knob off. A start line says it is on (or why the NVMe part is not). The host waits by polling one core. Unset or `0`: as before.
  - `MAYA_NC_SSD_LATE=1` (opt-in; lead + helper layouts with EXL3 experts whose RAM / NVMe overflow the helper computes, also with `MAYA_NC_TP_MIXED=1`): a round of at most 8 rows (decode, drafter rows) launches the helper's experts before the host has looked at the routed ids, instead of reading them back from the lead card first in every MoE block that has NVMe-tier experts. A picked NVMe expert that is in the ring is computed as before; one that is not has a null table entry and is skipped, and the check that follows - on the ids of the exchange slot, once the lead's request is complete - reads it into a ring slot and adds it in a second helper pass before the helper's sum is used. The sum is the same; the ring's LRU, the `ssd ring lookups / misses` and `read direct / bounce` counters are kept, and `MAYA_NC_TIER_STATS=1` adds a line `late NVMe check: N blocks, M with a read`. Prompt batches (9 rows and more), the flag exchange / graph paths and layouts whose ring belongs to the lead card keep the early check. Unset or `0`: the early check everywhere.
  - `MAYA_NC_SSD_CACHED=1` (opt-in; layouts with an NVMe tier): the NVMe tier's reads into its ring go through the page cache instead of `O_DIRECT` - a buffered descriptor of each file beside the direct one, told the reads are random (no readahead past an expert). A read copies what the cache holds without waiting, asks the kernel for the rest at once (`POSIX_FADV_WILLNEED` in 128 KiB pieces, many requests in flight) and waits for it. The bytes are the same; the pages are never dropped (no `DONTNEED`), so the kernel's LRU keeps the hot NVMe experts in free RAM and a ring miss of one of them is a memory copy. The cache is reclaimable and counts as `MemAvailable`, so `MAYA_NC_UMA_HEADROOM_GIB` sees the same memory as before (`MemFree` falls instead); anything that needs the memory - the KV rows of a growing context, a new allocation - takes it back. With `MAYA_NC_TIER_STATS=1` a line `NVMe ring hits H; page-cache path: cached X MiB / disk Y MiB; ahead: ...` follows the tier line. Every NVMe-tier read (this path or `O_DIRECT`, the prefetch thread's too) is also timed: `NVMe reads N, X MiB, T ms (reader threads summed); above 10 GB/s (page cache) n reads x MiB = P % of the bytes, t ms; the rest y MiB at G GB/s a read, u ms` - no drive behind the tier reads above 10 GB/s, so P is the share the page cache served. Unset or `0`: `O_DIRECT` as before (`MAYA_NC_DIRECT_IO=0` instead makes every read of the files buffered, the load's included).
  - `MAYA_NC_SSD_AHEAD=1` (opt-in; needs `MAYA_NC_SSD_CACHED=1`, ignored with a note without it): when a block's NVMe reads are done, a background thread has the kernel read the next block's likely NVMe experts (those not in the ring) into the page cache while the cards and the helper compute; the next block's own reads then find them cached. The guess, in the lead + helper layout: the next block's router (gate, bias, top-k) applied to this block's MoE input on the lead card - one small GEMM and a top-k a block with NVMe experts, into buffers of their own, read on the host after the sync the block makes anyway. Without a guess, a batch of `T` rows with `T x k >=` the experts reads the next block's whole NVMe set. Nothing waits for the thread, a newer block's list replaces what it has not reached, and a wrong guess costs only bandwidth; the ring's slots and tables are not touched. The stats line counts the experts advised (MiB), those then read (`read`) and those never read (`unused`). Not with the flag exchange / graph paths.
  - `MAYA_NC_SSD_KEEP_GIB=<GiB>|auto` (opt-in; needs `MAYA_NC_SSD_CACHED=1`, ignored with a note without it): a fixed keep set of NVMe-tier experts for the page cache. A long prompt step reads most of the NVMe set in block order - a cyclic scan; when the set (Mistral 5 Flash on the box: 3,358 experts, ~28 GB) is larger than the free RAM (~24 GB `MemAvailable`), the LRU evicts exactly the experts the next step reads first, and only 12-20 % of the NVMe bytes come from the cache. With the knob the load picks the hottest NVMe experts that fit `<GiB>` - heat = the expert profile's hits the placement ranked the block by (`MAYA_NC_EXPERT_PROFILE` / the saved profile), then the expert's place among its block's NVMe experts in the placement's order (without a profile the blocks take turns) - and their ring reads go through the cache as before (their pages stay). Every other NVMe expert's read is the same page-cache read followed by `POSIX_FADV_DONTNEED` on the whole pages inside its range (a partial first / last page may hold a neighbouring keep expert: never dropped), so those reads never push the keep set out. `auto`: `MemAvailable` at the end of the load less `MAYA_NC_SSD_KEEP_MARGIN_GIB` (default 8); either is capped by the NVMe set. Expected: about keep / set of the NVMe bytes from the cache (18 of 28 GB: ~64 %) in long prompts, decode NVMe misses likewise. The bytes and the logits are those of the knob off (only where a read is served from changes). The cache stays reclaimable: as the context grows the lazy KV takes RAM and the kernel evicts keep pages like any cache (they come back on their next read); nothing here pins memory. A tier rebalance that moves an expert in or out of the NVMe tier later does not change the set (an expert demoted to NVMe reads as "other"). Load line: `NVMe keep set: N experts, X GiB of Y GiB (MemAvailable Z GiB), asked G GiB | auto: MemAvailable less M GiB; the other K experts' reads drop their pages`. With `MAYA_NC_TIER_STATS=1`: `NVMe keep set: keep X MiB, P % cached (Q % above 10 GB/s); other Y MiB, P % cached (Q % above 10 GB/s), D MiB dropped; warmed W MiB` (cached = bytes the cache held, copied without waiting, Linux). `MAYA_NC_SSD_KEEP_WARM=1` (with the keep set): one thread reads the set into the cache once after the load, hottest first, in 1 MiB reads at nice 19 and the idle I/O class; before each read it waits until no ring read is in flight and none ended in the last 100 ms (a ring read waits for at most one 1 MiB read), and it stops when `MemAvailable` falls below the margin. Unset or `0`: as before.
  - `MAYA_NC_SSD_PREFETCH=1|2|3` (opt-in, with `MAYA_NC_TP_MIXED=1`; prompt batches of 9+ rows whose NVMe experts the helper computes - the split path, `MAYA_NC_SSD_OVERLAP` on): once a MoE block's own NVMe reads are done, a reader thread reads the next MoE block's NVMe experts straight into ring slots while the cards and the helper compute this block, the attention of the next and its router; that block then finds them in the ring instead of reading them on the host's critical path. `1`: the guess - the next block's router (gate, bias, top-k) on this block's MoE input, as `MAYA_NC_SSD_AHEAD`, one small GEMM and a top-k a block; in layer-major steps (`MAYA_NC_PROMPT_SUBBATCH`) each sub-batch adds its guess, so the step's union is read. `2`: the next block's whole NVMe set - more bytes than one batch picks (a 2,048-row batch picks about 60 % of a block's NVMe experts), about the same as an 8K+ step picks, and no guess misses. Slots: free ones, else the least recently used that neither this block nor the next owns; as many as this block has NVMe experts stay free for its own later sub-batches (the ring needs about twice a block's NVMe set: the default ring of the tensor-parallel layout, 512 slots, does; a small `MAYA_NC_SSD_RING_SLOTS` leaves the prefetch nothing and it does nothing). The next block's table entries stay null until it waits for the reader (its first pass skips them, its second pass computes the picked ones, as for an expert read on the spot), so every pick is computed once, from the same bytes, in the same slot row: logits bit-identical to the knob off. Replaces `MAYA_NC_SSD_AHEAD` for those batches (decode keeps it). Works with or without `MAYA_NC_SSD_CACHED`. The backend line says `prompt prefetch` with the ring's slots and MiB; `MAYA_NC_TIER_STATS=1` adds the experts prefetched (MiB read), how many were picked, and how often and how long a block waited for the reader (the exposed part; the `ssd` phase of the round timer counts it). `3`: per layer-major step - `2` when the step has at least `MAYA_NC_SSD_PREFETCH_WHOLE_ROWS` rows (default 4096; its sub-batches together pick most of a block's NVMe set), else `1` (measured on the box: `1` 2K 363 / 8K 395, `2` 2K 265 / 8K 470 tok/s).
  - `MAYA_NC_DENSE_EXL3=0|1|LIST` (opt-in; for a pack made with `tools/nemochonk/pack_exl3.py --dense exl3`, whose dense matrices are EXL3 blobs): the families that run natively from the EXL3 blob - `1` all, or a comma list of `shexp` (shared experts), `latent` (latent down / up), `head` (output), `gdp` (GDP mixer projections), `sparse` (sparse mixer projections), `ffn` (dense FFNs). Unset or `0`: every matrix is decoded to Q8_0 at load, the matrices a `--dense q8_0` pack holds. On the CPU backend and on CUDA / HIP (K 4..8 bits; the pipeline layout, tensor-parallel and `MAYA_NC_TP_MIXED=1`, where a card's rows or inputs of a matrix are cut on whole 128-blocks): a decode step (up to 8 rows) runs the blob in the dense EXL3 kernels, a prompt batch decodes the matrix once into a BF16 scratch (up to 128 MiB a device, counted in the workspace margins) and uses the BF16 GEMM kernels. The planner counts the blobs' bytes, so the VRAM they free goes to routed experts. The start-up line `dense EXL3: N matrices native (...), M decoded to Q8_0` says what the loader kept, and a GPU backend's `dense EXL3 native (families; ...): GPU0 N matrices X GiB, ...` what each device runs. The MTP block, the token embedding, the router gate and the matrices of fewer than 256 outputs stay as packed.
- `MAYA_NC_TP_MIXED_ROOM_MIB=a,b,...`: MiB more (negative: fewer) of expert room on card 0, 1, ... of the `MAYA_NC_TP_MIXED` layout; read the `left for a workspace of` lines of a run for what it left; too much halves the prompt batch (said on stderr).
- `MAYA_NC_PROMPT_SUBBATCH=S` (opt-in, `2`..`16`, with `MAYA_NC_TP_MIXED=1`): a prompt step of several batches runs up to S of them layer-major - each block on every batch in turn before the next block - so the NVMe-tier experts a block's first batch reads into the ring are hits for the others instead of being read again. Every batch runs the same kernels on the same rows as batch-major: the logits are bit-identical. Costs S-1 more buffers of a batch's rows' streams on each lead card (batch x hc streams x hidden x 4 B; the `prompt sub-batches` line at load says how many MiB) - if they do not fit, the knob is off (said on stderr): lower `MAYA_NC_TP_MIXED_ROOM_MIB` by that much (NemoChonk Flash: 132 MiB a buffer, so S=8 takes 924 MiB and S=16 1.9 GiB a card - about 110 / 230 experts of room each; the buffers cannot be shared: a sub-batch's streams live from the first block to the head). A step is S batches (the default `--prefill-chunk` becomes S x batch; progress lines and stops come once a step); a restore point ends a step (the serve loop's default point cadence is then the step: `MAYA_Q4_SNAPSHOT_EVERY`); a verify window, ablation, all-row logits and `MAYA_NC_REBALANCE_PROMPT=1` keep the batch-major order.
- `MAYA_NC_MTP_SHARE=1`: a separate MTP drafter file (`--mtp`) drafts with the trunk's token embedding and output head instead of the copies the file carries (for NemoChonk Flash 3.1 GB at Q8_0, the memory of ~380 experts). Every draft is checked by the trunk, so the output does not change; only the share of accepted drafts can `MAYA_NC_HELPER_DRAFT=1` with `MAYA_NC_TP_MIXED=1` implies it; `MAYA_NC_MTP_SHARE=0` then keeps the file's copies.
- `MAYA_NC_HELPER_DRAFT=1` (opt-in, with `MAYA_NC_TP_MIXED=1` and a drafter, `--drafting mtp`): the drafter costs the lead cards only its block's sliced and replicated tensors (attention, `eh_proj`, router, latent, shared expert: NemoChonk Flash ~0.2-0.35 GB a card) and its KV ring. None of its routed experts goes to a card - its share on the cards is 0 unless `MAYA_NC_MTP_EXPERTS_LEAD` names one - and the helper's pool takes all of them before any trunk expert (the drafter runs every round; Flash: 512 MXFP4 experts of 11.2 MiB, 5.6 GiB, the room of ~720 trunk EXL3 experts, which go to the NVMe tier); what the pool cannot hold goes to RAM and NVMe as before. It drafts with the trunk's token embedding and output head (`MAYA_NC_MTP_SHARE=1`; the head stays sliced on the cards, where a draft token's 1.5 GB GEMV is fast). The helper computes every drafter pick through the block's exchange, as a trunk block's (`MAYA_NC_TP_FLAG_SYNC` takes it while none of the drafter's experts is on the NVMe tier). So the cards hold the trunk's experts as without a drafter, less the block and its KV (~90 experts for Flash at 1M context), and `MAYA_NC_HELPER_EXPERTS_LEAD` / `MAYA_NC_WS_MARGIN_MIB` set only to keep the drafter's experts off a card are not needed. Drafts are proposals the trunk verifies, so greedy output follows the trunk; the trunk's placement differs from a load without the drafter (its pool slots), and an expert's sums differ in the last bits by the device that computes it, so the exact greedy reference is the same configuration with `MAYA_NC_MTP_MAX_K=0`. With `MAYA_NC_TP_MIXED=1` and a drafter, a load line says where the drafter's memory is: `drafter memory: card N X MiB (block, experts, embedding + head); KV a card; helper pool / RAM / NVMe experts; host KV`. Without `MAYA_NC_TP_MIXED=1` it is ignored (said on stderr): there `MAYA_NC_MTP_EXPERTS_LEAD=0` and `MAYA_NC_MTP_SHARE=1` do the same.
- `MAYA_NC_MTP_EXPERTS_POOL=pct` (opt-in, with `MAYA_NC_TP_MIXED=1`): at most that share of the MTP block's experts in the helper's pool - its hottest by the expert profile (a profile recorded with the drafter; without one the order is the experts' own) - and the rest in the RAM and NVMe tiers, their pool bytes to the trunk's experts. With the drafter's experts in the pool each one takes the room of ~1.4 trunk experts (Flash: MXFP4 11.2 MiB against EXL3 8.3 MB), so its rarely picked ones cost the trunk more NVMe picks than they save; sweep it (e.g. 75, 50) with the round timer's `ssd` phase. A drafter block with NVMe-tier experts takes the event path, not `MAYA_NC_TP_FLAG_SYNC`'s. `MAYA_NC_MTP_EXPERTS_LEAD=pct` is the share on the cards (`MAYA_NC_HELPER_DRAFT=1`: 0). Unset: as many as fit.
- `MAYA_NC_MTP_MAX_K=K` (debug): at most K drafts a round from the MTP head. `0`: the drafter is loaded and its memory placed as with drafting, but every step decodes one token - the greedy reference of a drafter configuration with the same expert placement (a load with `--drafting off` places the trunk's experts in the drafter's room too, so its sums can differ in the last bits). Unset: as before.
- `MAYA_NC_FORCE_STEPS=K` (`--ids` runs, a quality check of the decode path): the prompt's last K ids are fed one at a time as decode steps (teacher forcing) and, with `--dump-logits`, every step's logits are written: K+1 rows two configurations can be compared position by position.
  - `MAYA_NC_DENSE_EXL3_SPLIT=N` (with native dense EXL3 matrices on CUDA / HIP; default `2`, `0` off): a matrix of few 128-output blocks (latent up, a shared expert's down, a mixer's output projection) has its inputs split over more kernel blocks, until about N blocks per compute unit; the slices are added in a fixed order.
  - `MAYA_NC_DENSE_EXL3_ROWS_MIN=N` (default `9`): prompt batches of fewer than N rows run a native dense EXL3 matrix through the decode kernels, 8 rows at a time, instead of decoding it to BF16 rows.
  - `MAYA_NC_DENSE_EXL3_NT=1` (HIP; also per device as `MAYA_NC_DENSE_EXL3_NT<dev>`): nontemporal loads of the weight tiles in the dense EXL3 decode kernels, as `MAYA_NC_EXL3_NT` for the routed experts.
  - `MAYA_NC_ROUTE_WMMA=1|2` (opt-in; HIP with WMMA - gfx11xx / gfx12xx): an F32 matrix of 256+ outputs times a prompt batch of `MAYA_NC_ROUTE_WMMA_ROWS`+ rows (default `256`; at least 9) - the MoE router gate of a pack that keeps it F32 (`tools/nemochonk/pack_exl3.py` does: NemoChonk Flash 5632 x 512 a block) - runs on the BF16 matrix cores in split precision instead of the F32 tile kernel (`gemm_f32_tile_kernel`, ~3 TFLOPS: 4.2 ms a 2,048-row router on an RX 7900 XTX, every tensor-parallel card). The input rows and the matrix are cut into BF16 pieces (`src/nemochonk/gpu/nc_split_bf16.h`) and laid out as one BF16 GEMM of 3 (`1`, "bf16x3": x_lo w_hi + x_hi w_lo + x_hi w_hi) or 6 (`2`, "bf16x6": adds the third pieces) times the depth, small terms first, accumulated in F32 by the BF16 WMMA kernels. Error against an exact product at the router shape (`nc_test_split_bf16`): bf16x3 ~30x the rounding noise of the F32 kernel (rms 1.9e-5 on logits of sd 4.3; ~3e-5 of rows change a top-10 of 512, each a near-tie), bf16x6 within ~2.5x of it (as the F32 kernel itself, ~2e-6 of rows). Deterministic: the tensor-parallel cards pick the same experts. Decode and verify rows (up to 8) and matrices of fewer than 256 outputs (the sparse indexer's head weights) keep the F32 kernels. Costs a scratch on each lead card - a batch of up to 2,048 rows and the matrix in pieces: bf16x3 ~83 MiB, bf16x6 ~165 MiB for Flash - counted in the workspace margins (the expert room shrinks by that much; the load line `MAYA_NC_ROUTE_WMMA=...: ... MiB of scratch` says it). Unset or `0`: as before.
  - `MAYA_NC_GDP_WY=fp32|tc|ozaki|off` (GDP prompt batches, chunk-parallel WY form; default `fp32`): `ozaki` (`3`, CUDA / HIP with WMMA) runs the state pass (`gdp_wy_state_*`, the chunk-sequential part) on the FP16 matrix cores with operands split into (hi, lo x 2048) pairs - 22 significant bits, F32-class accuracy; `tc` (`2`) plain FP16 (not exact). `MAYA_NC_GDP_WY_T32=0|1`: the FP32 state pass in 16- or 32-wide value tiles (bit-identical sums; the 32-wide one is chosen when the model has 16+ GDP heads, but a tensor-parallel card holding 20 heads then runs only 40 workgroups of it - half the 7900 XTX's 96 compute units - against 80 with `0`). `MAYA_NC_GDP_WY_WAVE=N` (1..64): N 16-token chunks a launch (default: about 16 MiB of WY blocks a card - 11 chunks for 20 Flash heads - within the WY scratch).
  - `MAYA_NC_CPU_MOE`: Override automatic CPU-lane vs. PCIe expert streaming (`0` disables CPU MoE).
  - `MAYA_NC_HOT_SWAP`: Enable/disable dynamic hot-expert VRAM swapping (default `1` when staging).
  - `MAYA_NC_P2P_PROBE`: Control multi-GPU P2P round-trip probing.
  - `MAYA_NC_SLOT_KEEP=1` (plus `MAYA_NC_SLOT_CAP`, `MAYA_NC_SLOT_MIN`, `MAYA_NC_SLOT_MIB`, `MAYA_NC_SLOT_FILE`, `MAYA_NC_SLOT_FILE_MIB`; `MAYA_Q4_SLOT_*` aliases also accepted): Park idle conversations (KV cache + GDP recurrent state + restore points) in RAM on session switches and persist to `.ncslots` on disk across restarts (CPU, CUDA, HIP, and SYCL backends).
  - `id_slot`: Supported in API requests when running with `--parallel N` (**v1.2.31+**).

### `maya-qwen4moe` (Qwen4-35B-A3B)

**Binary:** `maya-qwen4moe` (`src/qwen4moe/q4_main.cpp`) · **Backends:** `cpu`, `cuda`, `hip`, `sycl` · **Full switch list:** [docs/qwen4moe/SWITCHES.md](qwen4moe/SWITCHES.md)

- **Model & placement:** `--model` / `--gguf` / `-m FILE`, `--ple FILE` (separate n-gram table), `--mtp FILE` (separate Q8_0 MTP drafter), `--mmproj FILE`, `--backend cpu|cuda|hip|sycl`, `--gpus L`, `--layer-split auto|N0,N1`, `--reserve-gb G`, `--cpu-threads N`.
- **Context, concurrency & drafting:** `--max-context` / `--ctx N` (default up to `32768`), `--kv f16|q8`, `--prefill-chunk N` / `--prefill auto|N` (default `512`), `--parallel N`, `--prompt-cache N` (default `8`), `--drafting auto|on|off|mtp|lookup|mtp+lookup`, `--spec-min-p P` (default `0.5`).
- **Calibration, ablation & parity:** `--cal-file FILE`, `--ignore-cal`, `--recalibrate`, `--repeatable` (bit-exact across runs/lanes; forces FP32 prefill residual), `--ablate FILE` (`--ablate-default`, `--ablate-layer`, `--ablate-scale`), `--control-vector FILE`, `--control-vector-scaled`, `--control-vector-layer-range A B`, `--cvec-mode add|project`, `--cvec-dir per-layer|single:L`.
- **Scoring & diagnostics:** `--info`, `--check-file`, `--ppl FILE`, `--kld FILE`, `--kld-save OUT`, `--chunks N`, `--bench-lane [LAYER]`, `--parts-check`, `--parts N`, `--dump-logits FILE`, `--encode-image` / `--dump-image` / `--size WxH`.
- **Key environment variables:**
  - `MAYA_Q4_SLOT_KEEP=1` (plus `MAYA_Q4_SLOT_CAP`, `MAYA_Q4_SLOT_MIN`, `MAYA_Q4_SLOT_MIB`, `MAYA_Q4_SLOT_FILE`, `MAYA_Q4_SLOT_FILE_MIB`): Park idle conversations in RAM/disk and persist across restarts.
  - `MAYA_Q4_SNAPSHOTS`, `MAYA_Q4_SNAPSHOT_MIB`, `MAYA_Q4_SNAPSHOT_EVERY`, `MAYA_Q4_SNAPSHOT_WRITTEN`: Prompt restore-point budget and cadence. `MAYA_Q4_SNAPSHOT_EVERY` defaults to 4096 inputs - or, when the backend reads prompts in longer steps (`MAYA_NC_PROMPT_SUBBATCH`: S x batch rows a step), to that step (`--prefill-chunk`): a prompt step ends at every restore point, so points every 4096 inputs cut each 8192-row layer-major step into two 4096-row ones and halve the NVMe reads it saves.
  - `MAYA_Q4_RES16`: CUDA prompt residual precision (`2`/`fp16` default, `1`/`bf16`, `0` FP32; ignored under `--repeatable`).
  - `MAYA_Q4_GPU_PEER=0`: Disable direct GPU-to-GPU peer copies and stage through host RAM.
  - `MAYA_Q4_POOL_SPIN_US`: CPU thread-pool spin-wait before sleep (`0` default).
  - `MAYA_Q4_WATCHDOG_S`: Watchdog timeout in seconds (default `1800`, `0` off).

### `maya-ds4` (DeepSeek-V4.1-Flash)

**Binary:** `maya-ds4` (`src/ds4/ds4_main.cpp`) · **Backends:** CUDA, HIP, Intel SYCL (1214 experimental)

- **Model & placement:** `--pack DIR`, `--gpus 0,1,...`, `--tp N` (tensor-parallel group size), `--layer-split`, `--max-context N`, `--reserve-mib N`, `--vram-experts F`, `--cpu-threads N`, `--threads on|off`, `--mmap-experts on|off|auto`, `--ssd-cache GB|auto|off`, `--ssd-policy lru|lfu`, `--expert-profile FILE|none`, `--no-expert-cache`, `--profile-readonly`, `--profile-out OUT`.
- **Concurrency, drafting & parity:** `--parallel N` (`1`–`8`), `--prefill-chunk N`, `--dspark on|off|none`, `--dspark-conf F`, `--suffix-draft N`, `--vision on|off`, `--experts N` (lossy: route top-N only), **`--repeatable`** (**v1.2.31+**: pins expert placement with `--no-expert-cache`, no PCIe lane split, read-only profile, and enables last-token decode windowing for deterministic solo and concurrent parity).
- **Ablation & diagnostics:** `--ablate FILE` (`--ablate-layer`, `--ablate-scale`, `--ablate-default`), `--pack-info`, `--profile-run FILE`, `--spec-eval FILE`, `--ppl FILE`, `--sampler-test N`, `--multi-check`, `--parts-check`, `--marks-check`, `--graphs-check`, `--version`.
- **Key environment variables:**
  - `MAYA_DS4_SLOT_KEEP=1` & `MAYA_DS4_KEEP_THINKING=1`: Park conversations across turns/restarts and keep `reasoning_content` in tool-less chats so prefix reuse hits.
  - `MAYA_DS4_LAST_WINDOW=1` (**fixed in v1.2.31**): Evaluate the prompt's final token in its own 1-token decode window (auto-enabled under `--repeatable` or `MAYA_DS4_LANE_PARITY=1`; set `0` to disable).
  - `DS4_YOCO_CONE=1`: Fast long-prompt prefill cone (set via `--fast-prefill on`).
  - `DS4_REQUIRE_ALL_RAM=1`: Fail instead of spilling experts to SSD when `--mmap-experts off`.
  - `DS4_INDEX_TC=1`: Run MLA indexer scores on matrix/tensor cores (AMD).

### `maya-hy4` (Hy4-Flash)

**Binary:** `maya-hy4` (`src/hy4/hy4_main.cpp`) · **Backends:** CUDA, HIP, Intel SYCL (experimental)

- **Model & placement:** `--pack DIR`, `--gpus LIST`, `--layer-split auto|LIST`, `--tp auto|N`, `--main-gpu ID`, `--max-context N`, `--reserve-gb G`, `--vram-experts F`, `--cpu-threads N`, `--pin-experts`, `--pin-engram`, `--gpu-fetch`, `--profile FILE`, `--profile-out FILE`, `--room-report`.
- **KV cache & prefill:** `--kv auto|f16|q8`, `--kv-streaming auto|on|off`, `--kv-resident N`, `--kv-spill auto|on|off`, `--kv-spill-dir DIR`, `--chunk auto|N`, `--snap-every N`.
- **Drafting & vision:** `--drafting auto|on|off|mtp|dfly2`, `--mtp`, `--dfly2`, `--draft N`, `--draft-floor F`, `--draft-more N`, `--draft-sure F`, `--draft-streak N`, `--lookup on|off`, `--lookup-max N`, `--lookup-match N`, `--lookup-hot N`, `--vision on|off`.
- **Diagnostics:** `--kld FILE`, `--kld-topk FILE`, `--kld-save OUT`, `--chunks N`, `--bench-lane LAYER`, `--bench-experts N`, `--bench-tokens N`, `--trace N`, `--verbose`.
- **Key environment variables:**
  - `MAYA_HY4_SLOT_KEEP=1`: Park conversations across switches and restarts.
  - `HY4_LOOKUP=0|1`: Toggle prompt-lookup copy drafting.

### `maya-ik2` (Inkling 2 Mini & Small)

**Binary:** `maya-ik2` (`src/ik2/ik2_main.cu`) · **Backends:** CUDA, HIP, Intel SYCL

- **Model & runtime:** `--model FILE`, `--gpus N` (number of GPUs), `--max-context` / `--ctx N` (default `262144`), `--cache-gb G` (default `60`), `--threads N` (default `8`), `--chunk N` (default `2048`), `--parallel N` (Mini all-VRAM single-GPU), `--kv-streaming auto|on|off`, `--kv-resident N`, `--draft FILE`, `--drafting`, `--image-token ID` (default `200054`), `--eos ID,...`.
- **Ablation & diagnostics:** `--ablate FILE` (`--ablate-layer`, `--ablate-scale`, `--ablate-default`), `--tokens IDS|@FILE`, `--gen N`, `--dump FILE`, `--check-sampling`, `--serve`, `--serve-ik2`.
- **Key environment variables:** `IK2_NUMA_BALANCE=1` (keep kernel AutoNUMA default), `IK2_SPLIT_EARLY`, `IK2_ARC_TUNE`, `IK2_HFETCH`, `IK2_PART`, `IK2_TWO_GRAPH` (see [docs/SETTINGS.md](SETTINGS.md#inkling-2-small) and [docs/INKLING2.md](INKLING2.md)).

### `maya-ling` (Ling-3.2-air)

**Binary:** `maya-ling` (`src/ling/ling_main.cu`) · **Backends:** CUDA, HIP

- **Model & placement:** `--gguf` / `--model` / `-m FILE`, `--gpus` / `--device LIST`, `--layer-split N0,N1`, `--auto-sort-gpus` / `--no-auto-sort-gpus`, `--offload auto|gpu|mix|cpu`, `--mix-k-gpu N`, `--expert-vram-gib F`, `--pin-ram-gib F`, `--ram-cap-gib F`, `--reserve-gb F`, `--cpu-threads N`, `--direct` / `--no-direct`, `--no-graph`, `--no-cache-warm`, `--no-promo`.
- **Context, prefill & drafting:** `--ctx` / `--max-context N`, `--kv fp16|q8`, `--prefill-chunk N`, `--prefill-block N`, `--ep` / `--no-ep`, `--drafting auto|on|off`, `--mtp`, `--spec-k 0|1|2|3|auto`, `--draft-floor F` (default `0.50`), `--draft-cum F` (default `0.25`), `--lookup on|off`, `--lookahead on|off`, `--mmproj PATH`, `--vision off`.
- **Parity, profiles & restore:** `--repeatable`, `--lane-parity`, `--profile PATH`, `--profile-out PATH`, `--no-profile`, `--cal-file PATH`, `--recalibrate`, `--restore-dir DIR`, `--restore-dir-max-mb N`.
- **Diagnostics:** `--mtp-check`, `--bench-lane`, `--dump-decode-logits PATH`, `--prompt-ids FILE`, `--prompt TEXT`, `--n-predict N`, `--temp`, `--top-k`, `--top-p`, `--seed`, `--print-text`, `--no-stop`. See [docs/LING.md](LING.md).

### `maya-mm3` (MiniMax-M3.1-Flash)

**Binary:** `maya-mm3` (`src/mm3/mm3_main.cpp`) · **Backends:** CUDA, HIP

- **Model & placement:** `--pack DIR`, `--gpus LIST`, `--layer-split auto|L,L,...`, `--tp 1|2|4`, `--tp-chunk N`, `--tp-ffn-rows N`, `--max-context N`, `--cache-gb X`, `--reserve-gb X`, `--staging N`, `--resident-cap N`, `--cpu-threads N`, `--no-pin-pool`, `--no-fast-decode`, `--no-promote`, `--promote-lag N`, `--expert-profile FILE`, `--profile FILE`, `--profile-out FILE`.
- **KV cache & concurrency:** `--kv-cache F|K,V` (`bf16`, `int8`, `fp8`, `fp4`, or e.g. `k8v4`; default `int8`), `--kv-rot` / `--kv-rotate on|off`, `--kv-streaming on|off`, `--kv-resident N`, `--parallel N` (`1`–`8`), `--chunk N`.
- **Drafting, vision & ablation:** `--dspark on|off`, `--dspark-conf F` (default `0.7`), `--dspark-cost X`, `--suffix-draft N`, `--vision on|off`, `--vision-gpu ID`, `--ablate FILE` (`--ablate-layer`, `--ablate-scale`, `--ablate-default`).
- **Calibration & diagnostics:** `--prefill-gemm blas|hipblaslt|auto`, `--prefill-tune FILE`, `--no-prefill-tune`, `--calibrate-prefill OUT.json`, `--calibrate-decode OUT.json`, `--score REF`, `--write-ref OUT`, `--ppl N`, `--rows-check G`, `--verbose`.
- **Key environment variables:** `CUBLAS_WORKSPACE_CONFIG` (auto-set to `:4096:8` for deterministic cuBLAS if unset), `MAYA_MM3_TIMER_MS` (Windows timer resolution, default `1`). See [docs/SETTINGS.md](SETTINGS.md#minimax-m31-flash).

### `maya` (GLM-5.3-Flash & GLM-5.3)

**Binary:** `maya` (`src/program/generate.cpp`) · **Backends:** CUDA, HIP, Intel SYCL (experimental)

- **Model & placement:** `--glm-pack DIR` (or `--pack DIR`), `--layer-split`, `--split-device`, `--expert-cache auto|N`, `--vram-reserve-mib N` (default `700`), `--vram-reserve-later-mib N`, `--glm-ram-resident`, `--glm-ram-slack N`, `--mmap-experts`, `--expert-profile FILE`, `--expert-profile-save FILE`, `--expert-profile-save-every N`, `--pcie-frac`, `--pcie-mode`, `--pool-workers N`.
- **Context, KV cache & concurrency:** `--max-context N`, `--kv fp16|int8|q4_0|k8v4`, `--kv-streaming on|off`, `--kv-resident N`, `--parallel N` (`1`–`8`), `--prefill`, `--prompt-cache`, `--prompt-cache-root DIR`, `--prompt-cache-every N`.
- **Drafting, vision & ablation:** `--mtp`, `--mtp-window`, `--mtp-max-t`, `--dflash GGUF`, `--spec`, `--spec-min-p P`, `--suffix-draft`, `--vision`, `--ablate GGUF` (`--ablate-layer`, `--ablate-scale`, `--ablate-default`), `--control-vector` (`--control-vector-scaled`, `--control-vector-layer-range`, `--cvec-mode`, `--cvec-dir`).
- **Key environment variables:**
  - `MAYA_GLM_SLOT_KEEP=1` & `MAYA_GLM_SLOT_DAYS` (default `7`): Park conversations on disk across engine restarts.
  - `MAYA_GLM_RAM_GB` / `MAYA_GLM_RAM_HEADROOM_GB` / `MAYA_GLM_RAM_RESIDENT=1`: Control pinned RAM expert tier sizing.
  - `MAYA_GLM_NO_MTP=1`, `MAYA_GLM_NO_SPEC=1`, `MAYA_GLM_DFLASH`: Control drafting.
  - `MAYA_GLM_KV_RESIDENT`, `MAYA_GLM_PREFIX_CUT`, `MAYA_GLM_KDA_GRAPH`: KV streaming, system-prompt prefix caching, and experimental KDA graph capture. See [docs/SETTINGS.md](SETTINGS.md).

### `maya-metal` & `maya-mm3-metal` (Apple Silicon, experimental)

**Binaries:** `maya-metal` (`src/metal/main.cpp`), `maya-mm3-metal` (`src/metal/mm3_main.cpp`) · **Docs:** [docs/METAL.md](METAL.md)

- `maya-metal`: `--gguf FILE`, `--serve`, `--max-context N` (default `32768`), `--ubatch N` (default `2048`), `--attn-chunk N`, `--expert-gb X`, `--pool-slots N`, `--io-threads N` (default `16`), `--expert-profile FILE`, `--expert-profile-save FILE`, `--threads N`, `--kv-f16`, `--kv-f32`, `--no-mtp`, `--dflash FILE`, `--cpu`, `--ids LIST`, `--n N`, `--dump DIR`.
- `maya-mm3-metal`: `--gguf FILE`, `--serve`, `--max-context N`, `--ubatch N`, `--cpu`, `--ids LIST`, `--n N`.

---

## Known Current Limitations

- **`id_slot` API slot pinning (v1.2.31+):** Currently supported on `maya-nemochonk` only; requests specifying `id_slot >= 0` on other engines return a clear HTTP 400 error rather than silently ignoring the slot.
- **`--parallel N` restrictions:** Supported on GLM-5.3-Flash, DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash (disables KV streaming and DSpark while `N > 1`), Inkling 2 Mini (single-GPU all-VRAM only; disables drafting while `N > 1`), Qwen4-35B-A3B, and Mistral 5 Nano. Hy4-Flash, Ling-3.2-air, Inkling 2 Small, and Qwen-3.8-Flash-Next serve one request at a time.
- **Intel Arc (`--backend intel`):** Discrete Arc GPUs (A/B-series, >=8 GB) only; integrated Intel graphics are not supported. On Linux/WSL2, `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` is auto-enabled by `maya.py` and `serve/server.py`.
- **Apple Silicon (`--backend metal`):** Experimental, text-only, unit-tested on CI macOS runners.
