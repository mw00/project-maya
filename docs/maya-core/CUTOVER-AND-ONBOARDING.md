<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/modules.md -->
# Maya-Core Cutover & Plug-in Model Onboarding Guide

Practical maintainer and user reference for running `--engine core` across the **6 in-scope models** (`qwen4moe`, `ik2`, `nemochonk`, `glm53`, `ds4`, `hy4`), comparing flags against `v1.2.38` legacy binaries, onboarding new plug-in models in 4 steps, and running clean A/B benchmarks.

---

## 1. In-Scope Model Matrix (`maya-core` vs `v1.2.38`)

| Module ID | Model Family | Legacy `v1.2.38` Binary | Real GGUF `general.architecture` | Formats | Default KV | Vision / Drafter |
|---|---|---|---|---|---|---|
| `qwen4moe` | Qwen4 MoE (M0) | `maya-qwen4moe` | `qwen4exp` | `gguf`, `fitq` | `q8` / `f16` | Vision + MTP + DFlash2 |
| `ik2` | Inkling 2 Mini / Small | `maya-ik2` | `inkling2`, `inkling2_loop` | `gguf`, `fitq` | `f16` (`fp8` opt) | `inkling2v` + `dspark` |
| `nemochonk` | NemoChonk (Mistral 5 Nano) | `maya-nemochonk` | `nemochonk` | `gguf` | `fp8` (`f16` opt) | Vision + built-in MTP (`depth=3`) |
| `glm53` | GLM-5.3-Flash | `maya-glm` | `glm53`, `glm5-next`, `glm5next`, `glm-dsa` | `gguf`, `fitq`, `exl3` | `mla_fp8` | Vision + `dflash2` |
| `ds4` | DeepSeek-V4.1-Flash | `maya-ds4` | `deepseek4`, `deepseek41` | `gguf`, `fitq`, `exl3` | `mla_fp4` / `mla_fp8` / `f16` | Vision + `dspark` + NVMe Engram (`O_DIRECT`) |
| `hy4` | Hy4-Flash | `maya-hy4` | `hy_v4_flash`, `hy4_flash`, `hy4` | `gguf`, `fitq` | `f32` MLA latent (`f16`/`fp8` opt) | `dfly2` + NVMe Engram (`O_DIRECT`) |

---

## 2. Flag Parity Table (`maya-core` / `--engine core` vs `v1.2.38`)

All flags below are verified against `maya-core/q4_main.cpp`, `maya-core/python/core_registry.py`, and `serve/core_engine.py`:

| Purpose | `maya.py --engine core` / `maya-core` | Legacy `v1.2.38` Equivalent | Notes |
|---|---|---|---|
| Header inspection (JSON) | `maya-core --inspect <path> --json` | N/A (`maya-core` unified) | Header-only probe; prints `module`, `tensor_map`, `backends`; unknown arch returns `"module": null`. |
| Pack & device discovery | `maya-core --packs` / `--backends` | Per-binary build flags | Lists `cpu`, `cuda12`/`cuda13`, `hip*`, `sycl` packs and visible devices. |
| Server protocol mode | `maya-core --serve --model <path>` | `<legacy-bin> --serve ...` | Same stdin/stdout line protocol (`INFO`, `GEN`, `CANCEL`, `STAT`) used by `serve/server.py`. |
| Context length | `--max-context <N>` (alias `--ctx`) | `--ctx <N>` / `--max-context <N>` | Mapped from `ctx_max` / `max_context` in `core_registry.py`. |
| Backend selection | `--backend <cpu\|cuda\|hip\|sycl\|cuda+sycl>` | Build-time backend | Verified against `--packs` during preflight before launch. |
| GPU selection & VRAM reserve | `--gpus <ids>`, `--reserve-gb <GB>`, `--vram-reserve-mib <MiB>` | `--gpus`, `--reserve-gb` | Supports single GPU, homogeneous multi-GPU, and mixed Ampere/Blackwell rigs. |
| Layer split / placement | `--layer-split <auto\|...>` | `--layer-split` | Speed-weighted auto split across uneven cards. |
| KV cache format & streaming | `--kv <f16\|q8\|...>`, `--kv-streaming`, `--kv-resident`, `--kv-capabilities` | `--kv`, `--kv-streaming` | `--kv-capabilities` reports packed KV & streaming support as JSON. |
| Parallel slots & prompt cache | `--parallel <N>`, `--prompt-cache <N>` | `--parallel`, `--prompt-cache` | Slot isolation and `Q4RS` restore points. |
| Vision projector (`mmproj`) | `--mmproj <path>` | `--mmproj <path>` | Borrowed on-demand via `VisionLender` (`0` idle VRAM when no image is encoded). |
| Side tables (PLE / Engram) | `--ple <path>` | `--ple` / `--engram` | Streamed via `O_DIRECT` (`side_table_ram_bytes == 0` by default). |
| Drafting / MTP / DFlash | `--drafting <auto\|on\|off\|mtp\|lookup\|mtp+lookup>`, `--mtp <path>`, `--dflash <...>`, `--spec-min-p <p>` | `--drafting`, `--mtp`, `--dflash` | Exact greedy parity required (`draft-on == draft-off`). |
| Determinism / exact path | `--repeatable` | `--repeatable` | Disables fast-path rounding and expert swapping; canonical IEEE bits. |
| Prefill chunk & CPU threads | `--prefill-chunk <N\|auto>`, `--cpu-threads <N>` | `--prefill-chunk`, `--cpu-threads` | Auto-tuned per card when omitted. |
| Steering & ablation | `--ablate <path>`, `--ablate-default <on\|off>`, `--control-vector <path>`, `--cvec-mode <add\|project>`, `--cvec-dir <path>` | Same flags | Full parity with `qwen4moe` M0. |
| Profile / calibration | `--profile <path>`, `--cal-file <path>`, `--ignore-cal`, `--recalibrate` | `--profile`, `--cal-file` | Always isolate or reset expert profiles before A/B benchmarks (see Section 4). |

---

## 3. How to Add a New Plug-in Model in 4 Steps

Every model in `maya-core` is an isolated clean-room plug-in under `models/<id>/` (never `#include` files from legacy `src/<engine>/`).

### Step 1 - Create `models/<id>/manifest.json`
Define the schema-1 manifest:
- `id` (must match the directory name `models/<id>`), `display_name`, `module_abi: {"major": 1, "minor": 0}`.
- `formats` (`["gguf"]`, optionally `"fitq"`, `"exl3"`), `gguf_architecture` (exact `general.architecture` values), and `hf_model_types`.
- `capabilities` (`vision`, `mtp`, `parallel`, optional `drafter`), `hardware` (`backends`, `min_cuda_cc`), `policy` (`kv_default`, `kv_allowed`), `config_schema`, `metadata_keys`, `defaults`, `chat`, and `info_keys`.

### Step 2 - Implement `models/<id>/src/tensor_map.h` and `models/<id>/src/config.h`
- Define clean-room role IDs (e.g., `enum real_role : uint32_t`) and `parse_real_metadata(const maya_gguf_view &)`.
- Implement `bind_real_layer(const real_config &, maya_binder &)` so **100% of real checkpoint tensors bind with `unmapped_tensors == 0`**.
- Keep all dimension checks explicit (fail closed on truncated/malformed metadata or mismatched shapes).

### Step 3 - Implement `models/<id>/src/module.cpp` (Layer Recipe + Optional `*_ext`)
- Implement `Network` with `bind(...)`, `forward(maya_step *, const maya_ops_v1 &)`, and export it with:
  ```cpp
  MAYA_MODULE(Network, "<id>")
  ```
- Reuse existing `maya_ops_v1` / `maya_backend_ops_v1` structural blocks (`norm_rope_ext`, `epilogue_ext`, `kda_ext`, `mla_ext`, `msa_ext`, `swa_ext`, `hc_stream_ext`, `kv_step_ext`) wherever possible.
- If a model requires a novel fused GPU operator, add a plain POD descriptor (`maya-core/gpu/q4a_<id>.h`), portable single-source CUDA/HIP/CPU-emu device kernels (`maya-core/gpu/q4k_<id>.h` using `q4_gpu.h` and `q4_exact.h`), and a **nullable trailing** function pointer on `maya_backend_ops_v1` (preserving ABI compatibility).

### Step 4 - Register, Validate, and Verify Parity
1. Register `<id>` in:
   - `maya-core/python/core_registry.py` (`CORE_MODULE_IDS` and family mapping)
   - `maya-core/src/exec/inspect.cpp` (`in_scope_module_ids()` when promoted in-scope)
   - `models/CMakeLists.txt` (if not auto-globbed)
2. Add a CPU reference test (`tests/maya-core/test_<wave>_<id>_cpu.cpp`) and an E2E GPU vs CPU parity test in `tests/maya-core/test_e2e_gpu_models.cpp` (testing both synthetic quantized fixtures and real checkpoint `--inspect` / forward parity with `global_live_allocs() == 0`).
3. Run pre-compilation and gate checks:
   ```bash
   python3 maya-core/python/test_core_registry.py
   python3 tools/check_hip_compat.py .
   python3 tools/check_windows_portability.py
   python3 tools/qwen4/parity_inventory.py --check
   ```

---

## 4. Troubleshooting Checklist (`--inspect`, Profiles, and A/B Benchmarks)

### `--inspect` Troubleshooting
- **Returns `"module": null`:** Check `general.architecture` in the JSON output against `gguf_architecture` in `models/*/manifest.json`. Unknown architectures intentionally fail closed.
- **`tensor_map.ok: false` or `unmapped_tensors > 0`:** Verify all shards are present in the same directory (`-00001-of-0000N.gguf` through `-0000N-of-0000N.gguf`) and pass the first shard (or folder path) to `--inspect`.
- **Missing GPU backend in `backends.available`:** Run `maya-core --packs`. In split-pack builds (`MAYA_MONOLITH=OFF`), ensure `packs/<backend>/maya-backend-<backend>.so` (or `.dll`) sits next to the `maya-core` binary.
- **Directory auto-selection picked wrong file:** Pass the explicit first shard `.gguf` (or `.fitq` directory) rather than a parent directory containing multiple models or sidecar `mmproj`/`drafter` files.

### Expert Profile Reset & Isolation
- Always isolate expert routing profiles before comparing two runs or two engines so warm profiles from one run do not bias another:
  - Disable swapping/profile I/O completely for cold baseline runs:
    ```bash
    MAYA_Q4_GPU_EXPERT_SWAP=off ./build/maya-core ...
    ```
  - Or point both runs to a fresh temporary profile path (prevents reading/writing the default sidecar profile):
    ```bash
    rm -f /tmp/ab-profile.bin
    MAYA_Q4_EXPERT_PROFILE_OUT=/tmp/ab-profile.bin ./build/maya-core ...
    ```
  - For deterministic cold prompts (no KV snapshot reuse between runs), set `MAYA_Q4_NO_REUSE=1`.

### Clean A/B Benchmarking (`maya-core` vs `v1.2.38`)
1. Pin identical hardware and clocks: `CUDA_VISIBLE_DEVICES=<id>`, same `--gpus`, same `--reserve-gb` / `MAYA_Q4_GPU_VRAM_MIB`.
2. Pin identical prompt token IDs (`--prompt-ids` or fixed prompt file), identical `--max-context`, identical `--kv` format, and `--greedy` (plus `--repeatable` when checking bit-exact parity).
3. Reset/isolate expert profiles and disable prompt cache reuse (`MAYA_Q4_NO_REUSE=1`, `--prompt-cache 0`).
4. Verify **greedy token match** and **logit cosine similarity** before comparing `tok/s` - never compare throughput numbers across divergent outputs.
5. Check `side_table_ram_bytes == 0` for Engram/PLE models (`ds4`, `hy4`, `qwen4moe`) to confirm side tables stay on NVMe rather than silently inflating host RAM.
