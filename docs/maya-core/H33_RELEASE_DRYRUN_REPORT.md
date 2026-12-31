<!-- Spec: docs/maya-core/spec/contract-gates.md -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Task H33: Real End-to-End Goal-3 Pack/Module Release Dry-Run & Windows MSVC `/W4 /WX` Full-Tree Gate Report

- **Branch:** `maya-core-h33` (base: `dev/maya-core-unified-1226` @ `82122fbe`)
- **Mode:** Strictly local loopback dry-run ONLY (`127.0.0.1:0`) - **ZERO remote uploads, ZERO GitHub Releases publishing**
- **Driver:** `tools/maya_core_release_dryrun.py`
- **Verification Suite:** `tests/maya-core/test_h33_release_dryrun.py` (`python3 -W error::ResourceWarning -m unittest tests/maya-core/test_h33_release_dryrun.py -v` -> **16/16 PASS in 46.449s**, 0 `ResourceWarning`s)
- **Total Full Dry-Run + Windows MSVC Gate Runtime:** `57,477.76 ms` (`57.48 s`) - **PASS**

---

## 1. Real Built Artifacts Exercised

| Artifact | Source Path | Raw Size |
|---|---|---:|
| Engine binary (`maya-core`) | `/home/ubuntu/project-maya-core/build-cuda-pack/maya-core` | 8,301,072 bytes (7.92 MiB) |
| CUDA 13 backend pack | `/home/ubuntu/project-maya-core/build-cuda-pack/packs/cuda13/maya-backend-cuda13.so` | 99,216,048 bytes (94.62 MiB) |
| Live inference GGUF | `/home/ubuntu/project-maya-core/bench/qwen4moe/q4tiny-full.gguf` | 3,949,920 bytes (3.77 MiB) |

---

## 2. Deterministic Release Assembly & Ed25519 Signing (`v1.0.0` & `v1.1.0`)

- **Platform:** `linux-x86_64`
- **Module ABI:** `1.0` (`abi_semver = "1.0.0"`, `backend_abi_major = 1`)
- **Staging Assembly Time:** `5,803.65 ms`
- **Deterministic Zip Reproducibility:** `PASS` (identical SHA-256 across repeated builds with fixed DOS timestamp `2026-01-01 00:00:00` and sorted member order)
- **Dual Ed25519 Cross-Verification:** `PASS` (`cryptography` backend and zero-dependency pure-Python RFC 8032 verifier both verified `index-1.0.0.json` and `index.json`; ephemeral test public key `e4edda8965786137f82debde8a56110a0922dc1d114922fd99a4d7285de8cecf`)
- **Strict 6-Model Scope Enforcement:**
  - **Accepted (6):** `qwen4moe`, `ik2`, `nemochonk`, `glm53`, `ds4`, `hy4`
  - **Rejected (6):** `mm3`, `ling`, `qwen38`, `glm53-744b`, `ik2-small`, `unknown-model-xyz` (`OutOfScopeModuleError` raised prior to any disk/network activity)

### Staged Release Archives (`v1.0.0` & `v1.1.0`)

| Archive | Entries | Size (bytes) | Build (ms) | SHA-256 |
|---|---:|---:|---:|---|
| `maya-core-1.0.0-linux-x86_64.zip` | 20 | 3,767,735 | 148.01 | `e6a910a07e32d6d996c6b9863a2d3e878fe291bbfd3af48a9b8d4d2b202f8b59` |
| `maya-core-1.1.0-linux-x86_64.zip` | 20 | 3,767,735 | 145.34 | `7b6e624db9f33ae4b3ce6d4ba00296529574d8006192263aec0eb4df12ae2ed1` |
| `maya-pack-cuda13-1.0.0-linux-x86_64.zip` | 2 | 93,749,329 | 2,474.68 | `213ce00cd8091d84cd7bfe69ab30a1ad48ca38576cf2d8a89bc90cf0761a90cc` |
| `maya-pack-cuda13-1.1.0-linux-x86_64.zip` | 2 | 93,749,329 | 2,486.74 | `a8567ceed77fd97b224b7c7b489de7640b1b95edb2010f60ae6393d3ebe6e654` |
| `maya-pack-cuda12-1.0.0-linux-x86_64.zip` | 1 | 400 | 0.24 | `9fb9b1170fef3e8de3027156776650d7e2029b6f6a78c162a6dc342d6216260b` |
| `maya-pack-cuda12-1.1.0-linux-x86_64.zip` | 1 | 400 | 0.26 | `81a2a8e628b6e84aa62cb59857aeca05fd62b4569386ace72227e19efe70de89` |
| `maya-module-qwen4moe-1.0.0-linux-x86_64.zip` | 3 | 832 | 0.21 | `e77dd662a7d7bf61432327d22f7244512ceea1e7329da3cd817f71853507039f` |
| `maya-module-qwen4moe-1.1.0-linux-x86_64.zip` | 3 | 833 | 0.21 | `b2c63a49dad96dadaa074b20bfc2932c0c494ca37e6acee7243ef9abdac87358` |
| `maya-module-ik2-1.0.0-linux-x86_64.zip` | 3 | 2,061 | 0.26 | `2cc392d1070127a28f10233c63d58442dfeed884b84fe8ff49a68c2e8b4afcce` |
| `maya-module-ik2-1.1.0-linux-x86_64.zip` | 3 | 2,062 | 0.26 | `fd8047e23560a110cc01a39480d2baf70b69d4a212380332dd0f466e38feff69` |
| `maya-module-nemochonk-1.0.0-linux-x86_64.zip` | 3 | 2,024 | 0.25 | `1d9a77f10ec0a0568df1b960e5c1b02f6763605f1e0c0d71ea040b3ceb211bfb` |
| `maya-module-nemochonk-1.1.0-linux-x86_64.zip` | 3 | 2,025 | 0.24 | `66001828d601e794daa1f3adc1510e82f89539ea9b080efd3cb379cf5b1e0a42` |
| `maya-module-glm53-1.0.0-linux-x86_64.zip` | 3 | 2,350 | 0.26 | `49a2afe20c3613d786ddc299f114236c63213962fc4809a27d66898d978893b7` |
| `maya-module-glm53-1.1.0-linux-x86_64.zip` | 3 | 2,351 | 0.25 | `437e7aaa9ab7bb4e3d9fd4968739f0381b6f8df7dcc8efeac5f32f1f718151b8` |
| `maya-module-ds4-1.0.0-linux-x86_64.zip` | 3 | 2,100 | 0.25 | `bb86ba0b5e39f7d081ddd99a5a562eda725c4969753fb50c1409529f1201d13e` |
| `maya-module-ds4-1.1.0-linux-x86_64.zip` | 3 | 2,101 | 0.24 | `4cd7071f1f160323c3ad08a854575207a512ce6fed157b6646a3a7d9a57e7dd3` |
| `maya-module-hy4-1.0.0-linux-x86_64.zip` | 3 | 1,578 | 0.22 | `d5b5c5831e88c9f7bacd2cfdb52f739f5e6b5e5a10d3fdd91872f1bd25017198` |
| `maya-module-hy4-1.1.0-linux-x86_64.zip` | 3 | 1,579 | 0.23 | `9ae781476392bfe87cb974dad5b424a9b80adc64c9cedc8e861b93d889d2885e` |

*(Note: `maya-pack-cuda12-*` is staged and signed as a Pascal/Volta CC 6.0-7.0 descriptor archive in `index.json`, and is intentionally NOT co-installed alongside `cuda13` per `docs/maya-core/spec/packs.md`'s single-CUDA-pack rule.)*

---

## 3. End-to-End Lifecycle Execution Results

### 3.1 Clean Install (`v1.0.0`) & HTTP `206 Partial Content` Range Resume
- **Server:** Loopback `127.0.0.1:0` (`23` total requests served, `1` HTTP `206 Partial Content` resume verified from byte `416` on `maya-module-qwen4moe-1.0.0-linux-x86_64.zip.part`)
- **Install Time (`v1.0.0` core + `cuda13` pack + 6 modules):** `815.03 ms`
- **Atomic Pointers Verified:** `<data1>/core/current.json` -> `1.0.0`, `<data1>/modules/<id>/current.json` -> `1.0.0` for all 6 models.

### 3.2 Live Engine Hardware Discovery (`--packs --devices`) & GGUF Inspect (`--inspect --json`)
- **Installed `<data1>/core/1.0.0/maya-core --packs --devices` (`2,036.33 ms`, rc=0):**
  - `cpu`
  - `cuda13` - **9 live NVIDIA CUDA GPUs discovered**:
    - `cuda:0 NVIDIA GeForce RTX 3090`
    - `cuda:1` .. `cuda:8` `NVIDIA GeForce RTX 5060 Ti`
- **Installed `<data1>/core/1.0.0/maya-core --inspect q4tiny-full.gguf --json` (`10.14 ms`, rc=0):**
  - `architecture = "qwen4exp"`, `module.id = "qwen4moe"`, `tensor_map.ok = true` (`207/207` tensors bound), `backends.available = ["cpu", "cuda"]`.

### 3.3 Post-Install `--module-check`
- Verified engine SDK header `<data1>/core/1.0.0/include/maya/module_abi.h` (`MAYA_MODULE_ABI_MAJOR=1`, `MAYA_MODULE_ABI_MINOR=0`).
- Verified all **6/6** installed modules (`ds4`, `glm53`, `hy4`, `ik2`, `nemochonk`, `qwen4moe`) via `core_registry.Manifest.from_dict()` + ABI `1.0` compatibility + module artifact presence.

### 3.4 Live CUDA vs CPU Bit-Exact Inference (`q4tiny-full.gguf`, `--ids 1,2,3,4,5 -n 16 --greedy --repeatable`)

| Stage | Backend / Device | Timing (ms) | Generated Token IDs (16 tokens) | Bit-Exact vs CPU |
|---|---|---:|---|---|
| `v1.0.0` installed (`<data1>`) | `cpu` (reference) | 90.82 | `489,452,286,361,17,71,128,520,318,130,398,78,160,637,327,205` | Reference |
| `v1.0.0` installed (`<data1>`) | `cuda` (`--gpus 0`, RTX 3090) | 3,899.57 | `489,452,286,361,17,71,128,520,318,130,398,78,160,637,327,205` | **PASS (16/16 exact)** |
| `v1.1.0` after atomic `update` (`<data1>`) | `cuda` (`--gpus 0`, RTX 3090) | 3,543.62 | `489,452,286,361,17,71,128,520,318,130,398,78,160,637,327,205` | **PASS (16/16 exact)** |
| `v1.0.0` after `update --rollback` (`<data1>`) | `cuda` (`--gpus 0`, RTX 3090) | 3,310.17 | `489,452,286,361,17,71,128,520,318,130,398,78,160,637,327,205` | **PASS (16/16 exact)** |
| `v1.0.0` offline `setup --from` (`<data2>`) | `cuda` (`--gpus 0`, RTX 3090) | 3,259.71 | `489,452,286,361,17,71,128,520,318,130,398,78,160,637,327,205` | **PASS (16/16 exact)** |

### 3.5 Atomic `update` (`v1.0.0 -> v1.1.0`) & `update --rollback` (`v1.1.0 -> v1.0.0`)
- **`update` to `v1.1.0`:** `986.97 ms` - `<data1>/core/current.json` switched atomically to `version = "1.1.0"`, `previous_version = "1.0.0"`, live CUDA inference verified bit-exact.
- **`update --rollback` to `v1.0.0`:** `7.08 ms` - core and all 6 modules atomically rolled back (`rolled_back_from = "1.1.0"`, active `1.0.0`), live CUDA inference verified bit-exact.

### 3.6 Offline `bundle` & Zero-Network `setup --from <bundle.zip>` (`<data2>`)
- **Bundle Archive:** `maya-offline-bundle-1.0.0-linux-x86_64.zip` (`8` artifacts: core + `cuda13` pack + 6 modules, `97,542,130` bytes, created in `651.16 ms`)
- **HTTP Server State During `setup --from`:** **Completely shut down** (plus separate unit test `test_setup_from_bundle_makes_zero_network_calls` monkeypatching `urllib.request.urlopen` / `OpenerDirector.open` to assert zero network attempts)
- **Offline `setup --from` Time into `<data2>`:** `784.89 ms`
- **Post-Install Verification in `<data2>`:** `--module-check` 6/6 PASS, `--packs --devices` discovered 9 CUDA GPUs, live CUDA GPU 0 inference matched CPU bit-for-bit (`3,259.71 ms`).

### 3.7 Negative Security Verification (Fail Closed, Zero Partial Artifacts)

| Security Check | Expected Outcome | Observed Error | Leftover Artifacts | Result |
|---|---|---|---|---|
| Forged Ed25519 signature (attacker key) | Fail closed before download | `Ed25519 signature verification failed` | `[]` (none) | **PASS** |
| Tampered `index.json` payload (post-sign edit) | Fail closed before download | `Ed25519 signature verification failed` | `[]` (none) | **PASS** |
| Tampered archive SHA-256 (1-byte flip) | Fail closed before extract/promote | `SHA-256 mismatch for maya-module-qwen4moe-1.0.0-linux-x86_64.zip.part` | `[]` (none) | **PASS** |
| Tampered offline bundle archive (1-byte flip) | Fail closed before promoting core/modules | `SHA-256 mismatch for e77dd662a7d7-maya-module-qwen4moe-1.0.0-linux-x86_64.zip` | `[]` (none) | **PASS** |

---

## 4. Windows MSVC `/W4 /WX` Full-Tree Static Gate (`7/7` PASS)

### Portability Fix Applied
- `tests/maya-core/test_phase_c2_ds4_nc_v1241.cpp:42`: replaced GNU-only `__atomic_store_n(&flags[i], 7u, __ATOMIC_RELEASE)` with standard C++20 `std::atomic_ref<uint32_t>(flags[i]).store(7u, std::memory_order_release)`.
- Verified C++ compilation & execution under `g++ -std=c++20 -O2 -Wall -Wextra -Werror` (`ALL PHASE C.2 TESTS PASSED`).

### Full-Tree Cross-Platform Gate Results (`29,340.49 ms` total)

| # | Gate Command | Timing (ms) | Result | Summary |
|---:|---|---:|---|---|
| 1 | `python3 tools/check_windows_portability.py` | 872.05 | **PASS** | 0 MSVC portability findings; all 6 WDDM RTX 30/40/50 profiles `ok` |
| 2 | `python3 tools/test_port_portability.py` | 10,894.14 | **PASS** | `Ran 11 tests ... OK` (**11/11** green) |
| 3 | `python3 tools/test_win_cpu_guard.py` | 253.77 | **PASS** | `Ran 19 tests ... OK (skipped=1)` |
| 4 | `python3 tools/test_maya_winbuild.py` | 162.00 | **PASS** | `Ran 6 tests ... OK (skipped=1)` |
| 5 | `python3 tools/check_hip_compat.py` | 11,428.37 | **PASS** | Every CUDA name mapped; zero `__shared__ alignas(...)` order issues |
| 6 | `python3 tools/intel_src_pass.py --selftest` | 49.96 | **PASS** | `intel_src_pass selftest ok` |
| 7 | `python3 tools/qwen4/parity_inventory.py --check` | 5,679.81 | **PASS** | `1883 items, 115 rows; parity: clean` |
