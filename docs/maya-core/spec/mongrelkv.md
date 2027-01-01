<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/mongrelkv.md -->
# MongrelKV v1/v2 and MHSP hybrid-state hydration

## Overview

`maya-core` and `maya_app` support opt-in binary memory page hydration using the
MongrelKV wire formats:

- **MKKV v1/v2**: sparse global-layer KV pages (including uniform v1, per-layer
  mixed-precision v2 with header `quant_id = 0xFF`, `scope_id = 8`
  `generic_global` covering arbitrary full-attention layer sets, and
  `scope_id = 9` `generic_mla` K-only latent pages).
- **MHSP v1/v2**: full-prefix hybrid state snapshots for Qwen4-architecture
  models carrying GDN recurrent states (FP32 in v1; INT8-G32 or BF16 in v2),
  GDN convolution histories, QSA KV caches (`F16` or `Q8_0`), indexer rings and
  pooled keys, PLE convolution state, token history (`tok_hist`), and
  `last_h_nextn`.
- **CHSP v1/v2**: Cascade hybrid state snapshots, strictly validated for framing,
  integrity, and numeric finiteness, then rejected fail-closed with
  `unsupported_architecture` on non-Cascade engines.

The C++ engine (`maya-core/q4_mongrelkv.{h,cpp}`) consumes the canonical
single-header `<mongrelkv.h>` library directly (controlled by CMake option
`Q4_ENABLE_MONGRELKV`, default `ON`, cleanly buildable when `OFF` with
fail-closed runtime stubs). The HTTP serving layer (`maya_app/serve/mongrelkv.py`)
implements zero-dequant metadata validation, confined disk reads, canonical
manifest HMAC-SHA256 verification, and tenant-partitioned page caching using
only the Python standard library.

## Opt-in policy and zero-overhead default

MongrelKV is disabled by default in both `maya-core` and `maya_app`:

- Disk loading requires one or more explicit `--enable-mongrel-kv-dir <DIR>`
  allowlist directories.
- Inline base64 payloads require `--mongrel-kv-allow-inline` and are capped by
  `--mongrel-kv-max-inline-bytes` (up to `256 MiB`).
- When neither allowlist directories nor inline payloads are enabled, standard
  requests pay zero overhead and any request carrying `mongrel_kv_*` parameters
  fails closed.
- Building with `-DQ4_ENABLE_MONGRELKV=OFF` omits `<mongrelkv.h>` and
  `q4_mongrelkv.cpp`, rejects `--enable-mongrel-kv-dir` / `--mongrel-kv-*` CLI
  options at startup, and fails closed on any `mongrel_kv_*` `GEN` key.

## Security and isolation invariants

1. **Confined file loading**: disk reads walk path components under each
   allowlisted root via descriptor-pinned `openat(..., O_NOFOLLOW | O_DIRECTORY)`
   and leaf `O_RDONLY | O_NOFOLLOW | O_NONBLOCK` + `fstat(S_ISREG)`, preventing
   symlink escapes, path traversal, root/intermediate TOCTOU swaps, and FIFO
   blocking. HMAC key files (`--mongrel-kv-hmac-key-file`) are loaded via
   `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` and capped at 4096 bytes.
2. **Closed-schema manifest & integrity verification**: optional or mandatory
   sidecar manifests (`<page>.manifest.json` or `<stem>.manifest.json`, <= 4 MiB)
   reject unknown or duplicate JSON keys, verify constant-time SHA-256 / CRC32 /
   optional HMAC-SHA256, and enforce optional expectations for
   `system_prompt_sha256`, `base_fingerprint.vo_basis_sha256`,
   `base_fingerprint.is_oscar_rv_folded`, and hybrid envelope fingerprints.
3. **Cryptographic prefix-cache isolation (`cache_salt`)**:
   - Every hydrated page binds an isolation salt
     `mongrelkv:<SHA256("mongrelkv:salt_v1:" || tenant_id || "\0" || le32(pos_offset) || "\0" || system_prompt_sha256 || "\0" || base_fingerprint || ("\0" || page_sha256)*)>`.
   - Any caller-supplied standard `cache_salt` beginning with `mongrelkv:` is
     escaped to `standard:<salt>` so standard requests can never spoof a
     MongrelKV partition.
   - Standard `convo::prepare`, `--parallel` slot selection, `keep=0` ephemeral
     forks, Q4CV disk slot persistence, and cross-slot `PrefixBlockPool`
     (`prefix_sharing`) never reuse, attach, park, persist, or share KV state
     across different `cache_salt` partitions or between standard and
     MongrelKV-isolated slots.
4. **Two-phase atomic hydration & prior-tenant scrubbing**:
   - Wire decoding, numeric finiteness checks, decompression-bomb bounds
     (<= `256 MiB` wire and expanded FP32), geometry checks, mandatory global
     layer coverage (including `scope_id = 8` `generic_global`), FP64 RoPE
     rebasing (`delta_pos = pos_offset - captured_token_origin`, rejecting
     non-zero `delta_pos` when K-norm follows RoPE or YaRN `ext_factor != 0`),
     and MHSP-to-Q4RS translation all complete before mutating any live cache
     or backend sequence.
   - Cross-tenant or context-switching MKKV hydration scrubs prior-tenant data
     across every layer's full capacity (both global and omitted local SWA
     layers) and records SWA skip spans so attention never dilutes softmax over
     unpopulated positions.
5. **Bounded F5-accounted caches**:
   - Hydrated Q4RS translation cache in `q4_mongrelkv.cpp` is thread-safe,
     LRU-evicting, keyed by tenant + digest + geometry + kv_type + mtp, and
     bounded by default to `256 MiB` / `16` entries (`MAYA_MONGRELKV_HYDRATED_CACHE_MB`,
     `MAYA_MONGRELKV_HYDRATED_CACHE_ENTRIES`), re-checking per-request envelope
     fingerprints and `n_ctx` on every cache hit.
   - HTTP page store (`MongrelKVPageStore`) and disk verification cache enforce
     strict byte/entry ceilings including per-entry metadata accounting.
6. **Fail-closed request constraints**:
   - Requests carrying MongrelKV fields fail closed if thinking/reasoning modes
     or multimodal media inputs are requested, or if the active engine does not
     advertise `INFO mongrel_kv=1`.

## Stdio protocol and HTTP integration

- `maya-core --serve` advertises `INFO mongrel_kv=1 mongrel_kv_formats=mhsp_v1,mhsp_v2`
  when enabled and parses `GEN` keys `mongrel_kv_path`, `mongrel_kv_b64`,
  `mongrel_kv_pos_offset`, `mongrel_kv_tenant`, `mongrel_kv_crc32`,
  `mongrel_kv_sha256`, and `cache_salt`.
- `maya_app` exposes `--enable-mongrel-kv-dir` and `--mongrel-kv-*` flags on
  `maya serve`, forwards them to `maya-core --serve`, validates requests in
  `maya_app/serve/mongrelkv.py` on `/v1/chat/completions` and `/v1/messages`,
  and emits sanitized `GEN` keys via `GenerationRequest.extra_params`.
