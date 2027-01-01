<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/contract-gates.md -->

# MayaEngine interface inventory

Run `python3 tools/qwen4/parity_inventory.py --check` to check this file,
the exported names in maya-core and the implementation and test paths in the map.
After reviewing changes to the map, run the same command with `--write`.

This is a source inventory. Hardware validation is recorded separately.

## Images and vision encoders

**Command line**
`--dump-image`, `--encode-image`, `--mmproj`, `--vision`

**INFO and STAT**
`image_break`, `image_end`, `image_start`, `image_token`, `vision`, `vision_lend`, `vision_max_pixels`, `vision_merge`, `vision_min_pixels`, `vision_patch`

**Implementation**

- [maya-core/q4_main.cpp](../../maya-core/q4_main.cpp)
- [maya_app/serve/engine_process.py](../../maya_app/serve/engine_process.py)

**Tests**

- [tests/maya-core/test_h41b_engine_process_vision.py](../../tests/maya-core/test_h41b_engine_process_vision.py)

## Speculative decoding

**Command line**
`--dflash`, `--dflash-tree`, `--dfly2`, `--draft`, `--draft-floor`, `--draft-ids`, `--draft-model`, `--drafting`, `--dspark`, `--mtp`, `--mtp-mode`, `--require-mtp`, `--spec`, `--spec-min-p`

**INFO and STAT**
`draft_acc`, `draft_floor`, `draft_ms`, `draft_off`, `draft_ram_gb`, `draft_rounds`, `draft_zero`, `lookup`, `mtp`, `spec`, `spec_min_p`, `verify_ms`

**GEN**
`draft_floor`, `lookup_trust`, `spec`, `spec_adapt`, `spec_cum`, `spec_min_p`, `spec_mtp`, `spec_n_min`, `suffix_draft`

**Implementation**

- [maya-core/q4_main.cpp](../../maya-core/q4_main.cpp)
- [maya_app/serve/engine_process.py](../../maya_app/serve/engine_process.py)

**Tests**

- [tests/maya-core/test_maya_app_serve_h16.py](../../tests/maya-core/test_maya_app_serve_h16.py)
- [tests/maya-core/test_h30_maya_app_e2e.py](../../tests/maya-core/test_h30_maya_app_e2e.py)

## Cache and prefix reuse

**Command line**
`--expert-cache`, `--kv`, `--kv-capabilities`, `--kv-cold-dir`, `--kv-host-dma`, `--kv-host-register`, `--kv-kvarn-iters`, `--kv-prefetch`, `--kv-resident`, `--kv-streaming`, `--kv-tail`, `--kv-tail-tokens`, `--kv-warm-cache-mib`, `--prefix-block-tokens`, `--prefix-sharing`, `--prompt-cache`

**INFO and STAT**
`kv`, `kv_cap`

**GEN**
`cold`, `keep`, `marks`, `shared`, `tail`

**Implementation**

- [maya-core/q4_main.cpp](../../maya-core/q4_main.cpp)
- [maya_app/serve/engine_process.py](../../maya_app/serve/engine_process.py)

**Tests**

- [tests/maya-core/test_longctx_kv_harness.py](../../tests/maya-core/test_longctx_kv_harness.py)
- [tests/maya-core/test_h41k_id_slot_serve.py](../../tests/maya-core/test_h41k_id_slot_serve.py)

## Sampling and stopping

**Command line**
`--dump-logits`, `--eos`, `--greedy`, `--min-p`, `--no-stop`, `--sampler-test`, `--seed`, `--temperature`, `--top-k`, `--top-p`

**INFO and STAT**
`eos`, `logit_bias`, `logprobs`, `think_open`, `think_soft`

**GEN**
`logit_bias`, `logprobs`, `min_p`, `penalty_freq`, `penalty_last_n`, `penalty_present`, `penalty_repeat`, `seed`, `stop_ids`, `temperature`, `think_budget`, `think_dig`, `think_end`, `think_end_also`, `think_open`, `think_soft`, `think_stop`, `think_weak`, `top_k`, `top_p`

**Implementation**

- [maya-core/q4_main.cpp](../../maya-core/q4_main.cpp)
- [maya_app/serve/engine_process.py](../../maya_app/serve/engine_process.py)

**Tests**

- [tests/maya-core/test_maya_app_serve_h16.py](../../tests/maya-core/test_maya_app_serve_h16.py)
- [tests/maya-core/test_h41d_serve_resilience.py](../../tests/maya-core/test_h41d_serve_resilience.py)

## Backends and memory planning

**Command line**
`--allow-pack-v1`, `--backend`, `--backend-probe`, `--backends`, `--cal-file`, `--cpu-threads`, `--diagnostic-pack-probe`, `--engram-ram`, `--engram-table`, `--expected-build-id`, `--expected-device-id`, `--expected-module`, `--expected-module-build-id`, `--expected-pack`, `--expected-vendor`, `--gpus`, `--layer-split`, `--module-check`, `--packs`, `--plan`, `--probe`, `--profile`, `--ram-gb`, `--recalibrate`, `--shard`, `--threads`, `--vram-reserve-mib`

**INFO and STAT**
`backend`, `cpu_threads`, `device`, `disk_gb`, `expert_slots`, `experts`, `gpus`, `kernels2`, `ram_gb`, `ram_slots`, `tp_replica_gb`, `tp_shard_gb`, `tp_sharded_experts`, `trunk_ram_gb`, `vram_gb`, `vram_slots`

**GEN**
`backend`

**Implementation**

- [maya-core/q4_main.cpp](../../maya-core/q4_main.cpp)
- [maya_app/registry.py](../../maya_app/registry.py)

**Tests**

- [tests/maya-core/test_maya_app_h14.py](../../tests/maya-core/test_maya_app_h14.py)
- [tests/maya-core/test_h30_maya_app_e2e.py](../../tests/maya-core/test_h30_maya_app_e2e.py)

## Serving and context

**Command line**
`--context`, `--ctx`, `--max-context`, `--parallel`, `--prefill`, `--prefill-chunk`, `--reserve-gb`, `--serve`

**INFO and STAT**
`context`, `engine`, `engine_kind`, `ms_tok`, `starts`, `tok_s`, `watchdog_s`

**GEN**
`engine`, `host`, `id_slot`, `slot`, `starts`

**Implementation**

- [maya-core/q4_main.cpp](../../maya-core/q4_main.cpp)
- [maya_app/serve/http_server.py](../../maya_app/serve/http_server.py)

**Tests**

- [tests/maya-core/test_maya_app_serve_h16.py](../../tests/maya-core/test_maya_app_serve_h16.py)
- [tests/maya-core/test_h41k_id_slot_serve.py](../../tests/maya-core/test_h41k_id_slot_serve.py)

## Inspection and evaluation

**Command line**
`--ablate`, `--ablate-default`, `--ablate-layer`, `--ablate-scale`, `--bench-lane`, `--check-file`, `--control-vector`, `--control-vector-layer-range`, `--control-vector-scaled`, `--cvec-dir`, `--cvec-mode`, `--exact-suite`, `--headers-only`, `--info`, `--inspect`, `--json`, `--kld`, `--kld-save`, `--kld-tokens`, `--kld-topk`, `--manifest`, `--ppl`, `--verify-planted-faults`

**INFO and STAT**
`ablate`, `ablate_default`, `cvec`

**GEN**
`ablate`, `cvec`

**Implementation**

- [maya-core/q4_main.cpp](../../maya-core/q4_main.cpp)

**Tests**

- [tests/maya-core/test_check_file.cpp](../../tests/maya-core/test_check_file.cpp)
- [tests/maya-core/test_golden.py](../../tests/maya-core/test_golden.py)

## Model selection and runtime options

**Command line**
`--chunks`, `--config`, `--gguf`, `--help`, `--ids`, `--ignore-cal`, `--k`, `--licence`, `--license`, `--model`, `--model-bytes`, `--n-predict`, `--parts`, `--parts-check`, `--ple`, `--print-text`, `--prompt-ids`, `--quant`, `--repeatable`, `--size`, `--template`, `--tokens`, `--v`, `--version`

**INFO and STAT**
`arch`, `capture`, `dense8`, `fast_entries`, `fast_mask`, `path`

**GEN**
`model`

**Implementation**

- [maya-core/q4_main.cpp](../../maya-core/q4_main.cpp)
- [maya_app/cli.py](../../maya_app/cli.py)

**Tests**

- [tests/maya-core/test_h41e_cli_forwarding.py](../../tests/maya-core/test_h41e_cli_forwarding.py)
- [tests/maya-core/test_h30_maya_app_e2e.py](../../tests/maya-core/test_h30_maya_app_e2e.py)

## MongrelKV external memory page hydration

**Command line**
`--enable-mongrel-kv-dir`, `--mongrel-kv-allow-inline`, `--mongrel-kv-base-fingerprint`, `--mongrel-kv-expected-oscar-rv-folded`, `--mongrel-kv-hmac-key-file`, `--mongrel-kv-max-inline-bytes`, `--mongrel-kv-require-base-fingerprint`, `--mongrel-kv-require-system-prompt-sha256`, `--mongrel-kv-system-prompt-sha256`

**INFO and STAT**
`mongrel_kv`, `mongrel_kv_formats`

**GEN**
`cache_salt`, `mongrel_kv_b64`, `mongrel_kv_crc32`, `mongrel_kv_path`, `mongrel_kv_pos_offset`, `mongrel_kv_sha256`, `mongrel_kv_tenant`

**Implementation**

- [maya-core/q4_mongrelkv.cpp](../../maya-core/q4_mongrelkv.cpp)
- [maya-core/q4_serve.cpp](../../maya-core/q4_serve.cpp)
- [maya_app/serve/mongrelkv.py](../../maya_app/serve/mongrelkv.py)

**Tests**

- [tests/maya-core/test_mongrelkv.cpp](../../tests/maya-core/test_mongrelkv.cpp)
- [tests/maya-core/test_mongrelkv.py](../../tests/maya-core/test_mongrelkv.py)
