# DeepSeek: one HIP lead, multiple CUDA expert helpers

## Scope

Start from Maya v1.1.74, commit `fd601f2988aaacc0d3e39feec41a765912810a9c`, on branch `multi-helper`. Target 116: one RX 7900 XTX lead with Tesla T10 helpers. Keep production binaries/configs and the IQ2_XXS/DSpark pack untouched.

The XTX owns all trunk layers, attention, the KV cache, the router and output head, sampling, and DSpark. A T10 owns **expert weights only**. It receives selected token activations and expert IDs, computes weighted MoE contributions, and returns partial sums. CPU/RAM/SSD remain the fallback for unassigned experts. “Cold” here means **not resident on the XTX**; prioritize the most expensive or frequently used misses within that set, not the rarest experts. Ship no cross-vendor device pointers.

Start text-only, one conversation, 32K context, drafting disabled for parity. A 512K context is a separate milestone: measure dense weights, KV, work buffers and VRAM reserve on the XTX before promising it. Measure sessions with and without DSpark later. Parallel serving and persistent slots are not part of this prototype.

## Implementation

1. **Establish baselines.** Use the same pack, expert profile, context and sampling. Compare the XTX alone with the stock one-T10 expert helper, then with the existing layer split. Determine whether the XTX can load the full dense trunk at the intended context, which experts spill, and how much DDR4/SSD work remains. Record a fixed lead VRAM/placement for CPU-vs-helper comparisons.
2. **Make the existing helper transport composable.** Start in `src/ds4/ds4_rhelper.inc`; today `rh_reqs()` and `rhelper_serve()` require one device, and `rh_push()` and the response functions share one queue and one result area. Keep each CUDA worker single-device, with a separate versioned shared-memory channel and process. Add lead-side per-helper channel state (queue, completion sequence, buffers, health) and one `(layer, expert) → owner` map. Handshake checks model/pack identity, quant layout and tensor shape; each worker advertises what actually loaded. Apply release/acquire publication for coherent host metadata, use explicit GPU copy completion before publishing results, and bound waits and queue capacity. Preserve the current one-helper path by default.
3. **Make placement exclusive.** Extend the experts-only worker placement in `src/ds4/ds4_model.cu` to accept an allowlist. After the lead's actual VRAM placement is known, assign eligible nonresident experts to one helper each, subject to VRAM budgets (including scratch and reserve). Weight the assignment by routed hits and avoid concentrating a layer's hottest misses on a single card. Keep the expert pack accessible to the lead so it can still compute an assigned expert on timeout. Initially use 1 then 2 switch-local T10s; add the remaining switch-local cards and evaluate the root-port x4 T10 last.
4. **Implement decode fan-out first.** In `src/ds4/ds4_model.cu` and `ds4_rhelper.inc`, partition the router's selected picks by owner; send a token row at most once to each helper that needs it with the corresponding IDs and gate weights. Dispatch only nonempty jobs, overlap with the lead's resident experts and CPU fallback, then combine weighted sums in a stable order before the layer's residual update. Start with pinned host staging and a host-side timed join, not a device-side spin that can hang. Match responses by generation/layer/slot; when a helper dies or overshoots its deadline, compute just that helper's picks on the fallback path and reject late replies so they cannot be double-added.
5. **Extend chunked prefill after decode is correct.** Adapt `rh_p_out`, `rh_p_push`, and `rh_p_join` to give each helper only its per-expert rows. Use bounded double-buffered host staging; keep the existing lead/CPU path for unassigned rows and spill work the helpers cannot finish. Measure copying plus join time at each stage and avoid a global “wait for all GPUs” when only some have work.
6. **Add an opt-in launcher.** Extend `serve/mixed_gpus.py` with a separate expert-pool layout and ordered CUDA UUIDs, one private mapping per worker, independent logs, and clean child teardown on startup failure and shutdown. Isolate config, calibration, profiling and build outputs from production. Do not modify the proven HIP-front/CUDA-tail layer-split presets.

## Verification and decision

- Unit-test placement exclusivity, capacity limits, empty jobs, stale sequence rejection, skipped workers, and fallback without double-counting. Compare real MoE partial sums and greedy logits/tokens against the XTX+CPU path; allow floating point tolerance where appropriate. Test helper exit/timeout, cancellation, restart and teardown.
- On 116 benchmark 0/1/2/6/7 helpers where feasible; hold prompt, real uncached token count, XTX expert placement, context, and DSpark constant. Use both the synthetic API prefill test and the OpenCode session workload; distinguish warm prefix reuse from cold prefill.
- Report prefill tok/s, TTFT, decode tok/s, round latency with and without DSpark, per-helper work/bytes/wait time, CPU/SSD expert share, and VRAM/RAM headroom. Test 512K fit separately and exercise a 256K input only after 32K is stable.
- Go beyond two helpers only if the result is correct, worker failure is bounded, and offloading the same nonresident picks beats the DDR4 path. More VRAM doesn't justify a larger pool if per-layer transfers and joins erase the gain.

## Decode prototype

`tools/ds4/run-expert-pool.py` starts one CUDA process per selected T10. Its
`DS4_RHELPER_SHARD=INDEX/COUNT/SKIP` excludes the first `SKIP` experts per layer
by routing profile and spreads the rest across workers. This is a cheap preload
heuristic, not a placement optimizer: the lead negotiates final ownership from
the actual advertised worker tables and its own resident experts. Unassigned
picks and timed-out decode work stay on the normal CPU path.

Bulk prefill uses the same workers and placement. For a chunk on the expert
streaming path, the lead compacts the token rows each worker needs, sends
per-worker expert masks, and merges returned weighted sums. Only completed
expert slots are skipped in the lead's stream. A worker has one in-flight prompt
mailbox; a timed-out worker is quarantined so it can't write into a reused slot.
The launcher enables this path by default. `--decode-only` disables just bulk
offload for comparison. Non-streaming and very short chunks use the normal path.
The worker uses a separate LRU in its prompt expert ring to accept additional
nonresident picks. `--prefill-swap 4` allows up to four such expert slots per
layer chunk per worker (`0` disables swapping). Static decode residency is
unchanged. `--prefill-wire f16` optionally halves activation and result traffic
at the cost of additional rounding; compare outputs before enabling it by
default.

On 116, with isolated binaries in `build-hip/maya-ds4` and `build-cuda/maya-ds4`:

```sh
../project-maya/.venv/bin/python tools/ds4/run-expert-pool.py \
    --helpers 1,6 --state state/two-t10
# In another terminal:
python3 tools/ds4/check-expert-pool.py state/two-t10 --expect-workers 2 --expect-prefill
```

For a fair OpenCode comparison, run the existing seven-T10 HIP-front preset
and the new pool consecutively on port 8090. Use the same session, make the
benchmark the first request to each fresh engine, and match context and DSpark.
Use `session_benchmark.py --log` to select the correct engine log; do not
attribute a cached prompt to full prefill.

## Experimental shared pool with multiple HIP heads

`--hip-heads 0,1` selects two HIP GPUs; omit it to keep the original XTX
selection on 116. Maya's existing layer placement assigns trunk layers and KV
state to the heads and pipelines prompt chunks across them. There is one helper
list and one residency map, with no head-to-helper assignment.

The web Monitor gives the selected CUDA workers their own GPU card. The
workers' VRAM, load, power, and temperature come from NVML; the worker segment
shows memory held by the worker process, not just expert weights. “Where the
experts live” uses the lead's assigned, non-overlapping resident expert counts
and weight bytes, not NVML memory use. RAM and model files can back both the
CUDA workers and unassigned experts, so they are not separate residency tiers.

The scheduler keeps resident picks on the layer's head and prefers resident
helper experts for the remaining picks. During multi-head prefill it can
dispatch misses to any healthy helper with swap capacity, favoring the
shortest queue and then the lightest assigned batch. Busy, unassigned, or
timed-out jobs fall back to the layer's head. In decode, the shared host
service uses resident helper experts and keeps the existing CPU fallback.
A head does not execute another head's layers or borrow its KV state.

Workers serialize jobs in a bounded queue with a separate prompt mailbox for
each head. Rebuild both binaries together: the expert-pool shared-memory
protocol has changed. Shared-memory and pinned staging usage grow with the
head and helper counts. Use a fresh state directory without `--kv-dir`.

On 116, use `--hip-heads 0,1 --helpers auto` to select both XTXs and all
detected T10s. Both heads offloaded prompt work in the
[512K OpenCode benchmark](DS4_EXPERT_POOL_BENCHMARKS.md). Greedy parity
against no helpers and forced worker-failure recovery remain to be tested.
