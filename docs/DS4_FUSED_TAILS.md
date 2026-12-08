# Experimental two-tail prefill

Base `cacbe736262f938ef11fa459d006001da81006f8` (v1.1.94). Apply the fusion series to the pin before the container-orchestrator catalog seat patch. `MAYA_DS4_FUSED_TAILS=1` enables the server path. It selects two consecutive eligible readers already queued, without waiting to fill a batch. Both must be text continuations with restored KV. Each can keep a turn-start mark and the planned tail restore point. Any other interior cut uses the ordinary reader. Their combined row count must fit one chunk. The trial supports GGUF expert flow on a single GPU or a contiguous two-GPU layer split, and falls back on other paths, including tensor parallel and runtime abliteration adapters.

Each layer computes the combined dense projections and routes both tails through one expert flow. The attention and compressor kernels run separately for each tail with its own sequence buffers and positions. The two attention launches reuse the window scratch in stream order. Cross-device source rows use different staging slots. The checkpoint before the last prompt token, the head row, and the drafter taps are independent per sequence. The optional tail restore point snapshots each layer immediately before the cut row, using a separate slot for each sequence. This keeps both readers in the same expert pass. The server logs each successful fusion's request IDs, rows, flow bytes, and per-sequence start and tail mark counts. Set `MAYA_DS4_FUSED_TAILS_TRACE=1` for fallback reasons.

## Correctness test on a test seat

Run the new binary in two fresh offline starts with identical model, device order, GPU split, context, expert profile and other options. Use a fixture with four comma-separated lines: prefix A, prefix B, tail A, tail B. An optional fifth line takes two space-separated tail offsets, with `-1` for an unmarked tail (for example `212 643` for tails of 724 and 1,155 tokens). Use distinct real text, unequal positions and unequal tail lengths for the first fixture. Include a second fixture where the prefixes end at the same position, plus tails crossing sliding-window and compression-group boundaries. Set `DS4_PATH_PICK=0` in both arms if needed to ensure the separate arm uses native chunk prefill. Keep the sum of the two tail lengths within `--prefill-chunk`.

```bash
env -u MAYA_DS4_FUSED_TAILS -u DS4_FUSED_TAILS DS4_PATH_PICK=0 \
  ./maya-ds4 --pack "$PACK" --parallel 2 --dspark none --fused-tails-check inputs.ids --dump-logits separate
MAYA_DS4_FUSED_TAILS=1 DS4_PATH_PICK=0 \
  ./maya-ds4 --pack "$PACK" --parallel 2 --dspark none --fused-tails-check inputs.ids --dump-logits fused
```

Include the rig's usual layout, context and KV flags on both commands. The test emits `.A.slot` and `.B.slot`, with each sequence's rings, compressor groups, compressed KV, index rows and checkpoints. It also emits `.last.f32` and `.replay.f32` for each sequence. The replay restores the checkpoint just before that sequence's final tail token and steps it again. With interior offsets, the test also restores each marked position and emits `.mark-replay.f32` after stepping its first token. The test rejects wrong token histories, wrong positions and missing checkpoints.

Compare the slot files bytewise first. If combined GEMM shapes or expert accumulation change low bits, report differences by slot section, compare last/replayed logit drift against separate-versus-separate repeats, and inspect top-token agreement. Independently rerun fused with B's text changed at the same positions and token counts while A is fixed, then swap A and B. Each fixed sequence's KV and logits should stay within the measured repeat variation. Any cross-sequence influence outside that variation fails the check. Include drafter enabled as a separate test if that configuration will be used.

Then exercise the actual service scheduler on a test engine with two simultaneous distinct warm tails. Confirm a fusion log and both request outcomes. Cancel each request in turn while it is reading and verify the other completes and can extend its own checkpoint. Include solo, cold, and marked prompts to verify the ordinary path. Measure flow bytes and mixed-workload completions per hour using equivalent warm fixtures. Keep production slots and the deployed binary separate.
