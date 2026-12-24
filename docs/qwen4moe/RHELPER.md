# Qwen4 cold helper transport

`src/qwen4moe/q4_rhelper.h` is an original, Qwen-owned synchronous transport.
It implements only the cold path consumed by the Qwen4 backend. No sibling
transport, graph-pass scheduler, promotion policy, profile allocator, or
GPU-mapped host publication is imported or used.

## Compatibility and scope

The wire version is **5**, deliberately incompatible with versions 3 and 4.
Rebuild **both** processes from this revision; a mismatched family,
version, header extent, model geometry, or object extent is refused before a
helper gets data views. This is a local IPC ABI, not a network protocol: it
requires 64-bit little-endian Linux, lock-free 32/64-bit atomics and matching
peer builds. Geometry validation alone is not model-weight identity: both peers
must independently build and compare the measured asset/selection/execution
manifest and complete a mutual acknowledgement before the helper GPU factory.
The name is private to one
lead/helper pair under the same OS user, not an untrusted-user security boundary.

The feature remains off by default. In addition to a lead/helper role flag (or
its environment fallback), both peers require `MAYA_Q4_RHELPER_VERITY=1` and
the restricted identity/execution contract below. `auto` and `cold` select cold
placement; hot mode remains rejected.
No external helper supervisor, service, or GPU ownership policy is changed.

## Checked region

A checked arena assigns cache-line-aligned sections to the header, 64 job
records, two ownership masks, an integration-required (cold-unused) expert-order
array, and two sets of tensors. Each mask has
`(n_layer + has_mtp) * n_exp` bytes. Every tensor set holds:

- input and output: `max_T * L` float32 values each;
- selection: `max_T * k` signed 32-bit expert IDs;
- routing weights: `max_T * k` float32 values.

All multiplication, alignment, and extent addition is checked. Geometry is
bounded and flattened kernel indices must fit signed 32 bits. The helper
recomputes the complete layout from validated immutable geometry, then requires
both the declared and actual object size to equal that layout before mapping
the payload. The header has no process-local pointer or native `size_t` field.

The lead allocates the backing pages before initialization: insufficient shared
memory is a startup error rather than a deferred SIGBUS. The mapping owns its
file descriptor and is noncopyable. Close is idempotent and resets all views.
A live lead holds an exclusive advisory lock; another live lead cannot take its
name. An abandoned object can be reclaimed. Teardown unlinks only the inode
that the owner opened, so an older destructor cannot remove a new generation.
A helper atomically claims its generation once. Reattachment after a job or a
helper exit is refused; recovery requires a fresh lead generation.

## Publication and completion

1. Header construction ends with a release store to `initialized`. The helper
   compares the lead's identity manifest, publishes its own with `identity_ready`,
   and waits for the lead's independent comparison and `identity_accepted` before
   constructing its GPU backend. Ownership masks use `bits_ready`, `helper_ready` and `lead_ready`
   release/acquire handshake. The backend checks the exact complement.
2. The lead publishes exactly one in-flight request after its synchronous host
   copies. Sequence numbers start at 1. Job record index is `(seq-1) % 64` and
   tensor slot is `(seq-1) % 2`; `job_seq` is release-published.
3. The helper acquire-loads `job_seq` and requires **exactly** its next sequence.
   Skipped, zero or wrapping generations, bad layer/token extents, wrong data
   slots, completion-only flags and promotion commands are rejected. Router IDs
   must be in range before GPU dispatch. Prefill is the only supported input
   flag. The weighted output remains a per-token sum over helper-held picks.
4. A no-hit job writes zero output and sets the completion-only ZeroOut flag.
   Output and monitoring counters precede the helper's release `done_seq`.
   The lead accepts only the exact completion from a non-dead helper; a future
   completion is a protocol failure, not success.
5. The existing per-job deadline and drive-tier recomputation remain in the
   forward integration. Quit/dead state cancels the pair. Lead teardown publishes
   quit; helper teardown publishes dead so its caller can fall back. The
   transport does not promise same-request reattachment or kill detection
   without the caller's deadline.

## Offline validation and missing hardware coverage

`tests/qwen4moe/test_rhelper_transport.cpp` exercises checked layouts and overflow,
MTP masks, schema/model/size rejection, name and ownership rules, exact sequence
and acknowledgement classification, cancellation, stale-region reclamation and
RAII cleanup. A real forked helper exchanges 130 synthetic weighted-sum jobs,
including decode/prefill sizes, zero-hit outputs and both ring/slot wraparounds.
It does not load a model or use a GPU. The test is discovered by the existing
standalone Qwen4 CMake test glob; non-Linux runs are explicitly skipped.

CPU tests and cross-backend source checks are not GPU numerical parity tests.
CUDA, HIP, Intel SYCL and Apple Metal hardware parity, feature-off inference
parity, real decode/prefill before/after throughput, and helper failure during a
real request remain **needs maintainer coverage**. No hardware speed or
production-readiness claim follows from the synthetic IPC checks.
## Identity prototype: review-only restrictions

This isolated candidate uses wire v5 and a
two-way model-proof barrier. The helper publishes its measured manifest; the
lead independently compares and acknowledges it **before the helper GPU factory**.
Old wire versions and missing/unsupported proofs cannot attach.

Explicit opt-in is `MAYA_Q4_RHELPER_VERITY=1`. This does **not** enable fs-verity.
The caller must supply an already protected, single GGUF with embedded assets.
The exact retained FD is measured before mapping/parsing. There is no pathname
fingerprint or content-sampling substitute. Initial supported execution is
`qwen4exp`, F32 routed experts with **fused gate/up**, `--repeatable --drafting off --parallel 1`, cold
mode, `MAYA_Q4_GPU_EXPERTS_RAM=0`, one helper device and one lead device. FITQ,
external PLE/MTP, split GGUF, active MTP, separate gate/up, mixed/quantized routed tensors, explicit
layer splits/hot orders, RAM lanes and unsupported geometry are refused. Protected embedded
MTP bytes are covered by asset identity but are not selected in this contract.

Lead refusals use ordinary local execution unless `MAYA_Q4_RHELPER_STRICT=1`;
serve mode always rejects. No helper identity option changes feature-off behavior.
No production assets, configuration or GPU/service state were changed to test this.

The helper planner preserves `max(requested reserve, scratch requirement)`:
`--reserve-gb` is a floor, and scratch requires `512 MiB + max_T * 256 KiB`.
Default or smaller requested reserves cannot reduce that scratch floor; a larger
requested reserve is not overwritten. A reserve list follows engine order: the
singleton helper uses entry 0 even for physical `--gpus 1`. Multiple entries are
rejected before IPC or GPU construction, not silently truncated. The scratch-adjusted
floor is written to both scalar and vector options so an older list value cannot
override it. Explicit singleton selection is retained; an omitted selection defaults
to runtime-local device 0, never all visible devices.

The proof establishes equality of immutable model bytes and the resolved routed
tensor selection/geometry under versioned execution semantics. It is not model
authenticity, executable attestation or protection against a malicious same-UID
peer/kernel. CPU emulation is not native cross-vendor hardware qualification.
Low-level transport tests can exercise broader geometry without authorizing
FITQ/RAM/MTP helper execution in this prototype.
