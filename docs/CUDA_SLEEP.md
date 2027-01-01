# CUDA sleep controls

Start the HTTP application with `--enable-cuda-sleep` and an explicit CUDA backend
(`cuda`, `cuda12` or `cuda13`). The default is off. This Linux-only application
feature uses NVIDIA's CUDA driver checkpoint APIs; it does not change the native
engine or require an external checkpoint utility. The installed driver must expose
`cuCheckpointProcessGetState`, `Lock`, `Checkpoint`, `Restore` and `Unlock`.
The [NVIDIA CUDA Driver API](https://docs.nvidia.com/cuda/archive/13.1.0/cuda-driver-api/group__CUDA__CHECKPOINT.html)
describes hardware and driver restrictions.

The controller copies the owned child's CUDA state to host RAM and releases its
GPU allocations. The same child, native KV cache and application state remain
alive. Reserve enough host RAM for the GPU state. Restore uses the original GPUs;
GPU remapping, disk storage, CPU process checkpointing, crash recovery of KV, and
automatic idle sleep or wake are outside this feature.

## HTTP

The existing model-control policy applies: valid bound Host/port, a dedicated
control API key (`X-Maya-Control-Key` or bearer), or an authenticated local control
session with CSRF. Browser requests must be same-origin. An inference API key
alone does not authorize these controls. Keep the service on loopback.

| Request | Successful result |
| --- | --- |
| `POST /sleep` | Checkpoint an idle child. Repeated sleep is idempotent. |
| `POST /wake` | Restore and unlock that child. Repeated wake is idempotent. |
| `GET /sleep/status` | Read `enabled`, `sleeping`, driver `state`, lifecycle `phase`, `pid` and `last_error`. |

POST accepts an empty body or `{}`. Disabled endpoints return 404 after control
authorization. Successful transitions return HTTP 200 with `ok:true` plus the
status fields. Active requests, preprocessing, queued native slot submissions,
resumable workers (including detached workers) and other lifecycle transitions
cause HTTP 409. No active request is cancelled to make sleep succeed. New
inference and token-count requests return 409 while sleeping or uncertain.
With this opt-in enabled, model unload/switch also reject active admitted requests
instead of waiting for their drain while holding the lifecycle lock.

A successful sleep reports `phase:"sleeping"`, `state:"checkpointed"`,
`sleeping:true`. `/health` reports `status:"sleeping"` and `model_loaded:false`;
`running:true` means the retained operating-system child is still alive.
A successful wake reports `phase:"ready"`, `state:"running"`, `sleeping:false`.
`state` is the last verified driver observation, not a live external-driver probe;
external checkpoint tools must not manipulate this child concurrently.

## Failure and recovery

Driver failures return 503 with a status snapshot. An unsuccessful checkpoint
that leaves CUDA locked attempts to unlock it. If the driver confirms RUNNING,
admission reopens. A retained CHECKPOINTED state, failed unlock, failed process
state or unreadable state keeps admission closed (`phase:"sleep_error"`).
`state:"checkpointed"` with `sleeping:false` means the transition failed, not that
the GPU is ready. Inspect `state` and `phase`, then retry `POST /wake`; a failed
restore never cold-loads a new engine over retained state.

Use `/wake` before `/models/load`, `/models/unload` or model switching. These return
409 while a checkpoint owner remains alive. If that child exited or was replaced, status reports `sleep_error`,
`sleeping:false`, `pid:null`, and `state:"owner_exited"` or `"owner_changed"`.
Its checkpoint cannot be used for a replacement child; explicit unload/load can
recover a fresh runtime. Ordinary inference never
implicitly recovers a dead checkpoint owner. Shutdown serializes against driver
operations and terminates the owned child; it does not preserve state across a
server restart. Direct low-level native commands are blocked during suspension,
and child start/restart cannot bypass sleep.

Only CUDA is implemented. CPU, Metal, HIP/ROCm and SYCL continue to use their normal
lifecycle; opting into sleep for these backends fails without checkpointing them.
