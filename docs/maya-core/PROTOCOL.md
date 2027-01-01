# Project Maya - qwen4moe
<!-- Spec: docs/maya-core/spec/modules.md -->

**PROTOCOL.md - the stdio protocol between Maya's server and an engine process, as the server sees it.** What
`maya-core --serve` must speak so that `serve/server.py` can run it like its other engines.

Written from the Python side only (serve/*.py, maya.py, tools/*.py, the fake engines in serve/, docs/); no engine
source was read. Every rule cites where the server or a tool writes or reads it: `server.py:N` is `serve/server.py`
line N, other files are named in full. "The engine client" is the class at server.py:1152 that owns the engine
process. MUST / SHOULD / MAY as in RFC 2119. "Day one" is Step 5 of docs/QWEN4MOE_PLAN.md (the CPU path); "later" is
the rest of the plan's section 3. Section 10 lists the day-one subset and the proposed argv; section 11 is the
checklist `serve/test_qwen4moe_contract.py` follows.

## 0. Ground rules

- **The engine never tokenizes.** The server sends token ids and reads token ids (server.py:1153-1154, 1757-1761).
  Special ids come from the request's keys (`think_end=`, `logit_bias=`) or from the GGUF's metadata (the end ids,
  section 4.4).
- **Lines.** One message per line, UTF-8 (in practice ASCII), ended by `\n`. The server writes in text mode
  (server.py:1178-1179: `text=True, encoding="utf-8", bufsize=1`); Python's text mode on Windows turns `\n` into
  `\r\n`, so the engine MUST strip a trailing `\r` from every line it reads. The engine writes `\n`. A GEN line
  carries the whole prompt (section 3): a 262,144-token prompt is about 1.8 MB on one line, so the line reader MUST
  NOT have a fixed limit.
- **Fields** are separated by one space. The server splits on any whitespace (`line.split()`) and tells a line's type
  by its prefix: `T `, `LP `, `PP `, `DP `, `STAT `, `NOTE `, `INFO `, `VRAM `, `END `, `DONE`, `ERR`, `READY`
  (server.py:1198-1217, 1795-1840).
- **Flushing.** The engine MUST flush stdout after every line (the server waits on each line with a timeout:
  server.py:1775, 1983) and SHOULD keep stderr unbuffered (the server reads the log while the engine starts:
  server.py:1091-1149; and right after READY: server.py:1239-1240).
- **Numbers.** Integers in decimal. Floats in plain decimal (`812.5`); the server parses them with Python's `float()`,
  which also takes exponents, never write `nan` or `inf`.
- **stdout is the protocol only.** Everything else goes to stderr (the log, section 9). Before READY the server
  ignores an unknown line (server.py:1198-1217); after READY an unknown line is ignored too, except that a line
  between a T and its LP makes the server pass the token on without its log-probabilities (server.py:1795-1797).

## 1. Process and start-up

### 1.1 The command line the server runs

- `maya-core --version` prints two lines, `maya-core <version>` and then its Apache-2.0 / NOTICE attribution line
  (`MayaEngine (maya-core) by Peasant Smith / Project Maya - https://github.com/mw00/MayaEngine (Apache-2.0; see NOTICE)`);
  `--help` (also `-h`) prints the usage: how the engine is run and its flags, followed by that attribution line;
  `--licence` (also the American spelling `--license`) prints the engine's licence in full (unmodified Apache License,
  Version 2.0 from `maya-core/LICENSE`) followed by root `NOTICE`. Each exits 0 and writes nothing to stderr, needing
  no model (q4_main.cpp; the contract tests run them).
- `Popen([exe, "--serve", *args], cwd=cwd, stdin=PIPE, stdout=PIPE, stderr=<log>, text=True, encoding="utf-8",
  bufsize=1, env=env)` (server.py:1178-1179). `<log>` is the config's `"log"` file opened for append, or DEVNULL
  without one (server.py:1169-1170). The command is kept for restarts (server.py:1166, 1438-1470).
- `args` is `engine_args(cfg)` (server.py:2594-2618): the config's `"args"` list, plus `--layer-split auto` (or the
  config's `"layer_split"`) when the config names more than one GPU and its family (serve/models.py:153-155) is not
  `ik2` or `ling` (server.py:2599-2600), with `--parallel N` lowered to `MAYA_PAR_MAX` when that is set
  (server.py:2601-2617). maya.py starts engines the same way for --bench / --report (maya.py:6503, 8066, 8179,
  12207). Qwen4 has its own `qwen4moe` family and accepts `--layer-split auto` with multiple GPUs.
- Flags: a flag given twice (or under two of its names) takes the last value; every value is the next argument
  (`--max-context 8192`, not `--max-context=8192`, as every config and test writes them).
- Setup writes the config's args with `--serve` first (Ling: maya.py:13203), so **the engine sees `--serve` twice**
  and MUST accept a repeated `--serve`.
- A context change from the dashboard rewrites `--max-context N` (appended when absent; `--ctx` is rewritten only for
  an exe whose name starts with `maya-ling`, so a qwen4moe config holding `--ctx` gets `--max-context N` appended after
  it: the later flag MUST win) and starts the engine again (`Service.set_context` / `_restart_with`). The reload
  first ends the running engine with `close()` (STOP, then QUIT, then up to MAYA_ENGINE_QUIT_S for it to end), so an
  engine writes what it keeps (its conversations, 7.3) before the new start reads it; `restart()` then kills only an
  engine that did not end. (Before, the reload called the request's `stop()` and `restart()` SIGKILLed the engine:
  nothing written at QUIT survived it.) Files the engine writes (calibration, kept conversations) MUST be written
  under a temporary name and renamed.
- `cwd` is the config's `"cwd"` (Ling's: the Maya folder, maya.py:13224): relative paths in args are relative to it.
- **Legacy configs.** The engine ignores `--vram-reserve-mib`, `--expert-cache` and `--dflash` with a diagnostic
  per flag. It reads `--prefill` as `--prefill-chunk` (`auto` selects 512). `--kv-streaming off` disables streaming
  even with `--kv-resident N`. This combination retains the legacy "ignored" diagnostics for both flags.
  Otherwise a positive resident count enables streaming and requires quantized CUDA QSA (section 10).

### 1.2 Environment

- `child_env(cfg)` (server.py:2706-2773): the GPUs by `CUDA_VISIBLE_DEVICES` (with `CUDA_DEVICE_ORDER=PCI_BUS_ID`) or
  `HIP_VISIBLE_DEVICES` (`"backend": "hip"`), none for `"backend"` `metal` or `intel` (server.py:2710-2714; a SYCL
  build of qwen4moe SHOULD then take its devices from `--gpus`, later), the config's `"env"` entries (exported under
  both their current and older names), and the config's `"lib_dirs"` put in front of `PATH` / `LD_LIBRARY_PATH`. The
  CPU path needs none of them.
- `MAYA_RESERVE_RESTARTED=1` is set on the one restart that follows an `INFO reserve_short=` (server.py:1224-1234).
- The engine MUST NOT need any variable to be set. Its own knobs SHOULD be `MAYA_Q4_*` and be named on a start line
  in its log (as maya-ling's `ling env:` line, serve/test_ling_contract.py:147). qwen4moe's are the restore points'
  (7.2): `MAYA_Q4_SNAPSHOTS` (how many are kept, 0..64, default 8), `MAYA_Q4_SNAPSHOT_MIB` (the MiB they may hold
  together, default what one sequence holds at the full context; 0 keeps none) and `MAYA_Q4_SNAPSHOT_EVERY` (one
  every N tokens of a long prompt too, default 4096; 0: only the one at its end), all three on the start line
  `maya-core: env ...` (9.4); `MAYA_Q4_SNAPSHOT_WRITTEN` (one every N written tokens, default 1024; 0: none; they give up only each other
  and the prompt's other points, never its root, `len - 1` or last-turn point);
  the kept conversations' (7.3): `MAYA_Q4_SLOT_KEEP` (1: on; default 0), `MAYA_Q4_SLOT_CAP` (kept besides the live
  one, 0..64, default 4), `MAYA_Q4_SLOT_MIN` (the shortest kept, tokens, default 1024), `MAYA_Q4_SLOT_MIB` (the RAM
  they hold, default 0: no limit), `MAYA_Q4_SLOT_FILE` (default `<model file>.q4slots`), `MAYA_Q4_SLOT_FILE_MIB`
  (its cap, default 16384), and the optional shared directory store: `MAYA_Q4_SLOT_DIR` (non-empty selects one entry
  file per conversation across models; overrides `SLOT_FILE`), `MAYA_Q4_SLOT_DIR_MIB` (directory-wide byte cap,
  default 16384) and `MAYA_Q4_SLOT_DIR_ENTRIES` (directory-wide entry cap, default 256; 0: no limit); the watchdog's
  `MAYA_Q4_WATCHDOG_S` (seconds, default 1800, 0: off; 1.6); the
  drafting's `MAYA_Q4_DRAFT_IDS` (the requests `--drafting auto` measures on, 8: a file of a line of comma-separated
  ids each; the server writes it for `auto`, in the model's own tokenizer and chat template with thinking off, once
  into `data/qwen4-draft-ids-<tag>.txt`, and a value the user set wins); and
  `MAYA_Q4_NO_REUSE` (1: every prompt is read from 0, for cold measurements; the state, its restore points and the
  kept conversations are still kept; default 0).
  GPU backend switches: `MAYA_Q4_GPU_MOE_WIDE` (default 1: enables the wide-row zero-shared-memory fast MoE decode
  kernels for wider quants such as `IQ4_XS`, `IQ4_NL`, `Q5_K`, `Q6_K` and `Q8_0` on NVIDIA CUDA and AMD HIP; set to 0
  to turn off; `--repeatable` always uses the canonical path), `MAYA_Q4_GPU_SCALE` (`auto` | `off` | `on`, default
  `auto`: adaptive launch sizing across prompt reading, decode and attention, derived from the GPU's compute units -
  SMs, CUs or Xe-cores; `auto` activates it only above 80 units, so a GPU of 80 units or fewer keeps the fixed sizes;
  `off` keeps the fixed sizes on every GPU; `on` forces adaptive sizing on any GPU; `--repeatable` is the canonical
  path in every state), and test hook `MAYA_Q4_GPU_N_SM_OVERRIDE` (test-only
  positive integer overriding the reported compute-unit count to exercise large-GPU launch paths on smaller cards;
  default unset).
  FITQ and shared-kernel switches (what each changes for a user: `docs/maya-core/FITQ.md`, "Switches"; none is active
  under `--repeatable`): `MAYA_Q4_GPU_FITQ_FAST` (default 1; 0: FITQ weights through the canonical FP32 products, the
  two below unchanged), `MAYA_Q4_GPU_KERNELS2` (`auto` | `on` | `off`, default `auto`: the rebuilt shared kernels, on
  for FITQ, off for GGUF), `MAYA_Q4_GPU_DENSE8` (`auto` | `on` | `off`, default `auto`: BF16 dense matrices as 8-bit
  group-128 rows, on for FITQ, off for GGUF; slightly different arithmetic), `MAYA_Q4_GPU_DRAFT_VOCAB` (`auto` |
  `off` | a number, default `auto`: the MTP draft head's vocabulary prefix; the tokens do not change),
  `MAYA_Q4_GPU_EXPERT_SWAP` (`auto` | `on` | `off`, default `auto` = on: experts placed in VRAM by use, GGUF included,
  with the expert profile beside the calibration store), `MAYA_Q4_GPU_RAM_EXPERTS` (`auto` | `cpu` | `gpu`, default
  `auto`: which side computes the FITQ experts held in RAM), `MAYA_Q4_FITQ_IMMA` and `MAYA_Q4_DENSE8_IMMA` (`auto` |
  `on` | `off`, default `auto`: INT8 tensor-core products on NVIDIA compute capability 8.0 and newer after a start-up
  self-check, the same bits), `MAYA_Q4_SM75_TC` (`auto` | `on` | `off`, default `auto`: the compute capability 7.5
  tensor-core kernels of the chunked DeltaNet step and the attention scores after a self-check at the first FITQ load;
  start line `hmma1688:on|off|fallback`).
  Memory switches (GGUF and FITQ): `MAYA_Q4_GPU_EXPERT_LEND` (`auto` | `on` | `off`, default `auto`: idle prompt
  scratch and unused KV pages lent to experts placed by use, on for FITQ, off for GGUF), `MAYA_Q4_GPU_KV_RAM` (unset:
  automatic, the KV pages in VRAM below a 64K context and from 64K in RAM only when the device's fixed weights do not
  fit beside them or the experts they would displace cost more bus traffic a token; `1`: always in RAM; `0`: never;
  another value is an error), `MAYA_Q4_GPU_VRAM_MIB` (a cap in MiB, or a comma-separated list a device),
  `MAYA_Q4_EXPERT_PROFILE` / `MAYA_Q4_EXPERT_PROFILE_OUT` (a profile to read / to write instead of the one beside the
  calibration store). The complete list, the measurement and test switches included: `docs/maya-core/SWITCHES.md`.
  `--prompt-cache N` sets the restore points kept (it wins over `MAYA_Q4_SNAPSHOTS`). A
  value that is not a number in range is a `WARNING - ` line and the default.

### 1.3 stdout during the start, in order

```
NOTE <text>                 0 or more, any time before READY
INFO <key>=<value> ...      1 or more lines, all before READY
VRAM dev=<n> ...            0 or more (GPU path only, section 9.3)
READY <context> [stop] [pause] [multi=<n>]
```

The server reads stdout line by line until READY (server.py:1198-1217):

- `NOTE <text>` is printed as `[maya] <text>` (server.py:1199-1200).
- `INFO` lines: every token after `INFO` that has the form `key=value` becomes `info[key]`; a token without `=` is
  skipped (server.py:1202-1205), so INFO lines MUST carry only `key=value` tokens (a sentence after `INFO` is
  ignored, and a word with `=` inside it becomes a key). The value is an `int` when `v.lstrip("-").isdigit()`, else
  the string (server.py:1206): `vision=0` is the int 0, `kv=f16` the string. A key repeated later overwrites.
- `VRAM ...` goes to the GPU map (server.py:1207-1210; serve/gpu_map.py:15-30, `dev=` required).
- `READY` ends the start (server.py:1211-1217). Any other line is ignored.
- INFO lines after READY are NOT read (the stdout pump passes them to the request reader, which ignores them):
  every INFO key MUST come before READY.
- `info["version"]` is the server's: the `version` of a `BUILD.json` beside the exe, replaced by INFO `engine=` when
  the engine sends it (server.py:1194-1197, 1237-1238). After a restart the new start's keys are laid over the old
  ones (server.py:1466, 1470): a key a start no longer sends keeps its old value.

### 1.4 READY

`READY <context> [stop] [pause] [multi=<n>]` (server.py:1211-1217):

| Field | Meaning | Server |
|---|---|---|
| `<context>` | positive int: the positions one conversation holds, prompt + answer. MUST equal the `--max-context` given (serve/test_engine_contract.py:159-167, serve/test_ling_contract.py:128-133) | `max_context = int(f[1])`; the room check `len(ids) + max_new + 8 <= context` (CTX_SLACK, server.py:261, 4542-4554) |
| `stop` | STOP is honoured mid-request (section 5) | `can_stop` (server.py:1214); without it the server never sends STOP (server.py:1843, 2111) and a cancelled request runs to its end |
| `pause` | PAUSE is honoured (fair slices) | `can_pause` (server.py:1215); without it a slice is cut instead (server.py:5051-5059) |
| `multi=<n>` | n conversations at once; requests carry `rid=` and replies are tagged (section 3.4) | `multi` (server.py:1216); the FIFO gets n places (server.py:8596-8598) |

Only these tokens may follow the context (serve/test_engine_contract.py:163-167). EOF before READY, or a context
<= 0, is "the engine exited before it was ready" (server.py:1218-1223). There is no start-up timeout in the server
(the narrator says "still starting" every 20 s: server.py:1147-1149); the tests allow MAYA_TEST_READY_S.

### 1.5 stderr during the start

stderr is the config's log file, opened for append, so it holds earlier starts too; readers start at the size the
file had when this start began (server.py:1172, 1240; serve/test_ling_contract.py:53). Phrases the server reacts to
while the engine starts are listed in section 9.1. For qwen4moe, in this order, each line flushed before the next
step:

1. `maya-core: <version> ...` - the first line of every start (the contract test checks it).
2. Lines about the model and the machine (architecture, layers, experts, threads, the `MAYA_Q4_*` knobs).
3. `drafting: <choice> - <why>` at the start of a line (tools/maya_bench.py:122; section 8).
4. `maya-core: session is up (serve, context <N>)` - MUST be written before READY ("[maya] almost ready ...",
   server.py:1135-1136).

### 1.6 The end of the process

- `QUIT`, or the end of stdin, ends the engine with exit code 0: a request in flight first ends as by STOP (its DONE
  with `cancel`), kept state is written, then the process exits (section 5.2). The server waits MAYA_ENGINE_QUIT_S
  (default 50 s) and then kills it (server.py:2116-2143); tests expect 0 (serve/test_engine_contract.py:279-285).
- A start that fails: a last stderr line that says why (the setup screen shows the log's last line: maya.py:7631-7645)
  and exit code 1. A bad command line: exit code 2. A file that is not a Qwen4 MoE model is refused the same way, with
  exit code 2: another architecture, the dense Qwen4 (`expert_count` 0), and Qwen3.8-Flash-Next - a `qwen4exp` MoE
  file with none of plan 2.3's Qwen4 signals (`tokenizer.ggml.pre` "qwen4"; a chat template whose thinking-off
  generation prompt writes `<think></think>`; a template with the `<|im_start|>tool` turn; trunk layers,
  `block_count - nextn_predict_layers`, other than Qwen3.8's 48). A Qwen4 start names the signal that decided it
  (`maya-core: <file> is Qwen4, decided by ...`, 9.4).
- stdout closed under the engine (the server gone, or its pipe broken): the next write fails and the engine ends with
  exit code 1 after the log line `maya-core: the protocol output closed; ending`. SIGPIPE is ignored, so the
  write fails instead of a signal killing the process (a death by signal reads as a lack of RAM below).
- After an exit the server's death note reads the log's last 4 KB and the exit code (server.py:1353-1386): -2 / -15
  are "a signal from outside", -6 is "a check failed" (with the line holding `Assertion`, `terminate called`,
  `what():` or `GGML_ASSERT`), "issue #29" is a hang the engine caught, "a GPU's state is unknown" a GPU fault; any
  other death is read as a lack of RAM. So: end on SIGTERM / SIGINT promptly, abort only on a real bug.
- The watchdog (MAYA_Q4_WATCHDOG_S, default 1800 s, 0: off; INFO `watchdog_s`): a request that writes no line (PP
  or T) for that long, not counting time a write to stdout is held up, is a hang. The engine writes
  `maya-core: the watchdog: request <n> made no progress for <s> s (a hang, issue #29) - the engine ends (exit 4)`
  on stderr and ends with exit code 4 at once (nothing more on stdout, no conversation file written); the server's
  death note reads the "issue #29" line (server.py:1433). Idle time between requests never counts. The default is
  long because one prompt step of the CPU reference on a large model can take minutes; the server's stall watchdog
  (5.3) catches shorter silences.
- Later (GPU): after a GPU fault, `END ... after this request (<reason>) - the engine ends` on stdout, the request's
  DONE, exit code 3 (server.py:536, 1303-1311, 1355).

## 2. INFO keys

The server keeps every INFO key: `engine.info` goes whole into `/metrics`' `engine` object (server.py:4109-4113),
so the dashboard reads them too. In that object the server's own `model`, `model_label`, `max_context` and `images`
come first and an INFO key of the same name REPLACES them, while `maya_version`, `trained_context`, `dspark` and
`speculation` are set after INFO and replace an engine's (server.py:4109-4115): the engine MUST NOT send those eight
names, nor `version` (the server's, 1.3). "Day one" says what qwen4moe sends from Step 5 (values for the CPU path).
Every reader below that branches on `engine_kind` knows only the existing engines; what an unknown kind such as
`qwen4moe` gets is said in the row (the entries to add are Step 7 work, listed in this step's issues).

| Key | Read by | Type | Meaning | qwen4moe |
|---|---|---|---|---|
| `engine` | server.py:1237-1238: becomes `info["version"]` (over BUILD.json's, 1194-1197), which `/v1/status` (server.py:4262) and serve/web/settings.js:548 show | str | the engine's own version (not all digits: a digits-only value is read as an int) | **day one**: `engine=<version>` |
| `engine_kind` | context_limits (server.py:3472-3475) -> serve/models.py:312-317: `CONTEXT_TESTED[engine_kind]`, past which the dashboard marks a context untested (serve/models.py:55; an unknown kind gets CONTEXT_TESTED_DEFAULT 262,144, serve/models.py:56); serve/web/monitor.js:261-265 (tier set; an unknown kind gets GLM's), 270-272; settings.js:96, 550 (the engine's name from ENGINES, settings.js:49-50, else the kind itself), 522-541 (KV text); serve/web/server.js:107-118; speculation_modes (server.py:3040); tools/maya_bench.py:556 | str | the engine family | **day one**: `qwen4moe` |
| `arch` | serve/test_engine_contract.py:51; serve/test_ling_contract.py:36 | str | the GGUF's `general.architecture` | **day one** |
| `context` | test_engine_contract.py:49; test_ling_contract.py:34 | int | = READY's context | **day one** |
| `kv` | settings.js | str | resolved trunk cache setting | `f16`, `f32`, `q8` or extended format, e.g. `kvarn6/kvarn4:tail256:fit16`. Equal sides use one name. Q4_0 and Q8 with a tail also carry the suffix. |
| `experts` | settings.js:555-560; monitor.js:294; tools/calibrate_glm.py:211 (`reads_disk`) | int | routed experts over all MoE layers (layers x experts a layer) | **day one** |
| `expert_slots` | settings.js:558-560; monitor.js:466 | int | experts the GPUs hold | **day one**: 0 |
| `ram_slots` | settings.js:559-560; calibrate_glm.py:212; tools/maya_bench.py:556 | int | experts held in RAM | **day one**: = `experts` (settings.js:560 otherwise says "the rest read from the SSD") |
| `vram_slots`, `vram_gb`, `ram_gb` | calibrate_glm.py:212; context_limits (server.py:3493); serve/web/server.js:107-109 (hy4's `vram_slots`); monitor.js:563 (`ram_gb`: "GB pinned for experts"); maya_bench.py:556 | int / float | the expert tiers | later (GPU) |
| `spec` | settings.js:561 (text only for `ling`); speculation_modes for `ling` (server.py:3040-3043); test_ling_contract.py:36 | str | the drafting this start chose | `off`, `mtp`, `lookup` or `mtp+lookup` (8) |
| `mtp` | speculation_modes (server.py:3050-3051); settings.js:563-567; monitor.js:378; maya_bench.py:556 | 0/1 | MTP drafting on | 1 when this start drafts with the model's MTP block (8) |
| `lookup` | speculation_modes (server.py:3054-3056) | 0/1 | prompt-lookup drafting on | 1 when this start drafts with the prompt lookup (8); with either source on, INFO also has `spec_min_p=<p>` |
| `dspark`, `dflash`, `dfly2` | speculation_modes; settings.js:563-566; monitor.js:378 | 0/1 | other engines' drafters | never |
| `vision` | server.py:8525-8559, 8726-8736 (exactly `ds4`, `ling`, `hy4`, `mm3` and `qwen4moe` pick an in-engine tower; `off` = "its tower did not load"); `/v1/status` (server.py:4271-4273) | str | the in-engine vision tower | **day one**: `none`; `qwen4moe` when started with `--mmproj` (3.3, serve/qwen4moe_vision.py), `off` when `--mmproj` failed |
| `vision_patch`, `vision_merge`, `vision_min_pixels`, `vision_max_pixels`, `image_token`, `image_start`, `image_end` | serve/mm3_vision.py:37-45, serve/ling_vision.py:31-45, serve/hy4_vision.py:31-40, serve/ds4_vision.py:36-45, serve/qwen4moe_vision.py:35-72 | int | the picture geometry the server resizes to | **day one** with `--mmproj` (`image_token`, `image_start`, `image_end` too when the vocabulary holds the template's tokens); none on a text-only start |
| `vision_room`, `vision_room_mib`, `vision_gpu`, `vision_mib` | server.py:8529-8545 | str / int | where a picture's room comes from | later |
| `vision_lend` | server.py:8563-8569; test_engine_contract.py:50 | int (bytes) | memory lent to the external encoder (VLEND) | never (omit) |
| `cpu_threads` | tools/calibrate_glm.py:310; tools/calibrate_ds4_tp.py:310-316 | int | CPU threads the engine computes with | **day one** |
| `backend` | serve/web/server.js:146 (`qwen4moeOnCpu`: the Monitor's and Settings' cache and expert figures follow it) | str | the active compute backend | `cpu`, `cuda`, `hip`, `sycl` or `metal`. Run `--backends` to list the choices in this build. |
| `cpu_threads_max`, `pcie_share`, `cpu_experts` | calibrate_glm.py:311, 340; calibrate_ds4_tp.py:316; server.js:111-113 (ds4's `cpu_experts`) | int / float | CPU lane and PCIe tuning | later (GPU) |
| `pcie_frac`, `spec_min_p`, `pool_workers` | tools/calibrate.py:136-138 | float / int | the defaults a calibration must beat | later |
| `logit_bias` | server.py:3242-3243, 3264-3266 (requests with `logit_bias` or `ignore_eos` are refused without it) | 1 | GEN's `logit_bias=` is applied | **day one**: 1 |
| `logprobs` | server.py:3271-3275 (a request asking for logprobs is refused without it) | int | LP lines with up to n alternatives (4.5) | **day one**: `logprobs=20`, the server's most (TOP_LOGPROBS_MAX, server.py:707) |
| `starts` | server.py:4383 (`_call_openings`, Inkling 2's tool calls only) | 1 | GEN's `starts=` is honoured | **day one**: 1 |
| `think_soft` | serve/qwen4moe_chat.py:454-458 (`engine_soft_closes`: the server sends the stop tables and makes no close of its own) | 1 | the engine closes the reasoning at a sentence's or line's end past GEN `think_soft` (6.4) | **day one**: 1 |
| `kv_cap` | no reader yet (7.5) | float (MiB) | what one conversation's state holds at the full context | **day one** |
| `watchdog_s` | no reader yet (1.6) | float (s) | the engine's own hang watchdog; 0: off | **day one**: 1800 |
| `path` | no reader yet (ik2 sends it; no page reads either) | str | where the weights are read from: ik2's expert path `resident` / `offload` / `cache` | **day one**: `map` (the model file, mapped and read as it is used) |
| `ablate` | server.py:3249-3251 | 1 | a refusal direction is loaded (`--ablate FILE`), so a request's `ablate=1` projects it out | **day one**: 1 with `--ablate`, with `ablate_default=0\|1` (`--ablate-default`) |
| `cvec` | server.py:5731 | 0/1 | a control vector is loaded (`--control-vector*`), so a request's `cvec=0\|1` switches it | **day one**: 1 with `--control-vector*` |
| `think` | server.py:5289-5290 | 1 | Inkling 2's `think_*` segment keys | never |
| `reserve_short` | server.py:1224-1234 | int (MiB) | the VRAM reserve came out short: start once more | later (GPU) |
| `arena_mib` | server.py:8524 (`warn_tight_ram`) | int | RAM pinned for the GPU | later (GPU) |
| `kv_resident` | settings.js:525-526, 539; monitor.js:188 | int | KV streaming window | absent from INFO. See the startup log for requested cells per layer per slot. |
| `gpu_commit_capped_gb`, `pagefile_hint_gb` | `/v1/status` (server.py:4274-4278); monitor.js:37-38 | float | Windows' commit limit capped the RAM tier | later (Windows) |
| `helper_*`, `lane`, `engram_lookups`, `room_*` | monitor.js:300-301, 326, 335; maya.py:10797-10876 | various | GLM / DeepSeek / Hy4 only | never |
| `eos` | serve/test_qwen4moe_contract.py (no server reader yet) | comma list | the engine's end set, ascending (section 4.4) | **day one**: llama.cpp's set, or `--eos` |

`kv_ctx` and `kv_gb` are not INFO keys an engine sends: the server derives them from a log line (section 9.3).

## 3. Requests

### 3.1 Grammar

```
GEN <max_new>[ <key>=<value>]... <ids>
GENI <max_new>[ <key>=<value>]... <file> <ids>
```

Built at server.py:1754-1761 (one conversation) and server.py:1962-1966 (several):

- `<max_new>`: decimal int >= 1, the most tokens to write (qwen4moe reads any number of digits: one past int64 is
  refused by the room check, 4.9, not wrapped). The server never sends 0, and more than
  `context - 8 - len(ids)` (server.py:4542-4554) in one corner only: the call after a blocked tool call, whose prompt
  holds the server's own tokens, gets `max(1, min(max_new - n, room))` (server.py:5374-5387), so a prompt that fills
  the context comes with `max_new` 1 and the engine refuses it (4.9). 1 is common: a prompt read alone (maya.py:6540
  sends `GEN 1`; the bench times prompts that way) writes one T and `DONE 1 ... length` (or `stop` when that token is
  an end id).
- keys: between `<max_new>` and the ids (or the file). The server writes them in the order of server.py:1647-1671,
  the engine MUST NOT depend on that order, and MUST ignore a key it does not know (later keys reach older engines:
  tools/test_mm3_serve.py:64-69 sends `spec=1` to an engine without drafting).
- `<ids>`: the last field; comma-separated decimal ids without spaces, at least one. It is the whole prompt from
  position 0, every time (the conversation cache is the engine's business, section 7). With MAYA_PROMPT_MEMO the
  text is the same, only built faster (server.py:2957-2977).
- `<file>` (GENI only): the second-to-last field, an absolute path written as-is, without quotes (server.py:1754,
  1963): a path with a space cannot be told apart. Formats in 3.3.

Every GEN / GENI line is answered by exactly one DONE (section 4). One conversation: a GEN arrives only after the
previous one's DONE (the server's FIFO, server.py:1153-1154), but stray control lines may come between (section 5.2).

### 3.2 Keys

"Sends" is what the engine client writes (server.py:1594-1726): a request's sampling fields are checked for their
JSON type only (server.py:858-900), so any number of the right type reaches the line, and Python's `json` reads
`1e400` and `Infinity` as an infinity. "qwen4moe" is what the engine does with every value, the ones the server never
sends included; the ranges follow llama.cpp's samplers (src/llama-sampler.cpp at c1ba741d). Every real number is read
as a double and then made a float: one that is not finite as a float (`nan`, `inf`, `-inf`, `1e39`) is refused (4.9).

| Key | Meaning | When absent | The server sends | qwen4moe (all day one) |
|---|---|---|---|---|
| `temperature` | `<= 0`: greedy, whatever sampler keys the line has (the penalties and `logit_bias` still apply: they change the logits greedy picks from, server.py:1647-1652); `> 0`: sampled | greedy (the default MUST be greedy, server.py:1156-1158) | `temperature=0` for any value <= 0, and then no `top_p`, `top_k`, `min_p` or `seed` (server.py:1647-1652); else `repr(float)`: `0.7`, `1e-05`, and `inf` for a request's `1e400` or `Infinity` | `<= 0` greedy; any finite value above 0 sampled; not finite: ERR |
| `top_p` | nucleus | 1 (off) | `repr(float)` for any value below 1: also `0.0`, negative values and `-inf` (server.py:1655-1657) | `>= 1` off; `<= 0` keeps the most likely token alone (llama.cpp's top_p always keeps one); not finite: ERR |
| `top_k` | top-k | off | 1..64 as given; 0 and values above 64 as `64`; a negative one not at all (server.py:1658-1661) | a whole number of any length (past int32: saturated); `<= 0` or `>=` the vocabulary: off (llama.cpp's); not a whole number: ERR |
| `min_p` | min-p | 0 (off) | only `0 < min_p <= 1` (server.py:1662-1664) | `<= 0` off; above 1 keeps the most likely token alone (llama.cpp's); not finite: ERR |
| `seed` | this request's random seed: the same seed, prompt and keys give the same tokens, whatever ran before and whatever the cache held | a fresh random seed | only an int above 0, of any size (Python's ints; server.py:1666-1668) | decimal digits only, any number of them, taken modulo 2^64 (`123456789012345678901234567890` is `14083847773837265618`); a sign, a point or another character: ERR |
| `penalty_repeat` | llama.cpp's repeat penalty: a logit of a token in the window is divided by it (multiplied when negative) | 1 (off) | `repr(float)` whenever it is not 1: also 0, negative values, `inf` and `nan` (server.py:1683-1690) | above 0 and finite; `<= 0` (llama.cpp would divide by 0 or flip the logits): ERR; not finite: ERR |
| `penalty_freq` | lowered by this for each time the token occurs in the window | 0 | `repr(float)` whenever it is not 0 (server.py:1685-1692) | any finite value; not finite: ERR |
| `penalty_present` | lowered by this once if the token occurs in the window | 0 | `repr(float)` whenever it is not 0 (server.py:1687-1694) | any finite value; not finite: ERR |
| `penalty_last_n` | the window: the last n tokens before the one being sampled, the prompt's end included (docs/SETTINGS.md:488-497) | 64 | only with a penalty: a request's n > 0 as given (any size), `-1` as 4096, none as `64`; a request's 0 sends no penalty key at all, below -1 is a 400 (server.py:1680-1702, 855, 900-901) | `-1` the whole history, `0` no penalties, n the last n; past int32 the whole history; below -1 or not a whole number: ERR |
| `logit_bias` | `id:bias,...`, added to the token's logit before sampling or greedy | none | ids sorted, biases `%g` from -100 to 100 (`-100`, `0.5`, `1e-05`), with a request's `logit_bias` or `ignore_eos` (server.py:912-938, 1640-1642, 3238-3268) | any finite bias; `-inf` bans the token and `+inf` forces it (llama.cpp's convention), a bias past float's range is that infinity; a `nan` bias, an id outside the vocabulary or an entry without `:<bias>`: ERR; every token banned: ERR once a token cannot be picked |
| `logprobs` | an LP line after each T with n alternatives (4.5) | no LP lines | 0..20 with a request's `logprobs: true` (`top_logprobs`, server.py:711-735, 1722-1726) | 0..INFO `logprobs` (20); else ERR |
| `think_budget` | section 6 | no budget | with `think_end`, both or neither, only `think_budget > 0` and `think_end >= 0` (server.py:1597-1599) | a whole number `>= 0` of any length (past int64: never reached); below 0: ERR |
| `think_end` | the id that closes the reasoning (`</think>`), section 6 | - | as above | an id of the vocabulary; else ERR |
| `think_end_also` | another id that ends the reasoning (`<tool_call>`), section 6.2 | - | with `think_budget`, Qwen4 only | an id of the vocabulary; else ERR |
| `stop_ids` | `id,...`: more end ids for this request only (4.4) | - | never: an engine extension for tests and tools | ids of the vocabulary; else ERR |
| `think_soft`, `think_stop`, `think_weak`, `think_dig` | section 6.4 | - | only with stop tables: the DeepSeek template's and Qwen4's when the engine says INFO `think_soft=1` (server.py:1683-1685, 5446-5455) | **day one**: `think_soft` a whole number `>= 0`; the tables' ids of the vocabulary, sorted and made unique (an empty table: none); a value the engine cannot use refuses the request (4.9) |
| `think_open`, `think_hard`, `think_after` | Inkling 2's segment close (server.py:1600-1604) | - | never to qwen4moe | never (ignored) |
| `starts` | `ids;ids;...`: the answer opens with one of these sequences (server.py:754-762 `openings_left`, 1719) | none | only with INFO `starts=1` | **day one**: while the answer still matches one, only the next tokens of those it matches can be written (the others' logits are -inf before the sampler, so LP lines show the masked row); free once one is written whole or none matches; an empty sequence, a non-id or an id outside the vocabulary refuses the request |
| `marks`, `tail`, `shared` | positions: restore points, section 7.4 (server.py:1705-1719) | none | for the Qwen4, DeepSeek and Ling templates (server.py:5461-5477) | each taken while the prompt is read when it is a position of it (`1..len - 1`, past what is reused); a value that does not parse: ERR |
| `cold` | `1`: reuse off for this request - every prompt read from 0 (a cold measurement); `0`: as configured | 0 | never: an engine extension for tests and tools | 0 or 1; else ERR |
| `cvec` | 0 / 1: the control vector off / on | on | server.py:1728-1733 | the request's inputs run with the loaded vector on (1) or without it (0); without INFO `cvec` it applies nothing |
| `ablate` | 1: project the refusal direction out | INFO `ablate_default` | server.py:1735-1740 | the request's inputs project the loaded direction out (1) or not (0); without INFO `ablate` it applies nothing |
| `pcie_frac`, `spec_min_p`, `spec_cum` (0..1), `suffix_draft`, `lookup_trust` (0/1), `cpu_threads` (> 0), `read_chunks` (1..16), `miss_skip_w`, `miss_skip_from`, `spec` (1..16; 1 = no drafting), `spec_n_min` (0..15) and GLM's own | one request's engine settings (the calibration's, tools/calibrate.py:88-98) | the engine's | from the tune dict (server.py:1608-1639) | `spec`, `spec_n_min`, `spec_min_p`, `spec_cum`, `suffix_draft`, `lookup_trust` and the engine's own `spec_mtp` (0/1) are read (8); a bad value is refused (4.9); the others ignored |
| `rid` | the request's id, section 3.4 | - | with `multi=` only (server.py:1962) | only in the `multi=` mode: no rid, or one already running, is refused |

A key the engine knows with a value it cannot use refuses the request (ERR + DONE, 4.9); a key it does not know is
ignored, whatever its value. The server sends a value qwen4moe refuses only for an API request that asks for it: a
`temperature` of `1e400` or `Infinity`, a `top_p` of `-Infinity`, a penalty of `1e400`, `Infinity` or `NaN`
(`NaN` as a temperature or a `top_p` is not sent at all), or a `repetition_penalty` <= 0. The Chat and the run config
refuse those themselves (server.py:8025-8030, 8110-8121); the API's check reads the type only (server.py:858-900).
The engine's refusal then reaches the client as the request's error (4.9).

### 3.3 GENI: the pictures' file

The server sends GENI only when it has pictures for the request; a text-only engine answers ERR + DONE (section
4.9; docs/PORT-MINIMAX-METAL.md:88-97). Three layouts exist, all little-endian:

- **SVE1** (the external encoder maya-vision; server.py:2341-2365, 2392-2438, 4478-4499): the request's file is the
  concatenation of its pictures' records in prompt order (a video: one record per frame). A record is five int32
  `{magic 0x31455653 ("SVE1"), n_tokens, nx, ny, n_embd}` and then `n_tokens x n_embd` float32 rows. In the ids every
  picture is its start marker followed by `n_tokens` image-pad ids (server.py:4503-4515); the engine puts the rows in
  place of those pad ids' embeddings, record by record.
- **MMI1** (an in-engine tower: serve/mm3_vision.py:9-12, 177-183; serve/hy4_vision.py:10; serve/ling_vision.py:9):
  int32 magic `"MMI1"`, int32 count, then per picture int64 `start` (the position of its first image token in the
  ids), int32 width, int32 height, `height x width x 3` RGB bytes, already resized by the server to the INFO
  geometry (vision_patch x vision_merge multiples).
- **DSI1** (serve/ds4_vision.py:177-183): the MMI1 layout with magic `"DSI1"`.

qwen4moe reads MMI1 with its own Qwen3-VL tower (`INFO vision=qwen4moe`, the geometry keys of section 2, serve/
qwen4moe_vision.py, the server branch beside server.py:8726-8736): started with `--mmproj`, one picture per record,
its `start` the index of its first image token in the ids (the template's `<|vision_start|>` and `<|vision_end|>`
stay text; the one `<|image_pad|>` it writes becomes `(height / 32) x (width / 32)` of them, in the file's order). The
tower runs on the CPU when the request arrives, and its rows go at the positions mtmd gives a chat with pictures
(the text after a picture continues at `p0 + max(nx, ny)`); the rows are kept by the picture's pixels and its
position, so a kept conversation runs the tower for nothing. A start without `--mmproj` answers GENI with an ERR
naming the flag (4.9, 7.3), and so does a prompt that ends at its picture with several conversations (`multi=`, 3.4:
a batched step places its tokens one past the sequence's last position). The server deletes the file after the
request; the engine MUST read it during the request and not keep the path.

### 3.4 Several conversations (`multi=`)

With `READY ... multi=<n>` (`--parallel n`, docs/SETTINGS.md:649-687):

- every GEN / GENI carries `rid=<id>` among its keys (server.py:1962); the server counts from 1 and keeps counting
  across engine restarts (server.py:1187, 1456-1469); tools/maya_bench.py:63-65 uses `rid=0`;
- every reply line of a request is tagged right after its type: `T <rid> <id>`, `LP <rid> ...`, `PP <rid> ...`,
  `DP <rid> ...`, `DONE <rid> ...`, `ERR <rid> <message>` (server.py:1330-1343, 2025-2054). A tagged line whose rid
  has no request is dropped (an ERR of it goes to the untagged queue); an untagged `T`, `LP`, `PP`, `DP` or `DONE`
  would be read as tagged with its first number, so in multi mode every one MUST carry the rid. STAT and NOTE stay
  untagged (server.py:1345-1350);
- `STOP <rid>` ends one request; `PAUSE <rid>[ keep]` pauses one (server.py:2088-2104, 2056-2060); bare `STOP`,
  `WRAP`, `QUIT` concern all;
- when no conversation is free: `ERR <rid> all <n> conversation states are busy` (serve/fake_multi_engine.py:57);
- `ERR <rid> ...` ends the request for the server at once (server.py:2052-2054; its route is dropped, server.py:2082-
  2084), so the `DONE <rid> ...` an engine writes after it, as 4.9 asks, is dropped unread (server.py:1343): the same
  ERR + DONE rule serves both modes;
- a request with no line of its own for MAYA_REQUEST_QUIET_S (900 s) is stopped by the server with `STOP <rid>`
  (server.py:958-965, 1999-2012): a prompt read MUST write a PP line per chunk; after a STOP the server waits at
  most MAYA_DRAIN_S (60 s) for the DONE (server.py:2061-2079).

## 4. Replies

### 4.1 The lines of one request, in order

```
PP ...        prompt progress: one per prompt chunk, at least one, all before the first T
T ...         one per token written
LP ...        right after its T (only when the request has logprobs=)
STAT ...      between tokens, never between a T and its LP
NOTE ...      anywhere outside a T / LP pair
DP ...        right before DONE (only with drafting)
DONE ...      the request's last line
```

A refused request is `ERR` + `DONE` and nothing else; an error mid-answer is `ERR` + `DONE` after the T lines
written so far (4.9). After DONE the engine writes nothing more for that request.

### 4.2 PP

`PP <read> <total> <ms> <tok_s> <reuse>` (server.py:1812-1825; several conversations: `PP <rid> ...`,
server.py:2036-2044)

- `read`: the position the prompt read has reached; a reused prefix counts as read (server.py:4665-4666);
- `total`: `len(ids)`;
- `ms`: the prompt read's own clock so far (float ms);
- `tok_s`: the mean prompt speed so far, tokens actually read a second (float; the Monitor's prefill rate,
  server.py:4103);
- `reuse`: the prompt tokens taken from the cache, the DONE's `reused` (the stream's `prompt_progress.cache`,
  server.py:5419-5425, 6029-6036).

The server needs `read` and `total` (digits); the last three are optional for it (the fakes send four values:
serve/fake_multi_engine.py:64), qwen4moe sends all five. Every PP is also a heartbeat (server.py:1815-1816): without
one the server's 10 s waits and the stall watchdog see silence (section 5.3). The last PP before the first T has
`read == total`.

### 4.3 T

`T <id>` (server.py:1795-1807; several: `T <rid> <id>`, server.py:2025-2031). One per token written, including the
end token that ends the request and the tokens the engine forces (`think_end`, section 6). `0 <= id < vocabulary`;
a negative id is read as a failed sample, an error for the request (server.py:765-773).

### 4.4 The end ids (EOS)

The engine ends a request at the first written token that is in its end set: that token's T line, then `DONE ...
stop`. qwen4moe's end set is llama.cpp's end-of-generation set for the GGUF's vocabulary: the ids
`llama_vocab_is_eog` is true for at c1ba741d, from what src/llama-vocab.cpp's loader reads (`llama_vocab::impl::load`):

1. the tokenizer model's default eos (`gpt2`, `hybriddna`, `whitespace`: 11; `llama`, `plamo2`, `plamo3`: 2; `t5`: 1;
   the others none; `no_vocab` / `none`: no end id at all), dropped when it is outside the vocabulary;
2. the keys `tokenizer.ggml.eos_token_id`, `eot_token_id`, `eom_token_id`, `fim_pad_token_id`, `fim_rep_token_id`
   and `fim_sep_token_id`; a key outside the vocabulary keeps the default (llama.cpp's "bad special token"; a
   `WARNING - ` line here);
3. eot, eom and the three FIM roles still without an id, found by their text: eot by `<|eot_id|>`, `<|im_end|>`,
   `<|end|>`, `<end_of_turn>`, `<|endoftext|>` and others; eom by `<|eom_id|>`; FIM pad by `<|fim_pad|>`,
   `<fim-pad>`, `<fim_pad>`, `<PAD>`, `[PAD]`; FIM repo by `<|fim_repo|>`, `<|repo_name|>`, `<fim-repo>`, `<REPO>`,
   `<reponame>`; FIM separator by `<|file_sep|>`, `<|plamo:file_separator|>`;
4. the set: the three FIM ids, every id whose text is on llama.cpp's end list (`<|eot_id|>`, `<|eot|>`,
   `<|im_end|>`, `<|end|>`, `<|return|>`, `<|call|>`, `<|flush|>`, `<|calls|>`, `<end_of_turn>`, `<|endoftext|>`,
   `</s>`, `<|eom_id|>`, `<EOT>`, `_<EOT>`, `[EOT]`, `[EOS]`, `<|end_of_text|>`, `<end_of_utterance>`, `<eos>`,
   `<turn|>`, `<|tool_response>`, DeepSeek's end of sentence, `[e~[`, `<|ifm|im_end|>`; `<|user|>` and
   `<|observation|>` with the `flint` pre-tokenizer), eos, eot and eom; then `<|end|>` is dropped when `<|return|>`
   and `<|call|>` (or `<|calls|>` and `<|flush|>`) are in it, and `</s>` when the vocabulary has
   `<rfl:parameter name="` or the set holds `<|tool_response>` or `<|plamo:eos|>`.

For Qwen4's vocabulary that is `<|endoftext|>`, `<|im_end|>`, `<|fim_pad|>`, `<|repo_name|>` and `<|file_sep|>`
(556, 558, 575, 576 and 577 in the tiny test vocabulary). tests/maya-core/eog_goldens.json holds llama.cpp's own
answers - `llama_vocab_is_eog` over every id, from libllama with the vocabulary loaded alone - for the five tiny GGUFs
and 22 variants of their vocabulary (the keys removed or moved outside it, other tokenizer models, the texts of other
families written over unused ids); the file records the command that made it, and test_serve compares the engine's
set with every case. Where llama.cpp's choice depends on its hash map's order (two texts for one FIM role) the engine
takes the lowest id and says so in a `WARNING - ` line; no Qwen vocabulary has two.

`--eos <id,...>` replaces the set (as the DeepSeek and MiniMax engines' `--eos`, server.py:3219-3220, and
maya-ik2's, docs/INKLING2.md:162-164). `INFO eos=<id,...>` says the set (ascending), and the start's log names each
id with its text (9.4). A request can add end ids for itself with `stop_ids=` (3.2), a key the server never sends.

What the server does with the tokens it reads:

- its stop ids for this vocabulary: every one of `<|im_end|>`, `<|endoftext|>`, `<|user|>`, `<|observation|>` (and
  other families' markers) that is one special token in it (server.py:3167-3186) - for a Qwen vocabulary
  `<|im_end|>` and `<|endoftext|>`;
- `eos_ids`, the ids it expects the engine itself to end at: the tokenizer's `special_ids["eos"]` when it names one
  (a pack's tokenizer.json), else every stop id (server.py:3218-3224). A tokenizer the server reads from a GGUF names
  its special ids by their GGUF keys (`tokenizer.ggml.eos_token_id`, ...), never `eos`, so for it `eos_ids` is every
  stop id;
- inside the reasoning a stop id that is not in `eos_ids` is skipped (the engine is expected to go on) and one in
  `eos_ids` is taken as the engine's own end (server.py:5461-5471); outside it, a stop id ends the answer and the
  server STOPs the engine (server.py:5514-5517);
- the answer's finish is `length` unless the server saw a stop id itself (server.py:5207, 5471, 5517); `ignore_eos`
  bans the stop ids and `eos_ids` with `logit_bias` -100 (server.py:3266).

**The server's stop ids must gain the same ids (a later step, Step 7).** llama.cpp's set for a Qwen vocabulary has
three ids the server does not count: `<|fim_pad|>`, `<|repo_name|>` and `<|file_sep|>`. An answer that ends at one
of them (a model that starts writing code-completion markers) ends in the engine with `DONE ... stop`, but the server
saw no stop id: every API reports it as `length`, a cut-short answer; and `ignore_eos` does not ban them, so such a
request can still end before `max_tokens`. Following llama.cpp is the decision; the server's stop ids for a Qwen4
vocabulary (server.py:3167-3186) and its `ignore_eos` bans are to take the engine's set (it is in `INFO eos=`), and
if the server's Qwen4 tokenizer is ever given a named `eos`, the two MUST agree. `bos_token_id` and
`padding_token_id` are not end ids for that reason alone (the tiny test vocabulary's are `<|endoftext|>`, an end id
by its text).

### 4.5 LP

`LP <id> <logprob>[ <id>:<logprob>]...` right after the T of the same id, for every T of a request with
`logprobs=<n>`, forced tokens included (several conversations: `LP <rid> ...`, server.py:2032-2035). The server reads
it with `parse_lp` (server.py:744-753) and attaches it to its token when the ids agree (server.py:756-762: a line for
another id is ignored). qwen4moe writes:

- `<id>`: the T's id; `<logprob>`: its log-probability;
- then the n most likely tokens that have a chance, as `<id>:<logprob>`, most likely first, a tie by the lower id (n
  from `logprobs=`, 0..20; `logprobs=0` writes the token's own figure alone); a token banned by `logit_bias` is never
  listed;
- the numbers are the log-softmax of the row after `logit_bias` and the penalties, at temperature 1, over the whole
  vocabulary, before top_k / top_p / min_p (OpenAI's convention, as server.py:702-708 states it: the same numbers
  whatever the request's temperature, greedy included, so a sampled token may be missing from its own list; a greedy
  one is always its first), in fixed notation with six decimals (`-0.693147`), and `-9999` for a token with no chance
  (LOGPROB_FLOOR, server.py:708) - never `-inf`, `nan` or an exponent.

Example: `T 1234` then `LP 1234 -0.223144 1234:-0.223144 98:-1.897120 7:-3.218876` (logprobs=3). The server holds
each token until its LP line or the next other line (server.py:1769-1771, 1795-1797), so nothing comes between a T
and its LP. `INFO logprobs=20` is the most n the engine takes; a `logprobs=` above it is refused (4.9).

### 4.6 STAT

`STAT <key>=<value> ...` (server.py:1577-1591; values parsed as floats where they can be). The Monitor shows
`tok_s`, `ms_tok`, `vram_hit`, `ram_fetch`, `disk`, `promo`, `cpu`, `ram`, `disk_mb`, `engram_ms` (server.py:4120-4126)
and `/metrics` exports the PROM_STAT keys (server.py:4150-4173); its tier view needs `vram_used` or `ram_used`
(serve/web/monitor.js:290-297). Untagged with several conversations (server.py:1345-1347). Day one: `STAT tok_s=<f>
ms_tok=<f> kv_used=<f> kv_cap=<f>` after every 8th token (serve/test_engine_contract.py:230-235 expects one when 8 or more tokens came), and
neither `vram_used` nor `ram_used`: without them the Monitor's tier card stays hidden (serve/web/monitor.js:296); with
them an unknown kind gets GLM's tier set and serve/web/server.js:110-118 counts every expert in neither tier as read
from the SSD. `tok_s` is this request's decode rate so far, `ms_tok` its inverse in milliseconds; `kv_used` and `kv_cap` are
7.5's. A STAT line MUST NOT
come between a T and its LP.

### 4.7 DP (drafting)

`DP kept=<n> offered=<n> ds_kept=<n> ds_offered=<n> lk_kept=<n> lk_offered=<n> rounds=<n>[ pos=1:<k>/<r>,2:<k>/<r>,...]`
right before DONE (server.py:1527-1548, 1830-1831). The server holds it and merges it into that DONE's figures
(server.py:1508-1511): `kept` / `offered` are all drafts (the DONE's fields 6-7 are their sum), `ds_*` the drafter's
(DSpark's name; for qwen4moe the MTP block's), `lk_*` the prompt lookup's, `rounds` the lookup rounds, `pos` per
draft position kept / offered. Several conversations: `DP <rid> ...` (server.py:2045-2046;
serve/fake_dspark_engine.py).

qwen4moe writes it when the request drafts (a source on at the start and left on by the request, `spec` above 1),
also after a STOP / PAUSE, never after an ERR. `pos=` counts from 1 (the first draft of a round) and is left out when
nothing was offered; `kept` / `offered` equal the DONE's fields 6-7. With drafting on, a STAT line also carries
`draft_rounds=<n> draft_ms=<f> verify_ms=<f>`: the rounds with drafts, the time in the draft sources and the time in
the backend's appends since the last STAT.

### 4.8 DONE

`DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts_accepted> <drafts_offered> <reused> <hits> <lookups>`
(server.py:1500-1511; several conversations: `DONE <rid> ...`, server.py:2047-2051). Ten values; the server reads 5,
8 or all 10 (older engines wrote fewer, serve/test_multi.py:453), tools/maya_bench.py:94-103 reads missing ones as 0.

| # | Field | Type | Meaning |
|---|---|---|---|
| 1 | `generated` | int | T lines written for this request, forced tokens and the end token included |
| 2 | `prompt_tokens` | int | `len(ids)` of this request (also when it was refused or stopped before it read them) |
| 3 | `prompt_ms` | float | the prompt read, up to the logits of the first token |
| 4 | `decode_ms` | float | the rest, up to the last token; the server's rate is `generated / decode_ms` (server.py:5743-5744) |
| 5 | `finish` | word | `stop`: ended at an end id (its T is the last); `length`: `max_new` tokens written; `cancel`: ended by STOP / PAUSE / QUIT / end of input, or after an ERR |
| 6 | `drafts_accepted` | int | drafts kept (0 without drafting) |
| 7 | `drafts_offered` | int | drafts proposed (0 without drafting) |
| 8 | `reused` | int | leading prompt tokens taken from the cache, not read (OpenAI's `cached_tokens`, server.py:6072-6074; timings' `cache_n`, server.py:5843-5860) |
| 9 | `hits` | int | expert-cache hits in the decode (the history's hit rate = hits / lookups, server.py:5732); 0 without a cache |
| 10 | `lookups` | int | expert-cache lookups; 0 without a cache |

Invariants (serve/test_engine_contract.py:212-236): `generated` = number of T lines; `prompt_tokens = len(ids)`;
`drafts_accepted <= drafts_offered`; `0 <= reused <= prompt_tokens`; `hits <= lookups`; `finish` = `length` means
`generated == max_new`; `stop` means the last T is an end id and no earlier T is.

`cancel` that nobody asked for (no STOP or PAUSE for this request, no STOP / WRAP / QUIT for all, the client still
there) is read as the engine's own stop on an error and becomes an EngineFault (server.py:1550-1575, #827): an
engine MUST NOT end a request with `cancel` on its own except right after an ERR. The OpenAI API maps `cancel` to
`stop` (server.py:6067), the Anthropic API to `end_turn` (server.py:6372-6374); the service decides an answer's own
finish from the tokens (server.py:5207, 5471, 5517), so `length` / `stop` must be right for the tools and tests.

### 4.9 ERR

`ERR <message>` (server.py:1837-1840; several conversations: `ERR <rid> <message>`, server.py:2052-2054).

- For a GEN / GENI: the engine writes `ERR <message>` and then, in the same flush, `DONE 0 <len(ids)> 0.0 0.0 cancel
  0 0 0 0 0` (0 when it could not count the ids). The server waits only ERR_DONE_S = 0.5 s for that DONE
  (server.py:1896-1918): a DONE written later would end the NEXT request. Between the ERR and its DONE only STAT and
  NOTE lines may come: any other line ends the wait (server.py:1917-1918) and leaves the DONE to the next request.
  maya-ds4, maya-mm3 and maya-ling do so (serve/test_ling_contract.py:192-196).
- Mid-answer (after some T lines): `ERR <message>` then `DONE <n> ... cancel ...` the same way; nothing more.
- Refused before anything is read (no PP line), the message naming what is wrong:
  - the ids: none, an empty one, one that is not a decimal number, < 0 or >= the vocabulary;
  - `max_new`: not a whole number, or < 1;
  - room: `len(ids) + max_new + 8 > context` (server.py:261), counted without overflow for a `max_new` of any length
    (`GEN 9223372036854775807 ...` and longer ones are refused: "there is room for <r> new tokens");
  - a field between `max_new` and the ids that is not `key=value`, or has an empty key;
  - a known key's value (3.2): a real number (`temperature`, `top_p`, `min_p`, `penalty_repeat`, `penalty_freq`,
    `penalty_present`) that does not parse or is not finite once it is a float (`nan`, `inf`, `1e39`);
    `penalty_repeat <= 0`; `top_k`, `penalty_last_n` or `think_budget` not a whole number, `penalty_last_n < -1`,
    `think_budget < 0`; a `seed` that is not all decimal digits (`-1`, `+5`, `1x`, `1.5`, empty); a `think_end`, a
    `logit_bias` id or a `stop_ids` id outside the vocabulary; a `logit_bias` entry without `:<bias>` or with a
    `nan` bias; `logprobs` not a whole number from 0 to INFO `logprobs`; `cvec` or `ablate` not 0 or 1;
  - GENI on a text-only engine.
- Refused once the answer starts: every token banned by `logit_bias` (ERR before the first T).
- `<message>` is one sentence for a person: the server raises it as the request's error (server.py:1840, 5701-5706).
- `non-finite` in the message (server.py:603-604) means a NaN or an infinity: the engine has dropped the
  conversation's state; before the first token the server runs the request again from token 0, once
  (server.py:5352-5373), after it the answer ends as an error (server.py:5683-5700).
- For a control line (VLEND, VRECLAIM, an unknown command): `ERR <message>` alone (server.py:1934-1939).

### 4.10 NOTE

`NOTE <text>`, any time outside a T / LP pair: printed as `[maya] <text>` (server.py:1199-1200, 1828-1829,
1348-1350, 2138-2139). For what the user should see in the server window (a kept conversation written, `--parallel`
lowered); not for per-token chatter.

## 5. Control lines

The rule of order: a STOP / PAUSE / WRAP applies to the request whose GEN came before it on stdin and whose DONE has
not been written; one that comes when every GEN read so far has its DONE is a stray and is ignored. (A reader thread
that tracks "a GEN read, its DONE not written yet" does it; clearing a flag at the next GEN's start is not enough
when the STOP comes after that GEN in the same write.)

### 5.1 During a request

| Line | Effect | Reply |
|---|---|---|
| `STOP` (several: `STOP <rid>`; bare = all) | end at the next step: between two decode steps, or between two prompt chunks while the prompt is read (server.py:1851-1852) | the request's `DONE ... cancel ...`; T lines already computed may still come first |
| `PAUSE`, `PAUSE keep` (several: `PAUSE <rid>[ keep]`) | as STOP, and the state keeps everything written: prompt + the T tokens, the last one not yet read, so the follow-up `prompt + written` reads one token (server.py:2088-2093; tools/test_mm3_serve.py:55-62: `reused == len(follow) - 1` and the same tokens as without the pause). `keep`: first set the prompt's own state aside for the chat's next turn (section 7.3) | `DONE ... cancel ...` |
| `WRAP` | the server is stopping (server.py:1941-1948, 8736-8756): a request still thinking (it has `think_end` and has not written it) writes `think_end` as its next token, then answers on to an end id or `max_new` (WRAP does not end it); without `think_end`, or with the reasoning closed, nothing changes | none |
| `QUIT`, the end of stdin | as STOP, then the process ends as 5.2 says (`close()` sends STOP before QUIT anyway, server.py:2122-2125) | the request's `DONE ... cancel ...`, then NOTE lines at most |

STOP and PAUSE are sent by: a client that goes away or a consumer that stops early (server.py:1841-1849, 2055-2060),
the server's soft close of the thinking (section 6.3), the loop guard and the stop ids it sees in the answer
(server.py:5511-5517), a fair slice when another request waits (PAUSE, server.py:5049-5063), shutdown (stop then
close, server.py:8749-8756) and `close()` (STOP then QUIT, server.py:2122-2125).

### 5.2 Between requests

| Line | Reply | Server |
|---|---|---|
| `STOP`, `PAUSE`, `PAUSE keep`, `WRAP` | none: ignored (a stray: `close()` always sends STOP before QUIT, server.py:2122-2125; a consumer's STOP can cross its DONE, server.py:1841-1849). An answer here would be read as the next request's line | |
| `QUIT` | none; NOTE lines MAY come (server.py:2138-2139); exit code 0 within MAYA_ENGINE_QUIT_S (50 s), after writing what it keeps (docs/SETTINGS.md:2181) | server.py:2116-2143, 1274-1286 |
| end of stdin | as QUIT | |
| `VLEND` | `VLENT ...` once the expert cache's tail is freed for the external encoder; ERR on an engine that lends nothing (serve/test_engine_contract.py:269-277) | server.py:1920-1939, sent only with INFO `vision_lend > 0` (server.py:8563-8569) |
| `VRECLAIM` | `VRECLAIMED ...`, or ERR | as above |
| any other line | `ERR <message>` (serve/glm_dsa_fake_engine.py); an empty line is ignored | |

### 5.3 Timing the server expects

- A line at least every few seconds while it works: the server's waits are 10 s (server.py:1775; several
  conversations: CANCEL_POLL_S 0.2 s steps, server.py:980) and each silent wait becomes a heartbeat to the client
  (server.py:1788). PP lines are those heartbeats while a prompt is read.
- The stall watchdog (MAYA_ENGINE_STALL_S, 90 s): an engine that writes nothing for that long during a request AND
  uses under 2% of a core, under 1 MiB of disk and no GPU is ended (server.py:939-951, 981-989, 1401-1430). A
  working engine is never ended.
- After STOP: one conversation, the server waits for the DONE as long as it takes and says so after MAYA_DRAIN_S
  (60 s, server.py:968-979, 1849-1892); several, it gives up after MAYA_DRAIN_S. So one prompt chunk MUST take well
  under a minute (`--prefill-chunk`).
- QUIT: MAYA_ENGINE_QUIT_S (50 s); shutdown first gives a running request MAYA_ENGINE_WRAP_S (40 s) after WRAP
  (server.py:8736-8756).
- "At the next step", as the contract test measures it: after a STOP, PAUSE, WRAP or QUIT is sent, at most 2 T lines
  come later than 1 s after it (for WRAP: before `think_end`), and the DONE within 10 s (MAYA_TEST_LATE_S,
  MAYA_TEST_REACT_S). Time, not a token count: a tiny test model writes thousands of tokens a second, so a few
  dozen are under way by the time a line crosses the pipe, while a big model's step can take a second.

## 6. The thinking budget

### 6.1 What the server sends

The config's `"thinking_budget"` (32768 by default, 0 = none; docs/SETTINGS.md:539-549) becomes the request's
`think_budget=<n> think_end=<id>` when the thinking is on and the template's `</think>` is one token (server.py:
3205-3208, 5283-5286, 5324-5325). The budget sent is the HARD one: the server lowers it for a tiny `max_new`
(<= 1024: a quarter kept for the answer) and otherwise adds THINK_GRACE (512) to the soft budget it sends (6.4)
(server.py:611-618, 4723-4740). A continuation call of the same answer gets the budget minus what was written, and
none once `think_end` was written (server.py:4742-4759).

### 6.2 What the engine does

- `think_budget=N think_end=E`: the reasoning is open when the request starts (the prompt ends inside it). If the
  first N tokens written do not include E, the engine writes E as token N + 1 (forced: no sampling, no bias or
  penalty applies to it), feeds it as the next input, and decodes the answer on in the same request (server.py:
  5283-5284; the server logs "thinking reached its budget" when token N + 1 is E, server.py:5447-5453). Once E is
  written (forced or by the model) the budget is over for the request: nothing more is forced.
- `think_end_also=A` (with the two keys; the server sends A = `<tool_call>` for Qwen4): A written in the reasoning
  ends it as E does - the budget is over and nothing is forced (llama.cpp c1ba741d ends Qwen4's reasoning at
  `</think>` or `<tool_call>`). An id outside the vocabulary: ERR. Without `think_budget`/`think_end` it is ignored.
- E counts as a written token: a T line, one of `generated`, one of `max_new`.
- `WRAP` forces E at the next token in the same way (5.1).
- Without the keys nothing is forced, and WRAP changes nothing.

Checks: serve/test_engine_contract.py:255-267 (`think_budget=4` puts E within the first tokens; WRAP after the
second token puts E within the next few), serve/test_ling_contract.py:181-190.

### 6.3 The soft close is the server's (unless the engine closes it, 6.4)

For Qwen the server itself closes the reasoning at a sentence or line end once the soft budget is passed: it STOPs
the engine, appends E (for the Qwen3.x template it re-renders the reasoning's tail first, so the new prompt leaves
the old one a few tokens before its end: server.py:4761-4800) and starts a new call with `prompt + reasoning + E`
and no budget (server.py:5071-5089). The engine sees a STOP and then a prompt that continues (most of) the previous
one: section 7 makes that cheap. An engine that advertises INFO `think_soft=1` does the close in its own decode
instead and gets the stop tables with the request (6.4); the server's close is then not used.

### 6.4 think_soft: the engine's own soft close

`think_soft=<n> think_stop=<ids> think_weak=<ids> think_dig=<ids>` (server.py:1683-1685, 661-683): after n reasoning
tokens close at the next token that ends a sentence or a line: one in `think_stop`, or one in `think_weak` when the
token before it is not in `think_dig`; `think_budget` stays the hard limit. Qwen4's template sends the keys with the
stop tables when the engine says INFO `think_soft=1` (server.py:5446-5455); an engine that does not say so gets no
tables, and the server closes the reasoning itself (6.3).

The close is the WRAP branch of the decode (5.1): the boundary token is written, `think_end` is the next token
(forced: no sampling, no bias or penalty), the answer goes on in the same request, and nothing more is forced once
the reasoning is closed. Without `think_end` the tables force nothing. The token before the first written one is
the prompt's last: a request restarted inside the reasoning (a PAUSE slice, the loop guard, a fair slice: 7.2) has
that predecessor in its prompt, and the server sends the tables again with `think_soft` lowered by what it kept.
An id outside the vocabulary, or `think_soft` not a whole number `>= 0`: ERR.

## 7. The conversation cache

### 7.1 What the server relies on

- Every request carries its whole prompt (3.1); the engine keeps what it read and reuses the longest prefix it can
  restore exactly. `reused` (DONE field 8, PP's `reuse`) says how many prompt tokens were not read.
- **Exactness**: what a request writes MUST NOT depend on what was reused - a greedy request writes the same tokens
  after a reuse as from token 0 (tools/test_mm3_serve.py:58-62), a seeded one the same tokens too. The contract test
  compares token for token (as tools/test_mm3_serve.py does), so a prompt read in chunks and the same tokens read one
  at a time must give the same greedy choices; an engine whose chunked prompt path rounds differently from its decode
  can flip a near tie there (an open question of this step).
- The patterns the server produces:
  1. the same prompt again (a regenerate; serve/test_engine_contract.py:238-242 expects `reused > 0`);
  2. the prompt + all the previous call wrote (fair slices after PAUSE, the loop guard, the thinking restarts and
     the soft close: server.py:5049-5100, 5472-5507; merge_calls and own_prompt_figures count those calls' figures,
     server.py:5806-5840): `reused == len(follow) - 1` after a PAUSE (tools/test_mm3_serve.py:58-61);
  3. the previous prompt + a rewritten tail of what was written (the soft close re-renders the reasoning's trailing
     whitespace, so the new prompt leaves the old state a token or two before its end: server.py:4761-4800);
  4. the chat's next turn. For a Qwen3.x template the server puts the ids the engine read and wrote in place of the
     history's re-tokenized text wherever the text matches byte for byte (`_note_written` and `_as_written`,
     server.py:4810-4856, the last 4 answers that ended at a stop id), so a history that holds the previous prompt
     and its answer whole goes on from the previous state (pattern 2); a history that drops the reasoning leaves the
     previous prompt where its last assistant turn starts (`<|im_start|>assistant`), a few tokens before its end.

### 7.2 qwen4moe: recurrent state

The Gated DeltaNet layers keep a fixed-size state per layer that cannot be rewound; the attention layers' KV can be
cut to any length. Reusing position p therefore needs a restore point at p: the uncuttable part of the state
(docs/maya-core/STATE.md section 3: the GDN S and conv windows, the PLE conv window, the MTP pending row), fixed in
size whatever p, on every backend; restoring it cuts the K/V, the indexer keys and the cells back to p
(maya-core/q4_convo.h holds the rules):

- the live state is kept after each request: prompt + written tokens, the last written token not read (also after
  STOP, PAUSE and an end id; a request stopped while its prompt is read keeps what it read);
- points are planned before a prompt is read, in this order of priority: `len(prompt) - 1` (before the last prompt
  token); the root (`shared=`, else where the prompt's second turn token `<|im_start|>` is: the end of the system
  prompt and tools); where its last `<|im_start|>` is (a next turn that drops the reasoning leaves the previous
  prompt there: pattern 4); `marks=` and `tail=` (7.4); one every `MAYA_Q4_SNAPSHOT_EVERY` tokens (4096; the
  latest first); then one every `MAYA_Q4_SNAPSHOT_WRITTEN` written tokens (1024), so a restart inside the answer
  (the soft close, the loop guard, a fair slice: pattern 3) re-reads at most that many. The turn token's id is
  found by its text in `tokenizer.ggml.tokens`;
- a new prompt goes on from the longest of: the live state when it is a prefix of the prompt and shorter than it;
  a point whose tokens are a prefix of it, shorter than it (one token at least is read, for the logits); a kept
  conversation (7.3) that goes further. That gives pattern 1 `len - 1`, pattern 2 `len(follow) - 1`, pattern 3 the
  last written-token point (or the prompt's `len - 1`), pattern 4 the last turn point; a prompt that shares nothing
  reads from 0 with `reused = 0`;
- they are bounded twice: at most `MAYA_Q4_SNAPSHOTS` / `--prompt-cache` (8) and at most `MAYA_Q4_SNAPSHOT_MIB` MiB
  together. The budget counts its peak: room is made BEFORE a point is taken (the backend says what a point at a
  given length will hold), so neither limit is passed at any moment, not even while a prompt is read. The least
  recently used (taken or restored) are given up first, a root point last; a point larger than the whole budget is
  not taken, and 0 keeps none (a prompt is then reused from the live state only). The budget's default is what one
  sequence holds at the full context (its recurrent state and its K/V at `--max-context`); since a point is the
  recurrent state alone, that holds many. The start's log says both limits (`maya-core: env ...`, 9.4);
- reuse can be turned off for cold measurements: `MAYA_Q4_NO_REUSE=1` at the start, or `cold=1` on one request,
  reads every prompt from token 0 (nothing of the live state and no kept conversation is taken back) while the
  state, its restore points and the kept conversations are still kept, so the tokens are those of a warm request.

### 7.3 PAUSE keep and kept conversations

`PAUSE keep` comes on a request's first fair slice (server.py:5053-5056): "the engine first sets its prompt's state
aside for the chat's next turn, whose history does not repeat the answer as written" (server.py:2088-2093). The
engine pins the conversation: when another prompt takes its place, it is set aside (as bytes: the sequence's state
and its restore points, STATE.md sections 2 and 3) and given up last, until a prompt continues it or takes it back
(its next turn goes on from its `len - 1` or last-turn point; a prompt that only shares its root point is another
conversation: the pinned one is set aside before the live sequence goes back to the root). This needs a backend that writes its state as bytes
(`state_io`; the CPU reference does).

With `MAYA_Q4_SLOT_KEEP=1` every conversation is kept that way (the DeepSeek design: docs/SETTINGS.md, "DeepSeek:
conversations kept"): when a prompt continues a kept conversation further than the live one, the live one is set
aside and the other taken back, reading only its new tokens; a live conversation that a prompt would cut by
`MAYA_Q4_SLOT_MIN` tokens or more is set aside first (an agent's parent stays whole while a worker goes on from the
shared system prompt's root point). At most `MAYA_Q4_SLOT_CAP` are kept, within `MAYA_Q4_SLOT_MIB`, the least
recently used given up first. At QUIT and at the end of input the live and kept conversations (the most recently
used first, within `MAYA_Q4_SLOT_FILE_MIB`) are written to `MAYA_Q4_SLOT_FILE` under a temporary name and renamed;
the next start reads them back as kept ones, all that was written (before READY). The file (STATE.md section 4) is tied to the engine version, the model
file (name, size and a fingerprint of its bytes), the architecture, the K/V type and the MTP flag; each conversation has its own CRC-32 and is
checked again by the backend before it is used; a file or record that fails a check is skipped (a `slots:` log line,
9.4) and the prompt reads from 0. The dashboard's context reload ends the engine with QUIT (1.1), so its kept
conversations survive the reload (a larger context reads them all; a smaller one refuses those longer than it).
Conversations with pictures are kept: their state is read again with the same pictures at the same positions (the
rows are kept by the picture's pixels and its position, so the tower does not run again), and a prompt whose pictures
are not the ones its state was read with - other pixels, or the same picture somewhere else - reads the state from 0.
A GENI to an engine started without `--mmproj` is refused (ERR naming the flag).

When `MAYA_Q4_SLOT_DIR` is set, the same kept-conversation rules use the shared directory store (STATE.md section 4.1):
each conversation is one atomic `Q4CE` file under a model/engine identity namespace; startup reads the most recent
matching entries up to `MAYA_Q4_SLOT_CAP` (+2), and saves write the live and kept entries and evict the oldest
entries across all models/identities when `MAYA_Q4_SLOT_DIR_MIB` or `MAYA_Q4_SLOT_DIR_ENTRIES` is exceeded. The
directory can be shared between hosts with the same model and compatible settings; records remain CRC-checked and
backend-checked and a foreign or damaged entry is skipped. The single-file `.q4slots` format stays the default when
`MAYA_Q4_SLOT_DIR` is unset.

### 7.4 Restore points from the server (`marks=`, `tail=`, `shared=`)

`marks=<p>,...`, `tail=<p>`, `shared=<p>` name positions of this prompt where a later prompt is likely to leave it:
the start of the last user turn, a position `MAYA_DS4_RESTORE_TAIL` (512) tokens before the end, the end of the system
prompt and tools; none below 1,024 (server.py:992-1069, 1705-1719; docs/SETTINGS.md:2191-2260). qwen4moe takes a
point at each while it reads (7.2's order of priority: after `len - 1`, the root and the last turn token; `shared=`
replaces the second-turn-token root); a position outside `1..len(prompt) - 1` or below what is reused is ignored; a
value that does not parse refuses the request (4.9). The server sends them for the Qwen4, DeepSeek and Ling templates
(server.py:5461-5477; the Qwen4 turns are read by serve/qwen4moe_chat.py, checked by serve/test_qwen4moe_shared.py).
A request that carries none (an engine test, a tool) is read as before: qwen4moe finds the root and the last turn from
the turn token itself.

### 7.5 The state's size (`kv_cap`, `kv_used`)

- INFO `kv_cap=<MiB>` and every STAT's `kv_cap`: what one conversation's state holds at the full context (the
  uncuttable part plus `context` inputs of K/V, indexer keys and cells: backend_memory's `state_per_seq +
  context * kv_per_input`), in MiB with 3 decimals.
- STAT `kv_used=<MiB>`: what the conversation state holds now: every backend sequence, every restore point and the
  kept conversations set aside as bytes (7.3), in MiB with 3 decimals.
- `kv_gb` / `kv_ctx` stay the server's, derived from the GPU log line (9.3); DONE keeps its ten fields. No server
  reader of `kv_cap` / `kv_used` exists yet: they reach `/metrics`' engine object (INFO) and the STAT values as they
  are, for the Monitor to show later.

## 8. Drafting

- The start chooses (`--drafting`, a stderr line `drafting: <choice> - <why>`, tools/maya_bench.py:122-159):
  - `off`; `mtp`: the MTP block inside the model file (none when the file has no usable one); `lookup`: the prompt
    lookup; `on` and `mtp+lookup`: both.
  - `auto` (the default): the `--cal-file` record for this model file, backend, engine version and PC (a line
    `drafting model=<file>:<bytes> backend=<b> engine=<v> host=<key> choice=<c> spec_min_p=<p> tok_s=<x>
    off_tok_s=<y>`; the store's key is maya-core/q4_cal.h's: `host` is this PC's CPU and RAM (/proc on Linux, the
    registry's `ProcessorNameString` and `GlobalMemoryStatusEx` on Windows) and - once a GPU backend passes them -
    devices and driver, so a new GPU, driver or CPU makes the record stale and it is read as absent; `engine` is the
    build's version (`git describe --dirty` at configure time, so a rebuild after a commit is another build and its
    records are not read), `model` the file's name and byte count; other lines of the file are kept; written to a
    temporary name, flushed to the disk and renamed over). A system that can tell neither (no /proc, no Windows) makes
    every part "unknown", and its records are checked against their engine version, model and backend only.
    `--recalibrate` measures again what a record says; `--ignore-cal` reads nothing and writes nothing; `--info`
    prints the key as `cal_host <key> (<parts>)`, so tools/calibrate_qwen4moe.py and tools/qwen4moe_setup.py compute
    the same one, and `cpu_threads_default <n>`, the threads a start uses with no flag and no record (the physical
    cores), which is what tools/calibrate_qwen4moe.py measures its candidates against. Without a record,
    and with requests to
    measure on (`--draft-ids <file>` or `MAYA_Q4_DRAFT_IDS`: a line of comma-separated ids each, in the model's chat
    template), every choice decodes them greedily, 48 tokens each; the fastest wins when it is at least 5% faster than
    `off`, and is written to the cal-file (`measuring this PC once, before the first answer: drafting (...)`,
    `measuring this PC: <i> of <n> choices done in <s> s - about <r> s more`, `measured this PC once in <n> s:
    drafting - <choice> (...)`). A choice whose greedy tokens differ from `off`'s turns drafting off (a WARNING).
    Without requests: the backend's default, `off` on the CPU reference (a GPU backend: the MTP block on a model
    with one). The server sends them (1.2, `child_env`): QWEN4_DRAFT_QS (a code request, an explanation, a plain
    one) rendered in the model's own chat template with thinking off and tokenized by its own vocabulary, into
    `data/qwen4-draft-ids-<tag>.txt` (the name hashes the vocabulary, its merges, its tokenizer.json and the
    template, so another model or tokenizer writes its own file), once, and for `auto` alone - a config that names
    no mode starts in the engine's own default, auto, and gets them too.
  - `--spec-min-p <p>` sets the MTP draft's confidence floor (default 0.5).
- INFO: `spec=<choice>`, `mtp=0|1`, `lookup=0|1`, and `spec_min_p=` with a source on; the generic `mtp=` and
  `lookup=` drive the Monitor's Speculation without a server change (server.py:3031-3057).
- Request keys (3.2): `spec=<1..16>` the inputs one round checks (1 disables drafts, default 4 before calibration), `spec_n_min=<0..15>` drafts
  offered whatever their confidence; `spec_min_p=<0..1>` the floor of one MTP draft; `spec_cum=<0..1>` the floor of the
  drafts' joint confidence (0: off); `suffix_draft=0|1|<2..64>` the prompt lookup off / on / on with that shortest
  suffix (default 2); `lookup_trust=0|1` a lookup proposal offered whole; `spec_adapt=0|1` opt-in adaptive MTP draft
  length held to each position's measured worth (default 0: off); `spec_mtp=0|1` the MTP block off / on. A
  request can turn a source off, never on one the start did not choose.
- A round appends the last written token and its drafts in one step and reads every row; a token is written from the
  row at its own position, through the same sampler calls as without drafts, so a greedy request, or one whose drafts
  are point masses, ends a request (an end id, `max_new`, a stop id, the thinking budget, STOP / PAUSE / WRAP) at the
  same token. Rejected drafts go back through a restore point. A greedy request writes the same tokens with and
  without drafting on the CPU reference (its batched rows are bit-equal to single steps:
  tests/maya-core/test_draft.cpp); a sampled one keeps the plain draw's distribution and a seed its tokens
  (`maya-core --sampler-test`): the MTP head's draft is drawn from its own
  distribution q, with the request's sampler settings on both sides, it stands with probability min(1, p(d)/q(d)),
  and a rejected one writes a draw from max(0, p - q) (the lookup's drafts and a backend without `draft_row` stay
  point masses: d stands with probability p(d)).
- Per request: DONE fields 6-7 and the DP line (4.7), with `ds_*` for the MTP drafts and `lk_*` for the prompt lookup.

### 8.1 Drafting across slots

With `--serve --parallel N` and N > 1, `--drafting auto` and `off` select plain batched decoding.
Explicit `mtp`, `lookup`, `mtp+lookup` and `on` enable the requested sources. A GEN can narrow those
sources. Each drafting slot has its own decoder. On multiple GPUs with per-slot verification windows
of at least two tokens and more than one decoder, the scheduler collects proposals from ready slots
and submits them for verification as a batch. Each decoder then commits its accepted prefix and rolls
back rejected tokens independently. Otherwise each slot finishes its drafting step before the next
slot starts. Read `DP <rid> ...` and `DONE <rid> ...`
per request (3.4, 4.7-4.8). DFlash2 uses the [one-shot CLI](../QWEN4.md#parallel-requests-and-drafting)
and cannot be requested through GEN.

## 9. stderr: what the server and the tools read in the log

### 9.1 While the engine starts (server.py:1091-1149, `narrate_start`)

| Phrase in a line | The server says |
|---|---|
| `PLE on` or `expert arena:` | the PC may freeze for 1-3 minutes while RAM is pinned (only for a real pinning step) |
| ` loaded ` and `GiB at` | `[maya] experts loaded: <rest of the line>` |
| `expert cache ` and ` slots, ` (without `auto`) | `[maya] filling the GPU's expert cache (...)` |
| `session is up` | `[maya] almost ready ...` |
| `measuring this PC once, before the first answer:` | the first start measures the PC (`... drafting` for a drafting measurement) |
| `measuring this PC: <i> of <n> choices done in <s> s - about <r> s more` (server.py:1072) | the time left |
| `WARNING - <text>` | `[maya] WARNING: <text>` |

### 9.2 Afterwards

- `--report` keeps the lines maya.py's REPORT_LINES matches (maya.py:7700-7709): GLM's, DeepSeek's, MiniMax's
  (`^maya-mm3:`), Hy4's and Ling's (`^maya-ling:|^ling `) prefixes, and in any line `ERR`, `error`, `failed`,
  `out of memory` (case-insensitive). The server keeps its own copy (server.py:256-257: GLM's, DeepSeek's prompt line
  and Ling's prefixes, the same words and also `WARNING`); serve/test_engine_contract.py:194 reads the server's,
  serve/test_ling_contract.py:145 maya.py's. STAT_DECODE `glm stat: decode ([\d.]+) ms/tok` (maya.py:7710) is GLM's.
  Of qwen4moe's lines only an `error:` line (and in the server's copy a `WARNING` one) matches today:
  `^maya-core:|^qwen4moe ` has to be added to both (Step 7, not this step's files); the contract test checks its
  lines against that pattern and against maya.py's REPORT_LINES only once it knows the prefix.
- The death note (1.6): `issue #29`, `a GPU's state is unknown`, `Assertion`, `terminate called`, `what():`,
  `GGML_ASSERT` (server.py:1353-1386).
- The setup screen: GLM's tier warm-up WARMING / WARMED and MEASURE_LEFT (tools/setup_bridge.py:22-24).
- tools/maya_bench.py reads stdout before READY and the log: DRAFT_LINE `^(?:INFO )?drafting: (.+?)(?: - |, \d|$)`,
  MEASURED_LINE, MEASURING_LINE (tools/maya_bench.py:122-125), `VRAM dev=(\d+) ` and GLM's layout lines
  (tools/maya_bench.py:556-614).

### 9.3 GPU path (later)

- `<CUDA|HIP><n> VRAM before the expert pool: ... state/KV (<ctx> ctx) <GB>` - regex
  `\b((?:CUDA|HIP)\d+) VRAM before the expert pool:.*?state/KV \((\d+) ctx\) ([\d.]+)` over the log since this start
  (at most 8 MiB): INFO `kv_ctx` (the largest ctx) and `kv_gb` (the sum) (server.py:1245-1260; the KV per token on
  the Settings page, settings.js:521).
- stdout `VRAM dev=<n> pci=<bus id> total=<B> free=<B> weights=<B> kv=<B> ... layers=<a>-<b>`: the byte counts of
  serve/gpu_map.py:11-12 (`total free weights kv kv_ram act drafter window pool tail borrow vision vision_own prompt
  tp helper`), `dev` required; a later VRAM line for the same `dev` replaces it (server.py:1323-1328).

### 9.4 qwen4moe's own lines

| Line | When |
|---|---|
| `maya-core: <version>, <cpu features>, <threads> threads` | first line of every start |
| `maya-core: <file> is Qwen4, decided by <signal>` | start: the plan 2.3 signal that decided (`tokenizer.ggml.pre "qwen4"`, `the chat template's text (...)`, `the chat template (it has the <|im_start|>tool turn)`, `the trunk layers (<n>; Qwen3.8 has 48)`) |
| `maya-core: model <file>: <arch>, <layers> layers (<gdn> recurrent, <attn> attention), <experts> experts top-<k>, vocabulary <n>, trained context <n>` | start |
| `maya-core: weights loaded <x> GiB at <y> GB/s` | start (the narrator's " loaded " / "GiB at") |
| `maya-core: <flag> <value>: a GLM engine's flag (...), ignored` | start, one per GLM flag in the args (1.1) |
| `maya-core: env MAYA_Q4_SNAPSHOTS=<k> MAYA_Q4_SNAPSHOT_MIB=<m>[ (the default: ...)] MAYA_Q4_SNAPSHOT_EVERY=<n> (...)` | start: the knobs (1.2, 7.2) |
| `maya-core: context <n>, kv <f16|q8> ... <x> GiB at the full context, recurrent state <y> MiB, restore points at most <k> and <m> MiB (...)` | start |
| `maya-core: env MAYA_Q4_SNAPSHOT_WRITTEN=<n> (...)[ --prompt-cache <k>]` | start (7.2) |
| `maya-core: env MAYA_Q4_NO_REUSE=<0|1> (<why>)` | start: reuse on, or every prompt read from 0 (7.2) |
| `maya-core: env MAYA_Q4_SLOT_KEEP=<0|1> ...` | start: the kept conversations' knobs and file (1.2, 7.3) |
| `maya-core: slots: set aside / took back / gave up / read <n> conversations from <file> / wrote <n> conversations (...) to <file> / ... is not read: <why>` | kept conversations (7.3) |
| `maya-core: end ids <id> <text>, ... (llama.cpp's end-of-generation set ...; Maya's server stops on <|im_end|> and <|endoftext|> only, ...)` | start: the end set (4.4); `end ids <ids> (--eos)` with `--eos` |
| `drafting: <choice> - <why>` | start |
| `maya-core: session is up (serve, context <n>)` | right before READY |
| `qwen4moe serve: prompt <n> tokens (<r> reused) in <ms> ms, <x> tok/s; decode <g> tokens in <ms> ms, <y> tok/s; <finish>` | each request, before its DONE |
| `maya-core: WARNING - <text>` | something the user should act on |
| `maya-core: error: <text>` | a failure (also the last line of a start that fails; `<file> is Qwen3.8-Flash-Next, not Qwen4 (no Qwen4 signal: ...)` for a Qwen3.8 file, exit code 2) |
| `maya-core: the protocol output closed; ending` | stdout closed under the engine: exit code 1 (1.6) |
| `maya-core: env MAYA_Q4_WATCHDOG_S=<n> (...)` | start: the watchdog (1.6) |
| `maya-core: --repeatable: on (...)` | start, with `--repeatable` (10.1) |
| `maya-core: --ids: prompt <n> tokens in <ms> ms; <g> tokens written in <ms> ms (<why it ended>)[; temperature <t>, seed <n>][; <r> rows to <file>][; the text on stdout]` | a one-shot run (10.1): `<why it ended>` is `ended at an end id`, `-n reached (--no-stop)` or `-n reached`; `temperature <t>, seed <n>` a sampled run (the drawn seed, when `--seed` was not given); `rows to <file>` `--dump-logits`; `the text on stdout` `--print-text`, whose line of ids is then on stderr |
| `parts-check: <n> prompt tokens read in 1 step and in <k> parts of <p>: the last row is the same bit for bit (largest difference <d>), the <g> tokens after it the same[: <ids>]` | stdout of `--parts-check` (10.1): `DIFFERS` / `DIFFER` in place of the two verdicts when they do not agree, and then exit code 1 |
| `maya-core: the watchdog: request <n> made no progress for <s> s (a hang, issue #29) - the engine ends (exit 4)` | a hang: the last line, exit code 4 (1.6) |

## 10. Day one and later

### 10.1 The proposed command line

```
maya-core --serve --model <model.gguf> --max-context <N> [--kv FORMAT] [--drafting auto|on|off|mtp|lookup|mtp+lookup]
              [--spec-min-p <p>] [--draft-ids <file>] [--gpus <list>] [--cpu-threads <N>] [--prefill-chunk <N>] [--reserve-gb <GB>]
              [--profile <file>] [--cal-file <file>] [--parallel <N>] [--layer-split <v>] [--eos <id,...>]
```

The flag names follow plan 5.2 (docs/QWEN4MOE_PLAN.md:107-108: `--serve --max-context --kv --drafting auto|off
--gpus --cpu-threads --prefill-chunk --reserve-gb --profile --cal-file`). The model is `--model <file.gguf>`, the
name maya-ling's contract test starts it with (serve/test_ling_contract.py:54: `--serve --model <gguf> --ctx <N>`);
Ling's two other names for it, `--gguf` (its setup's config, maya.py:13203) and `-m` (serve/models.py:172), are
aliases, and so is Ling's `--ctx` for `--max-context`. The setup's config `"args"` would be, as Ling's
(maya.py:13203-13220): `--serve --model <file> --max-context <N> --kv f16|q8 [--gpus 0,1] [--reserve-gb <x>]
--drafting auto|off --cal-file <dir>/qwen4moe-calibration.txt [--profile <file>]`.

Where the server reads the model file from these args (Step 7 adds qwen4moe to each): the trained context, the top
of the dashboard's Context size, comes from `--glm-pack` / `--gguf` for every family but Ling, which also has
`--model` / `-m` (server.py:8659-8664); the Models page reads it from `--glm-pack` / `--pack`, and Ling's from
`--gguf` / `--model` / `-m` (serve/models.py:290-309); serve/models.py:169-178 (`pack_of`) takes `--model` for any
family. Until then a config written with `--model` gets the fallback range, 4,096 to 262,144 tokens
(serve/models.py:48-49), whatever the model was trained for.

| Flag | Day one |
|---|---|
| `--serve` | the protocol on stdin / stdout; MAY repeat (1.1) |
| `--model <file>` (also `--gguf`, `-m`) | the model, one GGUF file (a split model's first shard, later) |
| `--max-context <N>` (also `--ctx`) | READY's context; default `min(32768, <arch>.context_length)`; the server rewrites or appends `--max-context` (server.py:1262-1272); a value above `<arch>.context_length` is used as given, with a `WARNING - ` line (READY MUST carry the value asked for) |
| `--kv FORMAT`, `--k FORMAT`, `--v FORMAT` | Side overrides win over the base in either order. See [formats, tails and build options](../QWEN4.md#choosing-the-gpu-cache). |
| `--kv-streaming MODE`, `--kv-resident N` | [CUDA host backing and residency controls](../QWEN4.md#streaming-kv-on-cuda). These settings apply to every slot at startup. |
| `--drafting auto|on|off|mtp|lookup|mtp+lookup` | section 8; `auto` without a record or draft ids is off on the CPU path |
| `--cpu-threads <N>` | default: the physical cores; INFO `cpu_threads=` |
| `--prefill-chunk <N>` (also `--prefill auto|<N>`, GLM's name: `auto` = 512) | prompt tokens per chunk (one PP each; STOP is looked at between chunks); default 512 |
| `--cal-file <file>` | the calibration store (maya-core/q4_cal.h): read at start if it is there - `run` gives `--cpu-threads` and `--prefill-chunk` where they are not given, `drafting` gives `auto`'s choice - and written atomically after a measurement; a bad file is a WARNING, never a failure; tools/calibrate_qwen4moe.py fills it |
| `--ignore-cal` | the store is neither read nor written (the flags' defaults are used) |
| `--recalibrate` | measure again what the store has (`--drafting auto`) instead of reading the record |
| `--gpus`, `--reserve-gb`, `--layer-split`, `--profile` | accepted and ignored on the CPU path (one stderr line) |
| `--parallel <N>` | conversations at once: N > 1 runs N of them, a sequence each, and READY carries `multi=<N>` (3.4) |
| `--eos <id,...>` | replaces the end set (4.4; default: llama.cpp's set for the vocabulary) |
| `--vram-reserve-mib <MiB>`, `--expert-cache auto\|<N>`, `--dflash <file>` | Legacy GLM options (1.1), ignored with one stderr line each. |
| `--prompt-cache <N>` | restore points kept per conversation, 0..64 (7.2) |
| `--repeatable` | the same bits on every run, start and lane; the CPU backend's only path is canonical, so it changes nothing there (one stderr line). With a one-shot run it refuses (exit code 2) a sampled run that has no `--seed` - a drawn seed is not the same on two runs |
| `--ids <id,...>` (also `--prompt-ids`), `--tokens <file>`, `-n <N>` (also `--n-predict`, default 16), `--dump-logits <file>` | not the protocol: a one-shot run (maya-core/q4_modes.*) over these prompt ids (a file's: separated by commas or white space). stdout: one line `ids <id>,<id>,...`, the tokens written (it ends at an end id of 4.4, which is written, or after N); stderr: the timing (9.4). `--dump-logits`: every logit row a token is picked from (with `-n 0` the prompt's last row) as int32 `n_vocab`, int32 0, then float32 rows, little-endian. Greedy unless `--temperature` says otherwise. Exit code 0; 2 for a bad id, a file that cannot be opened, a flag of the sampler or of the checks without `--ids` / `--tokens`, or these with `--serve` / `--info`; 1 for a run that fails (an id outside the vocabulary, past the context, a non-finite row) |
| `--temperature <T>`, `--top-p <P>`, `--top-k <N>`, `--min-p <P>`, `--seed <N>`, `--greedy` | the one-shot run's sampler, GEN's chain (3.2, q4_sampler.h): `--temperature` above 0 samples, `T <= 0` is refused (the run without it is greedy); `--top-k 0`, `--top-p 1` and `--min-p 0` are off; `--seed` takes decimal digits of any length modulo 2^64 (`123456789012345678901234567890` is `14083847773837265618`, the reading of GEN's `seed=`, 3.2), and without it a sampled run draws one and reports it on stderr (`; temperature <t>, seed <n>`, 9.4) so the run can be repeated. Exit code 2 for a value the sampler refuses, for these with `--serve` / `--info`, for them with `--parts-check`, and for `--repeatable` with a sampled run that has no `--seed` |
| `--print-text`, `--no-stop`, `--parts-check [--parts <N>]` | `--print-text`: the written tokens' text on stdout - the bytes serve/qwen4_tokenizer.py's pieces give, `[UNK_BYTE_0x<hex><the whole token>]` for a character outside the byte-level map as llama.cpp writes it - and the line of ids on stderr; `--no-stop`: the end ids do not end the run, all N tokens are written (`-n reached (--no-stop)`); `--parts-check`: the prompt read in one step and again in parts of `--parts` tokens (default: its length / 8), greedy: the last row must be the same bit for bit and the N tokens after it the same, the line of 9.4 on stdout, exit code 0 when they agree and 1 when they do not. Exit code 2 for a part size the prompt cannot be cut into, for any of the sampler flags or `--dump-logits` with it, and for it without `--ids` / `--tokens` |
| anything else, a missing value, a missing `--model` | `maya-core: error: <what>` as the last stderr line, exit code 2 |

### 10.2 Day one (Step 5, the CPU path)

- D1 Command line as 10.1; `--serve` twice is fine; a flag given twice (or under two of its names) takes the
  last value.
- D2 stdout start: INFO with `engine=<version> engine_kind=qwen4moe arch=<general.architecture> context=<N>
  kv=f16|q8 experts=<n> expert_slots=0 ram_slots=<n> vision=none spec=off mtp=0 cpu_threads=<n> logit_bias=1
  logprobs=20 eos=<ids>` (the end set of 4.4; `vision=qwen4moe` and its geometry keys with `--mmproj`, 3.3), none of
  the server's own names (2); nothing else but NOTE / INFO before `READY <N> stop pause`; `<N>` = `--max-context`.
- D3 stderr start: first line `maya-core: ...`; `drafting: off - ...`; `maya-core: session is up ...` before
  READY.
- D4 GEN with every key of 3.2 marked day one (`logprobs` and the engine's own `stop_ids` included); unknown keys
  ignored; whole-prompt ids on any line length; LP lines as 4.5 (`LP <id> <logprob> <id>:<logprob> ...`, six
  decimals, `-9999` for no chance) right after their T.
- D5 Replies: PP (five values, one per chunk, the last `read == total`, all before the first T), T, `STAT tok_s ms_tok`
  right after every 8th T (before the DONE when that T is the last), the 10-field DONE with its invariants, the
  `qwen4moe serve:` log line; `max_new` 1 works.
- D6 Sampling: greedy by default and with `temperature=0` (whatever sampler keys come with it); seeded requests
  reproducible; `logit_bias` and the penalties applied (llama.cpp's order: bias, penalties, top_k, top_p, min_p,
  temperature, draw).
- D7 Ends at the end set of 4.4, llama.cpp's (the end token's T last, `stop`), or at `max_new` (`length`).
- D8 The cache of 7.2: exact; same prompt `reused > 0`; the prompt + all that was written (after `length`, STOP or
  PAUSE) `reused == len(follow) - 1` and the same tokens as one request; the prompt + a rewritten tail at least
  `len(prompt) - 1`; a prompt that shares nothing `reused == 0`; a prompt stopped while it was read goes on from
  what was read; restore points within `MAYA_Q4_SNAPSHOTS` and `MAYA_Q4_SNAPSHOT_MIB`.
- D9 STOP (also between prompt chunks, and in the same write as its GEN), PAUSE, PAUSE keep, WRAP, QUIT as 5.1, at
  the next step as 5.3 measures it; stray ones ignored with no reply (5.2).
- D10 `think_budget` / `think_end` as 6.2.
- D11 ERR + DONE `cancel` in one flush for everything 4.9 lists: bad ids, a malformed line or value (non-finite
  reals, `penalty_repeat <= 0`, a seed that is not digits, ...), `len(ids) + max_new + 8 > context` for a `max_new`
  of any length (nothing read, no PP), GENI on a start without `--mmproj` and a GENI whose MMI1 file or picture
  placement the engine refuses (4.9, 3.3), non-finite logits (`non-finite` in the message, state dropped). VLEND,
  VRECLAIM and unknown commands: ERR alone.
- D12 QUIT (also mid-request: DONE `cancel` first) and the end of stdin: exit code 0 within 50 s; stdout closed: exit
  code 1 (1.6); a Qwen3.8-Flash-Next file: exit code 2 before READY (1.6).

### 10.3 Later

For the current `--parallel` protocol see 3.4 and 8.1. The original GPU plan included VRAM lines, the context-cost line, STAT tiers
(`vram_hit ram_fetch disk promo vram_used vram_slots ram_used ram_slots ram_gb vram_gb`), INFO tiers,
`reserve_short`, `arena_mib`, END (9.3, 1.6);
`cvec=`, `ablate=`; the tune key `cpu_threads`. Server-side work these need is
listed in this step's issues (web/monitor.js and settings.js entries, REPORT_LINES, models.py's trained context and
CONTEXT_TESTED and a qwen4moe branch in its `apply()` instead of GLM's flags, the server's stop ids and `ignore_eos`
bans for a Qwen4 vocabulary taking the engine's end set (4.4), the Qwen4 tokenizer's eos, the restore-point rule).

## 11. Checklist for the contract test

`serve/test_qwen4moe_contract.py` (opt-in: MAYA_TEST_Q4_ENGINE and MAYA_TEST_Q4_GGUF; MAYA_TEST_CONTEXT, by default
the GGUF's context_length up to 4096) starts the engine as the server does, `--serve --serve --model <file>
--max-context <N>`, in a scratch folder, and reads the architecture, the expert count, the end ids (4.4),
`</think>` and the vocabulary from the GGUF with its own reader (the key/value section, Python's standard library
only). Its prompts are ids of that vocabulary in a chat turn's shape (`<|im_start|> ... <|im_end|> <|im_start|> ...
<think>`); "the reference" is the prompt's greedy answer of 32 tokens with the end ids banned by `logit_bias` -100,
as the server's `ignore_eos` bans its stop ids (server.py:3266), so answers run to `max_new`; the end ids are the
engine's own `INFO eos=`. Every answered request is checked against 4.1-4.8 (PP, T, LP, STAT, the DONE's invariants)
and every refusal against 4.9 (ERR, then the DONE `cancel` within 0.5 s, nothing read). Items 24-29 start more
engines (each with its own log in the scratch folder) or write header-only GGUFs there. Each item names the day-one
rules of 10.2 it checks.

serve/test_engine_contract.py, which plan 5.1 names too, is GLM's: it starts the engine with `--glm-pack` and
`--prefill auto` and expects GLM's INFO keys (`expert_cache_mib`, `vram_slots`, `vram_gb`, `ram_gb`, `pcie_share`,
`vision_lend`), the GPU's `VRAM before the expert pool` line, the `maya generate: ... serve` banner, `glm stat:
decode` and GLM's `</think>` id (serve/test_engine_contract.py:46-55, 73, 193-236), so a qwen4moe engine cannot pass
it as it is. What it checks of the protocol itself is in this list (items 1, 2, 4, 5, 12, 16, 17, 21, 22).

1. `test_01_ready` [D1, D2] READY within MAYA_TEST_READY_S: `READY <N> stop pause`, no other flag; before it only
   NOTE / INFO / VRAM lines.
2. `test_02_info` [D2] the day-one keys (`logprobs` and `eos` included); `key=value` tokens only; none of the
   server's nine names (2); `engine_kind=qwen4moe`; `engine` not all digits; `arch` = the GGUF's; `context = N`;
   `kv` in {f16, q8}; `experts` a positive multiple of the GGUF's expert count; `expert_slots + ram_slots <=
   experts` (equal with `expert_slots=0`); `cpu_threads > 0`; `logit_bias=1`; `logprobs >= 1`; `vision` text-only
   (`none`); `spec` and `mtp` valid; `eos=` ids of the vocabulary that hold, unless `--eos` was given, the GGUF's
   `eos_token_id` and the ids of `<|im_end|>`, `<|endoftext|>`, `<|fim_pad|>`, `<|repo_name|>` and `<|file_sep|>`,
   and equal tests/maya-core/eog_goldens.json's llama.cpp set when the GGUF is one of its files.
3. `test_03_start_log` [D3] this start's log: the first line `maya-core: `, a `drafting: ` line (`off` with
   `spec=off`), `session is up`, a line `^maya-core:|^qwen4moe ` matches, `is Qwen4, decided by ` (plan 2.3),
   `MAYA_Q4_SNAPSHOT_MIB=<n>`; maya.py's and the server's REPORT_LINES keep a line once they know that prefix.
4. `test_04_greedy_gen` [D4, D5, D7] a GEN without keys is greedy: PP (five values, all before the first T, the last
   `read == total == len(ids)`, `reuse` = DONE's `reused`), T, STAT (`tok_s`, `ms_tok`) when 8 tokens or more, the
   10-field DONE, `stop` only at an end id (the last T); the `qwen4moe serve: prompt ...` log line; `GEN 1`: one T,
   the same first token.
5. `test_05_same_prompt_again` [D6, D8] the reference twice: 32 tokens, `length`, the same tokens, `reused > 0`.
6. `test_06_prompt_and_written` [D8] 8 tokens, then the prompt + those 8: `reused == len(follow) - 1`, and the next
   8 are the reference's 9th to 16th.
7. `test_07_rewritten_tail_and_unrelated` [D8] the prompt + a rewritten tail: `len(prompt) - 1 <= reused <=
   len(follow) - 1`; a prompt that shares nothing: `reused == 0`; the rewritten one again: the same tokens; the
   prompt again: the reference.
8. `test_08_sampling` [D6] seeded (`temperature=0.8 top_k=40 top_p=0.95 min_p=0.05 seed=7`) twice with another
   request between: the same tokens; `temperature=0` with sampler keys: the reference.
9. `test_09_unknown_keys` [D4] `zz_later=1 zz_list=1,2;3:4 spec=1 pcie_frac=0.5 read_chunks=2 marks=8,16 tail=24
   shared=4 cvec=1`: no ERR, the reference.
10. `test_10_penalties` [D6] neutral penalties: the reference; `penalty_present=100 penalty_last_n=4096`: no token of
    the prompt or of the answer comes again; `penalty_repeat=1.3 penalty_freq=0.5 penalty_last_n=4096` accepted.
11. `test_11_logit_bias` [D6] `<x>:100` writes x 8 times; `<first>:-100` changes the first token.
12. `test_12_stop` [D9] STOP after the third token: `cancel` at the next step (5.3).
13. `test_13_stop_in_the_same_write` [D9] GEN (a prompt longer than one 512-token chunk) and STOP in one write:
    `cancel`, at most 2 tokens.
14. `test_14_strays_ignored` [D9] STOP, PAUSE, PAUSE keep, WRAP and an empty line while idle: no reply within 0.5 s;
    the next GEN runs to `length` with the reference's tokens.
15. `test_15_pause_and_follow_up` [D8, D9] PAUSE after 6 tokens: `cancel` at the next step; the prompt + what it
    wrote: `reused == len(follow) - 1`, and the two answers together are the tokens of one request; the same with
    PAUSE keep.
16. `test_16_think_budget` [D10] `think_budget=4`: `think_end` among the first 5 tokens, the request runs to `length`
    (skipped without `</think>` in the vocabulary).
17. `test_17_wrap` [D10, D9] `think_budget=100000` and WRAP after the second token: `think_end` at the next step,
    the tokens before it the reference's, and the answer runs on (the test STOPs it 3 tokens past `think_end`); WRAP
    without `think_end`: the reference.
18. `test_18_bad_requests` [D11] the ids `-1` and the vocabulary size, an id `x`, no ids, `max_new` `x`,
    `temperature=abc`, `temperature=inf`, `top_p=1e39`, `penalty_repeat=0`, `seed=-1`, `seed=1x`: each refused
    (4.9); then the engine answers as before.
19. `test_19_room` [D11] a prompt of N + 1 ids (refused within 5 s), `max_new = N`, `max_new = 2^63 - 1` and a
    26-digit `max_new`: refused; `len(ids) + max_new + 8 == N`: accepted.
20. `test_20_geni_text_only` [D11] GENI with an SVE1 file: refused (a start without `--mmproj` names the flag; with
    it, the file is not MMI1 - 3.3).
20b. `test_34_a_chat_with_a_picture`, `test_35_encode_image_writes_those_rows`, `test_36_kept_conversation_with_a_
    picture`, `test_37_pictures_without_mmproj`, `test_38_a_broken_picture_file`,
    `test_39_the_answer_after_a_picture_sits_where_the_text_goes_on` [D11, 3.3, 7.3] an engine started
    with `--mmproj` (the tiny Qwen3-VL tower, tests/maya-core/vision/mmproj-q4vis-tiny-f32.gguf): INFO
    `vision=qwen4moe` and the geometry keys; the golden chat's GENI reads the picture once at mtmd's position and
    writes libmtmd's own tokens (e2e.q4o); `--encode-image` on the same file writes the golden's rows; PAUSE keep
    and the next turn send the picture again with the tower not run again and the answer one run's; GENI to a start
    without `--mmproj`, a truncated MMI1 file and a picture placed past the prompt's ids are each refused with the
    reason. A stand-in engine (no `--mmproj`) skips them.
21. `test_21_commands` [D11] VLEND, VRECLAIM, `ZZTOP 1` between requests: one ERR line each (never VLENT /
    VRECLAIMED); then the engine answers as before.
22. `test_90_quit_mid_request`, `test_99_end_of_input` [D12] QUIT after the second token: DONE `cancel` at the next
    step, then only NOTE lines, exit code 0 within MAYA_ENGINE_QUIT_S + 10 s; a second start (MAYA_TEST_Q4_EOF=0
    leaves it out) whose stdin is closed after the first token: DONE `cancel`, exit code 0.
23. `test_22_logprobs` [D4] `logprobs=3 temperature=0`: the reference's tokens; right after every T an LP line for
    its id, its logprob <= 0, then 1 to 3 alternatives `<id>:<logprob>`, each <= 0, most likely first, the chosen id
    first with the same figure; a request without `logprobs=`: no LP line.
24. `test_23_stop_in_a_chunked_prompt` [D9, D8] an engine with `--prefill-chunk 16` and a 700-token prompt, STOP at
    its first PP: `DONE 0 ... cancel`, the PP reads 16, 32, ... short of 700; the same prompt again: `reused` = the
    last PP's read (> 0), and the tokens the main engine wrote for it in one read.
25. `test_24_non_ascii_model_path` [1.1] the GGUF copied to `<scratch>/модель-ü-日本/q4 tiny é.gguf`: READY, the
    reference's first 8 tokens, the log names the path as given, QUIT exit code 0 (on Windows the engine rebuilds its
    arguments from the UTF-16 command line).
26. `test_25_no_restore_points` [D8, 7.2] `MAYA_Q4_SNAPSHOT_MIB=0`: the same prompt again `reused == 0` with the same
    tokens; the prompt + what was written `reused == len(follow) - 1`; the log has `MAYA_Q4_SNAPSHOT_MIB=0`.
27. `test_26_glm_flags` [1.1] `--vram-reserve-mib 512 --expert-cache auto --kv-streaming off --kv-resident 2 --dflash
    draft.gguf --prefill auto`: READY, the reference's tokens, one `..., ignored` log line per GLM flag.
28. `test_27_closed_stdout` [D12, 1.6] stdout's reader closed after READY, then a GEN: exit code 1 (not -13, a death
    by SIGPIPE), `the protocol output closed` in the log.
29. `test_28_qwen38_refused` [1.6, plan 2.3] header-only GGUFs written by the test: `qwen4exp`, 8 experts, 49 blocks
    with 1 NextN layer, `tokenizer.ggml.pre` "qwen35" and Qwen3.8's chat template (serve/chat_template.jinja): exit
    code 2, nothing on stdout, a last log line saying it is not Qwen4; with one signal each (pre "qwen4", Qwen4's
    template, a `<|im_start|>tool` turn, 41 blocks): `is Qwen4, decided by <that signal>`, then exit code 1 (no
    tensors to load).

30. `test_29_version_and_help` [1.1] `--version` prints two lines, `maya-core <version>` then its Apache-2.0 / NOTICE
    attribution line (so not a digits-only version); `--help` and `-h` print the usage
    (`usage: maya-core --serve --model ...` and its flags) plus the attribution line; each exits 0, writes nothing to
    stderr, and needs no model and no `--serve`.
31. `test_30_licence` [1.1, licence] `--licence` and its American spelling `--license` print the engine's licence in
    full - byte for byte `maya-core/LICENSE` (unmodified Apache License, Version 2.0) followed by root `NOTICE` - and
    exit 0, nothing on stderr, no model needed.
32. `test_31_cold` [7.2] `cold=1` on a request reads its prompt from 0 (`reused 0`) and writes the warm request's
    tokens; the points it took still serve the next warm request; `MAYA_Q4_NO_REUSE=1` does it for every request of
    a start (its log line says so) and, with `MAYA_Q4_SLOT_KEEP=1`, a conversation set aside is not taken back -
    while the same requests with reuse on do take it back; `cold=2` is refused.
33. `test_32_kept_conversations` [7.3] the kept conversations' file through the real engine: an agent's parent is set
    aside when a worker behind the same system prompt takes over, written at QUIT (`slots: wrote N conversations`),
    read before the next READY (`slots: read 2 conversations`), and its next turn reuses its prompt's end with the
    same tokens.
34. `test_33_tail_position` [7.4] `tail=<pos>` keeps a restore point at a position of the prompt: a later prompt that
    leaves this one there goes on from exactly `pos`; without the key it goes back to the prompt's own point (a
    lesser position).
35. `test_02b_steering` [2, 3.2] an engine started with `--control-vector-scaled FILE:1 --cvec-mode project --ablate
    FILE --ablate-default off` (a control vector the test writes with the model's hidden size): INFO `cvec=1` and
    `ablate=1 ablate_default=0`; `cvec=1`, `cvec=0`, `ablate=1`, `ablate=0` and both together each answer one token;
    `cvec=2` refused (4.9), then the engine answers as before.

Later items, for when those features land: DP before DONE (serve/test_dspark_dp.py), VRAM / STAT tier keys
(serve/test_engine_contract.py:49-55, 193-236).
