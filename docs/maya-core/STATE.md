# Project Maya - qwen4moe
<!-- Spec: docs/maya-core/spec/modules.md -->

**STATE.md - one sequence's state as bytes.** What `backend::seq_write` / `seq_read` and `rp_write` / `rp_read`
(maya-core/q4_backend.h) write and read, so that every backend writes the same bytes for the same K/V type and a
kept conversation written by one start loads on the next. The CPU reference (maya-core/q4_ref.cpp, `seq_save`,
`seq_load`, `seq_save_fixed`, `seq_cut_load`) is the model implementation; tests/maya-core/test_state.cpp proves it.
The file that holds these records (kept conversations) is section 4.

## 0. Rules

- **Byte order**: little-endian, everywhere. `u32` / `u64` / `i32` are unsigned / signed integers of that width;
  a float is IEEE-754 binary32. A backend on a big-endian host converts.
- **A buffer** is `u64 count` followed by `count` values of its type, rows in the order given, each row contiguous.
- **A reader trusts nothing**: it checks every count against the model's geometry AND against the bytes that are
  left before it allocates or copies, checks that no byte is left over, and changes the sequence only after the last
  check. Bytes that fail are refused with an error (`q4::error`); a refused read leaves the sequence as it was.
- A record is tied to the model's geometry (the twelve numbers of section 1) and to whether the MTP block runs, not
  to the context size: a record read under a smaller `--max-context` is refused only when it holds more inputs than
  that context.
- The K/V type is not in a record: the file's key carries it (section 4), and a file of another K/V type is refused
  whole. Version 1 defines the FP32 layout (`kv_type` "f32", the CPU reference); a backend that stores F16 or Q8
  writes the same record with its K and V rows in that type and names it in the key.

## 1. The geometry block

Twelve `u64`, then one `u32`:

| # | Value | From the GGUF (maya-core/q4_model.h) |
|---|---|---|
| 1 | `n_embd` | embedding width |
| 2 | `hc` | residual streams (hyper-connections) |
| 3 | `n_layer` | trunk layers (`block_count - nextn_predict_layers`) |
| 4 | attention layers of the trunk | layers that are not recurrent |
| 5 | linear (Gated DeltaNet) layers of the trunk | recurrent layers |
| 6 | `idx_dim` | `indexer_head_size`: floats of one indexer key |
| 7 | `kpool` | the compress ratio of the QSA layers (cells a k-pool block holds) |
| 8 | `cd` | DeltaNet convolution channels (`2 * key_dim + value_dim`) |
| 9 | `d_conv` | DeltaNet convolution kernel |
| 10 | `Hv` | DeltaNet value heads (`ssm_dt_rank`) |
| 11 | `S` | DeltaNet state size (`ssm_d_state`) |
| 12 | `ple_hist` | PLE convolution history, `(kernel - 1) * ngram` (0 without a PLE layer) |
| - | `u32` MTP flag | 1 when the MTP block runs alongside (the record then holds its memory) |

## 2. The whole state of a sequence ("Q4RS", version 1)

```
u32 magic 0x53523451 ("Q4RS")   u32 version 1
geometry block
memory            the trunk
u32 count         linear layers
  per layer:      buffer conv   [cd][d_conv - 1]
                  buffer S      [Hv][S][S]   (transposed as ggml keeps it: M[j * S + i] = S[i][j])
buffer            the PLE convolution window [hc * n_embd][ple_hist]
buffer            the last hidden state [hc * n_embd] (the row the MTP block pairs with the next token)
memory            the MTP block (0 cells and 0 layers without it)
```

A **memory** is the part that can be cut back to a shorter length:

```
u64 n             cells (inputs)
n x cell          i32 token (the PLE stand-in for an embedding row), i32 t, i32 y, i32 x
u32 count         its attention layers
  per layer:      u64 nkv              head_dim * n_head_kv of the layer
                  buffer K    [n][nkv]       normed and rotated, as attention reads it
                  buffer V    [n][nkv]
                  buffer kraw [n][idx_dim]   the indexer's raw keys (QSA layers; count 0 otherwise)
                  buffer kpool [n / kpool][idx_dim]   the pooled keys of the complete blocks (QSA layers)
```

Cells are in input order; their `t` never decreases (a picture's rows share one). The pool layout is implied: block
`b` holds cells `b * kpool .. b * kpool + kpool - 1` of the sequence, and only complete blocks have a pooled key.

## 3. A restore point ("Q4RF", version 1)

The part of the state that cannot be cut back, with the length it was taken at:

```
u32 magic 0x46523451 ("Q4RF")   u32 version 1
geometry block
u64 n             the inputs the sequence held
u32 count         linear layers
  per layer:      buffer conv, buffer S          as in section 2
buffer            the PLE convolution window
buffer            the last hidden state
```

`seq_restore` onto a sequence that holds the same first `n` inputs: cut both memories back to `n` cells (K, V and
raw keys to `n` rows, pooled keys to `n / kpool` rows: a block the cut reopens is pooled again from its raw keys when
it fills), then put this part in. The size is fixed: `136 + 16 * linear layers + 4 * floats`.

## 4. The file of kept conversations

What PROTOCOL.md 7.3 writes at QUIT and reads at the next start (maya-core/q4_convo.cpp, `save` / `load`;
tests/maya-core/test_convo.cpp proves it). Written to `<file>.tmp`, then renamed over `<file>`; a `<file>.tmp` left by a save cut short is removed at the next
start. It is read before READY (the start time covers it).

The header:

| Field | Type | Value |
|---|---|---|
| magic | 4 bytes | `Q4CV` |
| version | `u32` | 1 |
| key length | `u32` | k |
| key | k bytes | the identity: `maya-core <engine version>|<model file name>|<its size in bytes>|<fingerprint>|<arch>|kv <kv_type>|mtp <0|1>` (UTF-8); fingerprint: 16 hex digits, FNV-1a 64 of the file's first 16 MiB and of 64 KiB at 16 places spread over the rest |
| records | `u32` | the number of conversations that follow |
| header CRC | `u32` | CRC-32 (IEEE 802.3, as zlib's `crc32`) of every header byte before it |

Then, per conversation, the most recently used first (the live one, then the kept ones):

| Field | Type | Value |
|---|---|---|
| length | `u64` | n: the bytes of the body |
| CRC | `u32` | CRC-32 of the body |
| body | n bytes | below |

The body:

| Field | Type | Value |
|---|---|---|
| used | `u64` | its last use (an ordinal; ignored on read: the order of the records is what counts) |
| pinned | `u8` | 1: set aside by PAUSE keep (ignored on read) |
| history | `u64` h, then h `i32` | the token ids the sequence holds, in order (h >= 1) |
| state | `u64` s, then s bytes | the whole state (section 2, "Q4RS"), holding h inputs |
| points | `u32` p | its restore points |
| each point | `u64` pos, `u8` root, `u64` b, then b bytes | a restore point (section 3, "Q4RF") taken at length pos (1..h); root: given up last |

Reader rules (on top of section 0's): a file over its cap (MAYA_Q4_SLOT_FILE_MIB) is not read; a wrong magic,
version, header CRC or key refuses the whole file; a record whose length runs past the file ends the reading (the
ones before it are kept); a record whose CRC, layout, history length or point positions fail, or whose state or
points the backend refuses (`seq_read`, `rp_read`), is skipped alone. Nothing of a refused record is used: the
prompt that would have continued it reads from 0.

## 4.1 The shared cache directory (`MAYA_Q4_SLOT_DIR`)

`MAYA_Q4_SLOT_DIR` selects a directory store instead of the single `.q4slots` file. It keeps one conversation per
file and can be shared by processes and hosts with the same model identity/configuration. Layout:

```
<root>/<identity-scope>/<entry-key>.q4ce
```

`identity-scope` hashes `key` (the engine/model/settings identity string), `projector_key` and `n_vocab`;
`entry-key` hashes `key`, the conversation's `steering_binding` and its token history. The exact key/projector/vocab
are also stored in every entry and validated on read. In directory mode the saved-state and projector identities use
the full SHA-256 of approved members, and for otherwise unapproved local files a host-independent content sample
hash (small files whole; larger files 16 evenly spaced 64 KiB windows plus size), so the same model file copied to
another host shares the same namespace. Single-file `.q4slots` keeps its existing metadata-identity key.

Each `Q4CE` file (all integers little-endian):

| Field | Type | Value |
|---|---|---|
| magic | 4 bytes | `Q4CE` |
| version | `u32` | 1 |
| header length | `u32` | bytes after this field in the header, including the CRC |
| identity | `u32` len + UTF-8 | the same identity `key` as the `.q4slots` header |
| projector | `u32` len + UTF-8 | `projector_key` (`none` when text-only) |
| n_vocab | `u32` | vocabulary bound |
| steering | `u64` hash, `u32` scale bits, `u32` flags | per-conversation steering binding |
| tokens | `u64` | history length |
| pinned | `u8` | 1: PAUSE keep's pin (ignored on read) |
| last used | `u64` | Unix ms; directory-wide LRU key |
| payload length | `u64` | bytes of the payload that follow the header |
| payload CRC | `u32` | CRC-32 of the payload |
| header CRC | `u32` | CRC-32 of the header bytes before it |
| payload | `payload length` bytes | the same conversation body as a `.q4slots` v2 record (steering, history, state, points, image spans) |

Writes go to a unique temporary file in the same directory and are renamed into place, so readers never see a
partial entry and concurrent writers cannot collide. On load, metadata headers are scanned and entries matching the
current identity are read newest-first up to `MAYA_Q4_SLOT_CAP + 2`; a bad header, CRC, mismatched metadata/body,
or backend refusal skips that entry alone. At save, the live and kept conversations are written as entries, then the
oldest entries across the whole directory are evicted to satisfy `MAYA_Q4_SLOT_DIR_MIB` and
`MAYA_Q4_SLOT_DIR_ENTRIES` (best effort across hosts; no lock is required for correctness). Directory files contain
raw prompt history/state: use an opt-in directory writable only by the service user, and treat a shared mount as
trusted storage only.
