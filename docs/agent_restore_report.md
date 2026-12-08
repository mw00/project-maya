# 阶段 C 自查报告 —— agent-restore（段化持久化格式设计）

- **基线**：`feat/ling-tp-plus-split @ fe0f23b`（已用 `git rev-parse` 核对）。
- **改动文件**：仅 `src/ling/ling_restore.hpp`，在文件末尾追加独立命名空间 `namespace ling::paging_restore`。`ling::sys` 中的旧 `.lingrp` API（含 `RestoreSnapshotData` / `save_restore_file` / `load_restore_dir` / 指纹函数）**一行未改**。
- **未触碰**：`ling_model.cu`、`ling_model.hpp`（agent-core 所有）；`ling_main.cu`、`serve/models.py`、`tools/ling_fit.py`（agent-serve 所有）。**未 git commit**。
- **验证**：
  - `g++ -std=c++17 -fsyntax-only -x c++ src/ling/ling_restore.hpp` → exit 0（仅 `#pragma once in main file` 的无害警告）。
  - 独立临时 round-trip 测试程序（`/tmp/ling_restore_stageC_test.cpp`，未入项目、未提交）编译运行通过，覆盖：pack/unpack 往返、段文件写读、内容 hash 去重、错误 hash 拒绝、ckpt 写读往返、指纹不匹配跳过、缺段跳过。
  - 项目整体编译按契约 §4 留给主 agent 统一执行。

---

## 1. 新增 API（全部在 `namespace ling::paging_restore`）

### 常量

```cpp
kSegMagic  = {'L','P','S','1'}   // "LPS1"
kCkptMagic = {'L','P','C','1'}   // "LPC1"
kSegFormatVersion  = 1
kCkptFormatVersion = 1
kSegFixedHeaderBytes  = 52
kCkptFixedHeaderBytes = 60       // 旧 .lingrp 是 56（它有 nm，没有 nseg+nkv）
```

### 数据结构

```cpp
struct SegRef {
    std::string hash16;  // 16 hex = 段 payload 的 FNV-1a，做文件名和引用 id
    int n_tokens = 0;    // 段内有效 token 数（末段可短）
};

struct SegCheckpoint {
    std::vector<int> tokens;                                // 完整逻辑 token 序列
    std::vector<std::pair<int64_t,uint64_t>> pics;          // 图片位置元数据
    int rope_delta = 0;
    bool kv_q8 = false;
    std::vector<std::vector<float>> states;                 // KDA 每层 state（不共享）
    std::vector<std::vector<float>> convs;                  // KDA 每层 conv （不共享）
    std::vector<SegRef> segs;                               // 按逻辑顺序引用的段
    int n_kv = 0;                                           // 逻辑 KV 长度；save 时 0 => tokens.size()
};
```

### 函数签名

指纹 / 路径辅助：

```cpp
uint64_t paging_fnv1a(const void* data, size_t bytes);
std::string hex16(uint64_t h);                       // 小写 %016llx
bool valid_hash16(const std::string& s);             // 长度 16 且全 hex
std::string segment_hash(const void* data, size_t bytes);
std::string segment_hash(const std::vector<uint8_t>& d);
std::string segments_dir(const std::string& dir);    // <dir>/segments
std::string ckpt_dir(const std::string& dir);        // <dir>/ckpt
std::filesystem::path seg_file(const std::string& dir, const std::string& hash16);
bool enforce_paging_dir_cap(const std::string& dir, uint64_t max_bytes,
                            uint64_t reserve_bytes, size_t* evicted_out = nullptr,
                            std::string* err = nullptr);
```

段 payload 打包 / 拆包（上层用它们把每层 KV 拼成裸字节，不必手工偏移）：

```cpp
bool pack_segment_payload(const RestoreExpect& ex,
                          const std::vector<std::vector<uint8_t>>& lat,    // [n_mla][n_tok*lat_row]
                          const std::vector<std::vector<uint16_t>>& kpe,   // [n_mla][n_tok*kpe_row/2]
                          uint32_t n_tokens, std::vector<uint8_t>& out, std::string& err);
bool unpack_segment_payload(const RestoreExpect& ex, const std::vector<uint8_t>& payload,
                            uint32_t n_tokens,
                            std::vector<std::vector<uint8_t>>& lat,
                            std::vector<std::vector<uint16_t>>& kpe, std::string& err);
```

段文件读写：

```cpp
// dir = paging root；hash16 必须 == segment_hash(payload)，否则直接报错。
// 文件已存在时跳过写入（天然去重）。max_dir_bytes=0 表示不设 cap。
bool save_segment_file(const std::string& dir, const std::string& hash16,
                       const RestoreExpect& ex, uint32_t n_tokens,
                       const std::vector<uint8_t>& payload, std::string& err,
                       uint64_t max_dir_bytes = 0);

// 校验 magic/version/hash 字段/文件大小/FNV checksum；out 得裸 payload。
bool load_segment_file(const std::string& dir, const std::string& hash16,
                       std::vector<uint8_t>& out, std::string& err);
```

checkpoint 读写：

```cpp
// 写 <dir>/ckpt/<rid16>.ckpt，rid = 内容 hash（同 FNV 家族）。原子 .tmp + rename。
bool save_checkpoint_file(const std::string& dir, const SegCheckpoint& ck,
                          const RestoreExpect& ex, std::string& err,
                          uint64_t max_dir_bytes = 0);

// 扫 <dir>/ckpt/*.ckpt（新→旧），逐份按 ex 校验，合法的 append 到 out。
// skipped 收到 "ling paging ckpt: skipping <fname>: <reason>"（仿 load_restore_dir）。
// 返回 false 仅表示 ckpt 目录不可访问；0 份合法 ckpt 仍返回 true。
bool load_checkpoint_dir(const std::string& dir, const RestoreExpect& ex,
                         std::vector<SegCheckpoint>& out,
                         std::vector<std::string>* skipped = nullptr,
                         uint64_t max_dir_bytes = 0);
```

内部辅助（`namespace ling::paging_restore::detail`）：`checkpoint_hash(ck, ex)`、`load_checkpoint_file(path, ex, out, reason)`。

---

## 2. 磁盘布局

所有 API 的 `dir` 参数 = paging root（对应 `MAYA_LING_PAGING_DIR`）；函数内部固定拼子目录。

```
<paging_dir>/segments/<hash16>.seg   段文件：52B 头 + 裸段数据
<paging_dir>/ckpt/<rid16>.ckpt       checkpoint 元数据：60B 头 + 变长区
```

### 段文件头（52 B，小端原生字节序）

| 偏移 | 字节 | 字段 |
|---|---|---|
| 0 | 4 | magic `LPS1` |
| 4 | 4 | version = 1 |
| 8 | 16 | hash16 ASCII（与文件名一致） |
| 24 | 4 | n_layers |
| 28 | 4 | n_tokens |
| 32 | 4 | kv_q8 |
| 36 | 8 | payload_bytes |
| 44 | 8 | checksum = FNV-1a(payload) |

payload 布局：按层连续存放，第 i 层 = `lat[i]`（`n_tokens * mla_lat_row_bytes` 字节，uint8）紧接 `kpe[i]`（`n_tokens * mla_kpe_row_bytes` 字节，uint16）。每层的 row_bytes 取自 `RestoreExpect`，不写死 672，从而兼容 q8/f16。

### checkpoint 文件头（60 B）

| 偏移 | 字节 | 字段 |
|---|---|---|
| 0 | 4 | magic `LPC1` |
| 4 | 4 | version = 1 |
| 8 | 8 | gguf_fingerprint |
| 16 | 4 | ctx |
| 20 | 4 | kv_q8 |
| 24 | 4 | rope_delta (int32) |
| 28 | 4 | nt（token 数） |
| 32 | 4 | np（pics 数） |
| 36 | 4 | nk（KDA 层数） |
| 40 | 4 | nseg（段数） |
| 44 | 4 | nkv |
| 48 | 4 | len_model |
| 52 | 4 | len_quant |
| 56 | 4 | len_eng |

变长区依次：`model_id/quant_tag/engine_version` 字符串 → `nt * 4` token int32 → `np * 16` pics (int64,uint64) → `nk * (8+state+8+conv)` KDA（每层 u64 长度 + 数据 ×2）→ `nseg * (16+4)` SegRef（hash16 ASCII + int32 n_tokens）。

---

## 3. 去重机制

1. **内容寻址**：`segment_hash(payload)` = FNV-1a 原始字节的 `%016llx`。`save_segment_file` 强制校验传入 `hash16 == segment_hash(payload)`，不一致直接返回错误，杜绝"文件名与内容不符"。
2. **天然去重**：写前检查 `<dir>/segments/<hash16>.seg` 是否存在；存在即 `return true` 跳过写入。多个 ckpt 引用同一 hash 只落一份物理段。
3. **格式切换天然隔离**：kv_q8 变化会改变 `mla_lat_row_bytes`，payload 改变 → hash 改变，q8/f16 段不会互相污染。
4. **原子写**：先写 `.tmp`，`close()` 检查流状态，再 `std::filesystem::rename` 到最终路径；失败清理 `.tmp`。
5. **cap**：`enforce_paging_dir_cap` 同时统计 `segments/*.seg` 与 `ckpt/*.ckpt`，按 mtime 升序（最旧先删）淘汰直到 `total + reserve <= max_bytes`；`max_bytes == 0` 表示不限。save 前按"本次预计写入字节"预留，写后再跑一次 reserve=0。
   - 注意：淘汰 `.seg` 可能让旧 ckpt 变成孤儿。`load_checkpoint_dir` 会逐段检查 `.seg` 是否仍存在，缺段的 ckpt 被跳过并写 `skipped` 日志，不会加载出半份快照。

## 4. 指纹校验

- ckpt 头部写入完整 `RestoreKey` 六元组（`model_id` / `quant_tag` / `engine_version` / `gguf_fingerprint` / `ctx` / `kv_q8`），判据与旧 `load_restore_file` 完全一致：逐项比对，任一不符 → 不进 `out`，并向 `skipped` 追加 `"ling paging ckpt: skipping <fname>: <reason>"`。
- 结构校验同样严格：magic/version、`nk == ex.n_kda_layers`、KDA 每层字节数 `== ex.kda_state_bytes/kda_conv_bytes`、`0 < nt < ctx`、`np <= nt && np <= kRestoreMaxPics`、`0 < nkv <= ctx`、`0 < nseg <= nt`、**文件大小精确等于由头推导的字节数**（防止截断/多余字节）、token id 范围、pics 偏移范围、每段 hash16 合法、`sum(seg.n_tokens) == nt`。
- 段文件独立校验：magic/version、头部 hash16 字段与文件名一致、文件大小精确匹配、payload FNV checksum 一致。
- 所有容量/乘法运算走 `checked_add_u64` / `checked_mul_u64`，无整数溢出隐患。

---

## 5. `ling_model.cu` 需要怎么接入（本轮未改该文件）

`ling_model.cu` 已 `#include "ling_restore.hpp"` 且处于 `namespace ling` 内，直接用 `paging_restore::` 前缀即可，无需新 include。`KdaSnapshot = sys::RestoreSnapshotData`，字段可直接互搬。按契约 §0.3，新路径必须 env opt-in，默认必须继续走旧 `.lingrp`。

### 5.1 保存侧：`Model::save_restore_disk`（`ling_model.cu:6004-6008`）

现状 6006-6007：

```cpp
const uint64_t cap_b = (uint64_t) o_.restore_dir_max_mb * (1ULL << 20);
return sys::save_restore_file(snap, restore_expect_, dir, cap_b, err);
```

建议在 6006 之后、**6007 之前**插入 paging 分支（6007 保留为旧路径兜底）：

```cpp
if (const char* pd = std::getenv("MAYA_LING_PAGING_DIR"); pd && *pd) {
    const std::string root = pd;
    const uint32_t n_mla = restore_expect_.n_mla_layers;
    const size_t   n_tok = snap.tokens.size();
    const size_t   seg_tok = 16384;  // 或读 MAYA_LING_KV_SEG_TOK

    paging_restore::SegCheckpoint ck;
    ck.tokens     = snap.tokens;
    ck.pics       = snap.pics;
    ck.rope_delta = snap.rope_delta;
    ck.kv_q8      = snap.kv_q8;
    ck.states     = snap.states;   // KDA 不共享，整份放进 ckpt
    ck.convs      = snap.convs;
    ck.n_kv       = (int) n_tok;

    const uint64_t lrow = restore_expect_.mla_lat_row_bytes;         // 字节
    const uint64_t krow = restore_expect_.mla_kpe_row_bytes;         // 字节
    const size_t   kpe_elems_per_tok = (size_t)(krow / sizeof(uint16_t));

    for (size_t off = 0; off < n_tok; off += seg_tok) {
        const uint32_t cnt = (uint32_t) std::min<size_t>(seg_tok, n_tok - off);
        std::vector<std::vector<uint8_t>>  lat(n_mla);
        std::vector<std::vector<uint16_t>> kpe(n_mla);
        for (uint32_t l = 0; l < n_mla; ++l) {
            const uint8_t *lp = snap.mla_lat[l].data() + off * (size_t) lrow;
            const uint16_t *kp = snap.mla_kpe[l].data() + off * kpe_elems_per_tok;
            lat[l].assign(lp, lp + (size_t) cnt * (size_t) lrow);
            kpe[l].assign(kp, kp + (size_t) cnt * kpe_elems_per_tok);
        }
        std::vector<uint8_t> payload;
        if (!paging_restore::pack_segment_payload(restore_expect_, lat, kpe, cnt, payload, err)) return false;
        const std::string h = paging_restore::segment_hash(payload);
        if (!paging_restore::save_segment_file(root, h, restore_expect_, cnt, payload, err, cap_b)) return false;
        ck.segs.push_back({h, (int) cnt});
    }
    return paging_restore::save_checkpoint_file(root, ck, restore_expect_, err, cap_b);
}
// 旧路径（原 6007）保持不变：return sys::save_restore_file(...);
```

### 5.2 加载侧：`Model::load_restore_disk`（`ling_model.cu:6010-6015`）

建议保留旧路径优先（兼容旧 self-contained 快照），在其返回 false 时走 paging 兜底。原 6014 改为：

```cpp
if (sys::load_restore_dir(dir, restore_expect_, cap_b, out, skipped_logs) > 0) return true;

if (const char* pd = std::getenv("MAYA_LING_PAGING_DIR"); pd && *pd) {
    std::vector<paging_restore::SegCheckpoint> cks;
    if (!paging_restore::load_checkpoint_dir(pd, restore_expect_, cks, skipped_logs, cap_b)) return false;
    for (auto& ck : cks) {
        KdaSnapshot snap;
        snap.tokens     = std::move(ck.tokens);
        snap.pics       = std::move(ck.pics);
        snap.rope_delta = ck.rope_delta;
        snap.kv_q8      = ck.kv_q8;
        snap.states     = std::move(ck.states);
        snap.convs      = std::move(ck.convs);
        const uint32_t n_mla = restore_expect_.n_mla_layers;
        snap.mla_lat.assign(n_mla, {});
        snap.mla_kpe.assign(n_mla, {});
        bool complete = true;
        for (const auto& sr : ck.segs) {
            std::vector<std::vector<uint8_t>>  lat;
            std::vector<std::vector<uint16_t>> kpe;
            std::vector<uint8_t> raw;
            std::string err;
            if (!paging_restore::load_segment_file(pd, sr.hash16, raw, err) ||
                !paging_restore::unpack_segment_payload(restore_expect_, raw, (uint32_t) sr.n_tokens, lat, kpe, err)) {
                if (skipped_logs) skipped_logs->push_back("ling paging: " + err);
                complete = false;
                break;
            }
            for (uint32_t l = 0; l < n_mla; ++l) {
                snap.mla_lat[l].insert(snap.mla_lat[l].end(), lat[l].begin(), lat[l].end());
                snap.mla_kpe[l].insert(snap.mla_kpe[l].end(), kpe[l].begin(), kpe[l].end());
            }
        }
        if (complete) out.push_back(std::move(snap));
    }
    return !out.empty();
}
return false;
```

### 5.3 其它

- 若希望段池与 restore point 共用一个目录，可把上面的 `pd` 换成形参 `dir`；但契约 §2.3 定义了独立的 `MAYA_LING_PAGING_DIR`，推荐按 `pd` 走。
- 环境变量名与默认值以契约 §2.3 为准：`MAYA_LING_PAGING` 总开关、`MAYA_LING_KV_SEG_TOK`（默认 16384）、`MAYA_LING_PAGING_DIR`。建议 save/load 入口都先检查 `MAYA_LING_PAGING` 再检查 `DIR`，确保 `MAYA_LING_PAGING=0` 时行为与 fe0f23b 一致。
- 阶段 A/B 的段页表机制与段池显存分配仍归 agent-core；本头文件只负责"段字节如何落盘/读回"，不涉及页表。

---

## 6. 自测结果（独立临时程序，非项目编译）

| 用例 | 结果 |
|---|---|
| `g++ -std=c++17 -fsyntax-only -x c++ src/ling/ling_restore.hpp` | 通过（exit 0） |
| `pack_segment_payload` → `segment_hash` → `save_segment_file` → `load_segment_file` → `unpack_segment_payload` | 逐字节一致 |
| 同一 payload 二次 save | 文件数不变（去重生效） |
| 传入与 payload 不符的 hash16 | save 返回 false |
| `save_checkpoint_file` → `load_checkpoint_dir` | 1 份 ckpt，tokens / segs / states / convs / rope_delta / n_kv 全一致，`skipped` 为空 |
| 改 `gguf_fingerprint` 后 load | 0 份合法，skipped 1 条（"GGUF fingerprint mismatch"） |
| 删除被引用的 `.seg` 后 load | 0 份合法，skipped 1 条（"missing segment"） |

> 自测中发现并已修复一处问题：ckpt 固定头最初误记为 56 B（照抄旧 `.lingrp`），实际新格式有 `nseg`+`nkv` 两个字段而无 `nm`，净 +4 B = **60 B**，已修正常量，之后全部用例通过。

## 7. 风险点 / 已知限制

1. 新格式 `LPS1`/`LPC1` v1 为本次自定义；后续若改布局必须 bump `kSegFormatVersion`/`kCkptFormatVersion`，否则旧文件会被拒。
2. 段引用 hash 区分大小写：路径直接用传入的 `hash16` 字符串，调用方应始终使用 `segment_hash()` 返回值（小写），不要手工拼大小写混合的 hex。
3. KDA（约 85 MiB）不共享，每个 ckpt 全量写；内容寻址节省的只是 MLA 段部分。
4. cap 按 mtime LRU 删除，不感知 ckpt→seg 引用关系；被淘汰段的孤儿 ckpt 会在 load 时被跳过（已实现，不会读出半份快照，但需依赖日志观察）。
5. 未加锁：多进程并发写同一 hash 时，`.tmp+rename` 保证原子，最终内容相同（无害）；并发写不同 ckpt 时 rid 不同，互不干扰。
6. 段 `n_tokens` 之和必须等于 ckpt 的 token 数；save/load 两端都强制此约束，因此切片必须覆盖全部 token（不能只存部分段）。
7. 仅做了头文件语法检查与独立自测，**未做项目整体编译 / 端到端 needle 验证**，按契约由主 agent 统一执行。
8. 本轮未改 `ling_model.cu`；save/load 胶水代码尚未接线，需主 agent 在 agent-core 提交后按第 5 节接入，或安排后续轮次由 agent-restore 接入。
