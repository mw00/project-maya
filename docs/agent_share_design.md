# KV Paging v2 —— 缺口 2「serve 自动前缀共享」接口设计报告

> 2026-11-30。作者：agent-share。**本轮只做调研 + 接口设计，未改任何代码、未 commit**。
> 基线：`feat/ling-tp-plus-split @ aa02afb`（工作区 tracked 树干净，已用 `git log/status` 核对）。
> 契约：`docs/KV_PAGING_DESIGN_v2.md` §任务 2b + `docs/KV_PAGING_DESIGN.md`（v1）全文已读。
> 文件所有权（第二轮生效，本轮一律不碰）：`src/ling/ling_model.cu` / `.hpp`（core API 扩展）、`src/ling/ling_main.cu`（serve 接入）。
> 不动 `ling_restore.hpp` / `ling_kernels.*` / `serve/models.py`；与 agent-perf（任务 2a，改 tiled 路径）错开函数区域。

---

## 0. 结论先行（方案核心）

1. **统一载体**：新增宿主侧 `Model::PagingPrefixSnap`，它持有「前缀逻辑段 → 物理段 id 的映射」的**引用计数** + 该前缀末点的 **KDA 快照**（MLA 负载始终留在段池，不搬进快照）。一份 snapshot 可被多个会话同时 import。
2. **三种共享源统一为同一种 snapshot**：
   - **活跃会话**：在 prefill 结束时为该 slot 抓一份 snapshot（此时 KDA 恰好停在 prompt 末点）；decode 阶段的 live slot 因 KDA 已继续前移，**不能直接当作 KDA 源**（见 §4.1）。
   - **已完成会话**：`finish_req` 前抓 snapshot 入 serve 缓存，引用计数保活，slot 可安全复用。
   - **磁盘 ckpt**：复用 aa02afb 的 `load_restore_disk()` 得到 `KdaSnapshot`（MLA 字节已按段重组好），再用 `paging_promote_prefix()` 把字节写进新物理段，转成同一种 snapshot。
3. **KDA 与 MLA 彻底解耦**：MLA KV 共享物理段（CoW 保护），KDA 85MiB 状态每会话独立、每次 import 从 snapshot 恢复到目标 slot。这是唯一正确的组合——KDA 递归不可逆，位置必须精确对齐到共享前缀末点。
4. **core API 新增 6 个函数 + 1 个结构**（签名见 §5），serve 接入 4 个点（行号见 §6）。默认 `MAYA_LING_PAGING=0` 时所有新分支不进入，行为与 aa02afb 逐字一致。

---

## 1. 基线代码事实（读码确认，含精确行号）

### 1.1 core：`src/ling/ling_model.cu`

| 函数 / 成员 | 行号 | 现状要点 |
|---|---|---|
| `paging_enabled_env()` / `paging_seg_tok_env()` / `paging_nseg_env()` | 59 / 66 / 74 | env 读取，默认 `MAYA_LING_PAGING=0`、`SEG=16384` |
| `paging_init_state(ngpu, n_layers)` | 738–779 | 每 (gpu, MLA 层) 建 `PagingSegPool`；每 (session, 逻辑段) 分配一个私有 ACTIVE 段，`sid = si*nlog + j`，`refs=1`；`next_free = need = nlog*n_seq` |
| `paging_sync_table(gi, il, si, pt)` | 781–798 | `seg_base[j]=m[j]*st`；`pt_h[i]=(seg_base[i/st]>=0)? paging_perm(i,seg_base,st) : i`；H2D 拷贝到设备页表。尾段未用时 identity |
| `paging_prepare_write(l, il, logical, count)` | 800–847 | **持 `paging_mu_`**；段 SEALED → 整段 CoW（lat+kpe memcpy，rewire 所有引用该段的逻辑段，更新 refs），最后 `paging_sync_table`；写满 `(p+1)%st==0` 时 SEAL |
| `paging_share_prefix(dst, src, n_tok)` | 849–891 | **持 `paging_mu_`**；`nseg=min(nlogseg, ceil(n_tok/st))`；把 dst 前 nseg 个逻辑段改指 src 的物理段（src 段 SEAL、refs++/dst 旧段 refs--），重建 dst 页表；`dst==cur_seq_` 时同步 live 指针。**源只能是活 slot id** |
| `seq_bind(s)` | 2337–2397 | 把 live Layer 的 conv/state/lat/k_pe/page_table 存回 `seq_[cur]`、载入 `seq_[s]`；paging 下额外切 TP 层的页表与 `gp.page_table_per_layer`；`cur_seq_=s` |
| `reset()` | 2399–2423 | **只 memset KDA state/conv + 清 pf_counts / mtp / rope / images**；**不释放也不重置 paging 段映射/引用**；不重建页表 |
| `step_issue / prefill / step_window` | 3295 / 4448 / 5628 | 仅写 `paging_write_pos_ = pos/pos0`，供 prepare_write 使用 |
| `save_kda_snapshot(snap, tokens, pics, include_mla)` | 6216–6255 | KDA state/conv 从 `layer_at(0,il)` D2H；`include_mla` 时把 `l.lat` / `l.k_pe` **从物理池首地址连续读 `n_tok` 行** |
| `restore_kda_snapshot(snap)` | 6257–6303 | 校验后写回 KDA；**若 `snap.mla_lat` 非空则把它连续写到 `l.lat`（池首）**；末尾设 `rope_delta_ / images_.clear() / mtp_tokens_=snap.tokens` |
| `save_restore_disk` paging 分支 | 6305–6353 | `MAYA_LING_PAGING_DIR` 非空时按 16K 切片 `snap.mla_lat` → `pack_segment_payload` → hash → `save_segment_file` → `save_checkpoint_file` |
| `load_restore_disk` paging 兜底 | 6355–6408 | 旧 `.lingrp` 优先；否则 `load_checkpoint_dir` + 逐段 `load_segment_file`/`unpack`，**重组出连续 `mla_lat/mla_kpe` 的 `KdaSnapshot`** |

关键结构（`src/ling/ling_model.hpp`）：
- `PagingSegPool`（270–305）：`state[Free/Active/Sealed]` + `refs[]` + `next_free`；`alloc/add_ref/release`，`release` 到 0 即 FREE。
- `PagingSession`（306–309）：`seg[gpu][layer][logical_seg] -> 物理段 id`。
- `KdaSnapshot = sys::RestoreSnapshotData`（195），公开可用。
- 公开 paging API 仅 `paging_enabled() / paging_segment_tokens() / paging_share_prefix()`（210–215）。

### 1.2 restore 契约：`src/ling/ling_restore.hpp`（aa02afb 已落地，本轮不动）

- `SegRef { string hash16; int n_tokens; }`（730–733）
- `SegCheckpoint { tokens, pics, rope_delta, kv_q8, states, convs, vector<SegRef> segs, n_kv }`（735–744）
- `segment_hash(payload)`（772–777）、`pack_segment_payload`（874+）、`unpack_segment_payload`、`save_segment_file` / `load_segment_file`、`save_checkpoint_file`（1382）、`load_checkpoint_dir`（1557）、`enforce_paging_dir_cap`（792）。
- KDA 明确不共享：`states/convs` 全量进 ckpt；段按内容 hash 去重。

### 1.3 serve：`src/ling/ling_main.cu`

| 位置 | 行号 | 现状要点 |
|---|---|---|
| `multi_serve_loop` 声明/定义 | 858 / 866 | 注释明确「no draft/vision/**restore**」——多会话循环目前**完全没有**快照/前缀复用逻辑 |
| `struct Req` | 887–899 | `rid/slot/phase`、`ServeReq r`、`live`、`pos`、`dlog`… **没有 reused 字段** |
| `finish_req(q, why)` | 925–931 | 打印 DONE；`busy[slot]=0`；`reqs[slot].reset()`。**不抓快照、不释放段引用** |
| `admit(r)` | 933–956 | 查长度 → 找空 slot → `q->r=...` → `seq_bind(slot)` → `model.reset()` → `reqs[slot]=q`。**无前缀检测** |
| prefill phase | 1011–1023 | 一次性 `model.prefill(ids.data(), ids.size(), 0, ...)`；PP 行 `PP rid N N ms tok_s 0`（第 6 字段 reused 恒为 0）；`q.pos = ids.size()`；`q.live = ids` |
| 单会话 `best_snap` | 1278–1305 | `can_reuse_live`（live_tokens 前缀）→ 否则在 `snaps` 里找最长严格短前缀 → `restore_kda_snapshot(snaps[best])` → `reused=best_len`；无匹配则 `reset()` |
| 单会话快照 | 1144–1195 / 1381–1388 / 1434 | `max_snaps` 按内存算；`push_snap` 抓 KDA（可选落盘）；prefill 每个 16K cut / shared_mark / tail_mark 抓一次，prompt 末再抓一次 |
| 单会话 PP/切分 | 1336–1369 | cuts 按 16K 与标记切；`prefill(ids+cur_pos, seg_n, cur_pos, ...)`；PP 行带 `reused` |

---

## 2. 设计目标与硬约束

- 验收（v2 §验收 2b）：两会话共享前缀，**只 prefill 后缀**（PP 行 `reused>0` / pos0 跳过），needle 正确。
- 默认零改变：`MAYA_LING_PAGING=0` 时新 API 直接返回 false / 不调用；serve 新分支用 `model.paging_enabled()` 守门。
- 不碰 `ling_restore.hpp`；复用 aa02afb 的 `SegCheckpoint` API。
- 与 agent-perf 冲突规避：只在 ling_model.cu 的 **paging 内部区（738–891）** 与 **save/load 区（6216–6408）** 增改；agent-perf 改 `mla_prefill`/tiled staging（3600 附近 + kernels），区域不重叠。主 agent 合并时若有 hunk 冲突，优先保留两边新增函数。

---

## 3. 三种共享源的可用性与选择

| 源 | 段映射来源 | KDA 是否可用 | 结论 |
|---|---|---|---|
| **活跃 slot（prefill 后、decode 中）** | `paging_sessions_[s].seg`（活） | ❌ 已随 decode 前移，位置 ≠ 前缀末点 | **只可共享 MLA 段，不可直接取 KDA**；MVP 不作为 KDA 源。若将来要支持，需在 16K cut 处另存 KDA（见 §9 决策点 D3） |
| **已完成会话快照（serve 内存缓存）** | export 时复制段 id 并加引用 | ✅ 在抓 snapshot 的位置精确 | **主路径**。prefill 末抓一次、finish 前抓一次 |
| **磁盘 ckpt（`MAYA_LING_PAGING_DIR`）** | `load_restore_disk` → KdaSnapshot 连续字节 → `paging_promote_prefix` 写新段 | ✅ ckpt 内 states/convs | 跨重启 / 冷启动命中；需一次 H2D 段填充（每 16K 段 × 7 层） |

匹配规则（与单会话 `best_snap` 对齐）：候选 token 序列必须是新请求 ids 的**严格前缀**（`cand.size() < req.size()` 且 `std::equal` 逐 token 相等），pics 前缀签名相等（多会话无 vision，pics 恒空），取最长者。`reused = cand.size()`，KDA 位置与之精确对应。

---

## 4. 关键正确性发现（必须在设计中处理）

### 4.1 KDA 位置必须精确对齐 —— 不能用 decode 中的 live slot 作 KDA 源
KDA 是 35 层递归状态，状态 = f(tokens[0..P))。若源会话已 decode 到 P>L，其 KDA 不能用于「只重放前 L 个 token」的目标。**因此 snapshot 必须在目标复用长度 L 的那个位置抓取**。MVP 选择：在 prefill 末尾（L = prompt 长度）与 finish 前（L = 最终长度）抓，两个时点的 KDA 与 snapshot.tokens 严格对应。

### 4.2 `save_kda_snapshot` 在 paging=1 下读错物理行（现存 bug）
`ling_model.cu:6245` 从 `l.lat`（paging 下指向**整池首地址**）连续读 `n_tok` 行；但逻辑 token 由页表散落到各物理段。跨会话/乱序映射时读到的不是本会话 KV。→ 第二轮需加「按段 id 逐段 D2H gather」重写该函数（见 §5.6）。`restore_kda_snapshot:6289` 同理会写错位置，但新路径只用它做 KDA-only（`mla_lat` 为空），绕过该分支；仍建议在函数入口对 `paging_on_ && !snap.mla_lat.empty()` 显式报错，防止误用。

### 4.3 段引用生命周期 / slot 复用
`reset()` 不清 `paging_sessions_[s].seg` 也不 release（2340行后）。slot 复用若不先 `paging_release_session(slot)`，旧段 refs 永远不归 0 → 段池缓慢泄漏直至 CoW 报「pool exhausted」。export 抓的 snapshot 额外加引用，因此 source slot 释放后段仍存活。

### 4.4 部分段的 SEAL 与 CoW 代价
共享前缀末段若未满（ACTIVE），export 必须 SEAL 它，否则源继续写会污染目标。目标 import 后首次写该段触发整段 CoW（7 层 × ~10.5MiB）。这是正确代价，需在验收记录。

### 4.5 `paging_mu_` 与并发
`paging_prepare_write` / `paging_share_prefix` 已持锁；新增所有改 pool/session map 的 API 必须同样持锁。serve 单线程且在 slot 边界调用（step_finish 之后），无内核在途，安全；多 GPU 异步流由现有 `cudaStreamSynchronize` 保证。

---

## 5. Core API 扩展（精确签名 + 伪代码）

全部加在 `namespace ling`、`class Model` 内；`PagingPrefixSnap` 为公开类型（serve 要持有）。

### 5.1 新结构（hpp，建议插在 215 行 `paging_share_prefix` 之后）

```cpp
// A shareable MLA-KV prefix.  Segment payload stays in the paging pool; this object
// only OWNS one refcount per referenced physical segment plus the KDA state captured
// exactly at prefix length `n_tok`.  May be imported by multiple sessions.
struct PagingPrefixSnap {
    int n_tok = 0;                                             // == tokens.size()
    std::vector<int> tokens;                                   // token ids [0, n_tok)
    std::vector<std::pair<int64_t, uint64_t>> pics;            // picture sigs (empty in multi-serve)
    int rope_delta = 0;
    bool kv_q8 = false;
    // [gpu][layer][logical_seg] -> physical seg id; KDA layers keep an empty inner vector.
    std::vector<std::vector<std::vector<int>>> seg;
    // KDA ONLY: states/convs filled; mla_lat/mla_kpe are intentionally EMPTY.
    KdaSnapshot kda;
    // Optional disk identity (per logical_seg content hash); empty for in-memory-only snapshots.
    std::vector<std::string> seg_hashes;
    size_t refs_held = 0;                                      // debug/sanity: # of add_ref done
};
```

### 5.2 公开方法声明（hpp，紧随 5.1）

```cpp
// Export tokens[0..n) of session `s` (MUST be currently bound) into `out`.
//   - seals every referenced segment (incl. a short tail segment),
//   - takes one ref per (gpu, layer, logical_seg) kept in out.seg,
//   - captures KDA at exactly position n (include_mla=false; payload stays in pool).
bool paging_export_prefix(int s, const std::vector<int>& tokens,
                          const std::vector<std::pair<int64_t,uint64_t>>& pics,
                          PagingPrefixSnap& out, std::string& err);

// Release all refs held by `out` (idempotent); call on snapshot-cache eviction.
void paging_release_prefix(PagingPrefixSnap& out);

// Import `snap` into session `d` (MUST be currently bound):
//   - release d's current segment refs, rewire d's first snap.n_tok logical segs to snap's (+ref),
//   - restore KDA/rope/tokens into d (MLA bytes untouched),
//   - rebuild affected device page tables; *reused_out = snap.n_tok.
bool paging_import_prefix(int d, const PagingPrefixSnap& snap, int* reused_out = nullptr);

// Release all segment refs held by session `d` and restore its private ACTIVE segments.
// Call BEFORE import/reset when a slot is recycled.
void paging_release_session(int d);

// Promote a KdaSnapshot WITH contiguous mla_lat/mla_kpe bytes (e.g. from load_restore_disk)
// into fresh sealed pool segments; result is an importable PagingPrefixSnap.
bool paging_promote_prefix(const KdaSnapshot& snap, PagingPrefixSnap& out, std::string& err);

// Optional disk persistence, reusing paging_restore::SegCheckpoint (no ling_restore.hpp edit):
bool paging_save_prefix_disk(const PagingPrefixSnap& snap, const std::string& dir, std::string& err);
bool paging_load_prefix_disk(const std::string& dir, std::vector<PagingPrefixSnap>& out,
                             std::vector<std::string>* skipped = nullptr, std::string& err);
```

### 5.3 `paging_export_prefix` 伪代码（cu，插在 891 行后）

```cpp
bool Model::paging_export_prefix(int s, const std::vector<int>& tokens,
                                 const std::vector<pair<i64,u64>>& pics,
                                 PagingPrefixSnap& out, std::string& err) {
    if (!paging_on_) { err = "paging_export_prefix requires MAYA_LING_PAGING=1"; return false; }
    if (s < 0 || s >= n_seq_ || cur_seq_ != s || tokens.empty()) { err = "bad args / session not bound"; return false; }
    const int n = (int)std::min<size_t>(tokens.size(), o_.ctx);
    const int st = paging_seg_tok_;
    const int nseg = std::min(paging_nlogseg_, (n + st - 1) / st);
    // (1) KDA at position n, MLA payload NOT copied out of the pool
    save_kda_snapshot(out.kda, tokens, pics, /*include_mla=*/false);
    out.kda.mla_lat.clear(); out.kda.mla_kpe.clear();   // belt & suspenders
    // (2) copy segment map + acquire refs + seal (including short tail)
    std::lock_guard<std::mutex> lk(paging_mu_);
    paging_release_prefix(out);                          // idempotent re-init
    out.n_tok = n; out.tokens = tokens; out.pics = pics;
    out.rope_delta = rope_delta_; out.kv_q8 = o_.kv_q8;
    out.seg.assign(gpus_.size(), std::vector<std::vector<int>>(c_.n_layers + 1));
    for (int gi = 0; gi < (int)gpus_.size(); ++gi)
      for (int il = gpus_[gi].l0; il < gpus_[gi].l1; ++il) {
        if (il >= c_.n_layers || c_.kda[il]) continue;
        auto& pool = paging_pools_[gi][il];
        const auto& sm = paging_sessions_[s].seg[gi][il];
        if (sm.empty()) continue;
        auto& om = out.seg[gi][il]; om.assign(nseg, -1);
        for (int j = 0; j < nseg; ++j) {
          int sid = sm[j];
          if (sid < 0 || sid >= (int)pool.state.size()) continue;
          pool.state[sid] = kPagingSegSealed;    // freeze against later writes by source
          pool.add_ref(sid);                     // snapshot owns a ref
          om[j] = sid; ++out.refs_held;
        }
      }
    return out.refs_held > 0;
}
```

### 5.4 `paging_import_prefix` 伪代码

```cpp
bool Model::paging_import_prefix(int d, const PagingPrefixSnap& snap, int* reused_out) {
    if (!paging_on_ || d < 0 || d >= n_seq_ || cur_seq_ != d) return false;
    const int st = paging_seg_tok_;
    const int nseg = std::min(paging_nlogseg_, (snap.n_tok + st - 1) / st);
    {
      std::lock_guard<std::mutex> lk(paging_mu_);
      for (int gi = 0; ...; ++gi)
        for (int il = gpus_[gi].l0; il < gpus_[gi].l1; ++il) {
          if (c_.kda[il]) continue;
          auto& pool = paging_pools_[gi][il];
          auto& dm   = paging_sessions_[d].seg[gi][il];
          if (dm.empty()) continue;
          for (int j = 0; j < nseg; ++j) {
            const int ssid = snap.seg[gi][il][j];   // -1 => leave private
            if (ssid < 0) continue;
            const int old = dm[j];
            pool.add_ref(ssid);                     // target session's ref
            if (old >= 0 && old != ssid) pool.release(old);
            dm[j] = ssid;
          }
          int* pt = n_seq_ > 1 ? seq_[d].page_table[gi][il] : layer_at(gi,il).page_table;
          paging_sync_table(gi, il, d, pt);
          if (d == cur_seq_) { layer_at(gi,il).page_table = pt; gpus_[gi].page_table_per_layer[il] = pt; }
        }
    }
    // KDA + rope + token history (MLA bytes stay in the shared pool)
    restore_kda_snapshot(snap.kda);   // snap.kda.mla_lat is empty => no contiguous write
    if (reused_out) *reused_out = snap.n_tok;
    return true;
}
```

### 5.5 `paging_release_prefix` / `paging_release_session`

```cpp
void Model::paging_release_prefix(PagingPrefixSnap& out) {
    if (!paging_on_ || out.refs_held == 0) return;
    std::lock_guard<std::mutex> lk(paging_mu_);
    for (gi, il) {
      auto& pool = paging_pools_[gi][il];
      for (int sid : out.seg[gi][il]) if (sid >= 0) pool.release(sid);
    }
    out.refs_held = 0; out.seg.clear(); out.tokens.clear(); out.n_tok = 0;
}
void Model::paging_release_session(int d) {
    if (!paging_on_ || d < 0 || d >= n_seq_) return;
    std::lock_guard<std::mutex> lk(paging_mu_);
    for (gi, il) {
      auto& pool = paging_pools_[gi][il];
      auto& m = paging_sessions_[d].seg[gi][il];
      for (int sid : m) if (sid >= 0) pool.release(sid);
      // re-arm private segments like paging_init_state did for this session
      for (int j = 0; j < (int)m.size(); ++j) {
        int sid = pool.alloc(); if (sid < 0) continue;
        m[j] = sid;
      }
      int* pt = n_seq_ > 1 ? seq_[d].page_table[gi][il] : layer_at(gi,il).page_table;
      paging_sync_table(gi, il, d, pt);
    }
}
```

### 5.6 `paging_promote_prefix`（磁盘 ckpt → pool）

```cpp
bool Model::paging_promote_prefix(const KdaSnapshot& snap, PagingPrefixSnap& out, std::string& err) {
    if (!paging_on_ || snap.tokens.empty()) return false;
    const int st = paging_seg_tok_;
    const int n = (int)snap.tokens.size();
    const int nseg = (n + st - 1) / st;
    // KDA-only copy (avoid storing ~n*672B*7 host bytes again)
    out = PagingPrefixSnap{}; out.n_tok = n; out.tokens = snap.tokens;
    out.pics = snap.pics; out.rope_delta = snap.rope_delta; out.kv_q8 = snap.kv_q8;
    out.kda = snap; out.kda.mla_lat.clear(); out.kda.mla_kpe.clear();
    std::lock_guard<std::mutex> lk(paging_mu_);
    out.seg.assign(gpus_.size(), std::vector<std::vector<int>>(c_.n_layers + 1));
    size_t mla_idx = 0;
    for (int il = 0; il < c_.n_layers; ++il) {
      if (c_.kda[il]) continue;
      const Layer& L = layer_at(0, il); const int gi = L.dev_idx;
      for (int j = 0; j < nseg; ++j) {
        const int cnt = std::min(st, n - j*st);
        const int sid = paging_pools_[gi][il].alloc(); if (sid < 0) { err="pool exhausted"; return false; }
        const size_t lrow = restore_expect_.mla_lat_row_bytes;
        const size_t krow = restore_expect_.mla_kpe_row_bytes;
        cudaMemcpyAsync((uint8_t*)L.lat + (size_t)sid*st*lrow,
                        snap.mla_lat[mla_idx].data() + (size_t)j*st*lrow, cnt*lrow, H2D, gpus_[gi].s);
        cudaMemcpyAsync(L.k_pe + (size_t)sid*st*(krow/2),
                        snap.mla_kpe[mla_idx].data() + (size_t)j*st*(krow/2), cnt*(krow/2)*2, H2D, gpus_[gi].s);
        paging_pools_[gi][il].state[sid] = kPagingSegSealed;
        out.seg[gi][il].resize(nseg, -1); out.seg[gi][il][j] = sid; ++out.refs_held;
      }
      ++mla_idx;
    }
    // No page-table rebuild needed here: import() rebuilds it for the target.
    return true;
}
```
> 注：`paging_promote_prefix` 的 `snap.mla_lat[mla_idx]` 索引按「非 KDA 层的层序」与 `save_kda_snapshot` 的 push 顺序一致；若 agent-restore 的磁盘兜底改变了顺序，需在第二轮核对该索引映射。

### 5.7 `paging_save_prefix_disk` / `paging_load_prefix_disk`（可选，磁盘持久化）

- save：对每个 (gi, il, j)，`sid=snap.seg[gi][il][j]`，从池里 D2H 读 `st*lrow` / `st*krow` 字节 → `pack_segment_payload` → `segment_hash` → `save_segment_file`；`SegCheckpoint` 用 `snap.tokens/pics/rope_delta/kda.states/kda.convs`；`save_checkpoint_file`。
- load：`load_checkpoint_dir` → 逐 ckpt 逐 `SegRef` `load_segment_file` + `unpack_segment_payload`，H2D 填新段（同 promote）→ `PagingPrefixSnap`。缺段 ckpt 由 ling_restore 的 skipped 机制跳过。
- **去重增强（可选）**：加 `unordered_map<string,int> hash2seg_[gpu][layer]`，同 hash 直接复用已驻留物理段（+ref），避免重复 ckpt 占池。

### 5.8 修正 `save_kda_snapshot`（§4.2）伪代码

```cpp
// 在 include_mla && paging_on_ 时，按段映射逐段 gather（段内物理连续），不用整段连续读：
std::vector<uint8_t> tmp_lat(n_tok*lrow); std::vector<uint16_t> tmp_kpe(n_tok*n_rot);
for (int j = 0; j < nseg; ++j) {
  int sid = paging_sessions_[cur_seq_].seg[gi][il][j];
  int cnt = min(st, n_tok - j*st);
  cudaMemcpyAsync(tmp_lat.data()+j*st*lrow, (uint8_t*)l.lat+(size_t)sid*st*lrow, cnt*lrow, D2D, gp.s);
  cudaMemcpyAsync(tmp_kpe.data()+j*st*n_rot, l.k_pe+(size_t)sid*st*n_rot, cnt*n_rot*2, D2D, gp.s);
}
cudaStreamSynchronize(gp.s);
lv.assign(tmp_lat.begin(), tmp_lat.begin()+n_tok*lrow);
kv.assign(tmp_kpe.begin(), tmp_kpe.begin()+n_tok*n_rot);
```
> 这是修 bug，属本轮设计范围内的**第二轮改动**；若主 agent 决定本轮先只做 serve 接入、不修，则磁盘 ckpt 的 paging 保持已知不可用（见风险 R7）。

---

## 6. serve 接入点（`src/ling/ling_main.cu`，精确行号）

### 6.1 新增缓存与字段

- **887–899 `struct Req`**：新增 `size_t reused = 0;`（记录本请求复用的前缀长度）。
- **900–904 附近**：新增
  ```cpp
  std::deque<ling::Model::PagingPrefixSnap> share_snaps;   // 已完成/prefill 末的快照
  const size_t max_share_snaps = 16;                       // env 可调，默认 16
  auto release_share_cache = [&]() { for (auto& s : share_snaps) model.paging_release_prefix(s); share_snaps.clear(); };
  ```
  退出前（`return 0` 前，1044 行）调用 `release_share_cache()`。

### 6.2 `finish_req`（925–931）—— 抓「已完成会话」快照

在 `reqs[slot].reset()` **之前**插入（此时 slot 仍 bound，KDA 在最终位置）：
```cpp
if (model.paging_enabled() && q.live.size() >= 8 && q.live.size() < (size_t)model.seq_ctx()) {
    ling::Model::PagingPrefixSnap sp; std::string perr;
    if (model.paging_export_prefix(q.slot, q.live, /*pics=*/{}, sp, perr)) {
        if (!perr.empty()) std::fprintf(stderr, "ling paging share: %s\n", perr.c_str());
        if (share_snaps.size() >= max_share_snaps) {
            model.paging_release_prefix(share_snaps.front()); share_snaps.pop_front();
        }
        share_snaps.push_back(std::move(sp));
    }
}
model.paging_release_session(q.slot);   // 释放该 slot 自己的段引用（snapshot 已另加引用保活）
```
> `q.pics` 在多会话路径不存在（无 vision），传空向量。

### 6.3 `admit`（933–956）—— 前缀检测 + import + 只 prefill 后缀

在 `q` 构造完成后、`reqs[slot]=...` 之前，替换原来的 `model.reset()` 块：
```cpp
model.seq_bind(slot);
model.paging_release_session(slot);      // 回收复用 slot 的旧段引用
const ling::Model::PagingPrefixSnap* best = nullptr;
int best_len = 0;
if (model.paging_enabled()) {
    // (a) serve 缓存快照（主路径）
    for (const auto& sp : share_snaps)
        if (sp.n_tok > best_len && sp.n_tok < (int)q->r.ids.size() &&
            std::equal(sp.tokens.begin(), sp.tokens.end(), q->r.ids.begin())) {
            best_len = sp.n_tok; best = &sp;
        }
    // (b) 磁盘 ckpt 快照（冷启动）：lazy 加载一次到 share_snaps
    //     若 rdir 非空且缓存为空，调用 load_restore_disk + paging_promote_prefix 注入
}
model.reset();                            // 清 KDA/pf_counts（在 import 之前）
if (best) {
    int reused = 0;
    if (model.paging_import_prefix(slot, *best, &reused)) q->reused = (size_t) reused;
}
q->pos = q->reused;                        // 关键：从复用长度继续
q->live = q->r.ids;                        // 语义上仍是完整 ids
```
> 注意 `std::equal` 的前三个参数形式，且候选必须**严格短于**请求（`sp.n_tok < ids.size()`），与单会话 best_snap 一致。
> `model.reset()` 放在 import 之前：既清理 pf_counts，又不会冲掉随后恢复的 KDA。

### 6.4 prefill phase（1011–1023）—— 后缀 prefill + PP 行 + 抓 prefill 末快照

```cpp
const int p0 = (int) q.reused;
const int pn = (int) q.r.ids.size() - p0;
const float* lg = pn > 0 ? model.prefill(q.r.ids.data()+p0, pn, p0, nullptr,nullptr,nullptr)
                         : /* 理论不会发生（best 严格短）*/ model.step(...);
...
// PP 行：第 3 字段=总长，第 6 字段改为 q.reused；tok/s 按新 token 数算
std::printf("PP %d %zu %zu %.1f %.1f %zu\n", q.rid, q.r.ids.size(), q.r.ids.size(),
            q.prompt_ms, q.prompt_ms>0 ? 1000.0*(double)(q.r.ids.size()-q.reused)/q.prompt_ms : 0.0,
            q.reused);
q.pos = (int) q.r.ids.size(); q.live = q.r.ids; q.phase = 1;
// 抓 prefill 末快照，供后续请求复用（KDA 精确在 prompt 末点）
if (model.paging_enabled() && q.live.size() >= 8 && q.live.size() < (size_t)model.seq_ctx()) {
    PagingPrefixSnap sp; std::string perr;
    if (model.paging_export_prefix(q.slot, q.live, {}, sp, perr) && ...) share_snaps.push_back(std::move(sp));
}
```

### 6.5 单会话循环（`best_snap`，1278–1305）—— 是否扩展

**建议扩展，但作为第二步（低风险增量）**：
```cpp
if (best_snap >= 0) {
    beat("restore");
    if (model.paging_enabled()) {
        // snaps[best] 是含连续 mla_lat/kpe 的 KdaSnapshot；先 promote 再 import
        PagingPrefixSnap ps; std::string perr;
        if (model.paging_promote_prefix(snaps[best], ps, perr)) {
            model.reset();                    // 清 KDA/pf_counts
            model.paging_import_prefix(0, ps, nullptr);   // 0 = 唯一 session
            model.paging_release_prefix(ps);  // 或把 ps 留在缓存供复用（推荐）
        } else { model.restore_kda_snapshot(snaps[best]); }  // 兜底（非 paging 语义）
    } else {
        model.restore_kda_snapshot(snaps[best]);           // 原路径逐字不变
    }
    reused = best_len;
}
```
`can_reuse_live` 分支（1279–1284）在 paging 下当前只复用 KDA 不复用段——这与「活 slot KDA 位置正确（live_tokens 就是当前位置）」一致，**保持原样即可**；若要连 MLA 段一起复用，需 `paging_share_prefix(0, 0, ...)`（同 slot 无意义），故不改。
> `push_snap`（1179–1195）可同步 `paging_export_prefix` 供多会话/后续复用，但单会话只有 slot 0，收益有限；MVP 可只在 best_snap 处扩展。

---

## 7. KDA 与共享 MLA 段的配合规则（总结）

| 事件 | MLA KV | KDA |
|---|---|---|
| export | 段 refs++，段 SEAL（含尾段），payload 留池 | `save_kda_snapshot(include_mla=false)` 抓 state/conv 到 host |
| import | 目标 session map 改指共享段（refs++），重建页表；写共享段触发 CoW | `restore_kda_snapshot(KDA-only)` 写目标 slot 的 state/conv + rope + mtp_tokens |
| 后续 prefill 后缀 | `pos0=reused`；`paging_prepare_write` 对 SEALED 段 CoW，其他会话不受影响 | 从恢复点继续递归推进 |
| snapshot 淘汰 | `paging_release_prefix` refs--，0 则段 FREE | host 快照析构自然释放 |

---

## 8. 风险清单

| ID | 风险 | 影响 | 缓解 |
|---|---|---|---|
| R1 | **段引用泄漏**：slot 复用/snapshot 淘汰漏 release | 段池耗尽，CoW 抛错 | `admit`/`finish_req`/cache evict 三处都调用 release；加 `refs_held` 断言 + 日志 |
| R2 | **KDA 位置错配**：从 decode 中的 live slot 取 KDA | 答案错乱（隐蔽） | MVP 禁止 live slot 作 KDA 源；snapshot 严格在抓点位置使用（§4.1） |
| R3 | **尾段未 SEAL** → 源写入污染目标 | 前缀 KV 被改 | export 对所有 nseg 段无条件 SEAL（§5.3） |
| R4 | **slot 复用时页表残留** | 新请求读到旧段 | `paging_release_session` 重建私有段 + `paging_sync_table`；`reset()` 之后 import 再重建 |
| R5 | `seq_bind` 未绑定就调 export/import | 抓错会话 KDA / 写错 slot | API 内显式校验 `cur_seq_ == s/d`，否则返回 false + err |
| R6 | `paging_mu_` 竞争 | refs/state 竞态 | 所有新 API 持锁；serve 单线程、slot 边界调用；不在持锁时做长时间 H2D/D2H（先拷贝后持锁登记） |
| R7 | **`save_kda_snapshot` paging 下读错物理行**（§4.2） | 磁盘 ckpt / restore 内容错 | 第二轮修 gather（§5.8）；未修前 `MAYA_LING_PAGING=1 && restore_dir` 组合标为已知不可用并在日志告警 |
| R8 | `restore_kda_snapshot` 的 MLA 连续写覆盖池首 | 破坏其它会话段 0 | KDA-only 传入（mla_lat 空）；建议在该函数入口 `if (paging_on_ && !snap.mla_lat.empty()) throw` |
| R9 | CoW 代价：每次 import 首次写尾段复制整段 | ~74MiB/会话，长 prompt 首 token 变慢 | 记录指标；可选改为按 SEG 边界对齐复用（需 16K cut 抓 KDA，见 D3） |
| R10 | 与 agent-perf 同改 ling_model.cu | merge 冲突 | 只改 paging 内部区 + save/load 区；perf 改 mla_prefill/tiled；主 agent 合并 |
| R11 | tiled 性能交互 | 共享后 prefill 走 absorbed `walk_chunk`（~240 tok/s） | 依赖任务 2a 的 staging kernel；2b 不假设 tiled 可用，正确性优先 |
| R12 | 快照缓存内存 | 每 snapshot 85MiB KDA；16 份 ≈ 1.4GiB host | `max_share_snaps` 默认 16，可用 env 调；snapshot 不存 MLA 字节 |
| R13 | 磁盘 cap 淘汰 .seg 使 snapshot 悬挂 | import 时 hash 段缺失 | promote 逐段校验、缺段跳过（复用 ling_restore 的 skipped 日志） |
| R14 | 磁盘 `load_restore_disk` 每次 admit 都扫盘 | 冷路径延迟 | lazy 只加载一次；缓存进 share_snaps，命中即止 |

---

## 9. 实施步骤（第二轮，待主 agent 通知 perf 提交后）

1. **Step 1（core，ling_model.hpp/cu）**：加 `PagingPrefixSnap` + 6 个 API 声明；实现 `paging_export_prefix / paging_release_prefix / paging_import_prefix / paging_release_session`；同步修饰 `save_kda_snapshot`（§5.8）与 `restore_kda_snapshot` 守卫（R8）。语法检查（g++ -fsyntax-only）。
2. **Step 2（core，磁盘路径）**：实现 `paging_promote_prefix`；`paging_save_prefix_disk` / `paging_load_prefix_disk` 若主 agent 确认需要则一并做（D2）。
3. **Step 3（serve，ling_main.cu multi_serve_loop）**：按 §6.1–6.4 接入 4 点；先跑 `paging=0` 回归（PP 第 6 字段仍 0，行为不变）。
4. **Step 4（serve，单会话 best_snap）**：按 §6.5 扩展；`paging=0` 走原 `restore_kda_snapshot`。
5. **Step 5（验证，主 agent 统一编译 20G 护栏）**：
   - `tools/paging_shared_prefix_test.py`（两会话 64K 共享 + 不同 needle）应仍全对，且 PP 第 6 字段 > 0（新请求命中快照）。
   - 新增/改造 needle 测试：同一 prompt 连续发两次（第二次应 `reused>0`、prefill 时间显著下降、needle 命中）。
   - 磁盘路径：`MAYA_LING_PAGING_DIR` + 重启后同前缀请求命中（promote + import）。
   - 回归：`MAYA_LING_PAGING=0` 全部现有 needle / PP 格式不变。
6. **Step 6**：写自查报告 + 交主 agent merge/commit（本 agent 不 commit）。

---

## 10. 需要主 agent 决策的点

| 编号 | 决策 | 建议 | 理由 |
|---|---|---|---|
| **D1** | 第二轮是否同时修 §4.2 的 `save_kda_snapshot` paging gather bug？ | **修**（§5.8） | 不修则磁盘 ckpt 在 paging 下内容错，自动共享的磁盘源不可用；改动局限 save/load 区 |
| **D2** | 磁盘持久化（`paging_save/load_prefix_disk`）本轮是否做，还是只复用现有 `load_restore_disk` + promote？ | **先做 promote，save 交给下一轮**（除非要求跨重启写） | promote 已能读现有 ckpt；save 需要 hash 索引，工作量大 |
| **D3** | 是否支持「从 decode 中的 live slot 共享 KDA」？ | **MVP 不做**；将来在 prefill 16K cut 抓 KDA 快照（像单会话那样） | KDA 位置必须精确；live slot 已前移，强行复用会答案错 |
| **D4** | `max_share_snaps` 默认值与是否暴露 env/Models 页？ | 默认 16，先硬编码 + env `MAYA_LING_SHARE_SNAPS`，**不改 Models 页** | 契约限定不动 serve/models.py；env 足够运维调节 |
| **D5** | 单会话 best_snap 扩展（§6.5）与多会话接入是否同 commit？ | 同 commit，但分两个验证用例 | 共享同一批 core API，拆开反而难回归 |
| **D6** | CoW 尾段代价（R9）是否现在优化为 SEG 边界对齐？ | **不优化**，记录指标即可 | 需改 prefill 切分与 KDA 抓点，超出本缺口范围；依赖任务 2a |

---

## 11. 本轮产出与边界声明

- ✅ 已读：v2 契约全文、v1 契约全文、`agent_core/restore/serve_report.md`、`aa02afb` 的 `ling_model.cu/hpp`、`ling_restore.hpp`、`ling_main.cu` 相关段落、现有 `paging_shared_prefix_test.py`。
- ✅ 已产出：本文档（含精确签名、伪代码、接入行号、14 条风险、6 步实施、6 个决策点）。
- ❌ 未做：不改任何源码、不编译、不 commit、不跑 needle（按契约由主 agent 统一执行；第二轮才改码）。

---

# 实施记录（第二轮，基于 HEAD 4d83873）

> 2026-11-30。本轮**实际改码**，未编译（按契约由主 agent 统一 20G 护栏编译）、未 commit。
> 改动文件（3 个，仅所有权内）：`src/ling/ling_model.hpp`、`src/ling/ling_model.cu`、`src/ling/ling_main.cu`。
> 未碰 `ling_kernels.*`（perf 已提交）/ `ling_restore.hpp` / `serve/models.py`。
> git diff --stat：`ling_main.cu +112/-?`、`ling_model.cu +224`、`ling_model.hpp +34`（合计约 364  insertions）。

## A. 改了哪些函数

### `src/ling/ling_model.hpp`
- 在公开 paging API（原 215 行后）新增嵌套结构 `PagingPrefixSnap`（段 id 映射 + 引用计数 + KDA-only 快照 + tokens/pics/rope/seg_hashes 预留）与 5 个方法声明：
  `paging_export_prefix / paging_release_prefix / paging_import_prefix / paging_release_session / paging_promote_prefix`。
- 私有声明未动（实现全部作为 public 成员函数）。

### `src/ling/ling_model.cu`
在 `paging_share_prefix` 之后（现 892–1078 行）新增 5 个实现：
- `paging_release_prefix(out)`：持 `paging_mu_` 逐段 `release`，清空 out（幂等）。
- `paging_export_prefix(s, tokens, pics, out, err)`：先 `save_kda_snapshot(include_mla=false)` 抓 KDA（不持锁），再持锁复制段映射、**对所有 nseg 段（含短尾段）SEAL + add_ref**。要求 `cur_seq_==s`。
- `paging_release_session(d)`：持锁释放该会话全部段引用并 **置 -1 后重新 alloc 私有 ACTIVE 段**，重建页表。修 slot 复用泄漏（额外必须修项）。
- `paging_import_prefix(d, snap, reused_out)`：持锁把目标前 nseg 个逻辑段改指快照物理段（+ref，旧段 release），重建页表并同步 live 指针；锁外调 `restore_kda_snapshot(snap.kda)`（mla_lat 为空 → 不触发连续 KV 写）。
- `paging_promote_prefix(snap, out, err)`：把含连续 mla_lat/kpe 的 `KdaSnapshot`（如 `load_restore_disk` 输出）按段写进新 SEALED 段，转成可 import 的快照。本轮 serve 未调用（D2 延后磁盘路径），保留为 core API。

修改：
- `save_kda_snapshot`（现 6463–6493 行）：**D1 bug 修复**——paging=1 时改为按 `paging_sessions_[cur_seq_].seg[dev_idx][il]` 逐段 D2H gather（段内物理连续），不再从池首连续读 `n_tok` 行。paging=0 分支逐字不变。
- `restore_kda_snapshot`（现 6501–6508 行）：新增守卫——paging=1 且 `snap.mla_lat` 非空时直接抛错，强制走 promote+import，杜绝连续写覆盖池首（R8）。

## B. serve 接入点（最终行号，HEAD 4d83873 + 本轮改动后）

多会话 `multi_serve_loop`：
- `Req` 加 `size_t reused`（约 889 行）。
- 905–924：新增 `max_share_snaps`（env `MAYA_LING_PAGING_SHARE_SNAPS`，默认 16）+ `share_snaps` deque + `push_share_snap` lambda（paging=off 时直接 return，零开销）。
- `finish_req`（约 949 行）：`reqs[slot].reset()` 前抓快照 + `paging_release_session`。
- `admit`（约 979–1002 行）：`seq_bind` → `paging_release_session` → 最长严格前缀匹配 → `reset()` → `paging_import_prefix` 命中则设 `q->reused`。
- prefill phase（约 1058–1079 行）：`prefill(ids+p0, pn, p0, ...)` 只做后缀；PP 行第 6 字段改为 `reused`、tok/s 按新 token 算；prefill 末抓快照。
- 循环退出（约 1095 行）：release 所有缓存快照引用。

单会话 `serve_loop`：
- 1217–1218：新增 `paging_snaps` deque（原生段快照，**不复制 MLA 字节**）。
- `push_snap`（约 1255–1268 行）：paging 时同时 `paging_export_prefix(0, toks, pics, ps)` 入 `paging_snaps`，带同样的 max_snaps 淘汰 + release。
- 前缀匹配（约 1358–1386 行）：新增 `else if (paging_enabled())` 分支，在 `paging_snaps` 里找最长严格前缀（含 pics 校验），命中则 `paging_release_session(0)` → `reset()` → `paging_import_prefix(0, ps)`；`reused=best_len`。非 paging 走原 `restore_kda_snapshot` 路径，逐字不变。
- 退出（约 1797 行）：release 所有 `paging_snaps` 引用。

> **与设计报告 §6.5 的一处偏离**：原计划用 `paging_promote_prefix` 把 `snaps`（KdaSnapshot）转成段快照。实施中发现 `push_snap` 仅在 `persist_disk || !rdir.empty()` 时才 `include_mla`，默认（无 restore dir）快照不含 MLA 字节 → promote 必定失败。故改为单会话直接维护原生 `PagingPrefixSnap` 缓存，既不依赖 restore dir，也避免每份快照复制 O(n_tok×672B×7) 的 MLA host 字节（128K prompt 时单份可达数百 MB）。`paging_promote_prefix` 仍保留供后续磁盘路径使用。

## C. 两处 bug 修复细节

1. **D1 — `save_kda_snapshot` 在 paging 下读错物理行**：原实现从 `l.lat`（整池首地址）连续 D2H `n_tok` 行；paging 下逻辑 token 由页表散落到各物理段，读到的是别的会话数据/未写行 → 磁盘 ckpt 内容错。现按 `paging_sessions_[cur_seq_].seg[l.dev_idx][il]` 逐段取物理段 id，从 `l.lat + sid*SEG*row` D2H 到 `lv[j*SEG*row]`，每段有效 `cnt=min(SEG, n_tok-j*SEG)`。paging=0 仍走原连续读。
   （配套 R8：`restore_kda_snapshot` 对 paging+MLA 载荷抛错。）
2. **slot 复用段引用泄漏**：`reset()` 只 memset KDA/pf_counts，从不 release 段引用。现 serve 在 `finish_req` 与 `admit` 两处显式调用 `paging_release_session(slot)`；该函数先 release 全部旧引用并把 map 置 -1，再重新 alloc 私有 ACTIVE 段并重建页表（置 -1 避免在池耗尽时残留已释放段 id 造成别名）。

## D. 自查结果
- `g++ -std=c++17 -fsyntax-only -x c++ ... ling_model.hpp` → exit 0（仅 `#pragma once in main file` 无害警告）。
- 三文件花括号计数平衡（cu 1076/1076、hpp 96/96、main 384/384）。
- 全 diff 人工复核：无重复 `} else {`（修过一处 replace 残留）、所有 `q.reused` 已声明、所有新增 API 已声明+实现配对。
- 未跑 ninja / 未做端到端 needle（主 agent 统一）。

## E. 编译注意点 / 遗留风险（交主 agent）
1. 新 API 全部在 paging=0 时早退；`share_snaps`/`paging_snaps` 始终声明但为空，默认行为零改变（PP 第 6 字段仍为 0）。
2. `paging_export_prefix` 在 prefill 各 cut 处 SEAL 短尾段 → 下次写触发整段 CoW（~74MiB/7 层）；按 D6 不优化，仅记录。
3. `paging_release_session` 在 `finish_req` 与 `admit` 各调一次（第二次作用于已 re-arm 的私有段），略浪费但保证不泄漏。
4. `paging_promote_prefix` 的 `mla_idx` 按「非 KDA 层的层序」与 `save_kda_snapshot` 的 push 顺序一致；若后续改 `load_restore_disk` 的重组顺序需同步核对。
5. `restore_kda_snapshot` 新增抛错可能影响 paging=1 下旧的磁盘 restore 调用方；已确认全仓仅 ling_main.cu:1299 一处外部调用，且已改为非 paging 分支。
6. 未改 `MAYA_LING_PAGING_SEGS` 默认值；共享快照持有额外引用会占用段池，长 prompt + 多快照场景需调大该值（建议主 agent 验证时观察 CoW/耗尽日志）。
