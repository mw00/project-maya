# KV Store — Phase 1（磁盘格式统一）

> 2026-12-02。只改存储层，不改 live KV 寻址。

## 已完成

- 新增 `src/ling/ling_kv_store.hpp`：
  - content-addressed `.seg` + 自包含 `.ckpt` + SQLite `index.db`；
  - `save()` / `load()` / `touch()` 三个入口；
  - 与 paging 开关解耦：paging 只决定 live KV 在 VRAM/host 怎么放，不再决定快照格式。
- 段粒度：**每个 (16K token 块, MLA 层) 一个 shard**（`n_layers=1` 的 `.seg`）；
  - checkpoint 升级为 v3，记录 `n_mla` 与每块每层的 refs；
  - 1M nvfp4 = 64 块 × 7 层 = 448 个 shard，单 shard ~6.5 MiB；
  - 旧 v2 checkpoint 直接过期（不迁移）。
- `Model::save_restore_disk()`、`load_restore_disk()`、`touch_restore_usage()` 改为调用 `kv_store`：
  - `MAYA_LING_PAGING_DIR` 优先作为 root；
  - 否则用 `--restore-dir`；
  - paging on/off 都写同一种磁盘格式。
- 旧 `.lingrp` 已**完全移除运行时支持**：不再读取，也没有环境变量回退；旧文件直接忽略。
- 段大小：`MAYA_LING_KV_SEG_TOK`，兼容 `MAYA_LING_PAGING_SEG`，默认 16384。
- 写入时把 `restore_dir_max_mb` 传给段/ckpt 写入器，先 reserve/evict 再写；写完校验本快照的所有段仍在，避免 cap 过小留下不完整 checkpoint。
- 单元测试：`tests/ling_kv_store_test.cpp`（per-layer 3 块×2 层=6 shard round-trip、flat v3 兼容、index、touch、cap 过小拒绝）。

## 验证

- 单元测试：`g++ -std=c++17 -O2 -I src tests/ling_kv_store_test.cpp -lsqlite3 -o /tmp/ling_kv_store_test && /tmp/ling_kv_store_test` → PASS。
- 引擎构建：`ninja -C build -j10 maya-ling` → exit 0。

## 尚未做（后续 Phase）

- RAM segment pool / paging off RAM 段化 / RAM 满刷盘 / 安全关闭 flush。
- 异步 checkpoint、更快哈希、`touch` 只读元数据。
- 64K 段 A/B、MTP KV 入段、KDA 压缩。
- paging 的 pool hash 索引与 HOT 一致性。

## 注意

- `--restore-dir-max-mb` 必须大于单份快照；1M nvfp4 约 2.9 GiB，默认 2048 MiB 不够。cap 过小时 `kv_store::save()` 会返回错误，不会静默写出坏 ckpt。
- 旧 `.lingrp` 文件不会被删除（只忽略），需要时手动清理。

## Phase 1d + 2a（2026-12-02）

- 块索引用 **32-hex 随机 UUID**（128-bit），不再把内容 FNV 当主键。
- 落盘时才在 segment header 写校验值；读取时 `load_segment_file` 边读边校验。
- `kv_store::load_catalog()`：启动只读 ckpt header/tokens/pics/block refs，**跳过 KDA 和 block payload**。
- `kv_store::materialize()`：admit 命中前缀后才读该 checkpoint 的 KDA + blocks，边读边校验。
- 坏块校验失败：`kv_index::expire_block()` 删除引用该块的所有 checkpoint 及其后代；祖先保留。
- multi-serve（含 paging-on）与单会话都走 lazy catalog；paging-on 在 admit 命中后才 materialize + promote。
- 代价：UUID 不做内容去重；32-hex 是 128-bit id，碰撞概率可忽略。

## XXH3（2026-12-02）

- segment id / checksum / checkpoint id 从 FNV-1a 换成 XXH3（header-only `XXH_INLINE_ALL`）；
- 新增 header-only `src/ling/ling_hash.hpp`（`XXH_INLINE_ALL`，与系统 libxxhash 结果逐字节一致）；
- 磁盘格式 bump：segment v3→v4→v5、checkpoint v4→v5→v6；旧缓存按既定策略过期；
- 读取仍是边读边算 checksum；落盘时写一次。

- 过期块文件现在随 `expire_block` 一起删除（commit `f3993a0`）。
