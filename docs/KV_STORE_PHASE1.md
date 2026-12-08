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
- 段大小：`MAYA_LING_KV_SEG_TOK`，默认 16384；旧兼容别名已移除。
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

## RAM segment pool（2026-12-02）

- 只段化**含 MLA 的 RAM 快照**；KDA-only 检查点保持原样。
- `RamSnap` 保存 tokens/pics/KDA + `RamBlockRef` 列表；MLA 在 `ram_blocks` 池里按 `(16K块, MLA层)` 存放。
- 同 slot + 同 epoch 的前缀 block 直接复用 UUID（append-only），新快照只新增尾部 block。
- 跨 slot / 非零拷贝恢复：`materialize_ram()` 把 block 拼回连续 `KdaSnapshot`，再 `restore_kda_snapshot`。
- 池字节单独计入 `ram_block_bytes`；RAM cap 用 `KDA/元数据 + pool` 计算；`drop_ram_snap` 按 refcount 释放 block。
- 段大小统一为 `MAYA_LING_KV_SEG_TOK`，默认 16384；旧 `MAYA_LING_RAM_SEG_TOK` / `MAYA_LING_PAGING_SEG` 已移除，不再单独控制 RAM 分段。
- 验证：17K prompt 第二次完整快照 `reused=7 new=7`、pool 47.2→49.0 MiB；跨 slot 恢复 `reused=30 (mla-copy)`。
- 未做：RAM 满时冷 block 刷盘、KDA 段化、跨 slot 的 block 级共享、async writer。


## 2026-12-02 后续：冷块刷盘 / 跨 slot 共享 / 并行 writer / 64K A/B

### RAM 冷块刷盘

- 新增 `MAYA_LING_RAM_FLUSH_PCT`（默认 **20**；**最低按 1% 处理**，0/负数也按 1%）：RAM 缓存超过 `MAYA_LING_RAM_SNAPS_GB` 时，优先丢弃 KDA-only；仍有 MLA 快照时，按 LRU 选冷快照，把它的每个 `(16K块, MLA层)` block 写成标准 `.seg`，再只写 checkpoint 的 KDA/元数据/refs，最后从 RAM 删除该快照。每次触发至少尝试刷一个冷快照（因此至少一个 block），即使 1% cap 小于一个 block。
- 新增 `MAYA_LING_RAM_FLUSH`：默认在配置了磁盘 root 时开启；`MAYA_LING_RAM_FLUSH=0` 是唯一显式关闭方式。
- 磁盘 root 与 restore/paging 一致：`MAYA_LING_PAGING_DIR` 优先，否则 `--restore-dir`。没有 root 时退回原 LRU 丢整份快照。
- 冷快照写入后把 catalog 条目加入 `disk_snaps`；重启时 `load_catalog()` 按 `last_used` 降序保留最新 16 条，避免只加载数据库顺序的旧条目。
- 实测（2×32K、nvfp4、1 GiB RAM cap）：同前缀两路 `reused=7`（跨 slot block 共享）；冷刷盘每次释放约 **75.2 MiB**（KDA 78.5 MB 为主）；重启后 `loaded 16`，匹配 prompt 命中 `multi restored ... reused=103`。

### 跨 slot block 级共享

- `RamBlock` 增加累计 `prefix_hash`（XXH3 over tokens + picture signatures + block end marker）和 `disk_id`。
- `store_ram_mla()` 不再要求同 slot/同 epoch，而是按 `(block, layer, n_tokens, prefix_hash)` 跨所有 RAM 快照复用；block 不可变，相等前缀即相等 KV。
- 共享 block 被刷盘后，引用它的其他快照仍可通过 `materialize_ram()` 从 `.seg` 读回。
- 同 slot+epoch 仍走 zero-copy；跨 slot 恢复走 MLA copy。

### per-layer shard 并行化

- `kv_store::save()` 改为按 token block 并行：每个 worker 负责一个 block 的 `n_mla` 个 shard；`MAYA_LING_KV_WRITE_THREADS` 默认 **4**（1 = 旧串行）。
- 并行前只做一次 cap reserve；每个 shard 写入不再做目录 cap 扫描；checkpoint 写入后再校验全部 shard 仍存在。
- `MAYA_LING_KV_TIMING=1` 打印 `tokens/blocks/shards/threads/ms`。
- 128K tokens、1M ctx、nvfp4、HDD 上实测（最终 131072 token 快照）：

  | 段大小 | threads | save ms |
  |---:|---:|---:|
  | 16K | 1 | 1589–2402（有 HDD 波动） |
  | 16K | 4 | 432–440 |
  | 64K | 4（实际 2 个 block） | 508–530 |

  结论：并行 writer 在本机 HDD 上约 **3.6–5.5×**；64K 段文件数从 56 降到 14，但本机 HDD 上反而比 16K/4 慢约 **18%**，暂不默认改成 64K。段大小继续由 `MAYA_LING_KV_SEG_TOK` 控制，默认 16K。

### 仍未做

- 冷刷盘当前是同步写，会阻塞 serving；异步 writer 未做。
- KDA 仍每份 78.5 MB 整份写入；KDA 段化/压缩未做。
- 冷刷盘的 block 写入仍按 block 串行；`save()` 的 per-block 并行尚未复用到 spill 路径。
- 64K 段只在 128K/HDD 上做了 A/B；1M、SSD、并发场景未做。
