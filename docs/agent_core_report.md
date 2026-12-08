# 阶段 A+B 自查报告 —— agent-core（段页表机制 + 段级 CoW）

- **基线**：`feat/ling-tp-plus-split @ fe0f23b`，工作区 tracked 改动仅本 agent 的 `src/ling/ling_model.cu` / `src/ling/ling_model.hpp`；未触碰 `ling_restore.hpp` / `ling_main.cu` / `serve/models.py` / `tools/ling_fit.py`，未 commit。
- **硬性回归**：`MAYA_LING_PAGING=0`（默认）时所有新增分支均不进入，`paging_on_=false`；writer/reader 拿到的仍是原来的 `poc_store_page(gp)` / `d_iota` / wmma 路径，行为与 fe0f23b 一致。`paging=1` 时 `cells_poc_mode()` 强制返回 0，CELLTEST 被忽略。

## 1. 改了哪些函数 / 新增接口

`src/ling/ling_model.cu`：
- 匿名 namespace 新增 env 读取：`paging_enabled_env()` / `paging_seg_tok_env()` / `paging_nseg_env()`；新增契约规定的 `paging_perm(int logical, const int* seg_base, int seg_tok)`。
- `cells_poc_mode()`：paging=1 直接返回 0；新增模板 helper `store_page_for(gp, l)`，paging=1 返回 `l.page_table`，否则原样返回 `poc_store_page(gp)`。
- `Model::Model`：读 env 置 `paging_on_`，paging 时关 CUDA graph（页表/CoW 是 host 驱动，graph 会重放旧指针）；初始化 `SeqState::page_table`；GPU `l0/l1` 确定后调用 `paging_init_state()`。
- 新增 `paging_init_state / paging_sync_table / paging_prepare_write / paging_share_prefix`（实现见下）。
- `load_layer_weights()`：MLA 分支新增 paged 池分配路径（原路径逐字保留在 `else`）；`l.layer_idx=il`。
- scratch 分配处（原 1240 附近）：新增 paging 日志分支，原有 pad/fallback/perm 三个 CELLTEST 分支不变。
- `seq_bind()`：除 conv/state/lat/k_pe 外，按 `[gpu][layer]` 保存/恢复 `page_table`；TP 的 `tp_layers` 也一起切（原代码只切 `layers_`，TP 多会话原本就没切 lat/k_pe，paging 路径下页表补切了）。
- `step_issue / step_window / prefill`：仅加一行 `paging_write_pos_ = pos/pos0` 记录下一个 KV 写入的逻辑位置。
- `mla_decode()`：`paging_prepare_write(l, il, pos, 1)` → writer 用 `store_page_for` → 新增 paging 分支用 `glmd::mla_dec(..., l.page_table, ...)`（wmma 无 cells 入参，paging 必须绕开）。
- `mla_prefill()`：paging 时强制 `use_tiled=false`（tiled cuBLAS 路径按裸物理行读 lat/k_pe，无页表）；absored 分支与 tiled 分支的 writer 均用 `store_page_for`，`mp.page_table=store_page_for(gp,l)`，下游 `walk_chunk` 消费该数组，kernel 调用逻辑未改。
- `mla_decode_win()`：hook + writer 接页表；paging 时跳过 `mla_dec_wmma`，逐 token 走 `glmd::mla_dec(..., l.page_table, ...)`。
- MTP 层（`il == n_layers`）不参与分页，其 `kv_store_split(..., nullptr)` 保持原样。

`src/ling/ling_model.hpp`：
- `Layer` 加 `page_table`（live 设备页表指针）、`layer_idx`、`lat_row_bytes`；`SeqState` 加 `page_table[gpu][layer]`；`Gpu` 加 `page_table_per_layer[64]`（当前会话的每层注册表）；Model 加 `PagingSegPool`（state/refs/next_free + alloc/add_ref/release）、`PagingSession`（[gpu][layer][逻辑段]→物理段）、`paging_*` 成员/方法；公开 `paging_enabled()` / `paging_segment_tokens()` / `paging_share_prefix()`。

## 2. 三条已验证路径的页表指针替换点（kernel 逻辑一行未改）

| 路径 | 调用点（当前行号） | 原指针 | 新指针 |
|---|---|---|---|
| writer `kv_store_split` store_page | 2878 / 3610 / 3690 / 5299 | `poc_store_page(gp)` 或 `nullptr` | `store_page_for(gp, l)` → paging 时 `l.page_table` |
| decode 注意力 `glmd::mla_dec` cells | 2883 | `gp.d_page_table`（perm PoC） | paging 新分支 `l.page_table` |
| window 注意力 `glmd::mla_dec` cells | 5304 | `gp.d_iota` | paging 时 `l.page_table` |
| prefill `glmd::mla_prompt_wmma` → `walk_chunk` | 3622 (`mp.page_table`) | `poc_store_page(gp)` | `store_page_for(gp,l)` → `l.page_table` |

## 3. per-layer / per-session 页表组织

- 段池：**每个 (GPU, MLA 层) 一份**独立 flat buffer（`lat` 与 `k_pe` 各一份），容量 `n_seg × SEG_TOK` 行；行宽 `lat_row_bytes`（q8=KL+KL/32*2=544B，f16=1024B）+ `k_pe = R*2=128B`。`l.lat` / `l.k_pe` 在 paging 时直接指向池首地址，所有会话共享同一物理池。
- 页表：`int*`，长度 `o_.ctx`，**每 (GPU, MLA 层, 会话) 一份**。设备指针存在 `Layer::page_table`（live）/ `SeqState::page_table[gpu][layer]`（全部会话）/ `Gpu::page_table_per_layer[layer]`（当前会话索引）；`seq_bind` 三者同步切换。
- host 元数据：`paging_pools_[gpu][layer]` 保存段的 `FREE/ACTIVE/SEALED` 与引用计数；`paging_sessions_[session].seg[gpu][layer][逻辑段] = 物理段 id`。`paging_sync_table()` 用 `paging_perm(i, seg_base, SEG_TOK)` 生成整张页表并 H2D 拷贝；`gp.d_page_table` 在 paging 下兼作第一张 live 表的别名（仅供兼容观察，kernel 实际用 `l.page_table`）。
- env：`MAYA_LING_PAGING`（总开关，默认 0）、`MAYA_LING_KV_SEG_TOK`（默认 16384）、`MAYA_LING_PAGING_SEGS`（默认 `ceil(seq_ctx/SEG)*n_seq + 2*n_seq + 8` 的 CoW 余量；小于最小需求会明确报错）。`MAYA_LING_PAGING_DIR` 由 agent-restore 阶段 C 用，本阶段不落盘。

## 4. 段级 CoW 行为

- 初始化：每个会话每个逻辑段分配一个私有 `ACTIVE` 段（id=`si*nlog+j`）。
- 写满 `SEG_TOK`（`p % SEG_TOK == SEG_TOK-1`）时把段标 `SEALED`（只读可共享）；未写满的最后一段保持 `ACTIVE` 且只被一个会话引用。
- `paging_share_prefix(dst, src, n_tok)`：把 dst 前 `nseg` 个逻辑段改指向 src 的物理段（src 前缀同时 SEALED，refs++，dst 旧段 refs--）；逐 (gpu,layer) 重建 dst 的设备页表。这是阶段 A 两会话共享前缀的显式入口（服务端自动共享需接阶段 C 的 ckpt/去重逻辑）。
- 回退写：写前 `paging_prepare_write()` 若发现目标段 `SEALED`，先 `cudaMemcpyAsync(cudaMemcpyDefault)` 整段复制 lat+k_pe 到新 `ACTIVE` 段，重写本会话所有引用该段的逻辑段映射，更新引用计数，再重建设备页表；writer 随即在流中写新段，其他会话看到的旧段内容不变。

## 5. 自查方法与结果

- `g++ -std=c++17 -fsyntax-only -x c++ -I/usr/local/cuda/include -Iinclude -Isrc -Isrc/ling -Isrc/hy4 -Isrc/ds4 src/ling/ling_model.hpp` → exit 0（仅 `#pragma once in main file` 无害警告）。
- `grep` 逐一核对 4 处 `kv_store_split`、3 处 `mla_dec` cells、`mp.page_table` 与 `paging_prepare_write` 调用点，所有分支均覆盖；MTP 专用 store 保持 nullptr 是有意为之。
- 未跑 ninja / 未做端到端 needle（按契约由主 agent 统一执行）。

## 6. 已知风险 / 编译时注意

1. **restore 路径未 paging 化**：`save/load_restore_disk`（ling_model.cu 末段、agent-restore 独占）仍按 `seq_ctx_ * 行宽` 读写 `l.lat`；paging=1 时 `l.lat` 指向大段池，直接 restore 会写错位置。阶段 C 接入前请勿在 paging=1 下用旧 restore 点；默认 paging=0 不受影响。
2. **tiled prefill 被禁用**：paging 时强制走 absorbed `walk_chunk` 路径，长 prompt 性能会下降（正确性优先）；若要恢复 tiled 性能，需要新增按页表 gather lat/k_pe 的 staging kernel（本阶段未做）。
3. **`walk_chunk` 的 Gather 分支**在映射物理 c 后又用 `c <= pos` 过滤（物理行号 > 逻辑 pos 会被误丢）；本项目只用 `AttnWalk::Dense`，不受影响，但后续若启用 Gather 需先修该判断。
4. **显存**：段池按 `n_seg * SEG_TOK * 672B/层` 分配，`MAYA_LING_PAGING_SEGS` 给太大或单卡承载多个 MLA 层会显著增大显存；TP/层切下每层副本独立。CoW 失败会明确抛错提示调大 SEGS。
5. **多会话 + TP**：原基线 `seq_bind` 只切 `layers_`（TP 时为空），lat/k_pe 未切；本次只补了 page_table 的 TP 切换，不修复基线的 lat/k_pe 行为。阶段 A/B 建议先用层切（非 TP）验证双会话。
6. **CoW 触发点依赖 host 写入位置**：`paging_write_pos_` 在 `step_issue/step_window/prefill` 更新；若有绕过这些入口直接写 KV 的新代码路径，需同步更新，否则 Sealing/CoW 判断会用旧位置。
7. **编译验证**：本 agent 未编译；主 agent 统一编译（20G 护栏）时请关注新增模板 `store_page_for` 与私有嵌套类型访问（已用模板规避），以及 `std::mutex` 成员使 Model 不可拷贝（原本已有 unique_ptr/thread 成员，应无影响）。
