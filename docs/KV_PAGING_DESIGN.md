# Ling MLA KV 段化分页 + 磁盘共享 —— 实现设计契约 v1

> 2026-11-30。这是并行开发的共享契约：**所有 agent 必须先读本文，严格遵守文件所有权和接口**。
> 目标：MLA KV 按 16K 分段、页表映射、多会话/checkpoint 共享物理段、磁盘内容寻址去重。
> 基线：分支 feat/ling-tp-plus-split @ fe0f23b。所有现有功能（host offload / 8路并发 / 流水线 / restore point）不得回归。

## 0. 硬约束（不可违反）
1. 编译并行内存 ≤ 20G：`systemd-run --scope -p MemoryMax=20G -p MemoryHigh=18G -p MemorySwapMax=0`。
2. 不碰 main 分支；改动全部在 feat/ling-tp-plus-split。
3. 默认行为零改变：新功能全部 env opt-in，默认 off，走原来的 d_iota / self-contained restore 路径。
4. 正确性验证只能用 needle/语义（`f32` 累加顺序随页表变，禁止 bit-exact）。
5. 不复制/记录 API key 值。
6. 每阶段编译 + 端到端 needle 验证通过才进入下一阶段；每阶段一个 commit。

## 1. 关键事实（已从代码确认，不要重新调研）
- 7 个 MLA 层，每层 lat=q8 544B/row + k_pe 128B/row = 672 B/token；ctx 个物理行。
- `kv_store_split_kernel`（ling_kernels.cu:475）已有 `store_page[p]` 参数：`sp = store_page[p]` 作 lat/k_pe 物理存储索引，逻辑 p 仍用于 rope。默认 `store_page=nullptr` → sp=p。
- decode：`glmd::mla_dec(...,cells,...)` 读 `cells[i]`=物理行；默认 `gp.d_iota`。
- prefill：`walk_chunk`（glmd_batch.cu）已过 page_table（21e543b）。
- 现有 `gp.d_page_table` 是 **per-GPU 全局一份**，`ctx` 个 int，由 `MAYA_LING_CELLTEST=perm` PoC 填（poc_perm, B=256 块反转）。
- KDA = 35 层递归状态（state 2MiB/层 + conv 0.42MiB/层，共 85MiB），**不可逆**，必须每段各存。
- `SeqState`（ling_model.hpp:321）每会话独立 lat/k_pe/state 指针；`seq_bind` 切 live 指针。
- `.lingrp` self-contained 快照在 ling_restore.hpp + ling_model.cu:5900-6014。

## 2. 数据结构（契约）

### 2.1 段（Segment）——物理 KV 单元
```
SEG_TOK = 16384                       // 每段 token 数，与 checkpoint 步长一致
seg_bytes_per_layer = SEG_TOK * 672   // = 11,010,048 B ≈ 10.5 MiB（q8）
segment_pool: per-layer, per-GPU 的一段连续显存（或 host UVA），容量 = n_seg * seg_bytes_per_layer
```
- 段是共享/去重单位。段 id = 内容 hash（见 2.4）。
- 每个 MLA 层独立段池（因为每层 lat/k_pe 独立 buffer）。

### 2.2 段页表（per-layer, per-session）
```
page_table[logical] = seg_base_of(seg_idx) + (logical % SEG_TOK)
seg_idx = page_table_seg[logical / SEG_TOK]     // 段号数组，n_seg_max 个 int
```
- **与现有 d_page_table 同构**：现有 `poc_perm(logical)` 返回物理行号；新模式下返回 `seg_base[logical/SEG_TOK] + logical%SEG_TOK`。
- 只需把 `d_page_table` 的填充函数从 `poc_perm` 换成段映射；writer/reader 代码不用动（都吃同一个 int 数组）。
- **文件所有权**：ling_model.cu / ling_model.hpp（agent-core）。

### 2.3 新 env（全部 opt-in，默认 0）
```
MAYA_LING_PAGING=0|1           // 总开关；1=段化页表模式（替代 celltest perm）
MAYA_LING_KV_SEG_TOK=16384     // 唯一段大小变量（默认 16K）；旧 MAYA_LING_PAGING_SEG / MAYA_LING_RAM_SEG_TOK 已移除
MAYA_LING_PAGING_DIR=<path>    // 段池磁盘目录（空=不落盘，仅内存共享）
MAYA_LING_PAGING_SEGS=<n>      // 最大段数（决定段池容量；默认按 ctx/SEG_TOK）
```
- 与 `MAYA_LING_CELLTEST` 互斥：paging=1 时忽略 celltest。

### 2.4 持久化格式（内容寻址，去重）
```
<paging_dir>/segments/<hash16>.seg     // 段文件：7 层 lat+kpe（或每 GPU 的层分片），文件名=段内容 hash
<paging_dir>/ckpt/<rid16>.ckpt         // checkpoint 元数据：tokens, pics, rope_delta, kv_q8,
                                       //   KDA states/convs（85MiB）, seg_id_list[n_seg], n_kv
```
- 段文件写一次，多个 ckpt 引用同一 hash → 天然去重。
- KDA 不共享（85MiB/ckpt），存 ckpt 文件内。
- **文件所有权**：ling_restore.hpp + ling_model.cu 的 save/load 部分（agent-restore）。

## 3. 阶段划分与文件所有权

### 阶段 A：段页表机制（零磁盘，验证共享）—— agent-core
- 改 ling_model.cu/hpp：`MAYA_LING_PAGING=1` 时，`d_page_table` 由段映射填充（替代 poc_perm）。
- 分配段池（per-layer per-GPU），页表按段号索引。
- 验证：两会话共享前 64K 物理段 + 各自追加不同后缀，needle 正确。
- **文件**：仅 src/ling/ling_model.cu, src/ling/ling_model.hpp。

### 阶段 B：段级 CoW（固化/活动私有）—— agent-core（与 A 同一 agent 连续做）
- 段状态：FREE / ACTIVE(私有可写) / SEALED(只读可共享)。
- 写满 SEG_TOK 的段 SEALED，可被多会话页表引用；回退改写某段时复制整段到新 ACTIVE 段。
- 验证：回退到 64K 改写后缀，不影响另一会话；needle 正确。
- **文件**：同 A。

### 阶段 C：段化持久化（内容寻址）—— agent-restore
- 新格式 save/load：段文件（hash 寻址、去重）+ ckpt 元数据（KDA + 段号表）。
- 跨重启：重启后加载段池 + ckpt，前缀复用命中。
- 兼容：旧 .lingrp 双路径读取。
- **文件**：src/ling/ling_restore.hpp + ling_model.cu 的 save/load 函数（**与 agent-core 协调：ling_model.cu 的 save/load 段由 agent-restore 独占，其余段落归 agent-core**）。

### 阶段 D：serve 层 + Models 页暴露 —— agent-serve
- serve/models.py + tools/ling_fit.py：暴露 paging 设置（context/gpus 已有，新增 paging_dir/paging_segs）。
- ling_main.cu：serve 启动时把配置转为 env MAYA_LING_PAGING*。
- **文件**：serve/models.py, tools/ling_fit.py, src/ling/ling_main.cu。

### 阶段 E：端到端验证 + 提交 —— 主 agent（我）
- 统一编译（20G 护栏）、跑全部 needle 验证、性能对比、git commit、记忆融合。

## 4. 协作规则
1. **不要同时改 ling_model.cu**：阶段 A/B（agent-core）和阶段 C（agent-restore 的 save/load 部分）涉及同一文件。
   - 解决：agent-core 先做完 A+B 并提交，agent-restore 再基于新 HEAD 做 C。串行这一处。
2. 每个 agent 完成后写一份简短报告（改了哪些文件、验证了什么、已知问题）通过 communicate 回报。
3. 所有测试脚本放 tools/，文件名 `tools/paging_*.py`，不提交（/.gitignore 或保持 ?? 状态）。
4. 编译统一由主 agent 执行（避免并发 ninja 抢内存）；agent 只改源码 + 自测逻辑（可用语法检查）。

## 5. 接口细节（agent-core 必须遵守）
- 段映射函数签名（加在 ling_model.cu 匿名 namespace）：
  `static inline int paging_perm(int logical, const int* seg_base, int seg_tok)` 返回物理行号。
- `MAYA_LING_PAGING=1` 时：分配 `seg_base[n_seg_max]`（每段首物理行），`d_page_table[i]=paging_perm(i,seg_base,SEG_TOK)`。
- writer/reader 现状已吃 d_page_table，**不要改 kv_store_split / glmd_dec / walk_chunk 的调用逻辑**（21e543b 已验证）。
- 多会话：`seq_bind` 时除切 lat/k_pe 指针外，还要切该会话的页表指针（新增 SeqState::page_table 或 per-session d_page_table 数组）。

## 6. 验收标准
- [ ] 阶段 A：两会话共享 64K 前缀、不同后缀，needle 都命中；显存里前缀 KV 只有一份（日志/指标佐证）。
- [ ] 阶段 B：回退改写不影响其他会话。
- [ ] 阶段 C：跨重启加载段池 + ckpt，前缀复用命中；段文件去重（重复 hash 只存一份）。
- [ ] 阶段 D：Models 页能看到 paging 设置，配置往返正确。
- [ ] 全阶段：默认 MAYA_LING_PAGING=0 时行为与 fe0f23b 完全一致（回归测试）。
