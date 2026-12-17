# Hy4-Flash 引擎增强工程蓝图（移植 Ling 实测有效特性）

> 状态：设计草案（2026-12-09）。分支 `maya-hy4flash-alt` @ `78a5659`（v1.2.8）。
> 目标：把 we 在 `maya-ling-alt`（Ling-3.2-air）上**实测有效并部署**的特性，按 Hy4 架构重新落地。
> 口径：不记录测试数字（耗时/样本值/原始结果路径）；速度只写 `xxx token/s`；结论写定性（如"矩阵全过""净亏""ROI 低"），不写具体样本计数与百分比。
> 范围裁定：**Hy4 天生支持 1M 上下文，不做 YaRN**；KDA/absorbed/latent 等 Ling 专属内核不在范围内。

---

## 0. 为什么要写这份文档

Hy4（`src/hy4`）与 Ling（`src/ling`）是两套独立引擎、两种架构。上一轮盘点（见记忆 `Hy4-Flash-v1.2.8-基线测试-2026-12-09.md` 与 `Hy4-Flash-增强工程蓝图-2026-12-09.md`）列出若干候选差距。但"缺"不等于"该补"：有些是架构天然不同，有些在 Ling 上本身就是负结果/默认关。本文先把**该补的**圈定，再给每一项写出可执行的落点、依赖与验证标准，避免把 Ling 的实现直接照搬造成水土不服。

一条总原则贯穿全文：**索引与策略可搬，payload 与内核必须重写。** Ling 的 SQLite 前缀树、淘汰/GC、锁是引擎无关的；而 KDA、MLA latent 行布局、页表/CoW 是 Ling 的，Hy4 有自己的 latent 缓存、indexer top-k、Engram、KV streaming/spill。

盘点基于本文的六项候选 A–F（见 `memory/知识库/Hy4-Flash-增强工程蓝图-2026-12-09.md`），不是全量差距清单。

---

## 1. 先分清三件事：能补 / 不该补 / 已经有

### 1.1 该补（Ling 实测有效、Hy4 确无、架构上可落地）

| # | 特性 | Ling 侧证据（实测有效） | Hy4 现状 | 优先级 |
|---|---|---|---|---|
| A | 多会话并发（轮转 + 两阶段流水线） | 最多 8 路、生产 6 路 512K；token 级轮转，needle 零串扰 | `HY4_OFF.parallel=1`、`READY <ctx> stop` 无 `multi=`；单会话 | P0 |
| B | 跨会话 KV 前缀树缓存（内容寻址 + SQLite + GC） | per-(16K,MLA层) shard、XXH3、严格前缀建链、坏块沿 parent 向下使后代过期（祖先保留）；冷启动命中只 prefill 后缀 | 有整段 `MAYA_HY4_SLOT_KEEP`（默认关、RAM 4 槽、磁盘 16G、跨重启），`take()` 已做 LCP 匹配并可在 ring 窗口内中段续读；缺的是**块级内容寻址、并发会话共享、前缀树索引** | P0 |
| C | 图片编码 hash LRU + 图片前缀匹配 | `MAYA_LING_VISION_CACHE_MB`，矩阵全过、跨重启命中 | 需要读取图片区间时重跑视觉塔；有 `(start,hash)` 指纹与前缀钳制骨架，但无编码行缓存 | P1 |
| D | 4-bit KV（nvfp4 / rk4v4） | 写时 H256 旋转+读时反旋转；latent 行宽近半（整行含 k_pe 约 −38%）；I2 对 nvfp4 提升明确、rk4v4+paging 无收益 | `--kv` 仅 `auto/f16/q8`；Hy4 latent 是 K=V 联合，与 Ling MLA 架构相似（可行性待证），H256 方案可参考 | P1 |
| E | expanded-KV 量化 + 每会话显存额度 | nvfp4 综合最优，生产 nvfp4/cap6；`LING_KV_REUSE_GB` 按每 GPU 总额度分摊 | 无对应物；Hy4 的稀疏注意力（indexer 选 2048）与 Ling MLA 形态不同，收益需实测 | P2 |
| F | 公平切片（仅作为 A 的可选配套） | 只改排队公平、不提高总吞吐；生产设 0 | `can_pause=False`，搬到 Hy4 前需先让引擎支持 `PAUSE <rid>` 与带 rid 的 `DONE` | P2 |

### 1.2 不该补（Ling 上是负结果或默认关，或 Hy4 已更强）

- **YaRN**：用户明确裁定——Hy4 天生 1M，不需要。
- **KDA 段级持久化 v7 / KDA 半精度**：Hy4 架构无 KDA state。KDA 半精度在 1M 全量里 ROI 低，结论是暂不做。
- **absorbed / latent-space fused kernel**：三条路线全不敌基线，方向已归档；Hy4 有自己的 attention 后端（`HY4_ATTN_FLASH/TC/WMMA` 等）。
- **rk4v4-e8 / rk8v4**：e8 量化误差差于 Lloyd、且 Hy4/Ling latent 无独立 V plane，收益不存在。
- **冷热专家轮换 opt-in**：Ling 上无条件轮换是净亏；Hy4 已有 `HY4_HOT`（请求间按热度换专家），无需照搬。
- **per-slot CUDA graph**：Ling 实测单路有收益、多路近零（两阶段流水线已隐藏 CPU launch）；Hy4 单会话更无收益。
- **KV_ROTATE / HOT bank**：Ling 上 paging off 顺序读就快得多；生产未启用。
- **PF3 / I2 / MTP-catchup-kv**：Ling 专属内核（HyperLing 移植），Hy4 有自己的 prefill/decode 全链路与 DFly2 草拟（代码也支持 MTP，但当前 pack 无 MTP 块）；不是"缺"。
- **虚拟槽 + prefill 可抢占**：挂起未实现，prefill 计算不可压缩。

### 1.3 Hy4 反过来已有的（别重复造）

- Engram n-gram hash 表（63.4G，页级读）。
- KV streaming + spill 到磁盘（按 indexer 选中的块读；spill 临时文件打开即 unlink、进程结束即消失、无跨重启）——比 Ling 的整层 host offload 更省。
- `--drafting auto` 首次启动自适应测速选最快草拟器并按机器记忆。
- `--speed-calibration`：重测 CPU lane 的 4-bit 专家副本（warm 后）、路由/取数速率与草拟器选择；`HY4_FETCH` 首次启动短解码测取数路径。`HY4_HOT` 提供请求间专家热度画像。
- PP 两阶段 prefill 流水线（`HY4_PP`）。

---

## 2. 项目 A：多会话并发（P0）

### 2.1 目标

让 `--serve` 同时容纳 N 路会话（建议先 N=2 验证，再放开到 8），每路独立 decode 一步后统一提交；`READY` 宣告 `multi=N`，server 才能把多个请求同时发给引擎。

### 2.2 Hy4 现状与改造点

- 协议层（`src/hy4/hy4_main.cpp`）：
  - `READY <ctx> stop` → `READY <ctx> stop multi=N`（server `serve/server.py:1305` 解析 `multi=`，`:1304` 解析 `pause`）。
  - `GEN/DONE/PP/STAT/T` 全部加 `rid=` 前缀；**所有异常路径的 DONE 都必须带 rid**（Ling 的 `9bc5715` 教训：DONE 缺 rid 会伪装成"卡死"）。
  - `STOP`/`WRAP` 从全局改为 `STOP <rid>` / `PAUSE <rid>`；这是公平切片的前置。
  - server 侧放开 `HY4_OFF.parallel=1` 与 `HY4_NOT_YET`（`serve/models.py:103-104`），补 `--parallel`/会话数设置入口。
- 状态层（`src/hy4/hy4_model.hpp/.cu`）：
  - 把"一份 caches conversation（`state`/`held`/`dirty`）"变成 per-slot `SlotState`。Ling 的 `Model::seq_bind()`（`ling_model.cu:3183-3253`）逐层交换 `conv_state/state/state_tmp/lat/k_pe/page_table` + per-slot MTP 状态——Hy4 需要一份等价的 `hy4_seq_bind()`，交换的是 Hy4 自己的 latent 缓存、indexer pooled keys、ring 缓冲、Engram 命中、DFly2 草稿状态和图片签名。
  - 关键坑（Ling `seq_bind` 真 bug）：每层只分配一份共享 scratch `l.state_tmp`，必须让每个 slot 的 `SeqState.state_tmp[il]` 都指向它；漏掉会让第二路绑到空指针、写到地址 ~0。Hy4 任何 per-layer scratch 都要逐一核对。
- 调度层（新增 `hy4_multi.cpp` 或改 main 循环）：
  - 抄 Ling 的 round 骨架：收输入 → drain waiting → 逐 slot `step_issue()` → 一次 `step_finish()` 收同步。两阶段流水线能隐藏 CPU launch（Ling 实测有效）。
  - 注意口径：Ling 的"pipeline stays off"专指 MTP-multi 分支；普通多路 decode 是有 issue/finish 重叠的。Hy4 若做 DFly2/MTP 多路，需单独设计，不能假设继承这份收益。
  - 槽位满时请求入 FIFO；`finish_req` 复位 slot；`admit` 先释放旧 session 的资源。

### 2.3 验证标准

- N=2/4/8 各发不同 needle，答案零串扰；`DONE` 字段完整、rid 正确。
- 每路显存/延迟随路数变化符合预期；`INFO READY` 的 `multi=N` 被 server 正确识别。
- STOP/PAUSE 带 rid 能只影响目标请求。
- 回归：单路行为字节级不变（N=1 走原路径）。

---

## 3. 项目 B：跨会话 KV 前缀树缓存（P0）

### 3.1 目标

让两个**不同**会话共享公共前缀（如同一系统提示词、同一长文档）的 KV，冷启动命中后只 prefill 后缀；并提供容量淘汰、坏块自愈、跨重启复用。Hy4 的 `MAYA_HY4_SLOT_KEEP` 虽已对整段会话做 LCP 匹配、可在 ring 窗口内中段续读并跨重启载入，但它只以**整段会话为单位**、一次一份地换入换出，没有块级内容寻址、不能并发共享、没有索引/淘汰/GC——本项目的目标是补上这一层。

### 3.2 三层架构与可复用度

Ling 的 KV 栈分三层，移植时区别对待（这是本工程最重要的结论）：

1. **索引层——可整块复用，零改动**：`src/ling/ling_kv_index.hpp` 的 SQLite schema（`kv_ckpt/kv_seg/kv_kda/kv_ckpt_seg`）、`find_parent()` 严格 token 前缀建链（等长不建链）、`Db::touch()`（SQLite 内 `substr(tokens,1,n*4)` 比较，只向父链刷新）、`Db::evict()`（叶优先 LRU + `protect_rid`/`inflight_segs` + 零引用孤儿回收）、`expire_block()`（坏块连后代过期、祖先保留）、`gc(root, SegVerifyFn verify)`——`verify` 是天然 codec 回调边界。这些只依赖 token blob 布局，与 MLA/KDA 无关。`ling_kv_lock.hpp`（`.engine.lock` + flock + CLOEXEC）纯 OS 层，原样搬。
2. **存储层——结构可搬、字段要适配**：`ling_kv_store.hpp` 的 `content_segment_id()`（payload+布局+格式版本+模型/量化/引擎指纹的 128-bit XXH3）、`reserve_index_cap()`/`upsert_index()`、`load_catalog()`（只读 header/tokens/pics/refs）、`materialize()`（边读边校验）、`save()` 的 per-block 并行写。强绑点是 `RestoreExpect` 的 `n_kda_layers/kda_state_bytes/mla_lat_row_bytes`（`ling_restore.hpp:51-60`）和 16K KDA 边界硬前置。**改造**：抽象出 `SegmentCodec{identity, reserve_bytes, pack, unpack, verify}`，schema 中 `kv_kda` 泛化为 `kv_blob(kind)`；Hy4 的 codec 描述 latent 行、indexer pool、ring 行、图片签名。
3. **payload/执行层——必须重写**：`pack_segment_payload/unpack_segment_payload`、KDA 的 16K 块内容寻址、LPK2 格式、`PagingPrefixSnap`、`paging_export/import/release`、`paging_materialize_snapshot()`（`ling_model.cu:1549-1617`）——这些与 Ling 的 live 页表/CoW/引用计数同构，Hy4 没有对应物，按 Hy4 自己的缓存形态重写。

补充一个易错点：`ling_cache.hpp` 的 `PrefixTreeCache` 只是 Phase-0 占位（全仓仅测试引用、引擎未实例化）；运行期 LCP 有两套互不相同的机制——SQLite `kv_ckpt.parent` 只管磁盘层级（淘汰叶子、坏块/GC 后代传播、touch 祖先集），而 admit 的实际 LCP 是对内存快照队列逐 token `std::equal` 线性扫描（`ling_main.cu:2169-2200`/`:2975-3047`）。移植时要分别对待，不要误以为 `parent` 裁决命中。

### 3.3 Hy4 的落点与边界

- Hy4 已有三套"缓存"，新 `kv_store` 必须定位清楚，避免两套 cap 互相接管 payload：
  - `hy4_snap`（`--snap-every`，进程内 pinned-host restore point）；
  - `hy4_spill`（`--kv-spill`，临时文件打开即 unlink、进程结束即消失、无跨重启）；
  - `MAYA_HY4_SLOT_*`（整段会话 `.bin/.meta` LRU，RAM 4 槽 + 磁盘 16G）。
- 新的内容寻址 store 应作为**唯一跨重启/跨会话的冷层**：命中后把前缀物化进 Hy4 的 live 缓存（复用 `slot_load` 的加载路径但需要块级 import，而非整段替换）。
- 证据：真正的跨会话 LCP 在 glm-dsa 的 `glm_prompt_cache.hpp`（`MAYA_GLM_PROMPT_CACHE_DIR`，默认关），Hy4 完全没接——但那套是"整份状态按 token 哈希"，不是块级共享，可借鉴其 `pcache_identity()` 指纹思路，不必照搬。
- 图片：store 的 checkpoint 元数据必须带 `(start, FNV-1a hash)` 图片签名（Hy4 已有 `Pic.hash`），且前缀匹配时钳制到不匹配图片的 start——与 `MAYA_HY4_SLOT_KEEP` 现有逻辑一致。

### 3.4 验证标准

- 两个不同会话共享严格 token 前缀：第二个命中，只 prefill 后缀，答案与全量一致。
- 跨重启命中；`index.db` 缺失即全部过期（不 rebuild）；坏段沿 parent 向下使其后代过期、祖先与无关链保留。
- cap 淘汰只由 SQLite 裁决，`reserve` 覆盖本次引用全部 hash，无 stale refs / missing-block。
- 冷刷顺序照搬 Ling：先 spill payload → 登记 `kv_seg` → `save_checkpoint_refs` 只写元数据 → 失败 `rollback_new_segs()` → 成功才 drop RAM。
- 注意 `ling_kv_store.hpp:1-6` 的"one packed payload per segment"注释已漂移（v3 起是 per-(block,layer) shard），别按注释实现。

---

## 4. 项目 C：图片编码 hash LRU（P1）

- 目标：同一张图片在多轮/多会话/跨重启复用编码行，避免每次重算视觉塔。
- Hy4 现状：`hy4_main.cpp:493-587` 在需要读取图片所在区间时（`q.start + n > from`）从 GENI 读像素并 `encode_image()`，图片整体落在 `from` 之前的不再跑视觉塔；`Pic.hash` = FNV-1a(width,height+RGB)，随 slot 的 `Held{start,hash}` 持久化；图片不一致会把复用点钳制到图片的 start——**匹配的骨架已有，缺的只是编码行缓存**。
- 落点：把 Ling 的 `MAYA_LING_VISION_CACHE_MB`（hash→rows LRU）搬到 Hy4，键用现有 `Pic.hash`；在 `picture_rows()` 里命中即跳过视觉塔；缓存淘汰与显存/主机预算对齐（Hy4 视觉塔权重常驻 host 是页缓存行为，不是编码缓存，别混淆）。
- 验证：同图二次请求零视觉塔耗时、答案一致；异图/移位图不误命中（复用现有指纹钳制）。

---

## 5. 项目 D：4-bit KV（P1）

- 目标：给 `--kv` 增加 `nvfp4`（先做）/ `rk4v4`（备选），降 latent 缓存容量——对 Hy4 的长上下文与 spill 尤其有价值（spill 文件按 `kv_rb()` 行宽寻址，行宽减半直接省磁盘带宽）。
- 可行性依据（待证）：Hy4 的 indexed 层 latent 是 normed `kv_cmpr` + rotated `k_pe`（`hy4_model.hpp:4-6`、`hy4_pack.hpp:52` 的 `kv_lora 512`），从命名与几何看与 Ling MLA 的 K=V 联合 latent 架构相似，但源码无一手注释明写；Ling 的"写时 H256 旋转、读时反旋转、Q/输出/权重/attention/MTP 不动"方案可参考，迁移可行性需实测确认。
- 落点：`src/hy4/hy4_kernels.cu` + `hy4_model.cu` 的 latent 读写路径 + `hy4_plan.hpp` 的 `--kv auto` 规划 + spill 行宽 `kv_rb()`（`Impl` 成员，定义在 `hy4_model.cu:1459`，spill 偏移用于 `:1497-1498`）。指纹进 `slot_identity` 与潜在的新 store 指纹，防止不同 kv 格式的 slot/store 混用。
- 注意：`k_pe`（旋转位置编码）不压缩，行宽节省是"latent 减半、k_pe 仍在"，收益口径不要套 Ling 的整行数字。
- 不做：e8/rk8v4（无独立 V plane，纯亏）。
- 验证：needle 命中正确；同配置 `f16/q8/nvfp4` 的 decode 与容量对比；spill 文件行宽与吞吐。

---

## 6. 项目 E/F：expanded-KV 与公平切片（P2，视 A 完成情况）

- E：Hy4 稀疏注意力下 expanded-KV 的收益未经实测，先做只读评估，再决定是否移植；不要直接套 Ling 的 cap6 数字。
- F：公平切片是 A 的配套。前置条件是项目 A 已让 `DONE` 带 rid、`PAUSE <rid>` 可用、`READY` 宣告 pause；切片的 server 逻辑 `serve/server.py`（`fair_slice_seconds`/`_sliced`/`Engine.pause`）本身引擎无关，可搬。预期只改善排队公平、不提高吞吐。

---

## 7. 通用避坑清单（移植时逐条对照）

1. **内容寻址必须与索引淘汰同源**：容量只由 SQLite 裁决，按 mtime 删文件会制造 stale refs 与 missing-block 冷刷失败；`reserve` 保护本次引用的全部 hash。（`HyperLing移植-经验与状态融合` §19）
2. **前缀测试必须用严格 token 前缀**：改末尾 marker 会在模板边界分叉，测不出真实复用；等长不建链。（同上 §20；`KV前缀树补测方案`）
3. **可选参数顺序会静默错类型**：语义强的 bool 放前或去掉默认值（Ling `11190bc` 教训）。Hy4 新增 codec/format 参数时同样小心。
4. **格式指纹与原子覆盖**：新格式固定头加版本+XXH3 校验、覆盖写 tmp 再原子 rename、指纹混模型/格式版本；段头 checksum 一直是 XXH3（别记成 FNV 而误清缓存）。（`KDA段级持久化-v7` §2/§7、`HyperLing移植-经验与状态融合` §20、`MEMORY.md` 当前哈希口径）
5. **smem 超限是静默降级**：sm_120 opt-in 上限 101,376B；新增静态 `__shared__` 必须打实际 tile，否则 decode 静默降档。（Ling `98a16e7`）
6. **异常路径 DONE 必须带 rid**：否则伪装成 `cudaStreamSynchronize` 卡死（Ling `9bc5715`）。
7. **pair-wise 复用测试要覆盖图片位置与 ring 窗口**：Hy4 slot 命中要求 ring 行覆盖读入位置之前的窗口（`hy4_main.cpp` 有硬编码 `back=511`，但 `resumable()` 实际用 `max(n_swa, ix_kpool)-1`，`hy4_model.cu:10966`——换模型/gate 时要统一这两个口径）；图片不一致会把复用点钳制到图片 start（`hy4_main.cpp:1058-1065`/`:1229-1236`）。新增块级 import 必须沿用这些判据。
8. **不要动 pack 与生产**：pack 是硬链接资产；测试用 `project-maya-run/hy4flash-pack` 独立 pack，不动 `/mnt/data_ssd/LLM/models/...` 原件。

---

## 8. 建议的执行顺序与门槛

1. **A（多会话）先行**：它是 B/C/F 的前置（rid 协议、slot 化状态、调度循环）。先做 N=2，稳了再放大。
2. **B（前缀树 store）第二步**：索引层原样搬、codec 抽象后复用存储层、payload 层重写；与现有 `hy4_snap`/`hy4_spill`/`SLOT_KEEP` 的 cap 边界写清楚。
3. **C（图片 LRU）**：小改动，可在 A 之后任何时候插入。
4. **D（4-bit KV）**：与 A/B 正交，但会碰 kv 指纹与 spill 行宽，建议在 B 稳定后做，避免两次改 store 指纹。
5. **E/F 视实测**：先评估再决定。

每个项目单独开备份分支、单独编译验证、单独子 agent 只读复审（Ling 的经验：文档改动统一交给子 agent 做一致性复审；commit 整理前先建备份分支）。

---

## 9. 术语与指针

- Hy4 代码：`src/hy4/`（主循环 `hy4_main.cpp`、模型 `hy4_model.cu/.hpp`、规划 `hy4_plan.hpp`、slot `slot_save:11017-11143` / `slot_load:11145-11323`、spill `hy4_spill.hpp` + `kv_rb()` 在 `hy4_model.cu:1459`、snap `hy4_snap.hpp`、ring `hy4_ring.hpp`、视觉 `hy4_vision.cu`）。
- Ling 可复用资产（`git show maya-ling-alt:<path>`）：`src/ling/ling_kv_index.hpp`(索引)、`ling_kv_lock.hpp`(锁)、`ling_kv_store.hpp`(存储，需抽 codec)、`ling_cache.hpp`(词汇表)、`ling_main.cu`(multi_serve_loop / 冷刷)、`ling_model.cu`(seq_bind / paging export-import / materialize)。
- 记忆总档：`memory/知识库/HyperLing移植-经验与状态融合-2026-12-04.md`、`KV统一存储-Phase1实现记录.md`、`KV前缀树补测方案-2026-12-08.md`、`KDA段级持久化-v7-2026-12-07.md`、`NVFP4-rk4v4-KV量化接入总记录.md`、`Ling-视觉KV缓存与图片前缀匹配研究起点.md`、`Hy4-Flash-v1.2.8-基线测试-2026-12-09.md`。
- 本机事实：当前 7204 已停、双卡空闲；可用 pack 在 `project-maya-run/hy4flash-pack`；编译见该目录 `build-hy4flash`。
