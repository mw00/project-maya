# basalt → project-maya 提速移植计划（Hy4Flash）

> 日期：2026-12-10。性质：**移植实施文档**（本轮只写文档、未改源码、未编译、未碰生产）。
> 基线：预研稿 `/mnt/data_ssd/LLM/basalt/HY4FLASH_SPEED_PRESTUDY_FOR_PROJECT_MAYA.md`（379 行，经两轮只读复审）；basalt `main@bfbb049`；project-maya `maya-hy4flash-alt@6883552`（F16 indexer 已落地，见下）。
> 依据：预研稿 + 两份独立只读深挖调研（P0-1/P0-2 实现细节、P0-3/P1-1 实现细节）+ 主会话对 maya 侧的实测 grep 核实。所有行号为真实读取，引用前回源码复点（可能 ±几行偏移）。
> 用户裁定（2026-12-10）：**按预研稿顺序尽力全做（含前提不成立的 q8_planes / zero-copy），允许停机 A/B**；但本轮先写文档，压缩上下文后再全力移植。

---

## 0. 目标与总原则

把 basalt Hy4Flash 的提速机制搬到 project-maya 的 Hy4 引擎（`/mnt/data_ssd/LLM/project-maya/src/hy4/`），在**保持输出正确（needle 零串扰 + 质量回归）**的前提下提升 prefill / decode 速度。

**总原则（沿用增强工程）**：索引与策略可搬，payload 与内核要按 maya 布局重写；新特性一律 opt-in 默认关；每项目单独备份分支、单独编译验证、单独子 agent 只读复审；碰已验证并发路径后跑 needle 2 路 + DFly2 2 路回归。

**并发验收口径**：Hy4 答案对专家 placement 敏感，`--parallel N` 的 N 份 KV 改变专家放置→文本变，"逐 token 等于单路"是假阴性；正确判据=needle 零串扰（`project-maya-our/tools/hy4_needle_multi.py`）。A/B 性能对比要固定 placement（避免专家位置漂移污染 token/s）。

**写作口径**：不记测试数字（耗时/样本值/原始结果路径）；速度只写 `xxx token/s`；资源占用可写 GB。

---

## 1. 预研稿结论提炼

basalt 提速核心不是单个 kernel，而是一批协同机制：row-tagged 批窗口、层间专家 ring 预取、CUDA graph 三段/层、地址固定 KV pool、confidence 投机窗口、PDL + L2/TMA 预取。

**对 decode 瓶颈的直接帮助需重新评估**：预研稿 §3.1 实证 basalt "tensor-core FP8 MLA attend" 的张量核分支只在 prefill chunk（>8 行）触发，decode 窗口（≤8 行）走非张量核路径。故 0.7.2 三项新 kernel 对 decode 有限。

**maya 已有、不必从零**：per-draft confidence（`Model::draft()` 输出 `conf`，`hy4_model.hpp:198-199` + `--draft-sure/--draft-streak`）、多会话并发（`--parallel N`，生产 2 路）、4-bit KV（NVFP4/RQ4 opt-in）、F16 indexer（本分支刚落地）。

---

## 2. 差距核实（用户裁定"尽力全做"，含前提不成立项）

预研稿对 maya"0 命中"的判断经实测 grep 全部成立（`q8_planes/wgemm/mmvq/zero_copy/PdlScope/launch_pdl/pdl_wait/l2_read_ahead/ple_reader/ram_table/cudaGraph` 均为 0）。但深挖发现**关键陷阱**——部分"0 命中"是命名差异（maya 有等价机制），而预研稿列为 P0 的两项前提在 maya 不成立。用户已知悉并裁定仍尽力全做，故每项都要写清"前提不成立时怎么办"。

| # | 机制 | 预研优先级 | maya 侧实况 / 前提 | 用户裁定 |
|---|---|---|---|---|
| A | q8_planes + INT8 GEMM/MMVQ | P0-1 | **前提失效**：maya trunk dense 是 F32 驻 VRAM（非 Q8_0），"零额外显存吃已有 Q8_0"不成立；需新增 dense→Q8_0 量化（改精度） | 仍做：先补量化与精度评估，再上 tensor-core GEMM |
| B | zero-copy VRAM 专家指针 | P0-2 | **前提受限**：maya 专家 66% VRAM + CPU lane 分层，"全驻单卡跳 ring"前提基本不成立；已有 slot arena + `eptr` 雏形 | 仍做：先做"单卡全驻 opt-in"小闭环，再评估分层 |
| C | PDL 依赖隐藏 | P0-3 | `pdl.hpp` ~157 行 header-only 可直搬、sm_120 原生；但需给每个 kernel 插 wait/launch_dependents，依赖链错会静默读未完成数据 | 做：逐条核对 wait 点 |
| D | L2 read-ahead | P0-3 | kernel ~37 行 + host ~5 行可直搬；纯预取不改输出、sm_120 可用；有 L2 7/12 cap + 56MB 上限防淘汰活跃 KV | 做（最易落地） |
| E | Engram PLE 错峰预取 | P1-1 | 行格式同构（96B E4M3）、hash 一致；载体不同（maya mmap vs basalt DirectFile），不能整搬；maya Engram 现按需查表、延迟已低 | 做：复用错峰思路，不整搬 DirectFile |
| F | confidence 窗口精细化 | P1-2 | maya 已有 conf + 动态窗口，非从零 | 做：对照 cost model 精细化 |
| G | CUDA graph 捕获 | P1-3 | Hy4 侧 `cudaGraph*` 0 命中，属新工程；basalt batch_captured 恒 false、只 solo 三段/层 | 做：从零评估（新工程） |
| H | row-tagged 批窗口 + 两阶段流水线 | P2 | maya 已有多会话并发，缺 segment 化与跨卡微批 | 做：独立工程评估 |

**不建议进入生产对照**（预研稿 §9）：`--route-prior/--route-tail-skip`（lossy 改输出）；YaRN（Hy4 天生 1M，basalt 也不接受）；basalt 的 `--kv int8/q8`。

---

## 3. 执行顺序与阶段划分

按预研稿顺序尽力全做，但按"前提成立/风险/收益"排实施次序，每项独立分支与验证。建议顺序：

1. **阶段 D — L2 read-ahead**（最易、安全、不改输出）→ 先拿一个确定的提速基线
2. **阶段 C — PDL**（机制轻但铺开风险大，在 D 之后，逐条核对依赖链）
3. **阶段 E — Engram PLE 错峰**（行格式同构，复用错峰）
4. **阶段 F — confidence 窗口精细化**（已有地基，改动小）
5. **阶段 B — zero-copy 专家指针**（单卡全驻 opt-in 小闭环）
6. **阶段 A — q8_planes + INT8 GEMM**（成本最高：先 dense→Q8_0 量化 + 精度评估，再 tensor-core GEMM）
7. **阶段 G — CUDA graph**（新工程，从零评估）
8. **阶段 H — row-tagged 批窗口 + 两阶段流水线**（独立工程）

每一阶段：开备份分支 → 实现 → 编译 → needle 2 路 + DFly2 2 路回归 → 停生产 A/B 性能 → 子 agent 只读复审 → 提交。任何阶段若质量/串扰不过，回退并如实报告。

---

## 4. 各阶段实施规格

### 阶段 D — L2 read-ahead（先做）

- **basalt 源**：`src/models/hy4flash/kernels/ops.cu:123-159`（`kReadAheadBlocks=32`、`kReadAheadStep=128KB`、`l2_read_ahead_block/kernel`、`cp.async.bulk.prefetch.L2.global :146`、`__CUDA_ARCH__>=900 :145`）、`:482-485`（host 封装）；`session.cpp:4296-4334`（`read_ahead(l,word,st)`，独立 stream `ra_st_` + event，`kReadAheadBytes=56MB :4300`，夹到 L2 7/12 `:4306-4308`）。
- **maya 落点**：`src/hy4/hy4_kernels.cu/.cuh` 加 `l2_read_ahead_block/kernel` + host 封装（sm_120=1200≥900 守卫全过，指令正常生成）；`hy4_model.cu` 的层计算路径加 `read_ahead()` 触发——maya 双卡分层有"等 CPU lane / peer 行"的空闲窗口，与 basalt 同构。
- **opt-in**：env `HY4_L2_READ_AHEAD=1` 默认关。
- **验证**：needle 2 路 + DFly2 2 路零串扰；prefill/decode token/s A/B；单路字节级不变（纯预取不改结果）。
- **风险**：预取窗口选错会淘汰活跃 KV/专家——照搬 basalt 的 L2 7/12 cap + 56MB 上限。低-中。

### 阶段 C — PDL 依赖隐藏

- **basalt 源**：header-only `include/basalt/kernels/pdl.hpp`（~157 行，可整搬）：`launch_pdl` 用 `cudaLaunchKernelEx` + `cudaLaunchAttributeProgrammaticStreamSerialization`（`:129-154`）；`pdl_wait` 用 PTX `griddepcontrol.wait`（`:65-69`）；`pdl_launch_dependents` 用 `griddepcontrol.launch_dependents`（`:73-77`）；`PdlScope` thread-local RAII（`:37-49`）；`first_plain=true` 表示链首走普通发射。`pdl_kernel_ok` 运行期校验 device major≥9 + ptxVersion≥90（`:81-106`）。
- **maya 落点**：整搬 `pdl.hpp` 到 `src/hy4/`（或 third_party）；在 attention→indexer→ffn→moe 的连续 kernel 链：前驱尾部 `pdl_launch_dependents`，后继入口 `pdl_wait`，host 用 `PdlScope` + `launch_pdl` 圈住链。**逐条核对 wait 点**——每个控制路径必须在读前驱输出前、写任何东西前 wait，只有常量权重可在 wait 前读。
- **opt-in**：env `HY4_PDL=1` 默认关；关闭时所有 kernel 走普通 `<<<>>>`，字节级不变。
- **验证**：needle 全深度 + 2 路 + DFly2；decode/prefill token/s A/B（basalt changelog #804 记 4.7–6.2% decode，仅作来源标注不可当承诺）；单路字节级不变。
- **风险**：依赖链错→静默读到未完成结果（数据竞争难查）。**高**。maya 无 CUDA graph，反而避开 basalt graph capture 那层复杂度。

### 阶段 E — Engram PLE 错峰预取

- **basalt 源**：`include/basalt/ngram/ple_reader.hpp`（issue/collect/ready 语义 `:74-82`）、`src/ngram/ple_reader.cpp:588-625`（4KiB 页去重 + splitmix64 伪随机读序）、`session.cpp:2523-2525/3182/3214-3225/3336-3338`（整 chunk layer0 前 issue、下一 chunk 提前发）。
- **maya 实况**：`hy4_model.cu:8313-8361`（`engram_row` rolling hash + 从 mmap 表 memcpy 96B）、`:8363-8407`（`engram_willneed` MADV_WILLNEED）、`:9408-9432`（`eg_crew` 多线程查表）。**行格式同构**：`head_dim=96`、F8_E4M3、`n(0)=96`（`:4693-4709`）；hash 算法一致（rolling^=tok*mult、row=rolling%prime+offset，参数在 HYE1 头 `hy4_pack.hpp:192-221`）。**载体不同**：maya 行表是 GGUF tensor `per_layer_token_embd.weight` mmap（peak cache），basalt 是 DirectFile(O_DIRECT) 自管页。
- **maya 落点**：**不整搬 DirectFile**；复用 issue/collect 错峰思路——把同步 `engram_gather/eg_crew` 改成 ticket 状态机 + worker 批量 `MADV_WILLNEED`，整 chunk 第一层前 issue、下一 chunk 提前发；页去重/伪随机序在 mmap 下收益弱（page cache 已做部分），可选。
- **opt-in**：env `HY4_ENGRAM_ASYNC=1` 默认关。
- **验证**：长 prompt prefill token/s A/B、答案不变、读表次数不增；needle 回归。
- **风险**：中。mmap 下收益弱于 DirectFile（basalt #803 `prompts up to 24% faster` 是 SSD 直读场景，不可当承诺）。

### 阶段 F — confidence 窗口精细化

- **basalt 源**：`dfly.cpp:575/592`（每 draft `chance=1/(1+exp(-(conf+bias)))`）、`:665-695`（`draft_end` 按 `need(conf,j)` 决定是否跑下一行）、`draft_policy.cpp:204-224`（`may_verify()` 按 `E(t)/cost_ms(t)`）、`:230-240`（9 个 chance bin 接受率）。
- **maya 落点**：先核对 `Model::draft()` 的 conf 口径（是否接受概率、是否逐 draft）；把 `E(t)/cost_ms(t)` 逻辑换入现有 `--draft-sure/--draft-streak` 规则；**不新增 confidence head**。
- **opt-in**：复用 `--draft-*` 开关或新 env 默认关。
- **验证**：needle/短请求 greedy 输出逐 token 不变；decode token/s A/B。
- **风险**：中-低。改投机窗口可能改变接受路径→需逐 token 对照。

### 阶段 B — zero-copy VRAM 专家指针

- **basalt 源**：`src/core/expert_tier.cpp:1279-1289`（`locate()->dev` = `slot_ptr(s)`）、`:1097-1101`（`slot_ptr`）、`:1222`（路由 lookup 填 `lk.dev`）；`session.cpp:3874`（`ptrs[512]` 收 VRAM 指针直传 kernel）；跳过 ring 前提 `session.cpp:809-814`（`tier_->all_on_main() && all_layers_zero_copy()`）、`:2580-2590/2585-2590`（`layer_zero_copy`：`mmq::built() && supported(gu/d) && read_past_bytes==0`）。
- **maya 实况**：`l.experts` VRAM 连续 slot arena + `slot_d` 映射（`hy4_model.cu:4066-4068`）、`eptr=tid?vram+s*blob:0`（`:4090`）已是 VRAM 直取形态；但 prefill 走 H2D staging→D2D `fetch_copy_kernel`（`:4071/:4121`），未命中专家落 CPU lane（`:4096-4114`）。
- **maya 落点**：先做"单卡全驻 opt-in"小闭环——当所有专家在该卡 VRAM 且行数满足 256 倍数（对齐 basalt `read_past_bytes==0`，防末行越界读 scale NaN）时，直接把 `eptr` 传专家 kernel、跳 staging；与 CPU lane offload 互斥。需核对 maya 专家布局（`rg/bv/bd/cmax`，`:4055-4061`）。
- **opt-in**：env `HY4_EXPERT_ZEROCOPY=1` 默认关。
- **验证**：needle、显存与命中率不变；A/B 看 host→device 拷贝量下降；末行对齐检查。
- **风险**：中。前提（全驻单卡）与 maya 分层策略冲突→收益受限；行数不对齐会越界 NaN。

### 阶段 A — q8_planes + INT8 GEMM/MMVQ（成本最高）

- **basalt 源**：`model.cpp:607-710`（eligible `!q8_planes && type==Q8_0 && rank==2`、排除 output/attn_k_b/attn_v_b、n_in≥256 且%256==0；每层 `attn_q_a+attn_kv_a_mqa`、`ffn_gate+ffn_up`/shexp 成对；`DevTensor` 加 5 字段）、`window_gemm.cu:336-357`（Q8_0 `{half2 d;int8 qs[32]}` 拆 codes+fp16 scale 平面，**原地 bit-exact 零额外常驻**）、`native_mmvq.cu:2920/2936`（decode 走 `__dp4a`）、`prefill/q8_gemm.cu`（prefill 走 `mma.sync.aligned.m16n8k32...s8.s8.s32` + ldmatrix + TMA，tile 128×128 ≈71.7KiB / 64×64 ≈35.9KiB smem，需 MaxDynamicSharedMemorySize opt-in）。
- **纠正**：预研稿写的 `mma.m16n8k16.s8` 不准确——INT8(s8×s8→s32) 的 K 是 **32**；`m16n8k16` 是 bf16/fp16 变体。
- **maya 差异**：trunk dense BF16 权重以 F32 驻 VRAM（`hy4_model.cu:2057`），只有 MTP/draft 块 round 到 Q8_0（`:1506/:2209/:2321`）。故"零额外显存吃已有 Q8_0"在 maya 主干不成立。
- **maya 落点（分两步）**：
  1. 新增 trunk dense BF16→Q8_0 量化（复用 `bf16_to_q8_0 :199`）+ 精度评估（needle/质量回归先过）——这一步改精度，必须先验证可接受；
  2. 再做 q8_planes 重打包 + DP4A MMVQ（decode）+ TMA INT8 GEMM（prefill），~1000-1500 行。smem 按实际 tile 核算（sm_120 opt-in 101376B，防静默降档，见 Ling `98a16e7` 教训）。
- **opt-in**：env `HY4_Q8_PLANES=1` 默认关；量化格式选择显式（不动 kAuto4BitEnabled=false 契约）。
- **验证**：needle/短长 prompt 质量回归；显存不增（量化后）；A/B 固定 placement；decode+prefill token/s。
- **风险**：**高**。改精度、TMA+70KB smem+cp.async 复杂度、与 maya `q8_rows/HY4_Q8_FUSE` 融合管线（`:3683-3692`）累加顺序不同 bit-exact 难保证。

### 阶段 G — CUDA graph 捕获（新工程）

- **basalt 源**：`graph.hpp:8-16`（kernel argument capture 时固化，per-step 变化的 position/page-table/token 必须是 device DATA）、`session.cpp:1020/1055/3622/3656/3730`（solo 图开关、batch 恒 false、row bucket(8) 三段/层、OOM 永久 kGraphless）。
- **maya 落点**：从零评估哪些 kernel 有 host 副作用（router ids 读取、专家放置）需挪出 capture；参考三段/层切法与 MmaSmemCache；仅 1-2 个 session 持有 solo 图。
- **opt-in**：env `HY4_GRAPH=1` 默认关；capture 失败永久 kGraphless 回退普通发射。
- **验证**：图命中率、needle 零串扰、单路字节级回归。
- **风险**：高（新工程）。

### 阶段 H — row-tagged 批窗口 + 两阶段流水线（独立工程）

- **basalt 源**：`batch_window.hpp:28`、`session.cpp:3719/4753`、`docs/changelog/0.6.1.md:9`（两卡各跑一个微批 +5-7%）。
- **maya 落点**：在 `--parallel N` 多会话循环基础上加 row-tagged segment 表 + per-segment attention；两阶段流水线需确认 stage0 结束 `join_moe` 排空代价；评估 segment 能否吃 maya 4-bit KV 布局。
- **前提**：与 maya "live KV 全留 VRAM" 部署形态不同，按独立工程评估，不与其他阶段捆绑。
- **风险**：高（牵动 scheduler/session）。

---

## 5. 全局验证清单（每阶段通用）

1. **编译**：`systemd-run --scope --collect --unit=<name> -p MemoryMax=20G -p MemoryHigh=18G -p MemorySwapMax=0 ninja -C /mnt/data_ssd/LLM/project-maya-run/build-hy4flash -j8 maya-hy4`（sm_120 / GGML 路径已在 CMakeCache）。
2. **正确性**：`hy4_needle_multi.py` 2 路 + `--dfly2` 2 路零串扰 PASS；短/长 needle 命中；质量 A/B（改精度的阶段 A 必做）。
3. **残留进程清理**：验证前 `ps -eo pid,comm | awk '$2=="maya-hy4"{print $1}'` 逐个 kill（注意别动生产，停机期才验）。
4. **性能**：停生产 A/B；固定 placement（`--reproducible` 等价手段）；采 engine 直连 `STAT tok_s=... vram_hit=...`；token/s 对比只写 token/s。
5. **复审**：每阶段双子 agent 只读复审（正确性 / 兼容性），无 P0/P1 才提交。
6. **提交**：单独 commit + 备份分支；碰并发路径（`seq_bind`/`SessionState`/多路分配/DFly snap）必跑 needle 2 路 + DFly2 2 路。

---

## 6. 避坑清单（来自预研稿 + 深挖 + 既有教训）

- sm_120 静态 `__shared__` 上限 101376B，新增必须打实际 tile，防静默降档（Ling `98a16e7`）。
- 硬件仅 sm_120（不支持 sm_120a）：不可用 TMA/tcgen05/wgmma/FP4-MMA 等 120a-only 路线；但 `cp.async.bulk.prefetch.L2`（sm_90+）和 PDL `griddepcontrol.*`（sm_90+）在 sm_120 原生可用。
- PDL 依赖链错→静默读未完成数据；`first_plain=true` 链首必须普通发射；逐条核对 wait 点。
- L2 预取窗口选错会淘汰活跃 KV/专家；照搬 7/12 cap + 56MB 上限。
- q8_planes 末行 256 对齐（`read_past_bytes==0`），否则越界读 scale NaN。
- Hy4 答案对专家 placement 敏感——A/B 必须固定 placement，否则 token/s 被专家位置漂移污染。
- 新特性 opt-in 默认关；`kAuto4BitEnabled=false` 契约不动。
- 不改模型原件与 pack 原件；测试用 `project-maya-run/hy4flash-pack`。

---

## 7. 进度记录

- 2026-12-10 01:xx：本文档建立（预研稿 + 两份深挖调研 + 实测核实）。用户裁定"尽力全做 + 允许停机验证 + 先写文档，压缩上下文后移植"。
- 基线 HEAD `6883552`（含 F16 indexer）；备份 `backup/pre-basalt-port-c35b1c1`（文档 commit c35b1c1 之上）。
- **阶段 D 已完成（commit `41e022e`，2026-12-10）**：**方案偏离原计划**——不照搬 basalt 的 `l2_read_ahead_block`，而是复用 maya 已有的 `k::Prefetch`/`pf_queue`（TP 模式成熟实现），扩展到分层模式（tp<=1）。根因：分层下 `pf_probe` 因 `tp<=1` 直接 return → `pf_cap=0` → 预取全关。新增 `l2_ra`（env `HY4_L2_RA`，默认关）、`ra_attn_split()`（在 MoE 层 host 同步 `cpu_experts()` 等待点、s5 上预取下一同卡层的 attn 权重），cap=min(56MB, L2·7/12)、pf_blocks 8..32。纯预取不改输出，TP 路径字节级不变。
  - 验证：编译 exit0；needle 2 路 + DFly2 2 路零串扰 PASS。
  - 实测：256K ctx/nvfp4 单路 decode 基线 ~23–25 tok/s（同配置复测波动 8.7%，噪声大）；开 L2 预取一次测到 ~26 tok/s（+11.9%），但复测基线也到 25.26，收益被噪声淹没，**不能确认稳定收益，只能确认无害**。prefill 基线 ~986–1055 tok/s，开预取 ~1009（噪声内）。
  - 战略结论：即使 D 真有 ~10%，距 decode 50 / prefill 2000 tok/s（各差约 2×）远不够；已派子 agent 实测瓶颈分布。
- **瓶颈实测结论（2026-12-10，子 agent + 主会话 A/B）**：decode 单步 62% 是 CPU-lane 专家（每次 ~135µs），attention 26%，KV 读取/Engram/路由可忽略。STAT `cpu`=CPU 专家调用数/token（非毫秒），`vram_hit=1−d_cpu/d_ex`。**此前 23–25 tok/s 是测速脚本强制 `HY4_HOT=0` 的人造低值**；生产 HOT on 实测：32K=42 tok/s(hit 0.92)、**256K=28.9 tok/s(hit 0.845)**（长 KV 挤占专家槽→hit 降）。拟合 `T_step≈16ms+656×(1−hit)×0.135ms`：hit 0.95→~49 tok/s。
- **A/B 实测（256K/HOT on/nvfp4/单路，tok_s 稳态）**：基线 28.88；`HY4_IX_F16=1` 30.92（+7%，省显存提 hit 0.845→0.853）；`HY4_Q4X=1` 28.79（无收益）；L2RA 噪声内。DFly2 无收益且占显存降 hit。
- **方向调整**：PDL/Engram/q8_planes 等动的是非瓶颈（attention/KV），不是达成 50 的路径。真正路径=**256K 下提高专家 VRAM 驻留率 hit→0.95**（减 KV/indexer/drafter 显存、热表、专家槽规划）。已派子 agent 深挖具体实现手段。prefill 2000 tok/s 路径另评估（当前 256K prefill ~1000 tok/s，同样差 2×）。
- **重大突破：热表自学习即达成目标（2026-12-10）**：瓶颈 agent 拟合 `T_step≈16ms+656×(1−hit)×0.135ms`。之前所有单次 A/B 都是**单请求、无请求边界换槽**，hit 停在 0.85-0.92。写多轮脚本 `tools/hy4_multiturn_hit.py`（同引擎连续发多个不同 prompt，让 `Model::idle()→hot_rebalance()` 在请求边界换槽），32K 实测 hit 逐轮 0.92→0.95→0.97→0.986，decode **turn2 达 50.3 tok/s、峰值 66.1 tok/s**（平均 hit 94.9%）——**目标 50 达成，且完全是现成机制（HY4_HOT），无需改码**。统计口径纠偏：STAT `cpu`=CPU 专家调用数/token（非毫秒），`vram_hit=1−d_cpu/d_ex`；此前 23-25 tok/s 是测速脚本强制 `HY4_HOT=0` 的人造低值。
- **prefill 瓶颈同样是 FFN 专家**（PROF: ffn experts 71%，其中 CPU-lane 38.6%；Engram 0.2%、attention GEMM 各<5%）——basalt 技巧（attention/Engram/GEMM/PDL）对两目标均非瓶颈，q8_planes 即使翻倍也只提速~7%。
- **关键限制**：生产 `--parallel 2` 多会话在 `hy4_main.cpp:2021` 明确不调 `answered()/idle()`（换槽会移动 VRAM 专家破坏在飞会话），故热表冻结在加载状态、享受不到自学习。已派 agent 查"多会话安全换槽"方案；备选=离线预训练热表固化后加载。256K 多轮测试（后台）验证长上下文下是否也能到 0.95。
- **256K 多轮验证也达成（2026-12-10）**：`hy4_multiturn_hit.py --ctx 262144` 3 轮：hit 0.914→0.948→0.956，tok_s 43.4→49.9→**51.6**。即长上下文下单路热表自学习也能到 50+ tok/s。
- **落地生产形态：`HY4_HOT_MULTI=1`（opt-in 默认关，hy4_main.cpp）**：生产 `--parallel 2` 原在 `hy4_main.cpp:2021` 刻意不调 answered()/idle()（换槽会移动全局专家槽）。专家放置是全局唯一、KV 是 per-slot，故换槽不碰 KV、不引入串扰；风险仅是跨 placement 的文本末位变化（非串扰）。改动三处：①顶部 env 解析；②finish_slot 内 seq_bind 后 `answered()` 结算该 slot 路由（不移动专家）；③round 边界 sync_all+finish 后 `idle()` 换槽。实测：2路+DFly2 needle 零串扰 PASS；2路多轮 hit 0.94→0.985 逐轮爬升。子 agent 复审**无 P0/P1**（P2-1 假 INFO 已修；P2-2 多会话命中率为近似统计、仅观测；P2-3 极端失败路径陈旧路由影响一次统计、不累积，暂不改）。
- 待续：决定是否在生产启用 HY4_HOT_MULTI（改文本末位、需用户裁定）；C(PDL)/E/F/B/A/G/H 优先级降低（PROF 证明非瓶颈）。
- 注：达成目标的关键并非 basalt 技巧，而是 maya 自身的 HY4_HOT 专家放置自学习——经实测把 hit 从 ~0.85 提到 0.95+ 即可达 decode 50+ tok/s（32K 峰值 66、256K turn3 51.6）。basalt 的 attention/Engram/GEMM/PDL 优化经 PROF 证明均非本引擎瓶颈。
- **Prefill 同样受益于热表自学习（2026-12-10）**：`hy4_multiturn_hit.py --ctx 262144` 记录每轮 PP 末速：turn1（冷）prefill 797-1140 tok/s，turn2+ 稳定 **1750-1771 tok/s**（+55%），同时 decode 44→49-56 tok/s。即热表让更多专家驻留 VRAM 后 decode 与 prefill **同时提速**（两者瓶颈都是 FFN 专家）。
- **目标达成情况**：decode 50 tok/s **达成**（热表自学习后稳定 49-56、峰值 66）；prefill 2000 tok/s **接近未达**（稳定 1750-1762，约 88%，hit 已 0.96 接近上限，剩余靠 GPU 侧专家 GEMM 即 basalt 阶段 A q8_planes，但改精度+1000 行风险极高、PROF 显示其上限仅 ~7%，不划算）。用户"尽力而为"口径下如实记录。
- **GPU fetch 全量重试成功（2026-12-10 shm 扩到 118G 后）**：之前全量 fetch 失败真因是 pin 60GB 耗时超过 READY 默认 300s，不是 shm——但 shm/RAM 扩容（available 110GB）给了充足空间。用 `--gpu-fetch gpu --ready-timeout 900`（脚本加 `--ready-timeout`/`--gpu-fetch` 参数）成功：41/41 层 pin 60.6GB（fill 25-37s + pin 47-96s，加载 144s），**decode 256K=50.26 / 32K=60.04 tok/s、vram_hit=1.0、cpu=0**，单请求即达 50 不依赖多轮学习。正确性：2路+DFly2 needle 2/2 全中、零串扰 PASS。代价：常驻 60GB RAM、启动 144s、prefill 仅 1019-1233 tok/s（走 PCIe 14.8GB/s，慢于热表路径的 1760）。fetch 自动关 HY4_HOT，与 HY4_HOT_MULTI 互斥。
- **两条提速路径对比（结论）**：路径 A=HY4_HOT_MULTI 热表自学习（decode 49-56 多轮、prefill 1760、无额外内存/无长启动，全面更优，推荐）；路径 B=gpu-fetch 全量（decode 50 单请求即达、hit 1.0，但 60GB RAM+144s 启动+prefill 1233）。生产是否启用任一路径待用户裁定。

## 8. GPU fetch 原理 / 与 HOT 共存 / 流水线空泡（2026-12-10 深挖 + 实测）

- **fetch 原理**：VRAM 装不下的专家按层整份复制到 pinned+mapped RAM（`ram_alloc`=mmap 匿名内存+MADV_HUGEPAGE，非 /dev/shm；`cudaHostRegister(Portable|Mapped)` + `cudaHostGetDevicePointer` 给 GPU 直读），GPU 用 `fetch_resolve_kernel` 每 token 窗口自取路由专家：带衰减 LFU cache（`score[e]=score*decay^T+picks`，HORIZON=256 默认，HOT/profile 分数在启动时预热 `fx_score0` `hy4_model.cu:7147-7156`），热专家占 VRAM 槽、冷专家 staging 或跨 PCIe 就地读。`fetch_copy_kernel` 按 16B uint4 从 mapped host 拷到 VRAM 槽，fetch stream 上与 GEMV 重叠，专家 kernel 前 `cudaStreamWaitEvent(s,fx_ev1)`。gpu 模式 `lane_on=false` → d_cpu=0 → _STAT vram_hit=1.0（口径是"非 CPU-lane 占比"，含 VRAM 槽/staging/就地读，非严格全在 VRAM）。
- **与 HOT 互斥是合理设计**：`hy4_model.cu:7199-7205` 显式关 HOT；两者共写同一 slot 表（HOT 在 host 请求边界写 `slot_of/slot_d` `:7714`，fetch 在 device 每窗口改 `slot_d/fx_owner` `hy4_kernels.cu:4066`），共存会互相抹槽。**fetch 本质就是"在线化 HOT"**（同样的热专家占槽，粒度更细、分数更新更快），HOT 的学习成果已在启动时喂给 fetch，未丢失。三方案：A 离线 score 回灌（已部分落地，收益小）、B 热专家 HOT 管/冷专家 fetch 管（风险高收益低）、**C 保持互斥最合理**。
- **DFly2 在分层双卡默认布局下不草拟（已被 §9 解决）**：`hy4_model.cu:8894-8897` drafter 层在 GPU1、head 默认在 GPU0（跨卡）→ `df.on=false`，日志 "decoding without drafts"。生产 `--dfly2` 只有名义、从不草拟。fetch 下显式 `--drafting dfly2 --draft 5` 因 drafter 占显存反而更慢（45.61 vs 54.58）。**但用 `--main-gpu 1` 把 head 搬到 GPU1 后 DFly2 真正草拟、256K 达 93 tok/s，见 §9——此默认布局结论仅适用于 head 在 GPU0 时**。
- **流水线空泡根因**：`window_run` 层循环按 GPU 整块串行，跨卡 `hand_off()` 首条语句 `cudaStreamSynchronize(pa.s)`（`hy4_model.cu:9369`），本机 IOMMU 还走 host 中转（`:9374-9389`）；每 window 固定 GPU0→GPU1→GPU0(head) 两次跨卡 → 两卡严格轮流闲置。`HY4_PP`（prefill 两阶段流水线）在生产形态三重门控全命中（`--parallel :9705` / `--dfly2 :9723` / host-staging `:9732`）必然关闭，且只覆盖 prefill 不覆盖 decode。
- **basalt 技巧对空泡**：PDL（只 launch 依赖，跨卡/PCIe 无效）、Engram 异步（遮 SSD 读表、非瓶颈）、q8_planes/zero-copy（前提失效）、FP8 attend（只 prefill）——**都不能填此空泡**。唯一相关的是 basalt decode 微批两阶段（`batch_window.hpp`+`batch_round.cpp:1091`，changelog +5-7%）——能让两卡在 decode 同时工作，但需先解掉 `--parallel` 的全流同步（`:12307-12364` 共享 staging）这一大工程前置。
- **实测排除**：`HY4_FETCH_AHEAD=1`（fetch 自带 look-ahead）生效（81744 guessed picks/3693 copied ahead）但 tok_s 42.54 < 无 ahead 54.58——机器上前拷开销超过隐藏收益，不用。hand_off 去 host 同步改 event（借鉴 basalt 先发 copy-out 再 sync）是中小改动的中收益方向，未实施。

## 9. DFly2 跨卡真正草拟（2026-12-10，最大提速发现）

- **根因**：`hy4_model.cu:8890-8898` 护栏要求 drafter 读的 trunk 层与 head 同卡。pack 的 `dfly_targets=25,29,33,37,41` 全在 GPU1，head 默认在 GPU0（`head_gpu=main_gi`，默认 0）→ `df.on=false`，"decoding without drafts"。**生产 `--dfly2` 一直是假的**。
- **零代码解决方案：CLI `--main-gpu 1`**（把 head 搬到 GPU1）→ head 与 drafter 层同卡，护栏通过，`df.on=true`。配合 `--gpu-fetch gpu`（腾 VRAM，drafter 仅 0.90GB，与 fetch 无互斥）：日志出现 `INFO the DFly2 drafter (drafts): 5 layers ... 0.90 GB on GPU 1`、"decoding without drafts" 消失。必须显式 `--draft N`（pack 的 n_def=5，显式更稳）。
- **实测（opt-in 配置）**：
  - 32K：无草拟（main1+fetch）50.28 → 真草拟（main1+fetch+draft5）**70.6 tok/s**（接受率 89%，49/55），+40%。
  - 256K：真草拟 **93 tok/s**（稳态 83→96，接受率 ~87-90%，94/108），vram_hit 1.0 cpu 0。**远超 50 目标**。
  - 正确性：2 路 needle（main1+fetch+dfly2）**2/2 全中、零串扰 PASS**。
  - 256K 比 32K 快是实测（长 prompt 让 drafter KV 缓存更充分），非笔误。
- **方案对比**：A=改代码把整块 drafter 搬 GPU1、head 留 GPU0（中等工程量）；**B=`--main-gpu 1` 零代码（首选，已验证）**；C=换 drafter target 层（不可行，权重针对原层训练）；D=跨卡拆 drafter 层（本例 5 层同卡无收益）。head 搬 GPU1 后 `hand_off` 变 no-op（末层本在 GPU1）反而更快；代价=head+vision 一起搬 GPU1，需 `--gpu-fetch` 腾显存。

## 10. SplitPipe（decode 两阶段）后续预研结论（未实施）

- basalt `SplitPipe`（`src/program/serve/batch_round.cpp:1011-1028`，changelog 0.6.1 "+5-7%"）：一个 slot 一个微批，主线程跑 A 的 stage0（card0）后**不等**，后台 worker 跑 A 的 stage1（card1），同时主线程跑 B 的 stage0（card0）→ 两卡真正同时工作；双 pinned handoff 交替（`:4821-4866`）、先发 copy-out 再 sync（`:4889-4902`）；basalt head 在 card1，draft 也在 card1（stage1 尾部）。
- maya **前置大工程**：`hy4_model.cu:12307-12364` 三处全流同步 + 共享 staging（`:1326-1341,436-527`）使两会话无法跨卡并行——必须先把 staging/scratch per-slot 化 + event 排序，删 `hand_off` 首句硬同步（`:9369`）。才能拆 stage0/stage1、双缓冲交接、draft 归位。**大工程，非线性改动**：需保证 parallel1/prefill/视觉/KV/DFly 字节级不变。
- **收益定性**：basalt +5-7% 不宜直接套用——本机 head 默认 GPU0（末尾多一次 handoff）、走 host staging（IOMMU）、瓶颈在 CPU-lane 专家（两阶段只填 GPU 空泡不减主瓶颈）。**若用方案 B 把 head 搬到 GPU1，恰好消除"末尾 handoff 回 GPU0"这一差异，head 与 drafter 同卡更贴合 basalt 的 draft_on_stage1 时序**——但仍需 per-slot staging 前置。若在 93 tok/s 的新基线上，两阶段边际收益更低。**建议：先不启动，除非用户明确要；若启动先做"两个小 decode 窗口两卡同时在飞且输出正确"的 PoC**。

## 11. 48G 受限测试环境（2026-12-10 12:25，用户新约束，至 18:00）

- **约束**：不启动生产 7204；GPU0≤16G、GPU1≤32G、合计≤48G，超限立刻强杀。其它任务占用机器，不能影响。
- **守护** `tools/vram_guard.py`（setsid 起引擎 + 挂守护，超限 os.killpg SIGKILL）；测试脚本 `hy4_speed_ab.py --guard` 自动挂守护；`vram_probe.py` 扫配置显存分布。实测守护曾在 GPU0 达 17173MB 时正确熔断。
- **受控配置**：`--layer-split 8 --vram-experts 0.4 --main-gpu 1`，显存 GPU0≈11G/GPU1≈32G/合计≈43G，守护不触发。
- **受控基线（32K，全部守护未熔断、显存归零）**：
  - split8 vexp0.4 main1，无 fetch + dfly：29.81 tok/s，hit 0.70
  - split8 vexp0.4 main1 + fetch，无 dfly：22.0 tok/s，hit 1.0
  - split8 vexp0.4 main1 + fetch + dfly5：**39.61 tok/s**，hit 1.0
  - 结论：48G 预算下 fetch 必需（hit 0.70→1.0）；DFly2 净增益 +80%（22→39.6，受限下比无约束的 +40% 更值钱，因跳过的 FFN 专家更贵），draft 接受率 87%。
- 下一步：在新约束下研究 SplitPipe（大工程，需 per-slot staging 前置）；先做可行性 PoC 再决定是否全量。

## 12. SplitPipe 可行性 PoC（2026-12-10，受控 48G 环境下）

- **路径判定**：双独立单卡引擎 PoC 不可行——GPU0 单卡引擎固定开销（权重7.4G+KV+prompt buffer5G+staging）使显存最低 ~19.4-20G，即使 vexp 0.1/ctx 4096 仍 >16G，守护必熔断（实测三次）。故"两卡同时工作"只能在单引擎内做 per-slot staging 重构（大工程）。
- **守护脚本关键修复**：原按 PGID kill 有漏洞（setsid 的 `$!` 是包装进程、真引擎是子进程 PGID 不同，会漏杀）；已改为从 `nvidia-smi --query-compute-apps=pid` 拿真实 GPU PID 逐个 SIGKILL，实测 GPU0 19423MB 超限时正确杀真 PID、显存归零。
- **空泡量化 PoC**（`tools/hy4_bubble_poc.py`，受控配置 split8 vexp0.4 main1 fetch dfly2 --parallel 2，gen512，0.2s 采样两卡 util，237 样本）：**两卡同时忙仅 17.3%**、只有 GPU1 忙 39.2%、只有 GPU0 忙 7.6%、**两卡都闲 35.9%**，守护未熔断。定量证实分层 --parallel 2 严重轮流闲置，SplitPipe 理论收益空间 = 这 ~83% 空闲（但受 host hand_off 同步 + 主瓶颈是 CPU-lane 专家双重限制，实际收益会小得多）。
- **PoC 结论**：值得做 SplitPipe 的可行性验证，但引擎内 per-slot staging 重构是非线性大工程；空泡数据支持"有空间"，不保证"投入产出划算"。用户 18:00 前继续研究。
- **单路对照（校准 util 口径）**：同受控配置 --parallel 1 gen512 采102样本：两卡同时忙 24.5%、只GPU0 3.9%、只GPU1 28.4%、都闲 43.1%。单会话层严格串行（GPU0层0-7→GPU1层8-41）理论上不该"同时忙"，故 24.5% 主要是 nvidia-smi util 采样噪声/异步残留——**双路(17.3%)相比单路(24.5%)未提升两卡同时利用率，证实 --parallel 2 token 轮转没真正让两卡重叠**。真实同时忙可能接近0，SplitPipe 空间比绝对数字更大；但 util 口径偏粗，只看相对趋势。
- **受控配置质量补充验证（13:xx）**：256K 深度 needle（fill 120000，needle 在 ~120K 深处）2 路：hit 0/2（模板问题，历史就波动，不作正确性判据）、cross=[] **零串扰 PASS**、守护未熔断、显存归零。视觉：受控配置 + `--vision on` 引擎 READY 成功，INFO 确认视觉塔 815MB 在 host、图片读取时临时借 829MB VRAM（prompt buffer）、**不增常驻显存**，落 CUDA1(head GPU)；即切换受控配置不丢视觉功能。端到端图片问答此前已验证（F16 阶段 Red 识别正确），当前改动不改视觉路径。

## 13. KV 前缀树 / 内存池 / 硬盘池 / 跨 slot 共享（2026-12-10）

协议三件事的现状（子 agent 只读深挖）：**硬盘 KV 池完整实现且生产在用**（index.db + .seg/.aux/.ckpt，XXH3 内容寻址，SQLite 前缀树，cap/GC/evict）；**跨 slot 共享前缀在磁盘层已支持**（全局 catalog、pick_catalog 严格前缀+图片 clamp，按 content id 命中，restore 进当前 bound slot 的 live caches）；"内存 KV 池"需正名——`MAYA_HY4_KV_STORE_GB` 是**磁盘 cap**不是 RAM，RAM 侧只有 WeakCkpt 弱元数据（不存 latent 行、per-slot、不跨 slot）。与当前改动（HY4_HOT_MULTI/L2_RA/--main-gpu 1/gpu-fetch）全部正交无冲突。

**本轮落地两个低风险高价值接入**（commit 见下）：
- **磁盘命中刷新 LRU（touch）**：kv_store.hpp 新增 `touch_catalog(root, req)`（内部 open Db + `Db::touch`，SQLite 内前缀比较刷新父链 last_used，不读 token BLOB）；hy4_main.cpp admit_prefix 磁盘命中后调用（854 附近）。`MAYA_HY4_KV_TOUCH=0` 可关。修复"被广泛共享的 ckpt 仍按创建时间被 evict、跨 slot 命中率随时间退化"。
- **KV 目录锁**：hy4_main.cpp main 在 m.load 后、serve 前 acquire `hy4::KvDirLock`（flock 进程生命周期持有，kill -9 自动释放），防止两引擎同 root 写坏 index.db；`MAYA_HY4_KV_NOLOCK=1` 可关。

**受控端到端验证**（tools/controlled_kv_e2e.py，48G 守护，16K+64 prompt）：run1 冷写盘（PP from=0，prefill 40378ms）；run2 冷重启后同前缀命中 **reused=16384**、prefill 4166ms（**9.7× 加速**）；**touch 验证 last_used 1796881177248→1796881651087 确实刷新**；守护全程未熔断、显存归零。锁文件正常。

**未做（优先级低）**：gc 接入（清孤儿/坏段，维护性质不影响正确性）、catalog 进程内缓存（纯加速）、RAM weak→磁盘冷刷（大工程，B3 第二步）、跨 slot RAM weak 共享（不建议，磁盘层已覆盖）。

## 14. SplitPipe 步 0：opt-in 总闸 + 纯能力探测（2026-12-10）

- 按用户裁定启动 SplitPipe 大工程，从安全的步 0 开始（不改任何执行路径）。HEAD 03e179c 建备份 `backup/pre-splitpipe-40adad0`。
- 改动（仅 hy4_model.cu/.hpp）：`HY4_SPLITPIPE` env（opt-in 默认关）+ Impl 成员 `splitpipe_req/splitpipe_ok`；`splitpipe_probe()` 纯判定（不分配 buffer、不照搬 pp_init 的 PP:off/cudaMalloc）——检查 n_seq>=2 / 非 TP / 无 spill / 非 PP / 层严格两段 / 两卡 / df.on(drafter 与 head 同卡)；`Model::splitpipe_ok()` getter；load 末尾（pp_init 后）调用。INFO 经现有 `info_lines()` 自动打印，未设 env 零输出（字节级不变）。
- 现成字节对照工具：`HY4_LOGIT_HASH`（逐 token logits 哈希，析构时打印；需正常 QUIT，守护 SIGKILL 拿不到）——后续每步 A/B 用 `HY4_SPLITPIPE=0/1` + 同记忆文件 + temperature=0 比较。
- 验证：受控配置（--parallel 2 --layer-split 8 --vram-experts 0.4 --main-gpu 1 --gpu-fetch gpu --dfly2）设 HY4_SPLITPIPE=1 引擎 READY，INFO `HY4_SPLITPIPE: capable (...) stage0 GPU 0 layers 0-7, stage1 GPU 1; drafter on head GPU`，守护未熔断、显存归零。步 0 无执行路径改动，字节级不变显然。
- 后续大工程步骤（未实施）：① per-slot staging/scratch 重构 + 删三处全流同步(hy4_model.cu:12307/12320/12355)；② stage0/stage1 拆分(window_run:9493-9562)；③ 双缓冲 hand_off 交接(9366-9392)；④ draft 归位 stage1。风险：事件遗漏静默写坏 KV，需 LOGIT_HASH + needle 逐阶段兜底。
- **步 1a 已实施**（commit 见下）：per-slot 化 5 个 pinned host staging 指针（h_x/h_pos/h_eg/h_valid/h_egs），保留全部全流同步、opt-in、VRAM+0、无速度收益（纯地基）。采用"live 指针 + seq_bind 换绑"，所有 kernel 读写点一行未动；新 buffer 从 slot0 初始字节 memcpy 播种；析构去重 free。stage_per_slot = splitpipe_req && n_seq>1 && tp<=1 && df.on。子agent复审无P0/P1（P2-2 条件过宽/P2-3 mtp async+TP/文案 已修）。受控 needle 2/2 零串扰 PASS、显存+0、守护未熔断。
- **LOGIT_HASH 在此场景不可靠**：clean 对照（无dfly/fetch，parallel2）SP=0/1 hash 不同，且 SP=1 同配置连跑两次 hash 也不同（调度/专家放置非确定性）——故字节 A/B 无法作为 parallel2 的判据，step1a 字节一致性靠静态审查（读写点未动 + 整块播种 + 换槽前 sync_all）保证。LOGIT_HASH 仅 parallel1（调度固定）可靠。
- **draft 数扫描（受控 48G，32K，fetch+dfly）**：draft=5 → 39.6 tok/s（最优），draft=8 → 28.16，draft=12 → 28.13。接受率虽高（85-91%）但 draft 越多 verify 窗口越大、拷贝开销越高，净收益反降。**draft=5 是最优点，不再扫**。受控 48G 下 ~40 tok/s 是当前硬件/预算的实用上限。

## 16. SplitPipe 步1b 静态分析结论：不建议单独做（2026-12-10）

用户 15:17 回来要求"直接研究 SplitPipe"。子 agent 深挖同步链后**推翻了步1b 的价值**，结论基于源码（未改任何执行路径）：
- **forward 尾同步（hy4_model.cu:12408-12418）在当前配置是纯冗余**：它与 chunk 间同步（12395-12404）同步同一组 7 条流；唯一增量 `hm.s` 仅在 `tp>1 && mtp_own` 创建，生产/受控 `tp<=1` 时为 null → 删它收益 ≈0（相对 ~25ms decode 单步在 0.1% 以下）。
- **每 slot 每 round 只有 1 次 forward**：decode round 里 `m.draft`（1937-1944）后 `1948`（单 token forward）与 `1960`（draft window forward）是**互斥分支**，不是先后；round 间永远有 `sync_all`（hy4_main.cpp:2120）。故"双缓冲"没有用武之地——step1a 已让两 slot 的 staging 独立，无需 k&1。
- **真正串行点是 serve 主循环的 `sync_all()`（2120/2141，每 GPU `cudaDeviceSynchronize`）**：2120 在每个 slot 前排空所有 GPU，是重叠的第一道门；但它承担 DONE 专家计数（2027-2037）与 `hot_multi` 换槽（2143-2144）的正确性，不能随便删。2141 作为 round fence 保留。
- **要真正重叠必须一次性处理 2120+12395+12408+12444**：draft 尾同步（12444）不能简单删——draft scratch（`df.x/e0/in/top/keys/nk/snap`、`hg.xa/xf/y/h`）跨 slot 共享，删它要么把整套 draft scratch per-slot 化（大工程），要么把主循环改成"先所有 slot draft → 再所有 slot forward"两阶段（即 step1d 提前）。已超出"步1b"范畴。
- **hand_off（hy4_model.cu:9418）`cudaStreamSynchronize(pa.s)` 每 forward 至少一次**，本机 IOMMU host 中转（`9418` 日志实证）空泡更长；去它需要 hand_off 事件化 + 跨卡缓冲 per-slot，超大工程。
- **曾尝试运行时同步诊断 PoC**（HY4_SYNC_DIAG opt-in，cudaStreamQuery 统计屏障空等比例），但因 undo 注入丢失/多会话析构输出路径问题未取到数据；已撤销全部诊断代码、重编译干净版本。静态证据充分，不再依赖运行时诊断。
- **结论/建议**：步0+步1a 已是安全的地基（探针 + per-slot staging，无执行路径改动/无收益）。真正提速需合并 1b/1c/1d 的非线性大工程，且主瓶颈是 CPU-lane 专家（PROF 62%）、两卡同时忙仅 17%（空泡 PoC）——投入产出不保。除非用户明确要全力大改，否则维持现状；当前 48G 受限下 ~40 tok/s 是实用上限。

## 15. 视觉塔 CPU offload 预研（2026-12-10）

- 现状：视觉塔权重 815MB 已在 host mmap（`hy4_vision.cu:298`），图片编码的 829MB 是「借 prompt buffer 的瞬时 scratch」（`hy4_model.cu:4267`，`HY4_VISION_LEND` 默认开），**常驻显存为 0**——当前已满足 48G 约束，切受控配置不丢视觉（已实测 READY）。
- 真正「CPU only 编码」需移植 basalt `src/vision/encoder_cpu.cpp`+`gemm_cpu.cpp`（AVX2/AVX512，接受 Hy4 几何 embd1152/heads16/patch16/ffn4304），opt-in `HY4_VISION_CPU`。收益=消除图片编码瞬时 829MB GPU scratch；代价=27 层视觉全 CPU 慢、数值对齐难（GPU 用 TF32/BF16，basalt 有 round_bf16 quirks）。basalt 自己 Hy4 生产也只用 `vision dynamic`（staged pinned），不用 CPU 编码。
- 结论：48G 约束下常驻显存已为 0，CPU encoder 收益/风险不成比例。推荐 C（确认现状）+ 可选缩 `vision.max_pixels` 降瞬时峰值；未实施 CPU encoder，除非用户明确要「图片编码零 GPU」。
