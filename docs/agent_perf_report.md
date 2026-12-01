# KV Paging v2 · 缺口 1（agent-perf）自查报告

> 2026-11-30。基线 `feat/ling-tp-plus-split @ aa02afb`。目标：让 paging 模式重建 tiled cuBLAS prefill 快速路径。
> 未执行 ninja（按契约由主 agent 统一编译）；未 git commit。已完成括号平衡自查 + 逐行逻辑核对。

## 1. 根因确认

`Model::mla_prefill`（ling_model.cu）原有：

```
use_tiled = !paging_on_ && (T >= 64 || S_total <= 2048)
```

tiled 快速路径在 `k0` 循环里按**裸物理行**读 KV：

- q8：`k::lat_q8_to_f16(l.lat, k0, BK, KL, ...)` → 从 `lat + (k0+r)*544B` 读；
- 非 q8：`(const uint16_t*)l.lat + k0*KL`；
- k_pe：`l.k_pe + k0*R`。

而 paging 模式 `kv_store_split_kernel` 把逻辑位置 `p` 写到**物理行 `page_table[p]`**（writer 已传 `store_page_for(gp,l)`），absorbed 路径的 `walk_chunk` 也已通过 `MlaPrompt::page_table` 把逻辑 cell 换算成物理行。tiled 路径没有这一步，所以原来只能强制禁用。

## 2. 改动清单（仅 3 个允许的文件）

### `src/ling/ling_kernels.cu`
- **新增 kernel `paging_gather_kv_kernel`**（插在 `lat_q8_to_f16_kernel` 与 `mla_init_state_kernel` 之间）：
  `grid=(BK, 2), block=256`。`y=0` 把逻辑行 `[k0, k0+BK)` 的 lat 记录从 `src_lat[page_table[k0+r]]` 拷到 `dst_lat[r]`，`y=1` 同样搬运 k_pe `[R]` uint16。按 `uint4` 向量化拷贝（lat 行 544B/1024B、k_pe 行 128B 均 16B 对齐）。不做 RoPE —— writer 已把旋转烘焙进 KV。
- **新增 wrapper `k::paging_gather_kv(...)`**（紧接 `lat_q8_to_f16` 之后）。

### `src/ling/ling_kernels.cuh`
- 新增 `k::paging_gather_kv` 声明（紧接 `lat_q8_to_f16` 之后）。签名与 .cu 定义、调用点严格一致（11 参数）。

### `src/ling/ling_model.cu`
1. **`Model::Model(...)` 的 `pf_tmp_bytes` 计算**：在 `mla_b_tiled` 末尾加 `stg_b = bk_max*(st_lat_rec + R*2) + 4096`，其中 `st_lat_rec = max(KL*2, KL+KL/32*2)`（KL=512 → 1024B，覆盖 q8 544B）。每卡多占约 1.18 MiB。
2. **`Model::mla_prefill`**：
   - 新增 `paging_stage = paging_on_ && l.page_table != nullptr`，并改为
     `use_tiled = (T>=64 || S_total<=2048) && (!paging_on_ || paging_stage)`。
   - tiled 分支的 `curp` scratch 布局末尾追加 `stg_lat`（按 1024B/行预留）与 `stg_kpe`（128B/行）。
   - `k0` 循环内：`paging_stage` 时先调 `paging_gather_kv` 把当前逻辑 tile 落进 scratch，随后
     `lat_src=stg_lat, kpe_src=stg_kpe, src_k0=0`；否则 `lat_src=l.lat, kpe_src=l.k_pe, src_k0=k0`。
     `lat_q8_to_f16` / fp16 lat / `kpe_cur` 的读取统一改用这三个量。
   - absorbed 分支（`!use_tiled`）未动。

**未改** `ling_model.hpp` / `ling_restore.hpp` / `ling_main.cu` / `serve/models.py`，无需主 agent 补字段。

## 3. staging buffer 方案

- **复用 `gp.pf_tmp`**（每 Gpu 独立分配，天然 per-GPU，无静态变量/同步问题）：在 `mla_b_tiled` 里预留一块 `bk_max*(1024+128)+4096 ≈ 1.18 MiB` 的尾部空间；tiled 布局把 `stg_lat/stg_kpe` 放在 `curp` 末尾。
- **每 tile 复用同一块 scratch**（`BK_tile<=1024`），不做全上下文 gather —— 避免 1M 上下文 × 672B = 672MB 的常驻 staging。
- **格式保持与 writer 完全一致**：q8 lat rec = `KL + (KL/32)*2 = 544B`（512 int8 + 16 half scales），k_pe = `R=64` 个 uint16（128B）。`src_lat_rec`/`dst_lat_rec` 传的都是**实际 native 行宽**（544 或 1024），与 `lat_q8_to_f16_kernel` 内部 `rec_bytes` 精确对齐 —— 这是易错点，已按此实现。预留空间按较宽的 1024B 计算，故两种模式都装得下。
- **paging=0 时**：scratch 完全不写，`lat_src/kpe_src/src_k0` 退化为 `l.lat/l.k_pe/k0`，计算与读路径逐字节不变（只多 1.18MiB 的 pf_tmp 预留）。

## 4. 性能预期

- paging=1 且 `T>=64`（或 `S_total<=2048`）时重新走 tiled cuBLAS 快速路径，预期 prefill 从 ~240 tok/s 回到接近非 paging 的 ~10k tok/s 量级。
- 新增开销：每个 1024-token tile 一次 gather kernel（1M 上下文约 1024 次 launch），总搬运 ~1.3GB（读+写）@ ~2TB/s ≈ 亚毫秒级；相对 prefill 时长可忽略。
- 若实测未完全恢复，最可能的瓶颈见下。

## 5. 风险与注意事项（请主 agent 编译/验证时留意）

1. **正确性验证用 needle，禁止 bit-exact**：页表乱序会改变 f32 累加顺序（契约 §0.4）。
2. **`MAYA_LING_KV_HOST_GIB>0`（KV 在 pinned host UVA）时**：gather 的源是 host 内存，可能受 PCIe 带宽拖累；本机默认 `kv_host=0`、全 VRAM 快路径不受影响。若 8G 卡轮换场景要同时开 paging+tiled，需实测该组合。
3. **`paging=1 但 page_table==nullptr`**（异常层/MTP）：安全回退 absorbed 路径，与原行为一致。
4. **kvr kept tile**：`paging_stage` 时仍会 gather 一次（kept tile 的 K/V 从 `kvr_buf` 读、lat 不展开），多一次小拷贝，正确性无害；若后续要极致优化可跳过 kept tile 的 lat 搬运。
5. **编译自检仅做了括号平衡检查**（3 个文件均 balanced OK）与 diff/签名核对；真正的 nvcc 编译、needle 验证、tok/s 对比由主 agent 用 20G 护栏统一执行。
6. **文件所有权**：diff 仅 3 个文件（79  insertions / 7 deletions）；未触碰其他 agent 的段落，未 commit。

---

## 6. 阻塞性 NaN bug：根因与修复（第二轮）

### 现象
主 agent 端到端验证：paging=1 tiled 启用后 prefill 报 `route error: router produced NaN/Inf or out-of-range expert id during prefill`，32K needle 失败（修复前 absorbed 路径 1.6s 命中）。

### 根因（已实证定位）
`Model::mla_prefill` 的 tiled `curp` scratch 布局中，`float* l_buf = (float*) curp;` 是**原布局的最后一个 buffer，原代码没有在它之后推进 `curp`**。我第一轮加 staging 时直接写了 `uint8_t* stg_lat = (uint8_t*) curp;`，于是 **`stg_lat` 与 `l_buf` 完全同址重叠**。

因果链：
1. `paging_gather_kv` 把 q8 字节写进 `stg_lat` → 实际覆盖了 online-softmax 的分母数组 `l_buf`（`float l[H][T]`）；
2. `mla_o_finalize_gate_kernel` 计算 `inv_l = 1.0f / l[ht]` → 被污染的 float 分母产生 0/负/垃圾 → Inf/NaN；
3. `out16` 变 NaN → `x_io` 变 NaN → 后续 MoE router 报 NaN。

这与"只在 paging=1 时出现"完全吻合：`paging_stage=false` 时 gather 不执行，`l_buf` 不被覆盖。

### 修复（一行代码 + 注释，仍在文件所有权内）
在 `float* l_buf = (float*) curp;` 之后补上指针推进：

```cuda
curp = align_ptr(curp + (size_t) H * T * 4);
```

使 `stg_lat/stg_kpe` 落在 `l_buf` 之后。该空间本来就在 `mla_b_tiled` 的 `P*H*8`（m_buf + l_buf）之外由 `stg_b` 预留，故不需要改分配。

### 自查实证（Python 布局模拟，只读、不入仓）
对 H=4/8/16/32（T=2048, QN=512, VH=128, KL=512, R=64, P=2048, BK=1024, BQ=256）：

| H | 修复前 stg_lat vs l_buf | 修复后 | 布局末端 ≤ 分配 |
|---|---|---|---|
| 4 | 起始完全相同，**overlap=True** | overlap=False | True |
| 8 | 同上 overlap=True | overlap=False | True |
| 16 | 同上 overlap=True | overlap=False | True |
| 32 | 同上 overlap=True | overlap=False | True |

### 其他可疑点逐项排除
- gather kernel 的 grid `(BK,2)`、索引 `phys=page_table[k0+r]`、行宽（q8 544B / fp16 1024B / k_pe 128B）与 `uint4` 对齐均正确，与 `lat_q8_to_f16_kernel` 的 `rec_bytes` 精确一致。
- `stg_b = bk_max*(1024+128)+4096` 预留充足：修复后布局末端 ≤ 分配（见上表）。
- `kpe_cur = kpe_src + src_k0*R` 正确（paging 时 src_k0=0，读 staging k_pe）。

### paging=0 字节级不变
新增的指针推进只修改局部 `curp`（后续不再使用）；`stg_lat/stg_kpe` 在 `paging_stage=false` 时从不写入，所有实际读写的 buffer 地址与数据完全不变。

### 待主 agent
重新编译（20G 护栏）、跑 32K needle 验证正确性 + 性能对比。仍未 git commit。
