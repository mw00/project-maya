# 阶段 D 自查报告 —— agent-serve（serve 层 + Models 页暴露）

- 基线：`feat/ling-tp-plus-split @ fe0f23b`，遵循 `docs/KV_PAGING_DESIGN.md`（已全文阅读）。
- 文件所有权：只改了 **serve/models.py**（本报告为任务指定新增文档）；未碰 `ling_model.cu` / `ling_model.hpp` / `ling_restore.hpp`，未 git commit。

## 1. 改动：serve/models.py

### 新增设置键（全部 env-only，无新 CLI flag）

| Models 页设置键 | 引擎环境变量 | 页面显示 / 默认 | 校验 |
| --- | --- | --- | --- |
| `paging` | `MAYA_LING_PAGING` | `off` / `on`，默认 `off` | `on`/`off`（也接受 `1`/`0`、布尔值） |
| `paging_seg` | `MAYA_LING_PAGING_SEG` | `None`（引擎默认 16384 token） | 整数 1024–1048576 |
| `paging_dir` | `MAYA_LING_PAGING_DIR` | `""`（仅内存共享，不落盘） | 字符串，去首尾空白 |
| `paging_segs` | `MAYA_LING_PAGING_SEGS` | `None`（引擎按 ctx/SEG_TOK 推导） | 整数 1–4096 |

- `LING_KEYS` 追加四键；模块 docstring 补 Ling 一行；新增小工具 `ling_paging_of()`（把 env 的 `1/on/true/yes` 归一为页面显示的 `on`，其余为 `off`）。

### 往返逻辑

- **settings_of()**：从 `cfg["env"]` 读四个 `MAYA_LING_PAGING*`；未设置的 seg/segs/dir 返回 `None`/`""`，即"引擎默认"，不凭空发明数值。
- **shown_settings()**：把四个 `MAYA_LING_PAGING*` 从展示的 raw env 中剔除，避免与同名设置项重复；展示值来自 `settings_of`。
- **apply()**（Ling 分支，紧随 `MAYA_LING_KV_HOST_GIB` 处理之后）：
  - 先按 `paging` 归一化结果；非法值 `ValueError`。
  - 无条件清掉 `env2` 中四个旧 `MAYA_LING_PAGING*` 键（关掉时能彻底清除历史配置）。
  - `on` 时写 `MAYA_LING_PAGING=1`，且仅对显式给出的 seg/segs/dir 写对应 env；`off` 时一个 paging env 都不写。
  - 与既有 `MAYA_LING_SEQS` / `MAYA_LING_KV_HOST_GIB` 写回共用同一个 `env2`，两条分支（`par > 1` / `par == 1`）都能正确落盘。
  - `MAYA_LING_CELLTEST` 不做改动：设计契约 §2.3 明确 paging=1 时由引擎忽略它。

### 向后兼容

`paging=off`（默认，包含从未设置过的旧配置）：不写任何 `MAYA_LING_PAGING*` env、不改 args、不改启动输出；现有 `MAYA_LING_SEQS` / `MAYA_LING_KV_HOST_GIB` / `--expert-vram-gib` 行为逐字不变。

## 2. tools/ling_fit.py —— 未修改

理由：
1. `plan()` 模拟的是**单会话**的 KV/KDA 占用：`kv_per_mla_gib = ctx * KV_BYTES[kv] / 7`。设计契约 §2.1 的默认段池容量 `n_seg * SEG_TOK ≈ ctx`（`n_seg = ceil(ctx/SEG_TOK)`），因此默认分页不增加相对单上下文的 KV 占用，planner 现有数字仍准确。
2. planner 的签名里没有 env / 并发会话数概念（`MAYA_LING_SEQS` 也不在模型中）；为本阶段加一个没有调用方的 `paging_segs` 参数只会产生死代码，`maya.py` 等调用方也不在我所有权内，无法让它真正生效。
3. 故保持不动，风险改在下文"风险点"中显式记录。

## 3. src/ling/ling_main.cu —— 未修改

理由：
1. `ling_main.cu` 没有"配置转 env"的集中逻辑：全文只有 `log_env_settings()` 对固定名单做 getenv **打印**（439–454 行），没有 setenv/putenv/透传分支；`MAYA_LING_SEQS` / `MAYA_LING_CELLTEST` 也都不在这里处理（前者在 `ling_model.cu:708` getenv，后者在 `ling_model.cu:67`）。
2. 真正的透传链是：`apply()` 写 `cfg["env"]` → `serve/server.py:2689 child_env()` → `maya_names.export_env(env, cfg["env"])` → `subprocess.Popen(..., env=engine_env)`。四个新 env 沿这条既有链路自动到达引擎，无需改 C++。
3. 把 paging 加进 `log_env_settings()` 反而会让默认 off 的启动日志多出 `<unset>` 字段，违背"默认不影响任何现有行为"，故不加。

systemd-run 注意：仓库里 `tools/run_celltest_mode.sh` / `run_perm_compare.sh` / `run_needle_modes.sh` 是在 `systemd-run --scope --expand-environment=yes ... bash -c "export MAYA_LING_CELLTEST=$MODE && exec ..."` 里手动 export 才把 env 送进去的。阶段 E 做 paging needle 验证时须照此模式在 `bash -c` 内显式 `export MAYA_LING_PAGING=1`（以及 SEG/SEGS/DIR），仅靠外层环境或 `--expand-environment=yes` 不可靠。这些是 tools/ 测试脚本，不在本阶段所有权内。

## 4. 验证

- 指定语法检查通过：`cd /mnt/data_storage/totem/LLM/project-maya && .venv/bin/python -c "import ast; ast.parse(open('serve/models.py').read()); print('OK')"` → `OK`。
- 不 import models.py（避免触发依赖）：用 AST 摘出该文件真实函数定义，在 stub 依赖的命名空间执行，验证 4 组用例：
  1. 默认/off：`paging=off`、seg/segs=`None`、dir=`""`；往返后无 `MAYA_LING_PAGING*` env 写入；原有 `MAYA_LING_SEQS` 保留。
  2. 开启：四个 env 值正确写入；再次 `shown_settings()` 展示值不丢、raw env 中四个键被隐藏；`parallel` 展示不变。
  3. 关回 off：四个 env 键全部清除，`MAYA_LING_SEQS` 不受影响。
  4. 非法 `paging`、`paging_seg=7`、`paging_segs=0` 均被 `ValueError` 拒绝。
- 本 agent 的 `git diff`：仅 `serve/models.py`（46 insertions, 2 deletions）；未执行 git commit。核查时 `git diff --stat` 另见 `src/ling/ling_restore.hpp` 的大量新增——那是并行 agent-restore 的同期改动，**非本 agent 所改**（本报告写作期间才落盘）。

## 5. 风险点 / 交接给主 agent

- **段池显存漏算**：若用户显式把 `paging_segs` 设得远大于 `ceil(ctx/paging_seg)`，段池容量会超过 `ling_fit.py` 按单 ctx 估算的 KV 显存，Models 页的 "fits" 判定可能过于乐观。本阶段未改 planner（理由见 §2）；建议阶段 E 由引擎运行时日志核对段池实际占用，或后续把 segs 纳入 planner 与调用方。
- **段大小与 checkpoint 步长**：契约 §2.1 取 SEG_TOK=16384；页面允许 1024–1048576，若与引擎实际的 checkpoint 16K 步长不一致，由 agent-core 的引擎侧决定语义（页面只透传）。
- **paging_dir 路径**：按用户原样写入 env，不展开 `~`、不创建目录；相对路径由引擎按 cwd 解析。目录权限/磁盘空间需阶段 E 验证。
- **env 互斥**：paging=1 时引擎应忽略 `MAYA_LING_CELLTEST`（契约 §2.3）；页面未主动删除该变量，避免改动用户手工 env。
