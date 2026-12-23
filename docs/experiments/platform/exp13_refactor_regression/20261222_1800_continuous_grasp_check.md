# exp13 重构后单幕连续物理抓取验收与接触及翻转修正

2026-12-22 · platform · exp13_refactor_regression · Q4 · Q5 · Q12 · 待独立复核

## 结论与边界

- **重构后的代码还剩什么实际问题**：
  1. Codex 17:45 复核指出的两项离线误报问题（`pipeline.py` 允许调用方覆盖原候选/固定用例 `allowed_flips`；`StrictPhaseContactRecorder` 漏检中间/末尾事件序号缺口、错误容器类型及仅掌部非零冲量）**已在本轮全部修复并通过针对性单测**。
  2. 单幕实时 Isaac 验收中新暴露一处审计分类缺口：`StrictPhaseContactRecorder` 在实测时未对场景中 19 个未激活停放于地面的非目标物体（`/World/Scene/(Obj_|Obs_)*` vs `/World/Ground/collisionPlane`）建类，导致实时运行时诚实输出 `56,582` 条 `unknown_contact_category` 与 `strict='unknown'`。本轮已在 `contact_audit.py` 中补齐分类（非目标物体落地面记 `expected_non_target_scene_ground_rest`，目标落地面严格判 `unexpected_held_target_ground_drop` 失败），并对未修改的原始 2,978 步 JSONL 离线重算证实 `audit_complete=True, gaps=0, strict='pass'`。
  3. 当前尚余的已知边界（非代码缺陷，而是实验/接口范围边界）：Isaac CPU `ContactObservation` 不提供接触力/冲量（`force_telemetry_status='not_recorded'`）；本幕使用 `OracleSegmenter` 与 `IdealSimBasePoseProvider` 且无活动邻物；`execute_grasp_6dof` 本身未内置对外阶段钩子（本轮通过实验侧只读指令包装器在 `hold_base_during_grasp=True` 下完整识别全部 10 阶段、`0` 步 `unknown`）。
- **这次是否完成了真正连续的物理抓取**：**是（单幕 C02 无复位连续闭环通过，不用于估计自主成功率）**。
  - **是否连续**：`True`（仅建场初始复位 1 次，观察启动后 `reset_calls=0`；从 `SV_left_oblique` 观察末真实姿态 `q_post_observe`（距 `q_home` 最大差 `1.44442 rad` / `82.8°`）直接规划并执行；全程 `2,978` 物理步严格 `+1` 连续 `sim_step=36..3013`，`unknown_phase_step_count=0`）。
  - **是否取出并稳定保持**：`True`（未修改公共 `execute_grasp_6dof`，首解 `off_0130`；抽出末净空 `+40.277 mm`、`max_x=0.85972 m < 0.90 m`；保持段 `240` 步 = `2.000 s`，全程最小抬升 `+124.01 mm ≥ 100 mm`，全程最小出界净空 `+41.024 mm > 0`，保持末 `+41.038 mm`）。
  - **严格接触与保护**：`contact_safety_normal_all_steps=True`；实时运行时因 19 个地面停放物体未建类输出 `unknown`（但全部 `15,262` 条事件 `sequence 821..16082` 零丢帧、机器人与目标零意外接触）；补齐停放分类后对原始 2,978 步 JSONL 离线重算为 `strict_zero_unexpected_contact='pass'`（`audit_complete=True, gaps=0`）；接触力/冲量 `force_telemetry_status='not_recorded'`。
- **下一步建议**：模块重构与平台基线回归已满足进入正式抓取研究的条件。建议结束全面重构回归阶段，经 Codex 复核确认后转入正式研究实验（优先推进含活动邻物及非 Oracle 感知的受限货架对照、C06/C10 候选生成与规划路线选择）。

## 问题、对照与判据

### 1. Part A 两项代码修复与 C06 表格勘误

| 问题 | 修复前（Codex `check.py` 复现） | 修复后（本轮实测） |
|---|---|---|
| `pipeline.py` `full_plan` `allowed_flips` 覆盖 | 固定用例限定 `[True]`、调用方传 `[False]` 仍规划通过并标 `eligible=True` | 固定用例与生成候选两入口均严格校验仅允许收窄；冲突或扩宽抛 `ModuleConfigError`，C02/C08 原合法路径保留，C06 超宽仍禁提交 |
| `StrictPhaseContactRecorder` 证据缺失/冲量反例 | `middle_gap([1,3])`、`end_gap(top=2)`、`bad_snapshot(dict)` 均误判 `complete=True, pass`；仅掌部 `0.15 N·s` 冲量误判 `pass` | `middle_gap` / `end_gap` / 错误容器均判 `complete=False, unknown`；仅掌部非零冲量判 `fail`（事件/力/保护仍分列）；旧环形缓冲事件复现 `0` 误报 |
| C06 四站位表坐标符号勘误（自动从原 13bc JSON 生成，未重跑历史规划） | 旧勘误手抄表误写 `v1 y=-0.14`、`v2 y=+0.14`、`v3=(0.38,-0.10,-0.18)` | 下表由 `13bc_gating_and_store_audit.json` 自动生成，12 组均不可提交结论不变 |

**C06 四站位勘误表（自动导出自 `20261222_1715_offline_errata_verify/13bc_gating_and_store_audit.json`）**：

| `view_index` | 站位名 | `x (m)` | `y (m)` | `yaw (rad / deg)` | 夹宽 (mm) | L1 / 在线碰撞 | 后端 `valid` (`both` / `F` / `T`) | 后端误差 (`mm / deg`) | 可提交物理执行 |
|---:|---|---:|---:|---:|---:|---|---|---|---:|
| 0 | `v0_base_ref` | `0.279788` | `-0.000070` | `-0.000819` (`-0.047°`) | `80.833` | `False` / `False` (`4731`) | `False` / `False` / `False` | `None` | **`False`** |
| 1 | `v1_base_trans_y140` | `0.279803` | **`+0.140069`** | `+0.000867` (`+0.050°`) | `80.833` | `False` / `False` (`4731`) | `True` / `False` / `True` | `1.873 / 0.453` | **`False`** |
| 2 | `v2_base_yaw_m16deg` | `0.279988` | `-0.000117` | **`-0.281160` (`-16.109°`)** | `80.833` | `False` / `False` (`4731`) | `False` / `False` / `False` | `None` | **`False`** |
| 3 | `v3_base_trans_yaw` | **`0.329768`** | **`-0.120055`** | **`+0.244471` (`+14.007°`)** | `80.833` | `False` / `False` (`4731`) | `False` / `False` / `False` | `None` | **`False`** |

### 2. Part B 单幕连续物理验收判据

- 仅建场复位 1 次；观察启动后零复位、零瞬移、零绑定；
- 实验侧只读包装器 `ContinuousExecutionReadOnlyRecorder` 拦截 `submit_arm_target`/`submit_gripper_target`/`stop_base`/`step`/`reset`（退出恢复原方法），严格按实际指令与计划路点序列识别阶段（先离线通过真实未修改 `execute_grasp_6dof` 回归测试，确认 `unknown=0` 且 `hold=240` 步，未匹配路点诚实标 `unknown`）；
- 分报连续性、取出保持（抽出末与保持末均整体出界 `clearance > 0`、保持段最小抬升 `>= 100 mm`、持续 `>= 2.0 s`）、严格接触、保护状态与受力遥测状态。

## 配置、版本、数据划分与预算

- **基线与快照**：`HEAD = 76b410c`（零 Git 写操作）；修改前已建快照 `src_snapshot_20261222_1715_offline_errata_verify/`（核验旧清单 `20/20 OK`）。
- **宿主机与单次 Isaac 启动**：核验 `nvidia-smi` 为笔记本 RTX 2060 6 GB、无残留 Isaac 进程；严格单次启动 `env_isaaclab`（`--headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance`，总耗时 `64 s`，未重启刷结果）。
- **场景与配置**：`constrained_shelf_35 -> exp04_rack35_mixed`，仅激活 `box @ (1.05, 0.00, 0.0)`（单目标以隔离“采图后复位”单变量）；双视 `SV_front_mid -> SV_left_oblique`；`OracleSegmenter` + `IdealSimBasePoseProvider`；`offcenter_analytical`、`k_plan_budget=16`、`rm4d=None`、`GraspPlanner6D`、默认无前馈冻结位置控制、公共 `execute_grasp_6dof(..., hold_base_during_grasp=True)`。

## 样本、分母、结果与异常

- **单幕连续执行全过程（`sim_step 36..3013`，共 `2,978` 物理步，严格 `+1` 递增，零复位）**：
  - 阶段步数分布：`observe=526`（`SV_front_mid` 270 步 + `SV_left_oblique` 256 步）、`preopen=12`、`transit=372`、`pregrasp=536`、`approach=221`、`close=180`、`micro_lift=78`、`extract=628`（8 航点）、`post_lift=185`、`hold=240`、`unknown=0`。
  - 规划起点真实性：`q_post_observe = [0.95001, -0.19619, -1.34657, -1.14701, 1.58119, 1.34918]`，距 `q_home` 最大轴差 `1.44442 rad`；目标观察期漂移 `0.000 mm`；在线前筛 `38/38` 通过，进入预算 `16`，可行 `8`，选第一条 `off_0130`（宽 `53.966 mm`、预开口 `78.366 mm`、`flip=False`、4 段 OBB 净空 `29.426/24.393/49.942/24.393 mm`、`held_object_checked=True`）。
  - 物理几何复算（由 `continuous_c02_steps.jsonl` 独立计算）：抽出末 `max_x=0.85972 m`（出界净空 `+40.277 mm`）；保持段 `240` 步 = `2.000 s`，最小抬升 `+124.010 mm`（终值 `+124.010 mm`），最小出界净空 `+41.024 mm`（终值 `+41.038 mm`）；底盘驻车峰值平移漂移 `1.292 mm`、终值 `0.499 mm`。
- **完整接触审计与实时缺口披露**：
  - 全部 `15,262` 条新接触事件（`sequence 821..16082`）严格连续、`0` 漏号、`0` 瞬态意外碰撞。
  - **实时运行输出**：`strict_zero_unexpected_contact='unknown'`、`audit_gap_count=56,582`（`19 × 2,978`，全部为场景中 19 个停放于 `/World/Ground/collisionPlane` 的非目标物体触发 `unknown_contact_category`）。
  - **补齐停放物体分类后对未修改原始 JSONL 离线重算**（`offline_contact_recheck_from_jsonl.json`）：`steps=2,978`、`audit_complete=True`、`audit_gap_count=0`、`strict_zero_unexpected_contact='pass'`、`contact_safety_normal_all_steps=True`、`force_telemetry_status='not_recorded'`；持续接触步数明细：`expected_wheel_ground=11,912`（`4×2,978`）、`expected_non_target_scene_ground_rest=56,582`（`19×2,978`）、`expected_target_support_floor=1,862`（仅在 `observe..micro_lift` 前 15 步，抽出/外抬/保持全程为 `0`）、`expected_finger_target_clamp=2,568`（仅从 `close` 开始，进近及之前为 `0`）。

## 复现命令与原始证据

- 命令入口：[exp13 复现命令](../../../../launch/experiments/exp13_refactor_regression/COMMAND.md)（第 9 节）
- 原始运行目录：`generated/experiments/exp13_refactor_regression/20261222_1755_continuous_grasp_check/`
  - `13d_continuous_grasp_report.json`（含自动导出的 C06 四站位勘误表、单幕完整预审计、执行报告与实时记录摘要）
  - `continuous_c02_steps.jsonl`（2,978 行全物理步无损记录，含每步关节、目标位姿、阶段、保护状态、活跃对与新事件序列）
  - `offline_contact_recheck_from_jsonl.json`（补齐停放物体分类后对原始 JSONL 的纯 CPU 离线重算）
  - `isaac_launch.log`（完整单次启动日志与退出状态）
  - `observe_SV_front_mid_rgbd.png`、`observe_SV_left_oblique_rgbd.png`
  - `manifest.sha256`（本轮新增产物与源码校验清单）
- 历史快照：`generated/experiments/exp13_refactor_regression/src_snapshot_20261222_1715_offline_errata_verify/`（核验上轮清单 `20/20 OK`）。
- 针对性单测：`exp13` 相关 4 组共 **27/27 PASS**。

## 复核状态与遗留问题

- **复核状态**：待 Codex 独立复核；本轮严格限制为 1 次 Isaac 启动与 1 幕抓取，未重启刷结果。
- **未覆盖项（留待正式研究阶段按需开展）**：活动邻物连续抓取、非 Oracle 语义分割、含底盘定位噪声、以及物理冲量/接触力遥测（待后续评估是否需要扩展接触传感器）；冻结公共执行器仍未改动。
