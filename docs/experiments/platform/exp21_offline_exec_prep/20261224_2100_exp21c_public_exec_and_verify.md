# exp21C 平行夹爪公共接口执行、全量 120 Hz 简化重核与融合顺序影响

2026-12-24 · platform · exp21_offline_exec_prep · Q4 · Q5 · Q12 · 待复核

## 结论与边界

本轮基础设施收尾严格遵循 [exp21C 正式任务书](../../../handoffs/2026-12/20261224_2029_gemini_exp21c.md) 与 [exp21B 独立复核](../../../reviews/2026-12/20261224_2029_exp21b_execution_map.md)，先后复现了 Codex 全部 4 份复算脚本（`control.py`、`geometry.py`、`order.py`、`contacts.py`），随后在纯 CPU 离线环境下完成 `21C1`、`21C2`、`21C3` 三项收尾工作。**全程纯 CPU 离线，零 Isaac Sim、零 GPU、零真实下发、零重新推理/建图/规划、零公共源码/执行器/控制保护/四份根目录长期文档/旧报告/历史冻结归档改动、零 Git 写操作（`HEAD = 6839a1d`）；全部产出维持 `eligible_for_physical_submission = False`、`physical_executed = None`、`physical_success = None`。**

核心回答（对应任务书末段 4 项问题）：

1. **现有公共接口能否支持实验侧执行？**
   - **可以支持实验侧独占控制下的完整离线与单幕执行，但存在三项需显式规避或记录的真实接口边界**（详见 [exp21c1_public_parallel_executor.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21c1_public_parallel_executor.py)）：
     - 实验侧编排器 `PublicApiGraspOrchestrator` 已直接运行在继承真实 `mobile_manipulator.sim.commands.InProcessCommands`、真实 `ArmTargetState`、真实 `ContactSafety` 及 C06 实际 `PARALLEL_GRIPPER_CFG`（`0–0.043 m`, `max_target_speed = 0.04 m/s`, `open/close_tolerance = 0.001 m`）的纯 CPU 宿主上，不另写回执状态机、不传 `note` 或 `only_owned_ids`、不碰运行时私有表、不读 `eval_target_pos_w`；17/17 项场景（含正常全程与 Codex 全部新增反例）全部通过。
     - **接口边界 1（128 容量回执淘汰）**：保留 120 Hz 公开 `submit_base_velocity(...)` 时，编排器复用 `exp18` R4 做法在每次 `step()` 后立即锁存活动命令回执、再下发下拍驻车速度，且捕获 `KeyError` 优雅中止（零崩溃、零误发微抬命令）。
     - **接口边界 2（混合所有权取消限制）**：公共 `cancel_commands()` 为全局取消且不按 `command_id` 过滤；当发生外部接管（`superseded`）时，编排器仅调 `stop_base()` 并停止推进，不调全局 `cancel_commands()`，避免误取消外部命令。
     - **接口边界 3（取消冻结指令 vs 滞后反馈收敛）**：实证 `alpha = 1.0` 时 `cancel_commands()` 后 5 步指令与反馈变化均为 `0.0 rad`；`alpha = 0.2` 时**指令严格冻结（`cmd_dq = 0.0 rad`）**，但测量反馈因取消瞬间存在跟踪滞后仍继续向冻结目标收敛（1 步 `0.004851 rad`，5 步 `0.016307 rad`），必须分列“旧命令停止推进 / 反馈收敛 / 实际物理停止”。
2. **夹爪持续监测证据来自哪里（方式 A vs 方式 B 与 `exp13` 只读对照）？**
   - **方式 A（接触后把位置目标改设为实测开度 `actual_g = 0.38`）不可取**：在 C06 `parallel` 配置（`0–0.043 m`, `0.04 m/s`）下，180 步闭合后 `_applied_target = 0.0`；改发 `g = 0.38` 后首步为 `executing`，需等待 **`50` 步（`0.4167 s`）**才 `succeeded`，且弹簧驱动位置误差 `|q_actual - q_applied|` 从 **`16.34 mm` 缩至 `0.00 mm`**，丧失持续夹紧余量。
   - **方式 B（沿用公开 `submit_gripper_target(0.0, timeout_s=None)` + 任务侧持续监测）为可行路线**：与只读复核的 `exp13` C02 物理日志一致（闭合末 `148/180` 步、微抬 `78/78`、抽出 `628/628`、外抬 `185/185`、保持 `240/240` 全程维持 `gripper_target = 0.0` 且双侧同接触目标，保持末实测开度 `0.6279`；仅作解析对照，不外推至 C06 杯子）。方式 B 在第 `56` 步确认接触阻挡并保留 `16.34 mm` 压紧误差、零 `timed_out`，绝不把 `target_generated` 当作 `succeeded`，并从闭合至保持**逐拍监测**三项独立信号：① `active_pairs` 左右平行指同时接触同一非背景实体（明确标注为**仿真特有路径身份证据，不等同于受力或指垫力传感器**）；② 闭合阶段开度进展与连续 `15` 步稳定（拦截无进展、单侧接触与仅末拍 1 步瞬时接触）；③ 持物全程防闭空（`g > 0.05`）与持续双侧接触（拦截微抬后接触丢失，无论开度是否跌至 `0.01`）。正常结束或中止均不擅自松爪；缺少在线观测则缺证停止。
3. **简化轨迹全量核验改变了什么？**
   - **消除了 `21B2` 的三项核验缺口，不改变两条路径均被拒绝下发的结论**：
     - 完整保留所有转折航点与阶段端点（`skipped_via_points = 0`，修复了 `21B2` 均匀抽样跳过 `29`/`27` 个内部转折点的问题），直接对真实 `ArmTargetState` 生成的全量 120 Hz 命令序列（`0035`: `2,343` 步 / `19.525 s`；`0037`: `2,082` 步 / `17.350 s`）逐点核验关节舒适限位、37 静障、自碰、19D 底盘、两段开度、B2 全机器人球模型与三段持物联合盒 15 轴 SAT，精确复现微抬联合盒直接重叠 **`126/127`（`0035`）** 与 **`120/121`（`0037`）**，抽出 `0/749` / `0/562`，外抬 `0/270` / `0/262`；
     - 联合盒与球模型每步扫掠膨胀半径改由相邻 120 Hz 步间实际最大世界位移推导（最大盒角步进：`0035` 为 `0.6025 / 0.9338 / 0.7728 mm`，`0037` 为 `0.6631 / 1.2655 / 0.8172 mm`，`0` 个区间 `> 4 mm`），替代固定 `2 mm` 常数，并明确标注仅代表 120 Hz 离散采样步与局部膨胀核验结果、不宣称严格连续时间无碰撞证明；
     - 彻底删除硬编码 `original_vetos_preserved = True`，改由纯数据驱动函数 `derive_verdict_from_audit()` 综合生成裁决：因联合盒微抬直接重叠不得被较弱状态覆盖，`0035` 与 `0037` 均由原先仅按球模型标注的 `INSUFFICIENT_EVIDENCE` 升级为更严格且如实的 **`CONFIRMED_CONFLICT`**（同时显式保留全部 `46` / `47` 条未知、不一致、扫掠与直接重叠否决）；同一入口绑定的原计划与简化计划共 4 份送入 `21C1` 公共编排器均 **零下发**；
     - 拆报时间：`0035` 命令生成 `19.525 s` / 合成含预开闭合保持执行 `22.31 s`（`alpha=1.0`）或 `28.01 s` 估算（`alpha=0.2`）；`0037` 命令生成 `17.350 s` / 合成执行 `20.20 s`（`alpha=1.0`）或 `25.30 s` 估算（`alpha=0.2`），严禁当作真实物理实测时长。
4. **地图顺序差异是否改变路径裁决？**
   - **不改变 `0037` 简化轨迹的总体安全裁决，但会显著改变局部不一致计数，故坚持原定 `O→F1` 正式绑定顺序且绝不择优换序。**
   - 复算已有两图（`orig_O_to_F1` vs `orig_F1_to_O`）：`84,672` 个有效观测格零翻转，`10,814` 格距离变化（`> 1 mm` 共 `10,518` 格，最大 `100.0 mm`），`3,849` 格局部可信标签翻转；共同可信 `55,067` 格中零占据翻转。
   - 全部 4 个 `ESDF <= 0` 占据翻转格位于货架后缘 `z = 575 mm` 处（`[45,42,15]`、`[46,38,15]`、`[46,39,15]`、`[46,40,15]`），在 `O→F1` 为 `-0.0 mm`（可信）、在 `F1→O` 为 `+70.71 ~ +100.0 mm`（不一致），均远离 `0037` 轨迹（距夹指球心 `>= 50.93 mm`、持物中心 `>= 58.98 mm`、腕部球心 `>= 112.71 mm`）。
   - 固定 `0037` 全量 120 Hz 简化轨迹与联合盒对比两图：**总体裁决同为 `CONFIRMED_CONFLICT` + `INSUFFICIENT_EVIDENCE`**，联合盒直接重叠均为 `120` 步（命中同一 2 格 `[40,46,11]`、`[42,45,11]`）、扫掠重叠均为 `46` 步、未知均为 `945` 步，夹指/腕部/臂身/持物球的直接冲突、扫掠与未知差值全为 **`0`**；但 `F1→O` 下局部不一致计数明显升高（夹指 `+1,128`、腕部 `+734`、持物球 `+434`、联合盒 `+57` 步）。另注：`21B3` 报告的边界额外排除像素数仅为世界坐标 `x/z` 阈值几何估算，非独立真值标签。

## 问题、对照与判据

1. **纯 CPU 源码数学对照（无 `torch` 依赖处理）**：本机纯 CPU `python3` 环境未安装 `torch`，`ParallelGripperTargetCpuMirror` 逐行复现 `mobile_manipulator/control/gripper_target.py` L38–60 的 `PARALLEL_GRIPPER_CFG`（`0–0.043 m`, `0.04 m/s`）限速与 `ContactSafety` 交互逻辑，单步数值误差 `0.0 m`（`< 1e-15`），精确复现首步归一化增量 `0.007751937984` 与改目标 `0.38` 需 `50` 步。
2. **闭环步序与故障拦截判据**：每拍严格按 `step() -> 立即锁存回执（捕获 KeyError）-> 读安全/反馈/接触/在线观测并校验非有限值、漂移、失抓 -> 决定下条命令` 执行，确保接管步漂移或回执缺失时 `4_micro_lift` 零发令。
3. **全量 120 Hz 核验与反序隔离判据**：严禁均匀抽样跨转折连线；严禁硬编码裁决布尔值；`orig_F1_to_O` 仅作只读隔离诊断，严禁替换正式已绑定的 `orig_O_to_F1`。

## 配置、版本、数据划分与预算

- **代码与基线**：分支 `research/active-view-ppo`，`HEAD = 6839a1d`（零 Git 写操作）；改前快照存于 `generated/experiments/exp21_offline_exec_prep/20261224_203500_exp21c_public_exec_and_verify/pre_edit_snapshot/`（11 份文件）；`21A`/`21B` 原 Python 脚本与单测、公共 `mobile_manipulator/` 源码、旧报告与 7 份历史冻结归档零修改。
- **算力与预算**：100% 纯 CPU 离线（`CUDA_VISIBLE_DEVICES=""`），全套 `21C1 + 21C2 + 21C3` 单次端到端运行耗时 `57 s`，零 Isaac、零 GPU。

## 样本、分母、结果与异常

### 1. `21C1` 真实公共接口 17 项场景验收表（`17/17` 全部通过）

| 用例 ID | 注入条件 / 测试目标 | 结果 | 关键证据 (`aborted_stage` / `ml_cmds` / `reason`) |
| :--- | :--- | :---: | :--- |
| `C01_normal_public_parallel_methodB` | 方式 B (`target=0.0, timeout_s=None`) + 120 Hz 驻车全程 | **通过** (`completed=True`) | `close_cmd` 诚实保持 `target_generated`，不擅自松爪，零超时 |
| `C02_nan_base_pose_init` | 底盘初态 `x=NaN` | **拦截** (`0` 指令) | `PRE_DISPATCH_GATE`：`nonfinite_runtime_initial_base_pose_w` |
| `C03_nan_online_lift_and_x` | 保持期在线高度与最前沿 `NaN` | **中止** (`7_hold_2s`) | `nonfinite_online_hold_observation(dz=nan,max_x=nan)` |
| `C04_micro_lift_contact_loss_drop_001` | 微抬期失抓（接触丢失 + `g=0.01`，目标轨仍假装正常） | **中止** (`4_micro_lift`) | `wp_1/3_holding_gripper_closed_empty_slip(g=0.0100)` |
| `C04b_micro_lift_contact_loss_only_g_unchanged` | 微抬期仅双侧接触丢失（`g` 假装停在 `0.38`） | **中止** (`4_micro_lift`) | `wp_1/3_holding_bilateral_contact_lost(left=[],right=[])` |
| `C05_handover_step_drift_30mm_zero_micro_lift` | 闭合确认精确当步（第 56 步）漂移 `30 mm` | **当步中止** (`ml_cmds=0`) | `3_closing`：`base_drift_exceeded(30.00mm)`，零发出微抬 |
| `C06_handover_receipt_keyerror_no_crash_zero_micro_lift` | 闭合确认精确当步（第 56 步）查询回执 `KeyError` | **优雅中止** (`ml_cmds=0`) | `3_closing`：`command_receipt_missing_or_evicted`，不崩溃零微抬 |
| `C07_live_reverify_false_empty_reasons` | 实时复核返回 `(False, [])` | **拦截** (`0` 指令) | `PRE_DISPATCH_GATE`：`live_reverify_rejected(unspecified_false...)` |
| `C08_one_tick_transient_contact_only` | 闭合阶段仅末拍 1 步瞬时双侧接触 | **中止** (`ml_cmds=0`) | `3_closing`：连续接触窗不足（`0 < 15`） |
| `C09_close_no_motion_stuck` | 闭合卡死停在 `0.6977` | **中止** (`ml_cmds=0`) | `3_closing`：`close_no_motion_progress` |
| `C10_close_empty_to_2mm` | 闭空至 `g <= 0.05` | **中止** (`ml_cmds=0`) | `3_closing`：`close_empty_target_lost`，不盲抬不松爪 |
| `C11_close_unilateral_contact_only` | 仅左指单侧接触 | **中止** (`ml_cmds=0`) | `3_closing`：`close_unilateral_or_unstable_contact` |
| `C12_hold_reentry_x_102m` | 保持期目标回入货架 `x=1.02 m` | **中止** (`7_hold_2s`) | `hold_object_reentered_shelf(max_x=1.0605m>=0.90m)` |
| `C13_last_hold_step_drift_30mm` | 保持最后一步漂移 `30 mm` | **中止** (`7_hold_2s`) | `base_drift_exceeded(trans=30.00mm)` |
| `C14_missing_online_target_observation` | 缺在线目标观测 | **缺证停止** (`7_hold_2s`) | `insufficient_online_hold_observation` |
| `C15_contact_safety_stop_cmd_frozen` | `ContactSafety` 触发碰撞保护 | **安全停止** | `safety_stopped`，1/5 步指令与反馈变化均 `0.0 rad` |
| `C16_external_superseded_mixed_ownership` | 外部改写机械臂目标（混合所有权） | **安全退让** | `superseded`，`public_cancel_called=False`，不误取消外部命令 |

### 2. `21C2` 全量 120 Hz 简化重核与时间拆解对照表（`skipped_via_points = 0`）

| 路径 | 增量变化 / 120 Hz 总步数 | 命令生成时间 vs 合成执行时间（非物理实测） | 全量 120 Hz 最小静障 / 自碰 (mm) | 四口径抽出末出界净空 (柱/原/联/点 mm) | 联合盒 120 Hz 直接重叠 (微抬 / 抽出 / 外抬) | 步间最大盒角位移 (微抬 / 抽出 / 外抬 mm) | 数据驱动裁决 / 公共入口下发 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1v:0035` | `209 → 38` / `2,343` 步 | `19.525 s` / `22.31 s` (`α=1`) · `28.01 s` (`α=0.2`) | `9.491` / `207.204` | `45.10 / 44.90 / 42.56 / 42.56` | **`126/127`** (`[40,46,11]`) / `0/749` / `0/270` | `0.6025 / 0.9338 / 0.7728` (`0` 段 `>4mm`) | **`CONFIRMED_CONFLICT`** (`46` 否决) / **`0` 下发** |
| `2v:0037` | `209 → 34` / `2,082` 步 | `17.350 s` / `20.20 s` (`α=1`) · `25.30 s` (`α=0.2`) | `32.733` / `203.630` | `45.19 / 44.99 / 40.07 / 40.07` | **`120/121`** (`[40,46,11],[42,45,11]`) / `0/562` / `0/262` | `0.6631 / 1.2655 / 0.8172` (`0` 段 `>4mm`) | **`CONFIRMED_CONFLICT`** (`47` 否决) / **`0` 下发** |
| 合成绕障 120 Hz | DP `907` 步 vs 捷径 `307` 步 | — | DP `+139.124` / 捷径 **`-31.358`** | — | — | — | DP 通过 / **捷径穿障拦截** |

### 3. `21C3` 融合顺序差异（`orig_O_to_F1` vs `orig_F1_to_O`）对 `0037` 全量 120 Hz 路径影响

| 对比部位 / 指标 | `O→F1`（正式已绑定） | `F1→O`（仅隔离诊断） | 差值 (`F1→O` − `O→F1`) | 是否改变安全裁决 |
| :--- | :---: | :---: | :---: | :---: |
| 总体安全裁决 / 物理资格 | `CONFIRMED_CONFLICT` / `False` | `CONFIRMED_CONFLICT` / `False` | 无变化 | **否** |
| 联合盒 3 段直接重叠 / 步间扫掠 / 未知（步） | `120` / `46` / `945` | `120` / `46` / `945` | **`0` / `0` / `0`** | **否**（同命中 2 格） |
| 联合盒 3 段局部不一致（步） | `405` | `462` | **`+57`** | 不改总裁决，显顺序敏感 |
| 夹指球（直接 / 扫掠 / 未知 / 局部不一致） | `0` / `0` / `9,806` / `885` | `0` / `0` / `9,806` / `2,013` | `0 / 0 / 0` / **`+1,128`** | 不改总裁决 |
| 腕部球（直接 / 扫掠 / 未知 / 局部不一致） | `0` / `0` / `35,858` / `1,687` | `0` / `0` / `35,858` / `2,421` | `0 / 0 / 0` / **`+734`** | 不改总裁决 |
| 持物球（直接 / 扫掠 / 未知 / 局部不一致） | `0` / `0` / `5,046` / `628` | `0` / `0` / `5,046` / `1,062` | `0 / 0 / 0` / **`+434`** | 不改总裁决 |

- **可视化交付**：
  - [21C1 平行夹爪方式 A/B 与公开取消指令冻结 vs 滞后反馈收敛对照](../../../../generated/experiments/exp21_offline_exec_prep/20261224_203500_exp21c_public_exec_and_verify/viz/exp21c1_parallel_closure_and_cancel_lag.png)
  - [21C2 全量 120 Hz 时长拆解与 21C3 融合顺序影响对照](../../../../generated/experiments/exp21_offline_exec_prep/20261224_203500_exp21c_public_exec_and_verify/viz/exp21c2_c3_full_120hz_and_order_impact.png)

## 复现命令与原始证据

- **完整复现命令**：见 [COMMAND.md](../../../../launch/experiments/exp21_offline_exec_prep/COMMAND.md) 第 7–9 节。
- **正式冻结归档**：`generated/experiments/exp21_offline_exec_prep/20261224_203500_exp21c_public_exec_and_verify/`（含 `21c1_public_parallel_exec_report.json`、`21c2_full_simplified_verify_report.json`、`21c3_order_impact_report.json`、`21c_complete_report.json`、`input_manifest.json`、`output_manifest.json`、`pre_edit_snapshot/` 与 `manifest.sha256`）。
- **实验侧新增代码与测试**：
  - [exp21c1_public_parallel_executor.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21c1_public_parallel_executor.py)
  - [exp21c2_full_simplified_verify.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21c2_full_simplified_verify.py)
  - [exp21c3_order_impact_check.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21c3_order_impact_check.py)
  - [run_exp21c_pipeline.py](../../../../launch/experiments/exp21_offline_exec_prep/run_exp21c_pipeline.py)
  - [test_exp21c_public_exec_and_verify.py](../../../../tests/perception/test_exp21c_public_exec_and_verify.py)

## 复核状态与遗留问题

- **复核状态**：待 Codex 独立技术复核；尚未自行启用任何假设或启动 Isaac Sim。
- **下一次单幕物理验收预案（严格区分两类安全口径，详见归档内 `21c_complete_report.json`）**：
  1. **口径 A — 受控单目标已知静态场景（C06 物理闭环验收范围）**：
     - 显式前提：已知 `exp04_rack35_mixed` 37 静障盒 + 19D 固定底盘 6 形状外部静态校验、无额外未建模动态障碍、单目标单幕；显式声明机械臂后段（`link1–link4`）与底盘 100% 位于局部 B2 盒外且腕部近距/相机后方无传感覆盖，如实记录边界残余体素（不以默认掩膜外扩消除）。
     - 执行闭环：同幕新鲜采集 `O -> F1`（禁复放旧 F1 或旧轨迹）→ 预测分割 → 本体过滤 → `O→F1` 顺序 B2 建图 → 候选 → 完整规划 → 固定 DP 简化（`0.015 / 0.12 rad`）→ 全量 120 Hz 无跳步独立重核（含 19D 底盘、两段开度、联合盒步间位移 SAT）→ 凭证绑定；仅当 Codex 书面批准受控特许条件（全量 120 Hz 已知静障/自碰/底盘零冲突且如实记录 B2 边界状态）方可进入物理执行，且绝不标称为全传感自主通过。
     - 保护与实测指标：全程开启 `ContactSafety`、120 Hz 公开驻车（`20 mm / 3°` 硬中止）、方式 B 持续闭合（`submit_gripper_target(0.0, timeout_s=None)` + 1.5 s 闭合期限 + 连续 15 步双侧同物体接触确认 + 全持物阶段逐拍双侧接触与 `g > 0.05` 防闭空监测），以真实物理接触建立、摩擦滑移、抽出出界与 2 s 保持作为核心实测项；异常中止时仅在独占控制下调用 `cancel_commands`，并保持爪态不擅自松爪。
  2. **口径 B — 全传感自主安全口径（当前仍缺条件）**：
     - 仍缺：① 腕部/夹指盲区主动补观与后臂/底盘外部传感（广角深度或 3D LiDAR，对齐实车 MID360）；② 真实在线目标出界/抬升估计器（受控单幕仿真中若无在线视觉跟踪器，须将物理出界/抬升归入事后评测而非在线决策）；③ 真实指尖力/触觉信号（现有 `active_pairs` 为仿真特有碰撞对身份，不等同于夹持力）；④ 三维几何一致性手段消除微抬边界残余体素而不依赖二维膨胀；⑤ 公共侧按 `command_id` 细粒度取消与连续多航点无停顿跟踪接口（当前实验侧可在不改公共源码下以固定简化先行单幕验收）。
