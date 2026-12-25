# exp21A 执行前离线准备、路径一致性与模拟保护验收

2026-12-24 · platform · exp21_offline_exec_prep · Q4 · Q5 · Q12 · 待复核

## 结论与边界

本轮纯 CPU 离线准备在 [exp20D 补验](../exp20_full_grasp_chain/20261224_1944_exp20d_recheck.md) 归档冻结并校验通过后开展，严格不启动 Isaac Sim、不调用 GPU、不改动公共核心源码/冻结执行器/控制保护/四份根目录长期文档及历史归档，于实验侧 `launch/experiments/exp21_offline_exec_prep/` 建立了“核验路径 = 最终待执行路径”的一致性契约、规范化内容摘要防线及纯内存模拟反馈状态机。**全程零真实指令下发，`offline_mock_replay_only = True`，`verifies_real_physics_tracking = False`，`eligible_for_physical_submission = False`，`physical_executed = None`，`physical_success = None`。**

核心结论：

1. **执行路径与核验路径在实验侧已实现强一致机制**：
   - 新增最小可执行计划格式 `exp21a_verified_execution_plan_v1`（[exp21a_exec_plan.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21a_exec_plan.py)），以完整稠密 `segments` 为基准，记录全部 8 个有序执行阶段（`0_pre_opening` → `1_free_to_pregrasp` → `2_approach_linear` → `3_closing` → `4_micro_lift` → `5_shelf_extract` → `6_post_lift` → `7_hold_2s`）、开度双单位（`mm` 与归一化 `g_cmd ∈ [0, 1]`）、插值规则、速度、站位、目标代理哈希、地图版本哈希与核验配置，并计算规范化内容摘要 `canonical_payload_sha256`。
   - 若启用航点压缩（`compressed_then_reverified`），强制**先生成最终折线、再独立重核该最终折线**并绑定最终哈希，严禁继承稠密路径通过标志；旧 `to_trajectory_plan_compatible()` 仅保留为离线诊断对照。货架模式仅接受 `shelf_extract` 且前沿 `0.90 m`，遇到未知模式或 `vertical` 直接拒绝、绝不回退。
2. **17/17 离线场景全通过（真实计划零下发 + 全故障中止零追加）**：
   - **真实 20D 冻结计划 `0035` 与 `0037`**：均因 `final_perception_b2_status = INSUFFICIENT_EVIDENCE` 与 `allowed_to_dispatch_in_mock_harness = False` 停在 `PRE_DISPATCH_GATE`，记录 **`dispatched_commands_count = 0`**，绝不强制改通过。
   - **合法合成夹具（显式标 `synthetic_fixture_offline_only`）**：在含门形绕障柱的合成场景下，完整稠密路径顺序走完 8/8 阶段（下发 `38` 条内存模拟指令，`post_abort_commands_count = 0`，`eligible_for_physical_submission = False`）；而先压缩再重核的同场景绕障反例在重核阶段检出穿障并被门禁拦截（`0` 指令下发）。
   - **四项篡改防线（改 1 航点 `+0.002 rad`、改开度、换地图哈希、未知 `shelf_horizontal` 且重算摘要）**：全部在门禁处拦截，**`0` 指令下发**。
   - **九项运行期异常与保护验证**：复用公共 `ContactSafety`、`validate_arm_target`、`compute_base_hold_velocity_body` 与 `InProcessCommands` 回执语义，明确修复旧执行器“将 `target_generated` 视作 `succeeded`”的缺陷（`S08` 拦截 `err = 0.0754 rad`），并在超时、人工取消、底盘漂移（`28 mm > 20 mm`）、接触保护（`CONTACT_HOLD`）、回执淘汰（`KeyError`）、外部覆盖（`superseded`）、闭空（`g = 0.010 < 0.06`）及 2 s 保持滑落（`dz = 0.030 m < 0.10 m`）全部中止场景中实现 **`post_abort_commands_count = 0`**。
3. **普通离线回放的明确边界**：本轮仅验证实验侧数据结构、哈希一致性、阶段状态机与异常中止逻辑，**不验证真实 PhysX 动力学跟踪、夹爪接触力/摩擦、物体滑移或 2 s 物理保持**，且**尚未修改公共 `execute_grasp_6dof`**，故当前仍不能直接进入物理验收。

## 问题、对照与判据

1. **要解决的接口断层**：exp20 暴露了公共 `execute_grasp_6dof` 丢弃 `95%` 预抓航点、未知模式静默回退 `vertical` 以及将 `target_generated` 与 `succeeded` 混在同一分支的三大风险。本轮在纯 CPU 实验侧先行验证最小执行契约与状态机语义，再由独立复核决定下一轮公共侧薄适配方案。
2. **核心判据**：（a）真实 `0035`/`0037` 必须 `dispatched = False` 且 `dispatched_commands_count = 0`；（b）任何路径/开度/地图/模式篡改与压缩穿障反例必须零下发；（c）`target_generated` 严禁算到位；（d）一切异常中止后 `post_abort_commands_count == 0`。

## 配置、版本、数据划分与预算

- **基线与隔离**：分支 `research/active-view-ppo`，`HEAD = 6839a1d`；纯 CPU 离线（AST 锁死零 `isaacsim` / `omni` / `isaaclab` 导入），零 GPU、零真实指令下发、公共源码零改动。
- **前置依赖核验**：启动前强制校验 `generated/experiments/exp20_full_grasp_chain/20261224_192500_exp20d_recheck/manifest.sha256`（11 项全通过）。

## 样本、分母、结果与异常

### 1. exp21A 17 项离线执行准备场景结果表

| 场景 ID | 预期行为 | 是否下发 (命令数) | 停止阶段 | 实际中止 / 门禁原因 | 止后追加动作 | 验收 |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: |
| `S01_real_si_0035_blocked_at_permission_gate` | 门禁零下发 | 否 (`0`) | `PRE_DISPATCH_GATE` | `perception_gate_blocked('INSUFFICIENT_EVIDENCE')` | `0` | 通过 |
| `S01_real_du_0037_blocked_at_permission_gate` | 门禁零下发 | 否 (`0`) | `PRE_DISPATCH_GATE` | `perception_gate_blocked('INSUFFICIENT_EVIDENCE')` | `0` | 通过 |
| `S02_synth_dense_valid_all_8_stages` | 合成夹具 8/8 阶段 | 是 (`38`) | 无（8/8 完成） | 无（`eligible_for_physical_submission=False`） | `0` | 通过 |
| `S03_compressed_avoidance_reverify_blocks_dispatch` | 门禁零下发 | 否 (`0`) | `PRE_DISPATCH_GATE` | `final_independent_geometry_audit_failed` | `0` | 通过 |
| `S04_tamper_single_waypoint_0002rad` | 门禁零下发 | 否 (`0`) | `PRE_DISPATCH_GATE` | `canonical_payload_sha256_mismatch` | `0` | 通过 |
| `S05_tamper_opening_value` | 门禁零下发 | 否 (`0`) | `PRE_DISPATCH_GATE` | `canonical_payload_sha256_mismatch` + `opening_step_gt_2mm` | `0` | 通过 |
| `S06_tamper_map_version_hash` | 门禁零下发 | 否 (`0`) | `PRE_DISPATCH_GATE` | `canonical_payload_sha256_mismatch` + `runtime_map_mismatch` | `0` | 通过 |
| `S07_invalid_retract_mode_no_vertical_fallback` | 门禁零下发 | 否 (`0`) | `PRE_DISPATCH_GATE` | `invalid_retract_mode_refused_no_vertical_fallback('shelf_horizontal')` | `0` | 通过 |
| `S08_fault_target_generated_not_reached` | 故障中止零追加 | 是 (`3`) | `1_free_to_pregrasp` | `wp_1/20_target_generated_not_actually_reached(err=0.0754rad)` | **`0`** | 通过 |
| `S09_fault_timeout` | 故障中止零追加 | 是 (`23`) | `2_approach_linear` | `wp_1/4_command_timed_out(simulation_timeout)` | **`0`** | 通过 |
| `S10_fault_cancel` | 故障中止零追加 | 是 (`3`) | `1_free_to_pregrasp` | `wp_1/20_command_cancelled(injected_operator_cancel)` | **`0`** | 通过 |
| `S11_fault_base_drift_28mm` | 故障中止零追加 | 是 (`31`) | `5_shelf_extract` | `wp_1/5_base_drift_exceeded(trans=28.00mm,yaw=0.00deg)` | **`0`** | 通过 |
| `S12_fault_contact_safety_stop` | 故障中止零追加 | 是 (`28`) | `4_micro_lift` | `wp_1/3_contact_safety_stop` | **`0`** | 通过 |
| `S13_fault_receipt_evicted` | 故障中止零追加 | 是 (`23`) | `2_approach_linear` | `wp_1/4_receipt_evicted('command_receipt_evicted(cmd_id=22)')` | **`0`** | 通过 |
| `S14_fault_superseded` | 故障中止零追加 | 是 (`31`) | `5_shelf_extract` | `wp_1/5_command_superseded(controller_target_replaced)` | **`0`** | 通过 |
| `S15_fault_target_lost_empty_close` | 故障中止零追加 | 是 (`27`) | `3_closing` | `target_lost_gripper_closed_empty(g=0.010)` | **`0`** | 通过 |
| `S16_fault_target_lost_hold_slip` | 故障中止零追加 | 是 (`38`) | `7_hold_2s` | `target_lost_slipped_during_2s_hold(dz=0.030m)` | **`0`** | 通过 |

- **可视化**：[exp21a_offline_exec_gate_and_fault_matrix.png](../../../../generated/experiments/exp21_offline_exec_prep/20261224_193500_exp21a_offline_prep/viz/exp21a_offline_exec_gate_and_fault_matrix.png)。

### 2. 进入下一轮单幕在线验证（`exp21B`）仍缺条件与盲区补证边界

1. **旧 `F1` 严禁直接复放**：旧幕冻结 `F1` 文件与 `exp20` 离线轨迹不得直接作为新幕下发依据；新幕必须基于当幕新鲜同步采图（同幕同代同帧号 `robot_state + camera_frame`）实时完成分割、本体过滤、建图、抓姿、完整规划与 20D/21A 同口径核验并绑定摘要。
2. **区分同幕在线证据与受控仿真假设**：
   - *同幕在线证据*：新鲜同步 RGB-D + 机器人态、当幕 B2 ESDF 与目标点云、当幕完整 5 运动段及对最终待下发航点表的独立未裁剪 OBB + 联合外接盒 + B2 核验。
   - *受控仿真显式假设*：已知 `exp04_rack35_mixed` 37 静障盒、固定单站位电子驻车（`20 mm / 3°` 限值）、单目标受控范围（严禁推广为“场景清空”通用假设），以及全程开启 `ContactSafety` 保护。
3. **腕部与后臂盲区可用补证手段及局限**：
   - *增加腕部多视角主动补观*：显著提高夹指与抽出通道自由覆盖，但受腕部相机视场几何限制仍无法覆盖机械臂后段与底盘周界。
   - *增配底盘外部广角深度 / 3D LiDAR（与实车 MID360 对齐）*：可补齐图外后臂与底盘 360° 动态障碍感知，但引入外参标定、时间同步与稀疏分辨率误差。
   - *已知静态结构精确 OBB + 扫掠走廊分层声明*：对已知货架与固定底盘可给精确几何证明，但绝不可探测未知动态障碍，必须限定于显式声明的受控静障实验协议。
4. **物理验收前四项必做缺口**：（a）获授权后在公共侧提供消费已核验完整航点表的薄执行入口（消除 95% 航点丢弃、`target_generated` 误判及 `vertical` 回退）；（b）将 `exp19D` 底盘外碰/自碰分离与 `exp20D` 严格绑定合入公共核验器；（c）确认首批单幕仿真对腕部/后臂未知区的准入策略；（d）明确闭合阶段阻挡停止与 2 mm 失抓安全退回规则。

## 复现命令与原始证据

- 复现命令：[COMMAND.md](../../../../launch/experiments/exp21_offline_exec_prep/COMMAND.md)
- 新增实验代码与定向测试（公共源码零修改）：
  - [exp21a_exec_plan.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21a_exec_plan.py)
  - [exp21a_mock_runtime.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21a_mock_runtime.py)
  - [run_exp21a_offline_prep.py](../../../../launch/experiments/exp21_offline_exec_prep/run_exp21a_offline_prep.py)
  - [test_exp21a_offline_exec_prep.py](../../../../tests/perception/test_exp21a_offline_exec_prep.py)
- 冻结归档目录：`generated/experiments/exp21_offline_exec_prep/20261224_193500_exp21a_offline_prep/`
  - 总报告与可视化：[21a_offline_exec_prep_report.json](../../../../generated/experiments/exp21_offline_exec_prep/20261224_193500_exp21a_offline_prep/21a_offline_exec_prep_report.json)、[exp21a_offline_exec_gate_and_fault_matrix.png](../../../../generated/experiments/exp21_offline_exec_prep/20261224_193500_exp21a_offline_prep/viz/exp21a_offline_exec_gate_and_fault_matrix.png)
  - 编译计划与状态轨迹记录：`plans/`（3 份 JSON）、`traces/`（12 份 JSON）
  - 清单与哈希：[input_manifest.json](../../../../generated/experiments/exp21_offline_exec_prep/20261224_193500_exp21a_offline_prep/input_manifest.json)、[output_manifest.json](../../../../generated/experiments/exp21_offline_exec_prep/20261224_193500_exp21a_offline_prep/output_manifest.json)、[manifest.sha256](../../../../generated/experiments/exp21_offline_exec_prep/20261224_193500_exp21a_offline_prep/manifest.sha256)

## 复核状态与遗留问题

- **状态**：**待复核**（等待 Codex 独立技术复核；到此停止，未启动任何 Isaac 物理仿真）。
- **遗留问题**：公共执行器与公共核验器尚未合入本轮实验侧机制；真实物理接触、跟踪、滑移与 2 s 保持及腕部/后臂未知区补证策略仍待下轮评审决议。
