# exp21D 真实运行时适配、统一编译核验与单幕入口离线验收

2026-12-24 · platform · exp21_offline_exec_prep · Q4 · Q5 · Q12 · 待复核

## 结论与边界

本轮基础设施收尾严格遵循 [exp21D 正式任务书](../../../handoffs/2026-12/20261224_2108_gemini_exp21d.md) 与 [exp21C 独立复核及反例](../../../reviews/2026-12/20261224_2108_exp21c_runtime_gate.md)，首先在纯 CPU 环境逐项复现了 Codex 全部 3 份独立脚本（`probe.py`、`coverage.py`、`sat.py`），随后完成 `21D1`（真实 `SimulationRuntime` 接口薄适配）、`21D2`（统一计划编译、公共球体积全量核验与严苛闭环裁决）与 `21D3`（可复用单幕实验入口 CPU dry-run）。**全程严格纯 CPU 离线（`CUDA_VISIBLE_DEVICES=""`），零 Isaac Sim、零 GPU、零真实下发、零重采/重分/重规划/重建地图、零公共源码/执行器/控制保护/四份根目录长期文档/旧报告/历史冻结归档改动、零 Git 写操作（`HEAD = 6839a1d`）；全部产出维持 `eligible_for_physical_submission = False`、`physical_executed = None`、`physical_success = None`、`real_physics_steps_advanced = 0`。**

核心回答（对应任务书末段 4 项问题）：

1. **真实 `SimulationRuntime` 接口与规范计划格式能否走通？**
   - **可以在纯 CPU 真实接口形状替身（`StrictSimulationRuntimeCpuDouble`）上完整走通，且彻底消除自定义宿主字段与格式报错**（详见 [exp21d1_runtime_adapter_executor.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21d1_runtime_adapter_executor.py)）：
     - `SimulationRuntimeContractAdapter` 仅读取真实 `mobile_manipulator/sim/runtime.py` 暴露的公开接口：`step()` 返回轻量快照或 `None`（绝不当作 `robot_state`），随后独立读取 `robot_state()`（`base_position_world_m` + `base_quaternion_wxyz` 精确提取 2D 位姿、`valid`、`ready`、`reset_generation`、`timestamp_sim_s`、`contact_safety`、`arm_q`、`arm_target`、`gripper_actual`、`gripper_target`），从 `runtime.collision_observer.snapshot()` 读取 `active_pairs`/`event_sequence`，底层继续复用真实 `InProcessCommands`、`ArmTargetState`、`ContactSafety` 与 `PARALLEL_GRIPPER_CFG`（`0–0.043 m`, `0.04 m/s`），并由适配器独立统计实际下发与中止后命令数（不写死 `0`）。
     - 彻底移除对 `base_pose_w`、`collision_snapshot()`、`notify_sim_stage_for_fault_injection_only()`、`read_online_target_observation()` 的依赖；全部故障注入迁移至测试端钩子。
     - 保持方式 B（`submit_gripper_target(0.0, timeout_s=None)` + 任务侧持续监测）、120 Hz 公开驻车、当步回执锁存与独占控制边界；双指接触通过公共 `classify_contact` 区分碰撞体路径与物体实体根路径并跨步锁定单一实体。**13/13 项场景全部通过**（含 Codex `probe.py` 全部 4 类反例 `as_runtime`/`invalid`/`stop`/`switch`，以及双允许前缀换物 `Target -> Obj_mug2`、提前接触、单侧接触、两物歧义、`ContactSafety`、回执缺失 `KeyError`、`reset_generation` 跳变与无在线目标跟踪器缺证停止）；全部中止用例 `post_abort_commands_count = 0`。
     - 明确边界：仿真 `active_pairs` 接触实体路径仅作**仿真专用保护或事后评测，严禁用于类别识别，亦不等同于真实夹持力**；无法与预测目标建立关联时显式标注 `INSUFFICIENT_EVIDENCE_UNLINKED_TO_PREDICTED_TARGET`；无在线目标跟踪器时全传感模式在 `7_hold_2s` 缺证停止（`D1_02`），绝不把 FK 或夹爪接触冒充成功取出，本轮禁止启用受控例外。
2. **四份真实旧计划（`0035`/`0037` 原计划与简化计划）为何被拒绝？**
   - **全部 4 份真实旧计划已彻底消除 `21C2` 的格式与字段错误（`zero_format_errors = True`），在统一 `21D1` 执行入口均 `dispatched_commands_count = 0`，拒绝原因全部来自真实感知安全冲突与默认门控许可**：
     - 统一编译为合法 `exp21a_verified_execution_plan_v1`（`retract_mode = "shelf_extract"`, `shelf_front_edge_x_m = 0.90`, `verified_on_final_dispatched_waypoints = True`, `final_perception_b2_status = "CONFIRMED_CONFLICT"`, `canonical_payload_sha256` 规范化后原位复核），不再出现 `invalid_retract_mode`、`final_dispatched_waypoints_not_independently_verified`、`status=None` 或 `ext=None`；
     - 4 份计划经 `20D` 输入绑定、`20C` 预抓目标代理 + 进指掌部/点云检查 + **`3 mm` 自碰** + 微抬末支撑净空（`>= 3 mm`）+ 四口径出界（`+40.07 ~ +45.19 mm`）+ `120 mm` 外抬 + `19D` 底盘静态检查全部通过（`independent_geom_ok = True`，非硬编码），但在 B2 地图下均同时存在**确定性直接重叠**与**证据不足**：
       - 持物联合盒 15 轴精确 SAT + 步间扫掠微抬直接重叠：`0035` 原计划 `76/77`、简化 120 Hz **`126/127`**；`0037` 原计划 `76/77`、简化 120 Hz **`120/121`**（抽出与外抬均为 `0` 步重叠）；
       - 真实公共 `evaluate_spheres_against_esdf_volume` 全量核验（含两段开度 `0_pre_opening` / `3_closing` 与 5 个运动段）同时报告大量图外/未知/局部不一致体素（`has_b2_direct_conflict = True` 且 `has_b2_insufficient_evidence = True` 独立保留），叠加默认离线门控 `allowed_to_dispatch_in_mock_harness = False`，因此 `gate_errors` 精确且干净地仅包含：
         `perception_gate_blocked(status='CONFIRMED_CONFLICT')`、`permission_gate_forbids_dispatch`、`attestation_sphere_b2_blocked('CONFIRMED_CONFLICT')`、`attestation_forbids_dispatch`、`attestation_union_box_b2_direct_overlap(ml=126|120|76,ext=0)`。
3. **合法合成正例与全部失败/拒绝案例是否共用同一编译器、核验器与执行入口？**
   - **完全共用同一条入口**：[exp21d2_unified_compile_and_verify.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21d2_unified_compile_and_verify.py) 的 `compile_and_verify_unified_plan_21d2()`、`derive_verdict_strict_21d2()` 与 [exp21d1_runtime_adapter_executor.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21d1_runtime_adapter_executor.py) 的 `RuntimeAdaptedGraspExecutor21D1` 同时处理：
     - 4 份真实旧计划（`0035`/`0037` 原与简，零格式错拒绝、零下发）；
     - 1 份不依赖旧候选编号/索引/时间戳的合法合成正例（经同一编译器、同一公共球体积核验达到 `LIMITED_OFFLINE_PASS`、再进入同一 `21D1` 入口完成 `D1_01` 与全部 12 项故障拦截）；
     - 5 组单变量隔离探针（纯许可拒绝 `LIMITED_OFFLINE_PASS` + 仅许可报错；纯几何绕障捷径早停 `GEOMETRY_CONFLICT` + 显式列出 `4` 个未测段；纯 B2 占据体素注入 `CONFIRMED_CONFLICT` + `independent_geom_ok = True`；纯 B2 未知格注入 `INSUFFICIENT_EVIDENCE` + `has_direct = False`；`6` 项输入缺项/缺 SAT/缺开度 B2/缺部位/`NaN`/空字典全部 `INPUT_INVALID` 且 `independent_geom_ok = False`，以及伪早停无冲突同样判 `INPUT_INVALID`）。
4. **距离实际单幕物理验收还存在哪些具体阻塞？**
   - 详见下方「受控 C06 机械验证 vs 严格全传感自主」双栏表，归纳为 **5 项不可靠脚本绕过的具体阻塞**：
     1. **局部建图视域与腕部盲区硬限制**：当前 B2 地图仅 **`0.80 × 0.80 × 0.60 m`**，底盘与 `link1`–`link3` 100% 位于图外，`link4` 约 `57.7%–62.4%` 球心在图外（球体越界 `65.5%–68.9%`），`link6` 仍有 `291`/`580` 次球体积越界，且腕部/夹指存在局部未知与不一致体素（严禁将未知转自由）；
     2. **微抬联合盒与 B2 地图的真实直接冲突**：预测目标掩膜边缘微弱漏覆盖残留体素 `[40,46,11]`/`[42,45,11]` 与联合持物盒在微抬段产生 `126/127`（`0035`）、`120/121`（`0037`）步直接重叠，严禁靠二维盲目膨胀（`21B3` 已证会吞噬贴边邻物）或忽略直接重叠强行放行；
     3. **缺少真实在线目标跟踪器**：全传感模式下无法在线关联接触实体与预测目标，亦无法在线验证 `7_hold_2s` 阶段目标整体出界与抬升，目前只能缺证停止、仅支持事后评测；
     4. **未实测的真实环境切换与 PhysX 动力学接口**：`21D3` 已把 S1–S10 统一接成单幕入口（7/7 CPU dry-run 通过），但 S1/S9（`isaac_sim_python` 真实 PhysX 接触、摩擦滑移、惯性过冲、`ContactSafety` 实测）及 S2–S5（`env_vision_seg`/`env_nvblox`/`env_edgegrasp`/`env_curobo` 同幕串联与显存释放）尚未在真实 GPU/Isaac 会话中实测；
     5. **公共命令取消粒度边界**：`InProcessCommands.cancel_commands()` 为全局取消，在多调用方混合所有权下仍只能通过退让策略规避误杀。

## 问题、对照与判据

### 1. Codex `21C` 复核反例复现与闭环对照

| 复核脚本 / 漏洞 | 复现结果（本轮修复前） | `21D` 修正机制与验证结果 |
| :--- | :--- | :--- |
| `probe.py`：`derive_verdict` 缺段/缺 SAT | `per_segment={}` 判 `LIMITED_OFFLINE_PASS`；`SAT=None` 仅降级 `INSUFFICIENT_EVIDENCE` | `derive_verdict_strict_21d2` 严苛闭环：6 类缺项/非有限输入 + 伪早停无冲突全部判 **`INPUT_INVALID` 且 `independent_geom_ok=False`** |
| `probe.py`：`21C2` 4 计划格式错误 | 含 `invalid_retract_mode`、`final_dispatched_waypoints_not_independently_verified`、`status=None` | `compile_and_verify_unified_plan_21d2` 统一规范化载荷后原位重核，4 计划 `zero_format_errors=True`、`ext=0`、`dispatched=0` |
| `probe.py`：`as_runtime` / `invalid` / `stop` / `switch` | `as_runtime` 因缺 `base_pose_w` 拒发；`invalid` 误跑 2502 步；`stop` 抛 `TypeError`；`switch` 换物 `Obs_can` 误完成 | `SimulationRuntimeContractAdapter` + `RuntimeAdaptedGraspExecutor21D1` 全量修复，`D1_01`–`D1_13`（含双允许名换物 `Obj_mug2`）**13/13 通过** |
| `coverage.py`：球心 vs 公共球体积 & 地图口径 | 球心核验将 `0035` 预抓夹指错判 `24/32`（真实球体积仅 `11/32`）；地图实为 `0.80×0.80×0.60 m`；`link4` 半数图外、`link6` 球体 `291/578` 越界 | 全部 5 运动段 + 2 开度段改用真实公共 `evaluate_spheres_against_esdf_volume`（带步间扫掠），中心采样退为诊断；精确纠正地图尺寸、逐连杆球心/球体越界与公式估算时间口径 |

### 2. 口径纠正专项说明

1. **B2 局部地图真实尺寸**：`shape_xyz = (40, 40, 30)`、`voxel_size_m = 0.02 m`，真实物理尺寸为 **`0.80 × 0.80 × 0.60 m`**（纠正旧文 `0.8 × 0.8 × 0.8 m` 笔误）。
2. **`link4` / `link6` 球心与球体越界口径说明**：
   - 在真实公共 `evaluate_spheres_against_esdf_volume` 的三线性插值体素中心边界（`±0.39 m`，较外箱面 `±0.40 m` 内缩半体素以保证 8 邻域有效）及 120 Hz 步间扫掠膨胀下：
     - `0035` 简化（`2,343` 步 / `2,348` 段端点含重算，`base` 与 `link1`–`link3` 100% 图外）：`xarm_link4` 球心图外 **`16,257 / 28,176`（`57.7%`）**、球体图外 **`18,464 / 28,176`（`65.5%`）**；`xarm_link5` 球心图外 `6,969 / 28,176`、球体图外 `8,771 / 28,176`；`xarm_link6` 球心图外 `0 / 84,528`、球体图外 **`291 / 84,528`**；左右指球体图外均为 `0`。
     - `0037` 简化（`2,082` 步）：`xarm_link4` 球心图外 **`15,618 / 25,044`（`62.4%`）**、球体图外 **`17,251 / 25,044`（`68.9%`）**；`xarm_link5` 球心图外 `6,855 / 25,044`、球体图外 `8,674 / 25,044`；`xarm_link6` 球心图外 `284 / 75,132`（外箱面 `±0.40 m` 口径为 `0`，体素中心插值边界 `±0.39 m` 口径为 `284`）、球体图外 **`580 / 75,132`**（较无步间扫掠的 `578` 多 `2` 个边界扫掠球）；左右指球体图外均为 `0`。
3. **时间口径纠正**：`19.525 s`（`0035`, `2,343` 步）与 `17.350 s`（`0037`, `2,082` 步）仅为 `ArmTargetState` 120 Hz 离散命令生成时间；先前报告中约 `22–28 s` 的 `alpha=0.2` 数值属于纯公式估算，非真实物理实测。

## 配置、版本、数据划分与预算

- **基线与隔离**：Git 分支 `research/active-view-ppo`，`HEAD = 6839a1d`（零 Git 写操作）；改前快照位于 `generated/experiments/exp21_offline_exec_prep/20261224_211500_exp21d_runtime_and_entry/pre_edit_snapshot/`（16 份文件及 `pre_edit_manifest.json`）；全部公共源码、`21A`/`21B`/`21C` 既有脚本与单测、历史报告及 8 份历史冻结归档零修改。
- **算力与运行预算**：100% 纯 CPU 离线（`CUDA_VISIBLE_DEVICES=""`、`OPENBLAS_NUM_THREADS=1`），零 Isaac Sim、零 GPU；`run_exp21d_pipeline.py` 全量端到端（含 4 份真实计划全量公共球体积与 15 轴 SAT 重核 + 合成正例 + 13 项 `21D1` + 5 组单变量探针 + 7 条 `21D3` dry-run）总耗时 **`7 min 48 s`**（其中简化 `0035` 全量 120 Hz 公共球体积核验 `39.5 s`，简化 `0037` `26.6 s`）。
- **单幕入口实测预计资源与环境切换计划（`21D3` 记录，本轮未运行 GPU/Isaac）**：

| 阶段 | 真实执行环境 | 复用工作进程 / 入口 | 预估峰值显存 | 预估墙钟耗时 | 本轮 CPU dry-run 尚未验证的真实接口 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `S1_capture_sync_O_to_F1` | `isaac_sim_python` | `exp18/run_18b_sync_observe_c06_isaac.py` | ~3,200 MB | ~45.0 s | 真实 PhysX 渲染帧率、相机帧计数同步与驻车稳态 |
| `S2_predict_seg_and_robot_filter` | `env_vision_seg` | `exp18/worker_18c_stages.py::stage_seg` | ~1,100 MB | ~8.0 s | 新鲜渲染图上的 YOLOE broad 边缘掩膜与本体遮挡 |
| `S3_bind_O_to_F1_and_build_b2` | `env_nvblox` | `exp18/worker_18c_stages.py::stage_map_b2` | ~850 MB | ~4.5 s | 同幕新鲜深度经 `nvblox_torch` GPU 融合边界体素 |
| `S4_generate_grasp_candidates` | `env_edgegrasp` | `exp18/worker_18c_stages.py::stage_edgegrasp` | ~1,400 MB | ~12.0 s | 新鲜点云上的 EdgeGraspNet ckpt-180 召回与 15G 前筛 |
| `S5_full_grasp_plan` | `env_curobo` | `exp20/worker_20b_curobo_full_plan.py` | ~2,100 MB | ~35.0 s | 新候选上的 cuRobo 完整 7 段规划收敛与显存峰值 |
| `S6`–`S8` 简化/核验/门控 | `cpu_host_python` | `exp21b2` / `exp21d2` / `exp21b1` | 0 MB | ~35.1 s | 已在纯 CPU 实测 |
| `S9_execute_on_runtime_adapter` | `isaac_sim_python` | `exp21d1::RuntimeAdaptedGraspExecutor21D1` | ~3,200 MB | ~25.0 s | 真实 PhysX 接触建立、指垫滑移、惯性过冲、2 s 保持 |
| `S10_posthoc_evaluation` | `cpu_host_python` | `exp21d1::evaluate_episode_posthoc` | 0 MB | ~0.1 s | 真实仿真物体世界刚体位姿与邻物扰动回放 |

## 样本、分母、结果与异常

### 1. `21D1` 真实 `SimulationRuntime` 形状适配 13 项场景（`13/13` 通过）

| 用例 ID | 注入条件 / 目的 | 结果 | 步数 / 实际下发指令数 | 关键中止证据（全部 `post_abort = 0`） |
| :--- | :--- | :---: | :---: | :--- |
| `D1_01_normal_as_real_runtime_shape` | 仅真实接口字段 + 合成在线观测回调 | **通过** | `2613` / `2643` | 全程完成，实体锁定 `/World/Scene/Target`，`posthoc=True` |
| `D1_02_full_sensor_no_online_tracker_insufficient_stop` | 全传感无在线目标跟踪器 | **缺证停止** | `2374` / `2403` | `7_hold_2s`：`insufficient_online_target_tracker_cannot_verify_hold_in_full_sensor_mode` |
| `D1_03_codex_switch_entity_target_to_obs_can` | 微抬换物至 `Obs_can`（Codex `switch`） | **阻断** | `1300` / `1320` | `4_micro_lift`：`disallowed_finger_contact(entity=/World/Scene/Obs_can,category=OTHER)` |
| `D1_04_codex_invalid_valid_ready_false_cs_none` | `valid=False, ready=False, cs=None`（Codex `invalid`） | **门控拒发** | `0` / `0` | `PRE_DISPATCH_GATE`：`robot_state_invalid(valid=False)` |
| `D1_05_codex_step_returns_none_at_10` | 第 10 步 `step()` 返回 `None`（Codex `stop`） | **优雅中止** | `10` / `10` | `0_pre_opening`：`runtime_step_returned_none_stopped_or_closed`（零 `TypeError`） |
| `D1_06_step_raises_exception` | 第 15 步 `step()` 抛 `RuntimeError` | **优雅中止** | `16` / `16` | `0_pre_opening`：`runtime_step_exception(RuntimeError:injected_sim_step_crash)` |
| `D1_07_premature_contact_before_closing` | 预开阶段提前接触目标 | **当步阻断** | `26` / `26` | `0_pre_opening`：`premature_finger_contact_before_closing` |
| `D1_08_unilateral_contact_only` | 闭合期仅左指单侧接触 | **中止** | `1398` / `1418` | `3_closing`：`close_deadline_without_locked_bilateral_contact` |
| `D1_09_ambiguous_two_objects_contact` | 闭合期同时接触 `Target` 与 `Obj_mug2` | **当步阻断** | `1259` / `1278` | `3_closing`：`ambiguous_multi_object_finger_contact` |
| `D1_10_contact_safety_triggered` | `ContactSafety` 触发 `COLLISION_FAILURE` | **当步中止** | `30` / `30` | `0_pre_opening`：`gripper_command_safety_stopped(COLLISION_FAILURE)` |
| `D1_11_close_receipt_keyerror` | 闭合命令回执被淘汰 `KeyError` | **优雅中止** | `1268` / `1287` | `3_closing`：`command_receipt_missing_or_evicted(cmd_id=1238)` |
| `D1_12_reset_generation_jump_mid_run` | 运行中途 `reset_generation` 跳变 `0->1` | **当步阻断** | `20` / `20` | `0_pre_opening`：`unexpected_reset_generation_changed(0->1)` |
| `D1_13_switch_between_two_allowed_obj_entities` | 微抬换物至另一允许前缀物体 `Obj_mug2` | **实体锁阻断** | `1300` / `1320` | `4_micro_lift`：`holding_contact_entity_switched(Target->Obj_mug2)` |

### 2. `21D2` 四份真实旧计划统一重核与单变量隔离汇总

| 计划 / 探针 | 120 Hz 步数 / 生成耗时 | 联合盒微抬直接重叠 | 几何核验 | 最终裁决 | 零格式错 / 下发数 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0035` 原稠密（`single_view_F1`） | `12,540` / `104.5 s` | `76 / 77`（全航点+中点） | `True`（`+8.42 mm` 掌距，4 口径 `+42.56~+45.10 mm`） | `CONFIRMED_CONFLICT`（同时保留 `has_insuff=True`） | **零格式错** / **`0`** |
| `0035` 终版简化（全量 120 Hz） | `2,343` / `19.525 s` | **`126 / 127`**（抽出 `0/749`, 外抬 `0/270`） | `True`（`skipped_via=0`, `3 mm` 自碰通过） | `CONFIRMED_CONFLICT`（`has_direct=True, has_insuff=True`） | **零格式错** / **`0`** |
| `0037` 原稠密（`dual_view_O_F1`） | `12,540` / `104.5 s` | `76 / 77`（全航点+中点） | `True`（`+8.68 mm` 掌距，4 口径 `+40.07~+45.19 mm`） | `CONFIRMED_CONFLICT`（同时保留 `has_insuff=True`） | **零格式错** / **`0`** |
| `0037` 终版简化（全量 120 Hz） | `2,082` / `17.350 s` | **`120 / 121`**（抽出 `0/562`, 外抬 `0/262`） | `True`（`skipped_via=0`, `3 mm` 自碰通过） | `CONFIRMED_CONFLICT`（`has_direct=True, has_insuff=True`） | **零格式错** / **`0`** |
| 合法合成正例（同入口全量 120 Hz） | `2,277` / `18.975 s` | `0 / 125`（全图覆盖无冲突） | `True`（`+24.75 mm` 掌距，`+17.38 mm` 目标代理） | **`LIMITED_OFFLINE_PASS`** | **通过**（转入 `D1_01`–`D1_13`） |
| 探针 1：纯许可拒绝 | 同上 | `0 / 125` | `True` | `LIMITED_OFFLINE_PASS` | 仅许可错 / **`0`** |
| 探针 2：纯几何捷径穿柱早停 | 早停 | 未测（显式列出 4 段） | **`False`** | **`GEOMETRY_CONFLICT`** | `untested=4` 段 |
| 探针 3：纯 B2 直接占据注入 | 同上 | `> 0` | `True` | **`CONFIRMED_CONFLICT`** | `has_direct=True` |
| 探针 4：纯 B2 未知格注入 | 同上 | `0` | `True` | **`INSUFFICIENT_EVIDENCE`** | `has_direct=False, has_insuff=True` |
| 探针 5：6 项输入缺项/NaN + 伪早停 | — | — | **`False`** | 全部 **`INPUT_INVALID`** | 彻底堵死缺项误放 |

### 3. `21D3` 统一单幕入口 7 条 CPU dry-run（`7/7` 通过，真实物理步均 `= 0`）

- `E01_synth_full_chain_ok`：走通 S1–S10 全部 10 级流水线（`DRY_RUN_SYNTH_CHAIN_COMPLETED`，`posthoc_pass = True`，干跑耗时 `46.4 s`）；
- `E02_missing_f1_early_exit`：缺 `F1` 帧 -> S1 提前退出（`EARLY_EXIT_CAPTURE_INCOMPLETE`，`1/10`）；
- `E03_wrong_episode_run_id_early_exit`：错幕 `run_id` -> S1 提前退出（`EARLY_EXIT_WRONG_EPISODE_BINDING`，`1/10`）；
- `E04_planner_failed_early_exit`：规划失败 -> S5 提前退出（`EARLY_EXIT_PLANNER_FAILED`，`5/10`）；
- `E05_b2_conflict_blocked_early_exit`：B2 冲突 -> S8 门控阻断（`EARLY_EXIT_VERIFIER_BLOCKED_CONFIRMED_CONFLICT`，`8/10`，`dispatched = 0`）；
- `E06_runtime_abort_switch_entity`：运行时微抬换物 `Obs_can` -> S9 中止、S10 事后标失败（`EARLY_EXIT_RUNTIME_ABORT`，`10/10`）；
- `E07_full_sensor_no_online_tracker_stop`：全传感无在线跟踪器 -> S9 在 `7_hold_2s` 缺证停止、S10 标失败（`EARLY_EXIT_RUNTIME_ABORT`，`10/10`）。

### 4. 未来受控 C06 机械验证 vs 严格全传感自主口径分栏表（默认禁止物理运行）

| 维度 | 栏 A：未来受控 C06（已知静障、无活动邻物、单目标） | 栏 B：严格全传感自主安全口径 |
| :--- | :--- | :--- |
| **前置边界** | 已知 `exp04_rack35_mixed` 37 静障 + `19D` 固定底盘 6 形状静态检查；无活动邻物/未建模障碍；固定站位 `20 mm / 3°` 硬中止；**须 Codex 书面授权，结果严禁标称全传感自主** | 不依赖任何静态场景几何先验或仿真路径真值；全机碰撞体积须由真实传感地图覆盖并确认自由；严禁把未知转自由、删障碍或忽略直接重叠 |
| **可验证问题 / 当前缺失阻塞** | ① 固定规则简化轨迹（~34–38 增量）在真实 PhysX 下的动态跟踪与无静障碰撞；② 平行夹爪方式 B 对杯体接触建立、夹紧与微抬/抽出防滑移；③ `ContactSafety` 与 120 Hz 公开驻车全程稳态；④ S1–S10 多环境串联真实墙钟耗时与显存切换 | ① `0.80×0.80×0.60 m` 局部图外后臂/底盘需外部深度或 3D LiDAR 覆盖；② 腕部/夹指未知与不一致盲区需主动补观；③ 联合盒微抬直接重叠（`126/127`, `120/121`）需从三维点云分割/建图本源化解；④ 需真实在线目标跟踪器完成目标关联与保持期在线核验；⑤ 仿真接触对不等于真实指垫受力；⑥ `InProcessCommands` 缺细粒度按 ID 取消 |

### 5. 逐连杆球体积覆盖与单幕入口干跑可视化

![exp21D 逐连杆公共球体积覆盖与单幕入口 CPU dry-run](../../../../generated/experiments/exp21_offline_exec_prep/20261224_220000_exp21d_runtime_and_entry/viz/exp21d_volume_coverage_and_single_episode_dryrun.png)

## 复现命令与原始证据

完整复现命令见 [COMMAND.md](../../../../launch/experiments/exp21_offline_exec_prep/COMMAND.md) 第 10–12 节。核心命令：

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
# 1) 全套纯 CPU 单元测试（exp20 + exp21A + exp21B + exp21C + exp21D，共 26 项）
PYTHONPATH=. MPLCONFIGDIR=/tmp/mpl_exp21d OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B -m unittest -v \
    tests/perception/test_exp20_full_grasp_chain.py \
    tests/perception/test_exp21a_offline_exec_prep.py \
    tests/perception/test_exp21b_exec_and_map.py \
    tests/perception/test_exp21c_public_exec_and_verify.py \
    tests/perception/test_exp21d_runtime_and_entry.py

# 2) 一键复跑 exp21D 完整纯 CPU 管线（须用新时间戳目录）
OUT_DIR="generated/experiments/exp21_offline_exec_prep/$(date +%Y%m%d_%H%M%S)_exp21d_rerun"
PYTHONPATH=. MPLCONFIGDIR=/tmp/mpl_exp21d OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python3 -O -B launch/experiments/exp21_offline_exec_prep/run_exp21d_pipeline.py --out-dir "$OUT_DIR"

# 3) 只读归档清单与文档规范校验
(cd generated/experiments/exp21_offline_exec_prep/20261224_220000_exp21d_runtime_and_entry && sha256sum -c --quiet manifest.sha256)
python3 -B tools/manage_docs.py check
```

原始冻结归档（`eligible_for_physical_submission = False`）：
- 总报告：[21d_complete_report.json](../../../../generated/experiments/exp21_offline_exec_prep/20261224_220000_exp21d_runtime_and_entry/21d_complete_report.json)
- `21D1` 真实接口适配 13 项场景：[21d1_runtime_adapter_report.json](../../../../generated/experiments/exp21_offline_exec_prep/20261224_220000_exp21d_runtime_and_entry/21d1_runtime_adapter_report.json)
- `21D2` 统一编译、公共球体积与单变量隔离：[21d2_unified_compile_verify_report.json](../../../../generated/experiments/exp21_offline_exec_prep/20261224_220000_exp21d_runtime_and_entry/21d2_unified_compile_verify_report.json)
- `21D3` 统一单幕入口 7 条 CPU dry-run：[21d3_single_episode_dry_run_report.json](../../../../generated/experiments/exp21_offline_exec_prep/20261224_220000_exp21d_runtime_and_entry/21d3_single_episode_dry_run_report.json)
- 校验清单与改前快照：[manifest.sha256](../../../../generated/experiments/exp21_offline_exec_prep/20261224_220000_exp21d_runtime_and_entry/manifest.sha256) · [pre_edit_manifest.json](../../../../generated/experiments/exp21_offline_exec_prep/20261224_211500_exp21d_runtime_and_entry/pre_edit_snapshot/pre_edit_manifest.json)
- 新增实验代码与测试：[exp21d1_runtime_adapter_executor.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21d1_runtime_adapter_executor.py) · [exp21d2_unified_compile_and_verify.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21d2_unified_compile_and_verify.py) · [exp21d3_single_episode_entry.py](../../../../launch/experiments/exp21_offline_exec_prep/exp21d3_single_episode_entry.py) · [run_exp21d_pipeline.py](../../../../launch/experiments/exp21_offline_exec_prep/run_exp21d_pipeline.py) · [test_exp21d_runtime_and_entry.py](../../../../tests/perception/test_exp21d_runtime_and_entry.py)

## 复核状态与遗留问题

- **状态**：`待复核`（等待 Codex 独立技术评审，本轮完成即停，不启动 Isaac Sim 或单幕物理验收）。
- **已闭环**：Codex `21C` 复核提出的全部运行时形状、实体换物、空审计/缺 SAT 误判、4 份真实旧计划格式报错、球体积覆盖口径、地图尺寸与时间口径、单幕入口串接及双栏范围分离问题均已落地并经纯 CPU 自动化与单测验证。
- **遗留阻塞（待后续分阶段决策）**：见上文「栏 B」全部 6 项传感与执行边界；若后续经 Codex 书面批准开展「栏 A」受控单幕 C06 机械验证，仅需在 `21D3` 入口挂接真实 S1/S9 `isaac_sim_python` 与 S2–S5 GPU 进程并显式记录受控前提，严禁将其混称为全传感自主抓取通过。
