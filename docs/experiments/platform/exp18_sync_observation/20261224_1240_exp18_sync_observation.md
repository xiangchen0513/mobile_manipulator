# exp18 合法初态接口、同步采集漏洞闭环与 C06 单幕纯观察实测

2026-12-24 · platform · exp18_sync_observation · Q2 · Q3 · Q12 · 待复核

## 结论与边界

**本轮已完成 18A 同步采集四类反例闭环、NPZ 回读防伪强绑定贯通真实下游路径及授权范围内的 `SimulationRuntime` 实例级合法初态接口；并在通过 18B 全场景离线前置核验后，执行了唯一一次授权的无头 C06 纯观察 Isaac Sim 仿真。该次仿真直接实证了“首个受控物理步前”与“C06 `reset()` 后”机械臂已合法落于 `SV_front_mid`（误差 `9.54e-9 rad`、速度 `0.0`、舒适裕度 `20.214°`），且全部 167 个连续物理步满足舒适限位（最小裕度 `17.004°`）、0 次意外接触、`contact_safety=NORMAL` 与 0 次重启；但因 18B 观察脚本的 `_wait_arm_settled()` 误用 PhysX TGS 报告的原始 `joint_vel <= 0.025 rad/s` 判稳（未复用仓库既有的有限差分窗口 `ptp` 判稳逻辑），在 `xarm_joint3` 持续 `-0.114 rad/s` 伪速度偏置下于步 167 触发 `settle_timeout` 中止，导致实采可信帧 `0/3`。严守任务书禁止重复启动 Isaac Sim 刷结果及 `18C.4` 禁止用合成帧/历史帧替代之规定，18C 单视 vs 双视对照标记为“未运行（缺真实新帧）”，本轮仅交付已验证通过的 18A、真实 18B 初态与 167 步中止原始证据及精确根因定位，恒标 `eligible_for_physical_submission=False`。**

- **18A（已通过：Codex 四类采集反例 + 四类 NPZ 篡改贯通真实下游路径 + 实例级合法初态接口）**：
  - **四类同步采集漏洞闭环**（[`sync_capture.py`](../../../../mobile_manipulator/perception/sync_capture.py)，`schema=exp18a_synchronized_observation_v2`）：明确分列 `time_pose_sync_verified`、`observation_usable` 与 `eligible_as_trusted_planning_start` 三层独立判定；显式拦截 `robot_state['valid']=False`、`robot_state['ready']=False`、`contact_safety` 缺失/`None`/`UNKNOWN`/非 `NORMAL`、`valid_depth` 全 `False`（必置 `observation_usable=False` 且拒为可信起点）、以及 `timestamp_sim_s` 为 `NaN`/`±Inf`（先验有限性再换算步数，不抛异常、输出结构化拒绝原因）；强制双指实测米制开度（`xarm_parallel_left_joint + xarm_parallel_right_joint + 0.002 m`），不混同归一化反馈。
  - **NPZ 落盘回读防伪并贯通真实下游路径**（[`sync_capture.py`](../../../../mobile_manipulator/perception/sync_capture.py) + [`offline_replay_safety_pipeline.py`](../../../../mobile_manipulator/evaluation/offline_replay_safety_pipeline.py)）：落盘时写入原始数组哈希表 `array_fingerprints`、`sync_arrays_binding_sha256` 与 `sync_record_sha256`；回读 `verify_synchronized_frame_npz_roundtrip()` 从原始数组重算全部哈希并重新执行 `validate_synchronized_frame_bundle()`。经 `load_replay_frame_readonly()` → `run_single_scene_offline_replay()` 实测，单字段修改（底盘偏 `2 mm`）、跨帧元数据互换、删除 `sync_meta_json`、以及“失败帧改布尔为 True 并重算外层 SHA-256”四类伪造均在回读与下游回放入口全线拦截为 `STATUS_INPUT_INVALID`、`data_matched=False`、`env_depth_integration_allowed_any=False`（`14/14` 契约矩阵通过）；旧格式历史 NPZ 仍保留 `legacy_unverified_sync` 历史证据等级，不被冒充为已核验同步帧。
  - **最小授权 `SimulationRuntime` 实例级合法初态接口**（[`runtime.py`](../../../../mobile_manipulator/sim/runtime.py)）：仅在 `RuntimeOptions` 末尾追加可选参数 `initial_arm_q=None`（默认 `None` 完全保持既有 `ARM_CONTROL_CFG` 行为）；非空时严格校验 6 轴弧度有限性与硬/舒适限位（零裁剪、越界即抛 `ValueError`），构造实例私有 `ArmControlCfg` 与深拷贝 `ArticulationCfg` 副本（不修改全局 `ARM_CONTROL_CFG` 与 `MOBILE_MANIPULATOR_CFG`），在 `__init__` 与 `reset()` 复用冻结 `apply_configured_arm_initial_state()` 且零跳过断言。经 AST 静态校验，除 `__init__` 与 `reset` 外其余 25 个 `SimulationRuntime` 方法及 12 个冻结核心方法 AST 哈希零变化；41 项 CPU 单元与集成测试（`-O -B`）全部通过。
- **18B（部分实证通过，但在采集 F0 前中止；实采帧 `0/3`）**：
  - **全场景离线前置核验通过**：[`precheck_18b_c06.py`](../../../../launch/experiments/exp18_sync_observation/precheck_18b_c06.py) 使用完整静态夹具（`37` 个）+ 完整动态对象（`20` 个，含 `ycb_025_mug`）在 `0.088 m` 与 `0.086 m` 满张开双指几何下核验 Stage A 初始建场（`base=(0,0,0)`：`ext=317.54 mm, self=215.41 mm`）与 Stage B C06 重置（`base=(0.28,0,0)`：`SV_front_mid` `ext=90.81 mm, mug=118.30 mm, margin=20.214°`；`comfort_via` `ext=336.12 mm, margin=20.0°`；优选左侧斜视 `O = 15g_left_oblique_top0` `ext=143.14 mm, mug=297.00 mm, margin=3.0°`），全部 4 段往返过渡无碰撞且舒适限位全通（`blockers=0`）。
  - **唯一一次无头纯观察 Isaac Sim 实测结论**：
    1. **合法初态已从首个受控步前实证成立**：`runtime.__init__` 后首个受控步前与 `C06 reset()` 后双点实读 `default_joint_pos`、`arm_home`、`arm_command`、`cached_position_targets`、PhysX `dof_positions` 与 `dof_position_targets` 8 项缓冲全部一致，`max_initial_error_rad = 9.54e-9 rad`、`max_initial_velocity_rad_s = 0.0`、`comfort_margin = 20.214°`；
    2. **连续 167 个物理步安全与静止性全部正常**：连续步号 `[1..167]` 无缺漏、无 `reset`、全程舒适限位内（最小裕度 `17.004°`）、最大底盘漂移 `2.094 mm / 0.0135°`、双指开度稳定 `0.088 m`、严格接触审计完整（`audit_gap_count=0`，`contact_safety=NORMAL` 全程成立，0 次意外接触）；
    3. **真实中止点与精确根因**：步 47 完成重力稳定进入 `settle_F0_SV_front_mid` 后，120 个等待步（步 `48..167`）内位置误差全程 `<= 0.00600 rad (0.344°)`（末步 `0.00288 rad / 0.165°`，远低于 `0.015 rad` 阈值），但 PhysX TGS 隐式驱动在重力悬臂 HOLD 下对 `xarm_joint3` 持续输出恒负伪速度（120 步 0 次变号，末 30 步均值 `-0.11373 rad/s`，时间积分 `-0.027515 rad` 为同期真实角位移 `-0.000069 rad` 的 **`398.8` 倍**，真实有限差分速度仅 `<= 0.00432 rad/s`）；`run_18b_sync_observe_c06_isaac.py::_wait_arm_settled()` 误用 raw `joint_vel <= 0.025 rad/s` 判稳而未复用仓库已有 [`active_view/experiment.py`](../../../../mobile_manipulator/tasks/active_view/experiment.py)（第 89–95 行明确注释 PhysX TGS HOLD 存在 `joint_vel` 伪速度，应改用位置误差 + 有限差分窗口 `ptp`），因此在采集 F0 前即于步 167 触发 `settle_timeout` 中止。离线事后按仓库既有 `active_view` 参数（`tol=0.01 rad, win=24 steps (0.20 s), ptp<=0.002 rad`）复算该 167 步真实数据，于**步 111** 即可判定稳定（早于超时 56 步）。
- **18C（未运行，严守 `18C.4` 诚实阻塞边界）**：
  - 因 18B 仅执行唯一一次授权仿真且于 F0 采集前中止，未取得真实 `F0 / O / F1` 新帧；按任务书 `18C.4` 要求，**未运行**单视 `[F1]` vs 双视 `[O, F1]` 对照与独立双视重规划，**未使用**合成帧或历史旧帧替代，亦**未重复** exp17 整批 GPU 实验；已交付完整 `18C` 入口脚本、离线根因诊断 JSON、14/14 18A 真实下游契约核验矩阵与 4 面板诊断可视化图。

## 问题、对照与判据

承接 [exp17 独立复核与四类采集反例](../../../reviews/2026-12/20261224_1203_exp17_fresh_replan.md) 与 [exp18 正式任务书](../../../handoffs/2026-12/20261224_1203_gemini_exp18_sync_observation.md)，本轮聚焦三个明确判据：

1. **18A 同步采集防伪与合法初态判据**：
   - Codex 指出的 4 类采集反例（`valid=False`、`ready=False`、`contact_safety` 缺失/`UNKNOWN`、`valid_depth` 全 `False`、`timestamp=NaN/±Inf`）及 4 类 NPZ 落盘篡改（单字段改值、跨帧换元数据、缺同步元数据、失败帧改成功并重算外层 SHA）必须全部在 `sync_capture` 与真实下游回放入口被拦截；
   - `SimulationRuntime` 实例级 `initial_arm_q` 必须默认零行为变更、拒绝非法/越舒适限位输入（零裁剪）、不改全局配置、复用冻结 `apply_configured_arm_initial_state()` 且其他运行方法 AST 零变更。
2. **18B 单幕连续纯观察实测判据**：
   - 先通过包含全部静态夹具（`37`）与全部动态物体（`20`）的 Stage A + Stage B 全场景离线碰撞与舒适限位前置检查，且确认显存充足、无残留 Isaac 进程；
   - 仅执行**一次**授权无头纯观察仿真（固定底盘、零抓取、零 `snap_arm_q`、零重跑刷结果），完整落盘首个受控步前与 `reset()` 后双点初态实读、每物理步连续 JSONL、严格接触审计与真实采图/中止证据。
3. **18C 诚实对照与阻塞判据**：
   - 仅当取得真实可信 `O` 与 `F1` 帧时才执行单视 vs 双视 B2 同点迁移对照；若未取得真实新帧，依 `18C.4` 诚实标记未运行，禁止合成帧/历史帧冒充，仅交付离线可验证证据、失败原貌与精确阻塞位置。

## 配置、版本、数据划分与预算

- **Git 与冻结边界**：分支 `research/active-view-ppo`，HEAD 维持 `6839a1d`（零 Git 写操作）。`pre_edit_snapshot/` 完整归档 19 份改前目标与受保护文件及 `pre_edit_manifest.sha256`。经字节级逐一核对，13 份核心受保护文件（四份根目录长期研究文档、`control/arm_state.py`、`config/values/arm.yaml`、`config/arm_control_cfg.py`、`assets/mobile_manipulator_cfg.py`、`tasks/shelf_scenarios.py`、`tasks/grasp_executor_6dof.py`、`kinematics/chain.py`、`planning/curobo/grasp_planner.py`、`assets/parallel_gripper_usd_colliders.json`）及全部历史清单（`exp15`–`exp17`）保持 100% 字节一致。
- **硬件与执行环境**：个人笔记本 Intel i7-10875H / 16 GB RAM / NVIDIA GeForce RTX 2060（6,144 MiB，实验前后空闲均 `5,639 MiB`）：
  - `base_cpu`（`python3 -O -B`）：41 项单元/集成测试、18B 全场景前置检查、18C 离线审计与可视化；
  - `env_isaaclab`（Isaac Sim 4.5 无头单次运行，耗时约 `46 s`，退出码 `0`）：`--headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance`；运行结束后已核实零残留进程且显存完整释放。
- **受控场景与观察配置**：`C06_shelf_mug_handle_side`（`exp04_rack35_mixed`，`base=(0.28, 0.0, 0.0)`，满张开平行夹爪 `0.088 m`，目标观察序列 `F0(SV_front_mid) -> VIA_1(comfort_via) -> O(15g_left_oblique_top0) -> VIA_2(comfort_via) -> F1(SV_front_mid)`；`ycb_025_mug` 位姿仅用于离线前置核验与 `posthoc_only_sim_gt_state.json` 隔离记录，不输入在线感知或规划）。

## 样本、分母、结果与异常

### 1. 18A 同步采集反例与真实下游防伪契约核验（`14/14` 通过）

| 核验类别 | 样本用例 | 验证入口 | 期望结果 | 实测结果 |
|---|---|---|---|---|
| 正例 | `positive_valid_bundle` | `validate_synchronized_frame_bundle` | 三层全 `True` | 通过（`time_pose_sync=True, usable=True, trusted=True`） |
| Codex 反例 1a/1b | `valid=False` / `ready=False` | `validate_synchronized_frame_bundle` | 拒为可信起点 | 通过（均被 `planning_start_blockers` 拦截） |
| Codex 反例 2 | `contact_safety={'state':'UNKNOWN'}` / `None` | `validate_synchronized_frame_bundle` | 拒为可信起点 | 通过（显式要求 `state == 'NORMAL'`） |
| Codex 反例 3 | `valid_depth` 全 `False` | `validate_synchronized_frame_bundle` | `usable=False`, `trusted=False` | 通过（与 `time_pose_sync_verified` 解耦） |
| Codex 反例 4 | `timestamp_sim_s = NaN` / `+Inf` | `validate_synchronized_frame_bundle` | 无异常且拒为可信起点 | 通过（先验有限性再换算步数） |
| NPZ 正例贯通 | `npz_clean_roundtrip_and_downstream_replay` | `load_replay_frame_readonly` → `run_single_scene_offline_replay` | `roundtrip=True`, `LIMITED_OFFLINE_PASS`, `measured` 开度 | 通过（自动采用同步实测双指开度 `0.088 m`） |
| NPZ 篡改 A–D | 单字段改底盘 `2 mm` / 跨帧换 `sync_meta_json` / 删 `sync_meta_json` / 失败改成功且重算外层 SHA | `verify_synchronized_frame_npz_roundtrip` → `run_single_scene_offline_replay` | 全线拦截为 `STATUS_INPUT_INVALID`, `data_matched=False` | 4/4 全拦截（含重算 `validate_synchronized_frame_bundle` 捕获伪造布尔） |
| 旧格式兼容 | `legacy_historical_format_tier_preserved` | `load_replay_frame_readonly` | 保留 `legacy_unverified_sync` 且不冒充同步帧 | 通过（`sync_roundtrip_verified=False`） |

### 2. 18B 全场景前置核验与单次真实 Isaac Sim 初态/连续步实测

**双点合法初态实读核验（`SV_front_mid = [0.0361, -0.4475, -0.6146, 0.1031, -0.3641, -0.0911] rad`）**：

| 检查时机 | `sim_steps` / `reset_count` | 底盘位姿 `(x,y,yaw)` | 8 项缓冲一致性（default / home / cmd / target / PhysX） | `max_initial_error_rad` | `max_initial_velocity` | 舒适限位最小裕度 |
|---|---|---|---|---:|---:|---:|
| `runtime.__init__` 后（首个受控步前） | `0` / `0` | `(0.0, 0.0, 0.0)` | **8/8 一致 (`True`)** | `9.54e-9 rad` | `0.0 rad/s` | `20.214°` |
| `C06 reset()` 后（步 1 前） | `0` / `1` | `(0.28, 0.0, 0.0)` | **8/8 一致 (`True`)** | `9.54e-9 rad` | `0.0 rad/s` | `20.214°` |

**167 个连续物理步统计与 `settle_timeout` 根因量化（`steps 48..167`, `dt=8.333 ms`, `120 Hz`）**：

| 关节 | `settle_F0` 最大位置误差 | 120 步角位移极差 `ptp` | PhysX 报告 `|qd|` 中位数（变号次数） | 真实有限差分 `|dq/dt|` 中位数 | 末 30 步（`0.242 s`）真实位移 `Δq` | 末 30 步报告速度积分 `∫qd dt`（与真实比值） |
|---|---:|---:|---:|---:|---:|---:|
| `xarm_joint1` | `0.00007 rad` (`0.004°`) | `0.00014 rad` | `0.00182 rad/s` (`12`) | `0.00024 rad/s` | `+0.000002 rad` | `-0.000437 rad` (`-218.3x`) |
| `xarm_joint2` | `0.00557 rad` (`0.319°`) | `0.00665 rad` | `0.01919 rad/s` (`21`) | `0.02092 rad/s` | `-0.000185 rad` | `+0.000984 rad` (`-5.3x`) |
| **`xarm_joint3`** | **`0.00283 rad` (`0.162°`)** | **`0.00246 rad`** | **`0.11355 rad/s` (`0` 次变号)** | **`0.00744 rad/s`** | **`-0.000069 rad`** | **`-0.027515 rad` (`398.8x` 伪速度)** |
| `xarm_joint4` | `0.00177 rad` (`0.101°`) | `0.00152 rad` | `0.00630 rad/s` (`17`) | `0.00468 rad/s` | `-0.000046 rad` | `+0.000699 rad` (`-15.2x`) |
| `xarm_joint5` | `0.00600 rad` (`0.344°`) | `0.00687 rad` | `0.05708 rad/s` (`9`) | `0.02236 rad/s` | `-0.000194 rad` | `+0.012677 rad` (`-65.4x`) |
| `xarm_joint6` | `0.00187 rad` (`0.107°`) | `0.00192 rad` | `0.01370 rad/s` (`11`) | `0.00570 rad/s` | `+0.000063 rad` | `-0.003180 rad` (`-50.5x`) |

- **全程 167 步关键安全指标**：连续步号 `[1..167]`（`post_reset_gravity_settle=47` + `settle_F0_SV_front_mid=120`）、0 次后发 `reset`、全部步满足舒适限位（最小裕度 `17.004°`）、最大底盘漂移 `2.094 mm / 0.0135°`、夹爪开度 `0.087985–0.088000 m`、严格接触审计完整（`expected_wheel_ground=648`、`expected_target_support_floor=167`、`expected_non_target_scene_ground_rest=3,173`、**意外接触 `0` 次**、`contact_safety=NORMAL` 全程成立）；事后隔离记录 `ycb_025_mug` 重力稳定后位姿 `[1.050159, 0.000115, 0.540371] m` 稳定无倾倒。
- **离线事后判稳复算（非新仿真）**：对上述真实 167 步套用仓库既有 [`active_view/config.py`](../../../../mobile_manipulator/tasks/active_view/config.py) 与 [`active_view/experiment.py`](../../../../mobile_manipulator/tasks/active_view/experiment.py) 判稳规则（`tolerance_rad=0.01`, `stable_s=0.20 s / 24 steps`, `stable_range_rad=0.002 rad`），在**步 111**（`t=0.925 s`）即达稳（`pos_err=0.00244 rad = 0.140°`, `window_ptp=0.00182 rad = 0.104°`, 真实 `fd_vel_max=0.00828 rad/s`，但同期 PhysX 报告伪速度仍为 `0.10713 rad/s`）。

### 3. 18C 子任务状态划分（严格区分通过 / 中止 / 未测）

| 子任务 | 实际状态 | 说明 |
|---|---|---|
| `18A` 同步采集漏洞修复、NPZ 回读防伪与合法初态接口 | **通过** | 41/41 CPU 单元/集成测试与 14/14 真实下游契约矩阵全通过；双点真实 Isaac 初态实读一致 |
| `18B` C06 连续多视角同步采集（`F0 -> O -> F1`） | **中止（0/3 帧）** | 初态/舒适限位/接触均正常，但 `_wait_arm_settled()` 误用 raw `joint_vel` 于步 167 超时中止；严守规则未重跑 |
| `18C` 单视 `[F1]` vs 双视 `[O, F1]` 同点迁移与独立重规划 | **未测试** | 依 `18C.4` 缺真实新帧即停，禁用合成帧或历史旧帧替代 |

## 复现命令与原始证据

完整复现命令见 [`launch/experiments/exp18_sync_observation/COMMAND.md`](../../../../launch/experiments/exp18_sync_observation/COMMAND.md) 及仓库根 [`COMMAND.md`](../../../../COMMAND.md)。

- **时间戳归档目录**：`generated/experiments/exp18_sync_observation/20261224_121000_exp18_sync_observation/`
  - 改前快照与哈希：`pre_edit_snapshot/`、`pre_edit_snapshot/pre_edit_manifest.sha256`
  - 18B 全场景前置核验：`18b/18b_full_scene_precheck.json`
  - 18B 单次真实无头 Isaac 实测原貌：`18b/18b_sync_observation_report.json`、`18b/continuous_c06_observation_steps.jsonl`（167 行）、`18b/posthoc_only_sim_gt_state.json`、`logs/18b_isaac_observe.log`
  - 18C 离线阻塞审计与 18A 真实下游契约矩阵：`18c/18c_status_and_offline_audit.json`、`18c/18a_contract_verification_matrix.json`
  - 诊断可视化图：`viz/exp18_c06_initial_state_and_settle_diag.png`
  - 全部 41 项 CPU 单元/集成测试日志：`logs/unit_tests_41.log`
  - 修改清单与 SHA-256 归档校验：`changed_files_manifest.json`、`manifest.sha256`
- **新增/修改源码与脚本**：
  - 修改源码：[`mobile_manipulator/perception/sync_capture.py`](../../../../mobile_manipulator/perception/sync_capture.py)、[`mobile_manipulator/evaluation/offline_replay_safety_pipeline.py`](../../../../mobile_manipulator/evaluation/offline_replay_safety_pipeline.py)、[`mobile_manipulator/sim/runtime.py`](../../../../mobile_manipulator/sim/runtime.py)（最小授权修改）、[`tests/integration/test_modular_registry_and_switching.py`](../../../../tests/integration/test_modular_registry_and_switching.py)
  - 新增测试与入口：[`tests/perception/test_exp18_sync_capture_and_runtime_init.py`](../../../../tests/perception/test_exp18_sync_capture_and_runtime_init.py)、[`launch/experiments/exp18_sync_observation/precheck_18b_c06.py`](../../../../launch/experiments/exp18_sync_observation/precheck_18b_c06.py)、[`launch/experiments/exp18_sync_observation/run_18b_sync_observe_c06_isaac.py`](../../../../launch/experiments/exp18_sync_observation/run_18b_sync_observe_c06_isaac.py)、[`launch/experiments/exp18_sync_observation/run_18c_single_vs_dual_replay.py`](../../../../launch/experiments/exp18_sync_observation/run_18c_single_vs_dual_replay.py)、[`launch/experiments/exp18_sync_observation/worker_18c_stages.py`](../../../../launch/experiments/exp18_sync_observation/worker_18c_stages.py)、[`launch/experiments/exp18_sync_observation/COMMAND.md`](../../../../launch/experiments/exp18_sync_observation/COMMAND.md)

## 复核状态与遗留问题

- **复核状态**：待 Codex 独立技术复核；所有产出恒标 `eligible_for_physical_submission=False`。
- **当前剩余首阻（单一、清晰、可一行定位）**：
  1. `launch/experiments/exp18_sync_observation/run_18b_sync_observe_c06_isaac.py` 的 `_wait_arm_settled()` 使用 raw PhysX `joint_vel <= 0.025 rad/s` 判稳，与 PhysX TGS 悬臂 HOLD 伪速度（J3 `-0.114 rad/s`）冲突导致步 167 超时中止。**下一轮最小修复**：将该判稳逻辑替换为复用仓库既有的 `active_view/experiment.py:89-95` 位置误差 + 24 步（`0.20 s`）有限差分窗口 `ptp <= 0.002 rad` 判稳（且为保证归档与脚本代码完全一致，本轮故意保持已运行脚本原样未做未验证事后改动，待下一轮单次仿真授权时修改并实跑）。
  2. 完成上述修复并采得真实 `F0 / O / F1` 帧后，即可直接运行既有 18C 流水线验证单视 vs 双视 B2 安全证据迁移（补观是否真正消除 `seg=0` 指尖图内未知并降低掠射层板局部不一致）。
  3. 其余未纳入本轮的历史遗留问题（掠射层板 B2/B1 位点跳漏、后段连杆局部图外覆盖、抓姿生成召回与闭环物理抓取验收）继续按阶段推进。
