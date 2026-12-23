# exp13 抓姿前筛、接触审计、历史影响与候选库身份勘误

2026-12-22 · platform · exp13_refactor_regression · Q3 · Q4 · Q5 · Q12 · 待独立复核

## 结论与边界

本勘误对应[独立评审报告](../../../reviews/2026-12/20261222_1652_exp12_exp13_independent.md)与[离线证据修正任务书](../../../handoffs/2026-12/20261222_1653_gemini_offline_evidence_fixes.md)，对[exp13 首轮回归报告](20261222_1616_refactor_regression_audit.md)中的四项失真结论与接口缺口完成纯 CPU 离线修正、逐候选明细复算及针对性回归验证：

1. **P0 · 13B/C 抓姿可行性与 C06 多站位归因更正**：原 `run_13c_multibase_and_store.py` 与 `pipeline.py::_run_full_plan` 在显式指定 `candidate_index=0` 时绕过了 L1 夹宽（80.0 mm 上限）与在线夹爪-目标/邻物前筛，直接强送底层 `GraspPlanner6D.plan()`。复核证实：C06 多站位 `ctr_0001` 夹宽 `80.833 mm > 80.0 mm` 且进近双指提前碰撞目标（4 视 `UnifiedLocalEnvironment` 4731 点 / `MultiViewSceneFusion` 56 点，两种翻转均被拒绝）。因此 C06 与 C10 多站位 `1v–4v` 在原 `offcenter_analytical` 生成器下**常规送规数与可提交物理执行数均为 `0`**；原 `v1` 侧移站位（`y=-0.14 m`，`flip=True`，TCP 误差 `1.873 mm / 0.453°`）仅为**指定索引后端诊断解**，不得计入常规可提交统计，更不能得出底盘侧移收益结论。
2. **P0 · 13C 候选库身份防串用**：强化 `GraspCandidateStore` 本体不可变校验与非法翻转评价拦截。同一 `candidate_id` 下篡改 `is_offline_probe`、`pregrasp_opening_m`、`allowed_flips`、`views_used`、`n_views_used`、`obs_base_pose_w`、`source_subbranch` 或 `scene_name` 的 9 组反例全部触发 `ValueError` 拒收；未授权翻转评价亦被拒收；合成 `physx_pass` 探针标签经默认查询与 `save()`/`load()` 往返均零串入普通候选；兼容只读加载历史 `exp06_batch3/candidate_store`（`11,545` 候选 / `11,557` 评价）。
3. **P0 · 13D 接触审计勘误与纯离线验证**：保留 `13d_isaac_smoke_v3` 公共执行器 `execute_grasp_6dof` 完成 C02 物理取出与 2 s 保持的证据，但**撤回原“零意外接触”结论并更正为 `unknown`、受力遥测更正为 `not_recorded`**（原脚本第 428 行误读不存在的 `classification` 键且仅做 20 Hz 计数抽样）。新增纯离线 `StrictPhaseContactRecorder`，按真实 `ContactObservation.snapshot()`（`pair`/`category`/`policy`/`recent_events`/`event_sequence`）完成 10 组全边界合成测试，逐物理步明细均可独立复算。
4. **P1 · 13A/13F 输入一致性与动态历史审计修正**：修复 `pipeline.py::_prepare_cached_generator_params` 允许调用方同传倒序 `expected_views` 或偏置 `expected_base_pose_w` 绕过校验的问题（覆盖 `grasp_generation` 与 `full_plan` 两入口）；重写 `run_13a_history_audit.py` 取消全部硬编码结论并分开统计源码调用点、可追溯运行与归档字段完整度（6 批次：`not_using_entry=2`、`evidence_consistent=2`、`confirmed_mismatch=0`、`insufficient_records=2`），临时注入错配与缺记录均证实分类与 `historical_errata_required` 随输入真实翻转；修正 `run_13f_branch_warmstart_and_cwd.py` 正确读取 `camera_metrology.status=='ok'` 并区分缺缓存与未测的网络缺权重。

**严格边界（本轮未测与禁止项）**：全程纯 CPU 离线执行；**未启动 Isaac Sim**、未运行 GPU 网络/训练/RL、未连接 ROS 或真机、未修改冻结执行器 `execute_grasp_6dof`、控制保护、夹宽上限（80 mm）、机器人资产、`CarNav`、`third_party/` 或四份根目录长期文档。配套 `exp12` 量测请求修正见 [exp12 量测请求勘误](../exp12_real_offline/20261222_1736_metrology_request_errata.md)。

## 问题、对照与判据

### 1. 抓姿可行性 9 阶段严格分层（严禁将后端 `valid=True` 等同于可提交）

| 阶段 | 含义 | 本轮判定与隔离要求 |
|---|---|---|
| 1. 原始生成 | 生成器输出 `GraspCandidateProposal` | 仅表提案产出，不含夹爪或碰撞验证 |
| 2. 夹爪适配 | `GripperFrameAdapter.adapt()` 坐标/单位/约定转换 | 仅保证 `adapted_ok=True`，不含 L1/碰撞 |
| 3. L1 几何 | `check_geometry_applicable()`（含 80.0 mm 夹宽上限） | 超 80 mm 必须在前筛拦截 |
| 4. 在线夹爪-目标/邻物前筛 | `check_adapted_grasp_online_collisions()` | 掌部碰目标、进近双指早碰、闭合扫掠碰邻物必须拦截，并收窄 `allowed_flips` |
| 5. IK 可行 | 进入预算后 6-DoF IK 求得有效 `q_grasp` | 仅对前筛通过且进入 `k_plan_budget` 的候选统计 |
| 6. 完整运动规划通过 | `GraspPlanner6D.plan()` 全段轨迹求解成功 | 指定索引强送规划器所得 `backend_plan_valid` 单列，不计入常规可提交 |
| 7. 独立 15 轴 OBB 审计 | `pregrasp`/`approach`/`closing`/`extract` + `held_object_checked` 全通过 | 缺持物代理不得静默放行 |
| 8. 可提交物理执行 | 1–7 全部通过且选用 `flipped_180` 位于在线前筛允许集合内 | `pipeline.py` `full_plan` 显式输出 `eligible_for_physical_submission` 与 `submission_blocking_reasons` |
| 9. 实际物理执行成功 | Isaac PhysX 真实执行并通过 7 层成功判据 | 纯离线审计中统一留空 `None`（`full_plan` 输出 `physical_executed=False`） |

### 2. 13D 接触审计判据

- 禁止将 `contact_safety == 'NORMAL'` 等同于严格零意外接触：`ContactPolicy.evaluate()` 对 `EntityRole.OBJECT` 返回 `shared_stop=False, base_filter=False`，故进近夹指早碰、掌部（`xarm_link6`）碰目标、机械臂（`xarm_link4`）碰活动邻物及抽出阶段持物拖底均不会触发 `contact_safety` 停止，但 `StrictPhaseContactRecorder` 须全部判 `strict_zero_unexpected_contact='fail'`。
- 严格区分：持续接触步数（`active_pairs` 逐物理步计数）、同一步起止瞬态事件（仅现于 `recent_events` 新序号而不在步末 `active_pairs`）、去重后的唯一接触事件，以及非零接触力/冲量（未提供时记 `force_telemetry_status='not_recorded'`，严禁与接触事件混用）。
- 任意字段缺失（缺 `category`/`policy`/`event_type`）、跳步抽样、事件序号断层溢出、未知阶段或未知路径类别均记录 `audit_gaps` 并令 `audit_complete=False`，在未检出明确意外接触时强制判 `strict_zero_unexpected_contact='unknown'`（严禁判 `pass`）。

## 配置、版本、数据划分与预算

- **基线提交与快照保护**：本地仓库 `HEAD = 76b410c`（重构前只读备份，本轮未做任何 Git 写操作）。修改受哈希保护文件前已建立并核验独立源码快照 `generated/experiments/exp13_refactor_regression/src_snapshot_20261222_1510_exp13_validation/`（相对历史清单 `40/40 OK`）。
- **本轮修改的源码与脚本**：
  - 核心模块：`mobile_manipulator/modules/pipeline.py`、`mobile_manipulator/grasping/candidate_store.py`、`mobile_manipulator/evaluation/contact_audit.py`
  - 审计与验证脚本：`launch/experiments/exp13_refactor_regression/run_13bc_gating_and_store_audit.py`（新增）、`launch/experiments/exp13_refactor_regression/run_13d_offline_contact_audit.py`（新增）、`launch/experiments/exp13_refactor_regression/run_13a_history_audit.py`（动态重构）、`launch/experiments/exp13_refactor_regression/run_13f_branch_warmstart_and_cwd.py`（字段与缺缓存/缺权重分列修正）
  - 针对性测试：`tests/integration/test_exp13_input_consistency_and_regression.py`、`tests/grasping/test_exp13_candidate_store_and_multibase.py`、`tests/integration/test_exp13_offline_contact_audit.py`（新增）
- **数据来源与预算（严格沿用原参数，未调任何阈值）**：
  - 双视回放 `generated/experiments/exp04_batch1_diag/obs_replay_v1/`（`C02`/`C08`/`C10`，`n_views=2`，`k_plan_budget=16`，`rm4d=None`）
  - 多站位回放 `generated/experiments/exp06_batch3/multibase_replay_v1/`（`C06`/`C10`，`1v..4v` 前缀，`offcenter_analytical`，`k_plan_budget=12`，`rm4d=None`）
  - 历史只读缓存 `generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json` 与 `generated/experiments/exp06_batch3/candidate_store`

## 样本、分母、结果与异常

### 1. 修正前 vs 修正后反例对照表

| 编号 | 反例描述 | 修正前行为（`pre_fix_repro/`） | 修正后行为（本轮实测） |
|---|---|---|---|
| CE-13A-1 | 倒序缓存同时指定倒序 `expected_views`（生成与指定规划） | `pipeline.py` 沿用调用方 `expected_views`，放行返回 150 条候选 | 两入口均抛 `ModuleConfigError: Conflicting expected_views...` 拦截 |
| CE-13A-2 | `run_13a_history_audit.py` 硬编码 `evidence_consistent` / `historical_errata_required=False` | 缺 `view_names` 旧缓存标一致；注入错配/缺记录无法改变结论 | 实库标 `insufficient_records=2`；注入错配翻转 `errata_required=True`，注入缺记录翻转 `insufficient_records=1` |
| CE-13B/C-1 | C06 `ctr_0001`（`80.833 mm` + 进近撞目标）强送 `full_plan` / `run_13c` | `v1` 后端 `valid=True` 被直接呈现，未拦截 L1/在线碰撞 | `l1_geometry_ok=False`、`online_collision_check.ok=False`、`eligible_for_physical_submission=False`、`direct_index_bypassed_prefilter=True` |
| CE-13C-2 | 候选库同 `candidate_id` 篡改探针/预开口/翻转/观测来源 | `add_candidate` 静默覆盖旧本体，旧 `physx_pass` 可串入新候选 | 9/9 本体篡改与非法翻转评价全部抛 `ValueError`；`save()/load()` 往返 `physx_pass` 零串用 |
| CE-13D-1 | `run_13d_isaac_smoke.py:428` 误读 `classification` 键判意外接触 | 任意 `robot_object` 均因缺失 `classification` 判 `unexpected=False` | 撤回历史零意外接触（记 `unknown`）；`StrictPhaseContactRecorder` 在真实 `pair/category/policy` 下 10/10 合成场景精确判定 |
| CE-13F-1 | 仓外 CLI 脚本读取 `r6.get('metrology')` 与混称缺缓存/缺权重 | `metrology_status: null`，缺缓存记为 `missing_cache_or_weight` | 正确读取 `camera_metrology.status='ok'`（2 ROI / 1 线段）；缺权重显式标 `untested_in_cpu_base_env` |

### 2. exp13B/C 常规四阶段汇总表（由逐候选明细独立复算，与 `evaluate_proposals_four_stages` 100% 吻合）

| 试验标识 | 对照角色 | 原始生成 | 适配通过 | L1 通过 | 在线碰撞通过 | 前筛通过 | 进入规划 | IK 可行 | 规划通过 | 4 段 OBB 通过 | 可提交物理执行 | 实际物理执行 | 前筛失败归因 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `C02_2v_offcenter_pos` | 正对照 | 38 | 38 | 38 | 38 | 38 | 16 | 8 | 8 | 8 | **8** | `None` | `{}` |
| `C08_2v_edgegrasp_cached_pos` | 正对照（缓存） | 150 | 150 | 150 | 122 | 122 | 16 | 1 | 1 | 1 | **1** | `None` | `finger_early:23, palm:5` |
| `C08_2v_offcenter_neg` | 负对照 | 2 | 2 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | **0** | `None` | `L1:grasp_width_80.8mm_exceeds_80mm: 2` |
| `C10_2v_offcenter_neg` | 负对照 | 18 | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | **0** | `None` | `col:closing_hits_obstacle: 18` |
| `C06_multibase_1v_offcenter` | 多站位前缀 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** | `None` | `L1:grasp_width_80.9mm_exceeds_80mm: 2` |
| `C06_multibase_2v_offcenter` | 多站位前缀 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** | `None` | `L1:grasp_width_80.9mm_exceeds_80mm: 2` |
| `C06_multibase_3v_offcenter` | 多站位前缀 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** | `None` | `L1:grasp_width_80.9mm_exceeds_80mm: 2` |
| `C06_multibase_4v_offcenter` | 多站位前缀 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** | `None` | `L1:grasp_width_80.8mm_exceeds_80mm: 2` |
| `C10_multibase_1v..4v_offcenter` (各前缀) | 多站位前缀 | 18 | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | **0** | `None` | `col:closing_hits_obstacle: 18` |

### 3. 单列诊断表（不计入常规可提交统计）：C06 `ctr_0001` 固定四视几何 × 4 站位 × 翻转设置

| 站位 | `base_pose_w` | 翻转设定 | 夹宽 (mm) | L1 通过 | 在线碰撞（进指点数） | 后端 `valid` | 后端阶段 / 误差 | 可提交物理执行 |
|---|---|---|---:|---|---|---|---|:---:|
| `v0` | `[0.28, 0.00, 0.0]` | `(F,T)` / `(F,)` / `(T,)` | 80.833 | `False` | `False` (`4731`) | `False` | `L2_ik` | **`False`** |
| `v1` | `[0.28, -0.14, 0.0]` | `(False,)` | 80.833 | `False` | `False` (`4731`) | `False` | `L2_ik` | **`False`** |
| `v1` | `[0.28, -0.14, 0.0]` | `(True,)` 与 `(False, True)` | 80.833 | `False` | `False` (`4731`) | **`True`** (`flip=True`) | `PASS` (`1.873 mm / 0.453°`) | **`False`** |
| `v2` | `[0.28, 0.14, 0.0]` | `(F,T)` / `(F,)` / `(T,)` | 80.833 | `False` | `False` (`4731`) | `False` | `L2_ik` | **`False`** |
| `v3` | `[0.38, -0.10, -0.18]` | `(F,T)` / `(F,)` / `(T,)` | 80.833 | `False` | `False` (`4731`) | `False` | `L2_ik` | **`False`** |

### 4. exp13D 历史 3 次冒烟证据边界与 10 组纯离线接触审计合成明细

- **历史 3 次冒烟核查**：
  - `13d_isaac_smoke`（v1）：建场开放桌面并在第二次复位后提前终止，未落盘 `open_table_episode` 或 `fatal_error`（归档精确异常记 `unknown`），未切场、未进入物理抓取。
  - `13d_isaac_smoke_v2`（v2）：开放桌面采图并保存 `open_table_rgbd.png`，随后在 `resolver.role(...)` 处 `AttributeError` 终止，未切场、未进入物理抓取。
  - `13d_isaac_smoke_v3`（v3）：完成开放桌面检查、同实例 `new_stage()` 切场至 `constrained_shelf_35` 及公共 `execute_grasp_6dof` 取出与 2 s 保持（`extracted_end_clearance_m=0.0404 m`、`hold_end_clearance_m=0.0410 m`、`hold_final_dz_m=0.1246 m`、`contact_safety_final_state='NORMAL'`）。**显式披露条件**：使用 `OracleSegmenter` 理想分割、`IdealSimBasePoseProvider` 理想底盘定位、双视采图后执行了 `reset_shelf_scenario` 整场复位、货架仅激活单目标 `box`（无活动邻物，`obstacle_mask_pixels=0`）、20 Hz 遥测（395 行 / 2365 步，间隔 6 步）缺失碰撞体路径对/阶段/`recent_events`/接触力，且旧脚本误读 `classification` 字段。**更正结论**：保留取出与保持证据，历史严格零意外接触修正为 **`unknown`**，接触力遥测记 **`not_recorded`**。
- **10 组纯离线合成场景（真实 `EntityRoleResolver` + `ContactPolicy` + `classify_contact` 快照，汇总与逐物理步明细 100% 复算一致）**：

| 场景 | 步数 | 审计完整 | `contact_safety` 全 NORMAL | 严格零意外接触 | 意外持续步数 | 意外瞬态事件 | 去重丢弃 | 受力遥测状态（非零/意外） |
|---|---:|---|---|---|---:|---:|---:|---|
| `S01_clean_nominal_support_and_clamp` | 8 | `True` | `True` | `pass` | 0 | 0 | 0 | `not_recorded` (`None`/`None`) |
| `S02_approach_early_finger_target_hit` | 1 | `True` | `True` | **`fail`** | 1 | 0 | 0 | `not_recorded` |
| `S03_palm_hits_target_normal_safety` | 1 | `True` | `True` | **`fail`** | 1 | 0 | 0 | `not_recorded` |
| `S04_arm_hits_neighbor_normal_safety` | 1 | `True` | `True` | **`fail`** | 1 | 0 | 0 | `not_recorded` |
| `S05_held_target_floor_drag_in_extract` | 1 | `True` | `True` | **`fail`** | 1 | 0 | 0 | `not_recorded` |
| `S06_same_step_transient_found_and_lost` | 1 | `True` | `True` | **`fail`** | 0 | **1** | 0 | `not_recorded` |
| `S07_sustained_multistep_and_duplicate_dedup` | 3 | `True` | `True` | `pass` | 0 | 0 | **4** | `not_recorded` |
| `S08_missing_fields_cannot_pass` | 1 | `False` | `True` | **`unknown`** | 0 | 0 | 0 | `not_recorded`（缺 `category/policy`） |
| `S09_subsampled_step_gap_and_sequence_overflow` | 2 | `False` | `True` | **`unknown`** | 0 | 0 | 0 | `not_recorded`（跳步+序号溢出） |
| `S10_force_separation_fixture_stop_and_unknown_pair` | 2 | `False` | `False` | **`fail`** | 1 | 0 | 0 | `recorded_all_steps` (`2`/`1`) |

### 5. exp13A 动态历史影响审计与注入灵敏度结果

- **实库三层分开统计（`exp06_batch3`–`exp11_module_check`）**：
  - 批次分母 `6`：`not_using_entry=2`（`exp09`, `exp10`）、`evidence_consistent=2`（`exp07`, `exp08`，仅默认全视角调用 `load_online_observation_case` 且无候选缓存）、`confirmed_mismatch=0`、`insufficient_records=2`（`exp06` 旧缓存 60/60 条缺 `view_names`；`exp11` 两份旧报告早于 `provenance.view_names` 落盘且脚本存在动态参数调用）。
  - 源码调用点分母 `81`：`not_using_entry=68`、`evidence_consistent=11`、`confirmed_mismatch=0`、`insufficient_records=2`。
  - 可追溯归档分母 `5`：`confirmed_mismatch=0`、`insufficient_records=5`（3 份 `exp06` 缓存 `case_id`/`n_views`/`base_pose_w` 零偏差但缺 `view_names`；2 份 `exp11` 报告等价检查全通过但缺 `provenance.view_names`）。
  - 动态建议：`historical_errata_required=False`，`errata_recommendation='no_confirmed_mismatch_but_incomplete_archive_records'`。
- **临时注入灵敏度验证**：
  - 干净合成基线：`evidence_consistent=1`、`historical_errata_required=False`、`all_verified_consistent_no_errata_required`。
  - 注入 1 条确认错配（倒序 `view_names` + 偏置 `base_pose_w`）：`confirmed_mismatch=1`、`historical_errata_required=True`、`errata_recommendation='errata_required_confirmed_mismatch'`。
  - 注入 1 条记录不足（删除 `view_names`）：`insufficient_records=1`、`unverifiable_archive_gaps_present=True`、`errata_recommendation='no_confirmed_mismatch_but_incomplete_archive_records'`。

## 复现命令与原始证据

- 命令入口：[exp13 复现命令](../../../../launch/experiments/exp13_refactor_regression/COMMAND.md)
- 本轮新运行目录：`generated/experiments/exp13_refactor_regression/20261222_1715_offline_errata_verify/`
  - `13bc_gating_and_store_audit.json`（逐候选 9 阶段明细、复算汇总、C06 单列诊断表、候选库隔离与 `exp06` 兼容审计）
  - `13d_offline_contact_audit.json`（历史 3 次冒烟核查、10 组合成接触明细、未来记录字段与停止条件）
  - `13a_history_audit_v2.json`（动态历史审计与注入灵敏度验证）
  - `13f_warmstart_and_cwd_v2.json`（修正 `camera_metrology` 读取与缺缓存/缺权重分列）
  - `pre_fix_repro/` 与 `post_fix_repro/`（Codex 只读探针修正前后对照输出）
  - `manifest.sha256`（本轮新增产物与源码校验清单）
- 历史快照：`generated/experiments/exp13_refactor_regression/src_snapshot_20261222_1510_exp13_validation/`（首轮清单 `40/40 OK`）
- 离线针对性单测：8 个测试模块共 **42/42 PASS**（纯 CPU，34.3 s）。

## 复核状态与遗留问题

- **复核状态**：待 Codex 独立技术评审复核；未启动任何新仿真或研究批次。
- **仍需下一阶段物理/多环境复验的事项**：
  1. **公共执行器阶段信号（待决）**：冻结公共执行器 `execute_grasp_6dof` 尚未对外提供逐物理步 `phase` 只读回调/属性，本轮按边界未修改执行器；下一阶段经评审批准后再挂载 `StrictPhaseContactRecorder` 实测连续无复位、含活动邻物的受限货架完整逐物理步接触与冲量。
  2. **真实神经网络缺失权重路径分支**：`vgn_pretrained`、`edgegrasp_std`、`graspgenx_diff` 的缺失权重显式报错分支在本轮纯 CPU 基础环境标为 `untested_in_cpu_base_env`，待允许切换 PyTorch/GPU 环境时单独验证。
  3. **C06/C10 货架可行性研究**：本轮已证实原 `offcenter_analytical` 在 C06（超宽+进指撞目标）与 C10（闭合碰邻物）常规前筛通过数为 0，后续是否引入新抓取生成器或联合规划策略留待研究路线讨论。
