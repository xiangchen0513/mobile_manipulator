# 基础设施源码整理、配置重构与公共逻辑缺陷修复审计报告

2026-12-25 · 平台工程维护（`infra01_maintainability_refactor`，非 `exp22`） · 基线 HEAD `83491f9` · 状态：纯 CPU 离线验证完成，待 Codex 独立源码复核

**结论摘要**：已完成 R0 基线归档、R1 四层统一配置系统重构、R2 `perception/` 子包整理与公共/实验边界盘点、R3.1–R3.8 全部 8 项确认公共逻辑缺陷修复与 R4 全量纯 CPU 回归验证。**所有涉及尚未经过 Isaac Sim 连续物理验收或实机验证的能力继续保持：`eligible_for_physical_submission = False`、`physical_executed = None`、`physical_success = None`。**

- 更新后配置指南：[基础设施配置与课题代码接入](../../guides/infrastructure.md)
- 新建架构开发指南：[公共源码架构与研究开发指南](../../guides/source_architecture.md)
- 本轮维护归档：`generated/maintenance/infra01_maintainability_refactor/20261225_144345_infra01/`

---

## 一、重构前基线与静态审计问题清单（R0）

改动前在 `HEAD=83491f9` 上完整扫描全部 188 个公共 Python 文件（无解析错误、0 条无效内部导入、0 条公共模块反向导入 `launch/`、0 个顶层模块循环依赖；工作区既有 1 条用户删除 PDF 与 3 份未跟踪实机交接文档保持原样不动）。按任务书规范分为四类：

### A. 确认存在逻辑错误（10 项，本轮全部修复）

1. **R3.1 候选库筛选漏条件**（`mobile_manipulator/grasping/candidate_store.py::query_candidates` L374–388）：`planner_name` 与 `base_pose_key` 过滤逻辑嵌套在 `if eval_status is not None:` 分支内，导致仅按规划器或站位查询时静默忽略筛选条件并返回全部未评价候选。
2. **R3.2 自研规划失败原因折叠**（`mobile_manipulator/planning/self_grasp_planner.py` L120–199, L368）：预抓、微抬、水平抽出、架外抬升与 TCP 容差各阶段失败全部 `continue` 并最终统一折叠为 `ik_no_comfort_solution`（exp14 C06 b1 rank 1 实已解出抓取/预抓/微抬 IK，在抽出第 12/14 步 IK 失败）。
3. **R3.3 无校验器/跳过校验冒充通过**（`self_grasp_planner.py` L271, L337；`planning/curobo/grasp_planner.py` L897；`planning/grasp_planners.py` L174–178）：`validator=None` 时仍返回 `valid=True`；`check_closing_sweep=False` 时伪造 `ValidationResult(True, 10.0, 10.0, ..., 'closing_sweep_skipped', 'ok')`；`SelfGraspPlannerAdapter` 将 `pregrasp_validation=None`、`approach_validation=None` 与 `held_object_checked=False` 视为 `independent_audit_valid=True`；非法 `retract_mode` 静默回退 `vertical`。
4. **R3.4 `target_generated` 误判到位与终态漏检**（`tasks/grasp_executor_6dof.py` L150–165；`envs/active_view_env.py` L155–161；`sim/commands.py` L81–83）：将仅表示插值完成但反馈未到位的 `target_generated` 等同于 `succeeded`；遗漏 `rejected` / `stale` 与环形缓冲淘汰后的 `KeyError`（回执缺失）；预计算计划缺少 `valid`、四段核验、货架必需航点及起点/抓姿/翻转/开度一致性检查。
5. **R3.5 公共预抓核验器遗漏固定底盘 6 形状外部静态碰撞**（`planning/pregrasp_safety_verifier.py` L907）：`_check_static_and_self_single_config` 仅检查 `grp_a in ('arm', 'gripper')`，跳过全部 6 个 `base_footprint` 外部静态形状。
6. **R3.6 非目标物体触地全归预期停放 & 21E 事后评测 6 项漏洞**（`evaluation/contact_audit.py` L239–242；`exp21e1_fixes_and_opening_audit.py`）：`contact_audit.py` 将全部 `/World/Ground/ <-> /World/Scene/*` 归为 `expected_non_target_scene_ground_rest`，掩盖活动非目标邻物跌落与激活态未知对象触地；exp21E 复核指出事后评测在缺失步号、缺失处理/源采集 ID、缺失逐拍接触实体、身份状态 `UNKNOWN`、抽出晚于保持 6 例下仍误报按类成功。
7. **R3.7 真实分割网络混入仿真真值上下文 & `valid_depth` 未与有限深度求交**（`tasks/mobile_baselines.py` L622–632；`perception/fusion/multiview_fusion.py` L474）：统一向所有分割器传入 `frame` 与 `target_prim_prefix` 且未传 `valid_depth`；`multiview_fusion.py` 仅查 `depth_m < 2.2` 未拦截 `NaN/<=0.05`；经典斜视视点 `|J4|=65.89°` 超出舒适限位 `±60°`。
8. **R3.8 阶段来源绑定缺少静障几何摘要与 1-to-1 候选对账**（exp21E 复核）：静态结构置空、同一规划结果重复 4 次、少 1 条结果未被源绑定拦截。
9. **R1.5 旧流水线重复键静默覆盖与非法组合延迟至 GPU 实例化**（`modules/pipeline.py`）：`json.loads` 静默接受重复 JSON 键与 `NaN`/`Infinity`；非法规划器/IK 组合未在配置期静态拒绝。
10. **R3.1 全局候选 ID 跨观测批次歧义风险**（`candidate_store.py::make_global_candidate_id`）：同 `case_id`、同视角数、同方法但来自不同观测批次时缺少可选观测身份后缀。

### B. 存在接口使用风险（已收敛或建立严格入口）

- 56 处公共 `assert` 语句（本轮所有新增/修改关键运行时护栏均采用显式条件与异常，不在 `-O` 下失效）。
- `config/infrastructure.yaml` 原先单文件混放所有算法参数，缺乏统一 `profile`、覆盖优先级溯源与无 GPU 环境体检（已由 R1 解决）。
- `tasks/grasp_executor_6dof.py` 历史函数接受未经核验的 `precomputed_plan` 与不完整 `shelf_extract` 航点（因受历史 AST 冻结保护，新增 `tasks/strict_grasp_executor.py` 严格入口并与旧兼容入口明确隔离）。

### C. 可维护性问题（已整理或明确记录原因）

- `perception/` 原有 29 个平铺 Python 文件混杂采集、融合、几何拟合、实机审计与历史重导出（本轮按职责归入 `capture/`、`fusion/`、`geometry/`、`real/` 四个子目录，并保留单对象兼容重导出）。
- 35 个文件 ≥ 500 行（如 `pregrasp_safety_verifier.py` 1950L、`sync_capture.py` 1659L、`mobile_baselines.py` 1676L、`real_capture_audit.py` 1505L）。本轮仅提取具备独立清晰职责的公共单元（`planning/base_static_collision.py`、`tasks/strict_grasp_executor.py`、`evaluation/strict_episode_eval.py`、`evaluation/provenance_binding.py`），对紧耦合且无明显拆分收益的历史状态机/同步包校验保持原位，避免碎片化过度抽象。

### D. 历史兼容暂不调整（明确保留）

- `tasks/grasp_executor_6dof.py` 三大冻结函数与 `sim/runtime.py` 12 个核心方法 AST（`test_modular_registry_and_switching.py` 强制校验）。
- `config/values/*.yaml` 与 9 个冻结硬件/控制配置类（`test_configuration.py` 强制快照比对）。
- `SHELF_VIEWPOINTS_Q_RAD` 经典视角原值（`test_exp15_segmenters_mappers_and_scene_cache.py` 15G 回归校验）与 `XARM6_COMFORT_LIMITS_DEG` 舒适限位数值。
- `tasks/mobile_baselines.py` 冻结 B5 决策规则与评分权重。
- `StrictPhaseContactRecorder` 在不传激活/停放前缀且 `strict_object_activation_audit=False` 时的历史 exp13 默认行为（新增 `StrictActivatedContactRecorder` 与显式参数触发严格分类）。
- `mobile_manipulator/real_io/` 保持完全独立，不并入 `perception/`，维持独立打包部署至 NUC 的能力。
- 4 组延迟模块循环（`scene` 内部、`perception.geometry_fit <-> segmenter`、`control.mobile_base_nav <-> tasks.grasp_executor_6dof`、`assets.ycb_registry <-> scene/tasks`）均在函数体内按需导入，0 个顶层导入循环，暂不强行改写。

---

## 二、修改前后目录对照与文件迁移关系（R1 & R2）

### 1. 配置系统目录对照（R1）

| 改动前 | 改动后 | 职责 |
|---|---|---|
| `config/infrastructure.yaml`（单文件混放所有算法参数） | `config/infrastructure.yaml`（单一日常入口） + `config/algorithms/{segmentation,mapping,grasp_generation,reachability,ik,planning}.yaml` + `config/profiles/{cpu_baseline,gpu_research,controlled_oracle}.yaml` | 严格分离 Robot/Runtime (`values/`)、Infrastructure (`algorithms/`+`profiles/`+`infrastructure.yaml`)、Task 与 Experiment；五层优先级可溯源 |
| `config/yaml_loader.py`（仅 YAML） | 增加 `load_strict_yaml_text` / `load_strict_json_text` / `load_strict_mapping_file` | 统一拦截重复 YAML/JSON 键与 JSON `NaN`/`Infinity` |
| `modules/infrastructure.py`（仅基础键检查） | 完整 `METHOD_ALLOWED_PARAMS` 静态类型/范围/组合校验、`with_overrides`、`provenance()`、`inspect_health()`、`list_profiles()` | 纯 CPU 零重型依赖体检，区分 `config_valid` 与 `backend_available` |

### 2. `perception/` 目录整理与 15 个迁移文件映射（R2.2）

所有 15 个迁入子目录的文件均在原路径保留基于 `_sys.modules[__name__] = _impl` 的薄模块别名（零 `import *`、100% 单对象身份 `old_mod is new_mod`；其中 `real_replay.py` 与 `real_offline_intake.py` 同时保留 `python3 -m` CLI 转发）：

| 原路径（现为单对象兼容入口） | 新真实实现路径 | 子目录职责 |
|---|---|---|
| `perception/rgbd.py` | `perception/capture/rgbd.py` | RGB-D 帧契约与反投影 |
| `perception/sync_capture.py` | `perception/capture/sync_capture.py` | 同步采集与多帧时序校验 |
| `perception/online_replay.py` | `perception/capture/online_replay.py` | 仿真观测只读回放 (`obs_replay_v1`) |
| `perception/sensor_degradation.py` | `perception/capture/sensor_degradation.py` | 深度/掩膜退化注入模型 |
| `perception/task_frame.py` | `perception/fusion/task_frame.py` | 任务坐标系与底盘位姿提供器 |
| `perception/multiview_fusion.py` | `perception/fusion/multiview_fusion.py` | M2C 双轨多视角融合与 BEV |
| `perception/unified_local_env.py` | `perception/fusion/unified_local_env.py` | 统一局部环境融合器 |
| `perception/tsdf.py` | `perception/fusion/tsdf.py` | 均匀 40³ TSDF 表达 |
| `perception/estimator.py` | `perception/fusion/estimator.py` | 历史多视角质心估计器 |
| `perception/geometry_fit.py` | `perception/geometry/geometry_fit.py` | 目标点云几何拟合与障碍聚类 |
| `perception/robot_body_filter.py` | `perception/geometry/robot_body_filter.py` | 机械臂本体深度过滤 |
| `perception/camera_metrology.py` | `perception/real/camera_metrology.py` | 实机相机量测评估 |
| `perception/real_capture_audit.py` | `perception/real/real_capture_audit.py` | 实机采集严格审计 |
| `perception/real_offline_intake.py` | `perception/real/real_offline_intake.py` | 实机离线接入 CLI |
| `perception/real_replay.py` | `perception/real/real_replay.py` | 实机只读回放 CLI |

---

## 三、确认逻辑缺陷修复证据与反例对照（R3.1–R3.8）

| 编号 | 目标源码 | 原始反例表现 | 修复方式 | 修复后验证结果 |
|---|---|---|---|---|
| **R3.1** | `grasping/candidate_store.py` | `query_candidates(planner_name='curobo')`（未传 `eval_status`）静默返回未评价候选；不同记录组合易误匹配 | 将筛选条件移至 `eval_status/planner_name/base_pose_key` 任一非空即触发，且强制由同一条 `BasePoseEvaluationRecord` 同时满足；为 `make_global_candidate_id` 增加向后兼容可选 `obs_identity` | `TestR31CandidateStore` 全部通过，历史无 `obs_identity` ID 字节一致 |
| **R3.2** | `planning/self_grasp_planner.py`, `planning/grasp_planners.py`, `grasping/interface.py`, `contracts/grasp_types.py` | exp14 C06 b1 rank 1 已解出抓取/预抓/微抬 IK，在抽出第 12/14 步失败却统一报 `ik_no_comfort_solution` | 新增 `failure_stage_detail` 与 `flip_diagnostics` 逐翻转真实分支记录；**不改动** IK 初值、顺序、阈值、翻转约束与排序；保留兼容 `reason` | 在 exp14 冻结 C06 b1 全部 4 个计划调用上复算：**可行性与 `reason` 100% 一致**，rank 1 `flip=True` 精确报告 `extract_ik_failed`（step 12/14） |
| **R3.3** | `contracts/grasp_types.py`, `planning/self_grasp_planner.py`, `planning/grasp_planners.py`, `planning/curobo/grasp_planner.py` | `validator=None` 返回 `valid=True`；`check_closing_sweep=False` 伪造 `ValidationResult(True, 10.0, ...)`；`SelfGraspPlannerAdapter` 将缺失校验视为 `independent_audit_valid=True` | 新增 `assess_trajectory_plan_completeness()` 与显式标志（`kinematic_plan_generated` / `validations_complete` / `validations_passed` / `independent_audit_valid` / `eligible_for_execution`）；保留 `validator=None` 纯运动学航点求解但强制 `valid=False`、`independent_audit_valid=False`；跳过 closing sweep 置 `None` 禁止伪造通过；校验有限持物代理与合法 `retract_mode` | `TestR32AndR33PlannerDiagnosticsAndCompleteness` 覆盖全部 9 类反例通过 |
| **R3.4** | `tasks/strict_grasp_executor.py`, `envs/active_view_env.py`, `sim/commands.py` | `target_generated` 当成功；遗漏 `rejected`/`stale`/淘汰 `KeyError`；预计算计划缺校验与货架航点时回退 `vertical` | 保留 `tasks/grasp_executor_6dof.py` 冻结函数 AST 不变；新增 `strict_grasp_executor.py`（`validate_plan_for_strict_execution`、`move_arm_tracked_strict`、`wait_gripper_command_strict`、`execute_grasp_6dof_strict`）；`sim/commands.py` 新增 `safe_command_result` / `is_command_arrived` / `is_command_terminal_failure`；修复 `active_view_env.py::_move_to_q` | `TestR34StrictExecutionGuards` CPU 模拟运行时验证全过；`test_modular_registry_and_switching.py` AST 冻结校验通过（**未在 Isaac Sim 物理复验**） |
| **R3.5** | `planning/base_static_collision.py`, `planning/pregrasp_safety_verifier.py` | 公共预抓核验器跳过全部 6 个底盘 `base_footprint` 外部静态形状 | 公共化 exp19D 分离检查（6 形状 15 轴 OBB、与 `q_arm` 无关、与自碰分离、双冲突双保留、`INPUT_INVALID` 最高优先、底轮与 `/World/Ground` 合法支承不误报、空静障显式声明），并在 `verify_pregrasp_trajectory` 循环外集成；显式保留 S5 与 S6b 为未覆盖限制 | `TestR35BaseStaticCollisionPublic` 四格矩阵+地面支承+空静障+优先级全过；`test_exp16_*` 与 `test_exp18_round4_*` 10/10 通过 |
| **R3.6** | `evaluation/contact_audit.py`, `evaluation/strict_episode_eval.py` | 活动邻物落地面被误归为 `expected_non_target_scene_ground_rest`；21E 复核 6 项评测反例误报按类成功 | `StrictPhaseContactRecorder` 支持 `inactive_parked_prefixes` / `active_neighbor_prefixes` 并新增默认严格子类 `StrictActivatedContactRecorder`（未知激活态触地记 `unknown_activation_scene_ground_contact` 绝不判安全）；新增 `evaluate_strict_episode_posthoc()` 强制步号/双 ID/逐拍接触实体/白名单身份/阶段顺序，新增逐拍邻物位移与旋转统计及四维解耦判定 | `TestR36ContactAuditAndStrictEpisodeEval` 全部 6 项 21E 反例 + 邻物位移/旋转 + 5 类触地分类全过；exp13 历史接触审计 5/5 零回归 |
| **R3.7** | `perception/segmentation.py`, `perception/segmenters/{yoloe,yolo26}_segmenter.py`, `perception/fusion/multiview_fusion.py`, `tasks/shelf_scenarios.py`, `tasks/mobile_active_actions.py`, `tasks/mobile_baselines.py` | 真实分割网络收到 `frame`/`target_prim_prefix` 且缺 `valid_depth`；`multiview_fusion` 未滤除非有限/过近深度；经典斜视 `|J4|=65.89°` 超舒适限位 | 新增 `build_segmenter_context()` 与 `validate_online_segmenter_context()` 严格隔离真实网络与 Oracle 上下文；`multiview_fusion` 与有限范围 `(0.05, 2.2)` 求交；保留 `SHELF_VIEWPOINTS_Q_RAD` 与 `XARM6_COMFORT_LIMITS_DEG` 不变，新增 exp15G/18 验证的 `SHELF_VIEWPOINTS_COMFORT_Q_RAD` / `SHELF_COMFORT_VIA_Q_RAD` 及 `viewpoint_profile='comfort'` 选项 | `TestR37PerceptionIsolationAndComfortViewpoints` 全过；`test_exp15_*` 15G 回归通过 |
| **R3.8** | `evaluation/provenance_binding.py` | 静障被清空、同一候选结果重复 4 次、少 1 条计划未拦 | 新增 `build_episode_provenance_manifest()` 与 `validate_episode_stage_binding()`，绑定全部 12 项输入来源、静态结构几何 SHA-256、候选与规划 1-to-1 对账，正常失败候选不误判数据损坏 | `TestR38ProvenanceBinding` 全部 8 类正反例全过 |

---

## 四、回归验证与历史档案完整性审计（R4）

### 1. 纯 CPU 回归结果（`CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1`）

- **标准 Python (`python3 -B`)**：29 个测试文件（27 个重构前基线测试 + 2 个新增 `infra01` 专项测试）运行结果：**28 PASS / 1 FAIL / 0 引入回归**。
  - 唯一 FAIL：`tests/foundation/test_dynamic_occluder.py`（重构前 R0 基线已失败，原因系基础 CPU 环境未安装 `torch`，属既有环境依赖失败，非本轮回归）。
  - 新增专项测试：`tests/integration/test_infra01_config_system.py`（7 tests，覆盖 R1.5 全部 17 类反例与 R1.6 注册表不变量）与 `tests/integration/test_infra01_r3_logic_fixes.py`（12 tests，覆盖 R3.1–R3.8 全部正反例）均 100% 通过。
- **优化模式 (`python3 -O -B`)**：10 个关键配置/安全/命令/R3 测试文件 **10 PASS / 0 FAIL**，确认关键安全护栏不依赖 `assert`。

### 2. 目录迁移与兼容性检查（R4.2）

- 全部 **211** 个公共 `.py` 文件 AST 解析 0 错误；全部 **26** 个公共 YAML/JSON 文件严格解析 0 错误；0 个顶层模块循环依赖；0 条反向导入 `launch/`。
- 15 个迁入 `perception/{capture,fusion,geometry,real}/` 的模块与原顶层入口全部满足 `old_mod is new_mod`。
- 从仓库外工作目录 `/tmp` 执行全部 12 项只读 CLI 与纯 CPU 示例（含 `modules list/profiles/doctor`、`perception.real_replay --help`、`perception.real_offline_intake --help`、`demo_infrastructure.py` 及 `example_01..04`）全部退出码 0，轻量加载路径 0 重型依赖导入。
- 涉及 Isaac Sim、ROS 2 (`real_io`) 与 GPU 隔离环境后端（`yoloe`、`yolo26`、`nvblox`、`curobo`、`edgegrasp`、`graspgenx`）仅完成静态 AST、配置 schema 与无依赖报错路径检查，**未实际执行 GPU 推理或仿真**。

### 3. 历史原始数据与归档保护审计（R4.3，扫描 exp12–exp21E 共 45 份 `manifest.sha256`）

- **A. 历史归档自身文件完整性**：**1,235 / 1,235 字节一致，0 损坏**；所有历史实验脚本、原始数据、报告正文与 `manifest.sha256` 均未改动。
- **B. 历史清单中引用的公共源码与本轮 R0 快照一致性**：21 项引用与 R0 基线完全一致，61 项引用在 R0 之前（exp12–exp21 演进期间）已发生变化。
- **C. 本轮批准重构导致的公共源码版本差异**：28 条历史清单引用指向本轮批准修改的 13 个公共源码文件，属于预期版本演进（完整快照保留于维护归档 `pre_edit_snapshot/`，未重写任何历史 `manifest.sha256`）。
- **D. 不应变化但实际变化的异常文件**：**0 项**。

---

## 五、尚未处理问题与后续必须物理/实机复验项

1. **未经过 Isaac Sim 物理复验的项目**：
   - `tasks/strict_grasp_executor.py` 与 `envs/active_view_env.py::_move_to_q` 仅在纯 CPU 模拟运行时通过单元测试，尚未在 `env_isaaclab` 真实物理步进中复验。
   - `SHELF_VIEWPOINTS_COMFORT_Q_RAD` 接入 `resolve_safe_viewpoints(..., viewpoint_profile='comfort')` 后的连续多视角采集尚未在 Isaac Sim 复跑（其静态位姿本身源于 exp15G/exp18 离线验证）。
   - `evaluation/strict_episode_eval.py` 与 `tasks/strict_grasp_executor.py` 尚未接入真实在线 120 Hz 物理抓取闭环。
   - `tests/foundation/test_dynamic_occluder.py` 需在含 `torch` 的环境单独复测。
2. **明确仍未解决的几何与感知边界（不因本轮公共化而宣称已解决）**：
   - **S5（仅 ESDF 底盘球欠覆盖）** 与 **S6b（图外未建模障碍）**：`planning/base_static_collision.py` 仅覆盖固定底盘相对已知静态结构，不覆盖仅 ESDF 障碍与图外盲区。
   - **目标残留体素 vs 贴边真实邻物（exp21E 两个重叠体素）** 与 **方式 B 闭合开度偏差现场重核**：属于后续研究与在线执行集成问题，本轮不擅自更改安全门限或引入新算法。
   - **实机真机验证**：`real_io/` 实车 NUC 采集与真机控制均未实测，未建立可执行 real_robot profile。

本轮交付状态：`eligible_for_physical_submission = False`、`physical_executed = None`、`physical_success = None`。
