# infra02 配置纠错与两类正式场景收敛维护报告

2026-12-25 · 平台工程维护（`infra02_config_scene`，非 `exp22`） · 基线 HEAD `83491f9` · 状态：纯 CPU 离线验证完成，待 Codex 独立源码复核

**结论摘要**：对照 [infra01 独立复核与反例](20261225_1655_infra01_config_scene_audit.md) 与 [infra02 任务书](../../handoffs/2026-12/20261225_1836_gemini_infra02_config_scene.md)，已完成配置系统统一解析与全部配置反例修复、正式研究场景收敛为 `open_table_50` 与 `constrained_shelf_35`（`empty` 仅作默认调试空场）、早期 M0 演示与顶层转发退役、以及 `move_arm_tracked_strict` 与 `strict_episode_eval` 两处严格入口加固。**所有涉及尚未经过 Isaac Sim 连续物理验收或实机验证的能力继续保持：`eligible_for_physical_submission = False`、`physical_executed = None`、`physical_success = None`。**

- 更新后配置指南：[基础设施配置与课题代码接入](../../guides/infrastructure.md)
- 更新后架构指南：[公共源码架构与研究开发指南](../../guides/source_architecture.md)
- 更新后操作命令：[COMMAND.md](../../../COMMAND.md)
- 本轮维护归档：`generated/maintenance/infra02_config_scene/20261225_184916_infra02/`（含改前快照、反例前后输出、迁移映射、测试日志、历史清单核查与 `manifest.sha256`）

---

## 一、配置正确性修复（任务书 §1）

在保留 `config/values/`、`config/algorithms/`、`config/infrastructure.yaml`、`config/profiles/` 四层分工前提下，[infrastructure.py](../../../mobile_manipulator/modules/infrastructure.py) 改为唯一收敛函数 `_finalize_infrastructure()` 统一服务 `load_infrastructure`、`with_overrides`、CLI、`inspect_health`（doctor）与 `create`，消除重复合并与路径分叉。

| 复核反例 | 改前现象（`codex_review_before.txt`） | 改后行为（`counterexamples_after.txt`） |
|---|---|---|
| 显式传入不存在/缺文件的 `algorithms_dir` | 静默通过且 `nvblox_torch_mapper` 参数变为空字典 | 抛 `ModuleConfigError`，明确报错缺失目录或六类必备算法 YAML，禁止静默回退默认 |
| YOLOE 设 `strict` 后 `with_overrides` A→B→A | 切回 YOLOE 后退回 `broad` | 保留按方法隔离的覆盖记录；`p1=strict`、`p2(YOLO26)=broad`、`p3(YOLOE)=strict`，且原对象不可变 |
| 临时空 `project_root` 下查/建 `comfort_rm4d` | `doctor` 报缺文件，但 `create` 偷用仓库真实地图成功构造 | `doctor` 与 `create` 共用同一份 `resolved_resource_paths`；缺失时 `create` 对同一临时路径抛 `ModuleDependencyError`，存在时加载临时文件并记录 `loaded_map_path` 与 `loaded_map_sha256` |
| 未选中方法拼写/类型错误（`yolo26_coco_seg.imgsz_typo`） | 未被拒绝且健康检查显示合法 | 逐层检查全部显式参数归属、拼写与严格类型，立即抛 `ModuleConfigError`；合法的未生效参数记入 `inactive_method_params` |
| 跨层深度边界（主配置 `depth_max=5.0` + 覆盖 `depth_min=3.0` 或反之） | 中间层与默认 `2.50 m` 冲突，覆盖顺序影响成败 | 拆分为“逐层字段/类型检查”与“终态跨字段边界检查”，任意覆盖顺序行为一致，非法终态 `min >= max` 仍拒绝 |
| Profile 字符串布尔 `requires_gpu: "false"` | `bool("false")` 静默解析为 `True` | `_parse_profile_file` 与 `list_profiles` 严格要求 `type(v) is bool`，立即抛 `ModuleConfigError` |
| 覆盖后元标志与四层状态混同 | `controlled_oracle` / `requires_gpu` 未按最终有效组合重算 | 按有效模块重算 `requires_gpu` / `controlled_oracle`，并四分 `config_valid`、`dependencies_available`、`resources_available`、`runtime_verified`；任何配置均保持 `eligible_for_physical_submission=False` |
| 主配置被 `profile` 覆盖不可见 | 无差异提示，易误以为修改主文件已生效 | `summary()` / `render_summary()` 与 CLI `--summary` 显式列出 `overridden_from_main`、资源绝对路径、环境、场景几何与地图工作区 |

纯 CPU 单步替换与场景工作区绑定示例见 [example_05_config_swap_and_scene_workspace.py](../../../tools/diagnostics/example_05_config_swap_and_scene_workspace.py)（含“只换分割器” `yoloe_text_seg → yolo26_coco_seg` 与“只换建图器” `nvblox_torch_mapper → curobo_v2_mapper`）。

---

## 二、两类正式研究场景收敛与工作区透传（任务书 §2）

正式场景目录收敛为 [scene/open_table/](../../../mobile_manipulator/scene/open_table/)、[scene/constrained_shelf/](../../../mobile_manipulator/scene/constrained_shelf/)、[scene/shared/](../../../mobile_manipulator/scene/shared/) 与单一注册表 [scene/catalog.py](../../../mobile_manipulator/scene/catalog.py)。公开列表 `PUBLIC_SCENE_NAMES` 严格收敛为 `('empty', 'open_table_50', 'constrained_shelf_35')`，正式研究场景 `FORMAL_SCENE_NAMES` 为 `('open_table_50', 'constrained_shelf_35')`，GUI（[gui_cli.py](../../../mobile_manipulator/sim/gui_cli.py)）、CLI、工厂与运行时完全一致。公共工作台字段统一采用中性命名（`support_height_m`、`width_m`、`depth_m`、`front_edge_x_m`），内置 8 实例目录迁至 `scene/shared/assets.py::BUILTIN_OBJECT_SPECS`（旧 `unified_shelf_scene.EXP03C_DEFAULT_OBJECTS` 仅作兼容别名），任务布局权威实现归入 [tasks/scenarios/](../../../mobile_manipulator/tasks/scenarios/) 且保持 `tasks/data/*.json` 单一数据来源。

### 22 个旧预设去向清点表

| 旧预设 ID | 原状态/结构 | 静态盒 / 物体 | 处置结论 | 新规范调用或隔离读取方式 |
|---|---|---:|---|---|
| `exp04_table50_mixed` | formal / open_table (0.50m) | 5 / 20 (`bb0f43827e66c332`) | **改名保留** | 正式名 `open_table_50`；旧 ID 仅由 `resolve_legacy_scene_cfg()` 回读 |
| `exp04_rack35_mixed` | formal / three_tier (0.50m, 35cm) | 37 / 20 (`39b03638bf8015a1`) | **改名保留** | 正式名 `constrained_shelf_35`；旧 ID 仅由 `resolve_legacy_scene_cfg()` 回读 |
| `empty` | debug / empty | 0 / 0 | **保留（仅调试默认）** | `PUBLIC_SCENE_NAMES` 首项，保留安全空场语义避免默认意外建场 |
| `exp04_rack35_ycb` | active_variant (35cm, ycb) | 37 / 12 | **迁移为参数** | `build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack='ycb')` |
| `exp04_rack30_ycb` | active_variant (30cm, ycb) | 37 / 12 | **迁移为参数** | `build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack='ycb')` |
| `exp04_table50_ycb` | active_variant (open_table, ycb) | 5 / 12 | **迁移为参数** | `build_open_table_scene_cfg(asset_pack='ycb')` |
| `exp04_rack35` | active_variant (35cm, builtin) | 37 / 8 | **迁移为参数** | `build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack='builtin')` |
| `exp04_rack30` | active_variant (30cm, builtin) | 37 / 8 | **迁移为参数** | `build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack='builtin')` |
| `exp03c_shelf35` / `exp03c_shelf30` / `exp03c_shelf35_open` | legacy / single_bay | 12 或 10 / 8 | **退役出公开列表（隔离回读）** | 仅 `resolve_legacy_scene_cfg()` 供 exp03c/03d 冻结脚本回读 |
| `exp03a_table50` | legacy / table_4obj | 5 / 4 | **退役出公开列表（隔离回读）** | 仅 `resolve_legacy_scene_cfg()` 供 exp03a 冻结脚本回读 |
| `exp03a5_shelf25` / `30` / `35` / `40` / `45` | legacy / shelf_4obj | 6 / 4 | **退役出公开列表（隔离回读）** | 仅 `resolve_legacy_scene_cfg()` 供 exp03a5/03b 冻结脚本回读 |
| `experiment1_table50` | legacy / single_cube (0.50m) | 0 / 2 | **退役出公开列表（隔离回读）** | 仅 `resolve_legacy_scene_cfg()` 供 RL-1b/RL-2/旧测试回读 |
| `tabletop40` / `occlusion40` / `tabletop40_wide` / `occlusion40_wide` | legacy / M0 40cm | 0 / 1 或 2 | **退役出公开列表（隔离回读）** | 对应 M0 演示与 GUI 开关已退役；旧 ID 仅隔离层可回读 |

### 几何等价、严格校验与双地图工作区透传验收

- **逐盒精确等价**：`open_table_50` 5 个静障盒（路径/位姿/尺寸/角色/默认目标 `ycb_005_tomato_soup_can`/20 物体）与旧 `exp04_table50_mixed` 完全一致（基线规范哈希 `bb0f43827e66c332`）；`constrained_shelf_35` 37 个静障盒与旧 `exp04_rack35_mixed` 完全一致（基线规范哈希 `39b03638bf8015a1`）；两者支撑面均 0.50 m、前沿均为 0.90 m；合法侧壁/背板开关（`include_side_walls=False` 减少 2 盒、`include_back_wall=False` 减少 1 盒）结构、碰撞形状与路径一致。
- **非法结构拒绝**：三层货架明确拒绝 `include_ceiling=False`（顶板同时承担上层支撑）、负/零/非有限尺寸、字符串布尔（如 `include_back_wall="false"`）、未知默认目标名、未知 `rack_style`（不再兜底旧 12 盒单层结构）。
- **场景→建图器世界工作区透传**：`scene/shared/workspace.py::derive_mapping_workspace_from_scene()` + `perception/mappers/factory.py::resolve_mapper_workspace_kwargs()` 同时服务 `nvblox_torch_mapper` 与 `curobo_v2_mapper`。旧 C06 默认值保持 `(1.05, 0.0, 0.72)` / `(0.80, 0.80, 0.60)` m 两后端一致；绑定 `open_table_50` 自动切至 `(1.05, 0.0, 0.75)` / `(0.80, 1.20, 0.66)` m；货架平移至 `(front_edge_x_m=1.40, center_y_m=0.30, support_height_m=0.55)` 后两后端同步跟随至 `(1.55, 0.30, 0.73)` m，绝不静默沿用 C06 世界中心；`UniformESDFGrid.query_points_detailed` 验证图内未知与图外均返回 `reliable=False` / `NaN`，绝不误判自由空间。

---

## 三、旧演示退役、能力迁移与兼容层清单（任务书 §3）

- **已移除的 8 个废弃文件**：`mobile_manipulator/tasks/{ground_truth_grasp,ground_truth_grasp_rgbd,occlusion_scene,visual_grasp}.py`、`mobile_manipulator/scene/tabletop_scene.py`、`launch/missions/{01_ground_truth_grasp,02_ground_truth_grasp_rgbd,03_occlusion_scene}.py`。同时移除 [launch/mobile_manipulator_gui.py](../../../launch/mobile_manipulator_gui.py) 全部 M0 演示开关并提取离线参数解析层 [mobile_manipulator/sim/gui_cli.py](../../../mobile_manipulator/sim/gui_cli.py)。
- **已迁移的有用能力**：`to_jsonable` → [contracts/json_utils.py](../../../mobile_manipulator/contracts/json_utils.py)；旧 G1 射线-AABB 走廊判别 → [scene/occlusion_geometry.py](../../../mobile_manipulator/scene/occlusion_geometry.py)；`active_view_env.py` 依赖的训练代理与物理提交拆分为 [envs/active_view_commit.py](../../../mobile_manipulator/envs/active_view_commit.py) 中的 `evaluate_geometry_proxy_commit`（`source_label='posthoc_ground_truth'`）与 `execute_physics_grasp_commit`（`source_label='sim_physics_feedback'`），彼此物理隔离。
- **运行时解耦**：[sim/runtime.py](../../../mobile_manipulator/sim/runtime.py) 的 `__init__` 与 `reset` 改用 `scene/shared/builder.py` 的 `build_scene_for_runtime` / `reset_scene_for_runtime`，完全移除对 `TabletopScene` / `MultiObjectTableScene` 的导入，且 12 个 AST 冻结方法零改动。
- **仍保留的薄兼容层与原因**（`references_after.txt` 静态扫描实证）：
  - `scene/multi_object_scene.py`：7 处冻结 `launch/experiments/exp03a*` / `exp03b*` 脚本直接导入（不可修改冻结实验脚本）+ 1 处兼容测试；`sim/runtime.py` 已完全解耦。
  - `scene/{formal_scenes,scene_cfg,unified_shelf_scene}.py`：薄转发至新 `scene/{catalog,open_table,constrained_shelf,shared}`，保障历史实验与测试导入；保留 `EXP03C_DEFAULT_OBJECTS` 别名指向 `BUILTIN_OBJECT_SPECS`。
  - `tasks/{shelf,rack_dev,randomized_shelf}_scenarios.py`：薄转发至 `tasks/scenarios/`，保障 45 处冻结 `launch/experiments/` 脚本直接导入；公共内部模块已迁至 `tasks/scenarios/*`。
  - `perception/*.py`（23 处）与 `planning/*.py`（3 处）：`sys.modules[__name__]` 单对象别名，保障历史冻结脚本回放兼容；4 份 `tasks/random_shelf_dev_*.json` 符号链接指向 `tasks/data/` 单一来源，已验证完好。

---

## 四、两个严格入口加固（任务书 §4）

1. **[strict_grasp_executor.py](../../../mobile_manipulator/tasks/strict_grasp_executor.py) (`move_arm_tracked_strict` / `wait_gripper_command_strict`)**：
   - 改前：回执 `succeeded + actual_at_target=True` 配全 NaN 反馈返回 `(True, 'ok', nan)`。
   - 改后：在 `target`、`initial_feedback`、`tracking_feedback`、`settle_feedback` 四个阶段均执行 6 维形状与有限性检查及容差复核；注入 NaN/Inf/维数错误/容差不符立即拒绝并返回阶段定位原因（如 `tracking_feedback_nonfinite_q(nan=True,inf=False)`、`settle_feedback_invalid_shape(...)`），绝不继续下发后续运动；仅在当前调用仍持有控制权时取消自身命令，遇到 `superseded` 立即中止且绝不取消外部接管者的命令。
2. **[strict_episode_eval.py](../../../mobile_manipulator/evaluation/strict_episode_eval.py) (`evaluate_strict_episode_posthoc`)**：
   - 改前：字符串 `"false"` 作为 `completed_all_stages` 或 `category_evidence_verified` 仍可误报按类成功；声明邻物后丢弃全部邻物状态或删去 `5_shelf_extract` 中间一拍仍可通过。
   - 改后：对 `completed_all_stages`、`contact_entity_switched`、`category_evidence_verified` 强制 `type(v) is bool`；统一对 `5_shelf_extract` 与 `7_hold_2s` 逐拍核查步号连续性、时间间隔、实体与有限性；通过 `neighbor_evidence_status` 明确区分 `not_declared`、`explicitly_empty`（空字典 `{}`）、`complete` 与 `missing_evidence`，并将 `missing_evidence_errors` 与 `confirmed_violation_errors` 分列输出；完整正例与原有四维分列保持不变。

---

## 五、全量纯 CPU 回归、保护边界与剩余风险（任务书 §5）

全仓 `tests/` 共 49 份测试文件均在 `CUDA_VISIBLE_DEVICES=""` 下同时执行普通模式（`python3 -B`）与优化模式（`python3 -O -B`），完整日志见归档 `regression_normal.log`、`regression_optO.log` 与 `regression_summary.json`：

| 回归类别 | `python3 -B` | `python3 -O -B` | 具体说明 |
|---|---:|---:|---|
| **通过（`passed`）** | **42** | **42** | 覆盖全部配置（`test_configuration`、`test_infrastructure_profile`、`test_infra01_config_system`、`test_infra02_config_scene_and_strict_fixes`）、模块切换与 AST 冻结校验（`test_modular_registry_and_switching`）、场景与布局（`test_scene_presets_and_equivalence`、`test_scene_roles_and_config_extensions`、`test_exp04_runner_and_scenarios`、`test_randomized_shelf_scenarios`、`test_m2d5_fixes`）、安全与保护（`test_contact_policy`、`test_contact_safety`、`test_sim_runtime_commands`、`test_launch_device`）、抓取与候选库（`tests/grasping/*`）、全套 `exp12`–`exp21E` 离线感知/同步/核验/评测（含 `exp18_round2/3/4`、`exp20`、`exp21a..e`、`test_infra01_r3_logic_fixes`） |
| **历史期望已过时（`legacy_expectation_superseded`）** | **1** | **1** | `tests/legacy/test_experiment1_scene.py`：4/5 几何与不可变测试通过；仅 `test_gui_scene_choice_uses_registered_names` 仍断言 `'experiment1_table50' in SCENE_NAMES`，因本轮将公开 `SCENE_NAMES` 正式收敛为 `('empty', 'open_table_50', 'constrained_shelf_35')` 而按规保留测试不删改 |
| **环境缺失依赖（`env_missing_torch_pxr_isaac`）** | **3** | **3** | `tests/foundation/test_dynamic_occluder.py`（缺 `torch`）、`tests/foundation/test_wheel_visuals.py`（缺 `pxr`）、`tests/foundation/test_parallel_gripper.py`（3 项纯 CPU 子用例含迁出的 `occlusion_geometry` 均单跑通过；1 项需 `torch` 与 `ParallelUsdTests` 需 `pxr`） |
| **Isaac Sim 物理脚本（`isaac_sim_scripts_not_run`）** | **3** | **3** | `tests/test_{arm,gripper,planar_base}_control.py`（含 `AppLauncher`，严禁启动仿真） |
| **非预期失败（`unexpected_failures`）** | **0** | **0** | 本轮维护（含发现并修复 `tasks/scenarios/__init__.py` 延迟导出防循环导入）后零回归 |

此外，在回归过程中发现 `tasks/scenarios/__init__.py` 急切导入 `randomized_shelf_scenarios` 与 `mobile_active_actions` 形成包初始化期循环导入（导致 `test_sensor_degradation_pipeline`、`test_exp04_runner_and_scenarios`、`test_m2d5_fixes` 报错），已改为 `__getattr__` 按需延迟导出并验证全部 42 份可运行套件在 `-B` 与 `-O -B` 下 100% 通过。文档检查 `python3 -B tools/manage_docs.py check` 检查全部 Markdown 0 个问题。

### 保护文件与历史清单核查

- **零触碰受保护区域**：`git diff` 实测确认四份长期根文档（`README.md`、`RESEARCH_FRAMEWORK.md`、`PLATFORM_PROGRESS.md`、`RESEARCH_QUESTIONS.md`）、`CarNav/`、`third_party/`、`description/`、`mobile_manipulator/config/values/`、`launch/experiments/` 均 **0 修改**；工作区原有删除的 PDF 与 6 份既往交接/评审未跟踪文档保持原样。
- **历史校验清单完整核对**（`historical_manifest_check.json`）：
  - `infra01` 维护归档清单（228 项）：**228/228 通过**；
  - `codex_review` 独立复核清单（5 项）：**5/5 通过**；
  - `generated/experiments/` 全部 50 份历史实验 `manifest.sha256`：**38/50 全部通过**，其余 12 份仅在历史上记录的 `mobile_manipulator/`/`tests/`/`docs/`/`launch/` 源码或文档路径上因合规演进与重构存在预期哈希差异，**全部 50 份清单的实验原始数据文件失败数为 0**。

### 未测项与剩余风险

1. **未做物理/仿真/GPU/实机验收**：本轮全程纯 CPU 离线验证，未启动 Isaac Sim、未加载 GPU 模型权重（YOLOE/YOLO26/EdgeGrasp/nvblox/cuRobo）、未连接实机或 NUC；`tests/test_{arm,gripper,planar_base}_control.py` 3 份 Isaac Sim 物理脚本按约束跳过；当前沙盒默认 `/usr/bin/python3` 无 `torch`/`pxr`（且未开放访问外部 Conda 安装目录），因此 `tests/foundation/test_dynamic_occluder.py`、`test_wheel_visuals.py` 及 `test_parallel_gripper.py` 中需 `torch`/`pxr` 的子用例未在本沙盒重跑（其中 `test_parallel_gripper.py` 3 项纯 CPU 用例含迁出的 `occlusion_geometry` 均已单跑通过），建议 Codex 在本机 `env_curobo`（`CUDA_VISIBLE_DEVICES=""`）与 `env_isaaclab` 离线 USD Python 补跑核验。
2. **历史实验脚本尚未迁移至新执行/评测入口**：`strict_grasp_executor.py` 与 `strict_episode_eval.py` 单测通过不赋予旧执行器或历史实验脚本新的物理执行资格，后续 `exp22+` 需在 Isaac Sim 连续物理闭环中显式接入并验收。
3. **公共包源码与运行校验**：全部 226 个公共 `.py` 文件 AST 0 错误、16 个 YAML + 10 个 JSON 严格解析通过、全部 6 个纯 CPU 示例（`demo_infrastructure` + `example_01..05`）与 CLI 在仓库根及 `/tmp` 工作目录均验证通过。
