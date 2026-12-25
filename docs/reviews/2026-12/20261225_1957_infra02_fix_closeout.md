# infra02_fix 基线提交前收尾报告

2026-12-25 · 平台工程收尾（`infra02_fix`，非 `exp22`） · 基线 HEAD `83491f9` · 状态：纯 CPU 离线验证完成，待 Codex 最终复核

**结论摘要**：对照 [Codex 独立复核报告](20261225_1941_infra02_config_scene_review.md) 第 5 节有限收尾任务，已完成 **C1/C2**（六层优先级统一、显式 `mapping_workspace` 与场景身份校验、直接/派生一致性、空场清除旧绑定与场景结构摘要导出）、**C3/S1**（直接构造类默认资产包对齐、跨族 `scene_id` 与空白目标名拒绝、两类正式场景事务式 `WorkcellScene.reset`）、**E1**（中止证据优先、缺失执行字段拒绝、完整阶段边界核对含合法 `6_post_lift` 外抬间隔与 `segment_diagnostic` 片段诊断模式隔离）及 **入口对齐**（模块 CLI 限制至 3 个公开场景、清理/适配 `tools/diagnostics/` 8 份旧入口、更新 `tests/legacy/test_experiment1_scene.py` 过时 GUI 断言并保留 4 项历史几何用例）。**所有尚未经过 Isaac Sim 连续物理验收或实机验证的能力继续保持：`eligible_for_physical_submission = False`、`physical_executed = None`、`physical_success = None`。**

- 本轮维护归档：`generated/maintenance/infra02_config_scene/20261225_194738_infra02_fix/`（含改前快照、改前 `codex_check_before.log`、改后 `counterexamples_after.txt`、普通与 `-O` 回归日志、逐文件 `changed_files_sha256.json`、文档检查日志及 `manifest.sha256`）
- 关联指南：[基础设施配置指南](../../guides/infrastructure.md) · [公共源码架构与开发指南](../../guides/source_architecture.md) · [COMMAND.md](../../../COMMAND.md)

---

## 一、反例改前 vs 改后对照

| 编号与反例 | 改前现象（`codex_check_before.log`） | 改后验证结果（`counterexamples_after.txt`） |
|---|---|---|
| **C1** 六层优先级冲突（主配置 `[1.14,0,0.71]` / profile `[1.16,0,0.74]` + `scene='constrained_shelf_35'`） | 均被场景推导覆盖为 `[1.05,0,0.68]`；`CONFIG_PRECEDENCE_ORDER` 缺 `scene_workspace` | 按 `algorithm_defaults < scene_workspace < main_config < profile < experiment_overrides < caller_overrides` 统一重放；主配置得 `[1.14,0,0.71]`、profile 得 `[1.16,0,0.74]`、实验与调用方逐级覆盖；显式 `mapping_workspace` 高于自动推导并记录 `explicit_mapping_workspace:*`；三组默认工作区数字不变 |
| **C1** 直接加载 vs `with_overrides` 顺序差异 | `load(param_overrides=...).with_overrides(scene='open_table_50')` 丢失调用方中心值 | 直接与派生均由原始分层重放，二者同为 `[1.16,0,0.74]` 且 `resolved_config()` 逐键一致 |
| **C2** 切空场 / 非法 `scene={}` / 退役名 / 缺失 `profiles_dir` / 跨场景 `mapping_workspace` | `with_overrides(scene='empty')` 残留 `open_table_50`；`scene={}` 与 `scene_id` 冲突均通过；缺失 `profiles_dir` 静默忽略 | 切 `empty` 清除旧绑定并回到 `algorithms/mapping.yaml`（与 `load(scene='empty')` 一致）；`scene={}`、`scene='tabletop40'`、缺失 `profiles_dir`、以及 `mapping_workspace.scene_id != scene.scene_id` 均抛 `ModuleConfigError` |
| **C2** 关闭货架侧壁或桌面灯光后溯源无变化 | `provenance()['scene']` 改前前后完全一致 | `provenance()['scene']` 完整导出结构/灯光开关、`asset_pack`、`objects_sha16`、`n_static_parts`（37 vs 31）与 `static_geometry_sha256`，修改场景即产生可追溯差异 |
| **C3** 直接构造类元数据失真与空白目标名 | `OpenTableSceneCfg()` / `ConstrainedShelfSceneCfg()` 标 `asset_pack='mixed'` 却仅 8 物体；接受 `asset_pack='typo'`、跨族 `scene_id` 与 `' bottle '`（读 `target_path` 才报 `KeyError`） | 直接构造类默认 `asset_pack='builtin'`（8 物体、`'bottle'`），与具名工厂 `'mixed'`（20 物体）严格自洽；`__post_init__` 拒绝非法/不匹配 `asset_pack`、跨族 `scene_id` 与含首尾空白的目标名 |
| **S1** `WorkcellScene.reset` 错误布局写入与半写污染 | `{'can_typo': ...}` 静默停放真 `can`；`NaN` 与零四元数直接写入刚体 | 两阶段事务式校验（先校验 `active_target`、全量对象名、有限实数、非零四元数归一化，再统一提交）；错名、`NaN`/`Inf`、零四元数、最后一项非法在两类正式场景均于首次写入前抛 `ValueError`（写次数为 0 且 `active_target_name` 不变）；保留未指定对象自动停放 |
| **E1** 矛盾中止、缺执行字段与不完整轨迹段 | `aborted=True`、`abort_reason='STOP'`、缺 `processing_run_id` / `source_capture_run_id` / `contact_entity_switched`、单拍抽出、300 步未说明跳步、逆序 `6_post_lift` 均误报 `category_grasp_success=True` | 中止证据优先覆盖 `completed_all_stages=True`；缺失执行元数据直接拒绝；默认 `evaluation_scope='full_episode'` 核对 `stage_records` 首尾/数量/重复与 `6_post_lift` 合法外抬衔接（合法外抬间隔通过，缺首/缺尾/缺中/重复阶段/未说明间隔均拒绝）；`evaluation_scope='segment_diagnostic'` 保留局部量测同时显式标明 `full_episode_evidence_verified=False`、`category_grasp_success=False` |
| **入口对齐** 模块 CLI、`tools/diagnostics` 与旧测试 | `modules profile --scene tabletop40` 退出 0；8 份诊断脚本含旧 `--scene` 常量；`test_experiment1_scene.py` L62 失败 | `modules {profile,doctor} --scene` 与 GUI 统一限定为 `('empty','open_table_50','constrained_shelf_35')`（`tabletop40` 退出 2）；`check_wrist_camera.py` 与 `check_parallel_gripper.py` 适配 `open_table_50` 及动态场景名；6 份旧 M0/40cm/`experiment1_table50` 诊断脚本明确退役不再向 GUI 发送失效参数；`test_experiment1_scene.py` 5/5 通过（4 项历史几何用例不变） |

---

## 二、修改文件清单（20 份源码/测试/指南 + 本报告）

- **配置与 CLI**：[infrastructure.py](../../../mobile_manipulator/modules/infrastructure.py)、[__main__.py](../../../mobile_manipulator/modules/__main__.py)、[infrastructure.md](../../guides/infrastructure.md)
- **场景与事务式 Reset**：[workcell.py](../../../mobile_manipulator/scene/shared/workcell.py)、[builder.py](../../../mobile_manipulator/scene/shared/builder.py)、[open_table/config.py](../../../mobile_manipulator/scene/open_table/config.py)、[constrained_shelf/config.py](../../../mobile_manipulator/scene/constrained_shelf/config.py)
- **严格事后评测**：[strict_episode_eval.py](../../../mobile_manipulator/evaluation/strict_episode_eval.py)
- **诊断工具对齐与退役**：[check_wrist_camera.py](../../../tools/diagnostics/check_wrist_camera.py)、[check_parallel_gripper.py](../../../tools/diagnostics/check_parallel_gripper.py)、`tools/diagnostics/{check_base_table_safety,check_dynamic_occluder,check_experiment1_scene,check_ground_truth_grasp,check_occlusion_scene,check_tabletop_scene}.py`
- **回归测试**：[test_infra01_config_system.py](../../../tests/integration/test_infra01_config_system.py)、[test_infra01_r3_logic_fixes.py](../../../tests/integration/test_infra01_r3_logic_fixes.py)、[test_infra02_config_scene_and_strict_fixes.py](../../../tests/integration/test_infra02_config_scene_and_strict_fixes.py)、[test_experiment1_scene.py](../../../tests/legacy/test_experiment1_scene.py)

各文件精确 SHA-256 见归档 `changed_files_sha256.json`。

---

## 三、根 `README.md` 同步修改对照（按约束未直接编辑根文档）

遵照项目冻结规则未改动 [README.md](../../../README.md)，供长期文档负责人同步以下三处过时 GUI 场景名：

| 行号 | 当前文本 | 建议改为 |
|---|---|---|
| L58 | `\| 环境 \| Python \`get_scene_cfg\` 别名 \| GUI \`--scene\` 参数 \| 几何特点 \|` | `\| 环境 \| 正式场景 ID（Python / GUI / CLI 统一） \| 几何特点 \|` |
| L60 | `\| 开放桌面 \| \`open_table_50\` \| \`exp04_table50_mixed\` \| 无侧壁、背板和顶板 \|` | `\| 开放桌面 \| \`open_table_50\` \| 无侧壁、背板和顶板（5 静障盒，支撑面 0.50 m） \|` |
| L61 | `\| 三层货架 \| \`constrained_shelf_35\` \| \`exp04_rack35_mixed\` \| 操作层净高 35 cm，含侧壁、背板和顶板 \|` | `\| 三层货架 \| \`constrained_shelf_35\` \| 操作层净高 35 cm，含侧壁、背板和顶板（37 静障盒） \|` |
| L71 | `--scene exp04_table50_mixed --camera-profile real_intrinsics --camera-preview \` | `--scene open_table_50 --camera-profile real_intrinsics --camera-preview \` |

---

## 四、回归验证结果、保护范围与未测风险

- **纯 CPU 定向回归（17 份测试文件，140 个独立用例）**：`python3 -B` 与 `python3 -O -B` 均 **140/140 全部通过**（含 `tests/legacy/test_experiment1_scene.py` 5/5、`tests/integration/test_infra02_config_scene_and_strict_fixes.py` 13/13、`tests/integration/test_modular_registry_and_switching.py` AST 冻结校验全部通过）；6 份纯 CPU 示例（`demo_infrastructure` + `example_01..05`）全部通过；`python3 -B tools/manage_docs.py check` 0 个问题。
- **保护边界与历史归档**：四份长期根文档、`CarNav/`、`third_party/`、`description/`、`mobile_manipulator/config/values/`、`launch/experiments/` 均 0 修改；4 份既有维护与复核归档（`infra01`、`codex_review` 1、`infra02`、`codex_review` 2）`manifest.sha256` 全部完好；未执行任何 Git 写操作。
- **未测范围与剩余风险**：
  1. 本轮严格纯 CPU 离线执行，未启动 Isaac Sim 仿真/渲染、未加载 GPU 权重、未连接实机/ROS/NUC；`check_wrist_camera.py` 与 `check_parallel_gripper.py` 适配 `--scene open_table_50` 仅做了静态语法与参数对齐检查，尚未在 Isaac Sim 中实跑物理验证。
  2. `WorkcellScene.reset` 事务式校验通过内存替身对象验证，真实 PhysX `RigidObject.write_root_state_to_sim` 集成需在后续 `exp22+` Isaac Sim 启动时联合确认。
  3. 历史冻结实验（exp01–exp21E）未重新运行；`strict_grasp_executor.py` 与 `strict_episode_eval.py` 仍保持离线验证状态，不赋予历史脚本在线物理执行资格。
