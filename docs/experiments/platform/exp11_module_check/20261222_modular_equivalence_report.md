# 模块化重构与场景/测试归档 · 离线配对等价性与审计验证报告

- **验证日期**：2026-12-22
- **重构前备份基线**：Git `HEAD = 76b410cadda3fea4e27796950312c9fc2e45e419`（归档 `generated/archives/pre_modular_76b410c/`）
- **验证脚本**：`launch/experiments/exp11_module_check/capture_baseline.py`（Stage 0）与 `launch/experiments/exp11_module_check/verify_modular_equivalence.py`（重构后）
- **原始证据目录**：
  - 重构前基准：`generated/experiments/exp11_module_check/20261222_pre_refactor_baseline/`
  - 重构后报告与清单：`generated/experiments/exp11_module_check/20261222_post_refactor_verify/`（含 22 项 `manifest.sha256`）
- **验证范围边界**：全程零 Isaac Sim 启动、零物理基线修改、零新科学实验批次；所有 GPU 环境严格在单卡 RTX 2060（6 GiB）上串行执行。

---

## 一、核心模块重构前后配对等价性结果（四运行环境实测）

| 验证模块与方法 | 运行环境 | 对照样本 | 离散行为匹配（ID/顺序/成败/阶段/翻转） | 连续最大误差（位置/角度/关节/净空） | 结论 |
|---|---|---|---|---|---|
| 分割：`oracle_controlled` | 基础 CPU (`/usr/bin/python3`) | C02 v0 | 掩膜 SHA256 100% 一致 | 0 像素差 | **PASS (完全一致)** |
| 分割：`degraded_controlled` (`N2_moderate, seed=101`) | 基础 CPU | C02 v0 | 掩膜 SHA256 100% 一致 | 0 像素差 | **PASS (完全一致)** |
| 分割：`replay_precomputed_masks` | 基础 CPU | C02 v0 | 掩膜 SHA256 一致，显式标 `replay_precomputed_masks` | 0 像素差 | **PASS (完全一致)** |
| 分割：`semantic_lite_unet` | `env_curobo` (CPU) | C02 v0 | 掩膜 SHA256 与 `target_found` 100% 一致 | 置信度差 `0.0` | **PASS (完全一致)** |
| 抓姿+四阶段：`centered_analytical` | 基础 CPU | C02 2v | 24 候选 / 7 可行，ID/顺序/阶段统计全一致 | `0.0 mm / 0.0° / 0.0 rad` | **PASS (比特级一致)** |
| 抓姿+四阶段：`offcenter_analytical` | 基础 CPU | C02 2v | 38 候选 / 8 可行，ID/顺序/阶段统计全一致 | `0.0 mm / 0.0° / 0.0 rad` | **PASS (比特级一致)** |
| 抓姿+四阶段：`offcenter_pos_only` | 基础 CPU | C02 2v | 38 候选 / 8 可行，ID/顺序/阶段统计全一致 | `0.0 mm / 0.0° / 0.0 rad` | **PASS (比特级一致)** |
| 抓姿+四阶段：`offcenter_analytical`（拒止例） | 基础 CPU | C10 2v | 18 候选 / 0 入规划，Stage 2 拒绝原因全一致 | `0.0 mm / 0.0°` | **PASS (比特级一致)** |
| 抓姿+四阶段：`cached_proposals_readonly` (`edgegrasp_std`) | 基础 CPU | C08 2v | 150 候选 / 1 可行 (`edgegrasp_std_0002`)，显式标 `cached_readonly_replay` | `0.0 mm / 0.0 rad` | **PASS (比特级一致)** |
| 抓姿（实时）：`vgn_pretrained` | `env_curobo` (CPU) | C02 2v | 1/1 目标关联候选，ID/顺序一致 | `0.0 mm / 0.0° / score 0.0` | **PASS (比特级一致)** |
| 抓姿（实时）：`edgegrasp_std` (`seed=42`) | `env_edgegrasp` (CUDA) | C08 2v | 50/50 候选，ID/顺序完全一致 | `0.0 mm / 1e-6° / width 0.0 mm / score 0.0` | **PASS (数值一致)** |
| 抓姿（实时）：`graspgenx_diff` (`N=64, seed=42`) | `env_graspgenx` (CUDA) | C02 2v | 64/64 候选，ID/顺序完全一致 | `0.000133 mm / 0.000681° / width 0.000112 mm / score 3.31e-6` | **PASS (FP32 容差内一致)** |
| 独立 IK：`dls_constrained_ik` | 基础 CPU | 12 端点 × 8 种子（96 支） | 96/96 `success` 与种子归属 100% 一致 | `0.0 rad / 0.0 mm / 0.0°` | **PASS (比特级一致)** |
| 独立 IK：`curobo_batch_ik` (`verify_only=True`) | `env_curobo` (CUDA) | 12 端点 × 8 种子（96 支） | 96/96 `success`、96/96 `feasible`、种子集合 100% 一致 | `0.0 rad / 0.0 mm / 0.0°` | **PASS (比特级一致)** |
| 独立 IK：`curobo_batch_ik` (`optimize`) | `env_curobo` (CUDA) | 12 端点 × 8 种子（96 支） | 96/96 `success` 完全一致；35/35 收敛支 `feasible` 完全一致（注 1） | 收敛支 `1.5e-5 rad / 0.00041 mm / 0.00029°` | **PASS (收敛解一致)** |
| 完整规划：`self_grasp_planner_6d` | 基础 CPU | C02 正例 / C10 负例 / C08 网例 | 3/3 `valid / failure_stage / flip / OBB pair` 全一致 | `0.0 rad / 0.0 mm / 0.0°` | **PASS (比特级一致)** |
| 完整规划：`curobo_grasp_planner` | `env_curobo` (CUDA) | C02 正例 / C10 负例 / C08 网例 | 3/3 `valid / independent_audit_valid / failure_stage / flip` 全一致 | TCP 误差差 `0.0 mm / 0.0°` | **PASS (完全一致)** |
| 局部环境、双轨诊断、v2 评测、候选库与接触审计 | 基础 CPU | C02 2v + 14 步接触模拟流 | `UnifiedLocalEnvironment`、在线/离线诊断、`compound_geom_eval` v2、`GraspCandidateStore`、`PhaseContactAuditor` 逐字段全等 | `0.0` | **PASS (比特级一致)** |

> **注 1（`curobo_batch_ik` `optimize` 非收敛支说明）**：按 `input_seed_index` 对齐后，全部 96 条种子通道的 `success` 判定 96/96 完全一致（35 条收敛支 `feasible` 35/35 一致，关节最大差 `1.5e-5 rad`）；剩余 61 条未收敛失败支（位姿误差 30–110 mm，`success=False`）中有 10 条因 CUDA Warp LM 浮点微扰落入相邻局部极小导致 `feasible`（非收敛点自/外碰位）翻转，不影响任何收敛解与 `verify_only` 比特级一致性。

---

## 二、结构不变量、依赖隔离与严格报错审计

1. **轻量导入与零重依赖**：在基础环境导入 `mobile_manipulator.modules` 并渲染 12 类 56 项目录（`16,956` 字符），已证实 `sys.modules` 中 **0 项**加载 `torch / curobo / isaacsim / omni / matplotlib / open3d / trimesh`；`perception/rgbd.py` 延迟导入 `matplotlib` 生效。
2. **AST 跨包依赖审计（覆盖 `mobile_manipulator/` 全部 167 个 `.py` 文件）**：
   - 反向导入 `launch.*`：**`0`**；
   - 非兼容桩在线包导入 `evaluation.*` / `compound_geom_eval` / `m2b_offline_eval`：**`0`**；
   - 非 `tasks/` 模块导入 `tasks.grasp_executor_6dof`：仅余 `control/mobile_base_nav.py:263` 一处已记录的延迟执行钩子（`_move_arm_tracked`）。
3. **在线 / 离线真值物理隔离实证**：将 `C02_shelf_simple_box` 复制至临时目录并**物理删除 `offline_gt_meta.json` 与 `offline_gt.npz`**，同时挂载 `sys.addaudithook` 禁止任何含 `offline_gt` 路径的 `open()` 调用，运行 `grasp_offcenter.yaml` 完整在线管线结果与 Stage 0 比特级一致，违规打开次数 **`0`**。
4. **冻结不变量与特殊兼容性核验**：
   - `mobile_manipulator/sim/runtime.py` SHA256 与 Stage 0 **100% 一致（字节零改动）**；
   - `tasks/grasp_executor_6dof.py` 中 `_apply_optional_base_hold`、`_move_arm_tracked`、`execute_grasp_6dof` 三个执行函数的 AST 哈希与 Stage 0 **3/3 100% 一致**；
   - `BatchIK.solve` 中供 `exp10_batch7/profile7.py` 匹配的 8 条行前缀位置与 Stage 0 **8/8 100% 一致**；
   - `exp09_batch6/chains.py` 的 `unittest.mock.patch.object(cp, 'build_curobo_robot_config_dict', ...)` 经规范模块别名桩实测穿透生效；
   - 新旧路径 20 对核心类/函数身份（`is`）与 `scene/legacy`、`tasks/legacy` 兼容桩 100% 通过；
   - 16 个顶层包/子包均在独立全新子进程中验证导入成功，彻底消除循环导入隐患。
5. **严格报错（零静默回退）**：实测验证 11 类非法/缺依赖调用均精准抛出预期异常（`ModuleConfigError` / `ModuleDependencyError` / `UnsupportedCombinationError` / `NotImplementedError`），包括非法生成器 ID、未知配置键、基础环境调用 6 类重依赖模块、规划器非法 `ik_backend` 覆盖（`self_grasp_planner_6d` 与 `curobo_grasp_planner` 双方均拦截）、对纯运动学 `dls_constrained_ik` 要求场景碰撞检查，以及无 `predict_fn` 调用 `instance_slot`。

---

## 三、场景重构等价性与测试体系验证结果

1. **全量 22 场景预设与基准任务等价性**（`tests/scenes/test_scene_presets_and_equivalence.py`）：
   - 与重构前基准 `scene_and_tasks_baseline.json` 逐字段比对：全部 **22/22** 场景预设（配置类、`asdict` 全部字段、`entity_roles`、`target_path`、`table_center`、`target_position`、`static_box_specs`、全部物体规格与路径）**100% 完全一致**；
   - 正式主入口验证：`get_scene_cfg('open_table_50') == get_scene_cfg('exp04_table50_mixed') == build_open_table_scene_cfg()`，`get_scene_cfg('constrained_shelf_35') == get_scene_cfg('exp04_rack35_mixed') == build_constrained_shelf_scene_cfg()`，且 `ycb / builtin / 30cm` 全部变体逐字段等价；
   - 基准任务零破坏验证：`SHELF_VIEWPOINTS_Q_RAD`、S1–S7、M2D 基准、**封存未见测试集 H1–H4（4 项）**、`rack_dev_v01`（20 项）、Batch 1 `C01–C10`（10 项）及 4 份随机货架 JSON（144 场景，经 `tasks/data/*.json` 与 `tasks/*.json` 符号链接双路径加载）全部 **100% 完全一致**。
2. **分类测试发现与执行审计**（修复了原 `test_unified_local_env_and_candidate_store.py` 未继承 `unittest.TestCase` 导致 `unittest discover` 静默跑 0 测的遗漏）：
   - `tests/perception`（`unittest discover`）：**5/5 PASS**
   - `tests/grasping`（`unittest discover`）：**10/10 PASS**
   - `tests/scenes`（`unittest discover`）：**14/14 PASS**
   - `tests/integration`（`unittest discover`）：**10/10 PASS**
   - `tests/foundation`（基础 Python 无仿真 3 项：`test_contact_safety` / `test_launch_device` / `test_sim_runtime_commands`）：**39/39 PASS**
   - `tests/legacy`（`unittest discover`）：**9/9 PASS**
   - **合计基础离线回归：`87/87 PASS`**；另在 `env_curobo` 中实测 `tests/foundation/test_dynamic_occluder.py`：4/5 生命周期/OBB/GPU 项 PASS，仅保留重组前既有 M2A `MultiObjectTableSceneCfg.occluder` 预存差异（未弱化任何断言）；`test_contact_policy.py` 与 `test_configuration.py` 同样保持重组前原状未弱化；`test_parallel_gripper.py` / `test_wheel_visuals.py` 需 `pxr` 离线 USD 环境；`tests/` 根目录 Beta1/2/3 物理验收脚本路径与自检结构保持原位未破环。

---

## 四、第五至第七批 15 份历史校验清单审计与当前工作区差异披露

1. **原始校验清单完整性**：`sha256sum --quiet -c generated/archives/pre_modular_76b410c/manifests.sha256` **通过**（未改动任何一份历史 `.sha256` 文件）。
2. **历史源码基线独立复核**（按决议 §1 通过 `git archive 76b410c` 在临时目录挂载 `generated / third_party / description` 核验）：**`15 / 15` 份历史校验清单全部通过**。
3. **当前工作区直接核验差异披露**（`generated/experiments/exp11_module_check/20261222_post_refactor_verify/historical_manifest_audit.json`）：
   - 全部 `1,249` 条清单条目中：**`1,243` 条字节未变**、**`0` 条缺失**、仅以下 **5 个按决议迁移的项目源码文件**发生预期哈希变化（共涉及 6 条条目）：

| 变更文件（均在决议允许迁移范围内） | 原 SHA256 前 12 位 | 现 SHA256 前 12 位 | 涉及历史清单 |
|---|---|---|---|
| `mobile_manipulator/planning/__init__.py` | `6836257b47e7` | `c113fa2200ed` | `exp10_batch7/.../dependencies.sha256` |
| `mobile_manipulator/planning/curobo_batch_ik.py` | `3699d40dcd82` | `dee7a9e90cc8` | `exp09_batch6/.../manifest.sha256`, `exp10_batch7/.../dependencies.sha256` |
| `mobile_manipulator/planning/curobo_grasp_planner.py` | `30c21b350cd4` | `edca2e42c5d8` | `exp10_batch7/.../dependencies.sha256` |
| `mobile_manipulator/planning/curobo_xarm6_model.py` | `a6c2faeab603` | `5d3a156e514a` | `exp10_batch7/.../dependencies.sha256` |
| `mobile_manipulator/tasks/grasp_executor_6dof.py` | `3bddb4291ca8` | `fafcced6fe95` | `exp10_batch7/.../dependencies.sha256` |

4. **新版本校验清单**：已生成 `generated/experiments/exp11_module_check/20261222_post_refactor_verify/manifest.sha256`（22 个重构前后 JSON 证据文件）并通过 `sha256sum --quiet -c` 自检；全部新增路径均经 `git check-ignore` 确认未被 `.gitignore` 误吞。

---

## 五、本轮未做物理复验项目与后续注意事项

1. **Isaac Sim 真实 PhysX 物理执行未在本轮重跑**（按任务边界禁止启动 Isaac Sim）：
   - 虽然已通过 `sim/runtime.py` SHA256 零改动、3 个冻结执行函数 AST 哈希零改动以及 22 场景预设逐字段等价把风险压到最低，但在进入下一批正式科学实验前，仍建议在 `env_isaaclab` 中跑一次轻量冒烟核验（如单幕 `exp04_rack35_mixed` / `exp04_table50_mixed` 建场与 `execute_grasp_6dof`、以及 `tests/foundation/test_parallel_gripper.py`、`test_wheel_visuals.py`）。
2. **`vn_edgegrasp` / `graspgenx_moe` / `graspgenx_moe_dense_side`** 本轮共享已实测的 `EdgeGraspProtocolGenerator` 与 `GraspGenXProtocolGenerator` 工厂路径，未逐变体重复跑全池 GPU 推理；正式使用前可按 `COMMAND.md` 单例抽检。
3. **历史既有两条基础测试漂移**（`tests/foundation/test_contact_policy.py` 与 `tests/foundation/test_configuration.py`）在本轮未改动其断言，留待独立评审确认是否需要单独更新历史测试夹具或显式限定测试范围至 `LEGACY_SCENE_NAMES`。
