# 基础设施配置与课题代码接入

本指南面向硕士课题《受限操作环境下移动机械臂自主抓取方法研究》的后续研究者与导师，说明统一配置分层、日常模块切换、Profile 组合、静态校验边界与纯 CPU 快速上手示例。

当前研究基线经过 `infra01_maintainability_refactor` 与 `infra02_config_scene` 配置纠错、两类正式场景收敛及公共逻辑缺陷修复（纯 CPU 离线验证）；**所有尚未经过 Isaac Sim 连续物理验收或实机验收的模块继续保持 `eligible_for_physical_submission = False`、`physical_executed = None`、`physical_success = None`**。最近一次 C06 双视回放复核见 [exp21E 复核](../reviews/2026-12/20261225_1337_exp21e_closeout.md)，完整公共源码目录架构见 [公共源码架构与开发指南](source_architecture.md)。

---

## 一、四层配置架构与目录组织

配置按职责严格划分为四层，避免实验输入、算法参数、机器人硬件参数和评价标准混写：

```text
mobile_manipulator/config/
├── infrastructure.yaml          # [日常唯一主入口] 六类基础设施模块选择与少量覆盖
├── yaml_loader.py               # 严格 YAML/JSON 加载器（拒绝重复键、非有限数 NaN/Inf）
├── values/                      # A. Robot / Runtime（硬件/控制/相机/夹爪/仿真冻结默认值）
│   ├── arm.yaml
│   ├── base.yaml
│   ├── camera.yaml
│   ├── gripper.yaml
│   ├── runtime.yaml
│   └── simulation.yaml
├── algorithms/                  # B. Infrastructure（各方法独立参数默认值，按方法 ID 隔离）
│   ├── segmentation.yaml
│   ├── mapping.yaml
│   ├── grasp_generation.yaml
│   ├── reachability.yaml
│   ├── ik.yaml
│   └── planning.yaml
├── profiles/                    # B. 预定义组合档位（显式区分 CPU / GPU / 受控真值）
│   ├── cpu_baseline.yaml
│   ├── gpu_research.yaml
│   └── controlled_oracle.yaml
└── *_cfg.py                     # 冻结 Python 配置类（直接读取 config/values/*.yaml）
```

四类边界：
- **A. Robot / Runtime (`config/values/` + `*_cfg.py`)**：机器人硬件、关节/底盘/夹爪控制、相机内参、运行时与仿真默认值。物理参数与安全上限冻结，不因算法实验随意改动。
- **B. Infrastructure (`infrastructure.yaml` + `algorithms/` + `profiles/`)**：六类可替换核心算法（分割、建图、抓姿生成、可达性先验、独立 IK、完整规划）的选择与各自构造参数。
- **C. Task (`scene/` + `tasks/scenarios/` + `tasks/data/`)**：两类正式研究场景（`open_table_50`、`constrained_shelf_35`）、中性工作台几何参数、初始布局（单一数据来源 `tasks/data/*.json`）、目标类别与成功判据；并可显式绑定到地图工作区（`load_infrastructure(scene='open_table_50')`）。历史场景别名仅通过 `scene/catalog.py::resolve_legacy_scene_cfg()` 供历史脚本回读，不作为公开正式场景。
- **D. Experiment (`launch/experiments/<exp_id>/`)**：随机种子、对照组、预算、输出目录与记录策略，独立保存在各实验目录，绝不塞入公共总配置。

---

## 二、日常只需改一份配置

日常替换分割器、建图器、抓取生成器、可达性先验、独立 IK 或规划器，只需编辑 [infrastructure.yaml](../../mobile_manipulator/config/infrastructure.yaml) 的 `selection`：

```yaml
selection:
  segmentation: yoloe_text_seg        # 可选: yolo26_coco_seg, semantic_lite_unet, oracle_controlled, degraded_controlled, none
  mapping: nvblox_torch_mapper        # 可选: curobo_v2_mapper, none
  grasp_generation: edgegrasp_std     # 可选: offcenter_analytical, centered_analytical, offcenter_pos_only, vgn_pretrained, vn_edgegrasp, graspgenx_*
  reachability: comfort_rm4d          # 可选: none
  ik: dls_constrained_ik              # 可选: curobo_batch_ik
  grasp_planning: curobo_grasp_planner # 可选: self_grasp_planner_6d
```

- 切换后端时**不会**继承上一个后端的参数（`algorithms/*.yaml` 按方法 ID 严格隔离）；通过 `infra.with_overrides(...)` 从方法 A 切到方法 B 再切回 A 时，保留方法 A 原显式参数且不修改原对象。
- 直接加载（`load_infrastructure`）、派生覆盖（`with_overrides`）、CLI、`doctor`（`inspect_health`）与模块工厂（`create`）共用同一份最终解析结果与同一套资源路径解析逻辑，不存在“doctor 查一处路径、工厂读另一处路径”的错配。
- 所有显式参数键（包括**未选中方法**的显式参数）都会在加载时执行拼写与类型校验；跨层上下界（如 `depth_min_m < depth_max_m`）在合并全部覆盖层后再做终态校验，且无论先改下界还是先改上界行为一致。
- `algorithms_dir` 缺失或缺少六类必备算法 YAML 中的任意一份时会直接报错，绝不静默回退到硬编码默认值。
- 兼容历史单文件格式（含 `selection` + `params` 的自定义 YAML/JSON 文件仍可直接传入 `load_infrastructure(path)`）。
- 相对资源路径（权重、RM4D 地图等）始终按项目根目录 `MOBILE_MANIPULATOR_ROOT` 解析（也可显式传 `project_root=...`），从仓库外任意工作目录调用均一致。

### 配置覆盖优先级（由低到高）

1. `algorithm_defaults`：`mobile_manipulator/config/algorithms/<category>.yaml`
2. `scene_workspace`：当显式传入 `scene='open_table_50' | 'constrained_shelf_35'` 或合法场景对象时，由场景几何自动推导的世界坐标建图工作区（`grid_center_w`、`extent_meters_xyz`）；同层内显式 `mapping_workspace` 高于自动推导并核对 `scene_id` 一致性，切回 `scene='empty'` 自动清除旧场景绑定。CLI `--scene` 与 GUI 一致，仅接受 `empty`、`open_table_50`、`constrained_shelf_35`（历史场景仅通过 `resolve_legacy_scene_cfg()` 隔离回读）。`provenance()['scene']` 同步导出结构/灯光开关、资产包、物体摘要与静态几何 SHA-256。
3. `main_config`：`mobile_manipulator/config/infrastructure.yaml`（或显式传入的配置文件）
4. `profile`：`mobile_manipulator/config/profiles/<profile>.yaml`（仅当显式指定 `profile=` 时生效）
5. `experiment_overrides`：实验脚本显式传入的 `experiment_overrides`
6. `caller_overrides`：CLI `--set` / `--param` 或调用方 `overrides` / `param_overrides` / `with_overrides(...)`

调用 `infra.summary()` / `infra.render_summary()` 或 CLI `--summary` 可在无 GPU 环境下直接查看最终配置总览，包括：六类方法、参数来源、被 `profile` 或调用方覆盖的主配置差异（`overridden_from_main`）、资源绝对路径与存在性、所需隔离环境、绑定场景几何与地图世界坐标工作区。

### 哪类脚本读取本入口 vs 仍自带实验配置

| 入口类别 | 是否读取 `infrastructure.yaml` | 说明 |
|---|---|---|
| 公共配置 CLI 与 Python API | **是** | `python3 -B -m mobile_manipulator.modules {profile,doctor,...}`、`mobile_manipulator.modules.load_infrastructure()` |
| 纯 CPU 接入示例与体检工具 | **是** | `tools/diagnostics/demo_infrastructure.py`、`example_01..05_*.py` |
| 未来新研究策略 / 新实验（exp22+） | **建议统一读取** | 通过 `load_infrastructure(profile=..., scene=..., experiment_overrides=...)` 构造模块并落盘 `resolved_config()` + `provenance()` |
| 历史已冻结实验脚本 (`launch/experiments/exp01..exp21*`) | **否（各自自带冻结 CLI/配置）** | 保持历史复现原样，本轮未强行改写其入口 |
| 独立仿真 GUI (`launch/mobile_manipulator_gui.py`) | **否（读 `config/values/*.yaml` + `scene/catalog.py`）** | 仅负责仿真场景加载与人工遥操作，不构造算法后端 |

---

## 三、三大内置 Profile 与关键限制

| Profile | 定位与适用场景 | 禁用/受控状态 | 环境依赖 |
|---|---|---|---|
| `cpu_baseline` | 纯 CPU 开发、解析抓取、独立 DLS IK 与自研规划（合成输入或离线回放） | `segmentation=none`, `mapping=none`, `reachability=none`（不伪造 CPU ESDF 建图器） | 基础 Python 3.10 + NumPy/SciPy/PyYAML |
| `gpu_research` | 多阶段 GPU 研究组合（YOLOE + nvblox_torch + EdgeGrasp + ComfortRM4D + cuRobo） | 在线安全标记 `online_safe=True`，但跨多隔离环境 | 需按阶段分别在 `env_vision_seg` / `env_nvblox` / `env_edgegrasp` / `env_curobo` 中构造 |
| `controlled_oracle` | 理想分割上界对照与离线诊断（`oracle_controlled`） | **`controlled_oracle=True`**, `online_safe=False`, `mapping=none`；**严禁冒充真实在线自主抓取** | 基础 Python 3.10 |

> [!IMPORTANT]
> **必须注意的工程语义边界**：
> 1. **四层状态严格分离**：`inspect_health()` / `doctor` 将 `config_valid`（配置可解析）、`dependencies_available`（当前 Python 依赖包可找到）、`resources_available`（权重/地图/第三方目录路径存在）与 `runtime_verified`（是否经实际运行验证）四项独立报告，且仅用 `importlib.util.find_spec` 与路径存在性检查，**绝不触发 `torch`/`Isaac`/`cuRobo`/`nvblox` 导入**。同时 `requires_gpu` 与 `controlled_oracle` 会按最终有效模块组合重新计算，任何配置均强制保持 `eligible_for_physical_submission = False`。
> 2. **独立 IK 不替代规划器内部求解器**：`self_grasp_planner_6d` 内部固定绑定 `dls_constrained_ik`，`curobo_grasp_planner` 内部固定绑定 `curobo_internal_ik`；跨绑定覆盖会被静态校验直接拒绝（`UnsupportedCombinationError`）。
> 3. **cuRobo 规划器未自动消费 ESDF**：当前研究基线（exp21E）采用静态盒 + 目标代理进入 cuRobo，外部体素 ESDF 用于独立后验碰撞否决；配置中选中 `nvblox_torch_mapper` + `curobo_grasp_planner` 不代表规划器内部自动启用 ESDF 避障。
> 4. **三类深度范围含义不同**：传感器有效深度掩膜 `valid_depth`、分割深度校验范围（0.05–2.2 m）、建图截断/深度范围（`depth_min_m` / `depth_max_m`）各自独立，不可混用。
> 5. **夹爪假设与 RM4D 标定**：EdgeGrasp / VGN / GraspGenX 原始输出遵循各自夹爪系，经 `GripperFrameAdapter` 显式适配至本平台 xArm6 厚指平行夹爪；RM4D 离线地图按固定标定参考点构建，与单候选自适应 `tcp_offset_z_m` 不同。
> 6. **实机配置**：暂不提供可执行实机控制 profile；实机只读采集见 `mobile_manipulator/real_io/`（独立部署 NUC，未实机验收）。

---

## 四、严格静态校验与 CLI 体检

所有配置加载（含新 `load_infrastructure` 与旧 `modules/pipeline.py`）均共用严格解析与静态校验，在构造后端之前即拒绝：
- 重复 YAML / JSON 键、JSON `NaN` / `Infinity`；
- 未知模块 ID、跨类别模块 ID、不存在的 profile、非 `configurable` 模块（`standalone_only` / `historical_experiment`）；
- 错误参数类型、`bool("false")` 隐式转换、`NaN`/`Inf`、拼写错误字段；
- 非法分辨率/地图尺寸（0 体素或负值）、非法深度范围（`depth_min_m >= depth_max_m`）、非法预算（`<= 0`）；
- 禁用组合（如 `dls_constrained_ik` 传 `require_scene_collision=True`、规划器错配 `ik_backend`、GPU 建图器传 `device=cpu`）；
- `with_overrides(...)` 覆盖后强制重验；显式禁用的 `segmentation=none` / `mapping=none` 禁止静默 `create()`（`reachability=none` 保持返回 `None`）。

常用只读 CLI（零 GPU、零仿真，任意工作目录可执行）：

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules categories
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules list --availability configurable
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules profiles
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules profile --profile cpu_baseline --provenance
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules profile --scene open_table_50 --summary
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules doctor --profile cpu_baseline --summary
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules doctor --profile gpu_research --summary

# 纯 CPU 实际单步替换示例（不启动 GPU，直接验证生效项与解析路径）
# 1) 只换分割器（yoloe_text_seg -> yolo26_coco_seg）
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules profile --set segmentation=yolo26_coco_seg --summary
# 2) 只换建图器（nvblox_torch_mapper -> curobo_v2_mapper）并绑定受限货架工作区
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B -m mobile_manipulator.modules profile --set mapping=curobo_v2_mapper --scene constrained_shelf_35 --summary
```

---

## 五、纯 CPU 快速上手示例（无 Isaac Sim / 无 GPU）

以下 6 个脚本仅需 Python 3.10 + NumPy + SciPy + PyYAML，均显式声明实际调用算法、合成数据来源、外部资源需求以及 `collision_checked=False` / `eligible_for_physical_submission=False`：

```bash
# 基础端到端解析抓取 + 预抓 IK 示例
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/demo_infrastructure.py

# 示例一：查看默认配置、全部 12 类能力、可选项与 CPU 体检
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_01_inspect_infrastructure.py

# 示例二：加载 cpu_baseline，在合成目标上生成抓姿并求抓取/预抓 IK
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_02_cpu_grasp_and_ik.py

# 示例三：仅通过配置切换 centered_analytical / offcenter_analytical 与 reachability 先验
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_03_config_backend_switching.py

# 示例四：高层策略接入骨架（查询 GraspCandidateStore 候选与多站位评价，选择动作）
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_04_high_level_policy_skeleton.py

# 示例五：单换分割器 / 单换建图器 + 桌面/货架/平移场景向双建图后端传递世界工作区
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 -B tools/diagnostics/example_05_config_swap_and_scene_workspace.py
```

---

## 六、隔离 Conda 环境职责

总配置按进程按需构造单个模块，**不自动切换 Conda 环境、不自动下载权重**，缺依赖时抛出 `ModuleDependencyError` 禁止静默降级：

| 环境名 | 负责模块 | 典型额外依赖 |
|---|---|---|
| 基础 Python CPU | 解析抓取、DLS IK、自研规划、OBB 碰撞审计、候选库、来源绑定、事后评测 | NumPy, SciPy, PyYAML |
| `env_vision_seg` | `yoloe_text_seg`, `yolo26_coco_seg` | PyTorch CUDA, ultralytics, 权重文件 |
| `env_nvblox` | `nvblox_torch_mapper` | PyTorch CUDA, nvblox_torch |
| `env_edgegrasp` | `edgegrasp_std`, `vn_edgegrasp` | PyTorch, PyG (`torch_geometric`, `torch_cluster`), `third_party/edge_grasp_network` |
| `env_graspgenx` | `graspgenx_moe`, `graspgenx_diff`, `graspgenx_moe_dense_side` | PyTorch CUDA, trimesh, `third_party/GraspGenX` |
| `env_curobo` | `curobo_v2_mapper`, `curobo_batch_ik`, `curobo_grasp_planner`, `vgn_pretrained`, `semantic_lite_unet` | PyTorch CUDA, `third_party/curobo` |
| `env_isaaclab` | Isaac Sim / Isaac Lab 仿真运行时、场景与传感器采集 | Isaac Sim / Isaac Lab 资产 |

跨环境分阶段流水线写法可参考 [exp21E 分阶段命令](../../launch/experiments/exp21_offline_exec_prep/COMMAND.md)，各阶段文件绑定与防篡改校验请使用公共模块 [provenance_binding.py](../../mobile_manipulator/evaluation/provenance_binding.py)。
