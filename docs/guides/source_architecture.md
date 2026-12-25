# 公共源码架构与研究开发指南

本指南面向新加入项目的研究人员与导师，说明 `mobile_manipulator/` 公共代码库的目录职责、调用边界、兼容层、已冻结底层、公共与实验侧边界，以及新增算法与高层策略的标准接入位置。配置细节请配合阅读 [基础设施配置指南](infrastructure.md)。

---

## 一、公共源码目录树与包职责

```text
mobile_manipulator/
├── config/                    # 四层配置系统：values/(硬件冻结), algorithms/(方法参数), profiles/(组合), infrastructure.yaml
├── contracts/                 # 零重依赖公共契约：GraspPose6D, TrajectoryPlan, 核验完整性评估, 夹爪几何, 数学工具, json_utils
├── modules/                   # 12 大能力目录聚合器(catalog.py)、统一配置入口(infrastructure.py)、旧流水线(pipeline.py)
├── assets/                    # 机器人与 YCB/场景资产注册表（物理资产与参数冻结）
├── scene/                     # 正式场景收敛目录与单一注册表（仅对外公开 open_table_50 / constrained_shelf_35 + empty 调试默认）
│   ├── catalog.py             #   单一正式场景注册表(FORMAL_SCENE_NAMES / PUBLIC_SCENE_NAMES) 与隔离的历史别名回读(resolve_legacy_scene_cfg)
│   ├── open_table/            #   正式场景一：50 cm 开放桌面配置与静态几何(5 盒，与旧桌面严格等价)
│   ├── constrained_shelf/     #   正式场景二：50 cm 操作层三层受限货架配置与静态几何(37 盒，支持 30/35 cm 净空与资产包参数)
│   ├── shared/                #   中性工作台几何/校验(workcell)、内置 8 实例目录(assets)、场景->地图工作区推导(workspace)、运行时场景装配(builder)
│   ├── occlusion_geometry.py  #   从旧 M0 遮挡任务迁出的纯几何射线-AABB 走廊校验辅助
│   ├── usd_collision_validator.py # 15 轴 OBB 校验器与静态结构形状构造（复用唯一场景几何定义）
│   └── legacy/                #   历史 40 cm / exp03 / exp04 场景预设隔离层（仅历史脚本回读，不在正式公开列表中）
├── sensors/                   # Isaac Sim 仿真腕部 RGB-D 相机采集接口（需 env_isaaclab）
├── real_io/                   # [独立部署] 实车 NUC ROS 2 只读采集与记录解析（零主包/仿真/GPU 依赖，禁止并入 perception/）
├── perception/                # 传感器侧纯感知层（已按职责分目录，原顶层路径均保留单对象兼容重导出）
│   ├── capture/               #   RGB-D 反投影(rgbd)、同步采集契约(sync_capture)、仿真回放(online_replay)、退化模型
│   ├── fusion/                #   多视角融合(multiview_fusion)、统一局部环境(unified_local_env)、TSDF、TaskFrame
│   ├── geometry/              #   单/多视角目标几何拟合(geometry_fit)、机器人本体深度过滤(robot_body_filter)
│   ├── real/                  #   实机采集审计(real_capture_audit)、相机量测(camera_metrology)、实机回放(real_replay)
│   ├── segmenters/            #   2D 实例分割协议(base) 与 YOLOE / YOLO26 适配器
│   ├── mappers/               #   统一体素 ESDF 契约(esdf_grid) 与 cuRobo V2 / nvblox_torch 建图器工厂（支持显式世界工作区透传）
│   ├── segmentation.py        #   分割工厂 + 在线输入上下文严格隔离器(build_segmenter_context / validate_online_segmenter_context)
│   ├── segmenter.py           #   BaseSegmenter、Oracle/Degraded 对照后端与轻量语义分割
│   └── mapping.py             #   局部建图与空间表达能力目录
├── grasping/                  # 通用抓取候选接口(interface)、多站位解耦候选库(candidate_store)、生成器工厂(generators/)
├── kinematics/                # 冻结 URDF 运动学链(chain)、舒适限位表、DLS IK、ComfortRM4D、独立 IK 工厂(ik.py)
├── planning/                  # 自研 6-DoF 规划器(self_grasp_planner)、cuRobo 封装(curobo/)、预抓安全核验(pregrasp_safety_verifier)、
│                              # 固定底盘外部静态碰撞分离核验(base_static_collision)、规划器切换工厂(grasp_planners.py)
├── control/                   # 底盘/机械臂/夹爪底层控制律、Common Action 语义、ContactSafety（核心物理语义冻结）
├── sim/                       # SimulationRuntime 物理步进核心(已解耦旧 TabletopScene/MultiObjectTableScene)、进程内命令编排(commands.py)、离线 GUI 参数解析层(gui_cli.py)
├── tasks/                     # 任务布局、执行与决策层（早期 4 个 M0 顶层转发已移除）
│   ├── scenarios/             #   标准任务布局权威实现：shelf_scenarios(C01-C10)、rack_dev_scenarios、randomized_shelf_scenarios（数据单一来源 tasks/data/*.json）
│   ├── data/                  #   布局 JSON 单一来源（4 个同目录/跨目录兼容软链接非重复数据）
│   ├── strict_grasp_executor.py # 严格执行入口（四阶段形状/有限性/容差/控制权核验，新代码优先使用）
│   ├── grasp_executor_6dof.py # 历史冻结执行器（3 个核心函数保持 AST 冻结以复现历史实验）
│   ├── mobile_active_actions.py # 动态候选动作空间
│   ├── mobile_baselines.py    # 冻结 B5 决策基线
│   └── legacy/                #   历史退役 M0 任务脚本隔离归档（不作为公共包默认导入路径）
├── envs/                      # 强化学习环境：active_view_env.py 与分离式提交模块 active_view_commit.py（显式区分 geometry_proxy_posthoc 与 full_physics_commit）
├── evaluation/                # 离线真值回放隔离(replay)、接触审计(contact_audit)、严格逐拍事后评测(strict_episode_eval)、
│                              # 统一输入绑定与来源校验(provenance_binding)、离线安全核验管线(offline_replay_safety_pipeline)
├── teleop/                    # 人工遥操作入口（键盘/Socket）
└── viz/                       # 诊断可视化与 HTML 报告导出
```

### 兼容入口清单与已退役入口

- **已移除的废弃入口（infra02 正式退役）**：`tasks/ground_truth_grasp.py`、`tasks/ground_truth_grasp_rgbd.py`、`tasks/occlusion_scene.py`、`tasks/visual_grasp.py`、`scene/tabletop_scene.py`、`launch/missions/01_ground_truth_grasp.py`、`02_ground_truth_grasp_rgbd.py`、`03_occlusion_scene.py` 及 GUI 对应 M0 演示开关。仍有价值的通用能力已分别迁至 `contracts/json_utils.py`、`scene/occlusion_geometry.py`、`envs/active_view_commit.py`。
- **仍保留的薄兼容入口（均有明确冻结历史依赖，非第二套实现）**：
  - `mobile_manipulator/scene/multi_object_scene.py`：保留供 `launch/experiments/exp03a*` 与 `exp03b*` 的 7 处冻结历史脚本回读；`sim/runtime.py` 已完全解除对它的导入。
  - `mobile_manipulator/scene/formal_scenes.py`、`scene_cfg.py`、`unified_shelf_scene.py`（含 `EXP03C_DEFAULT_OBJECTS` 别名）：转发至 `scene/catalog.py`、`scene/open_table/`、`scene/constrained_shelf/` 与 `scene/shared/`，兼容历史实验脚本导入。
  - `mobile_manipulator/tasks/{shelf,rack_dev,randomized_shelf}_scenarios.py`：薄转发至 `tasks/scenarios/`，兼容 45 处冻结实验脚本直接导入；公共内部模块已改用 `tasks/scenarios/*`。
  - `mobile_manipulator/perception/*.py` 中 15 个已迁入 `capture/`、`fusion/`、`geometry/`、`real/` 的模块及 11 个早期抓取/评测重导出文件，均通过 `_sys.modules[__name__] = _impl` 指向唯一真实模块对象（无 `import *`、无第二套实现、`old_mod is new_mod` 为 `True`；其中 `real_replay.py` 与 `real_offline_intake.py` 同时保留 `python3 -m` CLI 兼容）。
  - `tasks/grasp_executor_6dof.py` 中的 `_apply_optional_base_hold`、`_move_arm_tracked`、`execute_grasp_6dof` 保留原 AST 冻结以保证历史实验复现；新代码请调用 `tasks/strict_grasp_executor.py` 中的严格执行入口。

---

## 二、核心数据流与调用边界

```mermaid
flowchart LR
  S["Sensors / Replay<br/>(capture/, sensors/, real/)"] --> P["Segmentation + Context Guard<br/>(perception/segmentation.py)"]
  P --> F["Multi-View Fusion & ESDF Mapping<br/>(fusion/, mappers/)"]
  F --> G["Grasp Generation & Adapter<br/>(grasping/generators/, interface.py)"]
  G --> CS["Candidate Store<br/>(grasping/candidate_store.py)"]
  CS --> R["Reachability Prior & High-Level Policy<br/>(kinematics/rm4d.py, tasks/, envs/)"]
  R --> PL["Grasp Planning & OBB/Base/ESDF Verifiers<br/>(planning/)"]
  PL --> EX["Strict Execution Guard & Control<br/>(tasks/strict_grasp_executor.py, control/, sim/)"]
  EX --> EV["Posthoc Evaluation & Provenance<br/>(evaluation/)"]
```

### 在线输入与受控真值边界

1. **真实在线神经网络（`yoloe_text_seg` / `yolo26_coco_seg` / `semantic_lite_unet`）** 必须通过 `build_segmenter_context()` 构造上下文：仅透传 `valid_depth` 与显式 `match_mode`，**严禁传入** `frame`、`target_prim_prefix`、`instance_id_mask`、`oracle_target_mask` 等仿真真值字段（`validate_online_segmenter_context()` 会直接抛 `ValueError`）。
2. **受控真值对照（`oracle_controlled` / `degraded_controlled` / `controlled_oracle` profile）** 仅用于算法上界对照与离线诊断，配置系统与体检输出显式标出 `controlled_oracle=True`、`online_safe=False`。
3. **事后离线真值（`evaluation/replay.py::load_offline_gt_case`）** 物理隔离在 `evaluation/` 下，严禁流入任何在线生成器、IK、规划器或高层策略观测。
4. **已知静态结构 vs 动态障碍**：在线规划与固定底盘检查只允许读取已知固定场景结构（`build_static_fixture_shapes`），严禁将动态目标或邻物真值位姿注入在线环境地图。

---

## 三、已冻结底层能力（严禁随课题实验修改）

以下部分属于平台验证基线与安全护栏，课题研究期间不得擅自改动：
- 机器人与场景资产（URDF / USD / USDA / 碰撞网格 / `parallel_gripper_usd_colliders.json`）及 `third_party/`、`CarNav/`；
- `config/values/*.yaml` 中的物理、控制增益、速度/关节限位、夹爪开合与驱动参数；
- Common Action 语义、`control/contact_safety.py`、`sim/runtime.py` 核心物理步进顺序（受 AST 回归测试保护）；
- `kinematics/chain.py::XARM6_COMFORT_LIMITS_DEG` 与 `kinematics/rm4d.py` 数学定义及冻结地图文件；
- `tasks/grasp_executor_6dof.py` 三个历史冻结函数与 `tasks/mobile_baselines.py` 中已冻结的 B5 决策权重/规则；
- 历史冻结实验目录 `launch/experiments/exp01..exp21*` 与 `generated/experiments/exp01..exp21*`（及其 `manifest.sha256`）。

---

## 四、公共源码 vs 实验侧源码边界（exp15–exp21E 盘点）

| 归类 | 代表功能与位置 | 建议策略 |
|---|---|---|
| **A. 已属公共模块** | 分割器与协议 (`perception/segmenters/`)、ESDF 建图器 (`perception/mappers/`)、同步采集 (`perception/capture/sync_capture.py`)、本体深度过滤 (`perception/geometry/robot_body_filter.py`)、预抓安全核验 (`planning/pregrasp_safety_verifier.py`)、固定底盘外部静态碰撞分离核验 (`planning/base_static_collision.py`)、严格执行入口 (`tasks/strict_grasp_executor.py`)、严格逐拍事后评测 (`evaluation/strict_episode_eval.py`)、统一来源绑定 (`evaluation/provenance_binding.py`) | 新研究直接导入复用，禁止复制粘贴第二套实现 |
| **B. 本轮已提取公共化** | exp19D 固定底盘 6 形状外碰与臂自碰分离核验 → `planning/base_static_collision.py` + `pregrasp_safety_verifier.py`；exp21E1 严格逐拍事后评测与 6 项反例修复 → `evaluation/strict_episode_eval.py`；exp21E 来源与 1-to-1 候选对账 → `evaluation/provenance_binding.py`；exp15G/18 舒适观察视点档位 → `tasks/shelf_scenarios.py` (`viewpoint_profile='comfort'`) | 已纳入纯 CPU 与 `-O` 回归测试 |
| **C. 仅属特定实验（保留实验侧）** | exp15A–I 专项诊断与画图脚本、exp18B–D 单/双视采集与盲区审计脚本、exp19A–D 对照矩阵脚本、exp20A–D 历史离线对比脚本、exp21A–E 分阶段 GPU 工作进程脚本 | 保持原位用于历史复现；公共包严禁反向 `import launch.*` |
| **D. 尚缺物理验证（暂不宣称正式公共执行链）** | exp21C/D/E 的跨进程编排与 120 Hz 实机/Isaac 在线执行闭环、方式 B 闭合开度偏差现场重核、S5（仅 ESDF 底盘球欠覆盖）与 S6b（图外未建模障碍） | 保留在实验侧与评审记录中，待后续 Isaac Sim 物理验收后再决定是否公共化 |

---

## 五、新研究与高层策略接入指南（10 项常用操作）

1. **加载主配置**：`from mobile_manipulator.modules import load_infrastructure; infra = load_infrastructure(profile='cpu_baseline')`（或默认 `infrastructure.yaml`）。
2. **替换分割器**：修改 `infrastructure.yaml` 的 `selection.segmentation`（或在调用处 `overrides={'segmentation': 'yolo26_coco_seg'}`），通过 `build_segmenter_context()` 构造纯在线上下文。
3. **替换建图器**：修改 `selection.mapping` 为 `nvblox_torch_mapper` 或 `curobo_v2_mapper`（纯 CPU 开发保持 `none`）。
4. **替换/新增抓取生成器**：
   - 切换已有生成器：只改 `selection.grasp_generation`；
   - 新增生成器：在 `mobile_manipulator/grasping/generators/` 下新增独立模块实现 `GraspGeneratorProtocol.generate(obs)`，在 `grasping/generators/__init__.py` 注册工厂与 `ModuleOption`，并在 `config/algorithms/grasp_generation.yaml` 与 `modules/infrastructure.py::METHOD_ALLOWED_PARAMS` 登记参数，**无需修改其他生成器**。
5. **使用独立 IK**：`ik = infra.create('ik')`，用 `IKPoseRequest.from_grasp_pose(...)` + `ik.solve_batch(reqs)`（仅端点运动学求解，不含碰撞核验）。
6. **使用完整规划器**：`planner = infra.create('grasp_planning')`，调用 `planner.plan_grasp(...)`，检查 `res.independent_audit_valid` 与 `res.eligible_for_execution`（切勿只看 `q_grasp is not None`）。
7. **获取抓取候选与多站位评价**：使用 `GraspCandidateStore`（`query_candidates(planner_name=..., base_pose_key=..., eval_status=...)` + `get_evaluations_for_candidate(cid)`），详见 [example_04_high_level_policy_skeleton.py](../../tools/diagnostics/example_04_high_level_policy_skeleton.py)。
8. **编写新的高层策略（候选排序 / 站位优化 / 构型优化 / NBV / 协同决策）**：
   - 候选排序与过滤新方法 → 放入 `mobile_manipulator/grasping/selection/`（或独立模块）并复用 `GraspCandidateProposal` / `GraspCandidateStore`；
   - 站位优化 / 构型优化 / 主动感知 / 协同策略 → 放入 `mobile_manipulator/tasks/` 下新模块（或新子包），通过 `load_infrastructure(scene=...)`、`resolve_safe_viewpoints(..., viewpoint_profile='comfort')`（位于 `tasks/scenarios/shelf_scenarios.py`）、`build_dynamic_action_set(...)` 和 `strict_grasp_executor.py` 调用底层能力，**无需触碰底层仿真步进或控制器实现**。
9. **创建独立强化学习环境**：在 `mobile_manipulator/envs/` 下新建环境文件（可参考 `active_view_env.py`），将环境定义与训练脚本分离，训练入口与日志放在新的 `launch/experiments/<exp_id>/` 目录。
10. **保存实验最终配置与来源绑定**：将 `infra.resolved_config()`、`infra.provenance()`、`infra.inspect_health()` 与 `build_episode_provenance_manifest(...)` 一起写入实验输出目录，复核时调用 `validate_episode_stage_binding(...)` 与 `evaluate_strict_episode_posthoc(...)`。
