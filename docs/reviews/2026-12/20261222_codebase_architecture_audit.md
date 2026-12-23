# `mobile_manipulator` 源码架构全面审阅与模块化目录设计报告

> 日期：2026-12-22 · 审计基线：分支 `research/active-view-ppo`、`HEAD = 3bc54a2`（含本地未提交的第三至第七批完整工作区，零文件改动）
> 用途：供研究者与独立 Codex 评审窗口共同审阅源码结构、讨论“目录树合理性”与“是否按方法建独立子目录”，并在达成一致后再执行本轮模块化重构。

---

## 一、源码现状全量盘点

`mobile_manipulator/` 现有 **12 个一级子包 + 2 个二级子包**（`config/values/`、`tasks/active_view/`），合计 **95 个 `.py` 文件（约 28,200 行代码）** 及 **12 个数据/配置文件（约 11,500 行，其中 4 个随机货架 JSON 场景文件占 9,924 行）**。

| 一级目录 | 文件数 | 总行数 | 职责现状 | 主要定位与特征 |
|---|---:|---:|---|---|
| `mobile_manipulator/` 根 | 2 | 13 | 包说明与路径常量 `project_paths.py` | 干净，无 Isaac 顶层依赖 |
| `assets/` | 6 | 2,571 | 机器人 USD 配置 + YCB 转换/注册表 + 2 个 JSON（1,486 行） | `ycb_registry.py` 反向依赖 `scene` 和 `tasks` |
| `config/` (+ `values/`) | 18 | 724 | 严格 YAML schema 加载器与各子系统冻结配置 | 结构清晰、无重依赖，是当前最规范的包 |
| `control/` | 8 | 904 | 底盘/臂/夹爪目标生成、URDF FK、接触安全、连续底盘导航 | `mobile_base_nav.py` 反向依赖 `tasks` 和 `perception` |
| `envs/` | 2 | 370 | 阶段一固定底盘主动观察 Gymnasium 环境 `active_view_env.py` | 独立存放，符合 `AGENTS.md` 规范 |
| `kinematics/` | 2 | 649 | 仅含 `rm4d.py` | 缺少 FK/IK 统一入口；`rm4d.py` 反向依赖 `tasks/graspability.py` |
| **`perception/`** | **19** | **10,830** | 分割、退化、建图融合、单视拟合、5 种抓姿生成器、候选库、在线诊断、观测回放、**离线真值评测** | **体量最大、职责最杂（7 类职责混放，在线与离线 GT 同包）** |
| `planning/` | 4 | 1,727 | 仅含 cuRobo 的 3 个适配文件（`curobo_xarm6_model` / `curobo_batch_ik` / `curobo_grasp_planner`） | 缺少自研规划器入口；3 个文件均反向依赖 `tasks/`；**4 个文件全被历史 SHA256 锁定** |
| `scene/` | 14 | 2,281 | 场景配置、USD 建场、碰撞几何、接触观察/策略、底盘安全 | 纯 CPU 配置与强依赖 `pxr/omni/isaaclab` 的建场代码平铺混放 |
| `sensors/` | 3 | 355 | 腕部相机封装与人工浏览 demo | `wrist_camera_demo.py` 反向依赖 `tasks/safety.py` |
| `sim/` | 4 | 791 | `SimulationRuntime`、进程内命令、`RGBDFrame` | 职责较清晰；`runtime.py` 被第七批 SHA256 锁定 |
| **`tasks/`** (+ `active_view/`) | **23** | **17,784** | **自研 IK/碰撞校验/规划器/执行器**、Stage-0/1 历史脚本、货架/随机场景定义（含 4 个共 9,924 行 JSON）、动态动作与 M2D 五基线 | **全仓依赖黑洞**：`grasp_executor_6dof.py` 承载 8 种职责，被 86 处调用 |
| `teleop/` | 5 | 708 | 人工键盘/笛卡尔遥操作与本地 TCP 服务 | 辅助调试模块，依赖边界清楚 |
| `viz/` | 2 | 790 | 独立 HTML 三维交互查看器 `grasp_scene_viewer_html.py` | 依赖 `perception/` 与 `tasks/grasp_executor_6dof.py` |

> **历史哈希锁定红线（重构前必须正视）**：经核查 `generated/experiments/exp09_batch6/20261221_191848_backend/manifest.sha256` 与 `generated/experiments/exp10_batch7/20261222_100215_fixed/dependencies.sha256`，以下 **6 个公共源码文件** 处于历史实验只读验档清单中：
> 1. `mobile_manipulator/planning/__init__.py`
> 2. `mobile_manipulator/planning/curobo_batch_ik.py`
> 3. `mobile_manipulator/planning/curobo_grasp_planner.py`
> 4. `mobile_manipulator/planning/curobo_xarm6_model.py`
> 5. `mobile_manipulator/tasks/grasp_executor_6dof.py`
> 6. `mobile_manipulator/sim/runtime.py`
>
> 若直接修改或拆分上述 6 个文件，历史 `sha256sum -c` 验档命令将立即报错；若采用**新增薄入口/新子包、保持这 6 个文件字节不动**，则历史验档可 100% 保持通过。

---

## 二、当前源码树与架构的 8 类核心问题

### 1. “巨型耦合中枢”文件过多，核心职责严重混杂

按代码行数和引用度统计，全仓存在 3 个明显过载的超级文件：

- **`tasks/grasp_executor_6dof.py`（2,092 行，全仓引用 86 处：`mobile_manipulator/` 18 处 + `launch/` 62 处 + `tests/` 6 处）**  
  该文件实际上同时扮演了 **8 个不同层级的模块**：
  1. 冻结夹爪物理常数与开合换算（`L40-76`：`DEFAULT_TCP_OFFSET_Z_M`、`PARALLEL_FINGER_MAX_GAP_M`、`compute_adaptive_pregrasp_opening` 等）；
  2. 全平台核心数据结构（`L132-273`：`GraspPose6D`、`HeldObjectSpec`、`ValidationResult`、`TrajectoryPlan`、`GraspExecutionReport`）；
  3. 第三章学习特征白名单与数据集落盘协议（`L278-507`：`PRE_PLAN_CANDIDATE_FEATURE_WHITELIST`、`build_candidate_evaluation_record`）；
  4. 独立受限 DLS IK 求解器（`L510-619`：`FastConstrainedIK`）；
  5. 场景静态/观测 OBB 构造与零分配 15 轴 SAT（`L622-832`）；
  6. 独立 USD 碰撞校验器（`L847-1300`：`UsdCollisionValidator`，454 行）；
  7. 自研 6-DoF 抓取轨迹规划器（`L1303-1673`：`GraspPlanner6D`，371 行）；
  8. Isaac Sim / PhysX 物理执行循环（`L1676-2092`：`execute_grasp_6dof`，332 行）。
- **`perception/observed_grasp_candidates.py`（1,650 行，被内部 12 处 + launch 10 处引用）**：同时混放了单视几何拟合（圆柱/长方体 RANSAC）、可见性三态分类、局部有效宽度裁剪、旧版角度网格采样和整条单视规划管线。
- **`tasks/mobile_baselines.py`（1,676 行）**：单类 `MobileGraspEpisodeRunner` 达 1,231 行，混合了场景重置、B1–B5 策略规则、O1–O5 顺序诊断、观测融合调度和记录落盘。

### 2. 包级依赖严重倒置，存在 6 组双向循环依赖

经全量 AST 静态分析，当前 `mobile_manipulator/` 存在 **6 组包级双向依赖** 和 **2 组跨层倒置**：

| 循环 / 倒置关系 | 具体边数与典型代表 | 根本成因 |
|---|---|---|
| `perception ↔ tasks` | `perception -> tasks` 10 条；`tasks -> perception` 13 条 | 10 个感知/抓取/评测文件都要从 `tasks/grasp_executor_6dof.py` 导入 `GraspPose6D`、夹爪常数、`UsdCollisionValidator`、`GraspPlanner6D` |
| `kinematics ↔ tasks` | `kinematics/rm4d.py -> tasks/graspability.py`；`tasks -> kinematics/rm4d.py` 4 条 | 基础工具函数 `load_arm_joint_limits` 与 `FINGER_TARGET_CENTER_OFFSET_M` 放在了高层 `tasks/graspability.py` |
| `control ↔ tasks` | `control/mobile_base_nav.py -> tasks/grasp_executor_6dof.py`；`tasks -> control` 10 条 | 底盘导航校验需要 `UsdCollisionValidator` |
| `planning -> tasks`（倒置） | `curobo_xarm6_model.py`、`curobo_grasp_planner.py` -> `tasks/grasp_executor_6dof.py` & `graspability.py` | cuRobo 规划层反过来依赖 `tasks/` 里的夹爪常数、关节限位与 `TrajectoryPlan` |
| `assets ↔ scene` & `assets ↔ tasks` | `assets/ycb_registry.py -> scene/unified_shelf_scene.py` & `tasks/rack_dev_scenarios.py`；反方向亦导入 `ycb_registry` | YCB 资产数据定义与场景/任务槽位装配耦合在同一个文件 |
| `sensors ↔ tasks` | `sensors/wrist_camera_demo.py -> tasks/safety.py`；`tasks/ground_truth_grasp_rgbd.py -> sensors/wrist_camera_demo.py` | 演示脚本放在 `sensors/` 核心包内 |
| `viz -> tasks` | `viz/grasp_scene_viewer_html.py -> tasks/grasp_executor_6dof.py` | 仅为了拿 `PARALLEL_FINGER_CENTER_Z_M` 一个常数 |

> 结论：全仓超过 80% 的依赖倒置，本质上只是因为**缺少一层无依赖的基础几何与数据契约**（夹爪冻结常数、`GraspPose6D`、`ValidationResult`、`TrajectoryPlan`、`load_arm_joint_limits`、`UsdCollisionValidator`）。

### 3. `perception/` 成为 19 文件、10,830 行的杂糅包，且混入离线真值评测

当前 `perception/` 目录把 **7 种完全不同的职责** 全部平铺在了一层：

1. **2D 分割与退化**：`segmenter.py`、`sensor_degradation.py`、`rgbd.py`
2. **坐标与多视角建图融合**：`task_frame.py`、`estimator.py`（Stage-1 旧版）、`multiview_fusion.py`（M2C）、`unified_local_env.py`（Batch 3）
3. **单视几何拟合与旧管线**：`observed_grasp_candidates.py`
4. **抓姿生成与外部网络适配**：`grasp_interface.py`、`offcenter_grasp_generator.py`、`vgn_grasp_generator.py`、`edgegrasp_adapter.py`、`graspgenx_adapter.py`
5. **候选存储与在线诊断**：`grasp_candidate_store.py`、`grasp_diagnostics.py`
6. **观测保存与离线回放**：`observation_replay.py`
7. **严格离线真值几何评测（红线隔离项）**：`m2b_offline_eval.py`、`compound_geom_eval.py`

这里有两个最突出的设计缺陷：
- **防真值泄漏的物理边界不够直观**：本课题最重要的科研底线是“在线模块严禁接触动态物体真值”，但 `compound_geom_eval.py` 和 `m2b_offline_eval.py` 却直接放在 `perception/` 里，与在线感知代码平级存放，只能靠文件名和注释提醒。
- **抓姿生成器命名与协议不一致**：
  - 文件命名混用 `*_grasp_generator.py`（`offcenter_grasp_generator.py`、`vgn_grasp_generator.py`）与 `*_adapter.py`（`edgegrasp_adapter.py`、`graspgenx_adapter.py`）；
  - 调用接口不统一：`CenteredAnalyticalGraspGenerator` / `OffCenterAnalyticalGraspGenerator` 实现 `generate(obs) -> list[GraspCandidateProposal]`；`EdgeGraspNetGenerator.generate(obs)` 返回 `(proposals, result)` 元组；`VGNPretrainedGraspGenerator` 只有 `infer_from_saved_views(views, obs)`；`GraspGenXGenerator` 拆成了 `infer_pointcloud(...)` + `proposals_from_result(...)`。

### 4. 同类算法散落跨包，新旧代际演进并存

| 功能类别 | 当前散落位置 | 问题表现 |
|---|---|---|
| **正逆运动学（FK / IK）** | `control/arm_kinematics.py` (`UrdfArmChain`)<br>`tasks/graspability.py` (`solve_dls_ik`, Stage-1)<br>`tasks/grasp_executor_6dof.py` (`FastConstrainedIK`)<br>`planning/curobo_batch_ik.py` (`BatchIK`) | 4 处实现分散在 4 个不同包；`kinematics/` 目录里反而只有 `rm4d.py` |
| **完整运动规划器** | `tasks/grasp_executor_6dof.py` (`GraspPlanner6D`)<br>`planning/curobo_grasp_planner.py` (`CuRoboGraspPlanner`) | 名为 `planning/` 的包里没有默认自研规划器，只有 cuRobo |
| **局部建图与融合** | `perception/estimator.py` (Stage-1 红蓝阈值)<br>`perception/multiview_fusion.py` (M2C 10mm 栅格)<br>`perception/unified_local_env.py` (Batch 3 高分辨零损点云 + 五态分离栅格) | 三代实现平铺在 `perception/`，新手很难分清哪一个是当前推荐主入口、哪一个是历史阶段保留 |
| **场景定义与数据文件** | `scene/scene_cfg.py` / `tabletop_scene.py` / `multi_object_scene.py` / `unified_shelf_scene.py`<br>`tasks/shelf_scenarios.py` / `rack_dev_scenarios.py` / `randomized_shelf_scenarios.py`<br>`tasks/random_shelf_dev_v0{1,2}_*.json`（4 个文件共 9,924 行） | 场景任务规格与近万行 JSON 数据直接混在 `tasks/` Python 源码中 |
| **Stage-0/1 历史与演示代码** | `tasks/ground_truth_grasp.py`、`ground_truth_grasp_rgbd.py`、`occlusion_scene.py`、`visual_grasp.py`、`active_view/`、`sensors/wrist_camera_demo.py`、`perception/estimator.py` | 与当前 M2C–Batch7 核心代码平级并列，显著拉高目录信噪比 |

### 5. 冻结夹爪几何常数与基础数学工具多处硬编码重复

AST 与文本扫描发现多处“同一物理真源被手抄多份”的隐患：
- **冻结厚指半尺寸 `0.01596467` / `0.03346467`** 硬编码出现在 **5 个文件**（`compound_geom_eval.py`、`grasp_interface.py`、`graspgenx_adapter.py`、`curobo_xarm6_model.py`、`grasp_executor_6dof.py`）；
- **掌前位置 `0.10315` / `0.103147`** 与 **`0.1285` / `0.088`** 在 4–6 个文件中各自重写常量（`PALM_FRONT_Z_M`、`FINGER_HALF_X_M`、`FINGER_TIP_Z_M` 在 `grasp_diagnostics.py` 和 `graspgenx_adapter.py` 重复定义）；
- **`_se2_world_to_base` 与 `_rotmat_to_wxyz`** 在 `perception/unified_local_env.py` 与 `planning/curobo_grasp_planner.py` 中完全重复实现；
- **`sha256_file`** 在 `assets/ycb_converter.py` 和 `perception/edgegrasp_adapter.py` 重复实现；
- **`_yaw_quat_wxyz`** 在 `tasks/mobile_baselines.py` 和 `tasks/shelf_scenarios.py` 重复实现；
- **`FINGER_TARGET_CENTER_OFFSET_M` / `PREGRASP_CLEARANCE_M` / `LIFT_DISTANCE_M`** 在 `tasks/graspability.py` 与 `tasks/ground_truth_grasp.py` 重复定义。

### 6. 重依赖泄漏与不必要的模块加载开销

- `perception/rgbd.py` 第 4 行存在顶层 `from matplotlib.colors import rgb_to_hsv`（仅用于 Stage-0 红蓝颜色分割），导致 `multiview_fusion.py` 和 `unified_local_env.py` 等所有下游纯 NumPy 离线脚本在导入 `backproject` / `transform_points` 时被迫加载完整 `matplotlib` 并触发字体/缓存目录初始化。
- `scene/` 目录将纯 CPU 几何配置（`scene_cfg.py`、`collision_geometry.py`、`contact_policy.py`）与强依赖 Isaac/USD 顶层导入的模块（`tabletop_scene.py`、`gpu_contact_reports.py`、`gripper_visuals.py`、`planar_support.py`、`wheel_visuals.py`）平铺在一起，容易让无 Isaac 环境的脚本误触顶层 `pxr/omni/isaaclab` 导入。

### 7. 第四至第七批沉淀的高复用能力仍停留在 `launch/experiments/`

跨实验脚本审计显示，已有数项被多批次复用的核心工具尚未沉淀（或仅部分沉淀）到 `mobile_manipulator/`：

| 能力 | 当前实际位置 | 复用情况与定位 |
|---|---|---|
| **120 Hz 分阶段接触审计 `PhaseContactAuditor`** | `launch/experiments/exp04_batch1_diag/capture_and_verify_batch1_isaac.py` | 已被 `exp04` / `exp05` / `exp07` / `exp08` / `exp09` / `exp10` **6 个实验目录**跨脚本引用，理应属于公共碰撞/物理审计模块 |
| **C→std 共享预算选择策略** | `launch/experiments/exp08_batch5/hybrid.py` | 第五批验证过的共享 K 预算两阶段组合选择策略，当前仅在实验脚本内 |
| **已知 `q_pre` C-space 规划封装** | `launch/experiments/exp09_batch6/chains.py` (`class Planner`) | 第六批用子类覆盖 `CuRoboGraspPlanner.plan_pose_free` 实现指定构型保持，尚未成为标准可选接口 |
| **固定站位臂展上界 + 静态工具 OBB 前筛** | `launch/experiments/exp10_batch7/filter7.py` | 第七批刚验证的前筛（402→32 支、保留全部 19 支双端解）；当前按任务书约定暂留实验入口仅做索引，但未来若推广至多站位需明确归属 |

### 8. 配置与运行环境隔离的“最后一步”尚未统一

- `config/` 仅管机器人底层固定硬件/仿真参数（`arm/base/camera/gripper/runtime/simulation.yaml`），而**算法级切换**（选哪个分割器、抓姿生成器、独立 IK、完整规划器、可达性先验）目前全部靠在各实验脚本中硬编码 `if/else` 或手写 import 实现。
- `env_curobo`、`env_edgegrasp`、`env_graspgenx`、`env_isaaclab` 四个独立 conda 环境以及 `third_party/` 路径校验分散在各适配器内部，缺乏统一的依赖/权重探测与错误提示入口。

---

## 三、专项分析：内部不同方法要不要建立独立文件夹？

这是本次架构评审最核心的设计取舍。针对“在功能类别内部，每种算法/方法要不要建独立文件夹（例如 `grasp_generators/vgn/`、`grasp_generators/edgegrasp/`、`grasp_generators/graspgenx/`、`planning/curobo/`、`planning/self_dls/`）”，基于现有代码量与硕士课题后续演进（Ch.3 可执行性评价、Ch.4 主动决策/站位优化、可能的新网络/规划器对比），做客观利弊分析如下：

### 1. 两种极端做法的弊端

- **极端一：全部单层平铺（现状）**  
  当 `perception/` 增长到 19 个文件、包含 5 种抓姿方法 + 3 代建图 + 2 套离线评测时，文件名被迫带长前缀（`offcenter_grasp_generator.py`、`vgn_grasp_generator.py`、`edgegrasp_adapter.py`、`graspgenx_adapter.py`），同类文件按字母排序被打散，研究者一眼找不到某个能力有哪些可选方法。
- **极端二：不管大小，每种方法一律强建独立文件夹**  
  本仓库的外部重型方法源码**已经隔离在 `third_party/<method>/`**（`third_party/curobo`、`vgn`、`GraspGenX`、`edge_grasp_network`），而 `mobile_manipulator/` 里大多只是 380–630 行的**单文件适配器**。若对每个单文件都强建子目录（如 `vgn/__init__.py` + `vgn/generator.py`），会出现大量“1 个文件套 1 层壳”的空心目录，拉长导入路径与查找点击次数，属于典型过度工程，违背 `AGENTS.md` 效率优先原则。

### 2. 推荐原则：“按能力建子包，按复杂度晋升方法子目录”

制定一条清晰、可长期执行的两级规则：

1. **第一级严格按课题功能能力分类建目录/子包**（高内聚，让研究者一眼看到“有哪些大类”）；
2. **第二级（能力包内部）采用“默认单文件 + 达标即升子目录”的渐进规则**：
   - **单文件方法（1 个 `.py` 文件可清晰容纳）**：直接作为能力子包下的命名清晰的模块文件（如 `analytical.py`、`vgn.py`、`edgegrasp.py`、`graspgenx.py`），**不套空壳目录**；
   - **满足以下任一条件时，升级为该方法专属子目录 `<method>/`**：
     - (a) 内部实现自然拆分为 **≥ 2–3 个源码文件**（如 `curobo` 已有模型、批量 IK、规划器 3 文件；未来 Ch.3 监督学习评价器或 Ch.4 RL 策略包含 `model.py / features.py / train.py / infer.py`）；
     - (b) 该方法自带专属配置文件、自定义夹爪描述/资产生成逻辑或独立多阶段后处理；
     - (c) 该方法存在多个紧密耦合的变体或专用数据结构。

### 3. 逐类落地建议（对照本课题 12 大能力）

| 能力类别 | 当前已有实现数量与体量 | 是否建议建“能力子包” | 内部方法是否建“方法独立子目录” |
|---|---|---|---|
| **抓姿生成** | 4 族 8 变体（解析居中/偏心、VGN、Edge std/VN、GraspGen-X MoE/Diff/Dense），每个适配器 380–630 行单文件 | **强烈建议**（或逻辑分组入口） | **当前单文件即可**（`analytical.py`, `vgn.py`, `edgegrasp.py`, `graspgenx.py`, `cached.py`）；未来若自研学习抓取网络含训练+推理+数据，再为自研方法单建子目录 |
| **完整规划与运动学/IK** | 自研（`FastConstrainedIK` + `GraspPlanner6D`，2 类） vs cuRobo（3 个文件共 1,727 行） | **建议**分离 `kinematics/`（FK/IK/可达性）与 `planning/`（完整轨迹规划） | **`curobo/` 值得建子目录**（本身已是 3 文件紧密协作），`self_dls.py` 保持单文件即可（但需先考虑 `planning/` 历史 SHA256 锁定问题！） |
| **分割与感知** | 4 实现全在 `segmenter.py`（633 行）+ `sensor_degradation.py`（425 行） | 留在 `perception/` 即可 | **不需要**建方法子目录；若后续接入 YOLO-seg / SAM2 多文件管线再单建子目录 |
| **局部建图与融合** | `unified_local_env.py`（主力）+ `multiview_fusion.py`（M2C）+ `estimator.py`（Stage-1） | 留在 `perception/`（可分组 `mapping`） | **不需要**建方法子目录；单文件 + 清晰标明“现行主入口 vs 历史兼容”即可 |
| **可达性与前筛** | `rm4d.py`（主力）+ `exp10_batch7/filter7.py`（暂留实验） | 留在 `kinematics/` | **不需要**；若后续加入“反推站位/底盘采样优化”多文件模块，再建 `stance_optimization/` 子包 |
| **离线真值评测与诊断** | `compound_geom_eval.py`、`m2b_offline_eval.py`、`grasp_diagnostics.py`、`observation_replay.py` | **长期强烈建议独立出 `evaluation/`**（与在线 `perception/` 物理隔离！） | 按职责分文件（`offline_geom_v2.py`、`diagnostics.py`、`replay.py`、`contact_audit.py`），不按方法建子目录 |
| **高层决策与 RL** | `mobile_baselines.py`、`mobile_active_actions.py`、`active_view/`、`envs/active_view_env.py` | 已有 `tasks/` + `envs/` | **未来每套独立学习算法/RL 阶段建议独立文件或子目录**（如 `tasks/active_view/` 已是好范例；Ch.3 可执行性学习评价、Ch.4 协同策略适合各建独立子目录） |

---

## 四、三种重构演进方案对比（供与 Codex 评审共同拍板）

结合历史 SHA256 锁定红线、硕士课题 1 年剩余周期与可维护性，整理出三条明确路线供评审选择：

### 方案 A：零搬迁薄入口方案（严格遵循原 `20261222_gemini_modular_refactor.md`）

- **做法**：不移动、不改写任何已有源码文件（特别是被 `exp09`/`exp10` 锁定的 6 个文件 100% 字节不变）；在现有包内新增按类薄入口（`perception/segmentation.py`、`perception/mapping.py`、`perception/grasp_generators.py`、`perception/grasp_selection.py`、`kinematics/ik.py`、`kinematics/reachability.py`、`planning/grasp_planners.py`、`scene/inputs.py`、`scene/collision_audit.py`、`control/catalog.py`、`tasks/decision_catalog.py`、`viz/catalog.py`）+ `mobile_manipulator/modules/` 统一目录查询与 YAML 配置驱动切换器。
- **优点**：
  - 零破坏风险，历史 `exp01–exp10` 全部脚本、测试与 `exp09/exp10` SHA256 清单 **100% 零改动通过**；
  - 立即满足本轮全部 7 项交付（统一分类入口、查询 CLI、抓姿/IK/规划三种实际切换、新增算法示例、离线等价性对照、中文指南）；
  - 工作量小、返工风险最低，快速回到核心科研实验。
- **局限**：
  - 物理文件树上的历史债（`perception/` 19 文件混放、离线 GT 评测留在 `perception/`、`grasp_executor_6dof.py` 2,092 行、`tasks/` 混放 4 个大 JSON、6 组包级循环依赖、夹爪常数 5 处重复、`PhaseContactAuditor` 留在 `launch/`）暂未从目录层面根治，只靠薄入口与文档遮蔽。

### 方案 B：两阶段渐进方案（**B1 零破坏切换底座 → B2 有条件结构收口**）— *建议优先讨论*

- **阶段 B1（本轮立即执行，严格保哈希）**：
  - 在**不触碰 `exp09/exp10` 哈希锁定的 6 个文件**的前提下，不仅做薄入口，还同步确立清晰、可扩展的目录骨架：
    - `mobile_manipulator/modules/`：统一元数据协议、12 大类聚合目录 CLI、YAML 配置驱动管线（负责抓姿/IK/规划/分割实际切换与非法组合拦截）；
    - 新增高内聚的**能力子包或薄入口**，把新写的适配包装按合理结构归位（例如 `perception/grasp_generators.py` 或新子包 `mobile_manipulator/grasping/`、`mobile_manipulator/evaluation/` 作为清晰对外的能力门面，旧路径零改动继续可用）；
    - 顺手消除可安全修复的局部缺陷（如去除 `perception/rgbd.py` 顶层 `matplotlib` 强制导入——该文件不在任何 SHA256 清单内，可用纯 NumPy 实现等价的 `rgb_to_hsv` 或延迟导入）。
- **阶段 B2（待评审确认并完成阶段性 Git 提交/打标之后再做，不与本轮混做）**：
  - 若导师与 Codex 认可需要更长期清爽的物理目录，在先对第四至第七批+B1 成果做一次只读归档节点后，再低风险推进：① 抽取无依赖底层模块 `mobile_manipulator/core/`（冻结夹爪常数单一真源、`GraspPose6D`、`TrajectoryPlan`、`ValidationResult`、`load_arm_joint_limits`）一次性斩断 6 组循环依赖；② 将 `PhaseContactAuditor` 提炼至公共包；③ 将离线 GT 评测从 `perception/` 迁至 `evaluation/`（原路径保留 5 行 re-export 垫片）；④ 将 4 个随机场景 JSON 移至 `tasks/data/`（原路径读法兼容）。
- **优点**：兼顾当下科研节奏、历史验档绝对安全，以及长期可演进的干净骨架，不把“工程整理”变成阻碍论文进度的无底洞。

### 方案 C：本轮一步到位物理目录重构（拆巨文件 + 分离 `core/` 与 `evaluation/` + 按能力建子包）

- **做法**：直接拆解 `grasp_executor_6dof.py`（拆出 `core/grasp_types.py`、`kinematics/dls_ik.py`、`scene/usd_collision_validator.py`、`planning/self_planner.py`、`tasks/grasp_executor_6dof.py`），重排 `perception/`（拆出 `grasping/` 与 `evaluation/`），整理 `planning/curobo/` 子目录，旧路径全部留 re-export 垫片。
- **优点**：一步根治全部 8 类架构债，目录树对新读者最干净，在线/离线物理目录彻底分家。
- **风险与代价**：
  - **直接破坏 `exp09_batch6/manifest.sha256` 与 `exp10_batch7/dependencies.sha256` 中 6 个文件的哈希**（且原任务书明确要求“旧文件若有历史哈希依赖，优先新增薄入口，禁止改写校验清单来掩盖变化”）；
  - 改动范围涉及 30+ 文件与 86 处内部/外部导入，本轮工作量与离线回归面大幅扩大，且在无 Isaac Sim 启动边界下，`execute_grasp_6dof` 等路径难以做真物理回归。

---

## 五、目标目录树参考（以“方案 B 长期演进态”为例）

以下仅作结构讨论参考，展示了“能力子包 + 复杂度达标才升方法子目录”的清晰边界（若本轮采用方案 A 或 B1，则先通过薄入口 + `modules/` 呈现同一套逻辑分类，暂不搬迁旧文件）：

```text
mobile_manipulator/
├── core/                         # [B2可选] 零重依赖基础契约：夹爪冻结常数单一真源、GraspPose6D、TrajectoryPlan、ValidationResult、SE(2)/四元数工具
├── modules/                      # [本轮核心] 统一能力目录查询 CLI、ModuleOption 协议、YAML 配置驱动切换管线
├── config/                       # 冻结底层硬件与仿真参数（维持现状，非常规范）
├── assets/                       # 机器人与 YCB 资产定义（纯数据，不反向依赖 tasks）
├── scene/                        # 静态/动态场景配置、碰撞几何与独立 OBB 审计（区分纯 CPU 配置 vs Isaac 建场）
├── sensors/                      # 腕部 D435 传感封装
├── sim/                          # SimulationRuntime 仿真外壳（冻结）
├── control/                      # 冻结底层控制接口、URDF FK、连续底盘导航与安全停机
├── perception/                   # 严格“纯在线”感知：2D 分割、传感器退化、多视角融合与 UnifiedLocalEnvironment
├── grasping/  (或 perception/grasp_*)  # 抓姿生成（单文件: analytical/vgn/edgegrasp/graspgenx/cached）+ 夹爪帧适配 + 候选库 + 在线选择
├── kinematics/                   # 运动学与可达性：统一独立 IK 接口（dls_ik / curobo_batch_ik）+ RM4D + 前筛索引
├── planning/                     # 完整轨迹规划统一接口：self_grasp_planner + curobo/（多文件方法子目录）
├── evaluation/                   # [物理隔离离线真值] 观测回放、offline_geom_v2、legacy_m2b_eval、在线/离线九类诊断、PhaseContactAuditor
├── tasks/                        # 高层任务编排、动态动作空间、传统基线、场景规格（JSON 移入 tasks/data/；Stage-0/1 历史归入 legacy/）
├── envs/                         # 不同阶段独立 RL Gymnasium 环境
├── viz/                          # 独立 3D HTML 交互可视化
└── teleop/                       # 人工遥操作调试工具
```

---

## 六、提交 Codex 评审窗口共同拍板的 6 个关键问题

为便于高效收敛决策，建议将以下 6 个问题连同本报告发给 Codex 评审窗口逐项确认：

1. **重构深度抉择（方案 A vs 方案 B1→B2 vs 方案 C）**：本轮是否严格坚守“零修改 `exp09/exp10` SHA256 锁定的 6 个文件”红线，先落地**方案 A / B1**（薄入口 + 统一切换 + 离线等价验证），把涉及拆解 `grasp_executor_6dof.py` 和目录物理搬迁的 **B2** 留待当前工作区完成阶段性 Git 归档后再决定？
2. **方法级子目录规则**：是否同意采用“**按能力建组/子包；内部方法默认单文件，仅当单方法代码达 ≥2–3 文件或含专属训练/配置/资产时才升格为方法子目录（如 `curobo/`、未来 Ch.3/Ch.4 学习模块）**”，避免为 VGN / EdgeGraspNet / GraspGen-X 的单文件适配器建空壳文件夹？
3. **离线真值评测模块归属**：`compound_geom_eval.py`、`m2b_offline_eval.py`、`grasp_diagnostics.py`、`observation_replay.py` 当前混在 `perception/` 中。本轮是仅在目录系统里将它们归类到 `evaluation_viz` 并显式标红“严禁在线导入”，还是直接新增薄门面包 `mobile_manipulator/evaluation/`？
4. **跨实验已复用能力的沉淀边界**：
   - `PhaseContactAuditor`（已被 6 个实验批次跨目录引用）本轮是仅做索引，还是顺带沉淀一份公共封装？
   - `exp08_batch5/hybrid.py`（C→std 共享预算选择）与 `exp10_batch7/filter7.py`（臂展+静态工具 OBB 前筛）继续按原任务书要求**保留在实验目录、公共包只索引路径**，是否确认无变化？
5. **非锁定文件的顺手小修边界**：例如 `perception/rgbd.py` 顶层 `matplotlib` 导入导致纯 NumPy 离线脚本初始化 matplotlib 缓存、`tasks/` 内 4 个 2,500 行 JSON 文件与历史 Stage-0/1 脚本并列等问题，本轮是“严格不做无关改动，只记录在案”，还是允许顺手消除 `rgbd.py` 的 `matplotlib` 顶层依赖？
6. **后续新建算法/方法的新增落位规范**：在即将编写的中文模块使用指南中，对后续新增的抓姿生成器、独立 IK、完整规划器、可达性前筛与学习策略，应明确写死哪套落位约定（对应问题 1–3 的最终决议）？

---

*说明：撰写本审阅报告期间未修改任何已有源码、配置、实验脚本或历史产物，工作区保持交接原样，等待共同评审确认后立即按最终方案实施。*
