# 系统模块耦合审查与后续论文复现架构兼容性分析

- **日期**：2026-12-18
- **目标**：为下一阶段“先复现并公平对照学术界代表性抓取与主动感知/移动决策方法，再据实证决定研究方向”做好最小工程接口与架构边界准备。
- **原则**：尽量复用现有稳定模块（`SimulationRuntime`、`GraspPlanner6D`、`UsdCollisionValidator`、`execute_grasp_6dof`、`compound_geom_eval.py`），避免过度抽象与大规模重构。

---

## 一、现有系统 8 大模块耦合审查

| 序号 | 模块 | 现有核心文件 | 当前耦合度评估 | 具体耦合点与外部方法接入阻碍 | 本轮最小解耦动作 |
|---|---|---|---|---|---|
| **1** | RGB-D 感知与目标分割 | `perception/segmenter.py`、`sim/runtime.py` | **低（已解耦）** | `BaseSegmenter.predict(rgb, target_class, depth_m)` 已实现 `Oracle / Degraded / Semantic` 可插拔，在线零真值。 | 直接复用，无需重构。 |
| **2** | 点云处理与多视角融合 | `perception/multiview_fusion.py`、`perception/task_frame.py` | **低–中** | `MultiViewSceneFusion` 已维护融合点云、`50cm@10mm` 三态 3D 栅格、`32×32` BEV 与每帧 `view_frames_history`（含 `depth_m, K, T_task_optical, masks`）。未内置 Open3D TSDF 积分器。 | 复用 `view_frames_history`，后续接 VGN/GIGA/Breyer 时外挂轻量 TSDF 适配器即可，不改融合核。 |
| **3** | 目标几何表示 | `perception/observed_grasp_candidates.py` | **高（强绑定！）** | `generate_and_plan_multiview_candidates()` 强依赖 `fit_single_view_geometry()` 输出 `cylinder/cuboid` 拟合结果，且 `target_class_to_shape_family()` 硬绑定形状家族。 | **已解耦**：`GraspObservationInput.est_geometry` 设为可选，允许点云/TSDF 外部网络完全绕过圆柱/长方体拟合直接生成抓姿。 |
| **4** | 抓取候选生成 | `perception/observed_grasp_candidates.py`、`multiview_fusion.py` | **高（强绑定！）** | `_make_grasp_from_angles` 将几何中心与抓取中心绑死，且硬编码在 `generate_and_plan_multiview_candidates()` 内部，无法切换外部生成器。 | **已新增最小接口** [grasp_interface.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/perception/grasp_interface.py)（`GraspGeneratorProtocol` + `GraspCandidateProposal` + `GripperFrameAdapter`）与独立 [offcenter_grasp_generator.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/perception/offcenter_grasp_generator.py)。 |
| **5** | 候选评分与预筛 | `multiview_fusion.py`（L863–1005） | **高（强绑定！）** | 原管线强制经过 `RM4D > 0.05` + `_palm_and_corridor_from_3d_grid` + `fast_score` 排序后才进入规划，外部网络无法单独测其原生分数或关闭 RM4D 对照。 | **已解耦**：`evaluate_proposals_four_stages()` 默认不强制 RM4D，可独立按方法 `raw_quality_score` 或可选 RM4D 排序，分 4 阶段（原始→夹爪适配→规划→执行）记录漏斗。 |
| **6** | IK、碰撞检查与完整轨迹规划 | `tasks/grasp_executor_6dof.py`（`GraspPlanner6D`、`UsdCollisionValidator`） | **极低（已高度解耦）** | **重大利好**：`GraspPlanner6D.plan()` 仅吃 `GraspPose6D` + `UsdCollisionValidator`（以及可选的 `target_object_spec, target_world_pose` 用于持物扫掠，且已按 `inv(T_l6) @ target_world_pose` 精确变换偏心刚体！），对几何拟合、RM4D、B5 零依赖！ | **直接复用，零修改！** 仅在无拟合几何的外部方法接入时，用实测点云后缘/AABB 填充 `extract_clear_x_m` 与持物包围盒。 |
| **7** | 底盘移动与主动观察决策 | `tasks/mobile_active_actions.py`、`tasks/mobile_baselines.py` | **中高（待后续按需拆薄层）** | `build_dynamic_action_set()` 直接硬调用 `generate_and_plan_multiview_candidates()`；`run_mobile_episode()` 将回合控制循环与 `B1..B6` 策略分支写在同一函数内；底盘候选深度耦合 `ComfortRM4D`。 | 抓取生成侧可通过注入 `GraspGeneratorProtocol` 替换；高层策略侧先完成兼容性分析（见第三节），待选定复现论文后再开最小 Policy 回调口，本轮不改正式 `B5`。 |
| **8** | 完整 PhysX 执行与离线评价 | `grasp_executor_6dof.py`（`execute_grasp_6dof`）、`perception/compound_geom_eval.py` | **极低（已高度解耦）** | 仅消费标准 `GraspPose6D` 与 `TrajectoryPlan`，对候选来源完全透明；`geom_eval_v2` 已验证 `87.5%` 物理吻合且不依赖规则圆柱代理。 | **直接复用，零修改！** |

---

## 二、最小通用抓取候选接口设计说明（已落地并单测验证）

核心实现见 [grasp_interface.py](file:///home/xiangchen/isaac/projects/mobile_manipulator/mobile_manipulator/perception/grasp_interface.py)：

1. **输入契约 `GraspObservationInput`**：统一提供在线 `target_points_w`、`obstacle_points_w`、`base_pose_w`、`camera_poses_w`、`T_world_camera_latest`、货架已知静态参数、夹爪开口上限，以及**可选的** `est_geometry` / `local_grid` / `view_frames_history`。严禁包含动态真值与资产 ID。
2. **输出契约 `GraspCandidateProposal`**：包含 `candidate_id`、`source_method`、`frame_id`（`world|task|camera`）、`units`（`m|mm`）、`grasp_center`、`rotation_matrix_3x3`、`approach_dir`、`closing_dir`、`predicted_width_m`、`raw_quality_score`（可选）、`grasp_depth_m`（可选）、`gripper_convention` 及纯在线 `metadata`。
3. **显式夹爪适配器 `GripperFrameAdapter`**：
   - 预置 `xarm_parallel_internal`、`contact_graspnet_panda`、`graspnet_1b_api`、`vgn_giga_panda` 四个显式坐标系与原点约定，**未注册约定直接拒止、严禁盲目透传外部 6-DoF 位姿**；
   - 显式完成 `camera/task -> world` 变换、局部轴重排（如 Panda `X=closing` -> 本平台 `Y=closing`，GraspNet `X=approach` -> 本平台 `Z=approach`）、掌基/指基到夹持中心平移、自适应 TCP 留空（`≤155 mm`）、`88 mm` 最大开口/ `80 mm` L1 截断，以及不依赖圆柱/长方体拟合的点云后缘 `extract_clear_x_m` 计算。
   - **安全红线**：凡 `requires_checkout_visual_verification=True` 的外部约定，在首次拉取对应仓库代码时**必须对照其可视化工具（如 `plot_gripper_pro_max` / `panda_grasp.py`）在 Isaac 中目视校验轴向与深度**，禁止仅凭文字假设直接跑批量实验。
4. **四阶段解耦比较 `evaluate_proposals_four_stages(...)`**：
   - **Stage 1**：原始候选数与原生评分分布（保留外部网络自身排序）；
   - **Stage 2**：夹爪帧适配通过数、L1 宽/桌板通过数及可选 RM4D/掌部预筛通过数；
   - **Stage 3**：统一 `GraspPlanner6D`（相同预算 `K` 与扩展预算）IK/L3/L4 规划命中率与各阶段失败分布；
   - **Stage 4**：直连 `execute_grasp_6dof` 与 `evaluate_candidate_compound_geom` 输出完整 PhysX 与 `v2` 净空。

---

## 三、面向后续主动感知与移动决策论文复现的架构兼容性审查

针对五类代表性主动感知/移动操作方法，本轮仅做系统级接口与公平性审查（暂不开发复现代码）：

| 目标论文 / 方法 | 原论文核心机制 | 当前平台可直接复用能力 | 需要新增的最小适配层 | 与当前平台的核心假设差异 | 公平对照与防“人为削弱”要点 |
|---|---|---|---|---|---|
| **1. Breyer Active Grasp**（IROS 2022，固定臂闭环 NBV） | 腕部 D435 多视角积分 `40³` TSDF + Target-ROI 射线信息增益选下一视点 + VGN 抓取质量达标即停观抓取 | `SimulationRuntime`、腕部 D435、`BaseSegmenter`、`resolve_safe_viewpoints`、`GraspPlanner6D`、`execute_grasp_6dof` | ① 基于 `view_frames_history` 的 `30cm` Open3D TSDF 积分器；② VGN 候选适配器（接入 `GraspGeneratorProtocol`）；③ 固定底盘闭环 NBV 策略薄封装 | 无移动底盘；原实验为开放桌面半球视点，货架存在顶板/侧壁遮挡且要求水平抽出 | 定位为**固定底盘主动感知强对照**；保留其原生 Target-ROI IG 公式与 VGN 停观阈值；在货架可行视点集上与 `B3` 共享完全相同的视点预算、时间/观察计数与 `GraspPlanner6D`。 |
| **2. ActPerMoMa**（RA-L 2024，移动操作主动感知） | 后退时域采样多条移动路径，综合路径沿程视觉信息增益、抓取可达性与运动代价联合决策 | 连续 3-DoF 底盘运动 `move_base_continuous`、`validate_base_pose_and_path`、`ComfortRM4D`、3D 占据栅格与 Z-Buffer IG、`execute_grasp_6dof` | ① 路径级/多步前瞻底盘+视点联合效用打分器（替代当前 `B5` 单步贪心）；② 高层策略可插拔回调接口 | **传感器重大差异**：原论文使用 TIAGo++ 独立**头部云台相机**（边移动边看）；我方为**单腕部相机**（移动时臂收纳，观察与操作互斥） | **必须在实验设定中明确标注相机构型差异**：单腕部平台无法复现“边走边连续云台扫视”，应将其核心“后退时域路径效用（IG + 可达性 - 代价）”公平映射为“站位-腕部视点组合序列评估”，并给予足够候选路径采样预算，不因离散化过粗削弱它。 |
| **3. COMPASS**（ICRA 2026，受限空间主动感知规划） | 受限环境下近场安全扫描 + 操作效用引导探索树（MUE-RRT，耦合可操作度、遮挡 IG 与运动代价）+ 受限操作构型生成 | **高度同构！** 受限 35/30 cm 货架、腕部相机、`UsdCollisionValidator`、`FastConstrainedIK`、`ComfortRM4D`、`LocalOccupancyGrid3D` | ① 纯 Python 抽离 MUE-RRT 视点/构型探索器（脱钩 ROS/MoveIt）；② 将当前 5 组固定候选视角扩展为允许连续无碰腕部视点采样 | 原论文面向**固定底盘受限机械臂**；且依赖连续视点探索而非固定 5 视点模板 | 若把 COMPASS 强行限制在我方 5 个预设视点内会严重削弱其 MUE-RRT 优势！复现时应保留其连续空间/宽视点池探索能力，与我方统一比较**观察次数、真实规划总耗时（CPU wall time）、机械臂运动量与最终出架成功率**。 |
| **4. Kim et al.**（ICRA 2025，受限杂乱环境主动感知与取出规划） | 围绕抓取与**持物抽出扫掠空间**中的关键未知区域做任务定向主动补观 + 障碍物重排 | 货架 `shelf_extract` 持物扫掠 OBB、`LocalOccupancyGrid3D`（三态未知体素查询）、`GraspPlanner6D`、`execute_grasp_6dof` | ① 沿候选抓取+抽出扫掠体积反查关键未知体素的任务定向 IG 计算模块；② **关键边界**：当前课题边界禁止推挤/重排邻物 | 原论文**允许障碍物重排（rearrangement）**，而我方硬约束为**禁止随意移动邻物** | 严禁把“砍掉重排模块”说成完整复现 Kim 2025！只能定位为**“无重排受限版本（Kim-ActiveSensing-Only / 扫掠走廊关键未知区补观机制对照）”**，并在结果分析中区分“可无碰取出场景”与“无重排物理阻塞场景（如 `#05/#14`）”。 |
| **5. ACE-NBV**（CoRL 2023，可供性驱动 NBV） | 用学习型抓取可供性/不确定性直接驱动下一最佳视角选择（以提升抓取成功概率而非纯几何重建为目标） | `BaseSegmenter`、腕部相机、`GraspGeneratorProtocol`（可接 VGN/GIGA 输出可供性热图）、`resolve_safe_viewpoints` | ① 可供性不确定性/期望可供性增益（Affordance IG）评分器；② 统一停观与预算接口 | 原论文主要面向固定机械臂桌面/单物或局部杂乱，未含移动底盘与货架出架 | 定位为**“几何 IG（Breyer） vs 任务/可供性 IG（ACE-NBV）”**的公平固定底盘对照，确保二者共享完全相同的底层抓取网络（如 VGN/GIGA）、相同视点池与相同观察预算。 |

### 统一高层策略公平对比的四项工程前提（待选定论文后按需落地）
1. **共享同一感知与执行底座**：全部方法通过完全相同的 `SimulationRuntime`（同一 `physics_device` 与 `freespace_only` / `default` 速度档位）、同一 `BaseSegmenter`（`N0–N3` 或实测分割器）、同一 `GraspPlanner6D` 与 `execute_grasp_6dof` 接受物理验收。
2. **抓取生成器与高层策略正交解耦**：允许“固定高层策略 × 不同抓取生成器（居中 / 非居中 / VGN / GIGA / GraspNet / Contact-GraspNet）”与“固定抓取生成器 × 不同高层策略（B3 / B5 / Breyer / COMPASS / ActPerMoMa 机制）”两类正交对照矩阵。
3. **预算指标全口径对齐**：不能仅限“观察次数”，而应同时报告 **观察次数、底盘移动次数、底盘行程、机械臂关节运动量、规划/网络推理墙钟耗时与仿真时间**，使“少看但重算”与“多看但轻量”的方法可客观权衡。
4. **不强制统一视点集压扁论文特色**：对于依赖连续视点探索（COMPASS）或密集候选采样的方法，允许在相同**物理安全与机械臂关节限位**下使用其原生视点提议机制，但所有视角移动均真实计入机械臂运动量与耗时。
