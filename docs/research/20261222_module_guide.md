# 移动机械臂自主抓取课题 · 模块目录、正式场景与历史归档使用指南

- **版本日期**：2026-12-22（含第二轮实机只读 `real_io` 架构兼容与验收补强同步）
- **适用基线**：本地备份提交 `76b410c` 之后的一步到位模块化重构 + 场景与历史测试体系整理归档 + 实机只读接入登记
- **关联文档**：[重构实施决议](20261222_refactor_decision.md) · [模块重构任务书](20261222_gemini_modular_refactor.md) · [实机早期验证方案](20261222_real_hardware_plan.md) · [首轮等价性报告](experiments/exp11_module_check/20261222_modular_equivalence_report.md) · [第二轮补充验证报告](experiments/exp11_module_check/20261222_round2_real_io_and_verify_supplement.md) · [复现命令](../../launch/experiments/exp11_module_check/COMMAND.md)

---

## 一、重构后源码目录树

```text
mobile_manipulator/
├── contracts/                      # 公共零重依赖契约层（避开 .gitignore 的 core/）
│   ├── math_utils.py               # pose_matrix / rotmat_to_rotvec / SE(2) / 点到 OBB 有向距离
│   ├── gripper_geometry.py         # 冻结平行夹爪唯一几何真值常数与开合换算
│   ├── grasp_types.py              # GraspPose6D / HeldObjectSpec / ValidationResult / TrajectoryPlan / GraspExecutionReport
│   ├── online_geometry.py          # EstimatedObjectSpec / SingleViewGeometryEstimate
│   └── feature_whitelist.py        # 规划前/后特征白名单与防泄漏校验
├── kinematics/                     # 正逆运动学、独立 IK 切换与可达性先验
│   ├── chain.py                    # UrdfArmChain / XARM6_COMFORT_LIMITS_DEG（原 control/arm_kinematics）
│   ├── dls_ik.py                   # FastConstrainedIK（抽自原 tasks/grasp_executor_6dof）
│   ├── ik.py                       # 统一可切换独立 IK 适配层（dls_constrained_ik / curobo_batch_ik）
│   ├── rm4d.py                     # ComfortRM4D 4D 舒适可达图
│   └── reachability.py             # 可达性先验工厂与第 6 类目录
├── scene/                          # 物理环境结构、静态/动态碰撞模型与独立 OBB 审计
│   ├── object_specs.py             # SceneObjectSpec / ShelfObjectSpec 共享刚体规格
│   ├── unified_shelf_scene.py      # UnifiedShelfSceneCfg / UnifiedShelfScene（支撑两大正式环境）
│   ├── formal_scenes.py            # 两大正式研究主场景工厂、4 层边界定义与 22 预设注册表
│   ├── scene_cfg.py                # 统一场景查询门面（保留全部 22 ID + 正式别名）
│   ├── usd_collision_validator.py  # 独立 15 轴 OBB SAT 碰撞校验器（抽自原 grasp_executor_6dof）
│   ├── collision_geometry.py       # URDF 连杆位姿与基础 SAT
│   ├── collision_audit.py          # 第 8 类碰撞建模与独立复核目录
│   ├── inputs.py                   # 第 1 类场景/传感/输入目录
│   ├── {planar_support,base_table_safety,runtime_base_safety,contact_observation,contact_policy,gpu_contact_reports,wheel_visuals,gripper_visuals}.py
│   ├── legacy/                     # 历史场景归档（保留原物理参数与旧路径兼容桩）
│   │   ├── presets.py              # TabletopSceneCfg / OccluderCfg / M0–M2C 历史预设
│   │   ├── tabletop_scene.py       # 历史 M0/M1 TabletopScene
│   │   └── multi_object_scene.py   # 历史 M2A/M2A.5 MultiObjectTableScene
│   └── {tabletop_scene,multi_object_scene}.py  # 兼容桩（保障 sim/runtime.py 零字节修改）
├── planning/                       # 完整 6-DoF 抓取轨迹规划
│   ├── self_grasp_planner.py       # GraspPlanner6D（抽自原 grasp_executor_6dof）
│   ├── grasp_planners.py           # 统一可切换规划器适配层（强制检查内部 IK 绑定 + 独立 OBB 审计）
│   ├── curobo/                     # 复杂方法独立子包（原 planning/curobo_*.py）
│   │   ├── xarm6_model.py          # 197 球 xArm6 碰撞模型构建
│   │   ├── batch_ik.py             # BatchIK（完整保留 profile7.py 行标记）
│   │   └── grasp_planner.py        # CuRoboGraspPlanner v2
│   └── curobo_{xarm6_model,batch_ik,grasp_planner}.py  # 规范模块别名桩（支持 chains.py patch.object）
├── perception/                     # 纯在线感知、2D 分割、多视角融合、几何拟合与在线回放
│   ├── rgbd.py                     # RGB-D 投影（matplotlib 延迟导入）
│   ├── segmenter.py                # BaseSegmenter / Oracle / Degraded / SemanticSegmenter / InstanceSegmenter
│   ├── segmentation.py             # 第 2 类分割统一工厂与目录
│   ├── sensor_degradation.py       # M2B-2 参数化深度与掩膜退化（N0–N3）
│   ├── task_frame.py               # TaskFrame / BasePoseProvider
│   ├── tsdf.py                     # NumpyUniformTSDFVolume（已从 VGN 解耦）
│   ├── geometry_fit.py             # 在线点云清洗、障碍聚类、圆柱/长方体拟合与有效夹宽
│   ├── multiview_fusion.py         # M2C 双轨多视角融合（50³ 四态栅格 + 32×32 BEV）
│   ├── unified_local_env.py        # 3A 统一局部环境（全分辨率点云 + 五态栅格 + 按需导出）
│   ├── mapping.py                  # 第 3 类局部建图与空间表达目录
│   ├── online_replay.py            # 纯在线仿真观测回放（严禁触碰 offline_gt_*）
│   ├── real_replay.py              # GPU 服务器端实机 RGB-D 只读回放、光学系点云与能力门控（零 ROS/Isaac/Torch）
│   └── {grasp_interface,offcenter_grasp_generator,vgn_grasp_generator,edgegrasp_adapter,graspgenx_adapter,grasp_candidate_store,grasp_diagnostics,observation_replay,observed_grasp_candidates,compound_geom_eval,m2b_offline_eval}.py  # 旧路径兼容桩
├── real_io/                        # NUC 可独立解压运行的实机静止视角只读采集与 NPZ 读写（零主包/Isaac/Torch 依赖）
│   ├── frame.py                    # RGBDFrame 光学系只读 NumPy 契约与强校验
│   ├── camera.py                   # 纯 CPU 图像解码与双 CameraInfo 无畸变针孔核验
│   ├── capture.py                  # NUC 静止视角 ROS 2 只读订阅采集器（无动作输出，真机未测）
│   ├── records.py                  # nuc_static_v1 与旧 demo NPZ 读写/整组校验/停稳机械臂反馈检查
│   ├── check_offline.py            # 合成 ROS 消息本地离线自检（零 DDS/硬件）
│   └── README.md                   # NUC 解压采集与服务器回放操作手册
├── grasping/                       # 抓取候选生成、坐标适配、在线诊断与解耦候选库
│   ├── interface.py                # GraspCandidateProposal / GripperFrameAdapter / 四阶段在线评估
│   ├── observed_pipeline.py        # 观察候选生成与规划管线（抽自 observed_grasp_candidates）
│   ├── online_diagnostics.py       # 纯在线九类抓取诊断（零 evaluation 依赖）
│   ├── candidate_store.py          # 解耦候选本体与站位评价库
│   ├── selection.py                # 第 5 类抓取筛选与诊断目录
│   └── generators/                 # 多算法抓取生成器独立子包 + 第 4 类统一工厂
│       ├── __init__.py             # create_grasp_generator + GRASP_GENERATION_CATEGORY
│       ├── analytical.py           # centered_analytical / offcenter_analytical / offcenter_pos_only
│       ├── vgn.py                  # vgn_pretrained（延迟导入 third_party/vgn）
│       ├── edgegrasp.py            # edgegrasp_std / vn_edgegrasp（延迟导入 third_party/edge_grasp_network）
│       ├── graspgenx.py            # graspgenx_moe / graspgenx_diff / graspgenx_moe_dense_side
│       └── cached.py               # cached_proposals_readonly（显式只读历史缓存回放）
├── evaluation/                     # 物理隔离的离线真值评测与接触审计（严禁在线路径导入）
│   ├── compound_geom_eval.py       # v2 复合/扫描网格离散路点几何评测
│   ├── legacy_m2b_eval.py          # 旧版 M2B 离线真值复核（legacy_offline_gt_ok）
│   ├── offline_diagnostics.py      # 离线真值精确几何九类诊断
│   ├── replay.py                   # OfflineGtCase / load_offline_gt_case / replay_case_methods
│   ├── contact_audit.py            # PhaseContactAuditor（抽自 exp04_batch1_diag，v1 语义不变）
│   └── catalog.py                  # 第 12 类离线评测与可视化目录
├── viz/                            # 零 Isaac 交互式 3D HTML 可视化（含 grasp_scene_viewer_html 与实机光学系 real_pointcloud_viewer）
├── control/                        # 低层控制（含 arm_kinematics 兼容桩与第 10 类目录 catalog.py）
├── sim/runtime.py                  # 冻结仿真运行时（字节级零修改）
├── tasks/                          # 冻结 6-DoF 执行器、正式任务布局、移动操作基线与历史任务归档
│   ├── grasp_executor_6dof.py      # 瘦身至 505 行（3 个冻结执行函数 AST 零改动 + 全量旧符号兼容）
│   ├── shelf_scenarios.py          # S1–S7 与封存未见测试集 H1–H4
│   ├── rack_dev_scenarios.py       # exp04 三层货架 20 开发任务
│   ├── randomized_shelf_scenarios.py
│   ├── data/                       # 4 份随机货架开发集 JSON（tasks/ 根目录保留相对符号链接）
│   ├── {mobile_active_actions,mobile_baselines,graspability,safety,decision_catalog}.py
│   ├── active_view/                # [逻辑归档 D 类] 早期 Active-View/PPO 原型
│   ├── legacy/                     # 历史 M0 真值抓取与早期遮挡/视觉抓取归档（保留旧路径兼容桩）
│   │   └── {ground_truth_grasp,ground_truth_grasp_rgbd,occlusion_scene,visual_grasp}.py
│   └── {ground_truth_grasp,ground_truth_grasp_rgbd,occlusion_scene,visual_grasp}.py  # 兼容桩
└── modules/                        # 统一 12 类目录聚合、配置驱动切换流水线与 CLI
    ├── spec.py                     # 零重依赖元数据契约与严格异常（禁止静默回退）
    ├── catalog.py                  # 12 类按需聚合、一致性校验与 Markdown 导出
    ├── pipeline.py                 # YAML/JSON + --set 切换运行器
    └── __main__.py                 # python3 -m mobile_manipulator.modules CLI
```

---

## 二、新旧文件迁移映射总表

| 旧路径（保留兼容桩或原位） | 新主实现路径 | 兼容方式 |
|---|---|---|
| `mobile_manipulator/tasks/grasp_executor_6dof.py`（原 2,092 行） | `contracts/{math_utils,gripper_geometry,grasp_types}.py` + `kinematics/dls_ik.py` + `scene/usd_collision_validator.py` + `planning/self_grasp_planner.py` + 瘦身 `tasks/grasp_executor_6dof.py`（505 行） | 原文件保留 3 个冻结执行函数与全部 66 个旧符号重导出（类/函数对象 `is` 一致） |
| `mobile_manipulator/control/arm_kinematics.py` | `mobile_manipulator/kinematics/chain.py` | `sys.modules[__name__] = _impl` |
| `mobile_manipulator/planning/curobo_{xarm6_model,batch_ik,grasp_planner}.py` | `mobile_manipulator/planning/curobo/{xarm6_model,batch_ik,grasp_planner}.py` | `sys.modules[__name__] = _impl`（完全兼容 `patch.object` 与 `profile7.py`） |
| `mobile_manipulator/perception/grasp_interface.py` | `mobile_manipulator/grasping/interface.py` | `sys.modules[__name__] = _impl` |
| `mobile_manipulator/perception/offcenter_grasp_generator.py` | `mobile_manipulator/grasping/generators/analytical.py` | `sys.modules[__name__] = _impl` |
| `mobile_manipulator/perception/vgn_grasp_generator.py` | `mobile_manipulator/grasping/generators/vgn.py` + `mobile_manipulator/perception/tsdf.py` | `sys.modules[__name__] = _impl` |
| `mobile_manipulator/perception/edgegrasp_adapter.py` | `mobile_manipulator/grasping/generators/edgegrasp.py` | `sys.modules[__name__] = _impl` |
| `mobile_manipulator/perception/graspgenx_adapter.py` | `mobile_manipulator/grasping/generators/graspgenx.py` | `sys.modules[__name__] = _impl` |
| `mobile_manipulator/perception/grasp_candidate_store.py` | `mobile_manipulator/grasping/candidate_store.py` | `sys.modules[__name__] = _impl` |
| `mobile_manipulator/perception/observed_grasp_candidates.py` | `perception/geometry_fit.py` + `grasping/observed_pipeline.py` + `contracts/online_geometry.py` | 兼容重导出保留全部旧符号 |
| `mobile_manipulator/perception/grasp_diagnostics.py` | 在线：`grasping/online_diagnostics.py`；离线真值：`evaluation/offline_diagnostics.py` | 兼容重导出保留双方全部旧符号 |
| `mobile_manipulator/perception/observation_replay.py` | 在线：`perception/online_replay.py`；离线真值：`evaluation/replay.py` | 兼容重导出保留双方全部旧符号 |
| `mobile_manipulator/perception/compound_geom_eval.py` | `mobile_manipulator/evaluation/compound_geom_eval.py` | `sys.modules[__name__] = _impl` |
| `mobile_manipulator/perception/m2b_offline_eval.py` | `mobile_manipulator/evaluation/legacy_m2b_eval.py` | `sys.modules[__name__] = _impl` |
| `launch/experiments/exp04_batch1_diag/capture_and_verify_batch1_isaac.py::PhaseContactAuditor` | `mobile_manipulator/evaluation/contact_audit.py::PhaseContactAuditor` | 原实验脚本一字不改，抽取公共类标注版本 `exp04_batch1_diag_v1` |
| `mobile_manipulator/tasks/random_shelf_dev_*.json`（4 份） | `mobile_manipulator/tasks/data/random_shelf_dev_*.json` | `tasks/` 根目录保留相对符号链接 `data/random_shelf_dev_*.json` |
| `mobile_manipulator/scene/{tabletop_scene,multi_object_scene}.py` | `mobile_manipulator/scene/legacy/{tabletop_scene,multi_object_scene}.py` + `scene/object_specs.py` | `sys.modules[__name__] = _impl`（`sim/runtime.py` 零改动） |
| `mobile_manipulator/tasks/{ground_truth_grasp,ground_truth_grasp_rgbd,occlusion_scene,visual_grasp}.py` | `mobile_manipulator/tasks/legacy/*.py` | `sys.modules[__name__] = _impl` |

---

## 三、课题 12 大功能模块目录（与代码 `catalog.py` 单一来源同步）

### 统一查询命令

```bash
python3 -B -m mobile_manipulator.modules categories
python3 -B -m mobile_manipulator.modules list
python3 -B -m mobile_manipulator.modules list --category grasp_generation
python3 -B -m mobile_manipulator.modules show offcenter_analytical
python3 -B -m mobile_manipulator.modules markdown
```

## 课题 12 大功能模块总览

| 序号 | 类别 ID | 功能类别 | 所在包路径 | 配置统一切换 | 可选项数 |
|---:|---|---|---|:---:|---:|
| 1 | `scene_io` | 场景、传感与输入 | `mobile_manipulator/scene/, mobile_manipulator/sensors/, mobile_manipulator/real_io/, mobile_manipulator/perception/{online_replay,real_replay}.py` | 否（目录/独立接口） | 6 |
| 2 | `segmentation` | 目标分割与掩膜退化（Segmentation） | `mobile_manipulator/perception/` | 是 | 5 |
| 3 | `mapping` | 局部建图、多视角融合与空间表达（Local Mapping & Representation） | `mobile_manipulator/perception/` | 否（目录/独立接口） | 5 |
| 4 | `grasp_generation` | 抓取位姿生成（Grasp Generation） | `mobile_manipulator/grasping/generators/` | 是 | 10 |
| 5 | `grasp_selection` | 抓取候选筛选、坐标适配与在线诊断（Grasp Selection & Filtering） | `mobile_manipulator/grasping/` | 否（目录/独立接口） | 5 |
| 6 | `reachability` | 可达性与前筛 | `mobile_manipulator/kinematics/` | 是 | 3 |
| 7 | `ik` | 正逆运动学（FK / 独立 IK） | `mobile_manipulator/kinematics/` | 是 | 4 |
| 8 | `collision_audit` | 碰撞建模与独立复核 | `mobile_manipulator/scene/` | 否（目录/独立接口） | 3 |
| 9 | `grasp_planning` | 完整抓取轨迹规划 | `mobile_manipulator/planning/` | 是 | 3 |
| 10 | `execution_control` | 物理执行与低层控制（Execution & Low-Level Control） | `mobile_manipulator/control/ & mobile_manipulator/sim/runtime.py` | 否（目录/独立接口） | 4 |
| 11 | `decision_rl` | 主动观测、底盘协调与高层决策（Active View & Decision / RL） | `mobile_manipulator/tasks/ & mobile_manipulator/envs/` | 否（目录/独立接口） | 4 |
| 12 | `evaluation_viz` | 离线评测、接触审计与三维可视化（Offline Evaluation, Audit & Viz） | `mobile_manipulator/evaluation/ & mobile_manipulator/viz/` | 否（目录/独立接口） | 7 |

### 1. 场景、传感与输入 (`scene_io`)
| 选项 ID | 名称 | 可用方式 | 验证状态 | 在线可用 | 环境/权重依赖 | 实现位置 |
|---|---|---|---|:---:|---|---|
| `scene_presets_cfg` | 正式物理场景入口与 22 预设目录（Scene） | 独立调用 | 基础环境已实测 | 是 | 读取配置仅需基础环境；实际建场需 env_isaaclab | `mobile_manipulator/scene/formal_scenes.py & mobile_manipulator/scene/scene_cfg.py::get_scene_cfg` |
| `wrist_rgbd_camera_sim` | [仿真在线采集] 腕部 D435 RGB-D 仿真采集器 | 独立调用 | 历史已验证(本轮核对接口) | 是 | env_isaaclab（需启动 Isaac Sim，本轮不启动） | `mobile_manipulator/sensors/wrist_camera.py::WristCamera` |
| `online_observation_replay` | [仿真数据回放] 纯在线仿真观测回放加载器（obs_replay_v1） | 只读回放/缓存 | 基础环境已实测 | 是 | 基础环境（纯 NumPy；含受控掩膜与理想仿真底盘位姿，严禁套用实机） | `mobile_manipulator/perception/online_replay.py::load_online_observation_case` |
| `real_nuc_static_capture` | [实机在线采集] NUC 腕部 D435 与 xArm6 静止视角只读采集器 | 独立调用 | 未验证（真机未测；合成消息离线自检 3/3） | 是 | 实车 NUC ROS 2 Humble + NumPy；独立包 `generated/real_io/20261222_readonly/real_io_nuc.tar.gz`，零 Isaac/Torch/主包依赖 | `mobile_manipulator/real_io/capture.py::StaticCapture` |
| `real_rgbd_replay` | [实机数据回放] 实机 RGB-D 只读回放与相机光学系点云处理 | 只读回放/缓存 | 基础环境已实测（2 组 50 帧实拍 + 合成 nuc_static_v1 + 反例；真机闭环未测） | 是 | 基础环境（纯 Python 3.10 + NumPy/SciPy，零 ROS/Isaac/Torch/CUDA） | `mobile_manipulator/real_io/records.py::{load,summarize} & mobile_manipulator/perception/real_replay.py::inspect_real_capture_dir` |
| `offline_gt_replay_loader` | 事后离线真值加载器（严禁在线导入） | 只读回放/缓存 | 基础环境已实测 | 否（对照/离线） | 基础环境（纯 NumPy） | `mobile_manipulator/evaluation/replay.py::load_offline_gt_case` |

### 2. 目标分割与掩膜退化 (`segmentation`)
| 选项 ID | 名称 | 可用方式 | 验证状态 | 在线可用 | 环境/权重依赖 | 实现位置 |
|---|---|---|---|:---:|---|---|
| `oracle_controlled` | 仿真实例真值分割上界（受控对照） | 配置可切换 | 基础环境已实测 | 否（对照/离线） | 基础 Python（NumPy / SciPy） | `mobile_manipulator/perception/segmenter.py::OracleSegmenter` |
| `degraded_controlled` | 参数化掩膜退化分割（M2B-2 N2 对照） | 配置可切换 | 基础环境已实测 | 否（对照/离线） | 基础 Python（NumPy / SciPy） | `mobile_manipulator/perception/segmenter.py::DegradedSegmenter` |
| `semantic_lite_unet` | 轻量深度可分离 U-Net 语义分割（纯 RGB 在线推理） | 配置可切换 | 独立环境已实测 | 是 | PyTorch（如 env_curobo）；权重：`generated/experiments/exp03b_observed_grasp_candidates/m2b3_checkpoints/best_lite_unet.pt` | `mobile_manipulator/perception/segmenter.py::SemanticSegmenter` |
| `replay_precomputed_masks` | 离线回放预存掩膜加载（只读） | 只读回放/缓存 | 基础环境已实测 | 是 | 基础 Python（NumPy） | `mobile_manipulator/perception/segmentation.py::ReplayPrecomputedMaskSegmenter` |
| `instance_slot` | 多实例分割扩展插槽（InstanceSegmenter） | 预留/待研究 | 未验证 | 是 | 取决于外部接入模型（无 `predict_fn` 时显式抛 `NotImplementedError`） | `mobile_manipulator/perception/segmenter.py::InstanceSegmenter` |

### 3. 局部建图、多视角融合与空间表达 (`mapping`)
| 选项 ID | 名称 | 可用方式 | 验证状态 | 在线可用 | 环境/权重依赖 | 实现位置 |
|---|---|---|---|:---:|---|---|
| `unified_local_env` | 统一局部环境融合器（UnifiedLocalEnvironment，主用） | 独立调用 | 基础环境已实测 | 是 | 基础 Python（NumPy / SciPy） | `mobile_manipulator/perception/unified_local_env.py::UnifiedLocalEnvironment` |
| `multiview_scene_fusion` | M2C 双轨多视角融合器（MultiViewSceneFusion） | 独立调用 | 基础环境已实测 | 是 | 基础 Python（NumPy / SciPy） | `mobile_manipulator/perception/multiview_fusion.py::MultiViewSceneFusion` |
| `geometry_fit_online` | 在线单/多视角目标几何拟合与障碍聚类 | 独立调用 | 基础环境已实测 | 是 | 基础 Python（NumPy / SciPy） | `mobile_manipulator/perception/geometry_fit.py::fit_single_view_geometry` |
| `tsdf_uniform_40` | 均匀 40³ TSDF 衍生表达（NumpyUniformTSDFVolume） | 独立调用 | 基础环境已实测 | 是 | 基础 Python（NumPy；可选 Open3D 加速） | `mobile_manipulator/perception/tsdf.py::NumpyUniformTSDFVolume` |
| `stage1_multiview_estimator_legacy` | 早期 M1 简单多视角质心估计器（历史遗留） | 独立调用 | 历史已验证(本轮核对接口) | 是 | 基础 Python（NumPy） | `mobile_manipulator/perception/estimator.py` |

### 4. 抓取位姿生成 (`grasp_generation`)
| 选项 ID | 名称 | 可用方式 | 验证状态 | 在线可用 | 环境/权重依赖 | 实现位置 |
|---|---|---|---|:---:|---|---|
| `centered_analytical` | 中心对称解析抓取（方法 A 基线） | 配置可切换 | 基础环境已实测 | 是 | 基础 Python（NumPy / SciPy） | `mobile_manipulator/grasping/generators/analytical.py::CenteredAnalyticalGraspGenerator` |
| `offcenter_analytical` | 非中心+局部倾角解析抓取（方法 C 主方案） | 配置可切换 | 基础环境已实测 | 是 | 基础 Python（NumPy / SciPy） | `mobile_manipulator/grasping/generators/analytical.py::OffCenterAnalyticalGraspGenerator` |
| `offcenter_pos_only` | 仅非中心抓姿位置解析（方法 C 消融版） | 配置可切换 | 基础环境已实测 | 是 | 基础 Python（NumPy / SciPy） | `mobile_manipulator/grasping/generators/analytical.py::OffCenterAnalyticalGraspGenerator` |
| `vgn_pretrained` | VGN 预训练 3D 体素抓取网络（CoRL 2020） | 配置可切换 | 独立环境已实测 | 是 | PyTorch（env_curobo）+ `third_party/vgn/src`；权重：`generated/weights/vgn/data/models/vgn_conv.pth` | `mobile_manipulator/grasping/generators/vgn.py::VGNProtocolGenerator` |
| `edgegrasp_std` | EdgeGraspNet 标准版（ICRA 2023，ckpt-180） | 配置可切换 | 独立环境已实测 | 是 | `env_edgegrasp`（PyTorch + PyG + torch_cluster）+ `third_party/edge_grasp_network` | `mobile_manipulator/grasping/generators/edgegrasp.py::EdgeGraspProtocolGenerator` |
| `vn_edgegrasp` | VN-EdgeGraspNet 旋转等变版（ICRA 2023，ckpt-105） | 配置可切换 | 历史已验证(本轮核对接口) | 是 | `env_edgegrasp` + `third_party/edge_grasp_network` | `mobile_manipulator/grasping/generators/edgegrasp.py::EdgeGraspProtocolGenerator` |
| `graspgenx_moe` | GraspGen-X GraspMoE（扩散 + 稀疏 OBB 融合） | 配置可切换 | 历史已验证(本轮核对接口) | 是 | `env_graspgenx`（PyTorch + CUDA + trimesh）+ `third_party/GraspGenX` | `mobile_manipulator/grasping/generators/graspgenx.py::GraspGenXProtocolGenerator` |
| `graspgenx_diff` | GraspGen-X 纯扩散分支（Diffusion） | 配置可切换 | 独立环境已实测 | 是 | `env_graspgenx`（PyTorch + CUDA + trimesh）+ `third_party/GraspGenX` | `mobile_manipulator/grasping/generators/graspgenx.py::GraspGenXProtocolGenerator` |
| `graspgenx_moe_dense_side` | GraspGen-X GraspMoE 稠密侧抓对照版 | 配置可切换 | 历史已验证(本轮核对接口) | 是 | `env_graspgenx`（PyTorch + CUDA + trimesh）+ `third_party/GraspGenX` | `mobile_manipulator/grasping/generators/graspgenx.py::GraspGenXProtocolGenerator` |
| `cached_proposals_readonly` | 历史候选缓存只读回放（非实时推理） | 只读回放/缓存 | 基础环境已实测 | 是 | 基础 Python，零 GPU/Torch 依赖（显式标注 `cached_readonly_replay`） | `mobile_manipulator/grasping/generators/cached.py::CachedProposalsGenerator` |

### 5–12 类其余能力项汇总

| 类别 ID | 选项 ID | 名称 | 可用方式 | 验证状态 | 在线可用 | 实现位置 |
|---|---|---|---|---|:---:|---|
| `grasp_selection` | `gripper_frame_adapter` | 统一夹爪坐标约定适配器 | 独立调用 | 基础环境已实测 | 是 | `grasping/interface.py::GripperFrameAdapter` |
| `grasp_selection` | `four_stage_proposal_evaluator` | 四阶段在线评估与原生分数 Top-K 筛选 | 独立调用 | 基础环境已实测 | 是 | `grasping/interface.py::evaluate_proposals_four_stages` |
| `grasp_selection` | `online_grasp_diagnostics` | 纯在线抓取质量九类诊断 | 独立调用 | 基础环境已实测 | 是 | `grasping/online_diagnostics.py::compute_online_grasp_diagnostics` |
| `grasp_selection` | `grasp_candidate_store` | 解耦抓取候选库 | 独立调用 | 基础环境已实测 | 是 | `grasping/candidate_store.py::GraspCandidateStore` |
| `grasp_selection` | `batch5_hybrid_c_to_std` | 第五批共享预算混合调度（C→std） | 历史实验索引 | 历史已验证 | 是 | `launch/experiments/exp08_batch5/hybrid.py` |
| `reachability` | `comfort_rm4d` | ComfortRM4D 4D 舒适可达图先验 | 配置可切换 | 基础环境已实测 | 是 | `kinematics/rm4d.py::ComfortRM4D` |
| `reachability` | `batch7_analytical_reach_filter` | 第七批固定站位解析臂展上界前筛 | 历史实验索引 | 历史已验证 | 是 | `launch/experiments/exp10_batch7/filter7.py::reach` |
| `reachability` | `batch7_static_tool_obb_filter` | 第七批静态结构与工具 OBB 干涉前筛 | 历史实验索引 | 历史已验证 | 是 | `launch/experiments/exp10_batch7/filter7.py::local` |
| `ik` | `urdf_arm_chain_fk` | URDF 固定链 FK / 雅可比 | 独立调用 | 基础环境已实测 | 是 | `kinematics/chain.py::UrdfArmChain` |
| `ik` | `dls_constrained_ik` | 自研纯 CPU 受限 DLS IK | 配置可切换 | 基础环境已实测 | 是 | `kinematics/dls_ik.py::FastConstrainedIK` |
| `ik` | `curobo_batch_ik` | cuRobo GPU 批量独立 IK | 配置可切换 | 独立环境已实测 | 是 | `planning/curobo/batch_ik.py::BatchIK` |
| `ik` | `stage1_legacy_dls_ik` | 阶段一历史顶抓 DLS IK | 历史实验索引 | 历史已验证 | 是 | `tasks/graspability.py::solve_dls_ik` |
| `collision_audit` | `usd_obb_sat_validator` | 独立 15 轴 OBB SAT 碰撞校验器 | 独立调用 | 基础环境已实测 | 是 | `scene/usd_collision_validator.py::UsdCollisionValidator` |
| `collision_audit` | `curobo_sphere_model` | cuRobo 197 球内部碰撞模型 | 独立调用 | 独立环境已实测 | 是 | `planning/curobo/xarm6_model.py` |
| `collision_audit` | `online_gripper_target_audit` | 在线夹爪-目标/闭合邻物点云审计 | 独立调用 | 基础环境已实测 | 是 | `grasping/interface.py::check_adapted_grasp_online_collisions` |
| `grasp_planning` | `self_grasp_planner_6d` | 自研 6-DoF 分段抓取规划器（默认基线） | 配置可切换 | 基础环境已实测 | 是 | `planning/self_grasp_planner.py::GraspPlanner6D` |
| `grasp_planning` | `curobo_grasp_planner` | cuRobo v2 GPU 多阶段绕障规划器 | 配置可切换 | 独立环境已实测 | 是 | `planning/curobo/grasp_planner.py::CuRoboGraspPlanner` |
| `grasp_planning` | `curobo_known_qpre_cspace` | cuRobo 指定已知 `q_pre` 构型保持规划 | 历史实验索引 | 历史已验证 | 是 | `launch/experiments/exp09_batch6/chains.py::Planner` |
| `execution_control` | `frozen_sim_runtime` | 冻结仿真运行时（Common Action） | 独立调用 | 历史已验证(SHA256 未变) | 是 | `sim/runtime.py::UnifiedRuntime` |
| `execution_control` | `grasp_executor_6dof_frozen` | 6-DoF 冻结抓取顺序执行器 | 独立调用 | 历史已验证(AST 未变) | 是 | `tasks/grasp_executor_6dof.py::execute_grasp_6dof` |
| `execution_control` | `low_level_controllers` | 底盘/机械臂/夹爪低层控制器与安全监测 | 独立调用 | 历史已验证 | 是 | `control/{planar_base,mobile_base_nav,arm_target,gripper_target,contact_safety}.py` |
| `execution_control` | `batch7_feedforward_suspended` | 第七批前馈控制验证（已中止并封存） | 历史实验索引 | 历史已验证 | 是 | `docs/research/experiments/exp10_batch7/` |
| `decision_rl` | `mobile_baselines_b1_b5` | 移动操作基线策略集（含冻结正式 B5） | 独立调用 | 历史已验证 | 是 | `tasks/mobile_baselines.py` |
| `decision_rl` | `mobile_active_actions` | 移动主动观测与抓取高层动作原语 | 独立调用 | 历史已验证 | 是 | `tasks/mobile_active_actions.py` |
| `decision_rl` | `active_view_rl_env` | Active-View 强化学习环境（早期接口） | 独立调用 | 未验证 | 是 | `envs/active_view_env.py` & `tasks/active_view/` |
| `decision_rl` | `base_stance_optimization_reserved` | 反向构型采样与底盘站位优化（预留） | 预留/待研究 | 未验证 | 是 | `docs/research/RESEARCH_QUESTIONS.md` |
| `evaluation_viz` | `offline_compound_geom_eval_v2` | v2 离线精细复合几何与扫描网格评测器 | 独立调用 | 基础环境已实测 | 否 | `evaluation/compound_geom_eval.py` |
| `evaluation_viz` | `legacy_m2b_offline_eval` | 旧版 M2B 离线真值复核 | 独立调用 | 基础环境已实测 | 否 | `evaluation/legacy_m2b_eval.py` |
| `evaluation_viz` | `offline_gt_grasp_diagnostics` | 离线真值抓取质量九类诊断 | 独立调用 | 基础环境已实测 | 否 | `evaluation/offline_diagnostics.py` |
| `evaluation_viz` | `offline_replay_evaluator` | 双轨离线真值加载与多方法重放评测 | 只读回放/缓存 | 基础环境已实测 | 否 | `evaluation/replay.py` |
| `evaluation_viz` | `phase_contact_auditor` | 120 Hz 分阶段 PhysX 接触审计器 | 独立调用 | 基础环境已实测 | 是 | `evaluation/contact_audit.py::PhaseContactAuditor` |
| `evaluation_viz` | `grasp_scene_viewer_html` | 独立三维交互式 HTML 可视化工具 | 独立调用 | 基础环境已实测 | 是 | `viz/grasp_scene_viewer_html.py` |
| `evaluation_viz` | `real_pointcloud_viewer_html` | 实机光学系点云与 RGB-D 离线可视化导出器 | 独立调用 | 基础环境已实测 | 是 | `viz/real_pointcloud_viewer.py` |

---

## 三（续）、仿真与实机双轨部署架构、四类观测来源与仓库边界

本课题采用**仿真主导研究、实机同步早期验证**双轨架构（详见 [20261222_real_hardware_plan.md](20261222_real_hardware_plan.md)）：

### 1. NUC、GPU 服务器与两个仓库的功能边界

| 部署节点 / 仓库 | 职责边界 | 允许与禁止事项 |
|---|---|---|
| **实车 NUC · `CarNav`（只读参考仓）** | 唯一真实设备驱动与现场执行控制（D435 相机、xArm6 机械臂、夹爪、底盘、MID360/IMU/Cartographer、现场安全保护） | 持有硬件控制权；`mobile_manipulator` 严禁跨仓 import `CarNav` 或修改其源码 |
| **实车 NUC · 独立解压的 `real_io`**（来自 `generated/real_io/20261222_readonly/real_io_nuc.tar.gz`） | 只读订阅已运行的 CarNav ROS 2 话题并打包静止视角 `nuc_static_v1` NPZ（含时间戳、双 `CameraInfo`、标定签名及可选停稳反馈） | 零动作输出、零 Isaac/Torch/CUDA/主包依赖；不重复拉起驱动，不可注册为默认运行项，当前真机未测 |
| **实验室 GPU 服务器 · `mobile_manipulator`** | 仿真大规模实验、实机离线校验/光学系点云处理，以及与 Isaac/ROS 解耦的核心研究算法（感知、建图、抓姿生成、IK、规划、独立 OBB 审计与后续学习训练） | 绝不持有真实硬件控制权、不逐周期远程驱动关节；严禁硬编码依赖兄弟目录 `../curobo_mapping_demo`（该目录原始文件完整保留，仅离线验证命令显式传入） |

### 2. 四类观测来源与实机禁止伪补齐红线

`mobile_manipulator/scene/inputs.py::OBSERVATION_SOURCES` 显式区分四类观测来源，并将事后真值 `offline_gt_only` 物理隔离在 `evaluation/`：
1. `sim_online_capture`（仿真在线采集：`WristCamera`）；
2. `sim_data_replay`（仿真数据回放：`perception/online_replay.py`，含受控掩膜与 `IdealSimBasePoseProvider`，仅限仿真）；
3. `real_online_capture`（NUC 实机只读在线采集：`real_io/capture.py`，`standalone_only`、真机未测）；
4. `real_data_replay`（实机数据只读回放：`real_io/records.py` + `perception/real_replay.py`，保留原始整数纳秒时间戳、标定与会话 ID、光学坐标系 `camera_color_optical_frame`、实测关节角与数据有效性）。

**严禁伪补齐**：缺少合格手眼外参 `T_end_optical`、同步底盘位姿、真实目标掩膜或停稳机械臂反馈时，`perception/real_replay.py::require_real_observation_for_stage` 显式抛出 `UnsupportedCombinationError`，严禁使用仿真真值、单位矩阵外参、零关节角或 `online_replay.py` 默认值补齐；停稳快照不得宣称曝光时刻同步。

---

## 四、正式研究场景定位、配置示例与全量 22 场景对照表

### 4.1 四层概念边界

1. **Scene（物理环境结构）**：静态物理结构（50 cm 开放桌面 / 50 cm 操作层三层受限货架）、照明与物体资产库；不包含目标摆放位置或算法参数（入口：`mobile_manipulator/scene/formal_scenes.py`、`scene_cfg.py`）。
2. **Scenario（任务布局）**：在指定 Scene 上激活的具体目标物体、邻物布局、遮挡与机器人初始底盘/视点序列（如 `C01–C10`、`rack_dev_scenarios` 20 任务、`tasks/data/random_shelf_dev_*.json`、封存 `H1–H4`、特殊件 `F0/F1`）。
3. **Experiment（实验协议）**：算法模块组合、YAML 切换配置、预算与对照口径（`launch/experiments/exp02..exp11`）。
4. **Episode（单次回合）**：单个 Scenario 在给定 Experiment 下的一次执行轨迹、接触审计与结果记录。

### 4.2 当前两类正式物理环境配置与调用示例

```python
from mobile_manipulator.scene.scene_cfg import (
    build_constrained_shelf_scene_cfg,
    build_open_table_scene_cfg,
    get_scene_cfg,
    list_scene_presets,
)

# 1) 正式主环境 1：50 cm 高开放桌面（默认 mixed 资产，与 exp04_table50_mixed 逐字段一致）
table_cfg = get_scene_cfg('open_table_50')          # 等价于 get_scene_cfg('exp04_table50_mixed')
table_ycb = build_open_table_scene_cfg(asset_pack='ycb')

# 2) 正式主环境 2：50 cm 底板 / 35 cm 主净空三层受限货架（默认 mixed 资产，与 exp04_rack35_mixed 逐字段一致）
shelf_cfg = get_scene_cfg('constrained_shelf_35')   # 等价于 get_scene_cfg('exp04_rack35_mixed')
shelf_30  = build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack='mixed')

# 3) 空白基础调试环境
empty_cfg = get_scene_cfg('empty')                  # 返回 None

# 4) 查询按状态分类的全部 22 个预设
formal_presets = list_scene_presets(status='formal')
legacy_presets = list_scene_presets(status='legacy')
```

### 4.3 全部 22 个场景 ID 中文对照表（来源：`scene/formal_scenes.py::SCENE_PRESET_REGISTRY`）

| 场景 ID | 正式别名/推荐替代 | 状态 | 物理结构与参数 | 物体资产 | 底层配置类 | 用途与主要依赖 |
|---|---|---|---|---|---|---|
| `exp04_table50_mixed` | `open_table_50` | 正式研究主环境 | open_table_50 (底板 50 cm) | `mixed` | `UnifiedShelfSceneCfg (rack_style=open_table)` | 正式主环境 1：50 cm 高开放桌面 + 混合资产库（内置 8 物体 + YCB 扫描物体），用于开放桌面抓取基线与跨场景对照。 主要依赖：Batch 1–7 C01/C03 桌面用例（exp04_batch1_diag/batch1_scenarios.py）、tests/grasping/test_collision_audit_and_replay.py |
| `exp04_rack35_mixed` | `constrained_shelf_35` | 正式研究主环境 | constrained_shelf (底板 50 cm / 净高 35 cm) | `mixed` | `UnifiedShelfSceneCfg (rack_style=three_tier_warehouse)` | 正式主环境 2：50 cm 操作层 / 35 cm 主净空三层受限货架 + 混合资产库，为受限操作环境抓取与规划核心主战场。 主要依赖：Batch 1–7 C02/C04–C10 货架用例、random_shelf_dev_v01/v02_mixed36.json、exp04_random_dev、tests/scenes/test_randomized_shelf_scenarios.py |
| `empty` | — | 基础调试环境 | empty (无物理物体) | `none` | `None (empty stage)` | 无场景物体的空白调试环境，用于自由空间底盘/机械臂/夹爪基础标定与视觉自检。 主要依赖：sim/runtime.py 默认值、launch/mobile_manipulator_gui.py、tools/diagnostics/check_{wheel_visuals,wrist_camera}.py、exp08_batch5/local_mesh.py |
| `exp04_rack35_ycb` | 推荐 `build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack="ycb")` | 正式架构参数变体 | constrained_shelf (底板 50 cm / 净高 35 cm) | `ycb` | `UnifiedShelfSceneCfg (rack_style=three_tier_warehouse)` | 35 cm 三层货架纯 YCB 扫描资产变体。 主要依赖：random_shelf_dev_v01/v02_ycb36.json、launch/experiments/exp04_ycb_assets/*、tasks/randomized_shelf_scenarios.py |
| `exp04_rack30_ycb` | 推荐 `build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack="ycb")` | 正式架构参数变体 | constrained_shelf (底板 50 cm / 净高 30 cm) | `ycb` | `UnifiedShelfSceneCfg (rack_style=three_tier_warehouse)` | 30 cm 低净空压力层三层货架 + 纯 YCB 资产变体。 主要依赖：scene_cfg.py 预设注册（压力层预留） |
| `exp04_table50_ycb` | 推荐 `build_open_table_scene_cfg(asset_pack="ycb")` | 正式架构参数变体 | open_table_50 (底板 50 cm) | `ycb` | `UnifiedShelfSceneCfg (rack_style=open_table)` | 50 cm 开放桌面 + 纯 YCB 资产变体。 主要依赖：launch/experiments/exp04_ycb_assets/run_ycb_single_and_degraded_exp.py |
| `exp04_rack35` | 推荐 `build_constrained_shelf_scene_cfg(clearance_m=0.35, asset_pack="builtin")` | 正式架构参数变体 | constrained_shelf (底板 50 cm / 净高 35 cm) | `builtin` | `UnifiedShelfSceneCfg (rack_style=three_tier_warehouse)` | 35 cm 三层货架 + 内置 8 基础/复合刚体（exp04 20 任务开发诊断集）。 主要依赖：tasks/rack_dev_scenarios.py、launch/experiments/exp04_rack_dev/*、tests/scenes/test_exp04_runner_and_scenarios.py、tests/grasping/test_ycb_and_compound_geom.py |
| `exp04_rack30` | 推荐 `build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack="builtin")` | 正式架构参数变体 | constrained_shelf (底板 50 cm / 净高 30 cm) | `builtin` | `UnifiedShelfSceneCfg (rack_style=three_tier_warehouse)` | 30 cm 压力层三层货架 + 内置 8 基础/复合刚体。 主要依赖：tasks/rack_dev_scenarios.py、launch/experiments/exp04_rack_dev/{grade,preview,run}_*.py |
| `exp03c_shelf35` | 推荐 `exp04_rack35_mixed` | 历史归档（保留兼容） | legacy_shelf_single (底板 50 cm / 净高 35 cm) | `builtin` | `UnifiedShelfSceneCfg (rack_style=single_tier_legacy)` | [历史 M2C/M2D] 单层一体化 35 cm 货架（含 S1–S7、封存 H1–H4 与正式冻结 B5）。 主要依赖：tasks/shelf_scenarios.py、launch/experiments/exp03c_*、exp03d_* |
| `exp03c_shelf30` | 推荐 `build_constrained_shelf_scene_cfg(clearance_m=0.30, asset_pack="mixed")` | 历史归档（保留兼容） | legacy_shelf_single (底板 50 cm / 净高 30 cm) | `builtin` | `UnifiedShelfSceneCfg (rack_style=single_tier_legacy)` | [历史 M2C/M2D] 单层一体化 30 cm 压力货架（含 S3b/H4）。 主要依赖：tasks/shelf_scenarios.py、launch/experiments/exp03c_*、exp03d_* |
| `exp03c_shelf35_open` | 推荐 `build_constrained_shelf_scene_cfg(include_side_walls=False)` | 历史归档（保留兼容） | legacy_shelf_single (底板 50 cm / 净高 35 cm) | `builtin` | `UnifiedShelfSceneCfg (rack_style=single_tier_legacy, no side walls)` | [历史 M2C] 无侧壁消融单层货架预设。 主要依赖：scene_cfg.py 注册保留 |
| `exp03a_table50` | 推荐 `exp04_table50_mixed` | 历史归档（保留兼容） | legacy_table50 (底板 50 cm) | `legacy_4` | `MultiObjectTableSceneCfg (scene/legacy/multi_object_scene.py)` | [历史 M2A/M2B] 50 cm 早期四物体木桌。 主要依赖：launch/experiments/exp03a_multiangle_grasp/*、exp03b_observed_grasp_candidates/* |
| `exp03a5_shelf25..45`（5 项） | 推荐 `exp04_rack35_mixed` | 历史归档（保留兼容） | legacy_table50 (底板 50 cm / 净高 25–45 cm) | `legacy_4` | `MultiObjectTableSceneCfg (scene/legacy/multi_object_scene.py)` | [历史 M2A.5/M2B] 50 cm 木桌加 25/30/35/40/45 cm 悬空顶板可达性扫描预设。 主要依赖：launch/experiments/exp03a5_shelf_reachability/*、exp03b_observed_grasp_candidates/* |
| `experiment1_table50` | 推荐 `exp04_table50_mixed` | 历史归档（保留兼容） | legacy_table50 (底板 50 cm) | `single_cube` | `TabletopSceneCfg (scene/legacy/presets.py)` | [历史 M1/RL-1] 早期 50 cm 宽木桌单红方块 + 蓝遮挡块。 主要依赖：tasks/active_view/config.py、launch/experiments/{active_view_preview,train_active_view_ppo}.py、tests/legacy/test_experiment1_scene.py、tests/foundation/test_dynamic_occluder.py |
| `tabletop40` | 推荐 `exp04_table50_mixed` | 历史归档（保留兼容） | legacy_table40 (底板 40 cm) | `single_cube` | `TabletopSceneCfg (scene/legacy/presets.py)` | [历史 M0/平台基线] 早期 40 cm 单方块木桌。 主要依赖：launch/missions/01..02_*.py、tools/diagnostics/check_* |
| `occlusion40` | 推荐 `exp04_table50_mixed` | 历史归档（保留兼容） | legacy_table40 (底板 40 cm) | `single_cube` | `TabletopSceneCfg (scene/legacy/presets.py)` | [历史 M0/安全基线] 40 cm 木桌 + 蓝遮挡块（Safety-1/2A 基础测试保留依赖）。 主要依赖：tests/foundation/test_contact_{safety,policy}.py、launch/missions/03_occlusion_scene.py |
| `tabletop40_wide` / `occlusion40_wide` | 推荐 `exp04_table50_mixed` | 历史归档（保留兼容） | legacy_table40 (底板 40 cm, 宽 1.60 m) | `single_cube` | `TabletopSceneCfg (scene/legacy/presets.py)` | [历史 M0] 宽桌与遮挡前身预设。 主要依赖：tests/legacy/test_experiment1_scene.py、tests/foundation/test_dynamic_occluder.py、tools/diagnostics/check_{training_scene,arm_cartesian_teleop}.py |

---

## 五、历史代码、演示与测试体系归档清单（A–E 分类）

| 目录 / 范围 | 分类 | 归档动作与路径映射 | 说明 |
|---|---|---|---|
| `mobile_manipulator/scene/{formal_scenes,unified_shelf_scene,object_specs,scene_cfg,inputs,collision_audit,collision_geometry,usd_collision_validator}.py` | **A / C** | 保留正式主目录 | 当前正式物理场景与独立 OBB 碰撞审计核心 |
| `mobile_manipulator/scene/{planar_support,base_table_safety,runtime_base_safety,contact_observation,contact_policy,gpu_contact_reports,wheel_visuals,gripper_visuals}.py` | **B** | 保留原位 | 冻结仿真运行时与安全/接触基线模块 |
| `mobile_manipulator/scene/{tabletop_scene,multi_object_scene}.py` | **D** | 物理迁入 `scene/legacy/{tabletop_scene,multi_object_scene}.py` + `scene/legacy/presets.py`；原路径留规范桩 | `sim/runtime.py` 保持零字节修改，旧测试与诊断工具全兼容 |
| `mobile_manipulator/tasks/{grasp_executor_6dof,shelf_scenarios,rack_dev_scenarios,randomized_shelf_scenarios,mobile_active_actions,mobile_baselines,graspability,safety,decision_catalog}.py` + `tasks/data/*.json` | **A / B** | 保留主目录，4 份 JSON 移入 `tasks/data/` 并保留符号链接 | 冻结 6-DoF 执行器、正式 B5、S1–S7/H1–H4/开发集与随机集 |
| `mobile_manipulator/tasks/{ground_truth_grasp,ground_truth_grasp_rgbd,occlusion_scene,visual_grasp}.py` | **D** | 物理迁入 `tasks/legacy/*.py`；原路径留规范桩 | M0 真值抓取、遮挡演示与早期视觉抓取辅助 |
| `mobile_manipulator/tasks/active_view/` | **D** | 逻辑归档（保留原物理路径） | 早期 RL-2 Active-View/PPO 原型，暂缓训练，保留以防破坏 `envs/active_view_env.py` |
| `launch/missions/{01..03}_*.py` | **D** | 逻辑归档并更新 `launch/missions/README.md`（保留原物理路径） | `tests/foundation/test_launch_device.py` 直接读取 `launch/missions/01..02_*.py` |
| `launch/experiments/exp02_* .. exp10_*` | **A / D（历史科研记录）** | 原路径原内容完整保留 | 按实验编号独立归档的科研实验与 15 份历史 SHA256 校验源 |
| `launch/experiments/{active_view_preview,active_view_rgbd,train_active_view_ppo}.py` | **D** | 逻辑归档（保留原物理路径） | 早期 Active-View/PPO 演示与训练入口 |
| `tests/perception/` (`test_sensor_degradation_pipeline.py`, `test_unified_local_env_and_candidate_store.py`) | **A / C** | 由 `tests/` 根目录归入 `tests/perception/`（补齐 `TestCase` 包装防漏测） | 日常离线核心感知与局部环境回归（5 项） |
| `tests/grasping/` (`test_grasp_interface_and_offcenter.py`, `test_collision_audit_and_replay.py`, `test_ycb_and_compound_geom.py`) | **A / C** | 由 `tests/` 根目录归入 `tests/grasping/` | 日常离线抓取、碰撞审计与 v2 评测回归（10 项） |
| `tests/scenes/` (`test_exp04_runner_and_scenarios.py`, `test_randomized_shelf_scenarios.py`, `test_m2d5_fixes.py`, 新增 `test_scene_presets_and_equivalence.py`) | **A** | 由 `tests/` 根目录归入 `tests/scenes/` + 新增场景等价单测 | 22 场景预设、正式主入口与基准任务等价回归（14 项） |
| `tests/integration/` (`test_modular_registry_and_switching.py`) | **A** | 由 `tests/` 根目录归入 `tests/integration/` | 12 类目录、YAML 配置切换与隔离回归（10 项） |
| `tests/foundation/` (`test_contact_safety.py`, `test_launch_device.py`, `test_sim_runtime_commands.py`, `test_contact_policy.py`, `test_configuration.py`, `test_dynamic_occluder.py`, `test_parallel_gripper.py`, `test_wheel_visuals.py`) | **B** | 由 `tests/` 根目录归入 `tests/foundation/` | 底层安全/设备/命令/硬件静态契约测试（其中前 3 项共 39 测在基础 Python 全过） |
| `tests/legacy/` (`test_experiment1_scene.py`, `test_active_view_rgbd.py`) | **D** | 由 `tests/` 根目录归入 `tests/legacy/` | 历史 Experiment-1 场景与 RL-2 RGB-D 测试（9 项全过） |
| `tests/{test_arm_position_control,test_planar_base_control,test_gripper_position_control,run_beta2_regression,summarize_beta1,summarize_beta2,summarize_beta3,check_base_command_limits,check_static_stability,demo_gui_smoke}.py` + `tests/{support,data}/` | **B** | 保留 `tests/` 原物理路径（逻辑归类为冻结平台验收，见 `tests/README.md`） | 存在 Beta1/2/3 内部路径 SHA256 自检及 `launch/mobile_manipulator_gui.py` / `tools/` 直接导入 |
| `tools/model/*` | **B / C** | 保留原位（逻辑归类 B/C） | 冻结机器人 URDF/USD 资产校验、质量审计与平行夹爪构造工具 |
| `tools/analysis/*` & `tools/diagnostics/*` | **B / D** | 保留原位（逻辑归类 B/D；无 E 类删除项） | Beta1/2/3 诊断分析、安全/碰撞/相机检查及历史 M0/M1 场景与 PPO 冒烟检查 |

---

## 六、新增一个算法实现的操作示例（以新增抓取生成器 `my_custom_grasp` 为例）

若后续课题需要新增第 10 个抓取位姿生成器（例如一个面向货架侧抓的新点云网络或启发式采样器），只需 4 步且**无需改动任何规划器、碰撞审计或旧实验脚本**：

1. **新增实现文件** `mobile_manipulator/grasping/generators/my_custom.py`：
   - 实现 `GraspGeneratorProtocol` 的最小契约：
     ```python
     class MyCustomGraspGenerator:
         name = 'my_custom_grasp'
         def __init__(self, *, weights_path: str | None = None, **kwargs):
             ...
         def generate(self, obs: GraspObservationInput) -> list[GraspCandidateProposal]:
             # 严禁读取 offline_gt 或场景动态真值！
             # 返回标准 GraspCandidateProposal 列表，明确填写 gripper_convention（如 'platform_xarm_parallel'）
             return proposals
     ```
2. **注册到统一工厂与目录** `mobile_manipulator/grasping/generators/__init__.py`：
   - 在 `create_grasp_generator(method_id, **kwargs)` 中新增 `if mid == 'my_custom_grasp':` 分支；若依赖可选包/CUDA/权重，使用 `_require_module(...)` 并在缺失时显式抛出 `ModuleDependencyError`（严禁静默回退）；
   - 在 `GRASP_GENERATION_CATEGORY.options` 中追加对应的 `ModuleOption(...)`（填写 `option_id`、`availability='configurable'`、`verification_status`、`online_safe=True`、环境与权重依赖）。
3. **直接通过现有短 YAML 配置切换运行**（零修改 CLI 代码）：
   ```bash
   python3 -B -m mobile_manipulator.modules run \
     --config launch/experiments/exp11_module_check/configs/grasp_offcenter.yaml \
     --set grasp_generation.method=my_custom_grasp
   ```
4. **补充离线配对测试**：
   - 在 `tests/integration/test_modular_registry_and_switching.py` 中补充新 ID 的目录查询测试、缺依赖报错测试与 `obs_replay_v1` 小样本输出结构测试；
   - 运行日常离线测试集确认全通过，并在对应报告中写明是否已在真实 Isaac Sim PhysX 上完成物理验证。

---

## 七、已实现、仅索引与未验证能力清单

- **已实现且可配置切换并在离线配对验证中通过**：
  - 分割器：`oracle_controlled`、`degraded_controlled`、`replay_precomputed_masks`（基础环境）；`semantic_lite_unet`（`env_curobo`）。
  - 抓取位姿生成器：`centered_analytical`、`offcenter_analytical`、`offcenter_pos_only`、`cached_proposals_readonly`（基础环境）；`vgn_pretrained`（`env_curobo`）；`edgegrasp_std`（`env_edgegrasp`）；`graspgenx_diff`（`env_graspgenx`）。
  - 可达性先验：`none`、`comfort_rm4d`（基础环境）。
  - 独立 IK 求解器：`dls_constrained_ik`（基础环境）；`curobo_batch_ik`（`env_curobo`，含 `verify_only` 原 `q` 核验）。
  - 完整抓取规划器：`self_grasp_planner_6d`（基础环境）；`curobo_grasp_planner`（`env_curobo`，强制保留独立 15 轴 OBB 审计与内部 IK 绑定检查）。
  - 场景体系：两大正式主场景（`open_table_50` / `exp04_table50_mixed` 与 `constrained_shelf_35` / `exp04_rack35_mixed`）、`empty` 及全部 22 个预设离线等价验证；
  - 实机只读回放与可视化：`real_rgbd_replay`（`perception/real_replay.py`）与 `real_pointcloud_viewer_html`（`viz/real_pointcloud_viewer.py`）已在基础环境离线验证 2 组旧 demo 50 帧实拍、显式合成 `nuc_static_v1`（仅相机 / 含停稳反馈）及 8 类损坏反例，并保留 `camera_color_optical_frame` 与下游能力门控。
- **已实现但本轮仅做接口/历史状态核对（未重复跑全量推理或未启动 Isaac Sim）**：
  - `vn_edgegrasp`、`graspgenx_moe`、`graspgenx_moe_dense_side`（共享已实测适配器与工厂，历史第三批已实测）；
  - `frozen_sim_runtime`、`grasp_executor_6dof_frozen`、`wrist_rgbd_camera_sim`、`mobile_baselines_b1_b5`（本轮未启动 Isaac Sim，`sim/runtime.py` SHA256 与 3 个执行函数 AST 哈希已验证零变化）。
- **仅做历史实验索引（公共包不反向导入 `launch/`）**：
  - `batch5_hybrid_c_to_std`、`batch7_analytical_reach_filter`、`batch7_static_tool_obb_filter`、`curobo_known_qpre_cspace`、`batch7_feedforward_suspended`、`stage1_legacy_dls_ik`。
- **预留插槽 / 尚未实现 / 未验证**：
  - `real_nuc_static_capture`（NUC 实机只读采集器，`standalone_only`，仅在本地通过 `real_io.check_offline` 合成消息离线自检 3/3，**尚未在实车 NUC 与真机驱动上测试**；实机世界系多视角融合、真机抓姿生成、真机规划与网络执行服务均未开展）；
  - `instance_slot`（需外部传入 `predict_fn`，默认抛 `NotImplementedError`）；
  - `base_stance_optimization_reserved`（反向构型采样与底盘站位优化，暂不开展）；
  - `active_view_rl_env`（早期接口，高层 RL 训练暂缓）。
