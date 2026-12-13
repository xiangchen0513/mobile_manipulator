# 固定部分遮挡场景（C3）

2026-09-30：**C3 = PASS**。独立加载、明显部分遮挡、真实 finger mesh corridor 阻挡、两次 reset，以及原 tabletop40 / Camera 回归均通过。没有进入 C4。

## 场景定义与基线

`occlusion40` 在同一 `TabletopScene` builder 中复用 `tabletop40` 的 40 cm table、四腿、5 cm dynamic cube、初始 target pose、质量和接触材质，只增加一个固定 cuboid。`tabletop40` 的 `occluder=None`，原行为不变。Robot、Scene、Task 的职责继续分离；没有创建环境管理器、资产 registry 或 randomization framework。

| 对象 | 尺寸 x/y/z（m） | 初始 world position（m） | 状态 |
| --- | --- | --- | --- |
| Table top | `0.60/0.80/0.04` | `(1.20,0,0.38)` | static，顶面 z=0.40 m |
| Target | `0.05/0.05/0.05` | `(1.00,0,0.427)` | dynamic，0.10 kg；重力稳定到 z≈0.425 m |
| Occluder | `0.045/0.08/0.12` | `(0.95,0.04,0.46)` | static collider，无 RigidBodyAPI，不可推动 |

Occluder path=`/World/Scene/Occluder`，identity quaternion wxyz=`(1,0,0,0)`。其 world AABB 为 `[0.9275,0,0.40]` 至 `[0.9725,0.08,0.52] m`，底部与桌面接触而无穿透。与初始 target 在 x 方向有 2.5 mm 几何间隙；初始 robot runtime bounds 前沿 x≈0.32017 m，与 occluder 分离约0.60733 m。

Occluder 使用简单蓝色 `UsdPreviewSurface`，diffuse=`(0.08,0.25,0.65)`，roughness=`0.5`、metallic=`0`，正常 collision，复用 scene 的 friction=`0.5/0.5`、restitution=`0`。Table、target、ground 原 visual/physics material、robot/gripper physics 均未修改。

沿用 [C2.5 visual baseline](../design/VISUAL_ENVIRONMENT.md)：固定 `/World/Light`、RTX Real-Time/`performance`/DLSS Performance、clean RGB/Depth，无噪声或随机化。相机继续为 `real_intrinsics`、原正式 mount、推荐 observation pose `[-4,-94,-2.6,-0.5,34,-2.3]°`，没有改相机参数或观察姿态。

## Partial occlusion 的最小检查

固定 box geometry 和 simulator runtime target/occluder/camera pose 作为真值。对 active K 下的像素射线，分别求 target oriented box 和 occluder box 的入射 Z：

- 射线命中 target，且 occluder 更近：该 target 射线被 occluder 挡住。
- 射线命中 target，且 occluder 未先命中：该 target 射线应仍可见。
- 再与实际 RGB 和 `distance_to_image_plane` raw Depth 交叉核对。已知区域内部仍有红色 target、被挡区域为蓝色 obstacle，Depth 对应各自先命中的表面。

颜色检查只核对已知真值区域的输出，不负责从图像检测或定位物体。为减少 raster sampling 与轮廓像素约定差异，RGB/Depth 比较使用内部一像素 erosion，Depth tolerance 为8 mm。这是 C3 场景 sanity gate，不代表真实 D435/D435i 精度。

本例的 provisional gate：被挡射线占目标投影的20–80%，仍可见至少200像素；内部至少100个红色 target 像素和100个蓝色 obstacle 像素；两类内部区域各至少80% Depth 与真值一致。这只用于排除几像素轻遮挡和 full occlusion，不定义通用 visibility score、论文 metric、RL reward 或 graspability metric。

自动诊断 [report.json](../../generated/evidence/occlusion_scene/20260930_143016_821861/report.json) 的结果：

| 采集 | Target 投影射线 | 被挡 | 可见 | 被挡比例 |
| --- | --- | --- | --- | --- |
| Initial | 2271 | 1213 | 1058 | 53.41% |
| Reset 1 | 2264 | 1203 | 1061 | 53.14% |
| Reset 2 | 2264 | 1203 | 1061 | 53.14% |

Initial 内部区域有780个红色 target 像素、1067个蓝色 obstacle 像素；visible 内部919/919、occluded 内部1067/1067的 Depth 均符合对应表面。RGB 中 occluder 挡住 cube 左侧，右侧红色部分清楚可辨，table 正常；wrist/gripper 不是主要遮挡来源。见 [RGB](../../generated/evidence/occlusion_scene/20260930_143016_821861/rgb_initial.png)、[Depth preview](../../generated/evidence/occlusion_scene/20260930_143016_821861/depth_initial.png) 和 [raw Depth](../../generated/evidence/occlusion_scene/20260930_143016_821861/depth_initial.npy)。

Initial runtime target pose≈`(1.00,0,0.425000012) m`、identity orientation；camera position≈`(0.275463,0.019833,0.607368) m`。完整 optical orientation、T_world_camera、active K、arm q 和 base pose 均保存在 report。active K 仍为 fx=fy≈610.506531、主点 `(320,240)`。Depth 仍为米制 Z-depth，范围≈`0.131176–6.356083 m`。

## 原 C2 direct grasp corridor

结果：**BLOCKED**。

复用已通过 C2 的 [trial_1.json](../../generated/evidence/ground_truth_grasp/20260930_012306_757699/trial_1.json) 中 recorded open-finger pregrasp pose、原 finger height adjustment、8 cm approach direction 和 closed-finger manipulation pose。读取当前正式 robot USD 的真实 finger collision mesh 顶点及三角面内部点，离线重建 target 处的 finger sweep；只对真值数组做变换，不把这些 pose 写入 PhysX，也不让机械臂撞击障碍物。

右 finger 的 C2 corridor AABB≈`[0.969650,0.026147,0.415487]` 至 `[1.005302,0.074041,0.567577] m`。更强的具体证据是：open-finger approach 起点处的真实 mesh 表面点≈`(0.972212,0.044058,0.505044) m` 位于 occluder AABB 内部。因此原 approach/manipulation corridor 确实与新增实体障碍重叠；这不依赖把整个 AABB 填满或 fake collision。

**适用边界：**原 C2 成功记录曾把 base 从 x≈0.0026 m staging 到 x≈0.44785 m。C3 保持相机观察的 spawn base，只发零 base command，没有重放 staging、做 base reposition、求新 IK 或执行 grasp。该 BLOCKED 结论验证的是同一 target 处原 C2 top-down finger corridor 的实体障碍干扰；不声称原点附近的 base 已能直接 IK 到该 grasp。本轮 observation 中 base 有约5.6 mm的既有物理漂移，不是主动 reposition。后续 C4 处理行动与视点问题。

## Reset、入口与依赖

`Demo.reset()` 继续恢复 robot/home/open gripper，并把 dynamic target 恢复 `(1,0,0.427) m`、identity orientation 和零速度，然后自然 settling 到桌面。Static occluder 保持同一 configured pose；不通过每帧同步、关闭重力或固定 target 维持结果。自动诊断完成两次 reset，部分遮挡重复通过，Camera 复用同一 sensor，epoch 正常更新。

用户入口：

```bash
conda activate env_isaaclab
python launch/missions/03_occlusion_scene.py
```

它自动加载 `occlusion40`、推荐相机/观察姿态和现有 camera preview；采集结果后保持窗口供观察，无自动解决策略。关闭窗口或 Ctrl+C 后确认进程完全退出，再运行下一个例程。开发诊断为 `tools/diagnostics/check_occlusion_scene.py`，不写入 COMMAND.md。

本地几何诊断依赖上述已通过的 C2 reference evidence 和正式 robot USD；缺失或未通过时停止检查，不伪造 reference。生成输出统一在 `generated/evidence/occlusion_scene/<run_id>/`，包括 RGB、raw Depth、preview、truth masks 和 report。本轮首次入口运行遗漏 `--enable_cameras`，在 Camera 初始化时退出，没有形成验收证据；两个新入口已补齐与现有 Camera mission 一致的 flag。

独立用户 mission 的再次加载也通过，结果见 [mission report](../../generated/evidence/occlusion_scene/20260930_143423_018743/report.json)。两次独立启动的 config、active K 与 occluder pose 完全一致。每次启动前检查宿主进程，结束后确认实际进程退出，未重叠运行 Isaac Sim。

原 C1 `tabletop40 + sim_default` Camera 回归 [camera_metadata.json](../../generated/c1_camera/20260930_143840_180810/camera_metadata.json) PASS：36个 fresh-frame checks、2685 steps，RGB/Depth、K、arm/base 随动、gripper、keyboard/socket reset 正常。Camera intrinsics、mount、observation pose 配置、Foundation control、C2 grasp 和 planar support 源码均未修改。`tabletop40` 所有旧配置字段及派生坐标也与 HEAD 逐字段一致。

原 C0 tabletop40 scene 回归 [analysis.json](../../generated/c0_scene/20260930_144150_241264/analysis.json) PASS：静态桌与 dynamic cube、初始几何、落桌稳定、真实 target–table 接触、base/arm/gripper 共存、keyboard/socket reset 均正常，无 robot–table 接触。旧 C0/C1 回归只运行于独立 tabletop40，不用于搜索 occlusion40 的 base pose。

## 尚未实现

Base reposition、viewpoint search、grasp recovery、RL、reward、metrics framework、detector、point cloud、dynamic occluder、pushing、randomization/noise、cuRobo、MoveIt 均未实现。C3 完成后停止，不进入 C4。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](../version_log/V1_0_RELEASE.md)。
