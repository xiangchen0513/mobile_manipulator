# 腕部相机基础设施——C1

真实腕部相机暂称 **Intel RealSense D435/D435i（实物型号待确认，当前仅使用 RGB-D 功能）**。资产中的 D435i frame/mesh 名称不证明实物型号；若实物为 D435i，其 IMU 当前 UNUSED / DEFERRED。Sim Camera、K/profile 和外参不因此修改。

## 1. 模型审计与层次

接入前分类：**CAMERA_FRAME_PRESENT_NO_SENSOR**。正式 USD 没有 `UsdGeom.Camera`；已有 D435i visual/collision mesh 和固定坐标帧。没有修改正式 URDF/Xacro/USD。

实际 source：`description/car_with_xarm.urdf.xacro` 启用 `add_realsense_d435i=true`、`add_d435i_links=true`；展开结果为 `generated/mobile_manipulator_v02_isaac.urdf`。D435/D435i 支架 visual/collision `d435_with_cam_stand.stl` 属于 `xarm_link_eef`，不是独立 camera rigid body。

```text
xarm_link6（Articulation rigid body）
└── xarm_link_eef（fixed，identity）
    ├── xarm_xarm_gripper_base_link（fixed，identity）
    └── xarm_camera_link（fixed）
        ├── xarm_camera_color_frame → xarm_camera_color_optical_frame → WristCamera
        ├── xarm_camera_depth_frame → xarm_camera_depth_optical_frame
        ├── xarm_camera_left_ir_frame → xarm_camera_left_ir_optical_frame
        └── xarm_camera_right_ir_frame → xarm_camera_right_ir_optical_frame
```

| Parent → child | xyz（m） | rpy（rad） |
| --- | --- | --- |
| link6 → link_eef | (0,0,0) | (0,0,0) |
| link_eef → camera_link | (0.06746,−0.0175,0.0237) | (π,−π/2,0) |
| camera_link → color_frame | (0,0.015,0) | (0,0,0) |
| camera_link → depth_frame / left_ir_frame | (0,0,0) | (0,0,0) |
| camera_link → right_ir_frame | (0,−0.050,0) | (0,0,0) |
| 各 frame → 对应 optical_frame | (0,0,0) | (−π/2,0,−π/2) |

这些 fixed links 在 merge-fixed USD 中保留为 link6 下的 Xform，不增加 DOF、质量或独立 rigid body。它们随同一 robot Articulation 的 link6 运动；gripper 是并列分支，不是 sensor parent。

Runtime sensor prim：

```text
/World/Robot/xarm_link6/xarm_link_eef/xarm_camera_link/xarm_camera_color_frame/xarm_camera_color_optical_frame/WristCamera
```

Camera 属于 robot sensor，实现在 [sensors/wrist_camera.py](../../mobile_manipulator/sensors/wrist_camera.py)，不依赖 tabletop builder 或 task。Scene 只提供观察对象；empty 也可开启 camera。

## 2. 配置与输出

Camera 仿真参数唯一配置入口是 [camera_cfg.py](../../mobile_manipulator/config/camera_cfg.py)，传感器创建由 [wrist_camera.py](../../mobile_manipulator/sensors/wrist_camera.py) 读取它。图像尺寸、更新周期、裁剪范围、pinhole 光学参数、sensor offset / convention、Depth 类型和 clipping behavior 不在 mission 或 diagnostic 中另设默认值。以下数值均为 **PROVISIONAL SIM CONFIG，NOT REAL D435/D435i CALIBRATION**：

| 参数 | C1 default |
| --- | --- |
| Resolution | 640×480 |
| Update period | 1/30 s（simulation time；不是 common policy frequency） |
| Clipping range | 0.02–10 m |
| Pinhole focal length / horizontal aperture | 24 / 36（同一 USD optics 单位，比例决定 FOV） |
| 可选 calibrated K | `intrinsics_override=None`；当前默认由仿真 optics 生成 |
| Offset 相对已有 color optical frame | position=(0,0,0)，quaternion wxyz=(1,0,0,0)，convention=ros |
| RGB | `rgb`，uint8，H×W×3，RGB channel order |
| Depth | `distance_to_image_plane`，float32，H×W×1（保存 NPY 时去掉末尾单通道） |
| Depth clipping behavior | `none`，保留 no-hit / far 的 +Inf |

项目对外定义 **metric Z-depth（m）**：沿 optical +z 的距离。`distance_to_camera` 是到 optical center 的 Euclidean range，本项目未启用。单个 pinhole 同时生成 RGB 与 depth，两者共用 optical origin、K、分辨率；这是理想共点 RGB-D，不是模拟 D435/D435i 双目 baseline、立体匹配或真实 depth-to-color alignment pipeline。

有效深度规则：`isfinite(depth) & (depth > 0) & (depth <= far_clip)`。不要求整个图 finite，也不将 Inf 转为伪造有效距离。NaN/−Inf 属于异常。近裁剪由 renderer 的 clipping range 处理。

运行场景的 `metersPerUnit=1`，并通过已知场景点的 optical Z 与 depth surface sample 核对米制。源 asset 单独打开的 metadata 为0.01，但当前 reference composition 不自动缩放；沿用已验证 GUI 的 SI 世界，不修改资产单位或 physics。

## 3. 坐标系与 pose

**Sim optical convention 已明确：x right、y down、z forward。** USD Camera native/OpenGL 则是 x right、y up、−z forward。固定转换为绕 x 旋转 π，即 `diag(1,−1,−1)`；由官方 `CameraCfg.OffsetCfg(convention='ros')` 转换为 native spawn orientation。

`CameraData.quat_w_ros` 表示 optical frame 在 world 中的 orientation（wxyz）。不要把 `quat_w_world` 当作 optical quaternion；后者是 Isaac 的 +x forward/+z up camera convention。所有文档/JSON 的齐次矩阵采用列向量：`p_world = T_world_camera @ p_camera`。

固定安装关系是 `T_mount_camera`，这里 mount 用 `xarm_link6`；由现有 USD fixed frame chain 与 config optical offset 合成。Sensor 相对直接 parent optical frame 的默认 optical transform 为 identity。固定安装外参继续从正式模型 frame chain 读取，不在 Camera config 中复制一套数值。`T_world_camera`、`T_base_camera` 和当前运行 pose 都是 runtime readback，不是配置常量。

`T_world_camera` 随 arm/base 改变；`T_base_camera = inverse(T_world_base) @ T_world_camera` 随 arm 改变，不是固定安装外参。Diagnostic 的 base reference 是当前 robot root `base_footprint`，不是 xArm base frame。

## 4. 本地 API 与更新生命周期

依据本地 Isaac Lab 2.1.1 / Isaac Sim 4.5：

- `IsaacLab/scripts/tutorials/04_sensors/run_usd_camera.py`：Camera/CameraCfg、sim.step 后 camera.update。
- `source/isaaclab/isaaclab/sensors/camera/camera_cfg.py`：offset conventions、`update_latest_camera_pose`、depth clipping。
- 同目录 `camera.py`：Z-depth/range 定义、Camera native orientation 转换、`_update_intrinsic_matrices()`、`_update_poses()`。
- `isaacsim.core.prims/…/xform_prim.py::get_world_poses()` 调 `isaacsim.core.utils.xforms::get_world_pose()`；后者读取 Fabric transform 并沿 parent chain 合成，不是只读静态 USD world bbox。

GUI opt-in `--enable_cameras`。AppLauncher 会消费 Namespace 中该字段，因此在 launcher 构造前保存开关。关闭该开关时不创建 sensor，保持 C0 workflow。

正常顺序：写控制目标 → write_data_to_sim → sim.step(render=True) → robot.update(dt) → scene.update(dt) → camera.update(dt) → camera.data。Camera buffer 按30 Hz lazily刷新；两帧之间读取的是缓存。`update_latest_camera_pose=True` 保证图像更新时也更新pose。

`SimulationContext.reset()` 官方实现先额外 render 两次 warm up Replicator；诊断再执行360个physics/render steps等待初始化和机器人settling后检查多帧，未将创建瞬间空帧判为失败。

WristCamera 记录 simulation elapsed time、sample_time_s、frame与reset epoch，不定义真实相机时钟/同步协议。独立随动核对必须使用**同一camera acquisition step**的PhysX mount/base/target pose，不能把30 Hz缓存camera pose与后续120 Hz状态直接相减。

Reset 复用同一个 Camera/render product，清理sensor缓存与frame epoch；不重新创建sensor。Keyboard R和socket reset仍通过同一个Demo.reset。

## 5. 相机内参

当前官方 API `_update_intrinsic_matrices()` 假定 square pixels：

```text
fx = width × focal_length / horizontal_aperture
fy = fx
cx = width / 2
cy = height / 2
K = [[fx,0,cx],[0,fy,cy],[0,0,1]]
```

当前配置预期 fx=fy≈426.6667，cx=320，cy=240；mission 和 diagnostic 输出以 active `CameraData.intrinsic_matrices` readback 为准，而不是把预期值冒充读回值。`real_intrinsics` 与 `real_extrinsics_candidate` profile 会通过本机 `PinholeCameraCfg.from_intrinsic_matrix()` 请求用户标定 K；当前 Omniverse 路径只精确支持方形像素、居中主点，对非等焦距或偏心主点会近似。畸变参数会保留在配置与 evidence 中，但 pinhole renderer 不模拟它们。

## 6. 验证与文件

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python tools/diagnostics/check_wrist_camera.py
python tools/diagnostics/check_wrist_camera.py --scene empty
python launch/missions/02_ground_truth_grasp_rgbd.py --camera-preview
python launch/mobile_manipulator_gui.py --scene tabletop40 --enable_cameras
python tools/diagnostics/check_tabletop_scene.py --enable_cameras
```

`02_ground_truth_grasp_rgbd.py` 是带 wrist RGB-D 的真值抓取 mission，默认 `real_intrinsics`。先进入对应推荐观察姿态并保存 before-grasp 图像，保持抬高的相机以 0.4 m/s 巡航向桌前前进，接近 guard 边界时切回 0.08 m/s 到位。桌前额外保存 observation 图像后直接进入共享 C2 的 pregrasp，不回 home、不 reset 底盘。共享 `ground_truth_grasp.run(trials=1)` 接收已验证的 top-down 目标朝向，IK 从当前 observation 关节状态求解；完成后保存 after-grasp 图像并保持 GUI。Camera preview 复用同一 wrist sensor 与现有 ViewportWindow，整个任务持续随动；抓取末端视角中 cube 受 gripper 遮挡不等于 Camera FAIL。

新输出位于 `generated/evidence/ground_truth_grasp_rgbd/<run_id>/`：两组 RGB PNG、raw float32 米制 depth NPY、display-only depth preview、`camera_info.json` 和原共享任务 report 格式的 `grasp_result.json`。Camera 信息来自 active K/pose readback；逐新帧检查 RGB/Depth 与同 acquisition step 的 PhysX mount 相对关系，不固定世界视角。`wrist_camera_demo.py` 提供共享 capture、fresh-frame wait 和观察运动 helper；原纯 Camera 流程只保留为内部诊断辅助。历史 `generated/evidence/wrist_camera_rgbd/` 不移动、不改名。C1 自动 regression 继续使用 `sim_default`，输出至 `generated/c1_camera/`。

当前 02 验证：[camera_info.json](../../generated/evidence/ground_truth_grasp_rgbd/20260930_170813_283275/camera_info.json) 为 PASS，436 个新帧通过；最大相对 mount 平移误差≈7.07×10⁻⁸ m、旋转误差≈2.61×10⁻⁵°。桌前仍保持 observation，table/cube 可见；after 为随 wrist 抬升后的近距离画面，cube 不要求完整在视野内。原 `sim_default` regression [camera_metadata.json](../../generated/c1_camera/20260930_164012_862298/camera_metadata.json) PASS，36 次新帧及原 arm/base/reset 检查通过；intrinsics、mount、update period 与 sensor 输出接口均未修改。

Diagnostic 自动启用 camera，沿用 GUI workflow；当前 launcher 明确不支持 headless。若未来新增 headless launcher，也必须使用 `--enable_cameras`，本轮不宣称已验证 headless。

Home optical axis近似朝下，相机与桌面高度接近；保留home不变。Tabletop主验证用显式关节观察姿态（home基础上joint5=40°，复用`ARM_CONTROL_CFG.development_motion_speed_rad_s`，当前45°/s），随后joint1增加5°，再用键盘向前移动base。可用`check_wrist_camera.py --arm-speed-deg 30`显式覆盖；始终等待command HOLD和原settling时段，camera验收不变。它不是IK、grasp姿态或自动任务规划。

每次输出至 `generated/c1_camera/<timestamp>/`：`rgb_home/initial/arm_moved/base_moved/reset_*.png`、对应 raw metric `depth_*.npy`、valid mask NPY、display-only depth PNG、`camera_metadata.json`、`frame_timestamps.npy`。`initial` 指初始**观察姿态**，home另存；depth PNG不是唯一证据。

验证shape/dtype、非空图、多帧、K、finite pose、独立PhysX mount相对误差、arm/base后的RGB/depth变化、两种reset与原sensor继续输出。已知target中心仅用于单点projection/depth单位sanity（检查surface Z与center Z的合理差异），不创建annotation overlay、检测器、segmentation或visibility metric。安装误差门限为20µm/0.01°，reset pose对home门限1cm/1°，均为工程检查，不是真实D435/D435i精度声明。

## 7. tabletop40 验证记录（2026-09-29）

最终主记录：[camera_metadata.json](../../generated/c1_camera/20260929_214424_882828/camera_metadata.json)，3739 physics steps、36个独立新帧检查。RGB为480×640×3 uint8，depth为480×640 float32；桌面和红色target清晰可辨，[RGB样例](../../generated/c1_camera/20260929_214424_882828/rgb_initial.png)与[raw Z-depth](../../generated/c1_camera/20260929_214424_882828/depth_initial.npy)同时保存。

Active K：`[[426.666656,0,320],[0,426.666656,240],[0,0,1]]`。观察姿态有限depth范围约0.0961–8.8155 m；target参考点测得surface Z=0.65859 m，对应center Z=0.68178 m，差异符合5 cm物体表面与中心的区别。

固定 `T_link6_camera` 约为平移 `(0.06746,−0.03250,0.02370)` m、旋转 `Rz(π/2)`（optical convention）。初始home读回：

```text
T_world_camera_home =
[[-0.0308044, -0.9994381, -0.0132106, 0.2404992],
 [-0.9994945,  0.0309048, -0.0074643, 0.0207660],
 [ 0.0078683,  0.0129740, -0.9998849, 0.4154765],
 [ 0,          0,          0,         1        ]]
```

以下保留原10°/s C1验收记录。

| Check | 结果 |
| --- | --- |
| Wrist A→B | pose delta=0.018393 m / 4.68538°；RGB mean abs delta=18.4649；depth mean abs delta=0.088417 m |
| Base movement | camera平移0.052082 m；RGB delta=16.3874；depth delta=0.049680 m |
| Base movement保持arm相对姿态 | T_base_camera误差0.000000367 m / 0.000057° |
| 六个capture的固定安装误差 | 最大translation≈3.34e−8 m、rotation≈1.55e−5° |
| Keyboard/socket reset | 同一sensor继续输出；相对初始home pose差≈0.083 mm / 0.00750° |
| 开相机后的C0回归 | [3000步场景/控制结果](../../generated/c0_scene/20260929_214155_213741/analysis.json) PASS：Base/Arm/Gripper、target落桌、两种reset |

本机RTX 2060 6GB，主验证约105.9 s、35.3 physics steps/s；30 Hz simulation sensor rate对应本次约8.8帧/墙钟秒，不是实时30 FPS。未改变physics dt或额外降低画质。没有OOM、Camera fatal、PhysX Error/Fatal；既有Kit Documents目录创建失败/`rtx.neuraylib`目录缺失报错仍存在，未改用户环境。DLSS内部render resolution警告和CPU readback性能警告保留，输出shape仍为640×480。

早期失败日志保留：AppLauncher消费enable_cameras字段后的读取问题已修复；缓存camera pose与较新physics pose的错时比较已改为同帧reference，未放宽门限。最终观察姿态等待command进入HOLD并settle后取图，不以固定短等待截取尚在执行的trajectory。

Empty场景也通过连续RGB-D/K/pose与两种reset检查，证明sensor不依赖tabletop builder。最终日志与结果索引见 [verification_summary.json](../../generated/c1_camera/verification_summary.json)。**C1 WRIST CAMERA = PASS**。

统一开发速度45°/s回归：[camera_metadata.json](../../generated/c1_camera/20260929_221945_354456/camera_metadata.json) **PASS**。36次fresh-frame检查通过，RGB/metric depth、腕部/base随动、gripper与keyboard/socket reset正常；所有原验收门限保持不变。运行2685步、91.6 s（原10°/s运行3739步、105.9 s；墙钟速度受负载影响）。本轮未修改sensor实现、正式USD或Beta固定测试。

## 8. 暂不实现的范围

未实现Real D435/D435i driver、真实标定注入、ROS2/pyrealsense2、Real adapter、object detection、segmentation、point cloud、pose estimation、ArUco、IK、grasp、occluder、visibility/reachability metric、reward或RL。

本阶段只验证腕部RGB-D基础设施；不冻结真实D435/D435i采集方式、common频率或任务视觉表示。完成C1后下一阶段为 **C2 Ground-Truth Grasp**，本轮不执行C2。

## 9. Profile、GUI 预览与真实标定对照

`camera_cfg.py` 是相机仿真参数唯一入口。提供三个 profile：

| Profile | 参数 | 状态 |
| --- | --- | --- |
| `sim_default` | 640×480、1/30 simulation s、clip 0.02–10 m、`distance_to_image_plane`、24/36 pinhole optics；active K 约 `fx=fy=426.666656, cx=320, cy=240` | C1 已验证默认配置和 regression baseline |
| `real_intrinsics` | 请求用户 D435/D435i K 的 Isaac pinhole approximation；其他配置及正式 sim wrist mount 与 `sim_default` 相同 | 默认选择经验证的 `real-intrinsics` 观察姿态；目标完整入画，推荐后续 task 显式使用 |
| `real_extrinsics_candidate` | 真实 K approximation，加旧 hand-eye `T_gripper_camera` 映射 candidate mount | DIAGNOSTIC ONLY / UNVERIFIED MOUNT，不推荐用于 task |

GUI 可选 `--camera-preview`。实现复用 Isaac Sim 4.5 的 `omni.kit.viewport.window.ViewportWindow`，只新建额外 Viewport 并将其 `camera_path` 指向 WristCamera；主 Perspective viewport 保留。默认不开启、不创建第二个 viewport。GUI runtime 和教程命令见 [COMMAND.md](../../COMMAND.md)。本机 Kit `omni.kit.viewport.window` 107.0.8 文档提供 `ViewportWindow` 与 `viewport_api` 示例。

开启预览后，GUI 异步等待 UI 更新（最多 10 帧），复用该窗口，通过 `omni.ui.Workspace.get_window()` 和 `WindowHandle.dock_in(..., DockPosition.SAME)` 自动停靠到 Stage 所在标签区域并选中预览。找不到就绪的预览/Stage 窗口或停靠异常时输出警告，保留浮动预览；关闭 GUI 时取消未完成的停靠任务。该布局调整不修改相机采集、渲染配置或控制逻辑。

用户标定来自 `/home/xiangchen/ws_ros2/CarNav/src/mission/config/camera_config.yaml`：

```text
K = [[610.180, 0, 314.694], [0, 610.833, 247.336], [0, 0, 1]]
dist_coeffs = [0, 0, 0, 0, 0]
```

旧代码审计范围严格限于 `/home/xiangchen/ws_ros2/CarNav/src/mission`。`mission/grasp_task.py` 将 `RT_gripper2base.dot(RT_cam2gri.dot(RT_obj2cam))` 用于 camera 点到 base 的变换；`RT_cam2gri` 直接来自 YAML 的 `extrinsics_cam2gripper`，所以矩阵语义是 **`T_gripper_camera`（camera coordinates → gripper coordinates）**，不是其逆矩阵。旧程序的 `/arm_pose` 从 `GripperPose` 接收 x/y/z/rx/ry/rz；同目录 `old_mission.py::get_arm_current_pose()` 调用 xArm `get_position()`，`Cartesian2Homogeneous()` 说明平移 mm、欧拉角 degree。因此旧接口使用的是末端 Cartesian pose/TCP frame。旧 mission 源码没有给出自定义 tool offset 数值；实机 TCP 与当前模型 `xarm_link_tcp` 的完全对应仍需实机确认。

当前模型 `xarm_link6 → xarm_link_tcp` 固定变换为 z=+0.172 m、同向。将该模型变换左乘标定矩阵，得到 `real_extrinsics_candidate` 的 runtime `T_link6_camera` 平移约 `(0.065698, -0.032908, 0.013666) m`。原标定 z 为 −0.158334 m，加上 link6→TCP 的 +0.172 m 后为 +0.013666 m；二者不冲突。每次 candidate capture 的 `camera_info.json` 同时保存 raw matrix、未应用的 inverse、frame transform 和 candidate。

| 对比（optical camera frame） | 正式模型 mount | `real_extrinsics_candidate` mount | 差值 |
| --- | --- | --- | --- |
| `T_link6_camera` 平移（m） | `(0.067460, -0.032500, 0.023700)` | `(0.065698, -0.032908, 0.013666)` | 10.196 mm |
| 旋转 | `Rz(90°)` | YAML 旋转矩阵 | 3.479° |

`real_extrinsics_candidate` runtime sensor pose采用此候选，但其图像中 table underside / wrist occlusion 占据视野，cube 不可见。这证明参数能应用并读回，不代表仿真安装位姿通过视觉验证。旧硬件 TCP/tool frame 配置、G1 surrogate 下的自遮挡和实际 D435/D435i 安装方向仍需核对；没有修改正式 USD 或模型 mount。

### 实际 active K 与候选外参历史 A/B（2026-09-30）

real calibrated 请求值 `fx=610.180, fy=610.833, cx=314.694, cy=247.336`。Isaac 4.5 active readback 为 `fx=fy=610.506531, cx=320, cy=240`；误差为 `(+0.326531, −0.326469, +5.306, −7.336)`。f 值误差小于0.327 px，但中心点因只能居中而分别偏5.306/−7.336 px；零畸变也没有被渲染器模拟。real profile 水平 FOV 约55.32°，sim default 约73.74°。

- `sim_default` 图中 tabletop 与红色 cube 清楚可见。
- 上一轮使用旧 profile 名 `real_calibrated` 运行的 candidate 图中 tabletop 上表面及 cube 被遮挡，腕部/桌面背面占据视野；该 profile 现已拆分并重命名为 `real_extrinsics_candidate`。历史 evidence 保持原样，不改写当时 metadata。
- 旧 profile evidence 保存在 `generated/evidence/wrist_camera_rgbd/20260930_113726_128233/` 与 `.../20260930_114051_856131/`，分别对应当时的 `sim_default` 与外参 candidate。

### Profile Finalization A/B（2026-09-30）

按新 profile 定义实际运行两个带 `--camera-preview` 的 mission：

| 项目 | `sim_default` | `real_intrinsics` |
| --- | --- | --- |
| mount | 正式模型 frame chain | 与左侧完全相同 |
| horizontal FOV | 73.74° | 55.32° |
| requested K | fx=fy≈426.667、主点(320,240) | fx=610.180、fy=610.833、主点(314.694,247.336) |
| active K | fx=fy=426.666656、主点(320,240) | fx=fy=610.506531、主点(320,240) |
| tabletop / cube | tabletop 与完整 cube 可见 | tabletop 可见；cube 更大但靠近上沿、部分出画 |
| wrist self-occlusion | 无异常遮挡 | 无异常遮挡；主要是更窄 FOV 导致边缘裁切 |
| RGB / depth | 正常，metric depth 单位 m | 正常，metric depth 单位 m |
| mount pose | regression baseline | 与 `sim_default` 相同 |

real K 的近似误差为 `(fx:+0.326531, fy:-0.326469, cx:+5.306, cy:-7.336)` px。真实焦距带来较窄 FOV；cube 在画面中相对更大，但落在上边缘并部分裁切，桌面可见覆盖范围更窄。`real_intrinsics` 使用正式模型 optical frame hierarchy，没有新增自遮挡。由于目标未完整落入画面，按本轮门槛不冻结为推荐 task profile；后续应先确定适合任务的腕部观察姿态，再显式选择 profile。`sim_default` 继续作为已验证的 task 观察基线和 C1 regression baseline。

新 A/B evidence 写入 `generated/evidence/wrist_camera_rgbd/<run_id>/`，metadata 的 `camera_profile` 分别为 `sim_default` 和 `real_intrinsics`。`real_extrinsics_candidate` 沿用上述历史诊断 evidence，本轮不重复长时间运行。

此前 A/B evidence 分别写入 `generated/evidence/wrist_camera_rgbd/20260930_123431_722056/`（sim）和 `.../20260930_123553_167644/`（real intrinsics）。原 C1 自动 diagnostic 在默认 `sim_default` 下 PASS，结果在 `generated/c1_camera/20260930_114409_075751/`。当时 `real_intrinsics` 使用 joint5=40° 的旧观察姿态，cube 顶部被裁切；该结论由下方姿态验证更新。`sim_default` 仍是回归基线，`real_extrinsics_candidate` 仍仅供外参诊断。Global default 不变。

### Real Intrinsics Observation Pose 验证（2026-09-30）

本次只调整 Camera mission 的观察姿态，没有改变 K 请求值、Isaac pinhole 近似方式、sim mount、USD、frame hierarchy、tabletop40 或 target。使用一个从已验证姿态附近开始的确定性小调整：仅将 `xarm_joint5` 从 40° 改为 34°（−6°，−0.104720 rad），其余关节保持不变。任务姿态保存在 `mobile_manipulator/config/camera_demo_cfg.py`，与相机内参配置分离；运行 `real_intrinsics` 时默认选用该姿态，`sim_default` 仍使用 joint5=40°。

| 项目 | A：`sim_default` + 原姿态 | B：`real_intrinsics` + 新姿态 |
| --- | --- | --- |
| 观察 q（deg） | `[-4, -94, -2.6, -0.5, 40, -2.3]` | `[-4, -94, -2.6, -0.5, 34, -2.3]` |
| active K | fx=fy=426.666656，主点(320,240) | fx=fy=610.506531，主点(320,240) |
| cube projected bounds LTRB (px) | `[290.74, 55.89, 323.38, 96.49]` | `[277.17, 64.02, 321.59, 117.66]` |
| 左/右/上/下 margin (px) | `[290.74, 316.62, 55.89, 383.51]` | `[277.17, 318.41, 64.02, 362.34]` |
| 图像观察 | 桌面与完整 cube 可见 | 桌面主要区域与完整 cube 可见；未见明显 wrist/gripper 遮挡目标 |

边缘余量门槛为 25 px，仅作 provisional visual check。B 的最小余量为 64.02 px，target 八个 3D corner 均在相机前方并投影在 image bounds 内。real_intrinsics 画面中的目标比 A 更大；相机有效水平 FOV 更窄，但通过调整观察姿态解决了上沿裁切。观察 pose 在 joint limits 内；它基于 C1 已验证的关节姿态，仅改变 joint5 6°，没有改变 base pose。该检查不是通用自碰撞判定或可见性任务指标。

运行时 evidence：A 为 `generated/evidence/wrist_camera_rgbd/20260930_132652_240387/`，B 为 `generated/evidence/wrist_camera_rgbd/20260930_133004_627215/`。两次 mission 均完成 home、观察、arm 小动作、回 home 的 RGB/depth 采集并保存 raw metric depth 和 `camera_info.json`。观察位时 camera world position 分别约为 A `[0.27855, 0.01960, 0.58891] m`、B `[0.27238, 0.02018, 0.60737] m`；差异来自腕部姿态随动，固定 mount 未改。B active RGB 为 640×480 uint8；depth 为 640×480 float32，单位 m，类型仍为 `distance_to_image_plane`。两组 GUI preview 运行结束后均关闭 Isaac，再继续后续运行。

结论：`real_intrinsics` + `real-intrinsics` observation pose 通过本轮 tabletop40 可视检查，设为 **RECOMMENDED TASK CAMERA PROFILE**。`sim_default` 保持 C1 regression baseline；camera global default 不变。C1 diagnostic 在本轮再次 PASS，结果位于 `generated/c1_camera/20260930_133147_755241/`。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](../version_log/V1_0_RELEASE.md)。
