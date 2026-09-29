# 腕部相机基础设施——C1

## 1. 模型审计与层次

接入前分类：**CAMERA_FRAME_PRESENT_NO_SENSOR**。正式 USD 没有 `UsdGeom.Camera`；已有 D435i visual/collision mesh 和固定坐标帧。没有修改正式 URDF/Xacro/USD。

实际 source：`description/car_with_xarm.urdf.xacro` 启用 `add_realsense_d435i=true`、`add_d435i_links=true`；展开结果为 `generated/mobile_manipulator_v02_isaac.urdf`。D435 支架 visual/collision `d435_with_cam_stand.stl` 属于 `xarm_link_eef`，不是独立 camera rigid body。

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

唯一默认配置：[camera_cfg.py](../../mobile_manipulator/config/camera_cfg.py)。以下数值均为 **PROVISIONAL，NOT REAL D435 CALIBRATION**：

| 参数 | C1 default |
| --- | --- |
| Resolution | 640×480 |
| Update period | 1/30 s（simulation time；不是 common policy frequency） |
| Clipping range | 0.02–10 m |
| Pinhole focal length / horizontal aperture | 24 / 36（同一 USD optics 单位，比例决定 FOV） |
| Offset 相对已有 color optical frame | position=(0,0,0)，quaternion wxyz=(1,0,0,0)，convention=ros |
| RGB | `rgb`，uint8，H×W×3，RGB channel order |
| Depth | `distance_to_image_plane`，float32，H×W×1（保存 NPY 时去掉末尾单通道） |
| Depth clipping behavior | `none`，保留 no-hit / far 的 +Inf |

项目对外定义 **metric Z-depth（m）**：沿 optical +z 的距离。`distance_to_camera` 是到 optical center 的 Euclidean range，本项目未启用。单个 pinhole 同时生成 RGB 与 depth，两者共用 optical origin、K、分辨率；这是理想共点 RGB-D，不是模拟 D435 双目 baseline、立体匹配或真实 depth-to-color alignment pipeline。

有效深度规则：`isfinite(depth) & (depth > 0) & (depth <= far_clip)`。不要求整个图 finite，也不将 Inf 转为伪造有效距离。NaN/−Inf 属于异常。近裁剪由 renderer 的 clipping range 处理。

运行场景的 `metersPerUnit=1`，并通过已知场景点的 optical Z 与 depth surface sample 核对米制。源 asset 单独打开的 metadata 为0.01，但当前 reference composition 不自动缩放；沿用已验证 GUI 的 SI 世界，不修改资产单位或 physics。

## 3. 坐标系与 pose

**Sim optical convention 已明确：x right、y down、z forward。** USD Camera native/OpenGL 则是 x right、y up、−z forward。固定转换为绕 x 旋转 π，即 `diag(1,−1,−1)`；由官方 `CameraCfg.OffsetCfg(convention='ros')` 转换为 native spawn orientation。

`CameraData.quat_w_ros` 表示 optical frame 在 world 中的 orientation（wxyz）。不要把 `quat_w_world` 当作 optical quaternion；后者是 Isaac 的 +x forward/+z up camera convention。所有文档/JSON 的齐次矩阵采用列向量：`p_world = T_world_camera @ p_camera`。

固定安装关系是 `T_mount_camera`，这里 mount 用 `xarm_link6`；由现有 USD fixed frame chain 与 config optical offset 合成。Sensor 相对直接 parent optical frame 的默认 optical transform 为 identity。未来可明确标定 frame/resolution/unit 后替换 config，不猜测实机外参。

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

当前配置预期 fx=fy≈426.6667，cx=320，cy=240；验收以 active `CameraData.intrinsic_matrices` readback 为准。当前版本该路径忽略 aperture offsets、使用 square-pixel 模型；未来不能直接灌入任意非中心/非等焦距标定后宣称精确对应。仓库未发现可直接用于该frame/resolution的用户实机标定文件，本轮未注入真实标定值。

## 6. 验证与文件

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python tools/diagnostics/check_wrist_camera.py
python tools/diagnostics/check_wrist_camera.py --scene empty
python launch/mobile_manipulator_gui.py --scene tabletop40 --enable_cameras
python tools/diagnostics/check_tabletop_scene.py --enable_cameras
```

Diagnostic 自动启用 camera，沿用 GUI workflow；当前 launcher 明确不支持 headless。若未来新增 headless launcher，也必须使用 `--enable_cameras`，本轮不宣称已验证 headless。

Home optical axis近似朝下，相机与桌面高度接近；保留home不变。Tabletop主验证用显式关节观察姿态（home基础上joint5=40°，复用`ARM_CONTROL_CFG.development_motion_speed_rad_s`，当前45°/s），随后joint1增加5°，再用键盘向前移动base。可用`check_wrist_camera.py --arm-speed-deg 30`显式覆盖；始终等待command HOLD和原settling时段，camera验收不变。它不是IK、grasp姿态或自动任务规划。

每次输出至 `generated/c1_camera/<timestamp>/`：`rgb_home/initial/arm_moved/base_moved/reset_*.png`、对应 raw metric `depth_*.npy`、valid mask NPY、display-only depth PNG、`camera_metadata.json`、`frame_timestamps.npy`。`initial` 指初始**观察姿态**，home另存；depth PNG不是唯一证据。

验证shape/dtype、非空图、多帧、K、finite pose、独立PhysX mount相对误差、arm/base后的RGB/depth变化、两种reset与原sensor继续输出。已知target中心仅用于单点projection/depth单位sanity（检查surface Z与center Z的合理差异），不创建annotation overlay、检测器、segmentation或visibility metric。安装误差门限为20µm/0.01°，reset pose对home门限1cm/1°，均为工程检查，不是真实D435精度声明。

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

未实现Real D435 driver、真实标定注入、ROS2/pyrealsense2、Real adapter、object detection、segmentation、point cloud、pose estimation、ArUco、IK、grasp、occluder、visibility/reachability metric、reward或RL。

本阶段只验证腕部RGB-D基础设施；不冻结真实D435采集方式、common频率、分辨率或任务视觉表示。完成C1后下一阶段为 **C2 Ground-Truth Grasp**，本轮不执行C2。
