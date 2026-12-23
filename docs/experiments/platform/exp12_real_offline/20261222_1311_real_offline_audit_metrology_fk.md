# 实机采集前离线严格验收、相机可量测性与机械臂坐标核对

2026-12-22 · platform · exp12_real_offline · Q3 · Q5 · 第二轮补强已实施，待 Codex 复核

> **首轮复核结论（Codex）**　原实验可复现。可用于离线诊断，暂不能凭命令成功或摘要中的通过字样认定一组现场采集可用。下文列出首轮新增反例、修正要求及第二轮补强复验结果。

## 结论与边界

本轮在纯 CPU 环境下完成面向首次现场采集后的服务器端三段式离线验收工具链（任务 A 严格验收、任务 B 相机可量测性、任务 C 机械臂只读坐标核对）与一键入口 [real_offline_intake.py](../../../../mobile_manipulator/perception/real_offline_intake.py)，未修改任何 `exp11` 哈希锁定文件、`real_io`、NUC 独立采集包、`CarNav`、第三方源码、冻结控制/物理基线或根目录文档。

- **已验证（实拍历史录像，纯相机无臂）**：两组历史 50 帧真实 D435 录像（`abc_20261203_175952` 与 `abc_20261203_181103`，归类为 `historical_real_demo`、`legacy_demo_camera_only`）通过当前可核验项，在手工平面区域上完成有效深度、空洞、倾斜面光轴深度跨度、点到平面残差、帧间抖动与原图区域叠加验证；因无卡尺实测参照尺寸，绝对尺度误差均显式记为 `unmeasured_no_caliper_reference`。
- **已验证（合成夹具与反例）**：
  - 复现并关闭 Codex 在旧回放 [real_replay.py](../../../../mobile_manipulator/perception/real_replay.py) 上发现的全部 4 项验收缺口（61 ms RGB-D 偏斜、声明反馈时龄 999 ms 与重算 12 ms 冲突、关节单位改 `deg`、彩色 `CameraInfo` 宽度 432 与图像 20 冲突），另补验 12 项符合 [camera.py](../../../../mobile_manipulator/real_io/camera.py) 完整格式的单变量与中间帧异常；新入口 [real_capture_audit.py](../../../../mobile_manipulator/perception/real_capture_audit.py) 在验收失败时硬阻断任务 B 与 C（返回退出码 `2`，零量测输出）。
  - 合成 25° 倾斜平面四组对照验证了光轴深度跨度、点到平面残差、空洞、离群点与全局尺度误差的本质区别：注入 `+5%` 深度比例偏差时，平面拟合残差保持 `0.0000 mm`（“平面很平”），但三维弦长与原点垂距同时暴露 `+5.00%`（`+8.07 mm / 161.45 mm`）尺度误差。
  - 独立纯 NumPy URDF 4×4 矩阵链复算与 [UrdfArmChain](../../../../mobile_manipulator/kinematics/chain.py) 在 5 组带旋转构型 × 3 条连杆链上完全一致（`0.0 mm / 0.0°`）；非零 6-DoF TCP 偏移与显式基座安装变换下核对为 `0.0 mm / 0.0°`，7 类注入反例（TCP 重复应用 `172.0 mm`、左乘错序、TCP 取逆、位姿取逆、角度 `deg` 误作 `rad`、平移 `m` 误作 `mm`、欧拉角约定错配）全部暴露显著残差；缺定义时仅报告缺口，绝不按残差最小自动猜测。
- **未测项与适用边界**：
  - 尚未连接真实设备、尚未获得现场新采集 `field_new_capture`（`nuc_static_v1` 实拍为 `0` 组）、无实拍机械臂反馈、无实测卡尺尺寸参照、无跨视角手眼外参复核；
  - 控制器与 URDF 模型一致性仅核验运动学与坐标约定自洽，**不等于**外部三维空间精度；
  - 旧回放入口 [real_replay.py](../../../../mobile_manipulator/perception/real_replay.py) 因受 `exp11` 清单哈希锁定保持原样，**仅作旧命令兼容保留**，其不校验 RGB-D 30 ms 上限、不校验声明/重算反馈时龄一致性、不校验 `joint_unit`/`joint_names`/`time_basis` 与双路 `CameraInfo`，后续实机验收一律改用 [real_offline_intake.py](../../../../mobile_manipulator/perception/real_offline_intake.py) / [real_capture_audit.py](../../../../mobile_manipulator/perception/real_capture_audit.py)。

## 问题、对照与判据

关联 [研究问题](../../../../RESEARCH_QUESTIONS.md) **Q3**（实机观测可信度与缺失信息边界）与 **Q5**（几何尺度、末端参考系与运动学约定一致性），本轮回答三个平台前置问题：

1. **A（数据自洽性门控）**：落盘记录若出现时间超限、派生量伪造、单位冲突、双路 `CameraInfo` 几何失配或中间帧损坏，能否在进入任何量测前被精确定位并阻断？
   - **对照**：旧 [inspect_real_capture_dir](../../../../mobile_manipulator/perception/real_replay.py) vs 新 [audit_real_capture_dir](../../../../mobile_manipulator/perception/real_capture_audit.py) + [run_real_offline_intake](../../../../mobile_manipulator/perception/real_offline_intake.py)。
   - **判据**：正例全过；4 类 Codex 反例与 12 项单变量/中间帧反例 `100%` 拒收，定位精确到 `(frame_index, frame_file, field, code)`，且下游 B/C 均被 `CaptureAuditError` / `blocked_by_audit` 阻断。
2. **B（相机光学系可量测性）**：如何在仅靠相机光学系点云的条件下区分平整度与尺度准确性？
   - **对照**：25° 倾斜无噪平面 vs `12.5%` 深度空洞 vs `3%` `+80 mm` 离群点 vs `+5%` 统一深度尺度偏差；另对两组真实 D435 录像做手工 ROI 演示。
   - **判据**：明确分列光轴深度 `optical_axis_z_m`、点到平面垂距 `point_to_plane`、三维欧氏弦长 `segment_3d_length_mm`；`+5%` 缩放组须呈现“残差 `0 mm` 但长度误差 `+5%`”；无实测参照时绝对误差强制为 `unmeasured_no_caliper_reference`。
3. **C（机械臂只读坐标核对）**：如何在不猜测坐标解释的前提下核对 CarNav 控制器位姿与 URDF 正运动学？
   - **对照**：独立 URDF 4×4 矩阵链 vs `UrdfArmChain`；显式配置正例（含 6-DoF TCP 偏移与基座安装偏移）vs 7 类注入错误（TCP 重复应用、方向反转、单位错、欧拉角错）vs 缺配置项输入。
   - **判据**：正例 `≤ 1e-3 mm / 1e-4 deg`；7 类错误全部超容差；缺定义时返回 `incomplete_convention_specification` 且不输出任何残差猜测。

## 配置、版本、数据划分与预算

- **仓库版本与未提交改动**：`mobile_manipulator` 位于分支 `research/active-view-ppo`，备份 `HEAD = 76b410c`（保留 `exp11` 全部未提交重构、场景归档与 `real_io`）。本轮新增 4 个纯 CPU 服务器模块、2 个独立单元测试文件与 `launch/experiments/exp12_real_offline/`：
  - [real_capture_audit.py](../../../../mobile_manipulator/perception/real_capture_audit.py)（任务 A 严格验收与硬门控）
  - [camera_metrology.py](../../../../mobile_manipulator/perception/camera_metrology.py)（任务 B 平面/长度量测与原图叠加）
  - [arm_feedback_check.py](../../../../mobile_manipulator/kinematics/arm_feedback_check.py)（任务 C 机械臂显式坐标核对）
  - [real_offline_intake.py](../../../../mobile_manipulator/perception/real_offline_intake.py)（面向现场采集后的一键离线 CLI）
  - AST 静态审计确认上述 4 文件零 ROS / Isaac / Torch / OpenCV / Matplotlib / `evaluation/` 运行时依赖，不硬编码引用兄弟目录 `../curobo_mapping_demo`。
- **只读参考版本**：`CarNav` 位于 `92aeb7b60e8b8f65732697c9c4ee2a66d3eaa2ab`（核对 `sdk_backend.py`、`control_node.py`、`arm_control.yaml`、`xarm_api.py`、`d435.yaml`、`trans_utils.py`、`car.urdf.xacro`）；URDF 为 [kinematics_v02.urdf](../../../../description/runtime/kinematics_v02.urdf)。
- **三类数据来源严格分列**：
  1. `synthetic_fixture`：按 [camera.py](../../../../mobile_manipulator/real_io/camera.py) 实际写出格式（完整 `D/K/R/P/binning/roi` 与 16 位 SHA256 签名）构造的合成单帧/多帧目录与合成倾斜平面；
  2. `historical_real_demo`：外部只读传入的两组 50 帧旧 D435 实拍（`../curobo_mapping_demo/outputs/abc_20261203_{175952,181103}/capture/frames`）；
  3. `field_new_capture`：本轮 `0` 组（现场尚未采图）。
- **验收容差配置（对齐采集端）**：RGB-D 时间差上限 `30.0 ms`（对齐 [capture.py](../../../../mobile_manipulator/real_io/capture.py)），机械臂反馈时龄上限 `100.0 ms`（对齐 [records.py](../../../../mobile_manipulator/real_io/records.py)），声明与重算时龄一致性容差 `0.01 ms`。不启动 GPU 或 Isaac Sim，单次完整验证耗时 `< 5 s` CPU。

## 样本、分母、结果与异常

### 1. 任务 A：旧回放 vs 新严格验收（分来源统计）

- **Codex 4 项反例复现与拦截（4/4，来源：`synthetic_fixture`）**：

| 注入反例（单变量改自完整 `nuc_static_v1` 正例） | 旧 `real_replay` 行为 | 新 `real_capture_audit` 结论 | 命中异常代码与定位字段 | 下游 B / C 状态 |
|---|---|---|---|---|
| RGB-D 相差 `61 ms` | 放行（回报 `61.0 ms`） | **拒绝**（帧 0） | `rgb_depth_sync_delta_exceeded` (`rgb_stamp_ns - depth_stamp_ns`) | `blocked_by_audit` |
| 声明时龄 `999 ms` vs 重算 `12 ms` | 放行（回报 `999.0 ms`） | **拒绝**（帧 0） | `arm_declared_vs_recomputed_age_mismatch` + `arm_declared_age_out_of_range` (`extra.arm.feedback_age_at_pair_ms`) | `blocked_by_audit` |
| 关节单位改 `deg` | 放行（回报 `deg`） | **拒绝**（帧 0） | `arm_joint_unit_mismatch` (`extra.arm.joint_unit`) | `blocked_by_audit` |
| 彩色 `CameraInfo.width=432` vs 图像 `20` | 放行 | **拒绝**（帧 0） | `camera_info_width_mismatch` + `camera_info_pair_mismatch` + `calibration_id_signature_mismatch` | `blocked_by_audit` |

- **额外 12 项单变量与中间帧突变（12/12 拦截，来源：`synthetic_fixture`）**：覆盖 100 ms 内伪造声明时龄（`50 ms` vs `12 ms`）、非零畸变 `D[0]=0.05`、`CameraInfo.K` 与帧内参不一致、`roi.do_rectify=True`、`binning=[2,2]`、篡改 `calibration_id`、关节名乱序、时钟基准篡改，以及 5 帧序列中第 2/3 帧的 `45 ms` 同步偏斜、深度 `CameraInfo.height=480`、声明时龄失配与 `received_monotonic_ns` 倒退。完整正例（纯相机 3 帧、含停稳臂 5 帧）均通过。
- **两组历史 50 帧实拍（2/2 通过基础流校验，来源：`historical_real_demo`）**：均精确标为 `legacy_demo_camera_only`、`complete_json_verified=False`、`arm_frames=0`，并在 `unverifiable_on_disk` 中明确列举“无 `complete.json` 无法检出尾部截断、无双路 `CameraInfo` 无法落盘重算 `D/R/P/ROI/binning` 与签名、无机械臂反馈”以及落盘后普遍无法核实的 4 项物理事实（曝光与关节非同时、外部推碰/底盘未定、物理尺度未经实测、控制器 `world_offset` 与外部空间精度未测）。

### 2. 任务 B：相机可量测性（合成 4 组对照 + 2 组真实 50 帧录像）

**合成 25° 倾斜平面对照（320×240，原点垂距 `0.5000 m`，真实斜向弦长 `161.4501 mm`，来源：`synthetic_fixture`）**：

| 对照条件 | 空洞占比 | 光轴 Z 跨度 (mm) | 原始平面 RMSE (mm) | 内点平面 RMSE (mm) | 检出离群占比 | 垂距误差 (%) | 实测 3D 弦长 (mm) | 弦长误差 (mm / %) | 推算尺度因子 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 干净 25° 倾斜面 | `0.0%` | `67.25` | `0.0000` | `0.0000` | `0.00%` | `0.00%` | `161.4501` | `0.00 / 0.00%` | `1.0000` |
| `12.5%` 区域空洞 | `12.5%` | `67.25` | `0.0000` | `0.0000` | `0.00%` | `0.00%` | `161.4501` | `0.00 / 0.00%` | `1.0000` |
| `3.0%` `+80 mm` 离群点 | `0.0%` | `147.25` | `12.300` | `0.0000` | `3.00%` | `0.00%` | `161.4501` | `0.00 / 0.00%` | `1.0000` |
| **`+5.0%` 深度尺度偏差** | `0.0%` | `70.62` | **`0.0000`** | **`0.0000`** | `0.00%` | **`+5.00%`** | **`169.5226`** | **`+8.07 / +5.00%`** | **`1.0500`** |

> 另验证：端点落在空洞内时明确返回 `status='endpoint_depth_missing'`（不插值伪造深度）；多边形 ROI 与无卡尺参照时返回 `scale_error_status='unmeasured_no_caliper_reference'`。

**两组历史真实 D435 录像手工 ROI 演示（50 帧，来源：`historical_real_demo`，均无卡尺实测参照）**：

| 录像与 ROI / 线段 | 像素坐标 | 有效 / 空洞 | 光轴 Z 中位与跨度 | 平面倾角 / 垂距 / RMSE (内点 RMSE) | 帧间深度中位抖动 | 3D 弦长 vs 光轴 ΔZ | 绝对尺度误差 |
|---|---|---|---|---|---:|---|---|
| `175952` · `tile_clean_center` | `(200,140,560,310)` | `100.0% / 0.0%` | `0.6430 m` (跨 `111.0 mm`) | `28.4°` / `0.5559 m` / `1.66 mm` (`1.55 mm`, 离群 `0.92%`) | `1.28 mm` | — | 未测 |
| `175952` · `tile_lamp_glare` | `(310,340,520,415)` | `80.8% / 19.2%` | `0.5650 m` (跨 `37.0 mm`) | `30.3°` / `0.5494 m` / `1.38 mm` (`1.37 mm`) | `0.57 mm` | — | 未测 |
| `175952` · `tile_seam_vertical_chord` | `(320,155)→(320,295)` | 端点有效 | — | 投影平面弦长 `171.81 mm` | — | **`171.81 mm`** vs `ΔZ=82.00 mm` | `unmeasured_no_caliper_reference` |
| `181103` · `journal_flat_top` | `(410,20,560,110)` | `100.0% / 0.0%` | `0.4250 m` (跨 `12.0 mm`) | `8.8°` / `0.4408 m` / `0.87 mm` (`0.87 mm`) | `0.32 mm` | — | 未测 |
| `181103` · `blue_cube_top` | `(305,95,365,155)` | `99.9% / 0.1%` | `0.3790 m` (跨 `8.0 mm`) | `5.9°` / `0.3855 m` / `0.58 mm` (`0.58 mm`) | `0.32 mm` | 弦 `(302,125)→(368,125)`: `41.11 mm` (`ΔZ=0.0 mm`) | `unmeasured_no_caliper_reference` |
| `181103` · `green_cube_top` | `(215,220,285,290)` | `99.6% / 0.4%` | `0.3330 m` (跨 `6.0 mm`) | `7.7°` / `0.3298 m` / `0.44 mm` (`0.44 mm`) | `0.34 mm` | 弦 `(212,255)→(288,255)`: `41.44 mm` (`ΔZ=1.0 mm`) | `unmeasured_no_caliper_reference` |

### 3. 任务 C：机械臂只读坐标核对（CarNav 源码核对 + 合成验证，实拍臂反馈 = 0）

- **CarNav 与 URDF 静态源码对照**：`CarNav` `sdk_backend.py` 以 `XArmAPI(..., is_radian=True)` 初始化，`pose_mm_rad` 与 `tcp_offset_mm_rad` 平移单位为 `mm`、姿态角为 `rad`，但状态包**未上报控制器 `world_offset`**；`UrdfArmChain` 默认根为 `xarm_link_base`、默认末端为 `xarm_xarm_gripper_base_link`（与 `xarm_link6` / `xarm_link_eef` 零偏移），而 `xarm_link_tcp` 含 `+172 mm` 仿真抓取偏移，`base_footprint → xarm_link_base` 为 `[0.051, 0, 0.122] m`。
- **独立复算与合成核对（来源：`synthetic_fixture`）**：
  - 独立 URDF XML 4×4 矩阵连乘 vs `UrdfArmChain`（5 组旋转构型 × 3 链 = 15 例）：最大误差 **`0.0 mm / 0.0°`**；
  - 5 组带 3D 旋转构型 + 非零 6-DoF TCP 偏移 `[12, -8, 172 mm, 0.15, -0.22, 0.35 rad]` 正例：最大差 **`0.0 mm / 0.0°`**；
  - 显式非单位基座安装偏移 `[51, 0, 122 mm, 0, 0, 0.30 rad]`（3 帧）正例：最大差 **`0.0 mm / 0.0°`**；
  - 缺约定输入（`config=None` 或缺 `euler_convention` / `tcp_offset_mode` / `base_frames_identical`）：返回 `incomplete_convention_specification`，`auto_convention_search_performed=False`，零猜测。
- **7 类注入错误反例（7/7 检出，来源：`synthetic_fixture`）**：

| 注入错误类型 | 实测平移差 (mm) | 实测旋转差 (°) | 是否超容差拦截 | 备注 |
|---|---:|---:|:---:|---|
| TCP 偏移重复应用（`xarm_link_tcp` + 再叠 `172 mm` 反馈偏移） | `172.0000` | `0.0000` | 是 | 同时输出重复偏移诊断警告 |
| 变换左乘错序（`T_tcp @ T_fk`） | `445.9407` | `44.1727` | 是 | 旋转与平移均严重失配 |
| TCP 偏移方向反转（`T_fk @ inv(T_tcp)`） | `342.8264` | `51.7741` | 是 | 约 `2×172 mm` 与双倍角度差 |
| 控制器位姿整体求逆（`inv(T_true)`） | `1283.6383` | `71.1248` | 是 | 显著错位 |
| 角度单位错（控制器传 `deg`、声明 `rad`） | `0.0000` | `140.9460` | 是 | 立即检出 |
| 平移单位错（控制器传 `mm`、声明 `m`） | `754227.906` | `0.0000` | 是 | 量级差 `1000×` 立即检出 |
| 欧拉角顺序错（`intrinsic_xyz` vs `extrinsic_xyz`） | `0.0000` | `114.4633` | 是 | 带 3D 旋转构型立即暴露 |

### 4. 首次现场采集须额外记录的字段与参照清单

1. **参照尺寸**：标定物/规则盒体游标卡尺实测长宽高（mm）、平面已知参照边长（建议 `>= 150 mm`）及相机光学原点到标定平面的实测距离。
2. **相机配置**：D435 序列号与固件、`CarNav` 实际 Git 提交号、确认对齐深度 `16UC1` 毫米且双路 `CameraInfo` 无畸变 `D=0`。
3. **机械臂坐标约定与未上报字段**：xArm6 型号/固件、示教器/Studio 中**控制器 `world_offset`**（CarNav 未上报）、当前控制器 `tcp_offset` 与 `tcp_load`、基座相对 `base_footprint` 的实测安装偏移、控制器欧拉角顺序及对应参考末端定义。
4. **运行前提**：确认仅单一真实 `/arm/teleop/status` 发布源（`mock=false`、`arm_allow_motion:=false`），每视角停稳后由 NUC 独立包采集并保留含 `complete.json` 的完整目录。

## 复现命令与原始证据

- **命令入口与配置模板**：[COMMAND.md](../../../../launch/experiments/exp12_real_offline/COMMAND.md) · [run_exp12_real_offline_verify.py](../../../../launch/experiments/exp12_real_offline/run_exp12_real_offline_verify.py) · [metrology_175952.json](../../../../launch/experiments/exp12_real_offline/configs/metrology_175952.json) · [metrology_181103.json](../../../../launch/experiments/exp12_real_offline/configs/metrology_181103.json) · [arm_convention_carnav_flange_plus_tcp.json](../../../../launch/experiments/exp12_real_offline/configs/arm_convention_carnav_flange_plus_tcp.json)
- **针对性离线测试**：[test_exp12_real_audit_and_metrology.py](../../../../tests/perception/test_exp12_real_audit_and_metrology.py) · [test_exp12_arm_feedback_check.py](../../../../tests/integration/test_exp12_arm_feedback_check.py)（与 `tests/perception/test_real_io_replay.py` 共 11/11 OK）
- **本机原始产物目录（Git 忽略）**：`generated/experiments/exp12_real_offline/20261222_1300_real_offline_verify/`
  - 总览 JSON：`exp12_full_verification_summary.json`
  - 独立证据哈希清单：`manifest.sha256`
  - 合成叠加图：`synthetic_tilted_25deg_metrology_overlay.png`、`synthetic_outliers_metrology_overlay.png`
  - 两组历史真实录像叠加图、中文摘要、JSON 与光学系 3D 点云/HTML：`real_demos/abc_20261203_{175952,181103}_f0000_{metrology_overlay.png,summary_zh.txt,intake_report.json,optical.ply,optical_viewer.html}`

## 复核状态与遗留问题

- **当前状态**　Codex 已独立复跑并补充反例，见下节。
- **遗留问题与停止边界**：
  1. 尚未开展现场真机采图（`field_new_capture = 0`），相机真实绝对尺度误差与实车机械臂 FK/控制器一致性均待首次现场只读采集后按本入口实测；
  2. 尚未具备实车跨视角标定板数据与经核验的手眼外参 `T_end_optical`，世界系多视角融合、真机抓取生成与规划继续保持门控阻断；
  3. 根目录文档（`PLATFORM_PROGRESS.md`、`RESEARCH_QUESTIONS.md`、`RESEARCH_FRAMEWORK.md` 等）按协作边界未改动，待 Codex 复核后统一决定是否更新。

## 2026-12-22 独立复核与下一轮验收条件

Codex 在独立目录重跑 A/B/C 和 11 项关联测试。排除临时输入与输出路径，三份 JSON 与原结果一致，四张叠加图逐字节一致。另从两组首帧 NPZ 独立反投影，用协方差矩阵最小特征值复算平面 RMSE。瓷砖中心、期刊、蓝块和绿块分别为 1.6577、0.8693、0.5843、0.4381 mm，三条弦长为 171.8128、41.1073、41.4446 mm。两段各 50 帧录像不提供绝对尺度真值。控制器坐标反例均使用合成记录。

| 复核项 | 新反例与影响 | 下一轮应验证 |
|---|---|---|
| 来源与格式 | 两组历史录像省略来源参数时均显示 `field_new_capture`、`legacy_demo_camera_only`、`complete_json_verified=false`，A 仍通过 | 要求显式来源并核对格式。现场新采集必须满足完整 v1 会话。保留明确标为历史的光学系诊断。来源声明本身无法证明真实性 |
| 坐标配置 | 同一合成数据、100 mm 基座偏移，JSON 布尔 `false` 报差 100 mm。字符串 `"false"` 通过配置校验并被当成真值，忽略偏移，误差变为 0 且一致性通过 | 严格校验布尔类型、偏移量、正有限容差与互斥字段。错误配置须显式拒收 |
| 结果语义 | 指定核对机械臂时，合成例平移差 160.058 mm，结果字段正确报超限，但 C 状态为 `ok`、摘要首行通过、退出码 0 | 分开记录格式、量测可用性和坐标一致性。明确请求的检查超限或无法执行时，总结论、JSON 与退出码应一致。未请求可选项不算失败 |
| 停稳假设 | 三帧均声明静止，中间帧 q1 改 0.35 rad 并同步重算控制器位姿，A 和逐帧 FK 一致性均通过。原合成五姿态测试也共用一个会话 | 分开验证逐姿态 FK 和同视角静止重复性。分姿态建会话，检查跨帧姿态和 TCP 变化。缺乏实测容差时标记待核验，不能把姿态改变算成相机抖动 |
| 相机量测 | 单行共线像素得到 RMSE 0、倾角 90°。合成边角的 5×5 邻域含 9 个前景和 16 个背景像素，端点中值落到背景，已知 9.8361 mm 的线段报 400.1889 mm，状态仍为 `ok` | 检查平面二维支撑范围、端点深度分层与所在平面的一致性。歧义应提示重选，避免解释成相机尺度误差 |

原验证脚本默认复用历史目录，已在 [COMMAND.md](../../../../launch/experiments/exp12_real_offline/COMMAND.md) 改用显式独立输出目录。后续脚本应默认新建目录并拒绝覆盖。原脚本与运行清单未改动。

本机复核目录为 `generated/experiments/exp12_real_offline/20261222_134315_codex_review_1TMIaB/`，含 `probes.py`、`probes.txt`、`review.sha256` 与 `retest/`。在项目根目录以 `PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 -B <复核目录>/probes.py` 复验。原始数据与复核目录均需单独保存。

## 2026-12-22 第二轮补强实施与复验（待 Codex 复核）

针对上节 5 项验收缺口与默认输出目录覆写风险，本轮先独立保存首轮受哈希保护源码快照，随后在原 4 个纯 CPU 模块、测试与验证脚本上原地完成 A–F 六项补强（未堆叠重复模块，未改动 `exp11` 锁定文件、首轮归档目录、Codex 复核目录、CarNav、第三方源码或根目录长期文档）。

### 1. 第一轮源码快照与历史可复核性

- 首轮 10 份源码/配置/测试文件已完整备份至 `generated/experiments/exp12_real_offline/20261222_1300_real_offline_verify_round1_src_snapshot/`，通过符号链接指向 `generated/`，实测 `sha256sum -c ../20261222_1300_real_offline_verify/manifest.sha256` **27/27 全部通过**，首轮清单与产物目录 `20261222_1300_real_offline_verify/` 零修改保留。

### 2. A–F 六项修正与实测对照结果

| 补强项 | 改动位置与核心判据 | 首轮反例表现 → 第二轮复验表现 |
|---|---|---|
| **A. 来源与格式兼容** | [real_capture_audit.py](../../../../mobile_manipulator/perception/real_capture_audit.py)、[real_offline_intake.py](../../../../mobile_manipulator/perception/real_offline_intake.py)：CLI 强制必填 `--data-origin`（取消静默默认）；Python API 取消默认 `field_new_capture`；`field_new_capture` 强制要求含已核验 `complete.json` 的 `nuc_static_v1` 会话；`unverifiable_on_disk` 与 `origin_format_compatibility` 显式声明来源标签不能离线证明物理真实性 | 两组历史录像省略来源原返回 `0/accepted=True/field_new_capture` → 现省略参数退出 `2`；显式传 `field_new_capture` 拒收退出 `2`（`origin_format_incompatible`，阻断 B/C）；显式传 `historical_real_demo` 放行光学系诊断退出 `0` |
| **B. 坐标配置严格校验** | [arm_feedback_check.py](../../../../mobile_manipulator/kinematics/arm_feedback_check.py)、[real_offline_intake.py](../../../../mobile_manipulator/perception/real_offline_intake.py)：`load_arm_config` 不再静默强转元素类型；`validate_arm_comparison_config` 严格要求 `type(base_frames_identical) is bool`、有限非布尔 6 维向量、正有限容差、合法单位/欧拉角，并拦截全部互斥字段（如 `base_frames_identical=True` 同时提供 `base_mount_*`、`tcp_offset_mode="none_already_at_target_frame"` 同时提供 TCP 单位/偏移、`apply_feedback_tcp_offset_on_flange` 同时提供 `explicit_tcp_offset`） | 100 mm 基座偏移配置中 JSON `"false"` 原通过校验并被误当 `True`（`0.0 mm / consistent=True / exit 0`）→ 现拒收为 `invalid_convention_specification`、`overall=fail_requested_checks`、`exit=3`；JSON `false` 报 `inconsistent_exceeds_tolerance`、`exit=3`；12 类非法/互斥配置单测全拦 |
| **C. 整体验收语义与退出码对齐** | [real_offline_intake.py](../../../../mobile_manipulator/perception/real_offline_intake.py)（`schema=exp12_real_offline_intake_v2`）：顶层新增 `overall_verdict` 与 `stage_verdicts`（分列 `data_format_audit` / `camera_metrology` / `arm_kinematics` 及 `untested_or_unmeasured`）；`arm_feedback_check.status` 区分 `consistent` / `inconsistent_exceeds_tolerance` / `incomplete_convention_specification` / `invalid_convention_specification` / `invalid_urdf_link_chain` / `requested_but_no_arm_feedback`；CLI 退出码对齐为 `0`（已请求项全过，未请求可选项不算失败）、`2`（A 拒收并阻断 B/C）、`3`（已请求 B/C 不可用、超容差或配置非法/缺项） | 160.058 mm 合成失配例原报 `status=ok`、摘要首行 `通过 (ACCEPTED)`、退出码 `0` → 现报 `overall=fail_requested_checks`、`arm_status=inconsistent_exceeds_tolerance`、中文摘要 `总体验收结论: 不通过 ... [exit=3]`、退出码 `3`；带臂目录未传 `--arm-config` 时标 `arm_kinematics=not_requested` 且退出 `0` |
| **D. 跨帧静止一致性与多姿态分离** | [real_capture_audit.py](../../../../mobile_manipulator/perception/real_capture_audit.py) 新增 `static_consistency` 跨帧检查：拦截同一静止会话内 `tcp_offset_mm_rad` 变更（`arm_tcp_offset_changed_across_frames`），并以明确标注为 `provisional_gross_motion_guard_uncalibrated_until_live_capture` 的粗粒度换姿护栏（关节 `0.02 rad` / 位姿 `5.0 mm` / 角度分量 `0.05 rad`）拦截显著换姿，不提前冻结细粒度硬件静止噪声阈值；[test_exp12_arm_feedback_check.py](../../../../tests/integration/test_exp12_arm_feedback_check.py) 与 [run_exp12_real_offline_verify.py](../../../../launch/experiments/exp12_real_offline/run_exp12_real_offline_verify.py) 将多姿态 FK 测试拆为每姿态独立静止会话，与单视角静止重复性检查严格分离 | 3 帧静止例中间帧 `q1 += 0.35 rad` 原 A/C 均通过 → 现 A 拒收退出 `2`（`arm_static_joints_changed_across_frames` + `arm_static_pose_changed_across_frames`），硬阻断 B/C（避免把换姿算作相机抖动）；纯位姿跳变 25 mm 与中段改 TCP 亦均被 A 拒收 |
| **E. 相机量测几何退化与边缘跳变拦截** | [camera_metrology.py](../../../../mobile_manipulator/perception/camera_metrology.py) 新增 `MetrologyQualityConfig`：校验 ROI 有效像素二维像素协方差次轴 RMS、三维点云次轴尺度/面内纵横比、内点厚度比与多表面离群占比（`degenerate_roi_geometry`）；校验端点采样邻域深度跨度、排序最大断层、相邻像素最大阶跃、中心与中位数差以及端点到关联 ROI 平面的正交距离（`ambiguous_endpoint_depth_discontinuity` / `ambiguous_endpoint_off_roi_plane`），**全程不读取 `known_length_m` 进行过滤或修正**，完整保留原始测量值与诊断明细并提示重选 | 单行共线 ROI 原报 `ok / RMSE=0 / 倾角=90°` → 现报 `degenerate_roi_geometry`、`exit=3`（保留原始诊断）；Codex 5×5 边角混合例（9 前景 0.5 m + 16 背景 0.9 m）在 `known_length_m` 为 `None`、真值 `9.8361 mm` 及诱饵 `400.1889 mm` 三种输入下均报 `ambiguous_endpoint_depth_discontinuity`、`scale_error_status=unreliable_ambiguous_endpoint_reselect`、保留原始值 `400.1889 mm`、`exit=3`；对真实录像 `abc_20261203_181103` 复验时，新检测器**实际检出首轮端点 `(368,125)` 5×5 邻域触及蓝块右缘 `380→430 mm`（50 mm）真实深度跳变**，已在 [metrology_181103.json](../../../../launch/experiments/exp12_real_offline/configs/metrology_181103.json) 将该演示弦内缩至 `(308,125)→(362,125)`（实测内侧弦长 `33.63 mm`，邻域跨度 `1.0 / 2.0 mm`，无卡尺参照记未测），同时在验证脚本中保留旧端点 `(368,125)` 作为真实数据边缘跳变拦截用例 |
| **F. 实验脚本防覆写保护** | [run_exp12_real_offline_verify.py](../../../../launch/experiments/exp12_real_offline/run_exp12_real_offline_verify.py)：`--out-dir` 默认 `None`，自动按北京时间新建 `generated/experiments/exp12_real_offline/<YYYYMMDD_HHMMSS>_real_offline_verify/`；若显式传入已存在的非空目录则直接抛出 `FileExistsError` 拒绝覆写 | 传入首轮归档目录 `20261222_1300_real_offline_verify` 时立即报错退出，首轮 27 个产物零改动 |

### 3. 第二轮实际验证与清单核验结果

- **单元测试**：`test_exp12_real_audit_and_metrology`、`test_exp12_arm_feedback_check`、`test_real_io_replay` 共 **15/15 OK**（含新增来源/格式、跨帧跳变与 TCP 变更、共线/双层 ROI、5×5 前背景混合与 `known_length_m` 无关性、12 类非法/互斥机械臂配置、总体验收语义与 CLI 退出码、输出目录防覆写单测）。
- **AST 解耦审计**：4 个核心服务器模块继续保持零 ROS / Isaac / Torch / OpenCV / Matplotlib / `evaluation/` 运行时依赖。
- **第二轮本机独立运行目录（Git 忽略）**：`generated/experiments/exp12_real_offline/20261222_145835_real_offline_verify/`
  - 两组历史实拍 50 帧核心平面 RMSE 数值与首轮及 Codex 独立协方差复算保持一致：`tile_clean_center = 1.6577 mm`、`tile_lamp_glare = 1.3793 mm`、`journal_flat_top = 0.8693 mm`、`blue_cube_top = 0.5843 mm`、`green_cube_top = 0.4381 mm`；`tile_seam_vertical_chord = 171.8128 mm`、`green_cube_top_span = 41.4446 mm`；`blue_cube_top_span` 因避开真实 50 mm 右边缘跳变内缩至 `(308,125)→(362,125)` 后为 `33.6294 mm`。
- **五份 SHA256 清单全部校验通过**：
  1. 本轮新清单 `generated/experiments/exp12_real_offline/20261222_145835_real_offline_verify/manifest.sha256`（OK）
  2. 首轮清单 `20261222_1300_real_offline_verify/manifest.sha256` 经首轮快照目录 `20261222_1300_real_offline_verify_round1_src_snapshot/` 核验（OK）
  3. Codex 复核清单 `generated/experiments/exp12_real_offline/20261222_134315_codex_review_1TMIaB/review.sha256`（OK）
  4. `exp11` 首轮清单 `generated/experiments/exp11_module_check/20261222_post_refactor_verify/manifest.sha256`（OK）
  5. `exp11` 二轮清单 `generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/manifest.sha256`（OK）

### 4. 仍须真实硬件现场采集才能确定的事项

1. **真实相机绝对尺度误差**：当前仅核验了历史纯相机录像的平面局部残差、空洞与时间抖动；真实 D435 绝对深度尺度误差须在现场采集已知游标卡尺尺寸的平面/规则物体（`field_new_capture`）后通过任务 B 实测。
2. **真实机械臂停稳抖动噪声基线与控制器坐标约定**：当前跨帧静止检查仅启用粗粒度未标定换姿护栏（`0.02 rad / 5.0 mm / 0.05 rad`）；真实 xArm6 停稳状态下的编码器/位姿细粒度波动容差、控制器 `world_offset` 是否为零、实车欧拉角顺序与当前 TCP 偏移配置，均须首次现场停稳多姿态分别建会话采集后实测标定。
3. **外部三维空间精度与手眼外参 `T_end_optical`**：机械臂 FK 与控制器位姿一致仅验证内部坐标约定自洽，外部空间精度与跨视角融合所需的手眼外参仍待现场多姿态标定板采集后独立核验。
