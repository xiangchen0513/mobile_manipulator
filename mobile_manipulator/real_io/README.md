# 腕部 D435 与 xArm6 静止视角采集 · 第一版

目标是验证 NUC 采集与服务器离线回放。此目录可独立复制，NUC 无需安装 Isaac、GPU 环境、项目主包或第二份 xArm SDK。采集器只订阅已运行的 ROS 2 话题并写本地文件，不会使能、回位、写入 TCP 或发布动作。不会生成世界位姿、抓取指令或安全放行结论。

依据为本机只读参考 CarNav `92aeb7b60e8b8f65732697c9c4ee2a66d3eaa2ab`。现场先核对 NUC 版本、话题、相机序列号和实际安装。`camera.py`、`frame.py` 取自本地 curobo_mapping_demo 的消息解码、双 CameraInfo 一致性及帧校验。原 demo 的固定相机世界系、GPU 建图、ROS 驱动和界面均未引入。

## 在 NUC 上使用

先将 `real_io_nuc.tar.gz` 传到 NUC 的一个空工作目录。解压后在含 `real_io/` 的父目录操作。每次采集一个固定视角，底盘固定，机械臂已停稳，确保人员及设备安全。所有命令均为现场待验证示例。

```bash
tar -xzf real_io_nuc.tar.gz
source /opt/ros/humble/setup.bash
source ~/CarNav/install/setup.bash
python3 -m real_io.check_offline -v
ros2 topic list
```

若已有 CarNav 驱动，直接复用，不重复启动相机或机械臂进程。不要同时用 RealSense SDK 和 ROS 驱动打开相机。只有确认现场版本及配置与只读接口一致、设备尚未启动且符合实验室规程时，才参考 CarNav 各自的启动入口。在不同的已加载环境终端中分别使用 `ros2 launch camera_ros2 camera.launch.py` 和 `ros2 launch bringup run_arm.launch.py arm_allow_motion:=false`。只测相机时无需启动机械臂。

- 彩色与对齐深度各需要 `/camera/camera/{color,aligned_depth_to_color}/image_raw` 及对应的 `camera_info`，光学系 `camera_color_optical_frame`。支持 rgb8/bgr8 和 16UC1 毫米，须确认实际深度单位、无畸变针孔和对齐配置。非零畸变先停下核实，不擅自清零。
- 联合模式还订阅同机 `/arm/teleop/status`，读取 `feedback`。不支持来自另一台主机的 monotonic 时钟、回放旧状态或 mock 冒充真机。人工确认只有一个真实状态来源。只读采集程序无法保证其他进程不发出动作。
- 停稳判据使用现有驱动的 stationary 标志，并要求无排队、无错误、已连接。采集器取成对图像到达时最近收到的反馈。默认收包年龄上限 100 ms，RGB-D 同步窗口 30 ms，是首轮数据质量筛查参数，不能保证曝光时刻同步，也不属于运动安全判据。

```bash
python3 -m real_io.capture captures/camera_01 --frames 10
python3 -m real_io.records captures/camera_01
python3 -m real_io.capture captures/pose_01 --frames 10 --with-arm
python3 -m real_io.records captures/pose_01
```

每次使用新目录。30 秒超时或中途失败时保留部分数据，缺少 complete.json 的新记录不得投入对照。请同时记录实测桌面高度、视角、固定标记位置、相机安装、固件、CarNav 版本、控制器 TCP 与负载设置。将整个视角目录传到服务器。采集和保存是同步的，不能保证保存每一帧，勿用于动态轨迹。

## 在项目或 GPU 服务器上回放

在 mobile_manipulator 仓库根目录执行。只读统计仅需 Python 3.10 和 NumPy。

```bash
python3 -m mobile_manipulator.real_io.records captures/pose_01
```

```python
from mobile_manipulator.real_io.records import load
from mobile_manipulator.perception.rgbd import backproject

frame, meta = load("captures/pose_01/frame_0000.npz")
xyz_camera_m = backproject(frame.depth_m, frame.intrinsics, frame.valid_depth_mask)
if meta and meta["arm"]:
    q_rad = meta["arm"]["feedback"]["joints"]
```

- NPZ 使用 `allow_pickle=False`。每帧有 RGB、光轴 Z 米制深度、有效掩膜、内参、两路源时间戳、光学坐标系、会话和标定标识。新数据还保留两路 CameraInfo 参数及可选原始反馈，`received` 是 SDK 回调在 NUC 上的单调时钟秒。`pose_mm_rad` 与 `tcp_offset_mm_rad` 平移用毫米，旋转用弧度。姿态角顺序及参考系另行核验。旧 demo 的帧仅返回相机数据和 `meta=None`，仅检查帧号缺口，无法识别尾部截断。
- 使用 `records` 检查连续性和有效比例，并检查实物尺度与重复性。有效深度比例和同时间戳都不能证明精度。两台机器的单调时钟不可直接相减。
- 在手眼标定、机械臂时序和目标掩膜来源核实前，保留原始记录。严禁补单位矩阵冒充相机世界位姿或用仿真实例真值填实机目标掩膜。当前无需在 NUC 上运行规划器。
