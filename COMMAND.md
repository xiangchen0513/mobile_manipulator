# 项目操作命令

本文件只列用户直接启动和操作项目的 `launch/` 入口。开发诊断与自动验收入口保留在对应开发文档中。

## 启动 GUI

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/mobile_manipulator_gui.py
```

默认加载 `empty`。tabletop40 场景：

```bash
python launch/mobile_manipulator_gui.py --scene tabletop40
```

默认不创建 Camera sensor。需要实时腕部 Camera 时可打开额外 viewport；主 Perspective viewport 保留：

```bash
python launch/mobile_manipulator_gui.py --scene tabletop40 --camera-preview
```

`--camera-preview` 默认关闭，并自动启用相机。也可显式使用 `--enable_cameras` 创建 sensor、但不打开额外 viewport。profile 默认 `sim_default`；人工 RGB-D 例程支持 `sim_default`、`real_intrinsics`、`real_extrinsics_candidate`。后两者用于真实内参近似和外参候选对照；当前 tabletop40 观察姿态下，`real_intrinsics` 会把 cube 部分裁出画面，任务观察仍使用 `sim_default`。详见 [CAMERA_INFRASTRUCTURE.md](docs/design/CAMERA_INFRASTRUCTURE.md)。

## 人工控制

先启动并保持一个 GUI 实例运行，再从另一终端发送命令。控制入口只在 `launch/control/`：

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/control/send_arm_target.py --deg 2 -94 -2.6 -0.5 97.2 -2.3
python launch/control/send_arm_target.py --home
python launch/control/send_gripper_target.py 1.0  # open
python launch/control/send_gripper_target.py 0.5  # intermediate
python launch/control/send_gripper_target.py 0.0  # closed
python launch/control/send_runtime_command.py reset
```

Arm target 为六关节绝对角，单位 rad；`--deg` 可输入角度。普通开发插值速度默认45°/s，target 可用 `--max-speed-deg-s` 覆盖。夹爪 `g∈[0,1]`，0 closed、1 open。`reset` 与键盘 `R` 相同；`arm_home` 只回机械臂 home，不改变底盘和夹爪。`accepted` 表示命令已接收，不代表运动已完成。键盘底盘操作：`i/,` 前后、`j/l` 转向、`Shift+j/l` 横移、`k/Space` 停止、`r` reset。

## Tutorial missions

每个 mission 独立启动 Isaac Sim。先关闭其他 Isaac 实例，再执行：

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/missions/01_ground_truth_grasp.py
python launch/missions/02_wrist_camera_rgbd.py --camera-profile sim_default --camera-preview
python launch/missions/02_wrist_camera_rgbd.py --camera-profile real_intrinsics --camera-preview
python launch/missions/02_wrist_camera_rgbd.py --camera-profile real_extrinsics_candidate --camera-preview
```

`01_ground_truth_grasp.py` 演示真值抓取；`02_wrist_camera_rgbd.py` 采集腕部 RGB 与米制 depth 并保持窗口供观察。完成后关闭窗口或按 Ctrl+C 退出，再启动其他 Isaac 实例。`real_intrinsics` 默认选择验证过的专用观察姿态（joint5=34°），同时保持已验证的仿真 mount；需要比较姿态时可用 `--observation-pose sim-default` 或 `--observation-pose real-intrinsics`。`real_extrinsics_candidate` 仅用于外参候选诊断。后续 task 推荐显式选择 `real_intrinsics`；全局 Camera 默认仍为 `sim_default`。
