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

有桌面场景的人工驾驶默认使用 contact-aware safety：允许首次真实 contact，随后阻止继续压入并允许反向退离。接近 collider 时自动限速。`--base-safety-mode legacy` 可显式启用旧固定前沿 guard，仅用于 debug/历史回归；它不代表正式桌边工作空间。

默认不创建 Camera sensor。需要实时腕部 Camera 时可打开额外 viewport；主 Perspective viewport 保留：

```bash
python launch/mobile_manipulator_gui.py --scene tabletop40 --camera-preview
```

`--camera-preview` 默认关闭，并自动启用相机。也可显式使用 `--enable_cameras` 创建 sensor、但不打开额外 viewport。profile 默认 `sim_default`；人工 RGB-D 例程支持 `sim_default`、`real_intrinsics`、`real_extrinsics_candidate`。`real_intrinsics` 配合专用观察姿态（joint5=34°）可完整观察目标，是推荐 task camera profile；`sim_default` 保持 C1 regression baseline，`real_extrinsics_candidate` 仅用于外参候选诊断。详见 [CAMERA_INFRASTRUCTURE.md](docs/design/CAMERA_INFRASTRUCTURE.md)。

## 人工控制

先启动并保持一个 GUI 实例运行，再从另一终端发送命令。控制入口只在 `launch/control/`：

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/control/send_arm_target.py --deg 2 -94 -2.6 -0.5 97.2 -2.3
python launch/control/send_arm_target.py --home
python launch/control/send_arm_target.py --observation
python launch/control/send_gripper_target.py 1.0  # open
python launch/control/send_gripper_target.py 0.5  # intermediate
python launch/control/send_gripper_target.py 0.0  # closed
python launch/control/send_runtime_command.py reset
python launch/control/send_runtime_command.py base --vx 0.05 --duration 2
python launch/control/send_runtime_command.py base --vx -0.05 --duration 2  # retreat
python launch/control/send_runtime_command.py base --vy 0.05 --duration 2
python launch/control/send_runtime_command.py base --wz 0.05 --duration 2
python launch/control/send_runtime_command.py stop
```

`base` 使用 body-frame `[vx, vy, wz]`，单位 m/s、m/s、rad/s，与键盘共用 runtime safety。`--duration` 是现实时间 lease，默认 0.5 s、最长 5 s；到期停止，继续驾驶需要续发。`stop`、键盘停止、焦点切换和 reset 清除 lease；键盘运动接管底盘。contact 后反向退离仍允许，实际应用速度可能因接近限速或接触过滤而低于请求值。

Arm target 为六关节绝对角，单位 rad；`--deg` 可输入角度。普通开发插值速度默认45°/s，target 可用 `--max-speed-deg-s` 覆盖。夹爪 `g∈[0,1]`，0 closed、1 open。`reset` 与键盘 `R` 相同；`arm_home` 只回机械臂 home，不改变底盘和夹爪。`accepted` 表示命令已接收，不代表运动已完成。键盘底盘操作：`i/,` 前后、`j/l` 转向、`Shift+j/l` 横移、`k/Space` 停止、`r` reset。

`--observation` 使用推荐的 real_intrinsics 观察位姿，仅发送机械臂目标，不移动底盘或夹爪，也不切换 Camera profile。

## Tutorial missions

每个 mission 独立启动 Isaac Sim。先关闭其他 Isaac 实例，再执行：

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/missions/01_ground_truth_grasp.py
python launch/missions/02_ground_truth_grasp_rgbd.py --camera-preview
python launch/missions/03_occlusion_scene.py
```

`01_ground_truth_grasp.py` 是基础真值抓取；`02_ground_truth_grasp_rgbd.py` 默认使用 `real_intrinsics` wrist Camera 和推荐观察姿态，保持抬高的相机以 0.4 m/s 巡航前进、桌边减速，到位后直接从 observation 进入同一套真值抓取，不回 home。保存 before/after RGB、metric Depth、Camera 信息和共享抓取结果。推荐带 `--camera-preview` 运行；完成后保持窗口供观察。关闭窗口或 Ctrl+C 并确认进程完全退出，再启动下一个例程。Camera 全局默认仍为 `sim_default`。

`03_occlusion_scene.py` 加载固定 `occlusion40`，自动启用 `real_intrinsics`、推荐观察姿态和现有 camera preview，保存 RGB/Depth 与场景几何检查结果后保留窗口供观察。它不移动底盘、不执行抓取或自动解决遮挡。详情见 [OCCLUSION_SCENE.md](docs/tasks/OCCLUSION_SCENE.md)。本机严格只运行一个 Isaac Sim；启动下一例程前确认上一进程完全退出。
