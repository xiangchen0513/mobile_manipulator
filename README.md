# Mobile Manipulator Simulation Infrastructure v1.0

本项目是 Isaac Sim 4.5 / Isaac Lab 2.1.1 的移动机械臂仿真基础设施，用于场景开发、人工构型探索与 RL-ready state/action 接口验证。v1.0 不包含 RL、自动抓取规划或自动底盘 reposition。发布验收、历史证据归档及已知限制见 [V1_0_RELEASE.md](docs/version_log/V1_0_RELEASE.md)；计划 Git tag 为 `v1.0.0`，本轮不自动提交或打 tag。

## 启动

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/mobile_manipulator_gui.py \
  --scene occlusion40_wide \
  --camera-profile real_intrinsics --camera-preview \
  --device cpu
```

当前 RTX 2060 6GB Laptop 的 GUI、Camera preview、manual teleop 和场景开发推荐显式 `--device cpu`。CPU physics 仍会使用 GPU RTX rendering；它不是 CPU-only Isaac Sim。本机 headless、无 Camera 的轻量 CUDA 接触诊断已通过。GPU/server 使用 `--device cuda:N`，未来训练建议 simulation 与 policy 位于同一 device；当前没有训练实现。运行时严格保持单 Isaac Sim 实例。

完整用户入口与键位见 [COMMAND.md](COMMAND.md)。底盘保留原键位与 Shift holonomic 控制；Arm 用 Numpad，`S` 切 XYZ/RPY，`Num5` 为 Arm-only recover/hold，`Num0`/`Num.` 为夹爪闭合/打开，`R` 为 whole scene reset。默认 Cartesian 速度为 0.10 m/s、30 deg/s；桌边精细操作可用 `--arm-cartesian-speed 0.03 --arm-cartesian-angular-speed-deg-s 10`。

## v1.0 能力

- 移动底盘、xArm6 与 PhysX mimic gripper，独立 Base/Arm/Gripper 输入。
- `tabletop40`、`occlusion40`、`tabletop40_wide`、`occlusion40_wide` named scenes。
- Wrist RGB/metric Z-depth、`real_intrinsics` 推荐任务 profile 与随动 preview；`sim_default` 保持历史兼容，`real_extrinsics_candidate` 仍未验证。
- Arm-base Cartesian XYZ/RPY teleop、Quaternion incremental rotation、Differential IK/DLS、joint-limit reject 与 Arm recover/hold。
- Contact observation、CPU callback/GPU contact tensor backend，以及 `manual_safe`、`task`、`legacy` safety profiles。
- CPU/CUDA device 传播、按领域的配置与正式 Mission 01/02/03 回归入口。

Frozen Common Actions：Base=`[vx,vy,wz]`（body frame，m/s、m/s、rad/s）；Arm=`q_cmd[6]`（absolute rad，xarm_joint1…6）；Gripper=`g_cmd∈[0,1]`（0 closed，1 open）。Cartesian teleop 只是人工输入方式。

夹爪使用 G1 geometry 作为 G2 functional/kinematic surrogate。真实腕部相机为 Intel RealSense D435/D435i（实物型号待确认，当前仅使用 RGB-D）；正式资产仍沿用 D435i frame 名称，IMU 未使用。真实 base max/deadzone、真实外参、general self-collision 与 Laptop CUDA GUI+Camera 的高负载稳定性均尚未验证。

## 工程结构

| 路径 | 用途 |
| --- | --- |
| `launch/` | GUI、control CLI 与 Mission 用户入口 |
| `mobile_manipulator/` | config、control、scene、sensors、teleop、tasks |
| `description/` | 模型 source；`runtime/` 为只读 FK/轮心映射/历史几何参考 |
| `assets/` | 模型流水线输出 USD 及依赖；正式资产为 `mobile_manipulator_v02_collisionfix.usd` |
| `tools/`、`tests/` | 模型流水线、当前与历史独立诊断/回归；保守保留 |
| `generated/` | 可重建运行输出与 evidence，Git ignore；不承载正式运行必需的 source |
| `docs/` | 设计、任务和长期版本记录 |

正式运行不读取机器专属绝对路径。资产目录当前作为 ignored build output 保留；使用现有 USD 的运行不依赖 ROS 安装。重新导出模型需要 ROS/xArm source 工作空间，不是 GUI 的启动步骤。本轮不修改或重新导出资产。历史 raw evidence 已归档到仓库外，文档里的原路径可在 archive manifest 中定位；重要结论保留为 Markdown，见 release 记录。

## 文档

- [配置与 device](docs/design/CONFIGURATION.md)、[Common Action / Sim2Real](docs/design/SIM2REAL_INTERFACE.md)
- [Arm teleop](docs/design/ARM_TELEOP.md)、[碰撞与安全](docs/design/COLLISION_WORKSPACE.md)
- [Camera](docs/design/CAMERA_INFRASTRUCTURE.md)、[场景](docs/design/SCENE_INFRASTRUCTURE.md)、[视觉基线](docs/design/VISUAL_ENVIRONMENT.md)
- [Ground-truth grasp](docs/tasks/GROUND_TRUTH_GRASP.md)、[Occlusion Scene](docs/tasks/OCCLUSION_SCENE.md)
- [v1.0 release](docs/version_log/V1_0_RELEASE.md)、[开发历史](docs/version_log/DEVELOPMENT_HISTORY.md)
