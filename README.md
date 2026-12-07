# Mobile Manipulator 仿真基础设施

> 2026-12-07 服务器恢复记录：双 RTX 3070 Ti 驱动/NVML 一致，GPU 1 接活动显示。物理与渲染设备现可独立配置；三模式独立诊断及 50 cm RGB-D 启动烟测 PASS。`foundation-pre-rl` 是限定范围收尾基线，结合用户人工抓取确认及历史证据，不代表全历史功能重验；本轮结果见 [运行验收](docs/version_log/FOUNDATION_PRE_RL_RUNTIME_VALIDATION.md)，排障见 [GPU 启动指南](docs/design/ISAAC_GPU_RUNTIME_GUIDE.md)。

本项目基于 Isaac Sim 4.5 / Isaac Lab 2.1.1，用于桌边局部操作、人工构型探索和后续学习研究。当前默认使用 **parallel 平行夹爪**，保留 legacy_g1；已实现真值物理抓取，尚未实现感知抓取规划或强化学习环境。继续使用本仓库，独立 curobo_mapping_demo 不与训练工程直接耦合。

历史静态冻结 `foundation-pre-rl-runtime-pending` 的 72 项离线 PASS、笔记本运行 NOT RUN 仍保留在 [收尾与恢复报告](docs/version_log/FOUNDATION_PRE_RL_FREEZE.md)。本轮后续验证独立记录，不改写当时状态。Foundation 提供机器人、场景、控制、安全监督和 RGB-D；任务/env/PPO 实现属于下一阶段，本轮未开展。既有 `v1.0.0` 标签及 [历史验收](docs/version_log/V1_0_RELEASE.md) 保留。

## 启动

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/mobile_manipulator_gui.py \
  --scene experiment1_table50 \
  --camera-profile real_intrinsics --camera-preview \
  --device cuda:1 --render-gpu 1 --kit_args="--/renderer/multiGpu/enabled=false"
```

上例针对已恢复的双 RTX 3070 Ti 服务器，启动前仍须确认显示/设备索引和无已有实例。笔记本 RTX 2060 用 `--device cpu --render-gpu 0`，双 RTX 3090 按实际索引默认 `--device cuda:0 --render-gpu 0`（这两类主机本轮未重验）；多 GPU GUI 保留单渲染 GPU 参数，按 AGENTS 核对实际宿主。CPU Physics 仍使用 GPU 渲染，不能绕过损坏的驱动环境。严格保持单 Isaac 实例。

服务器 CPU Physics 调试用 `--device cpu --render-gpu 1`；原 Kit activeGpu 写法保留，冲突在启动前报错。`LAUNCH_RUNTIME` 输出实际渲染、multiGpu 和 SimulationContext 设备。

完整用户入口与键位见 [COMMAND.md](COMMAND.md)。Arm 用 Numpad，`S` 切 XYZ/RPY，`Num5` 请求恢复，`Num0`/`Num.` 夹爪闭合/打开，`R` 整场景 Reset。默认 Cartesian 速度 0.10 m/s、30 deg/s；低速探索可用 `--arm-cartesian-speed 0.03 --arm-cartesian-angular-speed-deg-s 10`。

配置唯一默认数据入口为 `mobile_manipulator/config/values/*.yaml`；夹爪选择为 `gripper.yaml: selection.type: parallel`，由 `gripper_cfg.py` 同时供资产和控制读取，修改后重启，不热替换。运行参数与构建期物理参数的区别见 [配置说明](docs/design/PROJECT_CONFIGURATION.md)，不要通过随意修改 YAML 重调 Foundation。

## 当前能力及边界

- 标称全向平面底盘、xArm6，parallel 两平移关节/一个主 Drive/同步约束；独立 Base/Arm/Gripper 输入，G1 外观和纯视觉连杆、麦轮自转。
- `empty`、`tabletop40`、`occlusion40`、`tabletop40_wide`、`occlusion40_wide`、`experiment1_table50` 六个场景；50 cm 是桌板上表面高度，厚 2 cm。
- 红色目标与蓝色遮挡物均有真实刚体碰撞/重力；三个 occlusion 场景的蓝块已动态化，质量 0.216 kg，Reset 恢复两物体。
- Wrist RGB/metric Z-depth、`real_intrinsics` 推荐任务 profile 与随动 preview；`sim_default` 保持历史兼容，`real_extrinsics_candidate` 仍未验证。
- Arm-base Cartesian XYZ/RPY teleop、Quaternion incremental rotation、Differential IK/DLS、joint-limit reject 与 Arm recover/hold。
- Contact observation、CPU callback/GPU contact tensor backend，以及 `manual_safe`、`task`、`legacy` safety profiles。
- CPU/CUDA device 传播、YAML 配置与 Mission01/02 真值抓取入口；Mission03 依赖 legacy_g1 的旧走廊几何，parallel 下明确拒绝。普通遮挡场景 GUI 不受此限制。

Frozen Common Actions：Base=`[vx,vy,wz]`（body frame，m/s、m/s、rad/s）；Arm=`q_cmd[6]`（absolute rad，xarm_joint1…6）；Gripper=`g_cmd∈[0,1]`（0 closed，1 open）。Cartesian teleop 只是人工输入方式。

parallel 是功能性夹爪，不是实测 G2 内部机构。装饰连杆仍有约 6.7–21 mm 的漏碰区域，未新增碰撞代理；G1 旧模型接触下的平行性限制保留。真实相机 D435/D435i 型号与外参待核对，IMU 未使用。RGB-D 已采集，但抓取目标仍用真值；通用自碰撞、实车底盘响应、50 cm 全构型可行性尚未验证。

## 当前状态机与恢复

| 层 | 状态/关键条件 |
|---|---|
| Arm/Gripper ContactSafety | NORMAL → CONTACT_HOLD → RECOVERY_PENDING；危险接触连续清除 0.5 仿真秒且显式 Num5 才恢复；Robot–Object 合法接触不等于危险 Fixture 接触 |
| Arm 执行/Teleop | MOVING/HOLD；IK 不可达、残差或异常步长可单独拒绝，ContactSafety 可能仍为 NORMAL，松键后 Num5 恢复 |
| Base | 独立接触过滤/近场限速，禁止继续压入；不等同 Arm/Gripper 锁，不是全局避障规划 |
| GUI/Runtime/Mission | 命令排队、完成/拒绝、安全代次与任务取消；当前没有统一 RL episode 状态机 |

`R` 重置整场景、命令和安全状态；Num5 不会自动从持续接触中退离。数字小键盘 `/` 的受限人工退离尚未实现，不开放给 Mission/RL。接触后停止不等于执行前全轨迹碰撞检查。遗留问题见 [代办](代办.md)。

## 工程结构

| 路径 | 用途 |
| --- | --- |
| `launch/` | GUI、control CLI 与 Mission 用户入口 |
| `mobile_manipulator/` | config、control、scene、sensors、teleop、tasks |
| `description/` | 模型 source；`runtime/` 为只读 FK/轮心映射/历史几何参考 |
| `assets/` | ignored USD 依赖；旧入口 `mobile_manipulator_v02_collisionfix.usd`，默认平行入口位于 `description/parallel_gripper.usda` |
| `tools/`、`tests/` | 模型流水线、当前与历史独立诊断/回归；保守保留 |
| `generated/` | 可重建运行输出与 evidence，Git ignore；不承载正式运行必需的 source |
| `docs/` | 设计、任务和长期版本记录 |

机器人 USD 引用使用相对路径，几何网格已嵌入资产层；现有 IsaacLab 第三方修改仍依赖本机 `/media/xiangchen/Shared/isaacsim_assets/Assets/Isaac/4.5`，已保存补丁与恢复说明。Git clone 不包含 ignored 资产；必须配合 [收尾报告](docs/version_log/FOUNDATION_PRE_RL_FREEZE.md) 的补充归档恢复。现有 USD 运行不依赖 ROS，重导出才需要 ROS/xArm 模型工作空间。本轮不重建资产，不覆盖旧 raw evidence。

后续先分离仿真核心与 GUI，再以原版 Stable-Baselines3 PPO 为初步后端；当前 SB3 2.9.0 要求 torch≥2.8，而已装 torch 2.7.0，依赖冲突尚待单独解决。没有开始 RL 实现或训练，架构约定见 [审计与研究规划](docs/SIMULATION_AUDIT_AND_RESEARCH_ROADMAP.md)。

## 文档

- [配置与 device](docs/design/CONFIGURATION.md)、[Common Action / Sim2Real](docs/design/SIM2REAL_INTERFACE.md)
- [Arm teleop](docs/design/ARM_TELEOP.md)、[碰撞与安全](docs/design/COLLISION_WORKSPACE.md)
- [Camera](docs/design/CAMERA_INFRASTRUCTURE.md)、[场景](docs/design/SCENE_INFRASTRUCTURE.md)、[视觉基线](docs/design/VISUAL_ENVIRONMENT.md)
- [Ground-truth grasp](docs/tasks/GROUND_TRUTH_GRASP.md)、[Occlusion Scene](docs/tasks/OCCLUSION_SCENE.md)
- [v1.0 release](docs/version_log/V1_0_RELEASE.md)、[开发历史](docs/version_log/DEVELOPMENT_HISTORY.md)
