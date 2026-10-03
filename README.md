# 移动机械臂组件

## 1. 概览

本组件用于 **Isaac Sim 4.5 + Isaac Lab 2.1.1** 中的移动机械臂仿真，组合自定义麦克纳姆底盘、xArm6、夹爪和 RealSense D435i 坐标系。夹爪采用官方 xArm G1 geometry，作为真实 G2 的 functional / kinematic surrogate。

`~/isaac/projects/mobile_manipulator` 称为 **MOBILE_MANIPULATOR_ROOT**。它是移动机械臂组件根，不一定是未来整个课题的 workspace root。

当前提供完整机器人模型、六关节绝对位置接口、名义全向底盘控制、连续归一化夹爪位置接口、腕部RGB-D仿真和 GUI 操作通道。任务环境、RL 与 Real backend 仍待后续开发。

## 2. 项目结构

```text
MOBILE_MANIPULATOR_ROOT/
├── AGENTS.md
├── README.md
├── COMMAND.md
├── launch/
│   ├── control/      # 用户人工控制入口
│   └── missions/     # tutorial-style 可视化例程
├── tools/
│   ├── model/
│   ├── diagnostics/
│   └── analysis/
├── tests/
│   └── support/
├── mobile_manipulator/
│   ├── assets/
│   ├── config/
│   ├── control/
│   ├── scene/
│   └── teleop/
├── description/
├── assets/
├── generated/
└── docs/
    ├── design/
    ├── tasks/
    ├── version_log/
    └── ISAAC_SIM_DEVELOPMENT_ROADMAP.md
```

- `launch/`：用户主动运行的稳定入口；普通 Python 程序，不是 ROS2 launch system。人工控制命令位于 `launch/control/`，可视化例程位于 `launch/missions/`。
- `tools/`：模型生成、工程诊断和结果分析工具。
- `tests/`：独立启动的 validation/regression programs，**不是 pytest suite**。
- `mobile_manipulator/`：可复用 Python 实现；asset assembly、控制配置、控制逻辑、场景支持和键盘输入各有职责。
- `description/`：模型源文件、实测数据和仿真假设。
- 根目录 `assets/`：实际 USD 及依赖层；与 Python package 内的 `assets/` 不同。
- `generated/`：生成结果、日志、轨迹、验收数据，以及部分模型流水线会读取的 frame/geometry mapping；不能当作纯缓存清空。
- `docs/`：设计契约、任务说明、开发规划与历史记录。
- `docs/version_log/`：开发历史、阶段记录及实车技术审计。

## 3. 机器人模型

### 3.1 模型组成

Xacro/URDF 按 chassis、xArm6、xArm gripper、RealSense 组件维护，最终导入完整 mobile manipulator USD。运行时整车是 **一个 Articulation**，不是分别创建底盘、机械臂和夹爪 articulation 后再拼接。

fixed-joint 合并后保留 13 个物理刚体和 12 个运动关节；轮心、TCP、相机等 frame 保留，部分 frame 不再是独立刚体。D435i frames 的存在不等于已创建 Camera sensor。

机械安装关系仍由模型定义：

```text
base_link → xarm_link_base
xyz = (0.051, 0, 0.046436) m
rpy = (0, 0, 0) rad
```

wheel joints 为 fixed；当前没有麦轮滚子接触或悬挂模型。这是仿真抽象，不表示真实机器人车轮固定不动。

模型生成仍依赖当前 ROS 环境中的 xArm 描述/mesh；Isaac-specific URDF 使用解析后的 mesh 路径。跨机器迁移需要核对这些依赖，USD 的关联层也应随 `assets/` 一起保留。

### 3.2 质量与惯量

实车名义总质量为 **28.5 kg**。保留 xArm、夹爪、传感器等已声明的 link mass；未逐件建模附件的质量预算集中计入 `base_link`。底盘惯量采用简化 box 估算，不能视为实测惯量。

merge-fixed 后运行时总质量约 **28.500002 kg**。质量预算、隐式质量问题及其解决过程见[开发历史：alpha](docs/version_log/DEVELOPMENT_HISTORY.md#alpha)。

### 3.3 碰撞模型

- 主底盘：box，`0.468 × 0.416 × 0.126 m`。
- 四轮：Cylinder，半径 `0.0753 m`，宽度 `0.042 m`。
- 正式仿真资产：[assets/mobile_manipulator_v02_collisionfix.usd](assets/mobile_manipulator_v02_collisionfix.usd)。

本项目在 Isaac Sim 4.5 的 merge-fixed import 路径中，不能仅依赖 `PhysxMeshMergeCollisionAPI` 使这些 primitive Cube/Cylinder 承重。正式后处理将主底盘 Cube 和四轮 Cylinder 从合并集合排除，并显式 author `PhysicsCollisionAPI`，避免漏碰撞和重复碰撞。

`collisionfix` 名称为保持引用稳定而保留；它是正式模型流水线的一部分。没有新增隐藏支撑，也没有用此后处理重写机械臂碰撞。

## 4. 运动与控制模型

### 4.1 全向底盘

底盘采用 **Nominal holonomic planar base model**。指令为 body-frame `[vx, vy, wz]`，单位 `[m/s, m/s, rad/s]`；坐标约定为 x 向前、y 向左、z 向上。

`PlanarBaseController` 将 body planar command 经 yaw 坐标转换后写入 floating root COM 的 world planar velocity。只覆盖 `vx/vy/wz`，保留 PhysX 的 `vz/wx/wy` 自由响应；它不负责场景材质配置，也不是位置保持器。

正式 planar support 使用一个物理 ground collider，保留 ground visual。四个 fixed-cylinder wheel collider 的有效切向摩擦为 **0**，负责 normal/gravity support、z dynamics、roll/pitch 和接触几何；真实麦轮 planar traction 不由这些圆柱表达。

**零切向摩擦是 simulation abstraction，不是实测的真实车轮摩擦系数。** 名义模型中的精确跟踪不代表真实底盘精度。

正式 command bounds 来自 `mobile_manipulator/config/base_control_cfg.py`：

| 分量 | 范围 | 单位 |
| --- | --- | --- |
| vx | ±1.5 | m/s |
| vy | ±2.0 | m/s |
| wz | ±1.5 | rad/s |

使用 per-axis clamp，不做向量范数缩放。不同 vx/vy 范围是仿真接口设计选择，**不是实车已标定最大速度或 STM32 限幅复刻**。实车 command-to-speed、deadzone、加速、lag/delay、noise、左右差异和 cross coupling 尚未辨识，应在后续 response model 中建模。

### 4.2 xArm6 机械臂

控制接口为 **6-D absolute joint position**：`q_cmd [rad]`，按 `xarm_joint1` 至 `xarm_joint6` 排序。当前不是 torque、velocity 或 Cartesian control。

默认 home 的唯一正式来源是 `mobile_manipulator/config/arm_control_cfg.py`，近似角度为 `[-4°, -94°, -2.6°, -0.5°, 97.2°, -2.3°]`；精确 rad 值不在文档中维护第二份配置。

standalone 初始化和 reset 使用统一生命周期：

```text
sim.reset → explicitly write configured q_init / qd=0
          → PhysX readback verification → same q_init as hold target
```

`ArticulationCfg.init_state` 保留默认状态声明；`arm_state.py` 确保运行时确实应用该状态。实际关节读回用于验证，不反向定义 home。

`stiffness`、`damping`、`effort_limit_sim`、`velocity_limit_sim` 当前均为 `None`，表示继承 authored USD drive。运行时读回数值不作为另一套 Python 参数重复保存。

### 4.3 夹爪——G2 的 G1 功能替代模型

夹爪 action 为连续标量 **g∈[0,1]：0 closed、1 open**。Sim 映射为 `q_driver=0.85×(1−g)` rad；只 command `xarm_drive_joint`，五个 followers 由 PhysX mimic 联动。启动和整机 reset 使用 open（g=1）。

正式 mimic naturalFrequency=400、dampingRatio=1，由 USD postprocess 确定性写入；这是 simulation engineering coupling，不是实机刚度/阻尼。当前 G1 geometry 已接受为 G2 的功能/运动学 surrogate，仅验证 free-space 控制；不宣称 accurate G2 contact geometry 或抓取性能。

## 5. 配置与事实来源

| Information | Source of truth |
| --- | --- |
| geometry / mount / joint origin / mass / inertia | Xacro / URDF / USD；测量与假设见 `description/` |
| Isaac robot asset assembly | [mobile_manipulator/assets/mobile_manipulator_cfg.py](mobile_manipulator/assets/mobile_manipulator_cfg.py) |
| arm home / actuator override policy | [mobile_manipulator/config/arm_control_cfg.py](mobile_manipulator/config/arm_control_cfg.py) |
| base command bounds | [mobile_manipulator/config/base_control_cfg.py](mobile_manipulator/config/base_control_cfg.py) |
| gripper mapping / reset / mimic engineering settings | [mobile_manipulator/config/gripper_control_cfg.py](mobile_manipulator/config/gripper_control_cfg.py) |
| component paths | [mobile_manipulator/project_paths.py](mobile_manipulator/project_paths.py) |
| planar base controller | [mobile_manipulator/control/planar_base.py](mobile_manipulator/control/planar_base.py) |
| arm initialization/reset | [mobile_manipulator/control/arm_state.py](mobile_manipulator/control/arm_state.py) |
| ground/wheel planar support abstraction | [mobile_manipulator/scene/planar_support.py](mobile_manipulator/scene/planar_support.py) |

asset cfg 负责组装机器人，control config 负责如何使用它；不要把 mount xyz/rpy、mass、inertia 或 collision geometry 复制到 control config。未来 action interface 应复用同一配置，当前未实现 RL ActionTerm。

## 6. 当前状态

| 项目 | 当前状态 |
| --- | --- |
| Model / collision / normal support | 已验证；通过 alpha C1/C2 对应范围的验收 |
| Planar base beta2 | **PASS**，十项独立回归通过 |
| xArm6 absolute position interface | 已实现 |
| nonzero-home beta1 platform acceptance | **PASS**：初始化、startup安全、position-based settling、steady hold和全部五阶段通过；采用当前home的冻结回归范围 |
| GUI teleop | 可用；base keyboard、arm/gripper runtime、统一reset及共存smoke通过 |
| Gripper free-space position control | **PASS**（Beta3）；GUI/runtime 可控制，G1 geometry 作为 G2 functional surrogate |
| Camera simulation | C1腕部RGB/Z-depth、K、pose、arm/base随动与reset已验证；`sim_default` 为回归基线，`real_intrinsics` 配合专用观察姿态可完整观察目标并推荐后续 task 显式使用，`real_extrinsics_candidate` 仅诊断 |
| Scene infrastructure | `empty`（默认）/`tabletop40`；`occlusion40` 复用 40 cm桌与dynamic target，追加一个固定 occluder |
| Ground-truth grasp mission | **C2 PASS**：tabletop40 5 cm dynamic cube，真实双指PhysX接触，三轮 reset/repeat 抬升验收 |
| Visual environment baseline | **C2.5 PASS**：固定 lighting/material/RTX performance，real_intrinsics + 推荐观察姿态，clean RGB/Z-depth，无人工 noise/randomization |
| Deterministic occlusion scene | **C3 PASS**：occlusion40 固定 cuboid 明显部分遮挡 target，原 C2 finger corridor BLOCKED，reset 与 tabletop40/Camera 回归通过；无恢复策略 |
| Task environment / RL | TODO |
| Sim2Real interface | [最小接口契约已冻结](docs/design/SIM2REAL_INTERFACE.md)：actions、arm q state及camera/reset语义边界；实机映射/响应仍待验证 |

Base、Arm、Gripper 三个 common action 已冻结，基础执行接口阶段完成；不代表精确实机动态或接触抓取已验证。

当前证据：[alpha acceptance](generated/v02_alpha_acceptance.json)、[beta1 acceptance](generated/beta1_acceptance.json)、[beta2 acceptance](generated/beta2_acceptance.json)、[beta3 acceptance](generated/beta3_acceptance.json)。

当前beta1采用[分阶段平台验收](docs/version_log/BETA1_ACCEPTANCE_REDESIGN.md)：startup 2.9064°仍超过旧zero-home参考1.3843°，但不再等同于持续hold失败；return-home的7.5214° overshoot仍作为限制保留。PASS不代表实机动态一致、最终抓取精度，或所有姿态/载荷/碰撞场景均已验证。

## 7. 运行

在本机桌面会话中启动 GUI：

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python launch/mobile_manipulator_gui.py
```

GUI 支持 `--device cpu / cuda / cuda:N`；默认保留 CPU physics，dt=1/120 s。CPU physics 模式下 RTX 渲染仍使用 GPU。当前 RTX2060 6GB / 约16GB RAM 笔记本的 GUI、Camera preview、manual teleop 和 scene development 推荐显式 `--device cpu`；服务器及后续 Isaac Lab 训练保留 CUDA 路线，simulation 与 policy 应共用同一 CUDA device，当前没有实现 RL。点击 viewport 后按住 movement key 运动，松开停止；`k / Space` 停止，`r` 恢复 robot/scene 初始 state。调速每次 key press 执行一次。

完整键位和其他操作命令见 [COMMAND.md](COMMAND.md)。GUI FPS 与物理/控制正确性应分别判断；GUI smoke 不替代正式 acceptance。

## 8. 项目文档

- [COMMAND.md](COMMAND.md)：当前操作命令。
- [CONFIGURATION.md](docs/design/CONFIGURATION.md)：CPU/CUDA device、配置来源与 CLI 优先级、框架默认和服务器迁移原则。
- [SCENE_INFRASTRUCTURE.md](docs/design/SCENE_INFRASTRUCTURE.md)：Robot / Scene / Task 分层、empty/tabletop40 与暂定几何。
- [VISUAL_ENVIRONMENT.md](docs/design/VISUAL_ENVIRONMENT.md)：C2.5 固定灯光、材质、渲染和 clean RGB/Depth 基线。
- [CAMERA_INFRASTRUCTURE.md](docs/design/CAMERA_INFRASTRUCTURE.md)：腕部 RGB-D 配置、坐标系、depth 语义和验证。
- [SIM2REAL_INTERFACE.md](docs/design/SIM2REAL_INTERFACE.md)：Foundation Control 完成后的最小 Sim2Real 语义契约与实机待验证项。
- [GROUND_TRUTH_GRASP.md](docs/tasks/GROUND_TRUTH_GRASP.md)：C2 ground-truth 抓取流程、成功条件与验证结果。
- [OCCLUSION_SCENE.md](docs/tasks/OCCLUSION_SCENE.md)：C3 固定部分遮挡、原 C2 manipulation corridor 阻挡与验证范围。
- [COLLISION_WORKSPACE.md](docs/design/COLLISION_WORKSPACE.md)：C3.5 collider/工作空间；C3.6 首次接触、过滤与退离；C3.7 safety profiles、wide table 与 RL-ready 碰撞信号。
- [ISAAC_SIM_DEVELOPMENT_ROADMAP.md](docs/ISAAC_SIM_DEVELOPMENT_ROADMAP.md)：未来开发规划；其中早期 `scripts/` 目录建议属于旧规划，当前布局以本 README 为准。
- [DEVELOPMENT_HISTORY.md](docs/version_log/DEVELOPMENT_HISTORY.md)：模型、控制、失败诊断和结构演进历史。
- [STM32_BASE_CONTROL_AUDIT.md](docs/version_log/STM32_BASE_CONTROL_AUDIT.md)：真实底盘软件/控制链审计，供后续 Sim2Real 参考。
- [stm32_base_control_audit.json](docs/version_log/stm32_base_control_audit.json)：对应的机器可读审计证据。

机械臂 Numpad Cartesian XYZ/RPY 与 Gripper 人工遥控见 [ARM_TELEOP.md](docs/design/ARM_TELEOP.md)。
