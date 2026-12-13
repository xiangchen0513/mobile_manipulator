# Beta1 nonzero-home hold diagnostic / Sim–Real arm interface audit

日期：2026-09-27。组件根：`MOBILE_MANIPULATOR_ROOT`。本轮为独立诊断，正式 beta1 acceptance 仍为 false、beta2 仍为 true，未重写任何 gate。

## 1. 结论与证据边界

**分类 F（mixed）：落地激励引起的启动瞬态 + 衰减振荡 + zero-home 历史 gate 的适用范围变化。**

原 beta1 的 joint3 **2.9064376°** 在第 **14 步 / 0.116667 s** 出现。它在第 7 步落地冲量之后增长，0.158333 s 后持续小于旧 gate，0.25 s 后持续小于 0.2°；末 1 s mean absolute error 只有 0.067428°。新诊断复现的 q/dq 与旧 beta1 NPZ 逐元素一致。

相同非零 home 在自然落地后重新施加 q/qd/target，峰值降为 0.105340°。正式 planar support 的 zero/nonzero A/B 也表明构型会显著改变 transient。证据支持落地与构型相关的动态响应，不能只称作“重力静态误差变大”。响应有多次正负超调，但尚未辨识 damping ratio，也没有证据认定必须调 gain。

初始化 state/target 正确；没有 arm-ground 接触、倾覆、NaN/Inf 或有效运行中的 PhysX Error/Fatal。**无法直接证明真实 drive effort saturation，也不能完全排除短时限力参与 transient。** 实测 projected joint force 与 Lab 的 estimated torque 含义不同，详见第 6 节。

另外，稳态 PhysX qd 与采样 q 的差分存在显著差异。它没有造成持续 position drift，但不能把此结果写成“稳态物理速度为零”或已完整解释 solver 内部行为。

## 2. 真实控制栈：项目与官方代码的边界

```text
测试 / 未来 task 给出 q_cmd[6]（absolute rad）
  ↓ 项目代码：ARM_CONTROL_CFG、MOBILE_MANIPULATOR_CFG、测试目标
  ↓ 项目 helper：apply_configured_arm_initial_state（仅 init/reset）
  ↓ 官方 Isaac Lab Articulation API / ArticulationData
  ↓ 官方 ImplicitActuator + PhysX tensor target 写入
  ↓ authored USD acceleration drive，经 PhysX 求解
```

| 层 | 本机源码 / 关键函数 | 实际职责 |
| --- | --- | --- |
| 项目配置 | [arm_control_cfg.py](../../mobile_manipulator/config/arm_control_cfg.py)、[asset cfg](../../mobile_manipulator/assets/mobile_manipulator_cfg.py) | 六轴顺序、home、None 继承策略、Articulation/actuator 组装 |
| 项目初始化 | [arm_state.py](../../mobile_manipulator/control/arm_state.py) `apply_configured_arm_initial_state()` | 按名称取 indices，显式写 q/qd=0，PhysX readback，验证并 flush 同一 hold target |
| 项目测试 | [test_arm_position_control.py](../../tests/test_arm_position_control.py) `run_phase()` | hold 和 q_home+delta 目标、采样、门限；没有自写 servo PID |
| 官方 Articulation | [articulation.py](../../../../IsaacLab/source/isaaclab/isaaclab/assets/articulation/articulation.py) | `set_joint_position_target`（约 L935）、`write_data_to_sim`（L174）、`write_joint_state_to_sim`（L485）、`_process_actuators_cfg`（L1377）、`_apply_actuator_model`（L1512） |
| 官方数据对象 | [articulation_data.py](../../../../IsaacLab/source/isaaclab/isaaclab/assets/articulation/articulation_data.py) | `Articulation.data.*`，带时间戳的 runtime 状态与 target/诊断 buffer |
| 官方 actuator | [actuator_pd.py](../../../../IsaacLab/source/isaaclab/isaaclab/actuators/actuator_pd.py) `ImplicitActuator.compute()` | 原样返回 position/velocity/feed-forward action；另计算近似 torque 用于记录 |
| 官方参数解析 | [actuator_base.py](../../../../IsaacLab/source/isaaclab/isaaclab/actuators/actuator_base.py) `_parse_joint_parameter()` | cfg=None 时取初始化读回的默认值 |
| 仿真器 | USD angular drive + PhysX | 在物理求解器内实现 implicit drive；不是我们的 Python PID，也不是实机控制箱固件 |

`set_joint_position_target()` 只赋值 `joint_pos_target` buffer，不会立即驱动物理。`write_data_to_sim()` 调 `_apply_actuator_model()`，随后调用 PhysX view 的 `set_dof_actuation_forces`、`set_dof_position_targets`、`set_dof_velocity_targets`。

ImplicitActuator 的 `compute()` 没有将估算 torque 替换为本项目实际控制 action。它返回原 action，位置/速度目标交给 PhysX；`computed_effort = Kp*error + Kd*velocity_error + feedforward` 和 `_clip_effort()` 只是该层的估算记录。不能因为数据字段叫 `applied_torque` 就当成真实 motor torque。

`write_joint_state_to_sim()` 调 position/velocity writers，更新 data buffers 并写 `set_dof_positions/velocities`；它是官方 reset/state API，不是运动跟踪指令。我们的 helper 在 physics handle 初始化后调用，并验证 actual/target。

`_process_actuators_cfg()` 从 `default_joint_stiffness/damping`、joint effort/velocity limits 构造 actuator；这些默认值在初始化时由 PhysX view 读取。None 因此保留 authored USD 导入后的 runtime 值，再写回 solver。`effort_limit_sim=None` 对 implicit 与 explicit actuator 的默认语义不同，本项目是 implicit，不能套用 explicit 默认大力限。

### Target preprocessing / limit 审计

本路径没有隐藏的 position target clip、默认 home offset 或归一化。set-target → implicit compute → PhysX position target 的数值一致。本轮 pre-step target 最大误差为 0，velocity target=0、feed-forward effort=0。PhysX 自身仍有 joint position/velocity/maxForce 约束；正式 beta1 还对测试目标检查 0.05 rad 的限位余量。`soft_joint_pos_limit_factor=1.0` 是 limits 数据配置，不是这里的自动 action clamp。

没有调用 `JointPositionAction`；不能把它的 default-offset 规则套进当前接口。未来若引入 action term，必须重新核对 offset/clamp 语义。

本机 `IsaacLab/VERSION=2.1.1`，实际 Python module 来自上述本地 source；pip distribution metadata 为 `isaaclab 0.41.3`，两种版本标识分别记录，不混写。参考仓库 commit/hash 见 [source_audit.json](../../generated/arm_hold_diagnostic/source_audit.json)。

## 3. xArm ROS2 / Python SDK 源码核对

### 3.1 xarm_ros2

- [xarm6_controllers.yaml](../../../../reference/xarm_ros2/xarm_controller/config/xarm6_controllers.yaml)：`xarm6_traj_controller` 类型为 `joint_trajectory_controller/JointTrajectoryController`；joints 顺序为 joint1…joint6；command/state interfaces 包含 position、velocity，manager 150 Hz，open_loop_control=true。
- [xarm6.ros2_control.xacro](../../../../reference/xarm_ros2/xarm_description/urdf/xarm6/xarm6.ros2_control.xacro)：六个 `${prefix}jointN` 按序声明，硬件 `dof=6`；本项目的 `xarm_` 是命名前缀，不改变物理轴顺序。
- [uf_robot_system_hardware.cpp](../../../../reference/xarm_ros2/xarm_controller/src/hardware/uf_robot_system_hardware.cpp)：export command/state interfaces 按 `info_.joints` 顺序；位置分支将 `position_cmds_` 转为 `cmds_float_`，直接调用 `set_servo_angle_j(cmds_float_,0,0,0)`。当命令改变或距上次写入超过 1 s 时发送；不是“每个 manager tick 都必定发包”。
- 同一 hardware 的 `velocity_control_` 选择速度分支 `vc_set_joint_velocity`；位置分支 activate 为 SERVO mode。controller YAML 中列出 velocity interface 不表示当前硬件同时执行两种控制。
- [xarm_driver.cpp](../../../../reference/xarm_ros2/xarm_api/src/xarm_driver.cpp) 创建 `XArmAPI(..., true /*is_radian*/, ...)`；读回 joint states 后直接赋给 ROS state，未做 degree 转换。
- 本地 MoveIt launch 使用 `..._traj_controller/follow_joint_trajectory`，MoveIt Servo config 使用 `trajectory_msgs/JointTrajectory`、publish_joint_positions=true。典型消息为 `JointTrajectory` / `JointTrajectoryPoint`，以及 `control_msgs/action/FollowJointTrajectory`；joint_names 指定数组顺序，positions 是相对于关节零点的绝对角，revolute 单位 rad，velocity 为 rad/s，time_from_start 是轨迹时间。

单位和零点语义另核对本机 `/opt/ros/humble/share/trajectory_msgs/msg/JointTrajectoryPoint.msg`。trajectory 的时间/插值属于执行路径，不应假定单个 q_cmd 已完整定义运动过程。

直接 ROS service [MoveJoint.srv](../../../../reference/xarm_ros2/xarm_msgs/srv/MoveJoint.srv) 包含 angles、speed、acc、mvtime，以及对规划运动有效的 wait/timeout/radius/relative。driver service 将它们转给 SDK；这与 ros2_control trajectory 路径是两种入口。

### 3.2 xArm Python SDK

核对 [wrapper/xarm_api.py](../../../../reference/xArm-Python-SDK/xarm/wrapper/xarm_api.py) 与 [x3/xarm.py](../../../../reference/xArm-Python-SDK/xarm/x3/xarm.py)：

| API | 语义 | 附加参数 / 边界 |
| --- | --- | --- |
| `set_servo_angle()` | 默认 relative=False，进入 `_set_servo_angle_absolute()`；支持单轴或全轴 | `is_radian=True` 明确使用 rad；speed、mvacc、wait、timeout、radius 影响执行/等待/融合；relative=True 是另一种语义 |
| `set_servo_angle_j()` | servo mode 1 的关节目标，执行最新指令；将角列表转 rad 后直接传 `move_servoj`，不加 actual/home offset | xArm6 用前六轴，内部补成七轴协议数组；speed/mvacc/mvtime 在 wrapper 中标为 reserved，不能当已保证生效的速度规划参数 |

SDK 默认 unit 可由实例决定，默认构造通常为 degree，未来 backend 必须显式指定 `is_radian=True`。两条路径都检查 joint range，错误返回码需处理；本轮没有连接真实机器人，也没有验证传输延迟、伺服带宽或跟踪性能。

### 3.3 Common Arm Action Contract：YES

继续采用 `q_cmd ∈ R^6`，**absolute joint position、rad、physical joint1…joint6**；仿真命名为 `xarm_joint1…6`，real backend 负责实际 prefix/name 映射。有效命令还必须位于共同允许的关节范围内，不能把 R^6 理解为无限物理范围。

这是当前 sim target 与官方 real position 路径共同支持的语义，未发现实质冲突。torque 会引入另一层动力学/伺服研究；velocity 需要另定义积分和保持行为；Cartesian pose 需要 IK、坐标系、冗余/奇异性约定；复制 SDK 函数签名会把 wait/radius/mode 等后端细节带入 policy action。

```text
Policy / task → common q_cmd[6] contract
                    ├─ future Sim backend → Isaac Articulation targets
                    └─ future Real backend → SDK servo / ROS2 trajectory
```

这是命令语义对齐，不保证两个 backend 动态响应相同。发送频率、插值/限速、超时、错误处理、状态时间戳和 reset 语义仍需后续完整 contract 定义。实机 reset 不能模仿仿真瞬移。本轮没有创建 adapter/interface 或实现新的控制器。

## 4. 实验设计和数据说明

入口：[diagnose_arm_hold_response.py](../../tools/diagnostics/diagnose_arm_hold_response.py)。输出：[arm_hold_diagnostic/](../../generated/arm_hold_diagnostic)。每个 case 独立 AppLauncher 进程，CPU、dt=1/120 s、正式 collisionfix、原 drive、floating root、原 placement z=0.03 m，hold 600 steps / 5 s。

| Case | 用途 / 唯一有意差异 |
| --- | --- |
| nonzero_planar | 主实验：当前 home + 正式 single-ground/zero tangential friction support |
| zero_planar | 同一 setup，以 frozen dataclass 的 diagnostic override 使用六维零位；不改配置文件 |
| nonzero_beta1 | 精确复现当前 beta1：其源码没有调用 planar_support，仍是原双 ground/摩擦；此项明确作为诊断对照 |
| nonzero_settled | 先按主实验自然落地 600 步，再只用同一 helper 重施 arm q/qd/target；root 保留自然状态，额外记录 600 步 |
| nonzero_no_gravity | 最后执行的可选对照：独立 SimulationCfg 中 gravity=(0,0,0)，其他设置保留；不落地，不作为正常性能结果 |

所有实验均不发 base planar velocity command，与 beta1 arm hold 的 floating-root 语义一致；未固定底座。主实验和 zero A/B 使用正式 planar support。需要区分它与 GUI/beta2 每步施加 zero planar command 的路径。

NPZ 保存 601 个 state samples（含 t=0）及 600 个 pre-step samples：q、qd、error_rad、target、PhysX target readback、root xyz/quaternion/velocity、arm collision mesh 最低高度、normal impulse、pre-step estimated/clipped effort 和 projected joint force。JSON 保存 runtime limits/gains、初始化验证、接触事件和配置；`analysis.json` 包含六轴全部指标及日志分类。

error 定义为 actual−target；max deviation 另对 q(0) 计算。误差统计以 double 精度后处理，因此 2.9064376° 可能显示为 2.9064378°，原始 float32 q/dq 与历史完全相同。tail 使用 t≥4 s / t≥3 s，分别 121/241 样本。

settling 定义：第一次进入严格绝对误差 band，并在剩余全部采样中保持，且至少剩 0.5 s。另记录 peak 后首次进入 band；二者不能混用。±1°、±0.5°、±0.2° 只是诊断候选 band，没有变成正式 gate。extrema 用 0.02° prominence 排除数值小抖动，不是性能门限。

![Six-joint error](../../generated/arm_hold_diagnostic/joint_error_vs_time.png)

![Joint3 transient](../../generated/arm_hold_diagnostic/joint3_response.png)

## 5. 结果

### 5.1 当前 runtime actuator 和限位

`ImplicitActuator`，USD drive type=`acceleration`；六轴 runtime stiffness=35809.86328125、damping=57.2957801819；maxForce=[50,50,32,32,32,20]，velocity limit 各 3.139999866 rad/s。来源为本轮 `root_physx_view.get_dof_stiffnesses/dampings/max_forces/max_velocities()`，未照抄旧文档。

USD source 本轮同时读取：angular stiffness=625、damping=1、maxForce 各轴如上，USD maxJointVelocity≈179.908737 degree/s，drive targetPosition 原文本为 0；runtime hold target 由 helper 覆盖成当前 q_init。四项 config=None 的继承语义不意味着 runtime target 必须继续为 authored 0。

转换后的 runtime gain 与 USD 文本不同，不应直接复制数值作为新 gain。USD 另有 jointFriction=1、armature=0、enableProjection=False；joint friction 与 wheel-ground friction 是不同属性，本轮均不修改。

| Joint | q_init rad（deg） | lower / upper rad | 到 lower / upper 的余量 rad |
| --- | --- | --- | --- |
| 1 | -0.069813170 (-4.000°) | -6.283185 / 6.283185 | 6.213372 / 6.352999 |
| 2 | -1.640609497 (-94.000°) | -2.059000 / 2.094400 | 0.418391 / 3.735009 |
| 3 | -0.045378561 (-2.600°) | -3.927000 / 0.191980 | 3.881621 / 0.237359 |
| 4 | -0.008726646 (-0.500°) | -6.283185 / 6.283185 | 6.274459 / 6.291912 |
| 5 | 1.696460033 (97.200°) | -1.692970 / 3.141593 | 3.389430 / 1.445133 |
| 6 | -0.040142573 (-2.300°) | -6.283185 / 6.283185 | 6.243043 / 6.323328 |

### 5.2 Joint3：解释原 2.9064° 的精确复现

| Metric | beta1 原场景复现 | 主实验 formal planar support |
| --- | --- | --- |
| Peak absolute error | 2.9064378° | 2.9272427° |
| Peak step / time | 14 / 0.116667 s | 14 / 0.116667 s |
| 持续 abs(error) < 1.3842806° | 0.158333 s | 0.158333 s |
| 持续 abs(error) < 1.0000000° | 0.166667 s | 0.166667 s |
| 持续 abs(error) < 0.5000000° | 0.166667 s | 0.166667 s |
| 持续 abs(error) < 0.2000000° | 0.250000 s | 0.250000 s |
| Final signed error | 0.0674268° | 0.0674863° |
| Max abs(qd) | 2.546296 rad/s | 2.563411 rad/s |
| Last 1s mean_abs_deg | 0.06742823° | 0.06749157° |
| Last 1s max_abs_deg | 0.06746690° | 0.06750063° |
| Last 1s rms_deg | 0.06742823° | 0.06749157° |
| Last 2s mean_abs_deg | 0.06742822° | 0.06749174° |
| Last 2s max_abs_deg | 0.06746690° | 0.06750511° |
| Last 2s rms_deg | 0.06742822° | 0.06749174° |

第 7 步 t=0.058333 s 出现有效 ground normal impulse≈15.438989 N·s，joint3 qd 达 2.546296 rad/s；之前六步 position error=0。第 14 步达到正峰；第 22 步为 -0.398898°，第 27 步回到 +0.452054°，随后继续衰减。**有 repeated overshoot，位置振荡衰减，没有持续 2.9° steady-state error。**

进入 0.2° 的首次时间是 0.175 s，但随后超出；持续保持时间为 0.25 s。0.1/0.2/0.5/1/2/5 s 的 signed error 分别为约 2.606061、-0.064529、0.063334、0.067429、0.067418、0.067427°。

### 5.3 六轴比较

下表为 nonzero_beta1 精确复现；主实验及其他 case 的同类完整指标见 analysis.json。

| Joint | peak ° | peak step / s | last 1s mean / max / RMS ° | max abs(qd) rad/s | settle 1° / 0.5° / 0.2° s |
| --- | ---: | --- | --- | ---: | --- |
| xarm_joint1 | 0.025493 | 14 / 0.116667 | 0.000047 / 0.000077 / 0.000048 | 0.073116 | 0.000000 / 0.000000 / 0.000000 |
| xarm_joint2 | 0.823120 | 8 / 0.066667 | 0.045588 / 0.045687 / 0.045588 | 2.261269 | 0.000000 / 0.083333 / 0.200000 |
| xarm_joint3 | 2.906438 | 14 / 0.116667 | 0.067428 / 0.067467 / 0.067428 | 2.546296 | 0.166667 / 0.166667 / 0.250000 |
| xarm_joint4 | 0.057482 | 28 / 0.233333 | 0.017791 / 0.017918 / 0.017791 | 0.273693 | 0.000000 / 0.000000 / 0.000000 |
| xarm_joint5 | 0.530228 | 26 / 0.216667 | 0.101810 / 0.102009 / 0.101810 | 1.033962 | 0.000000 / 0.225000 / 0.300000 |
| xarm_joint6 | 0.024876 | 15 / 0.125000 | 0.000206 / 0.000265 / 0.000207 | 0.214478 | 0.000000 / 0.000000 / 0.000000 |

| Joint signed error ° | 0.1s | 0.2s | 0.5s | 1s | 2s | final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| xarm_joint1 | 0.011777 | -0.002676 | -0.001071 | 0.000046 | 0.000038 | 0.000045 |
| xarm_joint2 | 0.292161 | -0.194455 | -0.050694 | -0.045632 | -0.045592 | -0.045585 |
| xarm_joint3 | 2.606061 | -0.064529 | 0.063334 | 0.067429 | 0.067418 | 0.067427 |
| xarm_joint4 | 0.050330 | -0.031337 | 0.011212 | 0.017856 | 0.017863 | 0.017798 |
| xarm_joint5 | 0.328293 | -0.135087 | 0.092692 | 0.101845 | 0.101934 | 0.101722 |
| xarm_joint6 | 0.006974 | -0.011277 | 0.000343 | 0.000170 | 0.000210 | 0.000219 |

### 5.4 Zero/nonzero 与启动条件对照

| Case | joint3 peak ° | peak s | settle 0.2° s | last 1s mean / max / RMS ° |
| --- | ---: | ---: | ---: | --- |
| nonzero_planar | 2.927243 | 0.116667 | 0.250000 | 0.067492 / 0.067501 / 0.067492 |
| zero_planar | 0.546065 | 0.091667 | 0.133333 | 0.044764 / 0.044769 / 0.044764 |
| nonzero_beta1 | 2.906438 | 0.116667 | 0.250000 | 0.067428 / 0.067467 / 0.067428 |
| nonzero_settled | 0.105340 | 0.016667 | 0.000000 | 0.067490 / 0.067513 / 0.067490 |
| nonzero_no_gravity | 0.000000 | 0.000000 | 0.000000 | 0.000000 / 0.000000 / 0.000000 |

zero_planar 和 nonzero_planar 使用相同 asset、drive、gravity、dt、placement、support 和 helper，仅 pose 不同。joint3 peak 增大约 5.36 倍，而稳态 mean error 由约 0.044764° 到 0.067492°。各轴并非一律恶化，例如 joint5 的峰值/稳态误差在非零构型反而更小。

zero_planar 的 0.546065° 不能冒充历史 alpha 的 0.442140°：前者采用正式 planar support，历史 alpha 为原 contact 条件。用于解释旧 2.9064° 的 nonzero_beta1 则已单独精确复现原 q/dq。

nonzero_settled 保留 gravity 与自然 root 状态，重新施加相同 q/qd 后 joint3 peak 仅 0.105340°，没有启动时约 15 N·s 的落地冲量。此对照改变了接触/初始 root 动态状态，不能用它估计纯重力矩或孤立阻尼参数，但明确表明当前大峰值依赖启动落地条件。

gravity-off 中六轴 position error 和 joint3 qd 为零，root 不落地。它同时消除了重量和落地激励，因此不单独区分 static gravity load 与冲击，也不作为正式性能。

## 6. 生命周期、effort、接触与模型证据

### 6.1 已排除 target/state 写入错误

所有正常非零 case 的初始 readback error=2.4278784e-8 rad，qd=0；配置、actual、hold target 一致。每步在 `sim.step()` 前 flush，读回 position target error=0、velocity target=0、feed-forward effort=0。没有 observed stale target、one-step command delay、回零 command 或 target clamp。

必须保留一个时间原点细节：sim.reset 的 play/render 初始化在 helper 前发生。读回 t=0 时 root z=0.0279562 m、vz=-0.1635000 m/s，已经低于 spawn z=0.03；不能声称整个 reset 期间 gravity 从未作用。helper 随后把 arm q/qd 和 target 明确重施，前六个测量步 q3 无偏差，偏差在落地时才增长。这与已修复的“nonzero home 没写入”是两回事。

### 6.2 Saturation 证据的等级

- **Proven：** joint3 peak speed=2.546296 rad/s（主实验 2.563411），低于 runtime 3.14；轨迹没有触及位置限位，最小上限余量约 0.1866 rad（主实验 0.1863）。target 数值没有被截断。
- **Proven：** pre-step implicit estimate 大幅超过 32，clipped estimate 出现 ±32；但是这个估算也在稳态长期被 clip，不能把它当真实 motor saturation 标志。
- **Indirect evidence：** beta1 projected joint force 在 transient 接近 -32，最大绝对值约 34.593；主实验约 34.917。该 API 是 incoming joint wrench 沿 DOF 的投影，不能隔离 drive、joint friction 或其他求解贡献。真实 maxForce saturation 可能参与响应，但**无法直接证明 effort saturation**或其持续时间。
- **Not supported：** 持续 drive capacity 不足导致约 2.9° 保持误差。实际 steady position error 约 0.0674°，峰值迅速消失。

不能根据 Kp/Kd 数字或峰值直接推导实机 servo 带宽；当前 USD 是 acceleration drive，仍有 joint friction 和耦合/接触约束。定量辨识这些因素不属于本轮已证实结果。

### 6.3 位置稳定与速度读数不一致

nonzero_beta1 最后 1 s mean reported qd3≈-0.130515 rad/s，而同段位置差分平均仅≈1.04e-7 rad/s；主实验为 -0.130004 与 -3.35e-8。自然落地再施加姿态仍有该现象，gravity-off 则二者均为零。

这是**直接 PhysX readback 的可重复观测**，不是估算 PD 输出，也没有把 qd 隐藏成零。它支持该读数与有重力的 solver 状态有关，但没有足够证据确认内部原因。不能将 -0.13 积分后宣称 arm 持续转动；也不能据位置稳定宣称所有 velocity telemetry 已物理一致。后续若速度进入 observation/gate/Sim2Real 对照，应先核对该读数的物理含义与采样语义。

### 6.4 Ground / collision / model

主实验：physical ground=1、四轮 effective static/dynamic friction=0，runtime material 审计通过。接触报告只有支撑轮-ground，没有 arm-ground；最小 arm collision mesh 高度≈0.247073 m。max roll/pitch≈0.000120°/0.031770°，root z 最低≈-0.00026694 m；5 s root xy 净位移约 0.0437 mm。

精确 beta1 对照：原双 ground、原摩擦，arm-ground=0，最低 arm mesh≈0.247524 m，max roll/pitch≈0.001866°/0.088534°，无倾覆。其 ground 配置差异不是当前 peak 的唯一原因，因为主实验仍有约 2.93° peak。

self_collision=false，故没有内部 chassis-arm self-contact response；这**不能证明几何完全无重叠**，本轮没有重新做全轨迹几何交叠认证。已有 collision geometry 未修改。没有发现 mass/inertia 异常证据，runtime mass=28.500002097 kg，与冻结资产一致；仅凭 nonzero peak 大不能认定模型错误。

五个有效运行均完成，数据有限，无 PhysX Error/Fatal 或 invalid-physics 日志；nonzero_beta1 仍有既有 PxShape material 查询 warning（6156 条），其他四例无该 warning。每例保留一条既有 Kit Documents 目录 Error。

首个 sandbox 试跑因设备/缓存权限产生 CUDA 初始化错误，并暴露新记录器把 Float3 impulse 转 float 的错误；记录器已改为 impulse·normal。该次未完成，日志单独保存为 sandbox_first_attempt.log，排除出结果。后续五例在正常设备权限下完成，不能把失败试跑日志混进有效实验结论。

## 7. Historical gate provenance

来源链：`generated/static_C1_v02_collisionfix.json` 的 zero-home joint3 `max_deviation_deg≈0.4421402912` → `tests/test_arm_position_control.py` hold 分支：

```python
alpha_max = np.array([r['max_deviation_deg'] for r in alpha['arm_joints']])
beta_max = np.rad2deg(np.max(np.abs(q-q[0]), axis=0))
alpha_behavior_gate = np.all(beta_max < alpha_max*2 + .5)
```

因此 joint3 threshold=`2×0.4421402912+0.5=1.3842805824°`。这是 **B：zero-home alpha baseline 加 margin 的行为回归规则**，不是来自任务允许误差、xArm 厂商精度规格或 Sim2Real tracking requirement。通用 hold<5° 是另一层 gate；不能混为一个。

该规则原本比较相同 home/资产/启动条件下的行为有无回归。换成非零构型后，重力、惯性耦合和落地响应改变，全时段 max deviation 不再是在相同物理条件下比较。它仍正确报告“不同于旧 baseline”，但不能独立回答“新 home 是否满足任务要求”。本轮保持 FAIL，未放宽规则，也不把稳定收敛自动转换成正式 PASS。

## 8. 建议下一步：先定义验收目标

建议下一轮考虑 acceptance redesign，先决定验收要约束什么，再定数字：

1. **State application correctness：** 单列 configured state/target readback 与 qd=0，容差依据 float32 和接口精度。
2. **Startup/drop response：** 明确包含落地，记录 peak、重复超调、接触和 settling；startup band 来自碰撞余量、允许末端偏移和任务启动要求。
3. **Settled hold：** 在有依据的落地/settling 条件后统计 mean/max/RMS、sustained error；容差由末端任务精度经 Jacobian/运动学换算、数值噪声和多次同条件 baseline 决定。
4. **Command tracking：** 后四阶段继续以 q_home+delta 定义，单独检查 overshoot、settling、steady error、关节限位/ground clearance；当前仍 NOT_RUN。
5. **Baseline regression：** 保留 alpha zero-home 对照的历史作用；另明确 home、support、placement、dt、drive 的适用配置。不要用当前峰值加一点余量反推一个能 PASS 的门限。
6. **Telemetry：** 在 reported velocity 被用于正式 gate 或 policy observation 前，单独确认其与位置差分的差异。需要真实 saturation 结论时，应先建立可解释的 drive effort 测量。

本轮不建议直接调 gains。只有任务要求确认当前 transient 不可接受，或实机/仿真响应辨识显示执行器模型不合适，再设计 tuning 实验。

### 是否需要自己写 PID？NO（当前没有依据）

实机上层向 xArm 内部 controller 发 position command；仿真由 PhysX implicit drive 表达 servo response。当前研究接口可保持绝对关节位置，不需要为“完整”叠加自写 PID/PD。额外 torque controller 会改变控制栈与 Sim/Real 比较前提，当前证据没有要求这样做。

## 9. 复现、产物与保护范围

以下仅写 diagnostic 输出，不运行正式验收：

```bash
cd ~/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python tools/diagnostics/diagnose_arm_hold_response.py --case nonzero_planar
python tools/diagnostics/diagnose_arm_hold_response.py --case zero_planar
python tools/diagnostics/diagnose_arm_hold_response.py --case nonzero_beta1
python tools/diagnostics/diagnose_arm_hold_response.py --case nonzero_settled
python tools/diagnostics/diagnose_arm_hold_response.py --case nonzero_no_gravity
python tools/diagnostics/diagnose_arm_hold_response.py --analyze
```

本轮实际执行时将每个进程 stdout/stderr 重定向为同目录 `<case>.log`；离线分析读取这些完整日志。默认 headless，每次一个进程；图使用 matplotlib 生成。

主要产物：五组 NPZ/JSON/log、[analysis.json](../../generated/arm_hold_diagnostic/analysis.json)、两张 PNG、source_audit.json 和文件哈希核对。NPZ 的 pre_* 取 physics step 前，projected force/root/q 取 step 后，不能错配一帧计算因果。

正式 controller、arm/base config、USD/URDF、mass/inertia/collision、planar_support、dt、actuator、threshold、beta1/beta2 acceptance 均未修改。唯一 physics 差异是明确命名的 diagnostic-only gravity-off 进程。未连接真实硬件，未实现 adapter/PID，未创建 commit/tag。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](V1_0_RELEASE.md)。
