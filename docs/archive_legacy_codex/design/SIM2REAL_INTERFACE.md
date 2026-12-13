# 最小 Sim2Real 接口契约

真实腕部相机暂称 **Intel RealSense D435/D435i（实物型号待确认，当前仅使用 RGB-D 功能）**。资产中的 D435i frame/mesh 名称不证明实物型号；若实物为 D435i，其 IMU 当前 UNUSED / DEFERRED。Sim Camera、K/profile 和外参不因此修改。

冻结日期：2026-09-29。本文是当前接口语义的 source of truth；操作命令见 [COMMAND.md](../../COMMAND.md)，历史证据见 [DEVELOPMENT_HISTORY](../version_log/DEVELOPMENT_HISTORY.md)。Foundation Control 已完成：Beta1、Beta2、Beta3、GUI smoke PASS。这里冻结最小 action/state 语义，不代表实机动态、接触抓取或完整端到端接口已验证。

## 1. 层次与冻结范围

```text
Policy / Task
      ↓
Common Interface（物理量、单位、顺序、方向）
      ├── Sim Backend  → Isaac Lab / PhysX
      └── Real Backend → ROS2 / xArm SDK / STM32
```

Policy/Task 不应依赖 Isaac Articulation、localhost socket、ROS2 service/topic 名、SDK 方法、STM32 packet 或夹爪 backend 数值。本文中的 Adapter 名称只定义未来职责，不表示已存在相应类；本轮不新增实现。

冻结的是命令含义，不是执行速度、发送周期、通信格式、同步/异步函数签名或真实跟踪精度。合法 action 必须有限，并满足 backend 的实际允许范围；不能把 `q∈R⁶` 理解为允许越过机械关节限位。

## 2. BaseAction

`BaseAction = [vx, vy, wz]`，在 robot body / base planar frame 中表达：

| 分量 | 单位 | 正方向 |
| --- | --- | --- |
| vx | m/s | x 向前 |
| vy | m/s | y 向左 |
| wz | rad/s | 绕 +z 逆时针；z 向上 |

**SIM = CONFIRMED；REAL PHYSICAL SIGN = TO_VERIFY。** 实机源码证明软件意图，不能代替实际安装方向验证。

Sim backend 使用 [PlanarBaseController](../../mobile_manipulator/control/planar_base.py)，按当前 yaw 将平面 body velocity 转为 world velocity，只覆盖 root 的 vx/vy/wz，保留 vz/wx/wy。当前仿真命令边界以 [base_control_cfg.py](../../mobile_manipulator/config/base_control_cfg.py) 为准。

Real backend 已知链路：

```text
BaseAction → future RealBaseAdapter → host packet / ROS bridge
→ STM32 USB CDC → mecanum IK → wheel PI → C620
```

STM32 packet 的速度 payload 是顺序为 vx/vy/wz 的 **3 × float32**，软件设计单位为 m/s、m/s、rad/s；已审计 packet 编解码 scale=1。完整 packet 另有 framing/CRC，这些属于 backend。实际部署的 ROS/host bridge 是否另加 scaling 尚待核对。

STM32 当前软件限制 vx/vy 为 ±1、wz 为 ±2；这些不是最终 RL/task action range，也不要求与仿真 debug limits 相同。命令值不等于已测真实速度：gain、slip、deadzone、lag、noise、加速度响应尚未完整辨识。

频率只记录现状：STM32 comm scan nominal ≈100 Hz、internal control nominal ≈1 kHz；扫描频率不等于接收包频率，实际调度未测量。Isaac 按 simulation dt/未来 decimation 运行；当前 GUI dt=1/120 s。这些都不冻结 policy/action frequency。

来源：[STM32 audit](../version_log/STM32_BASE_CONTROL_AUDIT.md)、[机器可读证据](../version_log/stm32_base_control_audit.json)。源码审计不保证当前烧录固件或部署 bridge 与被审计版本一致。

## 3. ArmAction 与 ArmJointState

**ArmAction = q_cmd[6]：absolute joint position，单位 rad。** 顺序固定：

```text
xarm_joint1, xarm_joint2, xarm_joint3,
xarm_joint4, xarm_joint5, xarm_joint6
```

对应真实 xArm6 的 physical joint1…joint6；实际命名前缀由 backend 映射。Sim 通过 Isaac Articulation 的 joint subset position target 写入六轴，继承现有 implicit drive。RealArmAdapter 应直接映射到 xArm joint-position interface，不经过 q→FK→Cartesian→xArm IK。

官方本地 SDK 支持 `set_servo_angle(..., relative=False, is_radian=True)` 与 servo-mode `set_servo_angle_j(..., is_radian=True)`；执行模式、速度、wait/radius 等参数属于 backend。ROS2 joint trajectory 路径按 joint_names 传绝对关节角，单位 rad。六轴顺序必须显式映射，不能盲用 SDK 内部七槽协议数组。

**ArmJointState = q[6]：absolute joint position，rad，顺序与 ArmAction 相同。** Sim 读取 Isaac joint position；Real 读取 xArm joint state，例如 `get_servo_angle(is_radian=True)` 的成功返回值，提取对应六轴。实机 joint order、单位和部署读回路径仍需现场验证。

**JOINT VELOCITY SEMANTICS = NOT FROZEN。** 当前 PhysX TGS 的 raw `robot.data.joint_vel` 是 solver velocity；在位置近乎不变时仍可能非零。它不能直接被宣称为已冻结的 common qd，未来 observation 如需速度须单独定义。

Sim 正确读取生命周期仍为：set target → `write_data_to_sim()` → `sim.step()` → `robot.update(dt)` → read/clone state。正确更新顺序不能消除上述数值语义差异。

来源：[Arm 源码接口审计](../version_log/BETA1_NONZERO_HOME_DIAGNOSTIC.md)、[joint velocity 审计](../version_log/JOINT_VELOCITY_DIAGNOSTIC.md)、[arm config](../../mobile_manipulator/config/arm_control_cfg.py)、[arm initialization](../../mobile_manipulator/control/arm_state.py)。

### Legacy MoveToPose 的位置

旧 real `MoveToPose.srv` 请求 x/y/z/rx/ry/rz，响应 success/variance，属于 **legacy / task-level Cartesian execution interface**，不是 Common ArmAction。

本地 CarNav wrapper 调用 `set_position(*action, ...)`。SDK 默认 `relative=False`，接口表示 xArm base frame 中的 TCP absolute pose；xyz 为 mm，rpy 默认 degree（可由 is_radian 改为 rad）。它不是 tool-frame relative pose。xArm base frame 与移动底盘 base frame 也不能混同；必要的安装变换由 backend/task 几何处理。

## 4. GripperAction

**GripperAction = g∈[0,1]，连续位置命令；0=fully closed，1=fully open。** 中间值可用，不是 binary flag。非法/非有限值应拒绝，不能静默将错误值当合法端点。

当前 Sim backend：

```text
g → q_driver = 0.85 × (1 − g)
  → xarm_drive_joint position target
  → PhysX mimic followers
```

只 command driver，followers 由 mimic 负责。Arm 和 gripper 各自只写所属 joint subset，base 只控制 root planar velocity；三者属于同一 Articulation。

当前 xArm G1 geometry 已接受为真实 G2 的 functional/kinematic surrogate。g 是归一化开合位置，不承诺 g 与实际 jaw separation 线性，也不等于真实 G2 精确开口毫米数。启动/reset 默认 g=1。

RealGripperAdapter 未来负责 g→实际 gripper backend unit。可使用 legacy raw position 或 G2-specific opening API，具体型号、端点、方向与标定尚为 **TO_VERIFY**。Common layer 不暴露 0–850、450、84 mm 或 0.85 rad；本节 driver 公式仅为 Sim backend mapping，不是 policy API。

来源：[gripper config](../../mobile_manipulator/config/gripper_control_cfg.py)、[gripper target](../../mobile_manipulator/control/gripper_target.py)、[Beta3 report](../version_log/BETA3_GRIPPER_CONTROL.md)。精确 G2 contact geometry 当前不构成 free-space control blocker。

### Legacy ControlGripper 的位置

旧 `ControlGripper.srv`：请求 `float64 target_distance`，响应 `bool success`、`float64 actual_distance`。它是 legacy real execution interface。

CarNav wrapper 将 distance 直接传给 `set_gripper_position()`，mission 层使用 450/650/850。字段名 distance **不能证明单位为 mm**；本地 SDK 的 legacy position 与 G2-specific physical opening 是不同接口。未来 RealGripperAdapter 须重新审计部署路径并封装，不能沿用未经确认的毫米解释。本轮不修改旧 real 工程。

## 5. CameraData 最小语义边界

CameraData 必须能够表达 **RGB、Depth、camera intrinsics、camera extrinsics、timestamp**。这是数据含义清单，不是已实现的结构体或序列化 schema。

Extrinsic 必须说明 camera 相对于 robot/base reference frame 的变换及方向。实际 D435/D435i 安装外参为 **TO_BE_CALIBRATED**；模型挂载 transform 不能替代实机标定。C1 Sim Camera Backend 已实现：optical x right/y down/z forward、共点RGB/Z-depth（m）、K与runtime pose，详见 [CAMERA_INFRASTRUCTURE.md](CAMERA_INFRASTRUCTURE.md)。实机帧对应、alignment及跨设备时钟同步仍未冻结。

Real D435/D435i backend 仍 **NOT IMPLEMENTED**。未来可选 pyrealsense2 direct capture 或 ROS2 realsense2_camera；Common task interface 不应依赖该选择。SimCameraBackend 使用 Isaac camera；其暂定640×480/30 Hz不冻结common分辨率、FPS、encoding、alignment实现或topic/API。

## 6. Reset 语义

Common reset：**使系统进入任务规定的 initial state**，不定义为某个函数/API。

Sim 可 instant reset base pose、arm q、gripper g、objects、task state、controller targets、timestamps、randomization state。后四类 task/camera 相关生命周期须随任务实现；此清单是语义范围，不表示当前 GUI 已具备完整 task reset。当前 GUI 的 Keyboard R/socket reset 共用整机 reset，恢复 base、configured arm home、gripper open，清除 pending commands 并同步 targets。

Real 无法等价瞬移：可能需要 base reposition、arm move home、gripper open、物体/场景人工恢复。目标语义统一，执行过程、完成确认、失败处理和耗时由实际 backend/task 后续定义。

## 7. Sim / Real Adapter 对照表

Status 区分 **common semantic** 与 **backend 落地状态**；FROZEN 不表示实机已验证。

| Subsystem | Common semantic | Sim backend | Real backend | Status | Open issue |
| --- | --- | --- | --- | --- | --- |
| Base action | body [vx,vy,wz]，SI | PlanarBaseController | future RealBaseAdapter→host/STM32 | semantic FROZEN；real TO_VERIFY | 物理方向、部署 scaling、响应标定 |
| Arm action | absolute q[6] rad | Articulation 六轴 subset | future RealArmAdapter→joint API | semantic FROZEN；adapter NOT_IMPLEMENTED | 模式、发送周期、部署 joint mapping |
| Gripper action | continuous g，0 closed/1 open | driver mapping→mimic | future RealGripperAdapter | semantic FROZEN；adapter NOT_IMPLEMENTED | 型号、单位、归一化端点标定 |
| Arm joint state | q[6] absolute rad | Isaac joint position | SDK/ROS2 joint readback | q semantic FROZEN；real TO_VERIFY | 现场顺序/单位；qd NOT FROZEN |
| Camera | RGB/metric Z-depth/K/extrinsics/time | C1 Isaac wrist camera 已实现 | future D435/D435i backend | PARTIAL；Sim implemented，Real NOT_IMPLEMENTED | 实机标定、alignment、跨设备时间语义 |
| Reset | task-defined initial state | 当前 GUI robot reset | future physical restore procedure | PARTIAL | 完整 task reset 与实机完成判据 |

职责名：SimBaseAdapter→PlanarBaseController；RealBaseAdapter→host/STM32；SimArmAdapter→Isaac；RealArmAdapter→xArm joint API；SimGripperAdapter→driver q；RealGripperAdapter→real gripper unit；SimCameraBackend→Isaac camera；RealCameraBackend→D435/D435i。当前 Sim 功能已有对应模块，但没有因此新增/要求同名抽象类。

localhost `runtime_command_server` 继续是 **debug/operator channel only**。其 accepted 表示接收进入命令路径，不代表到达目标。它不是 RL communication bus、Sim2Real middleware 或 Real transport standard。

ROS2 可继续用于 real system integration；**Common Interface 不等于 ROS2 Interface**。Sim training 继续直接使用 Isaac Lab API。

## 8. 尚未冻结

- RL observation vector；policy frequency；action frequency。
- Policy action normalization；base task-specific limits。gripper 的 [0,1] 已是冻结语义，不在此重新开放。
- Arm/common joint velocity semantic。
- Camera resolution、FPS、encoding、depth preprocessing、D435/D435i alignment strategy。
- Camera frame细节、外参标定、timestamp clock/synchronization。
- Real ROS2 topic/service names、transport/execution timing、timeout/error schema。
- Real latency/noise/slip model、physical acceleration limits。

这些由具体 task design 或 real calibration 决定。[base config](../../mobile_manipulator/config/base_control_cfg.py) 中 future normalized-policy 的注释仅是候选建议，不构成本轮 normalization freeze；当前物理量 command 不变。

## 9. 最小实机验证清单

1. 低速 +vx：实车是否向前。
2. 低速 +vy：实车是否左移。
3. 低速 +wz：实车是否绕 +z CCW。
4. 读取 xArm 六轴：确认 joint order、绝对角与 rad 一致。
5. 确认真实 gripper 型号、单位及 g 的 closed/open/中间位置映射。
6. D435/D435i 确认 camera frame、robot/base reference 与实际 extrinsic。
7. 审计实际部署 host bridge，确认没有未记录的额外 scaling。

## 10. 证据与范围

Foundation 结果取自当前 [Beta1](../../generated/beta1_acceptance.json)、[Beta2](../../generated/beta2_acceptance.json)、[Beta3](../../generated/beta3_acceptance.json) 与 [GUI smoke](../../generated/gui_demo_smoke.json)。本轮只读取，不重跑或修改 acceptance。

本机外部源码（只读；不保证其他机器有相同路径）：

- `/home/xiangchen/isaac/reference/xArm-Python-SDK/xarm/wrapper/xarm_api.py`：`set_servo_angle`、`set_servo_angle_j`、`get_servo_angle`、`get_joint_states`、`set_position` 及 gripper APIs。
- `/home/xiangchen/isaac/reference/xarm_ros2/xarm_controller/config/xarm6_controllers.yaml` 与 `src/hardware/uf_robot_system_hardware.cpp`：joint1…6、position command/state 与 SDK 转发；详细单位核对见 Arm 审计。
- `/home/xiangchen/ws_ros2/CarNav/src/robot/msg_interfaces/srv/MoveToPose.srv`、`ControlGripper.srv`：旧服务字段。
- `/home/xiangchen/ws_ros2/CarNav/src/robot/drivers/xarm_driver/xarm_control/xarm_ros_wrapper.py`：Cartesian/gripper SDK 调用。
- `/home/xiangchen/ws_ros2/CarNav/src/mission/mission/apps/arm_manager.py`：450/650/850 legacy gripper 调用。

本轮没有 adapter implementation、控制/资产修改或新仿真实验。下一阶段：**Isaac Camera + tabletop task scene**。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](../version_log/V1_0_RELEASE.md)。
