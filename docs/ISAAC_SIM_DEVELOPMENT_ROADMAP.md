# Isaac Sim / Isaac Lab 移动机械臂开发总规划

> 项目：mobile_manipulator
> 平台：Isaac Sim 4.5 + Isaac Lab 2.1.1
> 目标：为“移动机械臂在桌前遮挡场景中的局部移动、操作、抓取与后续强化学习 / Sim2Real”建立稳定、可扩展、可验证的仿真与部署基础。
> 本文整理我们目前已经讨论并形成较明确共识的开发路线、接口原则、配置原则、项目架构和后续里程碑；不保留对话中的提示词过程。

> v1.0 硬件确认状态：当前腕部相机为 Intel RealSense D435/D435i（实物型号待确认，仅使用 RGB-D）；IMU UNUSED / DEFERRED。下文 D455 为早期候选，不代表当前硬件。当前 release 范围与验收见 [V1_0_RELEASE.md](version_log/V1_0_RELEASE.md)。

---

## 1. 总体目标与开发原则

当前阶段终点为 **RL-ready infrastructure + state/action interface**：稳定的机器人、场景、Camera、碰撞观测和可验证任务。具体 RL 算法、训练框架、最终 reward 和任务设计待结合外部导师意见决定，未经用户明确要求不接入训练；下文长期路线不表示本阶段实现范围。

当前项目不是单纯“让机器人在 Isaac Sim 里动起来”，而是要最终形成：

```text
机器人资产
→ 基础控制
→ 统一接口
→ 相机/观测
→ 场景
→ 任务环境
→ RL / IL
→ Sim2Real
→ ROS2 真机部署
```

核心原则：

1. **先稳定机器人执行端，再进入任务和学习。**
   - xArm
   - 移动底盘
   - G2 夹爪
   - 再做相机、场景、任务、RL。

2. **仿真和真机共用“语义接口”，而不是共用底层实现。**
   - Policy 不关心自己运行在 Isaac 还是真机。
   - Isaac 和 ROS2 分别作为 Sim Backend / Real Backend。

3. **Actor 只能使用真机可获得的观测。**
   - 仿真 GT 可以用于 reward、termination、critic、teacher、curriculum、evaluation。
   - 不能因为仿真方便，就把真机无法获得的 GT 当成策略输入。

4. **物理事实、控制配置、算法实现、任务参数分层管理。**
   - URDF / USD：机器人几何和物理模型事实。
   - `config/`：项目可调控制/运行参数。
   - `control/`：控制算法和状态处理。
   - `scene/`：仿真世界和物理支撑。
   - `tasks/`：后续具体任务。

5. **每一阶段都先定义接口，再实现，再 regression，再冻结。**
   Git tag/commit 表示“这一组代码+参数经过验证”，不是参数永远不能修改。

6. **不为了目录漂亮而过早做大架构。**
   当前先做工程卫生重构；真正的 Task / MDP 架构等开始写 RL 环境后再按 Isaac Lab 官方范式做第二次重构。

---

# 2. 当前已确定的机器人与仿真抽象

## 2.1 真实平台

真实移动机械臂平台：

- 自制四轮麦克纳姆底盘
- STM32 / RoboMaster 电控
- xArm6
- UFACTORY G2 gripper
- RealSense D435 / D455
- MID360
- NUC Ubuntu 22.04 + ROS2 Humble
- Nav2 / Cartographer 作为导航基础设施

论文任务的大致工作流：

```text
Nav2
  ↓
将机器人带到桌前附近
  ↓
切换到局部移动操作策略
  ↓
底盘局部位姿调整 / 机械臂操作
  ↓
解除或缓解遮挡
  ↓
完成抓取
```

RL 不负责全局 SLAM/Nav2。

---

## 2.2 底盘仿真抽象

不做详细麦克纳姆滚子接触模型。

正式抽象：

```text
chassis-level holonomic planar base
```

高层动作：

```text
[vx, vy, wz]
```

语义：

- `vx`：body-frame 前后线速度，m/s
- `vy`：body-frame 横向线速度，m/s
- `wz`：绕 z 轴角速度，rad/s

PlanarBaseController：

```text
body-frame command
→ body-to-world yaw transform
→ 写 root planar velocity
```

只修改：

```text
vx_world
vy_world
wz
```

并保留 PhysX 当前：

```text
vz
wx
wy
```

这样重力、支撑、roll/pitch、机械臂对底盘的耦合仍然属于物理仿真。

### 当前正式仿真名义命令范围

统一配置：

```text
vx ∈ [-1.5, +1.5] m/s
vy ∈ [-2.0, +2.0] m/s
wz ∈ [-1.5, +1.5] rad/s
```

这些是：

```text
simulation / policy nominal command bounds
```

不是已经实测的真车最大速度。

真实底盘的：

- 横向损失
- deadzone
- acceleration
- delay
- velocity tracking
- coupling
- noise

后续通过实车辨识加入 Real Response Model / Sim2Real randomization，而不是现在伪造轮胎物理。

---

## 2.3 xArm 控制抽象

正式机械臂接口：

```text
q_cmd ∈ R^6
```

即：

```text
6-D absolute joint position
单位 rad
```

仿真：

```text
q_cmd
→ Isaac Lab Articulation
→ xArm6
```

真机：

```text
q_cmd
→ ROS2 / xArm SDK
→ xArm6
```

当前 default home pose 已改为非零姿态：

```text
joint1  -0.0698131701
joint2  -1.6406094969
joint3  -0.0453785606
joint4  -0.0087266463
joint5   1.6964600329
joint6  -0.0401425728
```

单位 rad。

初始化生命周期已经明确为：

```text
sim.reset
→ 显式 write configured joint state
→ runtime readback verification
→ set same pose as hold target
→ physics stepping
```

不能再假设 standalone simulation 中 `sim.reset()` 会自动把 Python `ArticulationCfg.init_state` 可靠施加到 runtime articulation。

### 当前待解决问题

非零 home 下：

```text
beta1 initial hold
joint3 deviation ≈ 2.9°
```

目前：

- 新姿态在 joint limits 内
- 显式写入后可以稳定保持
- 没发现 arm/chassis/ground 碰撞
- beta2 完整 regression PASS
- beta1 当前 `pass_test=false`

因此下一步应先区分：

```text
初始化瞬态误差
vs
持续 steady-state gravity-load error
```

不要直接放宽门限，也不要未经分析就调整 PD / actuator 参数。

---

## 2.4 G2 夹爪

下一正式功能阶段：

```text
v0.2-beta3：G2 1-D gripper control
```

先审计：

- 当前 USD/URDF 中实际 movable joint
- G2 drive joint
- mimic / linkage 关系
- xarm_ros2 fake controller
- Python SDK `set_gripper_position`

再决定正式策略接口。

目标是形成：

```text
gripper_cmd [1-D]
        ↓
SimGripperAdapter
        ↓
Isaac G2
```

以及：

```text
same gripper_cmd
        ↓
RealGripperAdapter
        ↓
G2 SDK / ROS2
```

最终可能采用：

```text
g ∈ [0,1]
0 = closed
1 = open
```

或物理开度，但必须在审计后决定，不能提前硬编码。

Beta3 基础验收：

- fully open
- fully closed
- intermediate opening
- repeated open/close
- hold
- reset
- 与 xArm/base regression 不冲突

第一轮不要加入物体抓取接触。

---

# 3. 开发推进顺序

## Phase 0：当前基础平台收尾

### 0.1 修复 GUI keyboard 输入健壮性

当前已发现：

```text
event.input
```

有时为 Kit enum，有时为 `str`。

应统一在输入边界做 normalization。

这只是 GUI 输入层 bug，不属于机器人 physics。

### 0.2 分析非零 home 下 beta1 hold error

重点：

- joint3 steady error
- gravity load
- authored USD drive
- position target tracking
- 是否需要 actuator tuning

在没有确定误差性质前：

- 不放宽 acceptance
- 不随意调 PD
- 不回退 zero home 逃避问题

### 0.3 当前版本提交前状态

目标：

```text
keyboard bug fixed
+
nonzero home behavior understood
+
beta1/beta2 acceptance 状态真实记录
```

---

## 阶段 1：G2 夹爪 Beta3

完成移动机械臂三个执行器接口：

```text
Base     [vx, vy, wz]
Arm      [q1 ... q6]
Gripper  [g]
```

完成后形成重要里程碑：

```text
移动机械臂执行端完整
```

这时暂时不要加 camera。

---

## 阶段 2：Sim2Real 接口契约

G2 完成后，先停下来定义统一接口，不立刻做视觉。

建议形成文档：

```text
SIM2REAL_INTERFACE.md
```

至少冻结：

### Action 结构

```text
base_cmd:
  vx     m/s
  vy     m/s
  wz     rad/s

arm_cmd:
  q[6]   rad absolute joint position

gripper_cmd:
  g      TBD after beta3
```

### Observation 结构

后续逐渐形成：

```text
Observation
├── arm_joint_pos
├── arm_joint_vel
├── base_state
├── gripper_state
├── rgb
├── depth
└── timestamps / validity
```

不是一次性把所有字段写死，而是从“真机能稳定得到什么”出发逐步冻结。

### 坐标系约定

统一：

```text
x forward
y left
z up
```

区分：

- world
- base_link
- base_footprint
- end-effector
- camera_link
- color optical frame
- depth optical frame

策略接口要明确每个量属于哪个 frame。

### 单位

统一：

- linear position：m
- linear velocity：m/s
- angle：rad
- angular velocity：rad/s
- depth：m
- timestamps：统一语义

### 时序

Sim：

```text
自然同步
```

Real：

```text
camera
joint states
base states
TF
```

频率不同，因此后续 RealObservationAdapter 要负责：

- timestamp
- latest-valid
- approximate sync
- maximum age

现在先设计 contract，不提前过度实现。

---

# 4. Sim2Real 总体软件架构

目标结构：

```text
                    Policy
                      │
          common observation/action contract
                 ┌────┴────┐
                 │         │
            Isaac Backend  ROS2 Backend
                 │         │
          Sim Adapter      Real Adapter
                 │         │
          Isaac Lab        Real robot
```

Sim：

```text
Isaac tensors
    ↓
SimObservationAdapter
    ↓
common observation
    ↓
Policy
    ↓
common action
    ↓
SimActionAdapter
    ↓
Isaac
```

Real：

```text
ROS2 topics / SDK state
    ↓
RealObservationAdapter
    ↓
same common observation
    ↓
same Policy
    ↓
same common action
    ↓
RealActionAdapter
    ↓
ROS2 / xArm / STM32 / G2
```

核心原则：

> Policy 不知道自己运行在 sim 还是真机。

---

# 5. 相机阶段

完成 Sim2Real Interface Contract 后再加入 camera。

不是先随便创建 Isaac Camera，再事后适配 RealSense。

要从真实 D435/D455 出发定义：

```text
Camera Observation Contract
```

## 5.1 RGB 图像

统一：

- shape
- dtype
- color order
- value range
- resize/crop
- normalization

Sim 和 Real 必须使用同一 preprocessing。

## 5.2 深度图

真实 RealSense raw depth 可能是 uint16 / mm。

Common observation 中统一：

```text
depth in meters
```

并定义：

- invalid depth
- clipping
- max range
- shape
- dtype

真机 adapter 完成：

```text
raw RealSense depth
→ meters
→ common depth
```

## 5.3 内参 / 视场角 / 分辨率

Isaac camera 不应使用任意方便参数。

尽量按照真实 D435 / D455 的：

- resolution
- FOV
- intrinsics

建立合理一致的仿真配置。

## 5.4 相机坐标系

使用真实 optical frame 语义。

必须明确：

```text
camera_link
color optical
depth optical
```

与 ROS TF 对应。

---

# 6. 基础任务场景阶段

Camera 稳定以后建立第一个正式场景。

先简单、可重复，不追求复杂随机化。

建议：

```text
mobile manipulator
+
table
+
target object
+
one occluder
```

目标是验证：

- 底盘能移动
- arm 能到达
- gripper 能开合
- camera 能观测
- object pose 合理
- reset 稳定
- scene reproducible

这一阶段先不用 RL。

---

# 7. 任务定义阶段

基础场景稳定后，才定义正式任务。

## Observation（观测）

Actor 只允许使用：

```text
real-obtainable observations
```

仿真 GT 只能进入：

- reward
- critic
- teacher
- curriculum
- termination
- evaluation

除非真机有等价感知链。

## Action（动作）

预计：

```text
base 3D
arm  6D
gripper 1D
```

但最终是否同时控制 10D，需要根据任务拆分方式决定。

可能采用：

```text
hierarchical / staged control
```

而不是一开始就让 RL 直接联合控制所有自由度。

## Reward（奖励）

后续根据课题任务定义，可能涉及：

- visibility improvement
- reachability
- target proximity
- successful grasp
- collision penalty
- excessive movement penalty
- action smoothness

不要在场景没稳定前开始调 reward。

## Reset（重置）

必须显式控制：

- base pose
- xArm home
- G2 state
- target pose
- occluder pose
- camera validity
- scene randomization

之前 nonzero home 暴露的问题说明：

> Reset 不能依赖“碰巧正确的默认状态”。

---

# 8. RL / IL 阶段

在开始 RL 前必须确认：

```text
Base stable
Arm stable
Gripper stable
Camera contract stable
Scene reset stable
Observation/action contract stable
```

再进入：

- RL
- imitation learning
- RL + IL
- curriculum
- domain randomization

具体采用：

```text
DirectRLEnv
或
ManagerBasedRLEnv
```

目前暂不决定。

需要先系统查看 Isaac Lab 官方示例，再根据任务复杂度选择。

这也是项目第二次正式架构重构的时间点。

---

# 9. ROS2 / 真机最小闭环

不要把 ROS2 放进 Isaac vectorized training loop。

真机部署时：

```text
ROS2 perception / robot states
        ↓
RealObservationAdapter
        ↓
Policy inference
        ↓
RealActionAdapter
        ↓
base / xArm / G2
```

Nav2：

```text
global navigation
```

Learned policy：

```text
table-front local mobile manipulation
```

需要明确 mode switch，例如：

```text
NAVIGATION
→ LOCAL_MANIPULATION
→ GRASP
→ DONE / RECOVERY
```

---

# 10. 实车底盘辨识

当前真实 STM32 chain 已经审计：

```text
ROS Twist
→ USB packet
→ STM32
→ mecanum inverse
→ wheel target
→ PI
→ CAN current
```

但真实底盘仍缺少正式辨识：

- actual vx tracking
- actual vy tracking
- actual wz tracking
- deadzone
- acceleration
- lag
- delay
- lateral loss
- asymmetry

而且历史 teleop 经验与当前 STM32 source clamp 存在矛盾。

所以：

```text
不要把 current STM32 software clamp
当成真实物理速度上限
```

后续需要单独做 real-base identification。

得到数据后，可以决定：

```text
A. 修改 nominal action limits
B. Sim response model
C. domain randomization
D. Real adapter compensation
```

---

# 11. 配置管理规划

当前已经建立：

```text
mobile_manipulator/config/
├── base_control_cfg.py
└── arm_control_cfg.py
```

未来按需要增加：

```text
config/
├── base_control_cfg.py
├── arm_control_cfg.py
├── gripper_control_cfg.py
├── camera_cfg.py
├── runtime_cfg.py
├── sim2real_cfg.py
└── task_cfg.py
```

不是现在全部创建空文件，而是相应模块出现时再增加。

## 11.1 Base config

负责：

```text
nominal command bounds
未来可能：
acceleration bounds
deadzone model
response time constants
delay/noise parameters
```

不负责：

- geometry
- wheel mesh
- mass
- inertia

## 11.2 Arm config

负责：

- joint names
- default home pose
- runtime control configuration
- actuator control override

目前：

```text
stiffness
damping
effort_limit_sim
velocity_limit_sim
```

均为 `None`，继续继承 authored USD。

不要为了配置完整而复制 runtime 数值。

## 11.3 Gripper config

Beta3 建立：

- drive joint
- open/closed mapping
- command range
- velocity/effort
- normalized action mapping

## 11.4 Camera config

Camera 阶段建立：

- resolution
- intrinsics / FOV
- clipping range
- depth preprocessing
- frame
- update rate

## 11.5 Sim2Real config

真机辨识后再建立，可能包含：

```text
base response model
latency
noise
scale bias
camera noise
randomization range
```

不能现在凭经验填数字。

## 11.6 Task config

真正开始任务环境后才建立：

- scene bounds
- randomization
- observations
- actions
- rewards
- termination
- curriculum

---

# 12. CPU / GPU 统一开关设计

目标：

> 笔记本开发时可以使用 CPU simulation / tensor device；服务器上通过一处配置或一个命令行参数切换到 GPU，不修改业务代码。

## 12.1 先区分概念

当前日志中的：

```text
AppLauncher: Using device: cpu
```

主要指：

```text
simulation / tensor computation device
```

不表示 Isaac Sim 完全不使用 GPU。

GUI / RTX rendering 仍然会使用 NVIDIA GPU。

## 12.2 建议建立 RuntimeConfig

后续新增：

```text
config/runtime_cfg.py
```

概念结构：

```python
RuntimeCfg:
    device = "cpu"
```

允许：

```text
cpu
cuda:0
cuda:1
```

等值。

默认值不能散落在各脚本中。

## 12.3 命令行覆盖

推荐支持：

```bash
python scripts/...py --device cpu
```

服务器：

```bash
python scripts/...py --device cuda:0
```

优先级：

```text
CLI override
    ↓
RuntimeCfg default
```

迁移服务器不改代码，只改启动参数。

## 12.4 Device 向下传播

统一 device 最终要传播给：

- AppLauncher
- SimulationCfg / SimulationContext
- tensor creation
- environment
- RL framework

避免：

```python
torch.tensor(..., device="cpu")
```

或：

```python
.cuda()
```

这种硬编码。

优先使用：

```text
robot.device
env.device
runtime_cfg.device
```

或 Isaac Lab runtime object 提供的 device。

## 12.5 Tensor 创建规则

后续：

- action
- observation
- target
- mask
- reward

都应该直接创建在正确 device 上。

避免反复：

```text
CPU → GPU → CPU → GPU
```

造成训练时同步和性能损失。

## 12.6 CPU / GPU smoke

后续增加：

```text
CPU smoke
GPU smoke
```

至少检查：

- robot load
- arm command
- base command
- gripper command
- camera
- one environment step

不要求每次完整 regression 都 CPU/GPU 双跑。

## 12.7 Laptop / Server 使用原则

### Laptop RTX 2060 6 GB

用途：

- GUI
- 模型检查
- 小场景
- controller/debug
- smoke test

不追求大规模 vectorized env。

### Server A：2×3070Ti 8 GB

用途：

- 日常训练
- 中等规模并行环境

### Server B：2×3090 24 GB

用途：

- camera-heavy
- 大 batch
- contact-heavy
- 最终训练 / ablation

第一阶段只支持：

```text
single selected device
```

例如：

```text
cuda:0
```

不要现在引入 multi-GPU 复杂度。

---

# 13. 项目目录结构规划

当前 package 内：

```text
mobile_manipulator/
├── assets/
├── config/
├── control/
└── scene/
```

这个方向基本合理。

## 13.1 `mobile_manipulator/assets/`

表示：

```text
Isaac Lab robot asset configuration
```

例如：

```text
mobile_manipulator_cfg.py
```

负责组装：

- UsdFileCfg
- ArticulationCfg
- InitialStateCfg
- actuator attachment

它和 `config/` 不冲突。

## 13.2 `mobile_manipulator/config/`

表示：

```text
项目自己的可调 runtime/control parameters
```

## 13.3 `mobile_manipulator/control/`

表示：

```text
可复用控制/状态逻辑
```

例如：

- `planar_base.py`
- `arm_state.py`

## 13.4 `mobile_manipulator/scene/`

表示：

```text
仿真场景/物理支撑逻辑
```

目前：

```text
planar_support.py
```

以后可能增加：

- table scene
- object spawning
- occluder setup

---

# 14. `scripts/` 目录待整理

当前 `scripts/` 已混合：

- GUI demo
- model importer
- tests
- diagnostics
- regression
- metrics
- summarize
- smoke

继续平铺会越来越难维护。

第一次工程卫生重构可考虑：

```text
scripts/
├── demos/
├── tools/
└── diagnostics/
```

以及单独：

```text
tests/
├── arm/
├── base/
├── integration/
└── regression/
```

核心原则：

```text
Python package
→ 可复用实现

scripts
→ 用户主动运行的 entry point

tests
→ 验证

generated
→ 输出结果
```

例如：

```text
demo_mobile_manipulator_gui.py
```

属于：

```text
scripts/demos/
```

但：

```text
demo_keyboard.py
```

本质上已经是可复用组件，长期更合理的位置可能是：

```text
mobile_manipulator/teleop/keyboard.py
```

然后 demo script 只负责：

```text
AppLauncher
scene
robot
keyboard component
loop
shutdown
```

模型生成/导入类：

```text
generate_urdf
import_usd
postprocess collisionfix
```

属于：

```text
scripts/tools/
```

诊断类：

- contact diagnostic
- collision audit
- joint-limit audit

属于：

```text
scripts/diagnostics/
```

真正自动 regression 更倾向放：

```text
tests/
```

---

# 15. 两次重构策略

## 第一次：现在

目标：

```text
工程卫生
```

只整理已经明确的东西：

- scripts 分类
- tests 分类
- shared logic 从 scripts 抽回 package
- config/control/assets/scene 语义明确

不改变 task architecture。

## 第二次：正式开始 RL Task 时

在已经确定：

- gripper
- camera
- scene
- common action/observation
- Direct vs Manager-Based

之后，再做：

```text
tasks/
mdp/
env_cfg.py
agents/
```

等 Isaac Lab task architecture 重构。

不要现在提前创建大量空的：

```text
mdp/
managers/
interfaces/
adapters/
utils/
```

---

# 16. 顶层 assets 与 package 内 assets

当前存在：

```text
project_root/assets/
```

以及：

```text
mobile_manipulator/assets/
```

二者语义不同：

```text
root assets
→ USD / physical data asset

package assets
→ Python Isaac Lab asset config
```

长期容易混淆。

但当前 USD pipeline 已经稳定，不建议现在贸然搬路径。

未来项目结构稳定后可以考虑：

```text
mobile_manipulator/assets/
├── mobile_manipulator_cfg.py
└── data/
    └── *.usd
```

但这是第二级结构整理，不是当前必须动作。

---

# 17. 单一事实来源原则

## Geometry / physical facts

唯一来源：

```text
Xacro / URDF / USD
```

例如：

- arm mount xyz/rpy
- link mass
- inertia
- joint origin
- geometry
- collision

不要复制到 Python control config。

## Control/runtime parameters

来源：

```text
config/
```

例如：

- base nominal command bounds
- arm home pose
- gripper command mapping
- runtime device

## Algorithms

来源：

```text
control/
```

例如：

- planar controller
- arm runtime state helper
- future gripper adapter

## Task definition

来源：

```text
tasks/
```

以后加入：

- obs
- action
- reward
- termination
- curriculum
- randomization

---

# 18. Common Action 契约

最终策略层动作概念上统一：

```text
Action
├── base
│   ├── vx
│   ├── vy
│   └── wz
├── arm
│   └── q[6]
└── gripper
    └── g
```

将来 RL 如果输出 normalized action：

```text
u ∈ [-1,1]
```

Base 可映射：

```text
vx = u0 * 1.5
vy = u1 * 2.0
wz = u2 * 1.5
```

但 normalized → physical mapping 应属于：

```text
ActionAdapter
```

而不是散在 task/policy/controller 中。

---

# 19. Common Observation 契约

未来 observation 不应直接等同于 Isaac tensor collection。

应有中间语义层：

```text
Observation
├── proprioception
│   ├── arm_joint_pos
│   ├── arm_joint_vel
│   ├── gripper_state
│   └── base_state
├── vision
│   ├── rgb
│   └── depth
└── metadata
    ├── timestamp
    └── validity
```

Sim 和 Real 都转换到这套 contract。

---

# 20. 特权信息原则

可以在仿真使用：

```text
object GT pose
occluder GT pose
contact GT
distance GT
visibility GT
```

但必须严格区分：

```text
Actor observation
```

和：

```text
Privileged / training-only information
```

后者可用于：

- reward
- critic
- teacher
- curriculum
- evaluation

不要把 Sim2Real 难题藏在 Actor 的仿真 GT 输入中。

---

# 21. Reset / Initialization 是核心能力

当前 nonzero arm home 的 bug 已经证明：

> Reset 不能作为脚本里的附属逻辑。

以后所有机器人和 task reset 必须显式设计。

至少包括：

```text
base state
arm state
gripper state
object state
occluder state
camera/timestamp validity
randomization
controller target
```

每次 reset 后：

```text
state
target
observation
```

必须一致。

---

# 22. 测试分层

## Unit（单元）

测试：

- config
- action mapping
- key normalization
- adapter
- clamp

不启动完整 physics。

## Component（组件）

测试：

- arm
- base
- gripper
- camera

## Integration（集成）

测试：

```text
base + arm
base + arm + gripper
robot + camera
robot + scene
```

## Regression（回归）

对应正式阶段：

```text
beta1
beta2
beta3
camera
task
```

Acceptance JSON 只能代表：

```text
当前代码 + 当前配置
```

修改正式 home pose / actuator / base limits 后必须重跑相关 acceptance。

---

# 23. COMMAND / README / 设计文档分工

## README.md

回答：

```text
项目是什么
开发到了哪里
最近改了什么
如何快速理解项目
```

## COMMAND.md

回答：

```text
我要做某件事，应该敲什么命令
```

只保存用户主动运行的稳定 entrypoint。

## BETA*.md

回答：

```text
某个阶段为什么这么设计
如何验收
有什么限制
```

## SIM2REAL_INTERFACE.md

回答：

```text
sim / real 统一接口到底是什么
```

## 本文

回答：

```text
整个 Isaac 项目接下来往哪里推进
```

---

# 24. 当前推荐里程碑

```text
M0
当前 GUI keyboard bug 收尾
+
nonzero arm home / beta1 hold error 分析
│
▼
M1
G2 beta3
│
▼
M2
Sim2Real Interface Contract
│
▼
M3
CPU/GPU Runtime Device 配置统一
（可与 M1/M2 工程整理一起做）
│
▼
M4
Camera / RealSense-compatible observation
│
▼
M5
Basic table + target + occluder scene
│
▼
M6
Task observation/action/reset/reward skeleton
│
▼
M7
RL / IL baseline
│
▼
M8
Domain randomization / perception robustness
│
▼
M9
Real adapters + ROS2 minimal closed loop
│
▼
M10
Real-base identification / Sim2Real calibration
│
▼
M11
真实桌前遮挡抓取验证
```

---

# 25. 当前暂缓的事项

1. 不因为 Isaac Lab 已经能跑就提前开始 RL。
2. 不提前搭一大堆空的 MDP/manager 文件。
3. 不把 ROS2 放进 vectorized training loop。
4. 不做详细麦克纳姆 roller physics。
5. 不把真机未知动力学硬编码成“仿真物理事实”。
6. 不使用 Actor 的 sim-only GT。
7. 不让 sim camera 与 RealSense 参数脱节。
8. 不同时维护多套 base/arm/gripper action ranges。
9. 不把 geometry 参数复制到 control config。
10. 不因为一个 acceptance fail 就先放宽 threshold。

---

# 26. 下一步具体建议

### 1. 当前 Codex 工作恢复后

完成：

```text
keyboard enum/str normalization
```

### 2. 单独分析

```text
nonzero home 下 joint3 ≈2.9° hold deviation
```

明确是：

- 瞬态
- steady state
- gravity load
- inherited drive capability
- 测试门限问题

### 3. 学习 Isaac Lab 官方例程

重点只看：

- ArticulationCfg / robot asset cfg
- standalone AppLauncher / SimulationContext
- InteractiveScene
- DirectRLEnv / ManagerBasedRLEnv 的目录结构

目的不是立刻学 RL，而是为第一次工程目录重构做判断。

### 4. 第一次工程卫生重构

整理：

```text
scripts
tests
package reusable code
```

边界。

### 5. 开始 G2 beta3

完成执行端。

### 6. 编写 SIM2REAL_INTERFACE.md

之后才进入 camera。

---

# 27. 一句话总览

```text
先把机器人“能稳定怎么动”做完整
        ↓
再冻结 sim / real 共用接口
        ↓
再让机器人“看到什么”
        ↓
再定义“任务是什么”
        ↓
最后才训练“策略怎么学”
        ↓
并始终保证同一套接口可以落到真实 ROS2 / xArm / STM32 / G2 上
```

这条顺序的目标不是追求形式完整，而是尽量减少后续从 Isaac 仿真迁移到真机时的大规模返工。
