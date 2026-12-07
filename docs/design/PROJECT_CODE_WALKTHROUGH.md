# mobile_manipulator 当前源码阅读指南

> 2026-12-06 当前状态补充：默认 parallel，唯一选择值位于 `mobile_manipulator/config/values/gripper.yaml: selection.type`，`gripper_cfg.py` 负责读取。旧正文中直接编辑 GRIPPER_TYPE 的操作说明为历史入口；蓝色遮挡物现已动态化。历史 PASS/FAIL 保留原范围；本轮仅完成离线检查，物理回归 NOT RUN，见 [收尾报告](../version_log/FOUNDATION_PRE_RL_FREEZE.md)。

## 1. 文档范围与当前版本

- 生成日期：2026-10-14（Asia/Shanghai）。2026-10-15 仅对配置迁移涉及的目录树与条目作局部更新，详见 [PROJECT_CONFIGURATION.md](PROJECT_CONFIGURATION.md)。其余行号、审阅发现和原始只读检查记录仍对应初版；上一轮动态蓝块的现状以 [SCENE_INFRASTRUCTURE.md](SCENE_INFRASTRUCTURE.md) 为准。
- 审阅时 Git HEAD：`d5445bdb6cf309b99c9121ad347dec8e280f6b16`。
- **依据：当前工作区实际文件，包含已修改但未提交、以及未跟踪的有效源码，不仅是 HEAD。** HEAD 只标识基线，不能单独复现本指南描述的工作区。
- 实际逐文件扫描范围：项目根目录下的 `mobile_manipulator/` 正式 Python 包、`launch/` 用户入口；未将同名项目根目录误当成 Python 包。
- 当前数量（配置迁移后）：正式包 **47 个 `.py`**，入口目录 **8 个 `.py`**，合计 **55 个 Python 文件**，包含全部 `__init__.py`；另有 **6 个 YAML 配置文件**。Python 保留 dataclass、派生计算及构造接口，YAML 保存纯数据默认值。以下初版 Git 状态和只读检查记录保留为历史，不代表配置迁移后的最终状态。
- 另保留 `launch/missions/README.md` 的位置及简述：它是说明文档，不计入源码/运行配置数。排除 `__pycache__`、`.pyc` 缓存；没有因名称像历史文件而排除任何 Python 文件。
- 开始检查时有 **8 个已跟踪文件修改、15 个未跟踪文件**；`git diff --check` 无输出。指定范围内的已修改文件为 GUI、资产配置、夹爪控制、真值抓取、遮挡任务；未跟踪的有效源码为 `gripper_cfg.py`、`gripper_parallel_control_cfg.py`、`gripper_visuals.py`、`wheel_visuals.py`。其他既有改动不属于本轮修改范围。
- 本轮只读源码、解析 AST 和检索调用引用；不导入运行模块，不启动 Isaac Sim，不运行 Mission、验收或硬件负载测试。因此本文说明的是**静态可确认的实现和调用路径**，不提供新的仿真 PASS 结论。

本文所有源文件标题使用项目根目录相对路径。链接目标添加 `../../`，是因为本文位于 `docs/design/`，这样在 Markdown 浏览器中仍能正确跳转。重要符号旁的行号对应本次工作区，后续源码改变后可能移动。

阅读建议：先看第 4 节功能定位索引和第 5 节运行流程，再按第 3 节打开文件。第 6 节区分已确认的问题/限制和待人工审阅的疑点；它不是整改计划。

## 2. 完整目录树

以下按目录内名称顺序列出，先正式包，再入口；第 3 节保持同一顺序。目录树来自文件系统递归遍历，包含未跟踪文件。

```text
mobile_manipulator/
├── __init__.py
├── assets/
│   ├── __init__.py
│   └── mobile_manipulator_cfg.py
├── config/
│   ├── __init__.py
│   ├── arm_control_cfg.py
│   ├── base_control_cfg.py
│   ├── camera_cfg.py
│   ├── camera_demo_cfg.py
│   ├── gripper_cfg.py
│   ├── gripper_control_cfg.py
│   ├── gripper_parallel_control_cfg.py
│   ├── runtime_cfg.py
│   ├── simulation_cfg.py
│   ├── yaml_loader.py
│   └── values/
│       ├── arm.yaml
│       ├── base.yaml
│       ├── camera.yaml
│       ├── gripper.yaml
│       ├── runtime.yaml
│       └── simulation.yaml
├── control/
│   ├── __init__.py
│   ├── arm_kinematics.py
│   ├── arm_state.py
│   ├── arm_target.py
│   ├── contact_safety.py
│   ├── gripper_target.py
│   └── planar_base.py
├── project_paths.py
├── scene/
│   ├── __init__.py
│   ├── base_table_safety.py
│   ├── collision_geometry.py
│   ├── contact_observation.py
│   ├── contact_policy.py
│   ├── gpu_contact_reports.py
│   ├── gripper_visuals.py
│   ├── planar_support.py
│   ├── runtime_base_safety.py
│   ├── scene_cfg.py
│   ├── tabletop_scene.py
│   └── wheel_visuals.py
├── sensors/
│   ├── __init__.py
│   ├── wrist_camera.py
│   └── wrist_camera_demo.py
├── tasks/
│   ├── __init__.py
│   ├── ground_truth_grasp.py
│   ├── ground_truth_grasp_rgbd.py
│   ├── occlusion_scene.py
│   └── safety.py
└── teleop/
    ├── __init__.py
    ├── arm_cartesian.py
    ├── keyboard.py
    ├── module_log.py
    └── runtime_command_server.py
launch/
├── control/
│   ├── send_arm_target.py
│   ├── send_gripper_target.py
│   └── send_runtime_command.py
├── missions/
│   ├── 01_ground_truth_grasp.py
│   ├── 02_ground_truth_grasp_rgbd.py
│   ├── 03_occlusion_scene.py
│   ├── README.md                 # 说明文档，非运行时配置
│   └── __init__.py
└── mobile_manipulator_gui.py
```

## 3. 按目录逐文件介绍

### mobile_manipulator/__init__.py

[打开源码](../../mobile_manipulator/__init__.py)。只有包用途说明，没有初始化逻辑、导出或注册行为。导入子模块时经过此包；真正需要 Isaac 的模块应在 AppLauncher 后导入，纯配置/协议模块可提前使用。

### mobile_manipulator/assets/__init__.py

[打开源码](../../mobile_manipulator/assets/__init__.py)。从 `mobile_manipulator_cfg` 导出 `ARM_JOINT_NAMES` 和 `MOBILE_MANIPULATOR_CFG`，并设置 `__all__`。GUI 从这里读取机械臂名称；`get_robot_cfg` 则由 GUI 直接从子模块导入。这里不是延迟导入，会连带加载 Isaac Lab 的资产配置类型。

### mobile_manipulator/assets/mobile_manipulator_cfg.py

[打开源码](../../mobile_manipulator/assets/mobile_manipulator_cfg.py)。

**主要职责：** 定义机器人 Articulation 的加载、初态和执行器配置，并提供当前夹爪类型对应的资产配置副本。区分保留旧资产的常量与正式 GUI 使用的选择函数，是理解当前工作区的重要入口。

**主要实现内容：** `MOBILE_MANIPULATOR_CFG`（L15）引用 `assets/mobile_manipulator_v02_collisionfix.usd`，设置浮动根初始高度 0.03 m、Arm 初态、旧六关节夹爪和隐式执行器；`get_robot_cfg`（L44）复制它，选择 `parallel` 时改为 `description/parallel_gripper.usda`、两个平移关节及打开初态。Arm 的 stiffness/damping 等默认 `None`，继承资产设置。

**输入与输出：** 输入可选夹爪类型与集中配置；输出 `ArticulationCfg`。函数只检查平行资产是否存在并组装配置，不生成 USD，也不在此重新写入平行夹爪 Drive 参数。

**调用关系：** GUI `Demo.__init__ → Articulation(get_robot_cfg(GRIPPER_TYPE))`。依赖 `project_paths`、`arm_control_cfg`、夹爪选择配置、Isaac Lab。直接使用旧常量的外部诊断仍得到旧模型，不受 GUI 选择函数影响。

### mobile_manipulator/config/__init__.py

[打开源码](../../mobile_manipulator/config/__init__.py)。集中导出 Base/Arm 的配置对象、类型和来源字符串，不导出相机、夹爪、通信或仿真配置。无 simulator 依赖；GUI、控制器、键盘和协议模块会提前导入它。

### mobile_manipulator/config/values/arm.yaml

[打开配置](../../mobile_manipulator/config/values/arm.yaml)。保存 Arm 初始六角度（rad）、继承式 actuator 设置、开发/Cartesian 速度及原拒绝阈值。`null` 表示不在 Isaac Lab 中覆盖资产现有设置，并非将其设为零。`ArmControlCfg` 经类型和范围校验后继续导出 `ARM_CONTROL_CFG`，下游接口不变。

### mobile_manipulator/config/arm_control_cfg.py

[打开源码](../../mobile_manipulator/config/arm_control_cfg.py)。

**主要职责：** 定义 xArm6 的关节顺序、初始绝对关节角、继承式 actuator 配置，以及人工命令速度和 Cartesian jog 拒绝阈值。

**主要实现内容：** 不可变 `ArmControlCfg`、`ARM_CONTROL_CFG`（默认数据来自 `arm.yaml`）；`initial_joint_pos_dict` 将六角度映射为关节名。`development_motion_speed_rad_s=π/4` 用于开发命令插值；Cartesian 默认 0.10 m/s、30 deg/s；tracking 阈值为 0.01 m、0.05 rad，IK 单步阈值 0.04 rad。`__post_init__` 校验名称、初态和这些速度/阈值。

**配置流向：** 资产配置读取初态和 actuator 字段；`arm_state` 负责实际初始化与回读；`arm_target` 读取插值速度；GUI CLI 以 Cartesian 速度为默认值并可覆盖本次实例；`arm_cartesian` 使用速度和拒绝阈值，任务读取开发速度。机械关节极限来自运行资产/PhysX，未在此重复定义。

### mobile_manipulator/config/values/base.yaml

[打开配置](../../mobile_manipulator/config/values/base.yaml)。保存 body-frame 的 vx/vy/wz 三轴上限（m/s、m/s、rad/s）。`BaseCommandLimits` 加载并派生键盘调速上限，原 `BASE_COMMAND_LIMITS` 供控制器和 TCP 读取。

### mobile_manipulator/config/base_control_cfg.py

[打开源码](../../mobile_manipulator/config/base_control_cfg.py)。

**主要职责：** 给 body-frame Base Common Action 提供名义仿真逐轴上限，不代表真实底盘标定。

**主要实现内容及流向：** `BaseCommandLimits` 从 `base.yaml` 读取 `vx_max=1.5`、`vy_max=2.0` m/s、`wz_max=1.5` rad/s；`axis_maxima` 供 `PlanarBaseController.compute` 逐轴截断及 TCP 协议校验。`linear_speed_setting_max=max(vx_max,vy_max)` 与 yaw 上限供键盘调速和 GUI 参数校验。键盘的单一线速度设置并不取消控制器最终逐轴限幅。

### mobile_manipulator/config/values/camera.yaml

[打开配置](../../mobile_manipulator/config/values/camera.yaml)。`sensor` 保存图像尺寸、更新周期、optics 与 offset；`calibration` 保存原 K、畸变及候选外参数组。`camera_cfg.py` 保留 profile 选择、frame 关联与校验，导出接口及传给 WristCamera 的数值不变。

### mobile_manipulator/config/camera_cfg.py

[打开源码](../../mobile_manipulator/config/camera_cfg.py)。

**主要职责：** 定义腕部相机 profile、传感器采样和光学参数，以及可选标定内外参。

**主要实现内容：** `WristCameraConfig` 从 `camera.yaml` 读取默认数据：640×480、1/30 s、裁剪 0.02–10 m、`distance_to_image_plane` 米制 Z-depth，安装在已有 optical frame；`requested_intrinsics`、`prim_path` 提供派生值。`get_wrist_camera_config` 通过 `replace` 生成 `sim_default`、`real_intrinsics`、`real_extrinsics_candidate` 副本；preview 参数只覆盖副本。

**配置流向：** GUI 在 AppLauncher 前选择 profile 并启用 camera rendering，之后交给 `WristCamera` 创建 sensor。`REAL_CALIBRATION_SOURCE` 只是 `CarNav/src/mission/config/camera_config.yaml` 的来源说明，运行时不读取那个路径；实际数值现位于 `camera.yaml` 的 `calibration` 段，由本文件校验并按原常量名导出。畸变系数用于记录，当前 pinhole 不渲染畸变；candidate 外参由 `WristCamera` 映射至 link6，不能视为真机外参已验收。

### mobile_manipulator/config/camera_demo_cfg.py

[打开源码](../../mobile_manipulator/config/camera_demo_cfg.py)。

**主要职责及接口：** `resolve_camera_observation_pose` 按 profile/显式名字返回观察姿态名和 joint5 角度：`sim-default` 为 40°，`real-intrinsics` 为 34°。这里只定义观察例程参数，不是 Arm home。`PROVISIONAL_TARGET_IMAGE_MARGIN_PX=25` 供目标投影取证使用。

**调用关系：** `wrist_camera_demo`、Mission 02/03、`send_arm_target --observation` 读取；GUI 与 Mission 02 入口读取允许的姿态名。调用方复制 home 后替换 joint5，再经过共同关节命令接口。

### mobile_manipulator/config/values/gripper.yaml

[打开配置](../../mobile_manipulator/config/values/gripper.yaml)。统一保存默认类型、旧 G1 与 parallel 的运行/构建数据；默认仍是 parallel，Common Action 仍为 0 关闭、1 打开。三个 Python 配置模块各读取对应段。构建字段修改不会自动更新 USDA，详见配置说明的生效阶段表。

### mobile_manipulator/config/gripper_cfg.py

[打开源码](../../mobile_manipulator/config/gripper_cfg.py)。

**主要职责及接口：** 统一选择 `legacy_g1` 或 `parallel`；当前 `GRIPPER_TYPE='parallel'`，数据来源为 `gripper.yaml` 的 `selection.type`。`resolve_gripper_type` 校验选择，`get_gripper_cfg` 返回对应不可变配置对象。

**调用关系：** GUI 在启动时读取一次类型，再将同一选择分别传给 `get_robot_cfg` 和 `GripperTarget`，对齐模型与控制。不是运行中热替换，也没有 GUI `--gripper-type` 参数。这个新文件属于本次扫描时未跟踪的有效成果。

### mobile_manipulator/config/gripper_control_cfg.py

[打开源码](../../mobile_manipulator/config/gripper_control_cfg.py)。

**主要职责：** 保留 G1 functional surrogate 的单 driver、五 follower、开度到转角映射及 mimic 工程参数。

**主要配置与流向：** `GripperControlCfg` 从 `gripper.yaml` 的 `legacy_g1` 段读取纯数据，关节结构留在 Python：`xarm_drive_joint`，`q_min=0`、`q_max=0.85` rad，关闭 0.85、打开 0、初始 `g=1`。`GripperTarget` 的默认实参仍为这个旧配置，但 GUI 会显式传入选择后的配置。`mimic_natural_frequency=400`、`mimic_damping_ratio=1` 被范围外的模型工具 `tools/model/gripper_mimic_tools.py` 使用，不是 GUI 每步重新设置的参数。`occlusion_scene` 还用 driver 名识别旧走廊参考是否适用。

### mobile_manipulator/config/gripper_parallel_control_cfg.py

[打开源码](../../mobile_manipulator/config/gripper_parallel_control_cfg.py)。

**主要职责：** 给平行夹爪提供平移关节映射、目标限速、到位容差及资产构建所需的工程参数，单位采用 SI。

**主要实现内容：** `ParallelGripperCfg` 从 `gripper.yaml` 的 `parallel` 段读取纯数据，保留关节名与派生属性：左右两个关节，driver 为 `xarm_parallel_left_joint`，从关闭 0 到打开 0.043 m；最小指间净空 0.002 m；`max_target_speed=0.04` m/s；开闭容差均 0.001 m。还定义指体尺寸/质量/位置、TCP、Drive stiffness/damping/max_force/max_velocity；`reset_joint_names` 返回两个关节。

**配置流向：** `GripperTarget` 读取映射、reset 名称及目标速度；抓取任务读取开闭容差。尺寸、质量、Drive 等由范围外的 `tools/model/build_parallel_gripper.py` 构建进资产；GUI 通过 `get_robot_cfg` 加载已有 USDA，执行器保持继承。因此仅编辑构建字段不会自动重建资产。`tcp_position` 仅检索到测试断言读取，未见运行/构建消费点，列为字段级“当前运行调用关系待确认”，不据此删除。

### mobile_manipulator/config/values/runtime.yaml

[打开配置](../../mobile_manipulator/config/values/runtime.yaml)。保存共用 TCP 地址/端口、消息/队列限制、墙钟超时与 Base 租期。`RuntimeCfg` 检查类型、正值、端口及租期关系后导出原 `RUNTIME_CFG`，服务端和客户端共用。

### mobile_manipulator/config/runtime_cfg.py

[打开源码](../../mobile_manipulator/config/runtime_cfg.py)。`RuntimeCfg/RUNTIME_CFG` 从 `runtime.yaml` 加载并校验本机 TCP 传输默认值：`127.0.0.1:49321`、4096 字节、2 s I/O 超时、128 条待执行队列、默认 Base 租期 0.5 s/最大 5 s、轮询 0.05 s。`runtime_command_server` 读取服务参数，`send_runtime_command` 读取默认租期；租期按墙钟计算，不是仿真步数。

### mobile_manipulator/config/values/simulation.yaml

[打开配置](../../mobile_manipulator/config/values/simulation.yaml)。保存历史设备默认 cpu、原 1/120 s 步长和 performance 渲染默认。`ProjectSimulationCfg` 负责校验，GUI 仍允许显式 CLI 覆盖，不自动按本机硬件改参数。

### mobile_manipulator/config/simulation_cfg.py

[打开源码](../../mobile_manipulator/config/simulation_cfg.py)。`ProjectSimulationCfg/SIMULATION_CFG` 从 `simulation.yaml` 加载并校验历史默认 `cpu`、物理步长 `1/120` s、渲染模式 `performance`；`validate_device` 接受 `cpu`、`cuda`、`cuda:N`，不重映射索引。GUI 以其设置 CLI 默认及 `SimulationContext`，抓取任务和夹爪目标限速引用步长。代码默认值不是根据当前硬件自动选择设备；实际启动仍需遵守项目设备规则。本轮未启动。

### mobile_manipulator/config/yaml_loader.py

[打开源码](../../mobile_manipulator/config/yaml_loader.py)。纯 Python/PyYAML 加载器，以模块目录定位 YAML；`CONFIG_DIR` 指向同目录下的 `values/`，`load_values` 校验段、键和类型，拒绝缺失/重复/多余字段及非法数值；`yaml_defaults` 在标准 frozen dataclass 构造前填充没有 Python 默认值的字段，并保留构造/replace 校验。序列恢复为 tuple，缺失或非法配置不会静默回退；不导入 Isaac。所有迁移后的配置模块依赖此文件。

### mobile_manipulator/control/__init__.py

[打开源码](../../mobile_manipulator/control/__init__.py)。通过 `__getattr__` 延迟导出 `PlanarBaseController`、兼容类型 `PlanarBaseControllerCfg` 和 `apply_configured_arm_initial_state`；未知名称抛 `AttributeError`。使纯命令模块可以在没有 Isaac/Kit 时被单独导入，GUI 在 AppLauncher 后使用这些导出。

### mobile_manipulator/control/arm_kinematics.py

[打开源码](../../mobile_manipulator/control/arm_kinematics.py)。

**主要职责：** 从版本化 URDF 提取本机器人的六关节 Arm 路径，计算 arm-base 坐标中的末端 FK 和几何 Jacobian。

**主要实现内容：** `UrdfArmChain`（L12）默认从 `xarm_link_base` 到 `xarm_xarm_gripper_base_link`，验证非固定关节顺序与配置一致；`fixed_transform`（L39）求纯固定链变换；`fk_jacobian(q)`（L52）返回位置、SciPy Rotation、6×6 Jacobian。

**输入与输出及关系：** 输入 URDF 路径和六个 rad 关节角；只计算几何，不写仿真。`ArmCartesianTeleop` 和 `ground_truth_grasp` 共享它，再把其结果交给 Isaac Lab DLS。URDF 来自 `description/runtime/kinematics_v02.urdf`；它不是加载机器人 USD 的入口。

### mobile_manipulator/control/arm_state.py

[打开源码](../../mobile_manipulator/control/arm_state.py)。

**主要职责：** 在 Articulation 已初始化后，显式写入配置中的 Arm 初态、零速度和同一位置 hold target，并核验 PhysX 回读。

**主要实现内容：** `apply_configured_arm_initial_state`（L32）查找六关节及可选 env_ids，检查 default buffer，写入 state，读取 PhysX DOF 位置/速度，再提交位置/速度目标；`verify_arm_state` 使用 1e-6 绝对/相对容差；`AppliedArmInitialState` 携带 ids、tensor 和验证字典。

**调用关系：** GUI 初始化和 whole-scene reset 使用其返回值建立 `arm_home`。依赖 Arm 配置和 Torch/Articulation，不修改夹爪、根状态、几何或 gains。实际状态初始化与 `arm_target` 的命令状态初始化是不同职责。

### mobile_manipulator/control/arm_target.py

[打开源码](../../mobile_manipulator/control/arm_target.py)。

**主要职责：** 纯 Python 的六关节命令校验、单位转换和 HOLD/MOVING 轨迹生成，不访问仿真。

**主要实现内容：** `finite_six`、`validate_arm_target`、`validate_speed` 校验输入和可选运行极限；`angles_to_rad` 转换单位；`compute_motion_duration` 用最小 0.5 s 和五次时间缩放峰值 1.875 计算时长。`ArmTargetState.move/advance`（L71/L86）逐步产生绝对 `q_cmd[6]`；名为 `linear` 的模式内部使用五次时间缩放并逐步限速。`step` 模式存在于底层，但本机 TCP 协议只允许 `linear`。

**输入与输出：** 接收目标、dt、速度和可选起始实际角；输出当前命令元组。默认从上一已接受命令开始，不自动当成到位反馈。`cancel` 丢弃旧轨迹；若挂接 `ContactSafety`，`reset/move` 先经过安全许可。

**调用关系：** GUI 每步 `advance` 后写入机器人；TCP、Arm CLI、Cartesian teleop、任务共享校验。`DEFAULT_ARM_TARGET_SPEED_RAD_S` 是对 Arm 配置的兼容导出，不是另一处独立速度定义。

### mobile_manipulator/control/contact_safety.py

[打开源码](../../mobile_manipulator/control/contact_safety.py)。

**主要职责：** Arm/Gripper 共用的接触停止状态机，防止键盘、TCP、轨迹和任务绕过已经触发的 hold。

**主要实现内容：** `ContactSafety.observe`（L54）读取活动/近期接触和危险 starts 计数，调用角色策略判断；首次危险接触采样一次实际 Arm 和夹爪位置，进入 `CONTACT_HOLD` 并增加 `command_epoch`。`request_recovery`（L94）要求人工确认与至少 0.5 s 连续新鲜无危险接触采样，才从 `RECOVERY_PENDING` 回到 `NORMAL`。`generation` 区分 Reset，`command_epoch` 区分取消/恢复。`SafetyStopError` 和 `OperationCancelledError` 分别标识碰撞失败与人工取消/Reset。

**输入与输出：** 输入 observer snapshot、仿真时间、实际关节状态和操作来源；输出 hold target、安全快照或拒绝异常，不直接访问 PhysX。`arm_target/gripper_target` 在执行层替换目标。

**调用关系：** GUI 创建并挂接到 `ArmTargetState`、`GripperTarget`、`ArmCartesianTeleop`；GUI 每步后观察并立即写 hold。TCP 获取简化快照并再次 gate；`tasks.safety` 在步进前后检查票据。它不自动规划退离，也不包办 Base 接触方向过滤。

### mobile_manipulator/control/gripper_target.py

[打开源码](../../mobile_manipulator/control/gripper_target.py)。

**主要职责：** 将统一 `g∈[0,1]` 转为所选夹爪 driver 的绝对关节目标，只主动驱动一个关节。

**主要实现内容：** `validate_gripper_target` 拒绝非数值、非有限和越界输入；`opening_to_joint` 按配置闭/开端点线性映射。`GripperTarget` 校验 driver 名和 PhysX 极限；`set_target` 安全 gate；`joint_target` 返回请求值或安全 hold；`apply`（L48）按可选 `max_target_speed` 限速并设置 driver target，安全 hold 时不使用正常限速。`reset`（L61）写初始开度及零关节速度，平行模型同时重置两个关节。

**输入与输出及关系：** GUI 传入 robot 与选择后的配置，用户/任务传入开度，输出位置 target；每步由 GUI 最终 `write_data_to_sim`。followers 由资产中的 PhysX mimic 耦合；文件默认参数保留旧配置，调用方必须关注是否显式传入新配置。

### mobile_manipulator/control/planar_base.py

[打开源码](../../mobile_manipulator/control/planar_base.py)。

**主要职责：** 实现理想平面 Base 速度写入，公共输入为 body-frame `[vx,vy,wz]`，不是轮电机/牵引力控制。

**主要实现内容：** `PlanarBaseController.compute`（L34）接收 `(3,)` 或 `(num_instances,3)`，校验并逐轴限幅，仅用 root yaw 把 xy 转到 world；保留当前 root COM 的 `vz/wx/wy`。`apply`（L53）调用 `write_root_velocity_to_sim`，返回截断命令和完整 world velocity。接触解算后实际速度可以变化。

**调用关系：** GUI 在安全过滤前调用 `compute`、之后调用 `apply`。依赖 Base 配置、Torch 和 Isaac math。`PlanarBaseControllerCfg` 是旧 `max_vx/max_vy/max_wz` 参数名适配器；正式 GUI 使用 `BaseCommandLimits`，旧诊断仍引用适配器，不能视为废弃文件。

### mobile_manipulator/project_paths.py

[打开源码](../../mobile_manipulator/project_paths.py)。以自身位置推导项目根、`description/`、`assets/`、`generated/`；定义 `KINEMATICS_URDF`、`MERGED_FRAMES_PATH`、`GRASP_CORRIDOR_REFERENCE_PATH`，分别供 FK、轮心映射、旧抓取走廊几何参考使用。只有 Path 构造，不读取资产、不创建输出目录，可在 AppLauncher 前导入。GUI、资产配置、teleop 与任务据此定位文件，不依赖启动时 cwd。

### mobile_manipulator/scene/__init__.py

[打开源码](../../mobile_manipulator/scene/__init__.py)。延迟导出 `PlanarSupportCfg`、`configure_planar_support`、`audit_planar_support`，避免导入纯场景 preset 时提前加载 USD。GUI 通过这里使用支撑设置；其他 scene 类由子模块直接导入。

### mobile_manipulator/scene/base_table_safety.py

[打开源码](../../mobile_manipulator/scene/base_table_safety.py)。

**主要职责：** 保留桌前固定 world +X 边界的保守接近保护，服务 legacy 模式和抓取任务的限定 Base staging。

**主要实现内容：** `BaseTableSafetyCfg` 默认桌前沿 x=0.90 m、安全间距 0.12 m、预测时域 0.15 s；`safe_robot_front_x` 派生边界。`BaseTableSafetyGuard.apply`（L23）用当前机器人前包络和半径估计前进/旋转的侵入，必要时去掉 world +X 速度或 yaw，保留退离和切向分量。

**输入与输出及关系：** 输入 body command、yaw、live 包络与半径；输出 safe command 和原因字典。GUI 创建时用实际 scene 的桌前沿覆盖默认值，在 `legacy_guard_enabled/legacy_base_staging` 时应用。任务 `stage_base_at_table` 临时启用 staging；它不替代真实接触，也不是默认 `manual_safe` 的固定禁区。

### mobile_manipulator/scene/collision_geometry.py

[打开源码](../../mobile_manipulator/scene/collision_geometry.py)。

**主要职责：** 提取实际 USD collider 的保守几何表示，提供距离下界和离线 FK 辅助，不写仿真状态。

**主要实现内容：** `collect_collision_geometry`（L17）读取 Mesh/Cube/Cylinder、mesh-merge collection、刚体归属、enabled/material-independent collision 元信息，明确排除纯 visual；输出刚体局部包围盒，未知 enabled 非 Plane collider 会报错。`world_box` 将其变换为 world OBB；`box_separation`（L90）做 15 轴 SAT；`clearance` 给出最小分离下界和保守 overlap。正距离是下界，非正值不能独立证明实际穿透。

**输入与输出及关系：** GUI 的实时 body pose、USD stage → shape rows/OBB/净空；供 `RuntimeBaseSafety` 近距减速与 latch 清除，供 `GpuContactReports` 身份关联。`joint_margins` 输出关节边界裕度；`UrdfBodyPoses`（L125）从 `base_footprint` 计算全树离线 pose，当前调用见范围外 workspace/contact 分析诊断，正式 GUI 每步不调用这两个辅助接口。Arm 专用 FK 则在 `arm_kinematics.py`。

### mobile_manipulator/scene/contact_observation.py

[打开源码](../../mobile_manipulator/scene/contact_observation.py)。

**主要职责：** 把 CPU PhysX callback 或 GPU tensor 适配事件转为统一接触观测，保存活动 pair、接触点、累计事件及策略结果。

**主要实现内容：** `enable_contact_reporting`（L61）必须在 PhysX 初始化前给 rigid body 开启 report；`classify_contact` 生成历史描述类别；`table_part/collision_signals` 补充桌板/桌腿信号。`ContactObservation`（L72）按 robot.device 选择 backend；`_contact` 处理 FOUND/PERSIST/LOST、角色策略、starts 计数和有界历史；`snapshot`（L191）输出累计/当前标志与 contact details。

**输入与输出：** 输入 stage、支撑轮 collider、robot 和 `ContactPolicy`；输出接触 snapshot，或经 `subscribe` 送给支撑审计、抓取取证的 report。`active_details` 仅包含 `base_filter=True` 的 pair；`pair_details` 包含所有当前 pair，snapshot 的 `active_contact_details` 来自后者，供共享停止重新判断。不要将名字含 occluder 的历史类别直接解释成 stop。

**调用关系：** GUI 创建、每步 update、reset clear、Stop/Play 后 rebind、关闭时 close；`RuntimeBaseSafety` 和 `ContactSafety` 消费不同层面的观测，抓取任务订阅同一 backend。CPU 不需要主动 poll，GPU 在每步后 poll 并通知 listeners。

### mobile_manipulator/scene/contact_policy.py

[打开源码](../../mobile_manipulator/scene/contact_policy.py)。

**主要职责：** 纯 Python 的实体角色解析和接触决策，将“发生什么接触”与“是否停止/过滤”分开。

**主要实现内容：** `EntityRole` 定义 Robot/Fixture/Object/Ground/Unknown；`EntityRoleResolver` 根据最长匹配路径识别实体，禁止覆盖 Robot/Ground 子树角色，并为 GPU body 校验角色不歧义。`robot_group` 将 link1…6 归 Arm、其他 xarm body 归 Gripper，其余归 Base。`ContactDecision` 分别给出 `shared_stop`、`base_filter`、任务事件、self-collision deferred。

**输入与输出及关系：** `ContactPolicy.evaluate(pair)`（L95）接收两个 collider path，返回决策：Robot–Object 放行并记录任务事件；指定 wheel–Ground 正常支撑放行；Robot–Fixture/非支撑 Ground/Unknown 过滤 Base，Arm/Gripper 还触发共享停止；Robot–Robot 暂缓通用自碰撞处置。GUI 使用 `scene_cfg.entity_roles` 和真实轮 collider 构建策略，同时注入 observer 与 safety，避免按颜色、动态/静态属性或旧 category 猜测。

### mobile_manipulator/scene/gpu_contact_reports.py

[打开源码](../../mobile_manipulator/scene/gpu_contact_reports.py)。

**主要职责：** 将 GPU 的 rigid-body/filter 接触 tensor 转为现有 contact-report 消费者能处理的 headers/data。

**主要实现内容：** `GpuContactReports` 建立 contact view，robot bodies 与动态物品作为 sensors，非 robot 几何作为 filters。`_collider`（L49）对单 collider body 精确映射；多 collider 根与地面接触时，用轮 OBB、接触点及表面端点唯一关联支撑轮；无法唯一确认时使用非支撑代表并保守处理。`poll`（L73）读取点/法向/分离/力，产生 FOUND/PERSIST/LOST，记录 `identity_resolution`。

**输入与输出及关系：** `ContactObservation` 仅在 CUDA robot 时创建并轮询它。输入 dt、live body poses；输出兼容 callback 的对象列表。`MAX_CONTACT_POINTS=512` 是适配器回读容量，达到容量或发现非有限数据即报错，不是 PhysX 场景调参。它不等价于 CPU 的精确 collider handle，且当前 filters 不覆盖通用 robot–robot 检测；能力边界必须保留。

### mobile_manipulator/scene/gripper_visuals.py

[打开源码](../../mobile_manipulator/scene/gripper_visuals.py)。

**主要职责：** 根据平行夹爪真实关节位置更新装饰连杆，保留外观连贯性，不建立物理联动。

**主要实现内容：** `ParallelGripperVisuals`（L21）查找 `/World/Robot/xarm_link6/parallel_visuals` 下的左右 outer，读取资产 `visual:jointName/baseAnchor/sourceTip/closedTip/motionAxis` 属性。`outer_link_transform` 对齐装饰铰点并沿杆长缩放；`update` 只写 visual Xform。

**输入与输出及关系：** GUI 初始化、reset、物理步后调用；输入真实 joint_pos，输出 USD 视觉矩阵。旧资产没有此分支时为空操作。与 `GripperTarget` 的 driver target、资产中的指体碰撞各有职责，不驱动物体或接触。

### mobile_manipulator/scene/planar_support.py

[打开源码](../../mobile_manipulator/scene/planar_support.py)。

**主要职责：** 建立理想 holonomic Base 所需的法向轮支撑，并核验运行时材料绑定，避免把固定轮圆柱解释成真实麦克纳姆牵引模型。

**主要实现内容：** `configure_planar_support`（L16）要求四个唯一 Cylinder collider，Ground 下恰有一个 Plane，仅启用该地面 Plane，给轮绑定零摩擦/零恢复材料；`PlanarSupportCfg` 管理 Ground/material path。`audit_planar_support`（L43）读取 PhysX 实际材料路径、combine 规则和场景统计，断言有效摩擦为零与单物理地面。

**输入与输出及关系：** GUI 资产/地面创建后、`sim.reset()` 前调用 configure；reset 初始化 PhysX 后调用 audit 得到报告。只改当前 stage 的支撑设置，不保存回资产；轮视觉模块在另一分支写 Xform，不替代这个物理支撑层。

### mobile_manipulator/scene/runtime_base_safety.py

[打开源码](../../mobile_manipulator/scene/runtime_base_safety.py)。

**主要职责：** 第一次实际危险接触后限制继续侵入的 Base 速度，并在人工模式靠近场景时减速，允许退离。

**主要实现内容：** `filter_contact_command`（L14）将 world xy 速度投影到接触法向允许侧，并保守去除侵入 yaw；`RuntimeBaseSafety.observe`（L65）读取 observer 的 base-filter pairs，记录 contact 点和方向 latch，距离超过 0.005 m 后解除；`apply`（L99）在 body/world 间变换并过滤。`manual_safe` 和 `legacy` 在净空小于 0.04 m 时，将平移加转动表面速度限制到 0.02 m/s；`task` 跳过这层近距减速，但保留接触过滤。

**输入与输出及关系：** 输入 collider 几何、body poses、上一步接触、Base command/yaw/COM；输出 safe command 和诊断字典。GUI 每步写 Base 前调用 apply，步后调用 observe，首次接触后立即写零 Base 命令。净空对象名当前固定为 Table/Occluder，与角色策略的 Object 放行不是同一层规则。

### mobile_manipulator/scene/scene_cfg.py

[打开源码](../../mobile_manipulator/scene/scene_cfg.py)。

**主要职责：** 定义确定性桌面、目标方块和可选遮挡物的几何/材料/角色 preset。

**主要实现内容：** `TabletopSceneCfg`（L15）默认桌面高度 0.40 m、宽 0.80 m、深 0.60 m、前沿 x=0.90 m；目标 5 cm、0.10 kg、中心距前沿 0.10 m，初始离桌 0.002 m。`OccluderCfg` 定义固定蓝色 box；`table_center/target_position` 从几何派生位置；`entity_roles` 声明 Table=Fixture、Target/Object、Occluder/Object。

**配置流向：** `get_scene_cfg`（L64）返回 `empty→None`、普通/遮挡 40 cm 场景、宽 1.60 m 的 wide 版本，以及 `experiment1_table50`（从遮挡 wide 派生，桌面 0.50 m、桌板厚 0.02 m，重算遮挡物 z）。wide 的 y∈[-0.30,0.30] 只是任务区域 metadata，不约束 episode/action。GUI CLI 读取 `SCENE_NAMES`，`TabletopScene` 构建实体，安全 guard 读取桌前沿，角色 resolver 读取 roles，任务/相机采集读取目标尺寸和位置。

### mobile_manipulator/scene/tabletop_scene.py

[打开源码](../../mobile_manipulator/scene/tabletop_scene.py)。

**主要职责：** 按 preset 创建桌板、四桌腿、动态目标和可选静态遮挡物，只管理场景物体。

**主要实现内容与数据流：** `TabletopScene(stage,cfg)` 使用共享摩擦/恢复材料；局部 `static_box` 创建无 rigid body 的 collider 方盒，目标用 `RigidObject` 加质量、碰撞和红色 visual。`cfg=None` 时不创建场景。`reset` 仅恢复目标默认 root state 并清缓冲；`update(dt)` 刷新目标数据。Ground、光源、机器人与轮支撑由 GUI 管理。初始化/reset/逐步更新均由 GUI 调用，任务经 `demo.scene` 访问。

### mobile_manipulator/scene/wheel_visuals.py

[打开源码](../../mobile_manipulator/scene/wheel_visuals.py)。

**主要职责：** 让固定支撑轮的 visual 根据机器人实际平面运动自转，视觉更新不影响 Base 控制或碰撞。

**主要实现内容：** `center_planar_velocity`（L12）把 root link 位姿与 COM 速度换算到轮矩形中心/yaw 机体系；`wheel_rates` 使用滚子系数 `[-1,1,1,-1]`、轮心和半径求转速。`MecanumWheelVisuals`（L32）校验 visual 没有 physics schema、轮心/轴与支撑圆柱一致，并断言当前几何 ±0.186/±0.239 m、半径 0.0753 m；只解除运行视觉分支 instanceable，保存初始 Xform。

**输入与输出及关系：** GUI 在 support 配置后创建，物理步后读取 robot 实际状态并积分角度，Reset 恢复视觉初态。`advance` 去除小于 1e-3 rad/s 的视觉噪声、按 2π 回绕；只写 visual 矩阵。上述尺寸是模型一致性检查，不是另一套 Base command limits。

### mobile_manipulator/sensors/__init__.py

[打开源码](../../mobile_manipulator/sensors/__init__.py)。只有包说明，声明传感器与场景 preset/任务逻辑分离，没有自动创建或导出 sensor。

### mobile_manipulator/sensors/wrist_camera.py

[打开源码](../../mobile_manipulator/sensors/wrist_camera.py)。

**主要职责：** 在模型已有腕部 frame 上创建一组共位 RGB/Z-depth pinhole sensor，维护新帧与 Reset epoch。

**主要实现内容：** `WristCamera` 校验 parent/mount 及已有相机，记录 frame audit；candidate 外参时先查 `calibration_gripper_frame`，用 USD 相对变换计算 `T_mount_camera` 并替换 offset。按光学参数或 `intrinsics_override` 创建 `PinholeCameraCfg` 和 Isaac Lab `Camera`。`reset`（L93）复用 sensor/render product、增加 epoch、作废当前帧标记；`update`（L100）推进累计时间，刷新 lazy sensor data，按 frame 变化记录采样时刻。

**输入与输出及关系：** GUI 传入 stage 与 profile，在 robot spawn 后、`sim.reset` 前构建；每步渲染后更新。输出存于 `sensor.data`、`last_frame/sample_time_s/epoch` 与 audit 字典。`reset` 不把累计 `time_s` 清零；下游应用 epoch 区分复位前后。预览窗口由 GUI 创建，不由这个 sensor 类创建。

### mobile_manipulator/sensors/wrist_camera_demo.py

[打开源码](../../mobile_manipulator/sensors/wrist_camera_demo.py)。

**主要职责：** 提供人工相机演示、带安全检查的观察姿态运动和 RGB-D 证据保存，已超出单纯 sensor 封装。

**主要实现内容：** `wait_for_camera_frames`（L52）等待至少指定新帧并设 90 s 墙钟超时；`capture_camera_frame`（L68）校验 RGB/depth、读取实际 K/ROS optical pose、保存 RGB PNG、原始 depth NPY、灰度预览并返回元数据及数组；`_project_target_corners` 计算目标角点投影/边距。`move_camera_arm`（L132）校验关节范围并通过 `ArmTargetState`、固定 safety ticket 和 `task_step` 执行轨迹。`run_wrist_camera_visual_mission`（L148）采集 home→观察姿态→joint1 小幅移动→home，保存 `camera_info.json`。

**调用关系：** GUI 的显式 `--camera-visual-mission` 分支调用演示；Mission 02 复用采集和运动函数。输出在 `generated/evidence/wrist_camera_rgbd/…` 或调用方给定目录。这里保存的是图像与验证资料，不是识别器/视觉抓取输入；采集等待函数直接 `demo.step()`，与运动函数的 ticket 包装有所不同，见第 6 节。

### mobile_manipulator/tasks/__init__.py

[打开源码](../../mobile_manipulator/tasks/__init__.py)。只有任务包说明，没有任务注册器、训练环境或自动运行逻辑。GUI 按被选中的 Mission 懒导入对应任务模块。

### mobile_manipulator/tasks/ground_truth_grasp.py

[打开源码](../../mobile_manipulator/tasks/ground_truth_grasp.py)。

**主要职责：** 完成一个确定性的仿真真值自上而下物理抓取例程，并输出分阶段接触/升高/稳定保持证据；不从 RGB-D 估计抓取姿态。

**主要实现内容：** 文件内职责可以分为四组：

- 几何与规划：`_body_state/_object_state` 读取真值；`_plan`（L183）将目标转入 Arm base，检查朝下/水平夹持轴，生成 pregrasp/grasp/lift；`_solve_ik`（L51）用共享 URDF FK/Jacobian 和 Isaac DLS，有限次迭代、少量确定种子、关节范围约束。
- 到位与执行：`_settle_target` 等目标静稳；`_staging_if_needed` 先检查原地可达性，必要时 `stage_base_at_table`（L125）通过原有 Base command 和 legacy guard 沿 +X 到桌边。`_execute_arm_target`（L259）经现有绝对关节轨迹运动，步进后还检查实际误差。
- 夹持与验证：`execute_trial`（L278）打开→预抓取→按实时指体包围盒调整指尖高度→接近→闭合→抬升→保持。读取所选夹爪容差；订阅双指真实 contact，验证离桌高度、相对漂移与保持接触。可选 `stable_contact_close` 使用持续双指接触作为闭合完成条件。
- 编排与报告：`run`（L482）创建参考链和证据目录，允许单次教程或三次检查；碰撞/取消时停止后续 trial。每 trial JSON 及汇总 `report.json` 记录原因，不能把 HOLD 状态单独当成功。

**输入与输出：** 输入 `demo/app/root`、trial 数、可选朝向、闭合方式和抬升速度；输出结果字典和 `generated/evidence/ground_truth_grasp/…`。任务局部常量控制 0.08 m 预接近、0.12 m 抬升、指体参与深度、IK/验收容差；不是 Common Action 上限。

**调用关系：** GUI Mission 01 调 `run`；Mission 02 直接复用它并选不同闭合条件和 lift speed；Mission 03 只复用预抓取距离及历史几何参考。任务直接依赖 `Demo` 的 robot、scene、keyboard、guard、runtime limits、safety 与 arm/gripper 对象。抓取执行没有把物体 parent 到夹爪、关重力或逐帧同步目标位姿；whole-scene Reset 的初态恢复是独立行为。

### mobile_manipulator/tasks/ground_truth_grasp_rgbd.py

[打开源码](../../mobile_manipulator/tasks/ground_truth_grasp_rgbd.py)。

**主要职责：** 在共享真值抓取前后增加观察姿态、RGB-D 采集和运动期间的相机跟随校验。

**主要实现内容：** `run`（L16）Reset 并记录 home 的朝下方向，转观察姿态、拍 before；临时用 `observed_step` 包装 `demo.step`，按 `(epoch,frame)` 只检查新帧、图像有效性及相机相对 link6 误差。调用 `stage_base_at_table(cruise_speed_m_s=.4)`，拍桌边观察图，再调共享抓取，设置 `stable_contact_close=True`、lift speed 为开发速度。`finally` 恢复原 step 并保存 frame NPY/相机 JSON。

**输入与输出及关系：** 输入相同 Demo 和可选观察姿态，输出 camera+grasp 综合结果以及 `generated/evidence/ground_truth_grasp_rgbd/…`。GUI Mission 02 调用；依赖 `wrist_camera_demo`、`ground_truth_grasp`，还访问它们的下划线 helper。标题虽强调取证，实际还编排 Reset、Arm 观察运动和 Base staging；视觉不参与抓取规划。

### mobile_manipulator/tasks/occlusion_scene.py

[打开源码](../../mobile_manipulator/tasks/occlusion_scene.py)。

**主要职责：** 验证确定性遮挡场景中的部分遮挡及旧抓取走廊受阻，移动 Arm 到观察姿态但不执行抓取或求解避障策略。

**主要实现内容：** `box_entry`（L20）用 box pose 做射线求交；`_capture`（L156）用真实相机 K/pose 和目标/遮挡物几何建立 footprint/visible/occluded masks，对比红蓝颜色、metric depth 和 20–80% 部分遮挡门限。`_mesh_surface_samples` 采 authored finger collision mesh 表面；`direct_grasp_obstruction`（L104）读取 `description/runtime/grasp_corridor_reference.json`，离线扫过旧 C2 指体走廊，给出 BLOCKED witness，不写入 PhysX。`run`（L219）检查场景几何、观察拍摄；`check=True` 时额外做两次 Reset 复查。

**输入与输出及关系：** GUI Mission 03/occlusion check 传入 Demo；输出 RGB、depth、truth masks NPZ 和报告。复用 Arm home、开发速度、camera observation config、共享 task_step。**走廊函数明确拒绝平行夹爪**，因为参考仅适用于旧 G1；当前默认 `parallel` 下 Mission 03 不能完整完成该检查，详见第 6 节。普通 GUI 加载遮挡场景不自动调用走廊检查。

### mobile_manipulator/tasks/safety.py

[打开源码](../../mobile_manipulator/tasks/safety.py)。唯一函数 `task_step(demo,ticket=None)` 在 `demo.step()` 前后调用 `check_operation_safety`。传入 ticket 时可跨多步持续检查同一 generation/epoch；省略时每次调用取得当时的 ticket。供抓取、相机运动和遮挡任务复用，碰撞/取消异常交给上层任务记录，不定义另一套控制接口。

### mobile_manipulator/teleop/__init__.py

[打开源码](../../mobile_manipulator/teleop/__init__.py)。空包标记，0 行；不注册键盘、不打开 TCP、不自动导出对象。保留在清单中。

### mobile_manipulator/teleop/arm_cartesian.py

[打开源码](../../mobile_manipulator/teleop/arm_cartesian.py)。

**主要职责：** 把 Numpad XYZ/RPY 人工 jog 转为已有六关节绝对位置 Common Action，并处理松键 hold、模式切换、Num5 恢复和 IK 拒绝。

**主要实现内容：** `ARM_KEYS/RPY_KEYS/GRIPPER_KEYS` 定义映射；`ArmCartesianTeleop.key_event`（L121）仅保存按键/请求，夹爪调用排队 callback。`step`（L166）处理恢复和模式切换，确认没有外部 MOVING 或 safety latch 后，在 `xarm_link_base` 积分位移/左乘姿态增量；使用 `UrdfArmChain` 与 Isaac DLS，校验 tracking、关节极限和步幅，再按开发速度限制 q 增量。保留已接受命令与实际姿态的沉降偏差；普通松键保持最后接受命令。

**输入与输出：** 输入键事件、dt、enabled、robot 实际角和命令状态；输出 `ArmTargetState.reset(q)`，必要时 `hold` 写位置 target，夹爪请求交回 GUI。`sync` 同步 FK/清 held；`save` 在 `generated/evidence/arm_orientation_teleop/…` 写事件 JSON，普通 GUI 也会创建该证据目录。

**调用关系：** GUI 构造并在每步调用，`DemoKeyboard` 转发键事件；Num5 调 GUI `request_arm_recovery`。`observe_contact`（L267）是未注入共享 safety 时的局部兼容路径，范围外 `check_contact_semantics.py` 有调用；正式 GUI 已注入共享 safety，不由这个方法承担接触停止。

### mobile_manipulator/teleop/keyboard.py

[打开源码](../../mobile_manipulator/teleop/keyboard.py)。

**主要职责：** 订阅 Carb/Kit 键盘及窗口焦点事件，维护 Base 按键状态和速度设置，转发 Arm/Gripper 按键，不直接写物理。

**主要实现内容：** `NORMAL/HOLONOMIC/SPEED_KEYS` 定义方向和倍率；`DemoKeyboard.command`（L128）输出 body velocity，禁用时输出零。最新移动键生效、松开停止，不恢复旧按键；按下时 Shift 决定映射，Ctrl/Alt 组合不驱动。K/Space 清命令，R 置 Reset 请求，焦点/关闭清状态。调速初值为 0.20 m/s、0.40 rad/s，范围来自 Base 配置和 GUI 的最低值。

**调用关系：** GUI 构造，settle 完成后 enabled；每步读取命令，Reset/暂停时清理。先把事件交给 `ArmCartesianTeleop.key_event`，未处理者再看 Base。`on_clear` 清远程 Base lease。headless 参数仅供隔离检查跳过窗口订阅，不是实体键盘验收。Space 的实际行为是清输入状态，不能据 HELP 名称推断会取消所有已排队 Arm 轨迹。

### mobile_manipulator/teleop/module_log.py

[打开源码](../../mobile_manipulator/teleop/module_log.py)。`module_log(module,message)` 统一打印 `[模块]` 前缀；仅 stdout 是 TTY 且未设置 `NO_COLOR` 时，为 ARM/GRIPPER/BASE 前缀加颜色。GUI、键盘和 Arm teleop 调用；没有持久日志、severity 路由或控制副作用。

### mobile_manipulator/teleop/runtime_command_server.py

[打开源码](../../mobile_manipulator/teleop/runtime_command_server.py)。

**主要职责：** 为已运行 GUI 提供 localhost JSON/TCP 操作通道，网络线程只处理纯数据，主线程才执行控制。

**主要实现内容：** `parse_command`（L27）解析 `arm_target/arm_home/gripper_target/base_velocity/base_stop/reset/safety_status`，验证字段、单位、逐轴上限与租期。`read_message` 有长度/超时/单连接单请求约束；`send_command`（L88）供 CLI 共用。`RuntimeCommandServer`（L98）保存主线程传入的关节/速度极限副本，启动单服务线程、有界队列、锁和最近 32 个命令结果。`enqueue` 给出 command_id/generation/epoch；`publish_safety` 发布有界快照并淘汰过期命令；`drain` 交批次给 GUI；`close` 停服务并 join。

**输入与输出及关系：** CLI 发一行 JSON，返回 accepted/rejected/snapshot；accepted 明确只表示 queued。GUI 每步 drain，再按当前 safety ticket gate、按子系统 latest-wins 执行；状态可被 superseded/reset/cancelled。服务只在 `RuntimeCommandServer` 构造时启动，导入协议模块不会启动 Isaac。Base lease 最终由 GUI 用 monotonic 时钟执行，Arm/Gripper 的共享安全不会被 TCP accepted 绕过。

### launch/control/send_arm_target.py

[打开源码](../../launch/control/send_arm_target.py)。

**主要职责及入口：** `main`（L17）将 `--deg/--rad/--home/--observation` 四种互斥输入编码为 TCP 命令，`--observation` 复制配置 home 并用 real_intrinsics 的 joint5 观察角替换。速度以 deg/s CLI 输入、转换为 rad/s；home 固定使用共享开发速度。

**输入输出及调用：** 通过 `arm_target` 校验与转换，调用 `runtime_command_server.send_command`，打印 JSON 并用退出码表示请求是否接受。要求已有 GUI 服务；它不启动 Isaac、不直接判断目标到位。

### launch/control/send_gripper_target.py

[打开源码](../../launch/control/send_gripper_target.py)。`main` 校验位置参数 `value∈[0,1]`，构造 `gripper_target` 发送给已有 GUI，打印响应/错误和退出码。复用 `validate_gripper_target/send_command`；不选择或加载夹爪模型，实际映射取决于接收方当前配置。

### launch/control/send_runtime_command.py

[打开源码](../../launch/control/send_runtime_command.py)。`main` 提供 `reset/base/stop/safety-status`，Base 参数为 body-frame vx/vy/wz 与墙钟租期；将命令映射成协议 `reset/base_velocity/base_stop/safety_status` 后调用 `send_command`。`stop` 是 Base stop；共享安全状态查询返回服务快照。仅连接已有 GUI，不在本进程运行仿真。

### launch/missions/01_ground_truth_grasp.py

[打开源码](../../launch/missions/01_ground_truth_grasp.py)。薄入口：定位根目录、调整导入路径，把 `--scene tabletop40 --ground-truth-grasp-mission` 与用户参数组合到 `sys.argv`，通过 `runpy.run_path(...,run_name='__main__')` 运行 GUI。最终调用 `ground_truth_grasp.run`，不是独立复制的机器人初始化或抓取实现；AppLauncher 参数由 GUI 解析。

### launch/missions/02_ground_truth_grasp_rgbd.py

[打开源码](../../launch/missions/02_ground_truth_grasp_rgbd.py)。先解析相机 profile、可选 preview 和 observation pose，默认 `real_intrinsics`；用 `parse_known_args` 保留 device 等框架参数。拼接 tabletop40、启用 cameras、RGB-D grasp mission，再运行同一 GUI。**此入口没有默认打开 preview**，需 `--camera-preview`；最终调 `ground_truth_grasp_rgbd.run`。

### launch/missions/03_occlusion_scene.py

[打开源码](../../launch/missions/03_occlusion_scene.py)。拼接 occlusion40、real_intrinsics、enable_cameras、camera-preview、occlusion-mission 并运行 GUI，用户追加参数由 GUI 解析。最终调用 `occlusion_scene.run`；其旧夹爪走廊参考限制不会被入口自动解决，不会自动改夹爪类型。

### launch/missions/README.md

[打开说明](../../launch/missions/README.md)。7 行人工说明，列出三个 Mission 的用途、单实例要求和证据目录。没有代码读取它作为运行配置；此处为完整目录可见性额外保留，不计入 54 个 Python/配置源文件。

### launch/missions/__init__.py

[打开源码](../../launch/missions/__init__.py)。只有独立可视化 Mission 的说明字符串，不自动注册或执行 Mission。数字命名脚本由路径运行，并不依靠此文件调度。

### launch/mobile_manipulator_gui.py

[打开源码](../../launch/mobile_manipulator_gui.py)。

**主要职责：** 当前共享运行入口与组合层：解析配置、启动 Kit、构建机器人/场景、接收输入、逐步执行 Base/Arm/Gripper、协调安全与 Reset、管理预览和退出，并分派 Mission/显式诊断。

**主要实现内容：** 当前 919 行，建议按职责阅读：

- L1–180：路径与 CLI；检查场景/相机/任务参数组合，选择夹爪、device、Cartesian 速度和框架参数。L181 的 `AppLauncher` 在模块顶层创建应用；不能把此文件当无副作用工具模块普通导入。
- `Demo.__init__`（L216）：SimulationContext、地面/灯光、资产和场景；通过 merged frame 映射查四支撑轮；支撑配置、contact reporting、`sim.reset`；Arm/Gripper/teleop、安全策略、observer、Base safety、TCP、相机预览和初始 settle。
- `_collect_body_bounds/_robot_planar_envelope`（L384/L399）：旧接近 guard 的 live 机器人包络；`on_contact`（L415）：轮与唯一地面支持的记录。
- `reset`（L430）：整个场景/命令/安全/视觉/相机 epoch 的初始化恢复；`request_arm_recovery`（L490）：Num5 的 Arm hold/安全恢复；两者范围不同。
- `update_contact_safety`（L510）：步后共享接触停止、取消旧轨迹和命令，立即提交采样到的 hold targets。
- `process_runtime_commands`（L540）：Reset 优先，过期 ticket 拒绝，分子系统取最新命令；键盘夹爪目标优先于同批远程夹爪。Base 远程 lease 与键盘移动互斥覆盖。
- `step`（L635）：输入→Arm 命令生成→Base 限幅/保护→写 target→物理与渲染→状态/视觉/相机/观测更新→步后安全与断言，详见第 5 节。
- `_dock_camera_preview`（L755）：等待 UI 布局后将预览停靠到 Stage 标签；失败仅提示并保留浮窗。`close`（L778）：保存事件、关服务/预览、清输入和接触订阅、恢复 contact setting。
- `main`（L798）：创建 Demo、按参数分派 Mission 或诊断、普通循环处理暂停/Stop/Play，最后清 SimulationContext 并关闭 app。

**输入与输出：** CLI、键盘事件、TCP 命令、物理/相机状态 → 仿真写入、GUI/preview、状态日志和任务报告。默认 `--scene empty`，safety `manual_safe`，相机关闭；Mission wrapper 会改场景和功能标志。GUI 不是 RL 环境，不提供 policy/reward/train loop。

**调用关系：** 三个 Mission 入口最终运行此文件；三个 control CLI 通过 TCP 间接影响现有 Demo。依赖正式包几乎所有运行子系统，也保留 `tools.diagnostics`、`tests.demo_gui_smoke` 的条件导入；这些只有明确 diagnostic 标志时才运行，不能写成普通 GUI 每步的一部分。

## 4. 我想修改某项功能，应该先看哪里

配置参数的新入口见 [PROJECT_CONFIGURATION.md](PROJECT_CONFIGURATION.md)：纯数据在六份 YAML；下表原 Python 路径继续承担类型、选择、派生与兼容接口。

本节是定位索引，不授权更改 Foundation 或冻结接口。`Base=[vx,vy,wz]` 是 body-frame m/s、m/s、rad/s；`Arm=q_cmd[6]` 是 xarm_joint1…6 的绝对 rad；`Gripper=g_cmd∈[0,1]`、0 关闭/1 打开。Cartesian jog、TCP 传输和两种夹爪 backend 都复用这些语义。

### 4.1 功能定位

| 功能 | 主要文件 | 相关文件 | 作用及修改入口 |
|---|---|---|---|
| GUI 启动与组合 | [GUI](../../launch/mobile_manipulator_gui.py) | [simulation_cfg](../../mobile_manipulator/config/simulation_cfg.py) | CLI/AppLauncher、`Demo.__init__`、`main`；先区分普通循环与条件诊断分支。 |
| 机器人模型与资产加载 | [mobile_manipulator_cfg](../../mobile_manipulator/assets/mobile_manipulator_cfg.py) | [project_paths](../../mobile_manipulator/project_paths.py)、[gripper_cfg](../../mobile_manipulator/config/gripper_cfg.py) | `get_robot_cfg` 选择已有 USD/USDA；旧常量保留兼容。模型 source 不在本次逐文件范围。 |
| Base 速度与限幅 | [planar_base](../../mobile_manipulator/control/planar_base.py) | [base_control_cfg](../../mobile_manipulator/config/base_control_cfg.py)、[keyboard](../../mobile_manipulator/teleop/keyboard.py) | 配置定义逐轴上限，`compute/apply` 最终写 root velocity；不是轮动力学。 |
| 轮地面物理支撑 | [planar_support](../../mobile_manipulator/scene/planar_support.py) | [GUI](../../launch/mobile_manipulator_gui.py) | `configure/audit` 与 GUI 的 wheel identity；冻结物理支撑与 visual 分开审阅。 |
| Arm 初态与 Reset | [arm_state](../../mobile_manipulator/control/arm_state.py) | [arm_control_cfg](../../mobile_manipulator/config/arm_control_cfg.py)、[GUI](../../launch/mobile_manipulator_gui.py) | 配置 q→default buffer→PhysX state→hold target 回读。 |
| Arm 关节命令与插值 | [arm_target](../../mobile_manipulator/control/arm_target.py) | [arm_control_cfg](../../mobile_manipulator/config/arm_control_cfg.py)、[runtime_command_server](../../mobile_manipulator/teleop/runtime_command_server.py) | 校验、单位、插值和 HOLD/MOVING；物理到位检查在任务层。 |
| Arm XYZ/RPY 人工遥控 | [arm_cartesian](../../mobile_manipulator/teleop/arm_cartesian.py) | [arm_kinematics](../../mobile_manipulator/control/arm_kinematics.py)、[keyboard](../../mobile_manipulator/teleop/keyboard.py) | 键映射、arm-base FK/Jacobian、DLS、tracking 拒绝、松键 hold/Num5。 |
| 夹爪类型及归一化控制 | [gripper_cfg](../../mobile_manipulator/config/gripper_cfg.py)、[gripper_target](../../mobile_manipulator/control/gripper_target.py) | [旧配置](../../mobile_manipulator/config/gripper_control_cfg.py)、[平行配置](../../mobile_manipulator/config/gripper_parallel_control_cfg.py)、[资产配置](../../mobile_manipulator/assets/mobile_manipulator_cfg.py) | 类型→资产/控制同选；`g` 映射、driver target 限速、reset joints。构建参数与运行参数需分别看。 |
| 场景/物体/实体角色 | [scene_cfg](../../mobile_manipulator/scene/scene_cfg.py)、[tabletop_scene](../../mobile_manipulator/scene/tabletop_scene.py) | [contact_policy](../../mobile_manipulator/scene/contact_policy.py) | preset 定义几何/材料/角色，构建器生成静态 fixture/object 和动态 target。 |
| 接触识别与语义 | [contact_observation](../../mobile_manipulator/scene/contact_observation.py)、[contact_policy](../../mobile_manipulator/scene/contact_policy.py) | [gpu_contact_reports](../../mobile_manipulator/scene/gpu_contact_reports.py) | 区分类别标签、角色决策、CPU/GPU 身份精度、活动与累计计数。 |
| Arm/Gripper 共享停止 | [contact_safety](../../mobile_manipulator/control/contact_safety.py) | [GUI](../../launch/mobile_manipulator_gui.py)、[tasks/safety](../../mobile_manipulator/tasks/safety.py) | 接触→一次性 hold→取消旧命令→人工恢复；operation ticket 贯穿任务。 |
| Base 运行保护 | [runtime_base_safety](../../mobile_manipulator/scene/runtime_base_safety.py) | [base_table_safety](../../mobile_manipulator/scene/base_table_safety.py)、[collision_geometry](../../mobile_manipulator/scene/collision_geometry.py) | 默认近距减速+接触投影；legacy 固定前边界和 staging 是另外一层。 |
| 运行时轮/夹爪视觉 | [wheel_visuals](../../mobile_manipulator/scene/wheel_visuals.py)、[gripper_visuals](../../mobile_manipulator/scene/gripper_visuals.py) | [GUI](../../launch/mobile_manipulator_gui.py) | 读取实际状态写 visual Xform；模型一致性校验和 passive linkage 属性是入口。 |
| 相机安装与图像语义 | [camera_cfg](../../mobile_manipulator/config/camera_cfg.py)、[wrist_camera](../../mobile_manipulator/sensors/wrist_camera.py) | [project_paths](../../mobile_manipulator/project_paths.py) | profile→pinhole sensor；实际 K 与请求 K、ROS optical 变换、epoch、新帧语义。 |
| 相机预览与取证 | [GUI](../../launch/mobile_manipulator_gui.py)、[wrist_camera_demo](../../mobile_manipulator/sensors/wrist_camera_demo.py) | [camera_demo_cfg](../../mobile_manipulator/config/camera_demo_cfg.py) | GUI 管 viewport/docking；演示模块管运动、PNG/NPY/元数据；无视觉识别器。 |
| TCP 人工命令 | [runtime_command_server](../../mobile_manipulator/teleop/runtime_command_server.py) | [runtime_cfg](../../mobile_manipulator/config/runtime_cfg.py)、[Arm CLI](../../launch/control/send_arm_target.py)、[Gripper CLI](../../launch/control/send_gripper_target.py)、[Runtime CLI](../../launch/control/send_runtime_command.py) | 协议→有界队列→GUI 每步执行；lease、latest-wins、accepted/执行状态需一起看。 |
| 真值物理抓取 | [ground_truth_grasp](../../mobile_manipulator/tasks/ground_truth_grasp.py) | [Mission 01](../../launch/missions/01_ground_truth_grasp.py)、[arm_kinematics](../../mobile_manipulator/control/arm_kinematics.py) | 真值目标→确定 DLS→公共 Arm/Gripper→真实接触/抬升验证。 |
| 带 RGB-D 的真值抓取 | [ground_truth_grasp_rgbd](../../mobile_manipulator/tasks/ground_truth_grasp_rgbd.py) | [Mission 02](../../launch/missions/02_ground_truth_grasp_rgbd.py)、[wrist_camera_demo](../../mobile_manipulator/sensors/wrist_camera_demo.py) | 观察/到桌边/共享抓取/新帧审计；RGB-D 不决定抓取。 |
| 遮挡与旧走廊取证 | [occlusion_scene](../../mobile_manipulator/tasks/occlusion_scene.py) | [Mission 03](../../launch/missions/03_occlusion_scene.py)、[scene_cfg](../../mobile_manipulator/scene/scene_cfg.py) | box rays、图像 masks、离线旧 finger corridor；当前只接受旧夹爪走廊参考。 |
| 整体 Reset、暂停和退出 | [GUI](../../launch/mobile_manipulator_gui.py) | [arm_state](../../mobile_manipulator/control/arm_state.py)、[tabletop_scene](../../mobile_manipulator/scene/tabletop_scene.py)、[wrist_camera](../../mobile_manipulator/sensors/wrist_camera.py) | `reset/main/close` 协调各对象；Num5、R、timeline Stop/Play 的范围不同。 |

### 4.2 参数定义与最终生效位置

没有单一“全局配置文件”；以下是当前按领域组织的实际传播链。引用同一配置对象或派生值，不应直接认定为重复定义。

| 参数/数据 | 定义位置 | 谁读取 | 最终生效位置/边界 |
|---|---|---|---|
| device、physics dt、rendering mode | [simulation_cfg](../../mobile_manipulator/config/simulation_cfg.py) | GUI CLI、`DT`、任务、Gripper apply 默认 dt | AppLauncher/SimulationContext；`--device` 覆盖默认，控制张量用 robot.device。没有自动 GPU 回退实现。 |
| Base 各轴上限 | [base_control_cfg](../../mobile_manipulator/config/base_control_cfg.py) | controller、keyboard、TCP、staging | controller 最终限幅，TCP 提前拒绝越界；键盘显示速度只是输入设置。 |
| Arm home、joint_names | [arm_control_cfg](../../mobile_manipulator/config/arm_control_cfg.py) | 资产配置、arm_state、server、FK/teleop | 写入 PhysX 状态和 hold target；`arm_home`/observation 从同一来源派生。 |
| Arm actuator gains/机械极限 | [资产配置](../../mobile_manipulator/assets/mobile_manipulator_cfg.py) 引用 Arm 配置，默认 None | Isaac Articulation；GUI 读取 PhysX DOF limits/max velocities | 实际值继承 USD，协议/teleop/任务以运行回读的极限验证。不是在 Arm 配置中重新定义机械限位。 |
| 开发关节速度 | [arm_control_cfg](../../mobile_manipulator/config/arm_control_cfg.py) | `DEFAULT_ARM_TARGET_SPEED_RAD_S` 兼容导出及任务 | ArmTargetState 插值与 teleop 增量限速；CLI 可对普通 target 覆盖，home 使用默认。 |
| Cartesian 平移/角速度、拒绝阈值 | [arm_control_cfg](../../mobile_manipulator/config/arm_control_cfg.py) | GUI 参数、ArmCartesianTeleop | GUI 覆盖速度传构造函数；阈值在 teleop.step 校验，角速度 CLI deg/s 转 rad/s。 |
| 夹爪选择 | [gripper_cfg](../../mobile_manipulator/config/gripper_cfg.py) | GUI 启动读取一次 | get_robot_cfg 与 GripperTarget 显式共用；不改变 `g` 语义。 |
| 平行夹爪 Drive/尺寸/质量 | [gripper_parallel_control_cfg](../../mobile_manipulator/config/gripper_parallel_control_cfg.py) | 范围外 [资产构建工具](../../tools/model/build_parallel_gripper.py) | 构建进 `description/parallel_gripper.usda`，GUI 加载现成资产；修改配置不等于已修改运行 USD。 |
| 平行夹爪 target speed、到位容差 | [gripper_parallel_control_cfg](../../mobile_manipulator/config/gripper_parallel_control_cfg.py) | GripperTarget、ground_truth_grasp | 每步 driver 目标变化上限、任务 open/close 等待；与资产 max_velocity 的约束位置不同。 |
| 桌高/宽/前沿、目标 pose、角色 | [scene_cfg](../../mobile_manipulator/scene/scene_cfg.py) | TabletopScene、GUI guard、policy、任务 | 生成实体、guard 边界、接触决策、任务几何。`table_height` 是桌面上表面，不是中心。 |
| legacy 间距/预测时域 | [base_table_safety](../../mobile_manipulator/scene/base_table_safety.py) | GUI guard 与任务 staging | 过滤 world +X/yaw；桌前沿由 scene 覆盖，默认 0.90 不是第二处正式场景定义。 |
| 近距速度/latch 净空、安全恢复 dwell | [runtime_base_safety](../../mobile_manipulator/scene/runtime_base_safety.py)、[contact_safety](../../mobile_manipulator/control/contact_safety.py) | Base 安全/共享安全各自读取 | 一个控制 Base 方向/速度，一个控制 Arm/Gripper hold 解锁；不同物理含义，仍需一起审阅。 |
| K、分辨率、offset、采样周期 | [camera_cfg](../../mobile_manipulator/config/camera_cfg.py) | GUI→WristCamera | CameraCfg/PinholeCameraCfg；采集报告同时保存请求值与实际 K，不能假设完全一致。 |
| 观察姿态 joint5、投影边距 | [camera_demo_cfg](../../mobile_manipulator/config/camera_demo_cfg.py) | 相机演示、Mission 02/03、Arm CLI | 复制 home 后改单关节；25 px 是演示取证门限，不是安全停止或抓取目标。 |
| TCP host/port/队列/租期 | [runtime_cfg](../../mobile_manipulator/config/runtime_cfg.py) | server/client、Runtime CLI | socket 与有界队列；GUI 最终按 monotonic 判断 lease 到期。 |
| 抓取距离/IK/成功门限 | [ground_truth_grasp](../../mobile_manipulator/tasks/ground_truth_grasp.py) | 任务本身，部分由 Mission 02/03复用 | 轨迹构造、指尖高度调整、真实双指接触和离桌/稳定性判定；局部实验参数，未升级为全局接口。 |

## 5. 核心运行调用流程

### 5.1 入口定位

```text
直接运行 GUI ─────────────────────────────────────┐
Mission 01/02/03 → 拼接 sys.argv → runpy(GUI) ────┤
                                                 ↓
                                    AppLauncher → Demo → main 分派

control/send_*.py → localhost TCP → RuntimeCommandServer.pending
                                                 ↓
                          已运行的 Demo.step → process_runtime_commands
```

Mission 是同一套运行基础设施的任务分支，每次入口会创建自己的应用；不是向已有 GUI 发 Mission RPC。control CLI 才连接已运行的应用。这里描述入口行为，不建议同时启动多个实例。

### 5.2 初始化阶段

1. GUI 顶层定位项目路径，导入纯配置/preset，解析 CLI。确认相机 profile 与开关配套；preview 会同时启用 `args.enable_cameras`。读取当前 `GRIPPER_TYPE`；校验 device 语法、速度和 Mission 条件。随后 AppLauncher 创建 Kit，才导入 USD、Articulation、控制/视觉等运行依赖。
2. `Demo.__init__` 创建 `SimulationContext(dt=1/120,device=args.device)`，设置主视角、`/World/Ground` 与唯一 `/World/Light`。`Articulation(get_robot_cfg(...))` 加载选定机器人，`TabletopScene(get_scene_cfg(args.scene))` 创建场景；相机启用时创建 `WristCamera`。空场景仍有地面、光源、机器人和接触安全。
3. 读取 `description/runtime/merged_frames_v02.json`，将实际 Cylinder collider 中心匹配到四个 wheel 名。`configure_planar_support` 配地面/轮材料；创建轮 visual；开启 contact reporting、订阅地面支撑回调。然后 `sim.reset()` 初始化 PhysX view，`robot.update(DT)` 获取状态。
4. 找到有序六关节，保存运行初始 target buffer，`apply_configured_arm_initial_state` 写入/回读初态；创建 `ArmTargetState`。根据 scene roles 和 support colliders 建 `ContactPolicy`、`ContactSafety`，给 Arm command 挂接 safety，再创建 Cartesian teleop。
5. 创建 `GripperTarget(robot,get_gripper_cfg(...))` 并 reset，再挂 safety；创建/更新装饰 visual；reset 场景目标。相机 reset，按配置建立额外 viewport 并异步尝试 docking。
6. 创建 `PlanarBaseController`、可选 legacy guard、始终存在的 `ContactObservation`；非空 scene 再创建 `RuntimeBaseSafety`。GPU 模式用 observer 的 tensor backend 替换支撑接触来源。采集包围盒、audit 法向支撑；创建键盘，初始 enabled=False。
7. `RuntimeCommandServer` 接收运行限位的纯 Python 副本，建立监听并发布 safety。开始 240 步重力 settle；结束时要求四轮支撑/唯一物理地面成立，清 Base 输入并启用键盘。不是初始化过程中立即允许所有 Base jog。

### 5.3 每个物理步：输入、执行、观测与安全

按 [Demo.step](../../launch/mobile_manipulator_gui.py) 当前顺序：

```text
process_runtime_commands（Reset 优先、ticket gate、latest-wins）
  → ArmCartesianTeleop.step（Num5/模式切换/人工 jog）
  → ArmTargetState.advance → ContactSafety.arm_target
  → 键盘 Base 命令 / 未到期远程 lease
  → PlanarBaseController.compute（逐轴限幅）
  → 可选 legacy/staging guard
  → RuntimeBaseSafety.apply（接触法向过滤、按 profile 近距减速）
  → PlanarBaseController.apply（写 root velocity）
  → robot.set_joint_position_target(Arm) + GripperTarget.apply
  → robot.write_data_to_sim
  → sim.step(render=...)
  → 确认应用/timeline/robot 仍有效
  → robot.update → gripper visual → wheel visual → scene.update
  → wrist_camera.update → ContactObservation.update（GPU poll）
  → BaseSafety.observe（首次危险接触后立即写零 Base velocity）
  → update_contact_safety（Arm/Gripper 采样 hold、取消旧命令并立即 flush）
  → 有限值/姿态/跟踪断言、settle 状态、节流日志、墙钟 pacing
```

键盘回调维护状态；TCP 线程只排队，不能直接操作 robot/view。键盘 Base 移动覆盖远程 lease，租期到期回零；Base batch 中的 stop 通过清键盘及 `on_clear` 一并清远程命令。Arm MOVING 时 Cartesian jog 不争抢轨迹；Arm/Gripper 各自按最后命令覆盖，Reset 清掉整个待处理批次。

安全分三个时点：命令入口的校验和 safety gate；物理步前的 Base 过滤/Arm 与 Gripper hold 替换；物理步后根据**刚发生的真实接触**立即更新目标。该设计允许首次接触后停止，不是连续无接触的运动规划保证。任务成功还须由任务实际状态/接触指标验证。

### 5.4 GUI、渲染、相机与视觉更新

普通 GUI 每个物理步调用 `sim.step(render=True)`；headless 仅被特定诊断允许，camera 启用时也要求 render。渲染发生在 `robot.update` 和本项目 visual Xform 更新之前，因此刚写的轮/装饰视觉矩阵通常在后续渲染可见，不能把这些 visual 积分当本步 PhysX 输入。

`WristCamera.update(dt)` 每个物理步推进时间，具体 sensor 刷新遵循 1/30 s 配置与 lazy data。其 image 是实际 renderer 输出，不由轮/夹爪 visual helper 人工生成。预览 viewport 指向同一个 WristCamera prim；`_dock_camera_preview` 是 Kit UI 更新任务，不是新的控制/物理循环。

主循环暂停时清键盘状态并 `app.update()` 保持 GUI 响应，不执行正常 `Demo.step`。timeline 曾 Stop 后再 Play 时，先 `sim.reset` 重建 view、`robot.update`、GPU observer rebind，再执行项目 whole-scene reset。此分支位于普通 GUI 循环；Mission 分支有各自的执行/停止条件。

### 5.5 Reset 与 Num5

**Whole-scene Reset：** R 设置 `keyboard.reset_requested`，TCP reset 入队；下一次 `process_runtime_commands` 优先调用 `Demo.reset`。该函数清队列/旧结果关联，重置 safety generation 和 Arm 命令；停用键盘，恢复 robot default root pose/零速度及非 Arm joints，重置缓冲；重新显式应用 Arm 配置初态、reset Gripper；刷新夹爪 visual、复原 wheel visual、恢复目标初态、重置相机 epoch；清 Arm 输入/observer/Base latch，重新等待 240 settle steps。键盘速度设置保留；物理根/目标位姿只在 Reset 这类初始化环节恢复，不在抓取过程中跟随写入。

**Num5：** `ArmCartesianTeleop` 排请求，`Demo.request_arm_recovery` 执行。NORMAL 时增加取消 epoch、取消轨迹并 hold 最后接受的 Arm 命令；接触 hold 时检查新鲜无危险接触 dwell，未满足则保留 hold 等待再次人工确认。不会 whole-scene reset，不重置目标、Base、相机 epoch 或夹爪开度。其效果不同于 Arm home 命令，也不同于普通松键。

### 5.6 任务如何复用基础设施

| 分支 | 任务链路 | 复用/特有行为 |
|---|---|---|
| Mission 01 | wrapper→GUI→`ground_truth_grasp.run`→`execute_trial` | settle→真值 IK→必要时受 guard 的 +X staging→Arm target→夹持/抬升；所有物理步仍走 Demo.step。单次成功后 GUI 留场景供观察。 |
| Mission 02 | wrapper→GUI→`ground_truth_grasp_rgbd.run` | Reset/观察姿态/采集→临时 observed_step→桌边 staging→同一抓取 run→采集；finally 恢复 step。额外审计 RGB-D，不实现视觉估计。 |
| Mission 03 | wrapper→GUI→`occlusion_scene.run` | 固定场景检查→Arm 观察姿态→RGB-D/masks→旧走廊离线几何；不执行 Base reposition/抓取。默认 parallel 与旧参考不兼容。 |
| 相机演示 | GUI `--camera-visual-mission`→`run_wrist_camera_visual_mission` | 复用 Arm command 和 sensor，记录姿态变化/图像；没有单独 launch wrapper。 |

任务中的 `task_step` 在物理步前后传播碰撞/取消异常；相机 motion helper 持有跨循环 ticket，其他任务 helper 对 ticket 的持有时长并不完全相同。多次 trial 的显式 Reset 属于检查分支，普通 Mission 01 不会默认跑三次。

GUI 还保留 `--smoke`、`--scene-check`、`--camera-check`、`--collision-workspace-check`、`--runtime-collision-check`、`--training-scene-check`、Cartesian/orientation、config-device、Safety-1/2A 等诊断开关，以及名字叫 `--arm-safety-mission` 但实际调用 `tools.diagnostics.check_arm_motion_safety` 的分支。它们是按参数选择的开发/验收路径；`training-scene-check` 不等于实现了训练。本轮均未执行。

## 6. 人工审阅时值得关注的问题

包内已有清楚的配置、控制、场景、传感器、输入和任务边界；纯协议不访问仿真、命令层和物理层分离、CPU/GPU 接触接入统一策略等关系可以从源码确认。以下仅列出有具体依据的审阅线索，不推导未经运行证实的故障，也不建议本轮重构。

### 6.1 已确认的问题或当前限制

**A. 当前默认夹爪与 Mission 03 走廊参考不兼容。**

依据：[gripper_cfg](../../mobile_manipulator/config/gripper_cfg.py) L7 设置 `parallel`；[occlusion_scene.direct_grasp_obstruction](../../mobile_manipulator/tasks/occlusion_scene.py) L106–109 对 driver 与旧 G1 不同直接抛 `RuntimeError`；同文件 `run` 无条件调用该函数。[Mission 03 入口](../../launch/missions/03_occlusion_scene.py) 不覆盖类型。可确认的是当前默认执行路径无法完成旧走廊检查；这是一项显式保护，不是默默用错误几何给 PASS。普通遮挡 GUI 场景不受此检查直接阻断。静态阅读不能替平行夹爪生成新的走廊验收结论。

**B. README 的部分现状描述落后于工作区。**

依据：[README](../../README.md) 仍将 G1 geometry/mimic gripper 和 `mobile_manipulator_v02_collisionfix.usd` 描述为当前正式基线；[get_robot_cfg](../../mobile_manipulator/assets/mobile_manipulator_cfg.py) L44 与 [gripper_cfg](../../mobile_manipulator/config/gripper_cfg.py) 已将 GUI 默认切到平行 USDA。README 的能力列表未列 [scene_cfg](../../mobile_manipulator/scene/scene_cfg.py) L64 的 `experiment1_table50`。HEAD 与工作区不同可解释这种文档滞后，不能因此忽略未提交实现。README 未在本轮修改。

**C. GUI 文件同时承担多项核心职责，任务强依赖 Demo 的具体成员。**

依据：[GUI](../../launch/mobile_manipulator_gui.py) 共 919 行，顶层 AppLauncher、`Demo.__init__/reset/process_runtime_commands/step/main` 同时涉及配置、资产、socket、安全、视觉和诊断调度；[ground_truth_grasp.stage_base_at_table](../../mobile_manipulator/tasks/ground_truth_grasp.py) 直接修改 `demo.keyboard`、`legacy_base_staging`，并调用 `_robot_planar_envelope`；[ground_truth_grasp_rgbd.run](../../mobile_manipulator/tasks/ground_truth_grasp_rgbd.py) 临时替换 `demo.step`。这种直接耦合已经存在；是否需要拆分留给人工判断，不能单凭行数断言运行错误。优先阅读这些控制权切换点。

**D. 当前通用自碰撞安全能力明确延期。**

依据：[ContactPolicy.evaluate](../../mobile_manipulator/scene/contact_policy.py) 对两个 Robot identity 返回 `self_collision_deferred=True`、不触发 shared_stop/base_filter；[GpuContactReports](../../mobile_manipulator/scene/gpu_contact_reports.py) 使用非 Robot filter 集合。因此不能把已有共享停止解读为完整 self-collision 保护；这与角色分类、真实碰撞物理是否存在是不同问题。本文不主张调整资产或新增检测。

### 6.2 值得进一步人工审阅的疑点（不等于已确认缺陷）

**E. 任务 ticket 的生命周期、相机等待与取消语义是否覆盖整段操作。**

依据：[tasks/safety.py](../../mobile_manipulator/tasks/safety.py) L4 的省略 ticket 路径每次取得新票据；[ground_truth_grasp._execute_arm_target](../../mobile_manipulator/tasks/ground_truth_grasp.py) L259 和若干 settle/close/hold 循环反复调用无显式 ticket 的 `task_step`；[occlusion_scene._observe](../../mobile_manipulator/tasks/occlusion_scene.py) 反复 `_advance(...,1)`，后者每次重取 ticket。相比之下，[wrist_camera_demo.move_camera_arm](../../mobile_manipulator/sensors/wrist_camera_demo.py) L132 在循环外持有 ticket，但同文件 `wait_for_camera_frames` L52 直接 `demo.step()`。请检查 Reset/Num5 恰好落在 helper 切换或采集期时，是否能按预期取消整段任务。单步内的 before/after gate 是明确存在的；本文没有证明某个具体交互时序已经漏拦截。

**F. 配置字段与资产内数值的同步责任需要明确。**

依据：[平行夹爪配置](../../mobile_manipulator/config/gripper_parallel_control_cfg.py) 同时包含运行 target 限速/容差和构建 Drive/几何参数；[资产配置](../../mobile_manipulator/assets/mobile_manipulator_cfg.py) 只切 USD path/joint names/initial q，Drive 继续继承现成资产；[构建工具引用](../../tools/model/build_parallel_gripper.py) 确认 stiffness/damping/mass 等在构建时使用。运行时配置和已生成资产**可能**因单独编辑而不一致，但本轮没有验证实际 USD 与所有配置字段是否同步，也未发现证据可直接宣布已失配。`tcp_position` 仅在测试断言中被读取，旧配置的 `action_min/action_max` 未见消费点，标记为字段级“当前运行调用关系待确认”。

**G. 三种 Base safety 与角色策略的含义需对照，避免名字误导。**

依据：[scene_cfg.entity_roles](../../mobile_manipulator/scene/scene_cfg.py) 将静态 Occluder 声明为 Object；[contact_policy](../../mobile_manipulator/scene/contact_policy.py) 放行 Robot–Object；[contact_observation](../../mobile_manipulator/scene/contact_observation.py) 仍生成 `arm_occluder/gripper_occluder` 等旧标签，甚至保留名为 `UNSAFE` 的类别集合；[runtime_base_safety.apply](../../mobile_manipulator/scene/runtime_base_safety.py) 又按固定 Table/Occluder 几何近距减速。可确认这些不是同一开关：Object 接触可放行，人工接近仍会减速，标签也不直接决定 shared stop。是否符合当前任务意图、下游有没有按旧标签误判，需要人工审阅；不能直接把它们判为重复安全实现。

**H. 近似几何与物理几何、两套 FK 的适用范围不能混同。**

依据：[collision_geometry](../../mobile_manipulator/scene/collision_geometry.py) SAT 仅给保守 OBB overlap；`UrdfBodyPoses.evaluate` 对所有非 fixed joint 使用旋转变换，调用点目前是范围外离线诊断，不在正式平行夹爪每步链路；[arm_kinematics](../../mobile_manipulator/control/arm_kinematics.py) 则专门验证六 Arm 旋转关节。若未来用全树 FK 解释平行 prismatic joint，或用 OBB overlap 声称实际穿透，应先核查适用性。当前未确认这一误用已经出现在正式 GUI 中。

**I. 相机演示辅助代码与任务层有职责交叉，相似数学 helper 需要先比较再决定是否合并。**

依据：[wrist_camera_demo](../../mobile_manipulator/sensors/wrist_camera_demo.py) 包含任务运动、采集和证据输出；[ground_truth_grasp_rgbd](../../mobile_manipulator/tasks/ground_truth_grasp_rgbd.py) 导入它的 `_pose_matrix` 并调用 grasp 的下划线 helper；[occlusion_scene._pose](../../mobile_manipulator/tasks/occlusion_scene.py) 与 [collision_geometry.pose_matrix](../../mobile_manipulator/scene/collision_geometry.py) 也都构造 wxyz→矩阵。交叉依赖及相似函数已确认，但采集逻辑一个做一般相机投影、一个做遮挡 mask，不能认为整个文件冗余。审阅重点是 frame 约定和公共/内部接口边界。

**J. 长时间人工使用的日志与 CLI 完成语义值得检查。**

依据：[ArmCartesianTeleop](../../mobile_manipulator/teleop/arm_cartesian.py) 的 `events/key_events` 为持续 append 列表，`save` 重写整个 summary；[GUI.process_runtime_commands](../../launch/mobile_manipulator_gui.py) 给夹爪记录 `executing`，没有对称的 gripper reached 判据；Arm 的 `command_complete` 仅表示生成器到 HOLD，而非物理到位。后两点代码日志已提醒 accepted 非到位，并不能直接认定错误。请核查操作者是否可能把 CLI 回执当成功，以及长会话事件量是否实际构成问题；本轮没有性能测量。

**K. 部分时序和几何假设分散在常量/断言中。**

依据：[ground_truth_grasp](../../mobile_manipulator/tasks/ground_truth_grasp.py) 有 `HOLD_STEPS=60` 与“0.5 s at 120 Hz”注释，GUI settle=240、相机 motion helper settle=120，均与 [simulation_cfg](../../mobile_manipulator/config/simulation_cfg.py) 的默认 dt 配套；[wheel_visuals](../../mobile_manipulator/scene/wheel_visuals.py) 把轮几何写为校验断言；[ground_truth_grasp](../../mobile_manipulator/tasks/ground_truth_grasp.py) 有基于旧指体的 offset 并再用 live bounds 调整。当前默认可以一致，不能把每个出现的数字判作重复定义；但若将来改 dt/模型，需追踪这些直接依赖，不能只修改集中配置后假设全部自动适配。

## 7. 未确认事项与本轮检查边界

1. **动态行为未重新验证。** CPU/CUDA contact view、GUI 物理键盘事件、相机实际 K/图像刷新、Reset 后 tensor 重绑定、夹持成功、visual 与物理同步精度，都需要实际运行证据；静态源码只能确认实现路径。本轮没有调用 Isaac 或任何 Mission，未重跑历史 PASS。
2. **真实模型与标定未重新审计。** 范围外 USD/URDF/USDA、merged frames 和旧 corridor JSON 只追踪用途；没有逐文件检查其几何与真实安装。真实 D435 型号/外参候选、真实 Base 标定、平行夹爪真实性能仍不能由这两个源码目录确认。camera profile 的来源字符串也不表示本轮核对了 CarNav 标定。
3. **未确认不等于未使用。** 54 个 Python 文件都已保留；未发现可以静态证明“整个文件完全废弃”而应排除的项。空包标记按包结构列出。`PlanarBaseControllerCfg`、`UrdfBodyPoses/joint_margins`、`ArmCartesianTeleop.observe_contact` 在范围外诊断有明确引用，不属于默认 GUI 主链；本文只检索了引用，不扩展为对那些目录的逐文件审阅。
4. **字段使用存疑已显式标注。** 平行配置 `tcp_position` 在 `tests/test_parallel_gripper.py` L133 有值断言，未检索到运行/构建消费点；旧配置 `action_min/action_max` 也未见实际消费点。它们可能是预留/说明字段，当前运行调用关系待确认。夹爪 normalized 校验当前在 `validate_gripper_target` 固定为 [0,1]，不能只改未读取字段而假设接口改变。
5. **能力范围。** 本次两个目录包含 state/action 控制基础设施、人工输入、确定性任务/取证与安全机制；没有发现 RL 算法、最终 reward、训练环境注册、ROS2/Nav2/MoveIt/cuRobo 链路，也没有基于 RGB-D 的自动抓取推理。本文不为这些未实现功能设想修改入口。
6. **最小文档检查。** 已核对文件清单、54 个 Python 文件及额外 README 的逐文件标题与顺序、172 个文件链接；扫描范围文件 SHA-256 与开始时一致。修正文档元数据后再对目录树/空白与最终 Git 状态作定向检查，均为数秒内的只读检查；不执行自动格式化、项目 Python import、编译缓存生成或运行验收。文档后续更新时应重新以工作区清单为准，不能仅按 HEAD 补条目。

本轮交付仅为本文件；最终 Git 状态为原有 8 个 tracked 修改、15 个未跟踪文件全部保留，额外新增本指南 1 个未跟踪文件（共 16 个）。`git diff --check` 通过，未暂存或提交。既有源码、配置、模型、COMMAND.md、AGENTS.md 和其他工作区成果保持原样。人工审阅从以上定位入口继续即可。
