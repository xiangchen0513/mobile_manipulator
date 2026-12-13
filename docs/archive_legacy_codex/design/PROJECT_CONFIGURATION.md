# 项目配置阅读与修改入口

> 2026-12-06 当前状态补充：默认 parallel，唯一选择值位于 `mobile_manipulator/config/values/gripper.yaml: selection.type`，`gripper_cfg.py` 负责读取。旧正文中直接编辑 GRIPPER_TYPE 的操作说明为历史入口；蓝色遮挡物现已动态化。历史 PASS/FAIL 保留原范围；本轮仅完成离线检查，物理回归 NOT RUN，见 [收尾报告](../version_log/FOUNDATION_PRE_RL_FREEZE.md)。

更新日期：2026-10-15。依据包含未提交成果的当前工作区；Git HEAD 为 `d5445bdb6cf309b99c9121ad347dec8e280f6b16`。本次只迁移配置表示形式，保留动态 Occluder、平行夹爪及其他既有成果；没有调整任何生效参数、场景、模型或控制算法。

## 1. 去哪里找参数

YAML 保存人工可读的纯数据；Python 保留字段类型、不可变 dataclass、校验、派生值、选择逻辑和资产关联。六份 YAML 位于 `config/values/`，共 61 个参数项（数组/矩阵按一个字段计数），不包含场景配置。

```text
mobile_manipulator/config/
├── __init__.py
├── arm_control_cfg.py
├── base_control_cfg.py
├── camera_cfg.py
├── camera_demo_cfg.py
├── gripper_cfg.py
├── gripper_control_cfg.py
├── gripper_parallel_control_cfg.py
├── runtime_cfg.py
├── simulation_cfg.py
├── yaml_loader.py
└── values/
    ├── arm.yaml
    ├── base.yaml
    ├── camera.yaml
    ├── gripper.yaml
    ├── runtime.yaml
    └── simulation.yaml
```

| 修改内容 | 数据入口 | Python 接口与最终使用者 |
| --- | --- | --- |
| Base 逐轴命令上限 | [base.yaml](../../mobile_manipulator/config/values/base.yaml) | [BaseCommandLimits / BASE_COMMAND_LIMITS](../../mobile_manipulator/config/base_control_cfg.py) → PlanarBaseController、键盘、TCP 命令校验；body frame 的 m/s、m/s、rad/s，非向量模长限幅 |
| Arm 初态、开发插值速度、人工 jog 速度/拒绝阈值、继承式执行器设置 | [arm.yaml](../../mobile_manipulator/config/values/arm.yaml) | [ArmControlCfg / ARM_CONTROL_CFG](../../mobile_manipulator/config/arm_control_cfg.py) → 资产初态/actuator 构造、arm_state、arm_target、Cartesian teleop、GUI；六关节绝对角 rad |
| 相机图像尺寸、采样、光学参数、offset、原标定数组 | [camera.yaml](../../mobile_manipulator/config/values/camera.yaml) 的 `sensor` / `calibration` | [WristCameraConfig / WRIST_CAMERA_CFG / get_wrist_camera_config](../../mobile_manipulator/config/camera_cfg.py) → GUI 选 profile → WristCamera 创建 sensor；K 用 pixel，外参平移 m，四元数 wxyz |
| 默认夹爪、G1/parallel 的运行及构建参数 | [gripper.yaml](../../mobile_manipulator/config/values/gripper.yaml) 的 `selection` / `legacy_g1` / `parallel` | [get_gripper_cfg](../../mobile_manipulator/config/gripper_cfg.py) → get_robot_cfg 与 GripperTarget；`GRIPPER_CONTROL_CFG` / `PARALLEL_GRIPPER_CFG` 同时供模型工具使用，生效阶段见第 4 节 |
| TCP 地址、端口、消息/队列上限、超时与租期 | [runtime.yaml](../../mobile_manipulator/config/values/runtime.yaml) | [RuntimeCfg / RUNTIME_CFG](../../mobile_manipulator/config/runtime_cfg.py) → runtime_command_server 和 launch/control 客户端；时间均为墙钟秒 |
| 设备默认值、物理步长、渲染模式 | [simulation.yaml](../../mobile_manipulator/config/values/simulation.yaml) | [ProjectSimulationCfg / SIMULATION_CFG](../../mobile_manipulator/config/simulation_cfg.py) → GUI CLI 默认值/SimulationContext、任务及夹爪限速步长；实际设备选择仍遵守 AGENTS.md |
| 相机例程观察角度、图像边距 | [camera_demo_cfg.py](../../mobile_manipulator/config/camera_demo_cfg.py) | 保留三个小常量和姿态选择函数；40°/34° 观察角与 25 pixel 边距不是机器人 home 或相机标定 |
| 桌面、Target、动态 Occluder | [scene_cfg.py](../../mobile_manipulator/scene/scene_cfg.py) | 本轮不迁移、不调参；构建、双物体 Reset 和实时位姿同步仍在 tabletop_scene.py。动态蓝块记录见 [SCENE_INFRASTRUCTURE.md](SCENE_INFRASTRUCTURE.md) |

本项目现有 Base 导出名是 `BASE_COMMAND_LIMITS`，不是 `BASE_CONTROL_CFG`；没有新增同义对象。`__init__.py` 原导出保持不变。`CONFIGURATION_SOURCE`、`ARM_CONFIGURATION_SOURCE` 仍可导入，路径改为 `mobile_manipulator/config/values/base.yaml`、`mobile_manipulator/config/values/arm.yaml`，使已有日志/哈希记录指向数值来源。

相机 `focal_length=24`、`horizontal_aperture=36` 保留 Isaac Lab API 原值。本机 `PinholeCameraCfg` 文档将这两项标为 cm；调用链直接传给 USD 光学属性，本次不进行单位换算，也不将它们当作实测 D435 镜头参数。其他量尽可能标注 SI；演示姿态仍明确使用 deg。

## 2. 九个原配置文件的取舍

A=可编辑纯数据；B=解析/派生/类型及范围校验；C=Isaac/模型关联构造；D=接口、枚举、结构常量或暂不外置内容。

| 文件 | A：外置内容 | B/C/D：保留 Python 的内容与原因 |
| --- | --- | --- |
| arm_control_cfg.py | 11 项初态/速度/阈值/可空执行器设置 | B：六关节校验、初态字典；D：关节名称/顺序和公开对象。C 的实际 actuator 构造仍在 assets/mobile_manipulator_cfg.py |
| base_control_cfg.py | 3 项轴上限 | B：合法性检查、axis_maxima/调速上限派生；D：原类型与导出名 |
| camera_cfg.py | 9 项 sensor 数据、3 个标定数组 | B：K/pose 校验、分辨率及内参派生；C：profile 的 frame 映射参数与 replace 构造；D：profile 名、来源说明、深度/坐标系语义。真正 CameraCfg 创建仍在 sensors/wrist_camera.py |
| camera_demo_cfg.py | 未迁移 | 三个小型例程常量和姿态选择逻辑完整、用途局部，整体保留；不额外创建 YAML |
| gripper_cfg.py | 默认类型 `selection.type` | B/D：类型枚举、resolve/get 接口，默认仍为 parallel |
| gripper_control_cfg.py | 7 项映射、初始开度、mimic 工程参数 | B：范围及开闭方向检查；D：关节名称、固定 [0,1] Common Action 语义；mimic 的 C 构造仍在模型工具 |
| gripper_parallel_control_cfg.py | 16 项运行/构建数值 | B：范围校验、reset_joint_names 派生；D：关节名与尚无实际运行/构建消费点的 tcp_position；C 的 USDA 构造仍在原工具 |
| runtime_cfg.py | 全部 8 项传输默认值 | B：整数/正值/端口和租期关系检查；D：RuntimeCfg/RUNTIME_CFG 接口 |
| simulation_cfg.py | 全部 3 项默认值 | B：设备格式、正步长及渲染枚举检查；D：原类型与对象接口 |

`tcp_position` 保留原 Python 元组，只检索到现有测试读取；不能宣称修改它会重定位实际 TCP。资产路径、joint/frame 名、Action 语义未外置，避免把模型关联误作可任意调节的数值。

## 3. 加载、校验和覆盖顺序

```text
config/values/*.yaml（唯一默认数据来源）
  → yaml_loader：以 __file__ 所在目录解析路径，SafeLoader + 严格键/类型检查
  → @yaml_defaults 填充类中没有 Python 默认值的字段
  → 标准 @dataclass(frozen=True) 构造 + __post_init__ 范围/跨字段校验
  → 原 CFG 常量 / profile 工厂 / 显式构造副本
  → 原 GUI、控制器、TCP、任务、资产构建工具
```

[yaml_loader.py](../../mobile_manipulator/config/yaml_loader.py) 只依赖标准库和已有 PyYAML；本机 `env_isaaclab` 已有 PyYAML 6.0.3，本轮未安装软件。纯配置可在 AppLauncher 前导入，不导入 Isaac、USD 或传感器运行模块。

类上装饰器的执行顺序是先 `yaml_defaults`、后 `dataclass`。YAML 序列恢复为声明的 tuple，数值恢复为 float；int 不接受浮点数或 bool，bool 不接受 0/1 或字符串，`null` 只允许用于声明为可空的字段。缺文件、语法错误、重复键、缺键、多余键、非法类型、NaN/Inf、非法范围均报错，消息含文件/字段或类名；不会退回旧值。未选中的 Camera 标定段也在导入时校验。构造对象和 `dataclasses.replace` 同样执行校验，frozen 约束保留。

数值默认值只在 YAML 维护；Python 不保留一份数值兜底。带 Python 默认值的结构/语义字段不允许重复写进 YAML。`tests/data/configuration_before_yaml.json` 是迁移前快照，仅用于回归比较，不参与运行加载。

配置在模块导入时加载；不热更新、不读取当前工作目录下的同名文件、不合并环境变量或其他配置层。修改运行时 YAML 后应重新启动 GUI；TCP 服务与客户端需使用同一版本的 runtime.yaml。已有显式构造/`replace` 覆盖只作用于副本。

CLI 优先级保持原样：GUI 先用 `SIMULATION_CFG` 设默认设备/渲染，再 `parse_args`；显式 `--device`、`--rendering_mode`、Arm jog 参数优先。`--camera-profile` 默认仍为 sim_default，由原工厂选择标定；preview 为原有“CLI 开启或配置开启”逻辑，没有新增关闭覆盖选项。`--observation-pose` 的显式选择仍覆盖 profile 对应例程姿态。GUI 仍从统一夹爪选择读取一次并同时传给资产和控制器，没有新增 `--gripper-type`。

## 4. 平行夹爪：运行数据与已生成资产

| 字段 | 生效阶段与注意事项 |
| --- | --- |
| `selection.type` | 重启选择已有模型；不生成资产。当前 parallel 保持不变 |
| `closed_joint_position`、`open_joint_position`、`initial_opening` | 运行时开度映射/初态/Reset；必须在已生成资产的关节范围内，不改变实体几何或关节限位 |
| `max_target_speed` | GripperTarget 每步目标限速；不是 USDA 的物理关节速度属性 |
| `open_tolerance`、`close_tolerance` | 现有抓取任务的到位判据，重启载入即可；不会修改碰撞或 Drive |
| `q_min`、`q_max` | 同时参与运行范围检查和构建关节上下限；要改变实际物理行程，需另行审阅并重建资产，仅修改 YAML 不会更新旧 USDA |
| `minimum_gap`、`finger_size`、`finger_center_z`、`finger_mass` | 构建期决定指体位置、几何一致性检查、质量和惯量；更改实际资产须重建。`finger_size` 与原 visual 包络比较，不能当作任意缩放开关 |
| `stiffness`、`damping`、`max_force`、`max_velocity` | 构建期固化为 force Drive/关节属性；GUI 继承已经生成的值，编辑 YAML 后仅重启 GUI 不生效 |
| G1 `mimic_natural_frequency`、`mimic_damping_ratio` | 原 [gripper_mimic_tools.py](../../tools/model/gripper_mimic_tools.py) 写入资产的参数；GUI 不自动重写，不适用于 parallel 的零 compliance 同步定义 |

[build_parallel_gripper.py](../../tools/model/build_parallel_gripper.py) 原本就导入 `PARALLEL_GRIPPER_CFG`；迁移后经同一对象取得 `gripper.yaml`，没有第二套构建数值，也无需修改工具。GUI 的 [get_robot_cfg](../../mobile_manipulator/assets/mobile_manipulator_cfg.py) 继续加载 `description/parallel_gripper.usda`，并不运行构建工具。本轮没有重生成或保存任何 USD/USDA，没有更改 Drive。

离线检查对现有 USDA **文本层**核对两指质量、惯量、局部关节锚点、行程、速度上限以及主 Drive stiffness/damping/maxForce/targetPosition，当前均一致。该检查不代替 USD composition、视觉网格或 PhysX 验收；普通离线 Python 环境没有可直接导入的 pxr，本轮未为此启动 Kit 或安装依赖。以后经授权改变构建字段时，需单独重建并审阅；检查失败时不应为得到 PASS 盲目更新基线。

## 5. 本次迁移验证

迁移前先读取当前工作区九个配置模块，保存所有公开配置 dataclass 字段、类型、构造函数签名、相关常量、九种 Camera profile/preview 组合及派生值。迁移后逐项精确比较一致，浮点数没有舍入改值；原 `π/4`、`radians(30)`、`1/120`、`1/30` 以相同 Python float 的十进制表示写入 YAML。唯一刻意改变的元数据是 Arm/Base 来源路径。

最小离线测试集合：[test_configuration.py](../../tests/test_configuration.py) 的 10 项、现有 ParallelConfigurationTests 的 4 项、动态蓝块的 5 项，共 **19 项通过**。随后补充未选中相机标定的导入校验，并允许 SDK 合法的零采样周期/零阻尼，复测受影响的前 14 项通过；动态蓝块 5 项结果复用，无需再次运行。测试耗时为秒级；临时非法 YAML 放在临时目录，不改正式配置。

证据：[迁移前快照](../../generated/evidence/configuration_migration/before.json)、[迁移后快照](../../generated/evidence/configuration_migration/after.json)、[首次 19 项结果](../../generated/evidence/configuration_migration/unit_tests_initial.txt)、[最终 14 项结果](../../generated/evidence/configuration_migration/unit_tests_final.txt)。可长期保存的原值快照在 [tests/data/configuration_before_yaml.json](../../tests/data/configuration_before_yaml.json)。

验证覆盖非法配置、其他 cwd 加载、无 Isaac 依赖导入、不可变性、原导出/调用方、正式 GUI argparse 区段的默认与显式覆盖、USDA 文本一致性，以及既有夹爪命令/安全保持和动态蓝块 Reset/实时位姿更新。GUI argparse 测试仅用替身注册 AppLauncher 参数，不创建应用。

未启动 Isaac、未运行完整 GUI/Mission、CPU/CUDA 物理验收、RGB-D 或高负载测试；不将离线测试称为新的仿真 PASS。场景、资产、GUI、控制器和构建工具通过任务前后文件哈希核对保持原样。没有全项目参数集中化：场景配置、GUI 局部默认值、任务内时序等仍在原处，本说明不暗示修改某个 YAML 会自动调整所有相关假设。
