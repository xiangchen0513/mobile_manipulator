# 仿真工程审计、进度恢复与研究路线规划

> 2026-12-07 冻结阶段更新：用户已确定默认恢复 parallel；61 项离线检查现已通过。下文第 1–15 节保留 12 月 6 日审计时的事实，不把原失败改写为 PASS。当前状态、资产备份和回归见 [基础设施收尾报告](version_log/FOUNDATION_PRE_RL_FREEZE.md)。后续架构决策以文末“阶段冻结决策”补充为准。

审计日期：2026-12-06。范围：当前磁盘上的 `mobile_manipulator`、相关运行环境、独立 `curobo_mapping_demo` 及本地第三方/参考目录。遵守当前用户提供的 AGENTS.md 和仓库规则。本轮只新增本文，没有修改业务代码、参数、用户文档、第三方源码或 Git 历史，没有启动 Isaac、训练、安装依赖或迁移文件。

## 1. 执行摘要

工程已经具备**单机器人桌边仿真、关节和末端遥控、RGB-D 采集、真值物理抓取、接触安全监督**。平行夹爪、纯视觉麦轮自转和动态蓝色遮挡物均有代码及历史定向运行证据。这些能力可以作为初步 PPO 环境的基础，但当前工程还不是一个可直接训练的 Isaac Lab RL 环境，也没有证据证明已完成感知驱动抓取、主动视点策略或 cuRobo 运动规划集成。

恢复工作时应先处理以下事实：

1. **当前实际夹爪选择为 `legacy_g1`。** `mobile_manipulator/config/values/gripper.yaml` 的 `selection.type` 是 `legacy_g1`，旁边注释却仍说默认 parallel。Python 的 `gripper_cfg.py` 是读取入口，已经不是直接修改常量的唯一配置文件。本轮不擅自改回 parallel。
2. **工作区明显超前于 Git HEAD。** 当前 HEAD 为 `d5445bdb6cf309b99c9121ad347dec8e280f6b16`，但平行夹爪、视觉功能、YAML 配置迁移及蓝块动态化等成果尚未提交；不能只 checkout 一个历史版本就认为恢复了当前工程。
3. **蓝块已经动态化。** 当前三个 occlusion 场景均创建动态 RigidObject；旧待办、部分命令说明和早期夹爪报告中“蓝块固定/尚待实现”的描述已经过时。
4. **本机 GPU 环境暂不适合启动验证。** 宿主 NVIDIA 内核模块为 580.178.04，而 NVML 报 580.196，`nvidia-smi` 返回驱动/库不匹配。本轮无法可靠读取可用显存，没有尝试 Isaac 或 CUDA 分配。此问题需用户/管理员另行处理，未改驱动或系统配置。
5. **本轮离线测试 61 项：59 PASS、2 FAIL。** 两项失败均为配置测试要求默认 parallel，而当前选择 legacy_g1；快照逐键对比只有 `gripper_cfg.GRIPPER_TYPE` 不同。不是本轮发现了两项物理抓取失败，也不能把整套测试写成 PASS。
6. 推荐继续在 `mobile_manipulator` 内渐进扩展，先把 GUI 中的仿真生命周期提取为可复用运行核心，再增加单环境观测、任务、episode 和非学习基线。cuRobo 建图实验保持独立；PPO 原型不必等待它全部完成。

本文的“历史已验证”只表示对应版本、设备、场景和判据下存在结果；不自动覆盖当前未提交配置、任意桌高、任意接触或新研究任务。

## 2. 实际工程位置和运行环境

### 2.1 目录与职责

| 实际路径（均位于 `/home/xiangchen/isaac`） | 分类、当前状态 |
|---|---|
| `IsaacLab/` | 第三方仿真/RL 框架；release `v2.1.1`，HEAD `90b79bb`；存在本地修改，不能当作原版干净安装 |
| `projects/mobile_manipulator/` | 本课题仿真研究工程；本轮唯一允许写入的工程 |
| `projects/curobo_mapping_demo/` | 独立 RGB-D→cuRobo Mapper→TSDF/ESDF/Viser 技术验证；当前不是 Git 仓库 |
| `third_party/curobo/` | cuRobo 第三方源码；HEAD `78fd485`，`v0.8.0-43-g78fd485`，本轮 Git 状态干净 |
| `reference/xarm_ros2/`、`reference/xArm-Python-SDK/` | 机器人描述及控制接口参考，不是本工程正在运行的 ROS 控制后端 |
| `project_archives/` | 历史 generated 大文件归档、清单、SHA256 与 verification JSON；不等于当前工作区完整备份 |
| `projects/CarNav/` | 当前磁盘上未找到；只能读已有 sim-to-real 审计，不能核实当前部署的 ROS2 工程 |

本机 `projects/` 还含 `.vscode` 和工作区文件，不应误认成第三个机器人项目。历史归档 `mobile_manipulator_pre_v1.0_generated_20261003.tar.zst` 约 240 MB，历史验证记录为 2419 个文件；本轮核查其存在和记录，未重新解压、逐文件重验。

### 2.2 环境实测

通过 Conda 环境目录、Python/importlib.metadata、Git 和宿主只读查询确认；包版本读取不代表完整运行兼容性验收。

| 项目 | `env_isaaclab` | `env_curobo` |
|---|---|---|
| Python | 3.10.21 | 3.10.22 |
| Isaac Sim | `isaacsim 4.5.0.0` | 未安装 |
| Isaac Lab | 本地源码 release 2.1.1；editable 包元数据 `isaaclab 0.41.3` | 未安装 |
| PyTorch / 构建 CUDA | `2.7.0+cu128` / 12.8 | `2.7.0+cu128` / 12.8 |
| NumPy / SciPy | 1.26.4 / 1.15.3 | 2.2.6 / 1.15.3 |
| PyYAML / Warp | 6.0.3 / 1.17.0 | 6.0.3 / 1.18.0 |
| cuRobo 包 | 未安装 `nvidia-curobo` | `0.8.0.post1.dev43`，editable 指向 `third_party/curobo` |
| 其他 | gymnasium 1.2.0；rsl-rl-lib 2.3.3；rl-games 1.6.1；skrl 2.1.0；stable-baselines3 2.9.0 | viser 1.1.1；未安装 open3d |

`isaaclab 0.41.3` 是该子包元数据，与仓库 release 2.1.1 分别记录，不能据此断言装错版本。PyTorch 的 cu128 是其构建运行时信息，不代表系统 nvcc 版本、驱动兼容性或当前 CUDA 可用。本轮未初始化 GPU 验证这些条件。环境中有 PPO 工具包，**不等于项目已经实现 PPO**。另有 `calib`、`ros2` 环境，本轮未对无关环境展开审计。当前 `values/simulation.yaml` 的通用默认 device 是 cpu、physics dt 为 1/120 s；实际启动应按所在机器显式传 device，CLI 覆盖 YAML 默认。

宿主 `/proc/driver/nvidia/gpus/*/information` 识别两张 RTX 3070 Ti，PCI `1a:00.0`（minor 0）、`67:00.0`（minor 1）。系统内存约 62 GiB、可用约 54 GiB，无 swap；`CUDA_VISIBLE_DEVICES` 未设置。宿主进程核查未见 Isaac/Kit 仿真实例。NVML 不匹配导致本轮显存、负载及显示活动状态不能可靠确认；8 GB/卡来自设备既有记录，不能相加当作一张 16 GB 卡。

按 AGENTS，修复环境并重新核对设备后，这台双 3070 Ti 的 GUI 默认应使用 `--device cuda:1`，并保留 `--kit_args="--/renderer/multiGpu/enabled=false"`。历史 `cuda:0` 的 presenting queue/swapchain 失败不证明 GPU 0 计算硬件故障。此前 Kit 已记录 `IOMMU is disabled.`；**本轮未启动 Kit，不能声称本次 IOMMU 弹窗已重新验证消失**。

### 2.3 第三方改动及可移植性

IsaacLab 当前有两个 tracked 修改：`apps/isaaclab.python.kit` 将三项云资产根路径改为 `/media/xiangchen/Shared/isaacsim_assets/Assets/Isaac/4.5`；`source/isaaclab/isaaclab/utils/assets.py` 也硬编码了该路径。另有未跟踪的 kit `.bak` 和 `scripts/tutorials/00_sim/spawn_prims_no_deformable.py`。本轮未修改或恢复这些文件。资产根目录当前存在，但未逐一验证完整性；换机需要保留此依赖信息，未来经单独授权再考虑用启动配置替代源码补丁。

不能把用户所说“cuRoboV2”直接写成当前安装包的版本号 2.0。本文以本地 commit、包元数据及 `curobo.perception.Mapper` 实际 API 为依据。

### 2.4 仓库与未提交成果

分支 `control-v0.2-beta`；HEAD `d5445bdb…`，2026-10-12，`feat: archive Safety-1/2A and add experiment1_table50`。前一提交 `7c231bc…` 为 v1.0 基础设施收尾；现有 `v1.0.0` 指向 `7c231bc860eb73a78387d219b3506f53d579962f`。另保留 v0.1、v0.2-alpha、Beta1/2/3、v0.3.0 标签。本轮未改变任何引用。

开始时 **18 个 tracked modified、28 个 untracked 文件**（按文件展开，不把目录当一个文件）。分类是审计归属判断，不表示允许自动提交：

| 类别 | 当前成果/注意点 |
|---|---|
| Foundation/Safety 已归档 | Safety-1/2A 和新桌高场景在 HEAD 中；后续共享代码仍有未提交适配，不能忽略工作区 |
| 新夹爪/视觉 | 独立 USDA、统一选择配置、GripperTarget 适配、装饰连杆、wheel_visuals、诊断及报告；有历史定向证据 |
| YAML 配置迁移 | `config/values/*.yaml`、loader、现有 cfg 读取适配、快照测试；迁移时 14 项 PASS，当前默认选择变更导致两项不再通过 |
| 蓝块动态化 | scene/tabletop builder、任务与诊断适配、5 项离线测试及 CUDA 运行证据 |
| 用户/文档内容 | AGENTS、COMMAND、代办和工程说明；保留，不推定全部由同一轮任务产生 |

完整文件清单见附录 A。`assets/` 与 `generated/` 被 `.gitignore` 忽略，13 个本地 USD 资产和运行证据不能靠 Git clone 自动取得。当前平行夹爪 USDA 的独立顶层也仍依赖本地旧资产/网格链路；“独立方案”不等于单文件可分发包。

## 3. 当前工程目录结构及入口分类

以下为完整主要职责树；缓存、逐条 evidence 和重复网格不展开，以免掩盖实际代码结构。

```text
mobile_manipulator/                       # 仓库根
├── AGENTS.md / README.md / COMMAND.md / 代办.md
├── description/                         # Xacro、测量/仿真假设、平行夹爪 USDA
│   └── runtime/                         # FK URDF、固定合并 frame、旧抓取走廊参考
├── assets/                              # ignored：正式/历史 USD 与网格依赖
├── mobile_manipulator/                  # 正式 Python 包
│   ├── assets/mobile_manipulator_cfg.py  # ArticulationCfg 与夹爪资产选择
│   ├── config/                          # 类型、校验、公共导出、camera profile
│   │   └── values/                      # arm/base/camera/gripper/runtime/simulation YAML
│   ├── control/                         # FK/Jacobian、ArmTarget、GripperTarget、平面底盘、ContactSafety
│   ├── scene/                           # preset/builder、碰撞几何/角色/采样、安全辅助、纯视觉模块
│   ├── sensors/                         # WristCamera 与采集/演示工具
│   ├── tasks/                           # 真值抓取、RGB-D 包装、遮挡取证、任务安全步进
│   ├── teleop/                          # 键盘、末端 IK、日志、socket 命令队列
│   └── project_paths.py                 # 根路径、runtime URDF/走廊参考定位
├── launch/
│   ├── mobile_manipulator_gui.py         # 当前集中式 Demo/App 生命周期
│   ├── control/                         # 对已有 GUI 发送 arm/gripper/base/reset/status
│   └── missions/                        # 01 真值抓取、02 RGB-D+真值抓取、03 遮挡观察
├── tools/
│   ├── model/                           # 生成 URDF、导入/后处理 USD、构建平行夹爪
│   ├── diagnostics/                     # 定向验收和历史问题诊断；不少脚本会启动 Isaac
│   └── analysis/                        # 静态稳定、接触及桌边工作空间分析
├── tests/                               # 离线单元测试、Beta 仿真脚本、support/ 与快照 data/
├── generated/                           # ignored：生成模型、汇总、evidence/<任务>/<时间>/
└── docs/
    ├── design/                          # 现状/设计/配置/接口说明
    ├── tasks/                           # C2 抓取、C3 遮挡说明
    └── version_log/                     # Beta、Safety、发布与开发历史
```

正式用户入口只有 `launch/`；控制客户端不会另建 Isaac 实例。Mission 包装器用 `runpy` 进入同一个 GUI 文件。`tools/diagnostics/check_training_scene.py` 名称中的 training 只表示场景/工作空间诊断，不能作为 RL 环境证据。

当前有效路径是 `mobile_manipulator.scene.wheel_visuals`；根目录没有第二份 `scene/wheel_visuals.py`。旧 G1 仍是有效可选方案，不能归类为废弃文件。`build_g2_candidate.py`、nonzero home、早期 primitive collision、mimic 和 raw joint velocity 等脚本属于历史诊断/可复核工具；不能仅凭年代删除，也不应作为新用户默认入口。旧 Beta 测试继续约束对应基线，平行夹爪不套用六旋转 DOF 判据。

## 4. 模块调用关系与数据流

```mermaid
flowchart TD
  Entry[launch GUI / Mission] --> Config[YAML + typed cfg + scene preset]
  Config --> Demo[Demo: SimulationContext / robot / scene]
  Input[Keyboard / Runtime command queue / scripted task] --> Gate[验证与安全门控]
  Gate --> Arm[ArmTarget + FK/DLS IK]
  Gate --> Grip[GripperTarget]
  Gate --> Base[PlanarBaseController + Base safety]
  Arm --> Physics[写目标 / PhysX step / robot.update]
  Grip --> Physics
  Base --> Physics
  Physics --> Contact[CPU/GPU contact observer + ContactPolicy]
  Contact --> Safety[ContactSafety / Base latch]
  Safety --> Gate
  Physics --> Camera[WristCamera RGB-D / K / pose]
  Physics --> Visual[夹爪装饰 + 四轮纯视觉]
  Camera --> Output[Preview / PNG / NPY / JSON]
  Physics --> Truth[物体真值 / 双侧接触 / 抬升评价]
  Truth --> Task[C2/C3 诊断及结果]
```

入口模块在顶层解析参数并创建 AppLauncher，随后构造 `Demo`。`Demo.step()` 顺序为：处理 runtime 队列/teleop → 更新受安全约束的 arm/gripper 目标 → 限幅、过滤并写底盘速度 → 写 articulation 数据 → `sim.step()` → `robot.update(DT)` → 更新视觉、场景、接触安全和相机等读回。视觉读取更新后的实际状态，不回写控制器。

当前 `Demo` 同时拥有 UI、physics、keyboard、socket、任务入口、断言和 evidence 生命周期；直接 import GUI 来训练会带来 App 创建及全局参数副作用。当前 parser 还拒绝普通 `--headless`，只有指定 Safety 检查例外，不能给 GUI 加一个 headless 参数就当训练环境。它是后续最需要**小范围提取职责**的位置，而不是需要重写 Foundation 的理由。

`RuntimeCommandServer` 监听 `127.0.0.1:49321`，线程只收包/排队，物理调用在主线程执行。`accepted` 仅表示命令入队；安全代次、清队列及 task ticket 用于防止停止/Reset 后旧命令继续执行。底盘远程命令使用墙钟 lease（默认 0.5 s、最大 5 s）；这不适合作为训练 episode 的时间基准，RL 应走同语义的进程内执行接口。

## 5. 机器人、控制和场景的实际实现

### 5.1 机器人及冻结动作

来源为本地 `description/car_with_xarm.urdf.xacro`、xArm 官方描述引用和项目 v0.2 仿真假设，经 `tools/model/` 导入/后处理生成 USD。原 G1 几何是实机 G2 的功能替代，平行夹爪也是功能性模型；都不能宣称为实测 G2 内部机构。`description/runtime/kinematics_v02.urdf` 只服务运动学，不能用来判定完整物理质量/碰撞。

| 子系统 | 实际结构与控制 | 证据与限制 |
|---|---|---|
| Base | 浮动 articulation 的标称全向平面模型；每步写 root COM 的 vx/vy/wz，保留 vz/wx/wy；四轮 Fixed，导入后合并到 base | `control/planar_base.py`、`scene/planar_support.py`；PhysX 保留法向支撑和非平面响应，轮地有效切向摩擦 0，不是滚子牵引动力学 |
| Arm | xArm6 六旋转关节，按名字映射，位置目标 + 导入的 implicit acceleration drives | `assets/mobile_manipulator_cfg.py`、`control/arm_target.py`；cfg 中增益/上限 None 是继承资产，不是零驱动力 |
| legacy_g1 | 六旋转 DOF、一个主 Drive、五个 PhysX mimic；当前 YAML 选中 | `control/gripper_target.py`；`q_driver=0.85(1-g)` rad；原模态已验收，接触下平行性有限 |
| parallel | 两个 Prismatic Joint，左主 force Drive + 右同步约束；9 刚体/8 joint DOF 的整车 | `description/parallel_gripper.usda`、`config/gripper_parallel_control_cfg.py`；保留独立旧模型，当前非默认 |

公共动作保持：Base `[vx,vy,wz]`，body frame，m/s、m/s、rad/s；Arm `[q1…q6]` 绝对关节位置 rad，对应 `xarm_joint1…6`；Gripper `g∈[0,1]`，0 闭合、1 打开。未来策略可输出离散动作或末端增量，但转换到执行后端时仍须保持这些含义。

底盘轮半径 0.0753 m、轴距 0.372 m、轮距 0.478 m；X 前、Y 左、Z 上。臂安装原模型平移 `(0.051,0,0.046436)` m 相对安装父 frame 保留；底盘 frame 有 0.075564 m 的轮心高度关系。`measured_robot_params.yaml` 的整车质量 28.5 kg 是测量记录，分部质量/惯量仍含工程估计；平行模型去掉部分连杆后载荷不同，不能把所有变体都称为同一实测整车质量。

Arm FK/Jacobian 由 `control/arm_kinematics.py:UrdfArmChain` 从共同 URDF 构造；末端 teleop 和抓取使用 Isaac Lab DLS DifferentialIKController。关节限位、位姿残差和单步异常检测存在，但它不是全局路径规划器。当前 teleop 速度约 0.1 m/s、30°/s，正常关节轨迹默认上限 45°/s；目标关节相邻步长 >0.04 rad 可拒绝并 Hold。原始 `joint_vel` 有 solver velocity 语义问题，不能直接作为已冻结的真实 qd 观测，见 `docs/version_log/JOINT_VELOCITY_DIAGNOSTIC.md`。

平行夹爪名义开口 `w=0.002+0.086g` m（2/45/88 mm），每侧位移 0–0.043 m，轴向为基座 ±Y；Prismatic 约束保持夹指姿态，mimic 保持平移同步。单指包络约 32×31.92934×66.92934 mm、质量 0.048304 kg；TCP `(0,0,0.172)` m。主 Drive 2000 N/m、30 N·s/m、maxForce 10 N，关节速度上限 0.05 m/s、命令限速 0.04 m/s；10 N 是主广义驱动力上限，不是每指夹持力实测。正常接触时实际开口与目标不同是有限力驱动的正常行为。

旧 G1 USD angular acceleration Drive 声明 stiffness 625、damping 0，历史 tensor 读值约 35809.86/0（角度与弧度表达不同）；maxForce 50 是旋转驱动力矩限制，不能当指尖 50 N。mimic `naturalFrequency=400`、`dampingRatio=1` 是原参数，不直接标成 400 Hz。这些来自已有 USD 审计和历史运行记录，本轮没有重新读 PhysX 内部状态。详见 [夹爪原始审计](design/GRIPPER_IMPLEMENTATION_AUDIT.md) 与 [平行模型报告](design/PARALLEL_GRIPPER.md)。

### 5.2 场景、物体和随机化

入口 `scene/scene_cfg.py:SCENE_NAMES/get_scene_cfg`，builder 为 `scene/tabletop_scene.py:TabletopScene`；frozen dataclass + replace 派生配置，未复用可变共享实例。全部是确定性 preset，尚无 episode 随机化分布。

| 场景 | 桌面尺寸 X×Y、上表面/厚度（m） | 用途 |
|---|---|---|
| empty | 无桌 | 自由控制/视觉诊断 |
| tabletop40 | 0.60×0.80；0.40/0.04 | 旧抓取和相机基线 |
| occlusion40 | 同上，含蓝色遮挡物 | 旧 C3 遮挡取证 |
| tabletop40_wide | 0.60×1.60；0.40/0.04 | 加宽桌边空间 |
| occlusion40_wide | 同上，含蓝色遮挡物 | 新场景的复用基础 |
| experiment1_table50 | 0.60×1.60；0.50/0.02 | 第一类论文场景；不代表完整观察/抓取可行性已通过 |

桌前缘 X=0.90 m、桌中心 X=1.20 m。50 cm 场景桌板中心 0.49、下表面 0.48 m，四腿高 0.48 m、截面 0.04×0.04 m；40 cm 场景中心 0.38、下表面/腿高 0.36 m。Visual 和 Collision 共用 Cuboid 几何。没有 `experiment2_shelf`。

红 target 为 5 cm cube、0.10 kg，XY=(1.00,0)。蓝 occluder 为 0.045×0.08×0.12 m，XY=(0.95,0.04)，密度假设 500 kg/m³→0.216 kg。当前两者都启用动态刚体、重力、碰撞，材质 0.5/0.5/0（静摩擦/动摩擦/恢复系数）。初始中心为桌面+半高+2 mm 净空：50 cm 场景红 0.527、蓝 0.562 m，沉降后约 0.525/0.560 m；40 cm 场景对应 0.427/0.462 m。

因此应区分：**旧场景桌子几何未改；旧 occlusion 场景的蓝块物理属性后来已改为动态。** 不能笼统说旧场景所有参数都与 d5445bdb 一致。`TabletopScene.reset/update/collision_body_poses` 同时处理两物体，安全几何读 live pose，避免使用移动前的静态障碍物包围盒。尚无物体库、目标类别随机化或布局采样。

### 5.3 视觉层

平行夹爪保留 G1 外壳/手指网格，装饰连杆由 `scene/gripper_visuals.py` 读取实际 joint_pos 被动动画，不增加 DOF/Drive。三开度/Reset 历史视觉 PASS。但凸包半空间审计证明装饰顶点有约 6.7–21 mm 的外伸漏覆盖，**没有新增 Collision Proxy**；跨接基座和移动指的变形视觉不适合简单固定代理而不影响夹口。此区域可视觉穿透且不触发接触事件，仍是明确限制，不能称“全外形碰撞保护”。

麦轮 B1 位于 `scene/wheel_visuals.py:MecanumWheelVisuals`：仅写 `/World/Robot/base_footprint/visuals/{front_left_link,front_right_link,back_left_link,back_right_link}` 的轮心 Xform，网格为其 `/mesh`；局部 +Y 自转。支撑独立位于 `collisions/mesh_{3,4,1,2}/cylinder`，不旋转共同父节点。输入实际 COM 速度，先用 `v_center=v_COM+ω×(p_center−p_COM)` 换到轮矩形中心，再投影到水平 yaw 机体系。FL/FR/BL/BR 轮速为 `(vx−vy−kwz, vx+vy+kwz, vx+vy−kwz, vx−vy+kwz)/r`，r=0.0753、k=0.425 m。积分仿真 dt，Reset 归零；无真实轮轴 DOF，未做 B2 误差/延迟/随机化。

## 6. RGB-D、感知和真值边界

### 6.1 仿真传感器已经提供什么

`sensors/wrist_camera.py:WristCamera` 挂在合并后的 xarm_link6 下，光学路径为 `/World/Robot/xarm_link6/xarm_link_eef/xarm_camera_link/xarm_camera_color_frame/xarm_camera_color_optical_frame`。640×480、30 Hz、clip 0.02–10 m；RGB uint8、`distance_to_image_plane` float32 米，是 optical Z 深度，不是沿射线距离。原始无命中深度保留 Inf，预览伪彩色另行生成；不能把预览 PNG 当度量深度。

输出含 active K、相机世界位姿/外参、帧号/仿真时间；quaternion 采用 wxyz，SciPy 转换时须调序。Camera reset 保留 sensor/render product 并清帧状态。GUI preview 复用 viewport，异步等待 UI 后 `dock_in(Stage, DockPosition.SAME)`，失败警告并保留浮动；这是布局能力，不增加感知算法。

三个 profile：sim_default、real_intrinsics、real_extrinsics_candidate。默认 active K 历史约 fx=fy=426.666656、cx=320、cy=240；真实请求 K 为 610.180/610.833/314.694/247.336，Isaac 4.5 历史实际回读约 fx=fy=610.506531、cx=320、cy=240。真实外参候选曾导致目标不可见，尚不是合格的实机安装标定。D435/D435i 具体型号也待实物确认，IMU 未使用。

### 6.2 不能误认为已完成的感知

| 能力 | 当前仿真工程的事实 |
|---|---|
| RGB-D、K、pose、截图/原始深度 | 已实现并有历史相机与 Mission02 记录 |
| 投影、射线/坐标变换 | 有相机 sanity 和 C3 box ray-entry 诊断；不是通用重建后端 |
| 深度反投影点云 | mobile_manipulator 未发现通用实现；独立 demo 有 `RGBDFrame.backproject` |
| 目标检测/分割/6D 定位 | 无通用模块；C3 有固定颜色阈值和真值射线验证，仅是场景 sanity |
| 抓取位姿估计 | C2 使用仿真物体真值和固定抓取姿态，不是 RGB-D 抓取估计器 |
| 累积地图/TSDF/ESDF | mobile_manipulator 未接入；独立 demo 已实现并留下输出 |
| 主动视点/观察终止 | 未发现实现、策略权重或训练结果 |

C3 `tasks/occlusion_scene.py:box_entry/capture` 根据目标/遮挡物真实尺寸、位姿计算被挡射线，再用 RGB 颜色和深度验证；20–80% 遮挡等阈值是该固定场景验收条件。它不是可直接用于策略观测的“感知可见率”。旧 corridor 检查使用历史 G1 手指 mesh/pose，只证明特定目标空间走廊被阻挡，不能证明当前机器人姿态无碰撞路径存在。平行夹爪明确拒绝复用该参考；C3 CLI 也只允许两个旧 occlusion 场景。

`ground_truth_grasp_rgbd.py` 在前后采图、逐帧审计相机跟随，但目标位置和抓取轨迹仍来自 C2 真值。输出 `camera_info.json` 等可能带目标真值/投影信息；未来必须单独组织 evaluator 数据，不能把整个 JSON 自动拼进 policy observation。

### 6.3 独立 cuRobo 建图实验实际完成度

`curobo_mapping_demo/rgbd_mapping/frame.py` 定义 owned NumPy RGBDFrame、校验和反投影；`ros_adapter.py` 收同步对齐图像，`curobo_adapter.py` 转 CameraObservation，`live_mapping.py` 串行操作 Mapper 并由 `viewer.py` 显示 Viser。ROS 与 CUDA 解耦，支持文件归档和回放。

本轮读到 `outputs/abc_20261203_181103/{capture,A,B,C}/summary.json`：四组各融合 50 帧，`error` 为空、allocation_failures=0；A/B/C 使用相同输入 manifest。目录内有 `rgb.png`、`depth_m.npy`、`frame.npz`、`frame.ply`、`mesh.glb`、config/result JSON。A 的 TSDF 为 1 cm，B/C 为 5 mm；ESDF 为 2 cm，范围 2×2×2 m，另比较颜色网格。这是**历史建图运行证据**，不是本轮 CUDA PASS 或规划碰撞正确性认证；health 还记录 support_overflow_count，不能因程序结束正常就假定融合完全无损。

当前适配器将 `T_world_from_optical=I`，world 固定为相机光学系。它不能不经改造直接累积移动腕相机帧；接入时需要每帧真实采样时刻的外参、机器人运动补偿、坐标契约和地图 Reset。无效深度语义也不同：该 demo 要求有限非负、invalid=0，仿真原始数据有 Inf，必须在 adapter 中显式转换并保留 mask。

ESDF 的未知区域没有被可靠区分，不能把未知当自由空间。该工程没有把 MotionGen/MPC/抓取执行接到 mobile_manipulator。保持独立实验与环境，避免现在把两套 NumPy/Warp/依赖强行合并。

## 7. 运动执行、抓取、安全和失败处理

C2 `tasks/ground_truth_grasp.py` 的流程：沉降并读取真值 target → 必要时受桌前界约束地前移底盘 → 用 URDF FK/Jacobian+DLS 求 pregrasp/grasp/lift → 打开 → 关节轨迹接近 → 根据实际手指 mesh 做指端落点修正 → 真实闭合/双侧接触 → 抬升 → Hold 和结果评价。目标位姿、物体尺寸、夹指几何来自仿真真值。它是固定任务的非学习示例，不是一般抓取规划器或底盘臂联合优化器。

成功检查包括抬升后物体底部高于桌面至少 5 cm、双侧真实接触、保持约 0.5 s、相对漂移等；不通过 attach、teleport、关闭重力制造成功。Mission02 使用连续双侧接触作为闭合结束条件；parallel 定向诊断额外验证了 g=1 释放和重力落桌，不能把该额外诊断等同于所有 Mission 都有完整放置阶段。

| 层 | 当前状态/动作 | 与规划的边界 |
|---|---|---|
| ArmTarget | MOVING/HOLD，有限速的绝对 q 目标；安全 ticket 检查 | HOLD 是保持命令，不是无外力位姿锁死，也不是到达的充分证据 |
| Cartesian teleop | 接受局部 IK 或因残差/不可达/异常步长拒绝并 Hold | NORMAL 安全态下也可 IK REJECT；没有证据将所有锁定归因于奇异点 |
| Arm/Gripper ContactSafety | NORMAL→CONTACT_HOLD→RECOVERY_PENDING；危险接触连续清除 0.5 仿真秒并显式 Num5 才恢复 | 接触后的监督，不能当作执行前全轨迹避碰；R 清场景/队列/状态 |
| Base 独立安全 | 实际接触后去除朝内速度、保守过滤 yaw；manual_safe 还用近场几何限制；legacy/table staging 有桌前界 | 是局部过滤/边界保护，不会搜索绕障路径，也不等同于 Arm latch |
| Runtime / Mission | 排队、完成/拒绝、代次取消、COLLISION_FAILURE/OPERATION_CANCELLED | 还没有通用 episode 状态机；任务靠 procedural stages 和 `tasks/safety.py:task_step` 传播失败 |

`ContactPolicy` 按 Robot/Fixture/Object/Ground/Unknown 分角色，不按颜色推断：Robot–Object 保留物理接触并产生任务事件，正常夹物不会触发共享停止；Arm/Gripper–Fixture、非支撑地面、未知对象会停；四轮合法支撑放行。Robot–Robot self collision 标记 deferred，通用自碰撞监督尚未完成。CPU 回调与 GPU tensor backend 均有实现；GPU 接触身份回退/采样限制应沿用历史报告，而非声称逐三角面完美检测。

**执行前**有范围/限位/IK 检查、某些场景的边界或近场几何检查，以及离线 OBB/走廊分析；未发现通用 arm swept-volume 全轨迹检查。**执行后**的真实接触观察触发共享停止，这是 Safety-1/2A 的核心。cuRobo 尚未为该执行链提供碰撞规划。

已知人工问题仍包括：压住桌面后无法通过普通命令退离；NumPad Divide 的受限人工退离仅待办，未实现；持续 RPY Yaw+ 可能触发 0.04 rad 异常步长保护。`Demo.step()` 仍有姿态/arm Hold 断言（roll/pitch 历史峰值 <10°、arm error <5°），可能以 AssertionError 正常进入清理退出；不能把所有窗口退出都认定为底层 segfault。曾提交的 Traceback 正是这类应用断言，但没有同期完整状态就不能确定其动力学根因。

## 8. 功能完成度与证据分级

分级：**V** 已实现且有运行证据；**I** 已实现但运行结果未确认；**P** 部分实现；**D** 仅设计/接口；**N** 尚未实现；**H** 历史实现、当前状态不明确。V 也必须注明历史适用条件。

| 功能 | 级别 | 源码/记录与结论 |
|---|---|---|
| Base/Arm/legacy Gripper Foundation | V（历史） | Beta1/2/3 文档及 v1.0 release summary；未重跑当前工作区完整物理回归 |
| Camera、停靠、RGB-D 存储 | V（历史） | WristCamera、GUI 异步 dock；Camera 文档、Mission02 `20261012_131959_085573/grasp_result.json` PASS |
| C2 真实物理抓取 | V（限定场景/姿态） | ground_truth_grasp；旧 Mission 和 parallel tabletop40 真实抓取证据；不等于任意目标/50 cm 抓取已过 |
| 50 cm 桌几何/注册 | V | `experiment1_table50/20261012_225313_873578/geometry.json` PASS；本轮 5 项 preset 测试通过 |
| 平行夹爪机构/物理抓取 | V（历史，当前未选） | `parallel_gripper/20261013_131903_387578/report.json` motion-contact PASS；`132230_673904/report.json` grasp PASS |
| 平行装饰连杆视觉 | V（历史） | `parallel_gripper/20261013_203958_955846/report.json` 三开度和 Reset PASS；早期 timeout/失败保留 |
| 装饰连杆全外形碰撞 | P | `gripper_visual_coverage/report.json` 证实漏覆盖；无代理；不能因视觉 PASS 宣称碰撞完整 |
| 麦轮 B1 | V（分阶段历史） | `wheel_visuals/20261014_090917_456819/report.json` 总 FAIL，但各运动阶段通过；`091124_473202/report.json` Reset 定向 PASS，合并构成 B1 证据 |
| 蓝块动态化 | V（限定历史+本轮离线） | `dynamic_occluder/20261015_142255_809701/physics_report.json` PASS；本轮 5 项配置/Reset/live OBB/GPU 注册逻辑测试 PASS |
| YAML 迁移 | V（历史）/当前配置基线不一致 | `configuration_migration/unit_tests_final.txt`、`path_move_tests.txt` 14 PASS；本轮两项默认值断言失败，非无条件沿用历史 PASS |
| Safety-1 | P | `safety_1_unified_stop/20261012_123054_873213/summary.json` 为 PARTIAL；自动化有证据，实体键盘/物理漂移原因未完整验收 |
| Safety-2A | V，有限制 | `safety_2a_collision_roles/20261012_152107_645453/safety_2a_summary.json` PASS_WITH_LIMITATIONS；不是全自碰撞/扰动物体安全证明 |
| C3 遮挡验证 | V（旧 G1 旧场景） | `occlusion_scene/20261012_133118_435584/report.json` PASS；新夹爪 corridor 未验证 |
| 感知检测/通用抓取估计/主动观察 | N（只有相关诊断片段） | 无独立感知算法链；C3 真值指标不能充当策略观测 |
| 仿真中的地图/cuRobo 规划 | N | 没有接入当前包；独立 demo 的建图为 V（历史），规划执行未接入 |
| RL env / reward / termination / PPO权重 | N | 未发现本项目 Gym 注册、Direct/ManagerBasedRLEnv、训练入口、checkpoint 或训练曲线 |
| sim-to-real backend | D/H | Common Action 文档和历史 SDK/STM32 审计；CarNav 当前缺失，现役固件/ROS 链路不能确认 |

上述相对 evidence 路径均位于 `generated/evidence/`，本轮实际读取了关键 JSON 的结果字段，而不是只引用报告标题。

平行夹爪历史接触：单侧约 2.409 N、driver 受阻偏差约 1.146 mm，而夹面偏角约 0.00000226°、左右差约 0.001278 mm；tabletop40 抓取后物体底部约 0.51198 m，释放后回到 0.40 m，最大左右差约 0.05356 mm。这支持“姿态约束稳定但有限平移驱动会让位”，不等于真实 G2 精度或夹持力标定。

动态蓝块首次 `20261015_141124_441836` 因启动沉降阶段套用 2°运动跟踪限而 FAIL；后续 retry_context 明确只修正诊断阶段适用性，原 GUI 断言不变。正式报告中低速推移约 4.01 mm、峰值约 1.433 N，并检查撤离、沉降和 Reset。保留首个 FAIL；不能据后一 PASS 宣称所有移动物扰动安全都已解决。

B1 首次总 FAIL 来自额外要求 Reset 沉降后的累计轮角 <0.001 rad，实际约 0.0011 rad；Reset 当刻归零和真实速度积分已通过。后续只补测正确的 Reset/静止条件，未改 Beta2 阈值。前后、左右、正反 yaw、组合运动通过；实际 COM 平面速度误差最大约 0.0001654 m/s、0.0000596 rad/s。此处准确复用阶段结果，不改写首次总 FAIL。

### 8.1 本轮实际验证（与历史分开）

最小集合为一次离线 unittest 调用、配置快照差异定位、Python AST 检查和 Git/文档静态检查；不运行仿真套件。

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
PYTHONDONTWRITEBYTECODE=1 /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python -m unittest \
  tests.test_configuration tests.test_dynamic_occluder tests.test_experiment1_scene \
  tests.test_contact_policy tests.test_contact_safety
```

| 测试 | 本轮结果 |
|---|---|
| configuration | 10 项中 8 PASS、2 FAIL：`test_exact_pre_migration_values_types_signatures_and_profiles`、`test_original_exports_consumers_and_source_paths` |
| dynamic_occluder | 5 PASS；含 mock/AST 抽取测试，不是新的 PhysX 接触测试 |
| experiment1_scene | 5 PASS；静态配置，不是新 USD runtime bounds 回读 |
| contact_policy | 18 PASS |
| contact_safety | 23 PASS |
| 合计 | 61 项，59 PASS / 2 FAIL；unittest 自报约 0.567 s，不含解释器启动 |
| 配置快照逐键比对 | 唯一差异为 GRIPPER_TYPE：fixture parallel → 当前 legacy_g1 |
| AST 语法 | 正式包、launch、tests、tools 共 123 个 `.py` 全部解析成功；不等于所有运行导入成功 |
| Git | 开始 `git diff --check` 无输出；收尾再次检查，并核对已有文件哈希 |

本轮 NOT RUN：Isaac GUI/CPU Physics/CUDA Physics、当前设备相机、任何新抓取/接触、全 Beta、全 Mission、cuRobo CUDA、训练。理由是审计文档任务没有新增业务行为，而且当前 NVML 状态异常；没有回退设备后冒充原设备通过。

## 9. 恢复使用：运行入口、输入和输出

以下是根据当前 parser/源码整理的复现入口，**本轮未执行其中的仿真命令**。先由用户另行解决驱动/库不匹配，再按 AGENTS 在宿主核对 GPU/显存/进程；同一时刻只能一个 Isaac。每条 Mission 独立启动，先退出上一窗口并确认进程结束，不能在已有 GUI 旁再运行 Mission。

```bash
source /home/xiangchen/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
cd /home/xiangchen/isaac/projects/mobile_manipulator

# 当前双 3070 Ti：环境恢复并核对显示索引后使用；夹爪仍由 YAML 选择
python launch/mobile_manipulator_gui.py --scene experiment1_table50 \
  --device cuda:1 --camera-preview --camera-profile real_intrinsics \
  --kit_args="--/renderer/multiGpu/enabled=false"

# 三个独立任务入口，每次只选一个运行
python launch/missions/01_ground_truth_grasp.py --device cuda:1 \
  --kit_args="--/renderer/multiGpu/enabled=false"
python launch/missions/02_ground_truth_grasp_rgbd.py --device cuda:1 --camera-preview \
  --kit_args="--/renderer/multiGpu/enabled=false"
python launch/missions/03_occlusion_scene.py --device cuda:1 \
  --kit_args="--/renderer/multiGpu/enabled=false"
```

GUI 可选六个场景。Mission01/02 默认 tabletop40；Mission02 默认 real_intrinsics，会保存前后 RGB-D 和抓取结果；Mission03 默认 occlusion40，观察遮挡和历史抓取走廊，不执行避障或抓取。当前 legacy_g1 可以走旧 C3 几何参考；切回 parallel 后 C3 专用 corridor 应预期被拒绝，不应绕过保护。不要把 `--scene experiment1_table50` 强行传给只支持旧场景的 Mission 当作已验证入口。

下列客户端对**已经运行的 GUI**发送命令，不创建第二个仿真实例：

```bash
python launch/control/send_runtime_command.py safety-status
python launch/control/send_arm_target.py --home
python launch/control/send_arm_target.py --observation
python launch/control/send_gripper_target.py 1
python launch/control/send_runtime_command.py stop
python launch/control/send_runtime_command.py reset
```

输出是 JSON 接受/拒绝及 GUI 终端执行日志。接收成功不等于动作到达。具体按键以 `teleop/keyboard.py` 和 COMMAND 为准；Num5 恢复、R 全局 Reset、拟新增数字小键盘 `/` 尚未生效。当前 COMMAND 中部分 `cuda:0` 示例、固定蓝块描述及 Python 配置修改说明已落后于现状，本轮仅指出，不改用户文件。

开发验收入口分组：`tools/diagnostics/check_parallel_gripper.py`（motion-contact/grasp/visual）、`check_wheel_visuals.py`、`check_dynamic_occluder.py`、`check_experiment1_scene.py`、`check_safety_1.py`/`check_safety_2a.py`、`check_wrist_camera.py`；旧 Foundation 在 `tests/test_arm_position_control.py`、`test_planar_base_control.py`、`test_gripper_position_control.py`。这些很多会启动仿真，不能用全 tests discover 当作轻量检查。模型生成由 `tools/model/generate_urdf.sh`、`import_usd.py`、`build_parallel_gripper.py` 完成，恢复使用时不要默认重建已验收资产。

## 10. 已知问题与技术债务

| 优先级 | 事项 | 恢复时应如何处理（本轮不实施） |
|---|---|---|
| P0 运行阻塞 | NVIDIA kernel/NVML 不匹配 | 用户/管理员处理，再重新轻量检查；不自动更新系统或反复启动 Isaac |
| P0 可复现性 | 18 修改+28 未跟踪；ignored 资产和证据；第三方本地补丁 | 先备份并生成版本/配置/资产清单，再经授权分类归档；本轮不提交 |
| P0 实验选择 | 当前 legacy 与注释/测试 parallel 不一致 | 用户决定正式实验夹爪；将“固定迁移快照”与“允许用户选择”测试职责分开讨论，不为 PASS 改物理 |
| P1 安全边界 | 接触 Hold 无受限退离、自碰撞 deferred、Object 接触不自动停 | 保留基线，研究任务自行定义失败/扰动成本；不能把 RL action 放行等同安全证明 |
| P1 几何 | 装饰连杆漏碰、convex hull 填凹槽、平行夹爪旧 corridor 不适用 | 建立任务适用范围；如以后修改外观/代理，单独评估抓取通道 |
| P1 感知 | 真值 grasp/可见性与 RGB-D 混用、候选外参未合格、K 近似 | policy/evaluator 分离；先明确传感器契约和简化感知基线 |
| P1 环境化 | GUI 顶层启动、单例 world 路径、task wrapper 改 step、墙钟 lease | 提取最小运行核心与进程内接口，再单环境 episode；不立即做大规模向量化 |
| P1 训练基础 | 无 reward/reset/termination/策略数据契约和评估分布 | 先确定任务闭环，再接一个现有 PPO runner |
| P2 文档漂移 | README 场景清单、COMMAND、代办、早期夹爪报告过时 | 保留历史含义，后续增量更新“当前状态”索引，避免改写历史 FAIL |
| P2 独立建图 | 无 Git 管理、固定相机 world、未知 ESDF 语义 | 独立工程先固定版本/帧契约；不直接拷贝成移动腕相机后端 |

## 11. PPO 初步实验的可行性和依赖

### 11.1 资料查找与结论边界

在 `/home/xiangchen/isaac` 和可用的 Documents/文档目录中查找 Markdown 名称与项目资料，未找到 `PPO_ACTIVE_VIEW_AND_STOPPING_DESIGN.md`、`RGBD_CUROBOV2_PPO_PLAN.md` 或可明确识别的课外导师研究方案文件。本轮没有虚构其内容。以下为基于当前代码的规划建议，后续收到原文后再比较；不是对导师方案的复述。

### 11.2 可以先做什么

可以先做**固定底盘、少量可达视点、结构化传感器特征、离散动作+COMMIT、MLP 策略**的局部观察原型。这里“可以”指依赖较少、能复用已存在控制/采图，不代表目前已经有可直接训练的任务。

第一步应先做一组不依赖 cuRobo 的、经过检查的候选视点及转移：用现有 FK/DLS 求姿态并保留关节轨迹，但逐段确认限位、碰撞和实际相机可见性。仅候选端点可达不能证明两点间路径安全。最初可限制在已验证的桌上方局部运动区域；不能用接触后停止代替所有执行前检查。

初步 observation 可包含实际 q、当前视点编号、已访问掩码、传感器得到的目标像素/深度统计、有效深度比例、重复观察次数和剩余预算。若用颜色规则估计目标，应明确是固定颜色场景的简化感知；没有目标像素时必须提供 unknown/valid 标记，不能偷偷补真值位置。固定视点图只是一种执行适配，最终可以替换为连续末端/构型动作。

COMMIT 表示终止观察、提交到既定抓取后端评估。若初期仍用 C2 真值抓取，则必须标为 **oracle-grasp 原型**：可用于验证 episode 和停止策略接口，但无法证明感知改进提升了真实抓取决策。若真值后端从所有视点都能同样成功，视点奖励和 COMMIT 将失去研究意义。有效实验需要抓取候选/置信度或执行结果确实受当前感知质量影响。

### 11.3 最小 RL 环境仍缺哪些模块

| 必补模块 | 最小职责/验收 |
|---|---|
| 无 UI 强依赖的仿真生命周期 | 单次创建 App，构造/step/reset/close；保存原 Foundation 参数及更新顺序 |
| Observation builder | 明确 shape/dtype、frame、单位、时间戳、缺测 mask；只读允许的传感器和本体状态 |
| Action adapter | 候选视点/COMMIT→目标执行；记录 invalid/unreachable，不让 policy 直接操作 articulation |
| Episode reset | 重置 robot/objects、控制器/安全 latch、相机帧代次、历史特征、计数/RNG；重复 Reset 确定性检查 |
| Reward / evaluator | 原型可比较信息改善、动作时间/路程成本、重复视点、失败与最终任务结果；权重待实验决定，不在基础控制层写 reward |
| Terminated / truncated | COMMIT/成功/不可恢复任务失败 vs 时间或步数预算；引擎崩溃/传感器故障单独记 infra error，不能混成策略失败样本 |
| 时间和频率 | physics 120 Hz、camera 30 Hz；决策周期/decimation 尚未定义，必须等待新帧和动作完成/超时，不能按 wall-clock lease 驱动 episode |
| 基线及评估 | 固定观察后提交、随机有效视点、几何/感知贪心、固定预算；同种子同场景同抓取后端比较 |
| 训练/恢复日志 | 配置快照、Git+工作区状态、资产 hash、种子、action/reward/失败原因、checkpoint 和可视化回放 |

原生接口参考可读本地 IsaacLab `source/isaaclab_tasks/isaaclab_tasks/direct/cartpole/cartpole_env.py` 的 `_pre_physics_step/_apply_action/_get_observations/_get_rewards/_get_dones/_reset_idx` 以及现有 RL runner；该官方示例存在不等于本项目已接入。建议先做一个符合这些生命周期的单环境适配，再选一种已安装训练后端，避免自己重写 PPO 和同时适配所有库。

离散视点动作往往持续不同仿真时间。原型应固定一次决策的执行预算，或明确按真实持续时间计算成本/折扣；必须记录“决策步”与“物理步”区别。开始先一个环境测资源，双 8 GB 显卡不能假定能容纳大规模并行 RGB-D 场景；本轮也未测吞吐。

### 11.4 从原型走向课题实验

阶段一固定底盘用于隔离传感器、视点转移与停止决策；阶段二加入有限底盘候选位置或小范围 `[Δx,Δy,Δyaw]` 高层构型动作，由 adapter 转为既有 body velocity 和关节目标；阶段三才比较连续底盘臂联合调整、规划后端及更丰富感知。加入底盘后需要核对运动相机地图、动作时序、可达性/安全及实车速度误差，不把固定底盘假设写进通用 SensorFrame 或机器人接口。

正式课题实验还需要目标/障碍布局分布、训练/测试拆分、多种子、合理非学习基线、消融、任务成功率/观察成本/碰撞与扰动统计，以及感知失败分析。50 cm 桌高只是场景参数；完整构型可行性与实车对应关系仍待预实验。PPO 与 cuRobo 两条路线可并行：前者先闭合 episode/观测/动作，后者独立验证地图/规划，再替换规划适配器。

## 12. 推荐的未来架构和目录树（只规划）

建议保留当前仓库，不新建一个复制 Foundation 的同级 PPO 项目。现有模块已较清楚，主要问题是运行生命周期集中和任务/真值边界不明确。先按需要新增少量文件，只有形成多个实现时再拆子目录；下树是目标职责，不要求一次建齐空目录。

```text
mobile_manipulator/                     # 现有仓库，保留 Git/资产/历史
├── description/ + assets/              # 源模型与构建产物，未来补资产 manifest
├── mobile_manipulator/
│   ├── config/                        # 现有类型/values；任务参数与物理基线分开
│   ├── assets/                        # robot asset factory，不放视觉动画
│   ├── sim/                           # 新增最小 context/step/reset/state adapter
│   ├── control/                       # 保留 Foundation、FK/IK、公共动作适配
│   ├── scene/                         # builder/preset、碰撞辅助、现有 runtime visuals
│   ├── sensors/                       # Isaac RGB-D 采集，不依赖 PPO
│   ├── perception/                    # 新增 frame 契约、反投影、特征/地图接口
│   ├── planning/                      # 视点/抓取候选、轨迹请求与结果
│   │   └── curobo_adapter.py          # 真正需要接入时才建立，延迟导入可选依赖
│   ├── tasks/                         # 保留旧 C2/C3；新增局部观察任务规则
│   ├── evaluation/                    # 特权真值、成功/扰动指标，仅评价使用
│   ├── envs/                          # IsaacLab/Gym lifecycle，obs/action/reward/done组合
│   ├── learning/                      # 一个 PPO runner 配置/策略适配，不重写算法库
│   ├── baselines/                     # fixed/random/greedy，共用环境和预算
│   ├── visualization/                 # 研究叠加图/回放；已有 scene visuals 不为目录而搬家
│   └── teleop/                        # GUI 客户端、键盘和runtime队列，依赖 sim 接口
├── launch/                            # gui/missions；未来 train.py/evaluate.py/replay.py
├── tools/ + tests/                     # 构建、诊断、契约与定向验收
├── generated/evidence/                 # 原验证证据；保持历史不可混写
├── generated/experiments/              # 将来训练/评估的唯一 run id 输出
└── docs/design/ + docs/version_log/     # 当前设计与历史分离
```

依赖方向建议：

```mermaid
flowchart TD
  Policy[PPO / 非学习策略] --> Env[环境接口：observation、action、done]
  Env --> Task[任务规则 / 奖励组合]
  Env --> Obs[传感器特征与状态契约]
  Env --> Exec[动作/规划适配]
  Exec --> Plan[可选规划后端：局部视点或 cuRobo]
  Exec --> Safe[现有安全监督与控制]
  Safe --> Sim[Isaac backend / robot / scene]
  Sim --> Sensor[RGB-D + 本体读回]
  Sensor --> Obs
  Sim --> Eval[特权真值评价]
  Eval --> Task
  Eval --> Log[评估日志/离线可视化]
  Obs --> Policy
```

禁止反向依赖：sim/control 不 import PPO task；policy 不持有 Articulation、USD Prim、cuRobo Mapper；感知不写机器人命令；规划不绕过安全层；评价不把物体真值回填 observation。奖励可在仿真训练时使用特权真值，但 actor 输入、推理接口和部署时数据必须分开；若以后采用 privileged critic，要显式记录其范围，不能无意泄漏。

建议共享的最小数据契约：`SensorFrame(rgb, depth_m, valid_mask, K, T_world_optical, sim_time, frame_id, reset_generation)`；`RobotState(q, base_pose, gripper_opening, validity)`；`MotionRequest/Result(status, reason, timing, trajectory)`。这些是规划名词，当前尚无这些统一类。物体角色使用 Target/Object/Fixture 等语义，不把红/蓝颜色和固定底盘写死在接口。

与真实 ROS2 工程继续分仓库，通过 frame、单位、时间戳、动作顺序、限幅、控制频率和终止语义对齐；不把 Nav2、Cartographer、MID360 复制到本仿真工程。独立 curobo_mapping_demo 保留采集/回放/Mapper 参数实验，不作为训练包的隐式 import 路径；以后提炼小的数据契约或 adapter，先不建设多仓共享大框架。

## 13. 现有文件的复用与迁移建议

| 现有位置 | 建议 | 前置条件/原因 |
|---|---|---|
| `control/arm_target.py`、`gripper_target.py`、`planar_base.py` | 原位复用 | 冻结动作和 Foundation；必要 adapter 仅转换任务动作 |
| `control/contact_safety.py`、`scene/contact_*`、`runtime_base_safety.py` | 先原位复用 | 有跨模块依赖和历史验收，不能为目录美观先搬安全层 |
| `control/arm_kinematics.py`、runtime URDF | 复用 FK/Jacobian | 不新建全套运动学求解器；保持 frame/关节顺序 |
| `launch/mobile_manipulator_gui.py:Demo` | 分阶段提取 context/step/reset 到 `sim/` | 先去掉 import 即启动副作用；保留 GUI wrapper，验证行为等价 |
| `sensors/wrist_camera.py` | 原位保留采集 | 另写感知 frame adapter，不改相机渲染语义 |
| `sensors/wrist_camera_demo.py` | 演示/保存保留；未来分离 truth 元数据 | 让训练数据生产与演示取证不互相依赖 |
| `tasks/ground_truth_grasp*.py` | 保留为明确的 oracle 基线 | 后续分离求解、执行、评价，不冒充传感器抓取 |
| `tasks/occlusion_scene.py` | 保留 C3 历史诊断 | 真值可见性移为 evaluator 的候选实现；旧 corridor 不作为通用规划器 |
| `scene/gripper_visuals.py`、`wheel_visuals.py` | 原位保留 | 当前目录归属已正确；不迁至 assets，不复制第二份 |
| `config/values` 与 typed cfg | 复用并明确配置优先级 | 先解决选择与快照测试语义；构建型几何参数修改还涉及资产重建，不能只改 YAML 就视为 runtime 生效 |
| `tools/diagnostics`、`tests/support` | 保留定向基线 | 未来补轻量/仿真测试标识，不因文件历史久就删除 |
| `docs/version_log`、失败 JSON | 保留只读历史 | 报告指向精确运行，不把失败覆盖成最新 PASS |
| `curobo_mapping_demo/rgbd_mapping/frame.py` | 契约/算法可借鉴；不直接跨仓硬导入 | 先补 moving optical pose、invalid-depth/时间约定和版本边界 |

当前不建议把所有 scene 物理辅助再迁到一个庞大 safety 框架，也不建议一次性重写成 ManagerBased 全部组件。先用一条最小 episode 证明接口，再依据复用数量拆分。

## 14. 可视化能力与输出使用

| 内容 | 当前能力 | 后续最小扩展 |
|---|---|---|
| 场景/机器人运动 | Isaac GUI、主视口、夹爪/麦轮视觉 | 固定机位、状态文字、轨迹回放 |
| RGB-D | Wrist preview、RGB PNG、深度伪彩色及 raw NPY | 同屏显示帧时间、有效像素比例和目标特征；原始与标注图分存 |
| 点云/地图 | 独立 demo 的 Viser、PLY、GLB、ESDF 切片 | 经 adapter 接入移动相机坐标；显示未知区，避免把空白解释成自由 |
| 候选视点/相机轨迹 | 未实现通用可视化 | 视锥、可达/失败颜色、访问序号、实际运动轨迹 |
| 抓取/碰撞 | 现有碰撞几何/覆盖图、contact日志 | 候选夹口、规划轨迹、触点和法向；区分碰撞预测与已发生接触 |
| PPO 决策 | 无 | 动作概率条形图、选中视点、COMMIT 概率、invalid mask、传感器特征 |
| 训练与评估 | 无训练曲线/策略回放 | return、成功率、观察次数/时间、失败分类、多种子统计、episode视频 |

目前可直接用图片查看器打开 `generated/evidence/parallel_gripper/20261013_203958_955846/visual_{open,mid,closed,reset}.png`；装饰覆盖图在 `generated/evidence/gripper_visual_coverage/coverage_yz.png`；B1 初始/前进/组合图在 `wheel_visuals/20261014_090917_456819/`。本轮核查文件和记录，未重新进行逐图视觉验收；沿用原报告有限视角结论。

JSON 用编辑器查看状态和失败原因，trace 为逐步数据；NPY/NPZ 用对应环境 NumPy 读取并遵守相机 frame/单位，不能只看深度伪彩色作量化判断。独立建图输出位于 `/home/xiangchen/isaac/projects/curobo_mapping_demo/outputs/abc_20261203_181103/`；PLY 为点云、GLB 为网格，可用已有 Viser 工具查看，二者不等同于带未知语义的完整占据地图。

将来每个 run 统一输出 `config/metadata + metrics + frames/video + checkpoint（训练时）`，记录 seed、源码/资产 hash、场景/夹爪类型和失败原因。优先复用现有 JSON/PNG/Viser 与训练后端自带曲线；不为可视化先开发大型 Web 平台。

## 15. 下一阶段顺序和人工决策

1. **先恢复可复现运行条件。** 用户/管理员解决 NVML mismatch；重新检查显示 GPU/显存/单实例。确认当前应使用 legacy 还是 parallel；保留所有历史证据与未提交成果，另行授权归档。
2. **补齐事实与实验边界。** 提供缺失的导师/PPO 设计文档、当前实机/CarNav 位置；确认 50 cm 场景、动态蓝块、平行夹爪及视觉漏碰限制是否作为首个研究实验基线。最小运行只验证被选配置，不重跑全部 Beta。
3. **提取单环境运行核心。** 保持 Foundation 参数不动，将 GUI 变成运行核心的客户端；验证 step/reset/close 和安全门控等价。
4. **先做非学习观察闭环。** 一组有限视点、实际 RGB-D 特征、明确的抓取后端和 COMMIT 结果；跑固定/随机/贪心基线，检查动作是否能改变信息和任务结果。
5. **增加 episode 契约，再接 PPO。** 先测试 reset、缺测、invalid action、time budget、reward 和真值隔离，再启动短训练烟测；训练器只选一种，先单环境测资源。
6. **cuRobo 路线并行。** 独立验证固定相机地图、moving camera pose、未知空间和局部轨迹接口，再替换规划适配器；不阻塞前述原型。
7. **扩展到底盘臂联合构型及正式评估。** 在基线可复现后定义动作空间/控制频率和实车响应实验，再单独设计 B2；最后进行布局分布、消融、多种子和 sim-to-real 检查。

需要人工决定或尚无法确认：当前 legacy 选择是否为有意实验切换；正式基线采用哪个夹爪；当前硬件/相机型号与外参；50 cm 下候选观察/抓取的完整可行集；COMMIT 初期使用 oracle 还是传感器抓取后端；结构化 observation 可用信息和任务评价指标；是否/何时将未提交成果归档；独立 demo 的版本管理及两环境最终兼容方式。以上不以本轮审计代替研究决策。

本轮没有进入 B2、PPO 实现、cuRobo 集成、人工退离或新的场景开发。

## 附录 A：审计开始时 Git 文件清单

以下为开始时的完整非 ignored 修改/新增文件清单；本轮仅在此基础上新增本文。

```text
M AGENTS.md
M COMMAND.md
M docs/design/SCENE_INFRASTRUCTURE.md
M launch/mobile_manipulator_gui.py
M mobile_manipulator/assets/mobile_manipulator_cfg.py
M mobile_manipulator/config/arm_control_cfg.py
M mobile_manipulator/config/base_control_cfg.py
M mobile_manipulator/config/camera_cfg.py
M mobile_manipulator/config/gripper_control_cfg.py
M mobile_manipulator/config/runtime_cfg.py
M mobile_manipulator/config/simulation_cfg.py
M mobile_manipulator/control/gripper_target.py
M mobile_manipulator/scene/scene_cfg.py
M mobile_manipulator/scene/tabletop_scene.py
M mobile_manipulator/tasks/ground_truth_grasp.py
M mobile_manipulator/tasks/occlusion_scene.py
M tools/diagnostics/check_experiment1_scene.py
M 代办.md
? description/parallel_gripper.usda
? description/parallel_gripper_visual_baseline.usda
? docs/design/GRIPPER_IMPLEMENTATION_AUDIT.md
? docs/design/PARALLEL_GRIPPER.md
? docs/design/PROJECT_CODE_WALKTHROUGH.md
? docs/design/PROJECT_CONFIGURATION.md
? docs/design/WHEEL_VISUALS.md
? mobile_manipulator/config/gripper_cfg.py
? mobile_manipulator/config/gripper_parallel_control_cfg.py
? mobile_manipulator/config/values/arm.yaml
? mobile_manipulator/config/values/base.yaml
? mobile_manipulator/config/values/camera.yaml
? mobile_manipulator/config/values/gripper.yaml
? mobile_manipulator/config/values/runtime.yaml
? mobile_manipulator/config/values/simulation.yaml
? mobile_manipulator/config/yaml_loader.py
? mobile_manipulator/scene/gripper_visuals.py
? mobile_manipulator/scene/wheel_visuals.py
? tests/data/configuration_before_yaml.json
? tests/test_configuration.py
? tests/test_dynamic_occluder.py
? tests/test_parallel_gripper.py
? tests/test_wheel_visuals.py
? tools/diagnostics/audit_gripper_visual_coverage.py
? tools/diagnostics/check_dynamic_occluder.py
? tools/diagnostics/check_parallel_gripper.py
? tools/diagnostics/check_wheel_visuals.py
? tools/model/build_parallel_gripper.py
```

## 附录 B：本轮保护与交付记录

本轮只新增 `docs/SIMULATION_AUDIT_AND_RESEARCH_ROADMAP.md`。审计开始对 174 个已有 Git tracked/untracked 文件保存 SHA256，收尾核对未变；不含 ignored 大型资产的全量重新哈希。静态语法检查使用 AST，离线测试设置 `PYTHONDONTWRITEBYTECODE=1`，没有启动仿真或重建资产。开始/结束 `git diff --check` 通过；最终应为原有 18 modified、28 untracked，加本文 1 个 untracked，未暂存、commit 或 tag。历史运行结果、失败报告、用户 COMMAND/代办保持原样。

## 阶段冻结决策（2026-12-07）

本节是用户在审计后明确确定的后续约定；前述审计快照保留当时 legacy 默认、GPU 故障和两项失败的事实。当前默认已经恢复 parallel，legacy_g1 继续作为历史可选方案。61 项原离线检查通过，未改快照/断言；不因此认定物理回归自动通过。

继续在 mobile_manipulator 内扩展，不复制工程。curobo_mapping_demo 保持独立；场景原参数不因 PPO 试验随意修改，后续新增独立任务配置和场景采样逻辑。仿真核心与 GUI 分离，通用仿真、控制、传感器不依赖研究任务。目录职责约定如下，暂不创建目录或迁移代码：

| 职责 | 后续位置 | 依赖边界 |
|---|---|---|
| 生命周期、step/reset、状态读回 | `mobile_manipulator/sim/` | 依赖 Isaac/机器人基础模块，不依赖 PPO 或任务奖励 |
| 任务观测、动作、奖励、终止规则 | `mobile_manipulator/tasks/` | 组合感知/执行/评价；特权真值与 policy observation 隔离 |
| 强化学习环境适配 | `mobile_manipulator/envs/` | 组合任务和 sim，实现 Gymnasium/IsaacLab lifecycle，不内置具体优化算法 |
| 开源训练器、策略网络适配 | `mobile_manipulator/learning/` | 使用环境公开接口；不直接操作 USD/Articulation/cuRobo 内部对象 |
| 非学习对照 | `mobile_manipulator/baselines/` | 与学习策略使用相同 observation/action、预算和评价 |
| 具体实验配置、说明、复现入口 | `experiments/` | 记录任务和算法组合；用户操作仍由 `launch/` 入口选择实验，COMMAND 不列开发工具 |
| 训练日志、权重、图像、视频 | `generated/experiments/` | ignored 运行产物，独立 run id、配置/源码/资产版本关联 |

初步后端选择当前已安装 **Stable-Baselines3 的原版 PPO**，不从零实现、不修改算法源码、不克隆新库。安装为 SB3 2.9.0，源码位于 `env_isaaclab/lib/python3.10/site-packages/stable_baselines3/`；`ppo/ppo.py` 是 PPO 实现。当前依赖声明要求 `torch>=2.8,<3.0`，已装 2.7.0+cu128 不满足；CPU 导入成功不能证明训练兼容。下一阶段应单独选择经验证的版本组合，保护 Isaac Foundation，不直接升级 PyTorch。本轮只记录，不解决依赖。

本地 IsaacLab 2.1.1 已有 `source/isaaclab_rl/isaaclab_rl/sb3.py:Sb3VecEnvWrapper` 和 `scripts/reinforcement_learning/sb3/train.py`。wrapper 转换 Isaac observation/torch action、合并 terminated/truncated 为 VecEnv done，并处理 reset/extras；项目仍须先提供实际 env 和任务注册，不能直接包装 GUI Demo。离散视点/COMMIT 与 wrapper 的 float action 转换和空间处理是否匹配，应下一阶段做定向契约测试。未执行训练入口、创建模型或分配 CUDA。以后确需改 PPO 内部再决定独立扩展/fork。

固定底盘、结构化观测、离散视点和 COMMIT 仍是初步可选实验设计，不代表放弃底盘臂联合构型。先建立可复现非学习闭环，再训练；B2、cuRobo 集成、复杂随机化、实车部署继续独立排期。


## Foundation 启动恢复与限定范围收尾（2026-12-07 后续记录）

本轮服务器驱动/NVML 已恢复一致。新增独立 `--render-gpu`，保留 `--device` 到 SimulationCfg 的原传递；Kit 参数冲突报错并读回实际配置，Mission 复用入口。未改物理、控制、安全、第三方框架或 RL 架构。

本轮自动证据：19 项启动/配置离线 PASS；独立刚体 GUI GPU、GUI CPU、headless GPU 三模式 PASS；修改后 experiment1_table50 + RGB-D 有界烟测 PASS、退出 0。缩减范围前完成的 empty 控制分项及 Reset 补测保留。首次报告写入缺失、慢关闭 139、Reset harness 取消异常也完整保留，未改写成 PASS。

用户另行确认 empty/基础控制、50 cm 完整场景与 preview、Mission02 物理抓取正常。Foundation 基线 `foundation-pre-rl` 依据启动改动的最小自动验收、用户人工确认与未受影响的历史成果成立，**不代表当前版本重新运行全部历史 Beta/Safety/抓取/多设备回归**。历史 0b3fdcb 的运行待验证状态仍为当时事实。

详情、实际设备/证据/限制与 Git 信息见 [本轮验收](version_log/FOUNDATION_PRE_RL_RUNTIME_VALIDATION.md)；日常排障见 [GPU 启动指南](design/ISAAC_GPU_RUNTIME_GUIDE.md)。下一阶段仍须单独解决 SB3/torch 兼容性，再讨论 task/env 与研究实验；本轮没有开始 PPO、cuRobo 集成或仿真核心拆分。
