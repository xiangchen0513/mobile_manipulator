# 移动机械臂开发历史

## 0. 文档说明

本文件整合截至 **2026-09-26** 的 Isaac 移动机械臂开发记录。它解释过去的实验、失败、设计决定和状态变化；当前结构与操作以 [README](../../README.md) 和 [COMMAND](../../COMMAND.md) 为准，未来计划见 [roadmap](../ISAAC_SIM_DEVELOPMENT_ROADMAP.md)。

组件根称为 **MOBILE_MANIPULATOR_ROOT**，即 `~/isaac/projects/mobile_manipulator`，不是整个课题 workspace root。历史章节中的 `scripts/...` 是当时路径，不应直接当作当前入口。数值和 PASS/FAIL 均属于注明的阶段、配置和测试范围；后来的修复不会抹去早期失败，旧 PASS 也不能自动延续到新配置。

### 来源与合并范围

| 原文档 | 本文承接内容 |
| --- | --- |
| 原 621 行 README | v0.1、alpha 因果链、beta1/2、GUI、共享配置、非零 home、第一次工程卫生重构 |
| BETA1_CONTROL.md | 第 3、5、6 节：位置接口、drive 继承、测试选择/门限、真机候选接口、配置与初始化 |
| BETA2_BASE_CONTROL.md | 第 4、5、6 节：初次 FAIL、正式接触抽象、回归门限、共享 command bounds |
| BETA2_CONTACT_DIAGNOSTIC.md | 第 4 节：ground 身份、有效材质、摩擦 A/B、接触冲量与推断边界 |
| MODEL_GUIDE.md | 第 1、2 节：URDF/USD/PhysX 关系、术语、资产变体、C1/C2 的适用范围 |

上述四份旧阶段文档的长期有效内容合并后不再独立维护。重复命令、环境说明和逐次 smoke 日志压缩为结论及证据索引，原 `generated/` 数据没有整理、删除或改写。

[STM32_BASE_CONTROL_AUDIT.md](STM32_BASE_CONTROL_AUDIT.md) 则保留为独立实车参考：USB CDC、ROS Twist、vx/vy/wz、麦轮逆解、CAN、motor PI、timeout、limit 和软件风险仍服务于后续辨识/adapter。其 [JSON](stm32_base_control_audit.json) 是机器可读证据，不用 Markdown 代替，也不将固件值当作已标定的实车能力。

<a id="v01"></a>
## 1. v0.1 — 初始模型接入

### 1.1 组件化源模型与导入链

2026-09-19，基于 ROS 工程 `mycar_description` 的模型建立独立 Isaac 组件；ROS 原工程未修改。源模型组合自定义底盘、xArm6、G2 与 D435i frames，项目内 Xacro 仍调用 ROS 环境提供的 xArm 描述和 mesh。

主入口组合模型，不另外包含一台 `car.urdf`。xArm macro 使用 `prefix=xarm_`、`dof=6`、`add_gripper=true`、`add_realsense_d435i=true`、`add_d435i_links=true`、STL mesh 和 `create_attach_link=false`。依赖包括 xArm6 的 URDF/transmission/control/gazebo macros、gripper/camera macros、`xarm6_type6_HT_BR2.yaml` 惯性数据及默认运动学 YAML。

流水线为：

```text
组件 Xacro → standard URDF（保留 package://）
           → Isaac-specific URDF（解析 mesh 路径）
           → URDF importer → USD 及依赖层 → Isaac Lab / PhysX
```

`check_urdf.py` 通过 ROS ament 包路径解析 mesh，不改变安装或几何。生成结果包含 35 links、34 joints、24 visuals，40 个 mesh 引用对应 25 个独立文件。`base_footprint` 为根，`base_fix` 高度 0.075564 m；`xarm_world_joint` 是 `base_link → xarm_link_base` 的内部固定安装，不是固定世界的关节。安装 xyz=(0.051,0,0.046436) m、rpy=(0,0,0) 保留。

mesh 的绝对路径提高了本机 importer 可用性，但产生跨机器移植依赖；这不是自包含资产发布方案。Xacro 依赖清单和 URDF validation 保存在 `generated/`，不能仅凭顶层 Xacro 判断全部来源。

### 1.2 v0.1 验证及边界

初次 importer 不合并 fixed joints，不固定底座，关闭 self collision，读取 inertial，不从 visual 自动生成 collision，不把 cylinder 替换为 capsule，distance scale=1，不让 importer 额外创建 physics scene。

得到 35 rigid bodies、34 joints、40 mesh prims；有些几何是 instance proxies，遍历时必须包含它们。USD 依赖 `assets/configuration/` 的 base/physics/sensor 层，不能只搬顶层 `.usd`。

最小 headless 120-step 加载和 GUI 截图证明模型可以进入 Isaac Lab，包围盒约 0.622×0.531×0.717 m。此时只是模型接入成功，没有证明质量、支撑接触、底盘控制或 RL 已完成。后来的倾倒也不能仅凭截图归因于重心或底盘弹性。

D435i 的 frame/geometry 不等于 Camera sensor；G2 mimic 的 importer warning 需要独立审计，不能凭警告文字认定联动丢失。

### 1.3 启动与关闭经验

本机 RTX 2060 6 GB / 16 GB RAM 环境采用 CPU physics、performance 配置及单 GPU 渲染；CPU physics 不会取消 GPU 渲染占用。早期启动失败涉及系统 RAM/OOM、无 swap 和并发进程，不是已经证明的 physics/controller failure。

一次退出挂起定位到 SimulationContext 的 STOP 回调：回调持续 render 等待 PLAY，影响 standalone 关闭。viewer 取消不用的 STOP subscription，正确处理 pause，清理 callbacks/SimulationContext 后关闭；仅改 `app.close(wait_for_replicator=False)` 不足以解决。涉及内部字段的处理在升级时需复核。日志出现 shutdown 或阶段 PASS 不等于进程完整退出，仍需检查末尾日志和退出状态。

编辑器的 extraPaths/stubs 仅服务补全，不负责 runtime 扩展加载。依赖 Isaac/Kit 的 import 必须在 SimulationApp/AppLauncher 初始化之后。

### 1.4 模型概念对照

| 概念 | 本项目含义 |
| --- | --- |
| Stage / Prim | 完整场景 / 场景节点；Prim 不一定是 URDF link |
| Xform / frame | 保存坐标关系，可以没有独立质量 |
| Rigid body | PhysX 实际求解质量、惯量与运动的刚体 |
| Collider | 实际参与接触的形状；看见 visual 不代表 collider 有效 |
| Joint / Articulation | 关节 / 由关节连接的整套动力学结构 |
| Drive | 关节目标跟踪的驱动设置 |
| Schema / API | 功能声明；例如 PhysicsCollisionAPI 声明碰撞能力 |

URDF 没有被抛弃；USD 是导入后的场景表达，PhysX 执行动力学，Isaac Lab 提供加载、状态和测试接口。使用 Isaac Lab 本身不意味着已建立 RL 环境。

<a id="alpha"></a>
## 2. v0.2-alpha — 质量、惯量与 collision

本阶段的关键链条是：**unmerged implicit masses → merge-fixed → mass correct → support still fails → primitive collision diagnosis → explicit PhysicsCollisionAPI → C1/C2 support validation**。

### 2.1 实车测量与假设

2026-09-23，建立实测参数和仿真假设记录。轮半径 0.0753 m、宽 0.042 m、轴距 0.372 m、轮距 0.478 m；轮心 x/y 为 ±0.186/±0.239 m。整车名义总质量 28.5 kg。

前后粗称约 11.15/14.2 kg，合计 25.35 kg，与整车称量不一致，只作为定性参考，不据此反推精确 COM。实测安装高度约 0.0467 m 不替换原模型 0.046436 m；约 0.65 m 的外部长度包含附件，不能直接作为底盘碰撞 box 长度。

### 2.2 v0.2 URDF 质量预算与简化碰撞

原声明质量约 15.66 kg。保留车轮、xArm、gripper、sensor 的既有惯性声明，将未逐件建模附件预算集中到 base_link：质量由 1.63917314837347 增至 14.4821233513759 kg，原 COM (0.00900484767780804,0.000409161698318949,0.0280903129634715) m 保留。

底盘 box 为 0.468×0.416×0.126 m，中心 (-0.001,-0.001,0.0153) m；这是 CAD 外包络简化，会填补原 mesh 间隙。按均匀 box 估算惯量对角约 (0.2280113774,0.2834875646,0.4731792436) kg·m²，非对角为零；它不是实测惯量。

| 质量组 | v0.2 声明质量 kg |
| --- | ---: |
| chassis，含三个 0.01 kg 小 link | 14.512123351376 |
| 四轮 | 0.972317070498 |
| xArm | 12.05164 |
| gripper | 0.751429578126 |
| sensor | 0.21249 |
| 合计 | 28.5 |

主底盘 collision 改 box；四轮 cylinder 绕 x 旋转 π/2，使原 z 轴沿轮轴 y，半径/宽度采用测量值。visual、轮心和既有轮惯性保留；visual 约 0.078 m 宽包含总成，不能代替实测轮宽。轮子仍为 fixed joint，无悬挂或滚子。

link/joint/visual 结构保持，变更检查及质量预算见 `generated/v02_change_validation.json`、`mass_audit_v02.json`。这个节点只证明 URDF 正确，尚未证明 PhysX runtime mass。后续质量前置 gate 规定偏差超过 0.3 kg 就停止静态验收。

### 2.3 unmerged USD 的隐式质量问题

不合并 fixed joints 的 USD 明确声明质量之和约 28.500000073 kg，但 PhysX runtime 为 **38.670946879 kg**，多出 10.170946879 kg（35.687533%）。

11 个未声明 inertial 的 link 变成独立刚体：EEF 推导约 0.170946926 kg，另外 10 个 camera/optical/TCP 等 frame 各有约 1 kg 默认质量；其余 24 个已声明刚体正确。USD 缺失/回退值 0 不等于 runtime 零质量。

因此阻断 C1/C2，不通过削减 base_link 质量来抵消导入副作用。证据保留于 `generated/usd_mass_audit_v02.json`。

### 2.4 merge-fixed experiment

使用同一 v0.2 URDF，仅开启 fixed-joint 合并：35 刚体变为 **13 刚体、12 运动关节**。底盘固定总成一个刚体、机械臂六个、夹爪六个；轮心/TCP/相机等 frame 继续存在，只是不再单独求解质量，场景路径有所改变。

比较 17 个 frame、24 个 visual、22 个 collision；frame 最大位置/姿态差约 1.19775e-8 m / 2.95756e-6°，几何位置差约 1.15981e-8 m，低于 1e-5 m / 1e-3° 容差。验证包含 instance proxies；曾因同名 visual 容器出现误匹配，修的是 validator，不是重新改模型。

runtime mass 回到 **28.500002097338 kg**。root 总成约 18.396932602 kg；link6 约 0.711560011 kg，来自自身 0.17 kg 与 gripper base 0.54156 kg，没有把错误 EEF 隐式质量带入。未逐件建模附件仍是集中预算，不因合并变成准确分布质量。

证据：`generated/merge_fixed_frame_validation_v02.json`、`usd_mass_audit_v02_merged.json`。此时质量正确，但还没有通过支撑测试。

### 2.5 C1/C2 首次失败：不是“质量正确就能站住”

C1/C2 各运行 1500 steps / 12.5 s，CPU、dt=1/120 s，root 初始 z=0.03 m。C1 保留六个 arm drive 及 reset 后目标；C2 仅在 runtime 关闭这六轴 stiffness/damping/maxForce，gripper 不变。

| 首次 merged 测试 | 最大 roll | 最大 pitch | 最低轮底 z | 结论 |
| --- | ---: | ---: | ---: | --- |
| C1 arm hold | 117.775768° | 79.128808° | -0.330725 m | FAIL |
| C2 arm free | 106.161501° | 72.666859° | -0.332842 m | FAIL |

无 NaN/PhysX Error 不能抵消倾覆；末 5 s 速度近零只是倒地静止。step 10 root 已低于 -0.02 m，而 arm 偏差仍仅约 3.47e-9/7.69e-9°。C1 在 step 45 倾覆，joint6 到 step 153 才出现 6.204856° 最大偏差；C2 在 step 17 出现关节变化、step 52 倾覆。这不支持“先由 arm gain 导致下落”的解释。

self collision 当时关闭，几何重叠不能直接视为自碰撞力。导入前后几何一致，也不能证明 solver 已实际创建有效 collider。

### 2.6 primitive collider root cause

主 collision 容器有 CollisionAPI、MeshCollisionAPI、PhysxMeshMergeCollisionAPI（convexHull），但主 Cube 与四轮 Cylinder 叶节点未显式 CollisionAPI。集合包含 17 prim（9 Xform、8 leaves），还包含 IMU box、mid360 mesh、xArm base mesh。

机械臂 mesh 同样可能没有叶节点 CollisionAPI，却能经 mesh merge 工作，所以不能仅凭“叶节点无 API”概括所有几何。必须区分 Mesh 与 primitive，并包含 instance proxies 审计。

1 kg 的独立 Cube/Cylinder 从 z=0.3 m 落下 120 steps 的本机 A/B：

| 配置 | Cube 最终 z | Cylinder 最终 z |
| --- | ---: | ---: |
| 仅 MeshMerge collection | -4.811415 m | -4.811415 m |
| primitive 直接 CollisionAPI | 0.049999960 m | 0.075303882 m |

证据说明本项目、此版本 importer 路径中的 primitive 支撑无效，不推广成所有 PhysX/所有版本的普遍结论。

### 2.7 collisionfix 成为正式后处理

在 merged 模型上增加相对 sublayer override，生成 `mobile_manipulator_v02_collisionfix.usd`，保留原 merged 对照。只对 collision container 去 instance，不改 visual；从 merge collection 排除 **一个主底盘 Cube + 四个 wheel Cylinder**，逐个启用 PhysicsCollisionAPI，避免重复碰撞。

没有把全部 primitive 三角化，没有隐藏支撑，没有改 arm mesh、IMU Cube、质量、关节或安装。后处理依赖冻结 frame/geometry mapping，结构验证和保护文件 hash 通过。

300-step smoke 首次通过：step 4 出现接触（contact offset 不要求几何恰好零间隙），root z≈-0.000262 m，与 0.0753−0.075564=-0.000264 m 相符；轮底约 -0.010 mm，arm 最大偏差约 1.160585°。

当时 Lab contact processing 默认关闭，使接触报告缺失；设置相应 processing override 并启用 ContactReportAPI 后可记录，重放轨迹不变。300 步使用末 1 s 指标，不能替代 1500 步、末 5 s 的完整验收。

### 2.8 C1/C2 最终静态验收

2026-09-23，collisionfix 上重新完成 C1、C2，各 1500 steps：

| 最终测试 | 最大 roll | 最大 pitch | 结果与范围 |
| --- | ---: | ---: | --- |
| C1 | 0.003231° | 0.075676° | PASS：四轮支撑、arm hold、静态稳定 |
| C2 | 0.003284° | 0.625339° | PASS：arm 自由下垂条件下底盘支撑仍稳定 |

C1 六关节最大偏差约 `[0.093333,0.856742,0.442140,0.135352,1.160585,0.026359]°`，均小于 5°，未有 arm-ground 接触。C2 joint5 最大约 106.8543°；EEF 高度从 0.261956 m 降到 0.075107 m，step 20 起有右指接地，随后 arm mesh 接地，但底盘未倾覆。

**C2 的 PASS 是 normal support 验收，不是 arm hold、无接触或所有姿态安全验收。** 最终 root 约 -0.000262 m 符合轮径关系；没有用锁 root 或隐藏支撑制造稳定。

当时仍有 PxShape material 查询 warnings（C1/C2 约 1133/2263 条）及 Kit Documents 目录 Error；它们单独记录，不伪称完全无 warning。无 NaN/Inf、PhysX Error/Fatal 或持续失稳。正式证据：[v02_alpha_acceptance.json](../../generated/v02_alpha_acceptance.json)。

| 保留的 USD | 历史职责 |
| --- | --- |
| `mobile_manipulator.usd` | v0.1 接入结果 |
| `mobile_manipulator_v02.usd` | unmerged 隐式质量对照 |
| `mobile_manipulator_v02_merged.usd` | mass 正确但 primitive 支撑未修的对照 |
| `mobile_manipulator_v02_collisionfix.usd` | 正式仿真入口；叠加修复层，不是复制另一台机器人 |

资产层和 `assets/configuration/` 必须整体保留。alpha 结论限于所测试的平地、驱动状态和模型，不是高速底盘、任意 arm 姿态、抓取或实车动力学认证。

<a id="beta1"></a>
## 3. v0.2-beta1 — xArm position control

### 3.1 选择 absolute joint position 接口

2026-09-24，在 alpha 资产外添加 `MOBILE_MANIPULATOR_CFG` / ArticulationCfg，通过 ImplicitActuatorCfg 连接既有 drive。保持 floating root、13 bodies、12 joints、28.500002097 kg，不重新导入资产或调整 PD。

接口为按名字排序的 `xarm_joint1…6` 六维**绝对**位置 `q_cmd [rad]`，不是增量、归一化、力矩、速度或 Cartesian 控制。用 `find_joints(..., preserve_order=True)` 解析，不能假定数组前六维永远是 arm。

调用顺序是 `set_joint_position_target → write_data_to_sim → sim.step → robot.update(dt)`；第一步只写目标 buffer。dt=1/120 s。未来若使用 `JointPositionActionCfg`，其默认 `use_default_offset=True` 会加 home offset，不能直接误当这里的绝对接口；当时没有引入 ActionTerm/RL。

### 3.2 authored USD drive inheritance

stiffness、damping、effort_limit_sim、velocity_limit_sim 采用 `None`，由 Isaac Lab 继承 USD 已加载值，而不是复制另一份常量。保留 acceleration drive，不把它解释成实车标定 torque PD。

| xArm runtime 项目 | alpha / beta1 审计值 |
| --- | --- |
| stiffness，各轴 | 35809.86328125 |
| damping，各轴 | 57.29578018 |
| maxForce，joint1→6 | 50, 50, 32, 32, 32, 20 N·m |
| velocity limit，各轴 | 约 3.139999866 rad/s，对应 URDF 3.14 |

USD angular target 使用 degree，Lab 状态/目标使用 rad；本机 gain 读回约为 authored `625×180/π`、`1×180/π`。不能把 USD 文本的 625、1 直接填入 Lab 当等价 override，也没有用旧的 `velocity_limit` 字段代替 `velocity_limit_sim`。

零位在关节限位内，但 joint3 正上限仅 0.19198 rad，测试选目标时必须检查余量。安装 xyz/rpy 继续属于模型，控制配置不复制它们。

### 3.3 零位 home 的历史 PASS

每阶段 600 steps / 5 s，依次运行，前一阶段通过才进入下一阶段，阶段间不重置。最初 hold 使用 reset actual q≈0 的 snapshot；这后来被非零 home 揭示为不可靠初始化方式，见第 6 节。

| 阶段 | 相对于当时 q_home≈0 的目标 | 最大稳态平均误差 | 最大超调 | 结果 |
| --- | --- | ---: | ---: | --- |
| hold | q_home | 0.1601° | 不适用 | PASS |
| single_joint | joint1 +0.15 rad | 0.1601° | 1.1524° | PASS |
| reverse | joint1 -0.15 rad | 0.1601° | 1.0936° | PASS |
| multi_joint | +[0.05,-0.10,-0.10,0.05,0.05,-0.05] rad | 0.1928° | 1.7954° | PASS |
| return_home | q_home | 0.1601° | 3.2793° | PASS |

稳态指标为各关节末 1 s 平均绝对误差中的最大值。全程最大最终误差约 0.19286°；回零最大超调在 joint3，动态阶段均在 0.20 s 内进入并保持 ±1°，没有因此调 PD。峰值速度约 3.14875 rad/s，比 nominal 3.14 高约 0.28%；数值求解器速度限位不是每个采样的严格 clip。

hold 偏差与 alpha 一致。初次落地 z 变化约 28.22 mm，动态阶段最大约 2.23 mm；单阶段 xy 位移最大约 2.81 mm，末 1 s 无持续漂移。轮底约 -0.010 mm、root z≈-0.000262 m 符合几何。四轮持续接触，无 arm-ground、倾覆、NaN/Inf、限位违规或 PhysX Error/Fatal；既有 PxShape 查询 warning 和 Kit 目录 Error 保留分类。

**单轴为何选 joint1：** joint2 +0.15 rad 的 pilot 因短时超调导致夹爪-ground 接触，不适合作为纯跟踪基线；证据保存在 `generated/beta1_joint2_pilot/`。joint3 正限位较近，故选 joint1±0.15，组合阶段再覆盖六轴。URDF FK 目标离地筛查不能替代动态碰撞验证。

门限包括 hold<5°，动态末 1 s mean error<0.04 rad、final error<0.05 rad、position range<0.04 rad；settling 要在 ±1° 内保持至阶段结束且至少覆盖末 0.5 s。另有 per-joint alpha behavior gate：`beta_max < 2*alpha_max + 0.5°`。这个零位比较门限是后来 nonzero-home FAIL 的关键，不能只引用宽松的 5° gate。

`--hold-only` 不代表五阶段完整验收。各阶段 JSON/NPZ、runtime/gripper audit、`beta1_source_audit.json` 和 `xarm_control_interface_mapping_v02_beta1.json` 保留指标与源码证据；结果仅覆盖小幅目标，不推广到大范围运动、自碰撞、抓取或负载变化。

### 3.4 G2 和未来实机接口审计

夹爪为一个 `xarm_drive_joint` 加五个 `PhysxMimicJointAPI` followers，fixed tendon 数为零不等于 mimic 丢失。主 drive stiffness≈35809.86、damping=0、maxForce=50；followers 独立 drive gains/force 为零。

六个 URDF limits 为 [0,0.85] rad；主 drive runtime speed≈2 rad/s，followers runtime limit≈5.94e36，未反映其 URDF 2 rad/s。该差异留待 G2 专门阶段，不把六轴暴露为六个独立命令。

当时查阅 xarm_ros2/SDK 得到候选位置路径：`6-D q_cmd → position command interface → UFRobotSystemHardware::write(): position_cmds_ / cmds_float_ → set_servo_angle_j()`。SDK `is_radian=true`，位置分支为 SERVO；`velocity_control_` 选择另一条 `vc_set_joint_velocity()` 分支。ROS manager 150 Hz 是参考配置，不等于本次 120 Hz physics。

未来夹爪一维接口只是候选；通用 `set_gripper_position()` 与 G2 专用毫米接口仍需确认实机型号、开度映射，不表示 0/1 或 0～1 contract 已冻结。此时没有调用真实 SDK 或接 ROS。

审计参考包括本机 Lab 的 Franka/Ridgeback-Franka asset、actuator/articulation/action 实现与 `run_articulation.py`，以及 xarm_ros2 的 controller YAML、hardware/driver/Xacro 和 SDK wrapper；完整位置及版本在上述 source audit/mapping JSON 中。参考仓库只读。

<a id="beta2"></a>
## 4. v0.2-beta2 — Planar Base Control

### 4.1 Controller 设计与写入验证

2026-09-24，建立 chassis-level body-frame `[vx,vy,wz]`，单位 m/s、m/s、rad/s，x 前、y 左、z 上。controller 仅用 yaw 将平面速度变到 world，克隆当前六维 root COM velocity 后覆盖索引 0/1/5，保留 `vz/wx/wy`，不写 root pose、不锁轴、不承担 contact setup。

支持单个三维或每实例三维 command。root COM velocity 与 root link/actor pose 参考点不同，所以 COM 线速度近零不意味着 root 原点严格无 xy 位移。

逐步验证写入和 PhysX pre-step readback 一致，坐标转换误差低于 1e-6；非平面三分量写前/写后差为零，并在落地中确有非零自由响应。早期 `PlanarBaseControllerCfg` 默认 None 表示不限幅，后续共享 bounds 改变了默认配置语义，见第 5 节。

### 4.2 初次 pure yaw FAIL

原始 contact 条件下，±x 实际约 +0.15643/-0.14999 m/s，±y 约 +0.14727/-0.14737 m/s；combined [0.15,0.10,0.25] 约得到 [0.10993,0.06975,0.19541]。早期宽松 ratio gate 为 0.5～1.5，这些仅说明方向/接口基本有效，不是实车效率辨识。

但 pure yaw 目标 ±0.4 rad/s 时，pre-step 正确，post-step 约 -0.00304/+0.00340 rad/s，2 s yaw 只约 +0.0373°/-0.0292°，远非预期 ±45.84°。**第一次 beta2 FAIL**，不能因为写入正确或 combined 会转就判 PASS。

初版 90° 测试是从 yaw≈90° pose 初始化后发 body +x，world Δxy≈(-0.00133,0.32556) m；它验证 frame semantics，但没有验证机器人能自行转到 90°。后来正式测试改为先用 yaw command 转向。

该轮 max pitch≈1.015°、90°项 z 变化≈3.306 mm、arm 最大偏差≈1.17159°；出现 10 次后轮与 ground mesh 的 LOST，但 Plane 接触仍 PERSIST。无 NaN/PhysX Error 不足以通过 yaw gate。yaw 在 solver 后衰减，排除了 root velocity API 写入和 body→world 逻辑作为主要原因。

<a id="contact-diagnostic"></a>
### 4.3 Double-ground diagnosis

运行时 `/World/Ground/geom` 为启用 collision 的 Mesh，`/World/Ground/collisionPlane` 为启用的 Plane，各有静态 actor；统计为 2 static rigids、1 triangle mesh、1 plane。contact report 显示它们同时和轮子产生独立接触/摩擦锚点。

当次 collider/actor handles 分别为 50945、51201；这些是 stage-scoped API handles，不是 C++ 指针，也不能跨进程据数值识别同一 shape。结论来自 prim/schema、actor/shape 统计和接触身份共同核对，不是仅看路径。射线未有效命中，未作为依据。

本机 GroundPlane 先 `addGroundPlane()`，又以 `SingleGeometryPrim(..., collision=True)` 包装 `/geom`，解释了双 ground。禁用 geom collision、保留 visual 和 Plane 后，接触只来自 Plane；禁用 Mesh 仍可能计入已注册 actor/shape 统计，不能用注册数代替活跃物理地面数。

仅去掉重复 ground 仍不能恢复 pure yaw，因此继续做 wheel-only 材质 A/B，而非再次改 controller。

### 4.4 Fixed-cylinder tangential friction diagnosis

运行时 material paths、shape tensors 和 contact material IDs 一致表明原轮地使用 `/physicsScene/defaultMaterial`：static/dynamic=0.5/0.5，restitution=0，combine=average。继承到的 visual material 不等于有效 Physics Material；GroundPlane 创建过另一个材质对象，也不表示接触实际使用它。

| 单 ground 条件 | wheel static/dynamic | ground static/dynamic | wheel combine | effective pair |
| --- | --- | --- | --- | --- |
| 原摩擦 | 0.5/0.5 | 0.5/0.5 | average | 0.5/0.5 |
| 零摩擦 | 0/0 | 不变 | min | 0/0 |
| 低摩擦 | 0.05/0.05 | 不变 | min | 0.05/0.05 |

若 wheel=0 而仍用 average，pair 会是 0.25。PhysX 选择双方优先级较高的 combine，min 高于 average，因此 wheel min 可获得有效零摩擦。有效值是 **runtime 实际绑定 + 合成规则计算**，本机 API 没有单独 pair-mu getter；不是假称直接读到 pair。规则参考 [PxCombineMode](https://nvidia-omniverse.github.io/PhysX/physx/5.1.0/_build/physx/latest/struct_px_combine_mode.html)。

所有组 restitution=0、restitution combine=average；只覆盖四轮 support Cylinder，chassis/arm/gripper/ground 材质不变。CPU dt=1/120 s，先落地 240 steps，再各测 ±0.4 rad/s 两秒，各段独立恢复初始状态。

| 条件 | +yaw 平均 wz | -yaw 平均 wz | 2 s yaw + / - |
| --- | ---: | ---: | --- |
| 原双 ground / 原摩擦 | -0.00307 | +0.00340 | +0.0369° / -0.0292° |
| 单 ground / 原摩擦 | +0.01483 | -0.00790 | +0.2782° / -0.1397° |
| 单 ground / effective 0 | +0.39985 | -0.39985 | +45.7963° / -45.8442° |
| 单 ground / effective 0.05 | +0.35707 | -0.35694 | +40.3276° / -40.3774° |

wz 单位 rad/s。近零抖动的速度符号与极小 yaw displacement 不一定一致，不应当成有效反转。0.05 仍造成约 11% 人工衰减；0 最符合名义接口。

零摩擦下 ±x/±y 均约 ±0.200000 m/s，0.05 下约 ±0.19591～0.19593 m/s。combined 的 body 平均值由原双 ground [0.10992,0.06972,0.19588]、单 ground 原摩擦 [0.11688,0.07568,0.18986]，变为零摩擦 [0.15023,0.09970,0.24991]；低摩擦为 [0.14688,0.09763,0.24554]。

用 `get_full_contact_report()` 读取 normal impulse、friction-anchor impulse；Σ|Jt| 是各锚点模长之和，不是合向量模长，Jz 关于 root 原点：

| 单 ground +yaw | 平均 Jn，N·s/step | 平均 Σ|Jt|，N·s/step | friction Jz，N·m·s/step |
| --- | ---: | ---: | ---: |
| 原摩擦 | 2.32990 | 1.16340 | -0.32449 |
| 零摩擦 | 2.32988 | 0 | 0 |
| 低摩擦 | 2.32988 | 0.11649 | -0.03440 |

`28.5*9.81/120≈2.329875 N·s/step`，说明零切向摩擦没有取消 normal/gravity support。零/低摩擦运动段四轮接触均 100%，root z≈-0.000264 m；运动段 roll/pitch 在约 0.0002° 内，计入落地 pitch 最大约 0.00591°/0.00979°，z 变化约 30.28/30.27 mm。arm 最大偏差约 1.183°/1.192°，无倾覆、NaN/Inf、solver 或 PhysX Error/Fatal。原双 ground 的 PxShape warning 在单 ground 三组未出现，Kit 目录 Error 单独保留。

原摩擦下 combined 的摩擦角冲量约 -0.08872，而 pure yaw 为 -0.32449。平移引起滑移、减弱原地摩擦锁定是 **strong inference**，contact API 未直接报告 static/sliding 模式；μs=μd=0.5，不能解释成“动摩擦系数更小”。wheel-only A/B 已足以确认 fixed-cylinder 切向摩擦是主因，双 ground 是另一个问题。

该诊断只提出候选配置，当时没有修改正式 acceptance 为 PASS。历史脚本 `scripts/diagnose_beta2_contact.py` 比较 original/single ground 与 original/zero/low friction，汇总证据：[contact_diagnostic_summary.json](../../generated/beta2_contact/contact_diagnostic_summary.json)。逐场景 audit、JSON/NPZ、contact/friction anchors 和完整日志保留。

### 4.5 Nominal holonomic abstraction 正式采用

随后将候选整理为 `scene/planar_support.py` 的 `PlanarSupportCfg`、`configure_planar_support()`、`audit_planar_support()`，不放进 controller，也不永久改 collisionfix asset。

spawn robot/ground 后、sim.reset 前配置；reset 后审计实际材料绑定。保留唯一 native Plane，关闭其他 ground collider 的 collision，visual 不删。四轮 collider 根据冻结 frame mapping 定位，不猜 importer 编号。

四轮共享 `/World/Materials/PlanarWheelSupport`，static/dynamic/restitution=0，friction combine=min、restitution combine=average；其他 shape 保留原值。scene 只负责接触抽象，不锁 vz/wx/wy 或改 root pose、mass/inertia。

**fixed-cylinder wheel 负责 normal support、gravity、z/roll/pitch 与几何；PlanarBaseController 负责平面运动。** 零摩擦不是实车摩擦系数，也不是完整 mecanum traction physics。不通过改 revolute joints、重建 rollers、调 controller gain 或保留人为摩擦来模拟实车效率。

未来 x/y response difference、lateral efficiency、deadzone、acceleration、lag、delay、noise、wheel asymmetry、cross coupling 属于 real-base identification 与 command→response model，不应由 fixed-cylinder friction 代替。

### 4.6 正式 full regression PASS

runner 串行启动十个独立 Python/SimulationApp/SimulationContext：zero、±x、±y、±yaw、90° body +x、combined、clamp。CPU dt=1/120 s，每个运动项独立落地、测量、zero stop，没有跨项状态污染。物理命令仍为 ±0.2 m/s、±0.4 rad/s、combined [0.15,0.10,0.25]；clamp 仅 compute，不向物理写入大输入。

正式门限较初次宽松 ratio 更严格：

- 平均三分量误差分别 <[0.005 m/s,0.005 m/s,0.008 rad/s]。
- pure yaw 两秒角误差<0.02 rad，xy drift<0.02 m；±x/y 正交位移<0.01 m、yaw drift<0.02 rad。
- zero/stop 末 1 s xy 位移<0.02 m、yaw 变化<3°；不宣称严格位置保持。
- 四轮测量期间 contact coverage=100%；末 1 s 法向冲量与 mass*g*dt 差<0.05 N·s，最大切向冲量<1e-9 N·s。
- arm hold<5°，并检查姿态、穿地、弹跳及全部 settle/stop/turn 段。缺项、进程失败、保护 hash 变化或物理错误均不允许 PASS。

首次正式结果（2026-09-24，零位 arm home）：

| 测试 | 关键实测 | 结果 |
| --- | --- | --- |
| zero，5 s | 末 1 s xy≈1.658 mm；总 xy≈8.355 mm | PASS |
| ±x、±y，各2 s | 平均关注轴约 ±0.2 m/s | 四项 PASS |
| +yaw，2 s | +0.39985332 rad/s；Δyaw=+0.79929668 rad；xy drift=14.897 mm | PASS |
| -yaw，2 s | -0.39984756 rad/s；Δyaw=-0.80013230 rad；xy drift=13.641 mm | PASS |
| 90° 后 body +x | 转到 89.83362253°，world Δxy=[0.002088,0.396783] m | PASS |
| combined，3 s | body mean=[0.15022980,0.09969762,0.24991165]；Δyaw=0.748976 rad | PASS |
| 当时 configurable clamp | [1,-1,2]→[0.3,-0.3,0.6]，compute-only | PASS |

±yaw pre-step 约 ±0.40000007，与写入误差为零；post-step 范围分别 [0.39973795,0.39996535]、[-0.40000504,-0.39978167]，不再被 solver 压到零。90° 由真实 yaw command 达到，不再用 pose 初始化冒充转动。

实际 ±x 的 world Δxy 分别约 [0.396786,-0.001089]、[-0.403213,-0.000543] m，±y 为 [-0.002941,0.399184]、[-0.003486,-0.400816] m。平均速度精确不等于 root link 位移严格为 command×time；原点与 COM 差异、小量漂移如实保留。

每项确认 geom Mesh collision=false、Plane collision=true，活跃 physical ground=1；contact actor/collider 身份只来自 Plane。shape material tensors 恰有四个 [0,0,0]，其他为 [0.5,0.5,0]，contact material IDs 一致；runtime 有效 pair=0，friction-anchor impulse=0，法向约 2.32988 N·s/step。

计入落地最大 roll≈0.000456056°、pitch≈0.005910472°、z 变化≈30.271888 mm；settle 后 motion/stop 最大 z 变化≈0.000238419 mm。arm 最大偏差 1.182976842°。非平面写前后差严格为零，落地 vz/wx/wy 确有约 0.654 m/s、0.02950/0.26434 rad/s 非零值，证明不是锁轴。

十进程正常退出，逐步 transform、contact 事件重建、全日志及 18 个冻结文件 hash 复核通过；无 NaN/Inf、PhysX Error/Fatal、PhysX warning 或 solver/articulation error。每进程既有 Kit Documents 目录 Error 单独分类。

**正式 beta2 PASS**，具备准备 tag 的验收结论；该轮没有创建 tag。首次 FAIL 被归档，正式数据在 `generated/beta2_formal/`，旧 acceptance 在其中 `previous_acceptance.json`，contact evidence 保留。后续共享配置/非零 home 的 PASS 是另外的重跑结果，不覆盖这些历史数字。

<a id="configuration"></a>
## 5. GUI / Shared Configuration

### 5.1 人工可视化与 keyboard

2026-09-24 增加独立 GUI demo，复用 robot asset、beta1 arm hold、beta2 controller 和 planar support。它用于人工观察及 smoke，不属于 beta2 acceptance，不加入 arm teleop、G2 控制、Camera sensor 或任务。第三人称 viewport 是观察视角，不是 D435i 仿真。

采用 omni.appwindow + carb.input keyboard events，movement 为 key-state：按住运动、release 停止；同按时采用已有优先策略。Kit 的物理 key enum/name 与 Shift modifier 分开解析，不能假定直接得到字符 `J`、`<`、`>`。Shift holonomic 状态随运动按键逻辑保留；focus/pause 清除运动状态，repeat 不重新启动已清除运动。

普通 i/, 前后、j/l yaw，u/o/m/. 组合；Shift 对应横移/斜向平移。k/K/Space stop；R 清空输入/command 并恢复 root、关节 state 和 hold，保留 speed setting；ESC 不拦截 Kit，t/b 不控制 z。

q/z 同调 linear+yaw，w/x 只调 linear，e/c 只调 yaw，按一次分别乘 1.1/0.9；仅 KEY_PRESS 调整，KEY_REPEAT/RELEASE 不累乘，调速本身不产生运动。初始 0.20 m/s、0.40 rad/s，minimum 0.02/0.05；早期独立 GUI maximum 为 0.50/1.00，后来改为共享 bounds 派生。

`--debug-input` 默认关闭，打开后显示原始 key、modifier、归一化及 action。后续 synthetic 输入暴露 `event.input` 可能为 str 而非带 `.name` 的 enum，统一 `_key_name()` 兼容二者，print_input/on_event 共用；未知类型明确 TypeError，不用 `str(enum)` 猜名称。smoke 同时覆盖 enum-like/string、COMMA/PERIOD、Shift、stop/reset 和 discrete speed keys。

GUI 的低帧率单独看待；本机曾约 27 physics/render steps/s，不为 FPS 修改正式 dt/solver。既有 Kit 目录日志与 physics failure 分开。人工确认运动、Shift 与调速可用；后台终端不可见也不能作为按键无效证据。

### 5.2 Base command limits moved to shared config

2026-09-25，以 frozen dataclass `BaseCommandLimits` / `BASE_COMMAND_LIMITS` 统一正式 nominal bounds：vx=1.5 m/s、vy=2.0 m/s、wz=1.5 rad/s。要求有限正数，controller 构造支持显式 cfg 注入，测试可传临时配置。控制算法、非平面保留、dt、contact 和 arm drive 不变。

正式 GUI/regression 显式读取同一配置，per-axis clip，不做 vector norm clamp。旧 `PlanarBaseControllerCfg(max_vx=...)` 留作历史 diagnostic 兼容适配器；省略参数现在读取共享默认，不再意味着无限制。

linear setting max=`max(vx_max,vy_max)=2.0`，yaw max=`wz_max=1.5`。L=2 时 i 请求 2、最终 vx=1.5；Shift+J 最终 vy=2；Shift+U 最终 [1.5,2,0]。启动显示 nominal bounds，日志区分 requested/final，截断提示不每步刷屏；取消独立 GUI max 配置，避免双 source。

软件验证 `[3,-3,3]→[1.5,-2,1.5]`、反向→[-1.5,2,-1.5]；临时 override [.3,.4,.6]、逐轴角点、90° transform 和非平面保留均通过。高值仅通过真实输入事件到 controller.compute 检查，不做高速物理稳定性验收。十项物理 regression 继续采用保守命令，全部 PASS；GUI smoke PASS。

vx/vy 不同是 simulation/policy interface choice，不意味着实车横移强于前进，也不是 STM32 limit 复刻。实车 identified limits 仍 UNKNOWN。未来 normalized policy `u∈[-1,1]^3` 应乘共享 `axis_maxima`，当前对应 [1.5,2.0,1.5]；尚未实现 RL ActionTerm。后续可据辨识调整配置、response model 或 domain randomization。

证据放在 `generated/beta2_shared_limits/`，旧 formal/contact 数据保留，acceptance 新增 command_limits/configuration_source；当轮没有修改 USD/URDF、physics 或 beta1 actuator。

### 5.3 Arm control configuration refactor

同日以 frozen `ArmControlCfg` / `ARM_CONTROL_CFG` 集中 joint names、当时已通过的六维零位 home 和四个 `None` actuator 字段。asset cfg 用它构造初始状态与 xArm actuator，gripper 仍独立组装。安装几何、质量、惯量和机械限位不复制到 control config。

首次迁移使用 `resolve_initial_hold()` 保留 reset 后约 1e-11 rad 的实际 snapshot，并验证接近配置；在零位下，五阶段轨迹 position/velocity/target/root/contact 数组与迁移前逐元素相同，runtime drive 也相同。beta1 五阶段、beta2 十项、GUI init/hold/reset/teleop 全 PASS。这证明当时是 configuration refactor，而非 retuning，却没有覆盖非零初始状态的生命周期漏洞。

证据为 `generated/arm_config_refactor/previous/`、`numerical_equivalence.json` 和 `beta2/`。USD/URDF/mesh、安装、planar support 与 control values 未变；预期变动仅为配置接线、相关测试/demo/报告和文档。

<a id="nonzero-home"></a>
## 6. Nonzero Arm Home Initialization

### 6.1 非零配置暴露初始化漏洞

2026-09-25，用户将 home 改为约 `[-4°,-94°,-2.6°,-0.5°,97.2°,-2.3°]`，精确 rad 由 arm config 唯一维护。关节顺序和 runtime limits 已确认合法，显式写入后的 600 steps / 5 s headless 稳定，没有发现 arm/chassis 或 ground collision。

GUI 快速关闭的真正原因是：配置已进入 ArticulationCfg/default_joint_pos，但本项目 standalone `sim.reset()` 路径没有自动将其写入 PhysX；actual 仍接近零。旧逻辑从 actual snapshot 生成 hold 后检查配置，抛出 `ValueError: Reset joint state differs from configured initial pose`，随后关闭日志遮蔽了 traceback。不是 pose 非法或 PhysX 崩溃。

还有独立问题：float32 tensor 转 Python list 后，与 Python float 常量严格 equality 可能失败，零位恰好掩盖了量化问题。

### 6.2 显式 state application

统一 helper `apply_configured_arm_initial_state()` 放在 `control/arm_state.py`，只处理六个 arm joints、支持 env_ids：按名称 resolve → 从配置构造 q_init/qd=0 → `write_joint_state_to_sim` → 同步并直接 PhysX readback → 验证 → 将同一配置 q_init 作为 position target 并 flush。

完整 standalone 顺序为：`sim.reset → 恢复需要的 root/非arm state → apply helper → physics stepping`。ArticulationCfg.init_state 仍声明同一个默认值；actual 只用于反馈验证，不反向定义 home。

beta1、beta2、GUI init/R reset 共用 helper；R 是直接恢复 simulation state，不是仅写 target 等待机械臂慢慢返回。beta1 五阶段目标保持 `q_home + delta`，return-home 指同一非零 q_home；beta2 开始测量前机械臂已经在配置 home，不从零位运动过去。

采用 `torch.allclose`，atol=1e-6 rad、rtol=1e-6；速度零值亦验证。错误输出 configured/actual/error/tolerance，足以区分 float32 round-trip 与约 1.64 rad 的真实初始化差。GUI 在 app.close 前输出完整 traceback，不吞异常。

### 6.3 初始化 smoke 与当前 beta1 FAIL

正式 helper 600-step smoke：初始最大误差 **2.4278784e-8 rad**，qd=0；运行中 joint3 最大偏差≈2.92728°，最终最大误差≈0.10114°。roll/pitch 最大≈0.000119°/0.031835°；root z 从 0.029319 m 落到约 -0.000264 m，gripper 最低约 0.247077 m，仅四轮与 Plane 接触。

初始、首步、最终 arm/chassis 凸包筛查无重叠；self collision 保持关闭，这不是完整自碰撞认证。无 NaN/Inf 或 PhysX Error/Fatal。没有改角度、actuator、collision 或 physics 来获得该结论。

**新的 beta1 五阶段运行在 initial hold 停止，pass_test=false。** joint3 最大偏差 **2.9064376°**，超过历史 alpha 零位 gate：`2*0.44214029°+0.5°=1.38428058°`。该 joint 稳态 mean error≈0.06743°，全关节最大≈0.10181°；通用 hold<5°、tracking 和物理 flags 通过，但 alpha_behavior_gate 失败。

single_joint、reverse、multi_joint、return_home 均 **NOT_RUN**，动态 overshoot 未测。初始化已正确不等于新姿态控制验收通过；是否为新 home 建立适用 baseline 是后续独立决定，没有放宽门限或调 actuator。

### 6.4 beta2 与 GUI 的独立结论

同一非零 home 下 beta2 十项独立 regression 全 PASS，arm 最大偏差 2.927282° 仍在 beta2 自己的 5° gate 内。±x/y 约 ±0.2 m/s，±yaw 约 +0.399873/-0.399877 rad/s；body-frame、combined、clamp 和 normal support 均通过，bounds 仍为 1.5/2.0/1.5。

真实 GUI 自动 smoke 通过：直接应用非零 home，R 读回初始误差仍为 2.4278784e-8 rad、qd=0、target 相同；teleop/Shift/调速/stop/90°语义正常。该次 2936 steps、345 输入事件，正常退出，无 PhysX Error/Fatal 或 PhysX warning，4 条既有 Kit 目录 Error 单列。

旧结果在 `generated/arm_initialization_fix/previous/`，新 beta2 和初始化 smoke 位于同级 `beta2/`、`initialization_smoke/`。两份 acceptance 记录 arm_initial_joint_pos_rad 与配置来源：**beta1=false、beta2=true**。beta2 PASS 不覆盖 beta1 FAIL，更不能沿用零位 beta1 的旧 PASS。

<a id="engineering-hygiene"></a>
## 7. First Engineering Hygiene Refactor

2026-09-26，按职责拆除混杂的 `scripts/`：稳定用户 GUI 入口到 `launch/mobile_manipulator_gui.py`；模型、诊断、分析分别进入 `tools/` 三个子目录；standalone validation/regression 到 `tests/`，metrics 到 `tests/support/`；keyboard 到 package `teleop/keyboard.py`。

`load_mobile_manipulator.py` 保留为 model tool；没有把底层 viewer 宣称成当前受控 GUI。根 assets 是 USD，package assets 是 Isaac asset assembly，继续分开；generated 没有清理或重新分类。

建立纯 Python `project_paths.py` 与 **MOBILE_MANIPULATOR_ROOT**，统一组件路径；入口 bootstrap 不依赖 cwd/VS Code extraPaths。轻量 package init 与延迟 import 保持 AppLauncher 先于 Kit-dependent imports，不顺便改 packaging、pytest、CPU/GPU 支持或未来任务架构。

四个 checkpoint 的结果：

1. teleop 迁移后 GUI keyboard smoke PASS，enum/string 与原映射保留。
2. model tools 的 AST、bash syntax、help/import 检查 PASS；未重建或覆盖模型。
3. beta1 仍在 hold joint3 以 2.9064376° 对 1.3842806° FAIL，后四项 NOT_RUN，joint metrics 与迁移前相同；beta2 十项 PASS，主要运动/姿态/arm 指标相同。
4. 最终 launch GUI 首次因窗口被关闭中断，随后重跑完成 2936 physics steps、348 输入事件；nonzero home、R、keyboard、Shift、speed、stop、90° body semantics 全通过，正常退出，无新增 traceback/PhysX Error/Fatal，既有 4 条 Kit 目录 Error 单列。

24 份可比较 Python 的 AST 在排除 import/path bootstrap 变动后等价，29 个保护文件 hash 保持一致。asset cfg 只改用共享根定位相同 USD；controller、control values、physics、threshold、USD/URDF 和 description 不变。

beta2 新运行与默认输出为 `generated/engineering_hygiene/beta2/`，避免误复用旧路径的 hash baseline。generated 只由必要回归新增/刷新报告，没有搬迁或清理。活跃命令改到新路径，历史 `scripts/...` 保留为历史。该轮没有 commit/tag，也未开始 beta3。

<a id="historical-endpoint"></a>
## 8. 当前历史终点

截至本次文档重构前，状态如下；以后真正的当前状态以 README 及对应配置的验收数据为准。

| 领域 | 时间线终点 |
| --- | --- |
| 模型、质量、collision、normal support | alpha 对应条件下 validated / stable |
| planar base beta2 | PASS，当前十项独立回归通过 |
| xArm position interface | 已实现，配置/显式初始化统一 |
| nonzero-home beta1 | initial hold joint3 历史比较 gate FAIL，后四阶段 NOT_RUN |
| GUI teleop | working，人工与自动 smoke 已验证 |
| G2 beta3 / Camera sensor | 未开始正式控制/传感器阶段 |
| Task / RL | 未开始 |
| Sim2Real interface | 尚未冻结；实车响应待辨识 |

当前结果入口：[beta1 acceptance](../../generated/beta1_acceptance.json)、[beta2 acceptance](../../generated/beta2_acceptance.json)、[GUI smoke](../../generated/gui_demo_smoke.json)。这些文件可能随未来配置重新生成；本文各阶段保留的日期、旧结果目录和配置前提用于区分历史结论。

本次文档重构没有运行新实验、刷新 acceptance 或改变机器人。README 承担 current truth，COMMAND 承担 current operations，roadmap 承担 future plan，本文件承担 past development，STM32 audit 保留 real-platform technical reference 职责。


## 9. Beta1 nonzero-home hold diagnostic（2026-09-27）

为解释新 home 超过旧 alpha behavior gate，本轮核对本地 Isaac Lab、xarm_ros2、SDK，并进行独立 hold 对照。原 beta1 的 joint3 2.9064° 峰值在第14步/0.1167 s，轨迹精确复现；落地后重施同一姿态的峰值仅0.1053°。结论为落地激励与构型相关的衰减瞬态，加上 zero-home 历史比较 gate 的适用范围变化；未直接证明真实 effort saturation。稳态 reported qd 与 position 差分的差异保留为待核对边界。上层六维 absolute joint position/rad 契约与官方实机位置接口相容，当前没有自写 PID 的依据。

正式 control/config/asset/physics 参数、threshold 和 acceptance 均未改；只有独立 gravity-off 对照临时关闭重力。beta1 仍FAIL、beta2仍PASS。完整证据及后续 acceptance 建议见 [BETA1_NONZERO_HOME_DIAGNOSTIC.md](BETA1_NONZERO_HOME_DIAGNOSTIC.md)。

## 10. Joint velocity semantics audit（2026-09-27）

为解释稳态位置几乎不动但joint3 reported qd约−0.13 rad/s，独立记录Lab/PhysX三时点读数和sleep状态。确认原loop已正确update，Lab与PhysX一致且全程awake；根因为当前TGS外力按整帧施加、drive按子步求解的数值稳态速度偏差，帧末速度不等于整帧位置差分。正确读取仍是write → step → update → observation；无需修改正式loop，但不能仅凭正确时序把raw solver velocity冻结为Sim/Real实际关节速度契约。未修改正式控制、physics或验收。详见 [JOINT_VELOCITY_DIAGNOSTIC.md](JOINT_VELOCITY_DIAGNOSTIC.md)。

## 11. Beta1 acceptance redesign（2026-09-27；2026-09-28核对收尾）

旧zero-home alpha gate降为历史参考，改为初始化、安全startup、position-based settling、settled hold及原dynamic stages分层验收。三次current-home hold轨迹完全一致，据此冻结带明确工程余量的同构型回归范围；raw PhysX qd不作为静止gate。正式五阶段全部PASS，2.9064° startup peak仍完整保留；return-home的joint3 7.5214° overshoot作为已观察限制保留。actuator/model/controller/physics未改。

beta2十项PASS；GUI首次末段命令清零导致smoke失败，原样加输入日志复测完整PASS，两次记录均保留。没有调参、扩大门限或开始beta3。设计依据、完整结果和范围限制见 [BETA1_ACCEPTANCE_REDESIGN.md](BETA1_ACCEPTANCE_REDESIGN.md)。

## 12. Arbitrary arm target validation tool（2026-09-28）

新增 `tools/diagnostics/check_arm_target_pose.py`，接受六轴绝对角度，复用正式初始化、planar support 和 beta1 position-based settling；输出独立轨迹及分析，不更新验收。默认 linear 使用限速五次平滑插值，step 仅作瞬态对照。home 附近小目标 linear、多关节中等目标 linear/step 均 PASS；同一中等目标的最大采样跟踪误差为 0.119°/4.980°，最大 overshoot 为 0.105°/0.734°，命令完成后的 settling confirmation 为 0.500/0.867 s。linear 另需 5.633 s 下发目标，不能将此对照解释为总耗时更短。

这是当前启用碰撞条件下的平台到达验证，不是碰撞感知规划；self-collision 仍关闭。未修改 home、actuator、控制器、physics、模型或正式验收门限。用法见 [COMMAND.md](../../COMMAND.md)，原始记录位于 `generated/arm_target_pose/`。

## 13. Unified runtime debug command channel（2026-09-28）

GUI 新增 localhost TCP + newline JSON 命令通道，只接受 `arm_target`、`arm_home`、`reset`。网络线程使用主线程提供的 runtime limits 纯 Python 副本校验并入队，不访问 Isaac；GUI 主线程拥有全部 PhysX 操作和唯一逐帧 arm target writer。通用限速插值从独立工具抽入 `control/arm_target.py`，新目标从上一条 command 连续起步，latest-command-wins；`arm_home` 不重置底盘，键盘 R 和 socket reset 共用原 reset handler，清除轨迹与旧队列。

同一 GUI robot 的小/中目标、supersede、home、非法目标拒绝、两种 reset、reset 优先级及 base keyboard 共存验证通过；原 GUI smoke PASS。独立小/中目标 linear 回归均 PASS，实际关节轨迹与抽取前逐元素一致。线程停止和端口重绑验证通过。该通道是本地开发/操作入口，不是正式控制总线；未来 gripper 可扩展同一 transport，本轮未实现。home、actuator、physics、模型和 beta1/beta2 acceptance 均未修改。记录见 `generated/runtime_command_validation/`，当前命令见 [COMMAND.md](../../COMMAND.md)。

## 14. Beta3 G2 audit blocked; operator UX refinement（2026-09-28）

G2 driver-only 审计发现：五个 PhysX mimic 均存在，但实际 linkage 持续偏离 URDF 1:1 关系。10 秒 close hold 后左右 finger frame 相差约 26.54°，与人工观察的倾斜一致；延长 settling 不会消失。Beta3 保持 `pass_test=false / BLOCKED_MODEL_AUDIT`，未冻结 gripper contract、未接入 runtime，也未调 drive 或手工覆盖 followers。另确认 SDK 有 G2 专用 0–84 mm 连续接口，不能把 legacy pulse 当毫米。完整结构、接口和失败证据见 [BETA3_GRIPPER_CONTROL.md](BETA3_GRIPPER_CONTROL.md)。

独立完成 operator arm 默认速度 2→30°/s、TTY 模块颜色（ARM 蓝、GRIPPER 绿、BASE 黄）；不影响 beta1 固定轨迹。Arm live small/medium/home/supersede、独立 medium target 和现有 GUI smoke 均 PASS。正式 actuator、physics、资产及 beta1/beta2 acceptance 不变；三子系统接口里程碑尚未完成。

## 15. Beta3c — PhysX mimic 约束根因确认（2026-09-29）

在确认当前正式夹爪为官方 G1 geometry、无独立 follower drive 后，核对本地 PhysX 公式 `q_follower + gearing×q_reference + offset=0`，确认 URDF multiplier=+1→PhysX gearing=−1 转换正确。独立内存参数扫描复现 baseline，并显示 naturalFrequency 增大使稳态 mimic 残差系统性下降，damping 主要改善瞬态；匹配 gravity-off 对照使残差接近零。分类为 `COMPLIANT_MIMIC_CONFIRMED`，诊断状态 `MIMIC_ROOT_CAUSE_IDENTIFIED`。

未选择或保存正式参数，未改模型、控制器、physics 或验收。Beta3 正式 stages 仍 NOT_RUN；独立 G2 DAE 的 `G2_GEOMETRY_SANITY_FAIL` 仍阻止正式 G2 替换。下一步建议正式 mimic 参数选择及可复现 postprocess/回归，详见 [Beta3c 专项结果](BETA3_GRIPPER_CONTROL.md#12-beta3c--physx-mimic-约束特性诊断)。


## 16. Gripper control finalized（2026-09-29）

接受官方G1 geometry作为真实G2的functional/kinematic surrogate，将精确G2 mesh调查明确延期，移出free-space control blocker。唯一补测400/1.0通过后，通过原USD postprocess正式固定五个mimic的engineering参数；mass/collision/arm/base参数不变。冻结连续gripper action `g∈[0,1]`（0 closed、1 open），测量确定 `q_driver=0.85×(1−g)`，启动/reset为open，只command driver。

现有localhost transport新增gripper_target，arm/gripper各自latest-wins；Keyboard R/socket共用整机reset并清旧命令。Beta3十八阶段、Beta1五阶段、Beta2十项及GUI runtime smoke全部PASS。Beta1只登记新asset hash，旧历史基线和数值门限未改；GUI首次yaw输入清零失败记录保留，原样复测完整通过。基础执行接口阶段完成，后续进入Sim2Real interface或camera/task scene，不继续夹爪底层优化。详见 [Beta3 Finalization](BETA3_GRIPPER_CONTROL.md#13-beta3-finalization--g1-功能替代模型与正式位置控制)。

## 17. Minimum Sim2Real action/state contract frozen（2026-09-29）

在根目录冻结 [SIM2REAL_INTERFACE.md](../design/SIM2REAL_INTERFACE.md)：Base body-frame SI velocity、Arm absolute六轴rad、Gripper连续g∈[0,1]及Arm q state；camera/reset仅冻结最小语义边界。区分common语义与backend，明确实机方向/映射/标定待验证、joint velocity与policy频率等尚未冻结。未新增adapter或修改控制/资产/验收；下一阶段为Isaac Camera + tabletop task scene。

## 18. Scene infrastructure established（2026-09-29）

建立Robot / Scene / Task边界，以配置和单一builder支持默认empty及deterministic tabletop40：40 cm静态桌、开放桌下空间、一个dynamic target cuboid。复用原ground/planar support与robot spawn，统一reset增加target恢复。Tabletop物理/控制/reset检查、重启及默认empty完整GUI smoke通过；Foundation控制、模型和Beta门限不变。详见 [SCENE_INFRASTRUCTURE.md](../design/SCENE_INFRASTRUCTURE.md)。下一阶段为C1 wrist camera，本轮未创建sensor、grasp、occluder、metrics或RL。

## 19. Wrist RGB-D camera simulation established（2026-09-29）

C1复用既有RealSense color optical frame（模型名称不代表实物型号确认），在runtime创建单个RGB/metric Z-depth Camera；明确K、optical convention、固定mount与动态world/base pose。Tabletop40多帧、arm/base随动、Keyboard/socket reset、empty输出及开相机后的C0控制回归全部通过；独立PhysX安装校验按同一camera采样时刻比较。正式机器人资产、physics和Foundation控制未变，未注入实机标定。详见 [CAMERA_INFRASTRUCTURE.md](../design/CAMERA_INFRASTRUCTURE.md)；下一阶段C2 Ground-Truth Grasp，本轮到此停止。

## 20. C2 Ground-Truth Grasp（2026-09-30）

建立编号 tutorial mission 与共享抓取逻辑，使用运行时已稳定的 dynamic 5 cm cube pose、Isaac Lab DLS IK、现有 arm trajectory/gripper action 和真实双侧 PhysX contact。按指尖 mesh bounds 将抓取高度调整为名义 3 cm 侧面 engagement / 2 cm 桌面净空；闭合后实测约 3.5 cm finger/cube 竖向重叠，指尖最低点仍高于桌面约 1.5 cm。不改 robot geometry、collision shape 或 physics。单次 GUI mission 及自动 reset/repeat 3/3 PASS；cube 底面稳定在约 0.5093 m（桌面 0.40 m），0.5 s hold 相对夹爪漂移约 1.66 mm。自动程序正常关闭 Isaac。报告位于 `generated/evidence/ground_truth_grasp/20260930_012306_757699/`；本阶段仅证明 deterministic ground-truth free-space-to-contact lift，不代表视觉抓取或实机性能。下一阶段 C3 Occlusion Scene。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](V1_0_RELEASE.md)。

## 21. v1.0 Release Audit（2026-10-03）

整理为 Mobile Manipulator Simulation Infrastructure v1.0：保守保留正式 Mission、diagnostics 与全部资产；历史 generated 逐项分类、仓库外归档及 SHA-256 验证后再 prune。正式 GUI/FK/遮挡几何参考转为 description/runtime 的只读 source，FK/Jacobian 等价验证通过。CPU 四场景、实体键盘、Arm contact、Camera、Mission01/02/03，以及 headless/no-Camera CUDA 控制/contact 回归通过。C3.10 的 3.91mm>3mm 历史 FAIL 原样保留；C3.10.1 解释为 total/tangent metric mismatch，normal-motion numeric threshold 未冻结。Laptop 日常推荐 CPU physics，CUDA 轻量诊断可用，GUI+Camera 高负载问题仍未解决。归档 hash、正式结果和限制见 [V1_0_RELEASE.md](V1_0_RELEASE.md)。尚未执行 release commit 或 v1.0.0 tag。
