# Beta3 夹爪控制 — G1 functional surrogate for G2

2026-09-28。基线：`ee3864d feat: finalize arm runtime control and validation`，开始时工作区干净。

**当前状态（2026-09-29 Finalization）：Beta3 PASS，FOUNDATION CONTROL STAGE COMPLETE。** 正式采用 G1 geometry 作为 G2 functional surrogate，mimic=400/1，连续 g∈[0,1]，runtime 与 reset 已接入，Beta1/Beta2/Beta3 和 GUI 回归通过。G2 geometry investigation 已明确 DEFERRED，不再阻塞 free-space control。第1–12节保留此前审计/诊断时间线，当时的 BLOCKED/NOT_RUN 不是最终状态；最终结果见第13节。

## 1. 实际模型结构

正式资产仍为 `assets/mobile_manipulator_v02_collisionfix.usd`，整台机器人属于一个浮动基座 Articulation。源文件 `description/car_with_xarm.urdf.xacro` 调用 `xarm_device` 时设置了 `add_gripper=true`、`mesh_suffix=stl`，未显式覆盖 `gripper_version`。引用的宏默认采用 G1；只有使用 DAE 时才会选择 G2 的视觉模型后缀。因此，当前资产使用的是共用的旧版 xArm 夹爪运动学/STL 模型；项目中的“G2”名称不能证明其视觉尺寸为 G2 专用尺寸，也不能证明夹口宽度已经标定。

本地源文件：`/home/xiangchen/ws_ros2/CarNavSim/src/robot/xarm_description/urdf/gripper/xarm_gripper.urdf.xacro`，展开结果为 `generated/mobile_manipulator_v02.urdf`。

| 运行时 DOF 索引 | 关节 | URDF 轴向 | URDF mimic（联动）关系 |
| --- | --- | --- | --- |
| 6 | xarm_drive_joint | +X | 主驱动关节 |
| 7 | xarm_left_inner_knuckle_joint | +X | 主驱动关节 × 1 + 0 |
| 8 | xarm_right_inner_knuckle_joint | −X | 主驱动关节 × 1 + 0 |
| 9 | xarm_right_outer_knuckle_joint | −X | 主驱动关节 × 1 + 0 |
| 10 | xarm_left_finger_joint | −X | 主驱动关节 × 1 + 0 |
| 11 | xarm_right_finger_joint | +X | 主驱动关节 × 1 + 0 |

机械臂 DOF 0–5 对应 xarm_joint1…6。上表采用运行时顺序，并非资产配置中夹爪名称列表的顺序；审计通过名称显式解析索引。URDF 固定关节 `xarm_gripper_fix` 和 `xarm_joint_tcp` 已在合并过程中消除。运行时没有独立的夹爪固定关节 DOF，也没有第二个 Articulation。夹爪基座已合并到 link6 刚体中。

## 2. 运行时关节与驱动审计

URDF 中六个夹爪关节的限位均为 [0, 0.85] rad，effort 为 50，速度上限为 2 rad/s。导入后的从动关节运行时属性有所不同：

| 属性 | 主驱动关节 | 五个从动关节 |
| --- | --- | --- |
| 运行时限位，rad | [0, 0.849999964] | [−0.170000002, 1.019999981] |
| USD 中定义的位置驱动 | acceleration（加速度型） | 无独立驱动 |
| USD 角驱动刚度 / 阻尼 | 625 / 0 | 未定义 |
| 运行时刚度 / 阻尼 | 35809.863281 / 0 | 0 / 0 |
| 运行时 maxForce | 50 | 0 |
| 运行时速度上限，rad/s | 1.999999881 | 约 5.939e36，占位值 |

USD 角驱动值和运行时弧度制值分别报告，未将任何调参或换算结果写回。从动关节 maxForce=0 表示没有独立驱动，不代表不存在 mimic 约束力。极大的从动关节速度上限不具有实际操作速度意义。所有驱动设置仍通过现有 `gripper_preserve` ImplicitActuatorCfg 继承 USD。

五个从动关节均具有 `PhysxMimicJointAPI:rotX`，引用 `xarm_drive_joint`，gearing 为 −1、offset 为 0、naturalFrequency 为 25、dampingRatio 约为 0.005。本地 PhysX schema 定义的关系为 `q_follower + gearing*q_reference + offset = 0`，因此 −1 正是 URDF 中 +1 mimic 关系所需的符号。mimic **并未在导入时丢失**。本地 `omni.physx.tests/.../PhysxMimicJointAPI.py` 也包含使用这些固有频率/阻尼比属性的柔顺性测试。这些属性说明它并非简单的理想运动学等式；但若要将全部观测误差归因于某一个参数，仍需后续受控实验。

夹爪初始实际位置与零位的偏差不超过 3.3e−9 rad，初始速度与零的偏差不超过 1.1e−7 rad/s。这不支持“初始状态未施加”的判断。

完整运行时名称、索引、状态、限位、USD schema/关系及驱动信息见：`generated/beta3/model_long_audit.json`。

## 3. 官方 xarm_ros2 接口

只读本地参考：`~/isaac/reference/xarm_ros2`，版本 `62936f7`。

- `xarm_controller/config/xarm_gripper_controllers.yaml`：**fake-control（模拟控制）** JointTrajectoryController 管理一个 `drive_joint`，使用位置命令及位置/速度状态。标准关节轨迹中的位置以弧度描述该旋转模型关节，并非六路独立夹爪命令。
- `xarm_api/src/xarm_driver.cpp`：真机 action 端点为 `<prefix>xarm_gripper/gripper_action`，消息类型为 `control_msgs/action/GripperCommand`。`_xarm_gripper_pos_convert()` 使用 `abs(max_pos - q*1000)` 在旧版模型位置和 SDK 原始位置之间转换，默认 `max_pos=850`。在预期范围内，模型 q=0 对应原始值 850/打开，q=0.85 对应原始值 0/闭合。不能将这一模型坐标解释为以米计的实测夹口开度。
- `_pub_xarm_gripper_joint_states()` 将一次硬件读数转换后发布给六个命名关节。这些是模型推导的 mimic 状态，不是六个独立编码器的读数。
- `xarm_msgs/srv/GripperMove.srv` / `xarm_api/src/xarm_driver_service.cpp`：服务中的 position、wait、timeout 被传给 SDK。本地旧版 action 桥接并不能证明存在 G2 专用的毫米标定。
- 源 Xacro 定义了五个 mimic 关节；Gazebo 使用自己的 mimic 插件路径，与 Isaac 运行时机制不同。

## 4. 官方 Python SDK 接口

只读本地参考：`~/isaac/reference/xArm-Python-SDK`，版本 `d911319`。

`xarm/wrapper/xarm_api.py` 和 `xarm/x3/gripper.py` 区分以下接口：

- `get_gripper_position()` 返回 **pulse（脉冲值）**。`set_gripper_position(pos, wait=False, speed=None, auto_enable=False, timeout=None)` 接收连续的原始位置值。其旧版速度文档标注单位为 r/min；该设置函数本身没有声明通用的 0–850 范围。前述 850 是本地 ROS 桥接的默认值，不是毫米。
- `set_gripper_g2_position(pos, speed=100, force=50, wait=False, timeout=None)` 明确声明位置范围为 **0–84 mm**、速度范围为 15–225 mm/s、力设置范围为 1–100。`get_gripper_g2_position()` 返回毫米值（当前实现进行了整数化）。
- G2 实现先对毫米位置限幅，再通过 `int((degrees(asin((pos-16)/110))+8.33)*18.28)` 转换为原始位置。逆变换为 `sin(radians(pulse/18.28-8.33))*110+16`。该映射在文档规定范围内单调：位置值越大，夹爪越张开。

因此，真机 API 支持连续位置，而非仅二值开合。本轮未连接真实硬件，也未实现真机后端。force、speed、wait 参数不作为拟议的策略动作维度。

## 5. 通用契约候选与仿真映射

候选仍为 `g ∈ [0,1]`，0 表示闭合、1 表示打开。理想模型主驱动关节的候选映射为 `q_driver = 0.85*(1-g)` rad。这只是模型开度坐标，并非已验证的线性夹口宽度映射。未来 G2 毫米接口后端可将归一化开度映射到其文档规定的开口范围，但本轮未实现适配器或标定。

**尚未冻结契约：** 仿真中的实际夹指未实现所需的联动关系。此时创建 `gripper_control_cfg.py` 或宣称归一化接口可用，会掩盖这一失败。本轮未选择新的夹爪默认启动/复位状态；现有资产的零位默认值保持不变。

## 6. 自由空间单驱动实验与夹指倾斜

正式场景、机械臂 home、平面支撑、CPU dt=1/120、重力、质量、几何和 USD 已有驱动均保持不变。场景中没有被抓物，自碰撞仍关闭。只有主驱动关节接收新目标；没有通过额外设置从动关节目标或状态来绕过问题。现有 GUI 主循环仍只写入机械臂关节子集。下表每个阶段保持 10 秒，保存全部六关节位置和原始求解器速度。分析采用 q 及其有限差分，不使用原始 qd 作为静止判据。

| 主驱动目标，rad | 主驱动实际位置 | 左夹指 | 右外连杆 | 右夹指 | 左 / 右夹指坐标系倾角 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.008952 | 0.167264 | 0.285078 | 0.450993 | −9.071° / +9.506° |
| 0.425 | 0.430780 | 0.625187 | 0.562070 | 0.863080 | −11.139° / +17.247° |
| 0.849999964 | 0.847282 | 1.020000 | 0.729551 | 1.020000 | −9.896° / +16.641° |
| 再次设为 0 | 0.008952 | 0.167267 | 0.285087 | 0.450998 | −9.071° / +9.506° |

闭合探测中，只有两个 finger 关节达到约 1.02 rad。具体数据以原始 JSON 为准。

倾角由实际关节位置及 URDF 中方向相反的 X 轴推导：左侧=`q_drive−q_left_finger`，右侧=`q_right_finger−q_right_outer`。它们表示夹指坐标系相对于夹爪坐标系的旋转，不是实测网格夹口宽度。闭合时，两侧朝向相差 **26.538°**，与用户观察到的非平行闭合现象一致。

从动关节与主驱动关节的最大关系残差，在打开时约为 0.442 rad、中间位置约为 0.432 rad、闭合时约为 0.173 rad。最后一秒的位置变化范围仅约 1e−5 rad 或更小；延长保持时间并未恢复 mimic 等式。返回零目标时重复出现相同的错误形状（端点最大差异约 1.5e−5 rad）。可重复并不意味着错误的联动关系可以被接受。

证据：`generated/beta3/driver_only_long_audit.npz`、`model_long_audit.log`、`mimic_linkage_response.png`，以及 `generated/beta3_acceptance.json`。最初的 3 秒探测保留在 `model_audit.log` 中；较长实验的 JSON/NPZ 最初写入通用审计文件名，随后复制为明确的 long-audit 文件名。两个日志均正常结束；窗口关闭前数据已经保存。

## 7. 验收与运行时集成状态

`generated/beta3_acceptance.json`：`pass_test=false`、`status=BLOCKED_MODEL_AUDIT`，mimic/联动检查 FAIL。由于模型前置条件失败，固定的打开/中间/闭合/重复/保持/复位验收阶段均为 NOT_RUN；未通过拟合容差使当前偏差通过。`tests/summarize_beta3.py` 输出阻塞结果并以非零退出码结束。

尚未新增 `gripper_target`、夹爪客户端、正式夹爪状态/配置，也没有增加六关节分别控制的绕行方案。现有机械臂/底盘控制职责及统一复位逻辑保持不变。由于 G2 集成尚未实现，本轮没有为此重跑完整 beta1/beta2；现有 PASS 验收及固定测试源码保持不变。不能将此描述为已完成 Beta3 回归。

## 8. 独立的机械臂操作体验改进

`control/arm_target.py` 中的 `DEFAULT_ARM_TARGET_SPEED_RAD_S` 现为 30°/s，供操作客户端、arm_home 和独立任意目标工具使用。Beta1 固定阶段不导入该默认值。重新读取的运行时机械臂速度上限约为 3.14 rad/s，明显高于 0.523599 rad/s 的操作命令速度上限。

实时小目标/中等目标/回 home/中途替换目标测试均 PASS；按 dt 增量检查了命令连续性。小目标和中等目标过渡用时 0.5 s（最短时长），保持后的最差关节误差约为 0.105°。独立中等目标测试 PASS：采样到的最大跟踪误差为 0.203°、超调为 0.106°，命令完成后 0.5 s 确认稳定。未调整执行器参数。

现有 GUI smoke 也 PASS（键盘、Shift、调速、停止、R、90° 机体坐标系及正常退出）。这些测试覆盖操作体验改动，不代表尚未实现的 G2 运行时接口已验证。日志中存在已知的非阻塞 Kit 目录/渲染警告；PhysX Error/Fatal 仍单独检查。

`teleop/module_log.py` 仅在 TTY 中为普通信息前缀着色：ARM 亮蓝色、GRIPPER 亮绿色、BASE 亮黄色。重定向输出及设置 NO_COLOR 时不包含 ANSI 转义序列。错误/警告不重新着色。GRIPPER 颜色仅在辅助函数中测试；目前尚无实际工作的夹爪运行时日志。

## 9. 后续决策与限制

下一步应对照理想 URDF 联动关系，隔离分析导入后的 mimic 柔顺性/约束行为，并确认预期采用哪一套 G1/G2 几何。任何约束或导入修复方案都需要明确审阅及独立回归。不得通过调整机械臂驱动、独立写入从动关节目标或放宽验收来掩盖当前形状问题。

本轮仅进行自由空间探测；未开展物体抓取、力验证、负载、真机 G2 验证、相机、任务、RL 或适配器开发。底盘和机械臂通用动作仍可使用；三个子系统接口稳定的里程碑**尚未达成**。

## 10. 官方模型静态比较（Official model comparison）

本节仅比较当前源模型与本地官方参考 `~/isaac/reference/xarm_ros2/xarm_description`（`62936f7ea1846a85f7350de2c4c18f39e6d19715`）。未运行仿真，未修改正式模型、驱动或物理。Beta3 仍为 `BLOCKED_MODEL_AUDIT`。

**身份结论：LEGACY_GRIPPER。** 当前夹爪与官方 G1 分支的关节、mimic、惯性及 STL 网格一致，可在这一范围内标记 `MODEL_IDENTITY_CONFIRMED`；不能标记 `CONFIRMED_G2`。官方确实提供明确的 G2 参数变体，但没有单独一套 G2 关节运动学宏：G1/G2 共用关节结构，G2 分支更换 visual 和 collision 网格。

### 10.1 来源与官方变体

当前来源链为 `description/car_with_xarm.urdf.xacro` → CarNavSim 安装包中的 `urdf/xarm_device_macro.xacro` → `urdf/gripper/xarm_gripper_macro.xacro` → `xarm_gripper.urdf.xacro`。依赖路径记录在 `generated/xacro_dependencies_v02.txt`，安装包路径解析后指向 CarNavSim 的 source。当前参数为 xArm6、`prefix=xarm_`、`add_gripper=true`、`mesh_suffix=stl`，未覆盖默认 `gripper_version=G1`。展开结果为 `generated/mobile_manipulator_v02.urdf`；Isaac 输入为 `generated/mobile_manipulator_v02_isaac.urdf`，两者关节定义一致，后者仅解析了网格绝对路径。

| 官方变体 | 宏文件（相对 xarm_description） | 夹爪关节数 / 活动数 | 主驱动与 mimic |
| --- | --- | --- | --- |
| xArm G1 | urdf/gripper/xarm_gripper.urdf.xacro | 8 / 6 | drive_joint；五个从动关节 ×1、offset=0 |
| xArm G2 | 同上，gripper_version=G2 | 8 / 6 | 与 G1 相同；七个部件改用 `_g2.dae` |
| BIO G1 / G2 | urdf/gripper/bio_gripper.urdf.xacro | 各 4 / 2 | right_finger_joint；left 跟随 ×−1；G2 替换网格 |
| Lite G1 / G2 条件分支 | urdf/gripper/uflite_gripper.urdf.xacro | 各 4 / 2 | finger_joint1；finger_joint2 跟随 ×1 |
| xArm 真空夹具 | urdf/vacuum_gripper/xarm_vacuum_gripper.urdf.xacro | 2 / 0 | 固定模型，无 mimic |
| Lite 真空夹具 | urdf/vacuum_gripper/lite_vacuum_gripper.urdf.xacro | 2 / 0 | 固定模型，无 mimic |

关节数包含夹具 mount 和 TCP，不含机械臂或相机。BIO 两关节限位分别为 [−0.04,0] / [0,0.04] m，effort=2、velocity=0.1；Lite 两关节均为 [0,0.0089] m，effort=5、velocity=2。Lite G2 在 STL 模式下仍选择 G1 网格；DAE 模式会引用本地官方仓库中不存在的 `finger1_g2.dae` / `finger2_g2.dae`。这与本项目 xArm6 候选无关，列出是为完整记录搜索结果。`add_other_geometry` 是通用附加几何入口，不是额外的 G2 变体。

**官方 G2 description：YES（明确参数变体）。** 正确入口为 `urdf/xarm_device.urdf.xacro`，参数为 `dof=6 robot_type=xarm add_gripper=true gripper_version=G2`，调用 `xarm_gripper_urdf`，引用 `meshes/gripper/xarm/*_g2.dae`。与第 1 节描述的本地旧源码不同，当前官方 xArm/BIO G2 分支会强制 DAE，不要求全局 mesh_suffix 为 dae。不能将本地旧分支行为推广为官方当前行为。

### 10.2 逐关节、mimic 与安装关系

六个活动关节名称均来自官方 `${prefix}` 展开；`prefix=xarm_`。对 G1/G2 的 type、parent、child、origin xyz/rpy、axis、lower/upper/effort/velocity、mimic joint/multiplier/offset 逐字段比较，全部一致。

| 关节（省略 xarm_ 前缀） | 当前 = 官方 origin xyz，m | 当前 = 官方 axis |
| --- | --- | --- |
| drive_joint | (0, 0.035, 0.059098) | (1,0,0) |
| left_inner_knuckle_joint | (0, 0.02, 0.074098) | (1,0,0) |
| right_inner_knuckle_joint | (0, −0.02, 0.074098) | (−1,0,0) |
| right_outer_knuckle_joint | (0, −0.035, 0.059098) | (−1,0,0) |
| left_finger_joint | (0, 0.035465, 0.042039) | (−1,0,0) |
| right_finger_joint | (0, −0.035465, 0.042039) | (1,0,0) |

全部 rpy=(0,0,0)，type=revolute，限位 [0,0.85] rad、effort=50、velocity=2 rad/s。五个从动关节均直接引用 `xarm_drive_joint`，multiplier=1、offset=0，依赖深度为 1；当前和官方 G1/G2 的图完全一致。理想 mimic 成立时，两侧 finger 的相反轴旋转互相抵消，不会产生已观察到的夹指坐标系倾斜。

安装链 `xarm_link6 → xarm_link_eef → xarm_xarm_gripper_base_link` 的两段固定变换均为 xyz=(0,0,0)、rpy=(0,0,0)，与官方 xArm6 一致；TCP 为 (0,0,0.172) m。夹爪相关 transmission、Gazebo 标签及 ros2_control 子树在相同 fake-hardware 参数下也一致：主驱动 SimpleTransmission、五个 Gazebo mimic 插件及 selfCollide=false 均保留。Gazebo 插件不等于 Isaac 中执行了同一机制，本轮不分析运行时求解器。

### 10.3 网格与差异等级

当前七个部件的 visual/collision 共 14 个引用，与官方 G1 STL 的文件名及 SHA-256 全部一致，局部 origin/scale 也一致。因此没有发现“同名 STL 内容被改过”的情况。

官方 G2 的 14 个引用均改为 `_g2.dae`，文件名和哈希均不同；visual 与 collision 使用同一对应网格，不能归为仅材质差异。补充解析了 COLLADA 活跃场景变换、单位和三角形实际引用的顶点：六个活动连杆与当前 STL 的包围盒差异小于约 6×10⁻⁸ m，但包围盒近似相同不等于完整网格相同。

G2 `base_link_g2.dae` 存在需要先核查的几何范围：当前基座包围盒约为 [−0.037500,−0.051069,−0.009000] 至 [0.037500,0.051069,0.103147] m；官方 G2 已引用三角形包围盒约为 [−0.249944,−0.054782,−0.005000] 至 [0.037500,0.473189,0.104800] m。最大边界差异约 0.422119 m。已排除仅统计相机/灯光节点及未引用顶点的情况；尚未验证 Isaac 导入结果，不应直接覆盖正式资产。

- **CRITICAL：未发现**当前与官方关节、origin、axis、mimic 的结构差异可直接解释夹指倾斜。
- **IMPORTANT：**当前为 G1 网格而非 G2；G2 基座网格范围需核查；本地旧宏与官方 G2 的网格选择条件不同。这些影响模型身份、collision 和后续 Sim2Real，不能直接证明是当前联动残差的原因。
- **MINOR：**标准 URDF 的 package URI 在 Isaac URDF 中解析为绝对路径，未改变关节语义或网格内容。

### 10.4 下一步决策与证据

选择 **2. rebuild from official G2 model** 作为下一轮方向：先核查官方 G2 基座几何，再在隔离输出中生成正确 G2 候选；不直接替换当前正式资产。本轮不实施。官方 G2 共用相同关节/mimic，故重新生成并不保证自动修复 PhysX 联动问题；模型身份和候选几何确认后，才能决定是否恢复该诊断。

“当前源模型差异能否解释倾斜”的结论为 **NO（未发现此类静态关节差异）**，不是对导入或运行时行为的排除结论。当前状态仍为 `BLOCKED_MODEL_AUDIT`。

证据全部位于 `generated/gripper_official_comparison/`：`official_variant_inventory.json`、`current_gripper_joint_map.json`、`comparison_summary.json`、`mesh_hashes.txt`、`mesh_geometry_bounds.json`、官方各变体展开 URDF（`official_candidate.urdf` 为 xArm6 G2），以及可复查的静态比较脚本。未修改正式 URDF/USD/Xacro、physics 或 drive，未运行 Beta3。


## 11. Beta3b — 官方 G2 候选与 follower drive 冲突隔离

本轮仅生成诊断候选并执行前置实验。正式模型、home、执行器、mimic 参数、physics dt、底盘控制和 beta1/beta2 均未修改。Beta3 仍为 `BLOCKED_MODEL_AUDIT`，正式开合验收阶段仍为 NOT_RUN。

### 11.1 G1/G2 惯性比较

使用同一份官方源码、同一 xArm6 参数分别展开 G1/G2。七个夹爪 link 的 mass、COM、inertial origin rpy 和六个惯性分量完全一致；所有 inertial rpy=(0,0,0)。具体数值如下。

| link（省略 xarm_） | G1=G2 mass，kg | G1=G2 COM xyz，m | G1=G2 惯性 [ixx,iyy,izz,ixy,ixz,iyz]，kg·m² | 比较 |
| --- | --- | --- | --- | --- |
| xarm_gripper_base_link | 0.54156 | [-0.00065489, -0.0018497, 0.048028] | [0.00047106, 0.00033072, 0.00025642, 3.9292e-07, 2.6537e-06, -1.0975e-05] | 完全一致 |
| left_outer_knuckle | 0.033618 | [2.9948e-14, 0.021559, 0.015181] | [1.9111e-05, 6.6256e-06, 1.3185e-05, -1.8803e-17, -1.1002e-17, -7.3008e-06] | 完全一致 |
| left_inner_knuckle | 0.0230125781256706 | [1.86600784687907e-06, 0.0220467847633621, 0.0261334672830885] | [6.09490024271906e-06, 6.01955084375188e-06, 5.07862004479903e-06, 6.06651326160071e-11, 7.19102670500635e-11, -2.75316812991721e-06] | 完全一致 |
| left_finger | 0.048304 | [-2.4536e-14, -0.016413, 0.029258] | [1.7493e-05, 1.7225e-05, 5.1466e-06, -4.2156e-19, 6.9164e-18, 4.6433e-06] | 完全一致 |
| right_outer_knuckle | 0.033618 | [-3.1669e-14, -0.021559, 0.015181] | [1.9111e-05, 6.6256e-06, 1.3185e-05, -1.8789e-17, 1.0986e-17, 7.3008e-06] | 完全一致 |
| right_inner_knuckle | 0.023013 | [1.866e-06, -0.022047, 0.026133] | [6.0949e-06, 6.0197e-06, 5.0784e-06, -6.0665e-11, 7.191e-11, 2.7531e-06] | 完全一致 |
| right_finger | 0.048304 | [2.5618e-14, 0.016413, 0.029258] | [1.7493e-05, 1.7225e-05, 5.1466e-06, -5.0014e-19, -7.5079e-18, -4.6435e-06] | 完全一致 |

因此该官方 G2 分支改变的是 visual/collision mesh，没有同步改变刚体惯性参数。不能将当前联动问题归因于这两个官方版本之间的 mass/inertia 差异；这也不等于已实测验证真实 G2 的质量与惯性。

### 11.2 候选生成与导入

新增 `tools/diagnostics/build_g2_candidate.py`，只向 `generated/beta3b/g2_candidate/` 输出。正式顶层 Xacro 未暴露 gripper_version，因此使用该目录内的小型 wrapper，直接 include 官方 `xarm_device_macro.xacro`，不复制模型定义。

参数为 `dof=6 robot_type=xarm add_gripper=true gripper_version=G2 prefix=xarm_ mesh_suffix=stl`，保留 D435i 模型设置。官方 G2 分支自行选择 DAE。生成 `official_g2_candidate.urdf`，以及用于惯性比较的 `official_g1_reference.urdf`。URDF 包路径只在候选中解析为官方参考目录的绝对路径。

采用正式 importer 的 merge-fixed 参数：浮动基座、继承惯性、self_collision=false、collision_from_visuals=false、distance_scale=1，不增加 drive 或碰撞后处理。输出 `official_g2_candidate.usd` 及其 importer 生成的 configuration 子层。导入成功；未覆盖正式 assets。

这是独立 xArm6+夹爪+相机候选，不包含移动底盘。运行时 13 个刚体逐一对应固定关节合并后的 URDF 质量，没有缺失或额外刚体。URDF 总质量 12.8030695781 kg，运行时 12.8030681610 kg；单刚体最大质量差约 1.19e−7 kg，属于 float32 量级，没有隐式 1 kg frame 造成的质量膨胀。不得与完整移动机械臂的 28.5 kg 直接比较。

### 11.3 三层几何检查

分别记录 DAE 原始坐标、DAE 活跃场景变换后顶点、URDF mesh origin/scale，以及最终 USD 的 mesh-local、rigid-body-local、world-space bbox。整体夹爪还记录了相对 gripper base（与 link6 重合）的包围盒。collision 几何默认隐藏，读取时显式使用 ignoreVisibility=true，避免空包围盒误判。

| 基座几何 | 最小坐标 xyz，m | 最大坐标 xyz，m |
| --- | --- | --- |
| 当前 G1 STL / USD | (−0.037500, −0.051069, −0.009000) | (0.037500, 0.051069, 0.103147) |
| G2 DAE 场景变换后 | (−0.249944, −0.054782, −0.005000) | (0.037500, 0.473189, 0.104800) |
| G2 导入 USD，相对 link6 | (−0.249944, −0.054782, −0.005004) | (0.037500, 0.473190, 0.104800) |

URDF mesh scale 默认为 (1,1,1)，origin 为零；DAE 声明单位为米。原先约 0.422119 m 的异常在最终 USD 中仍为约 **0.422120 m**，没有被导入变换消除。visual 与 collision 输入网格都有该范围。collision 父组具有 PhysicsCollisionAPI、PhysicsMeshCollisionAPI 和 PhysxMeshMergeCollisionAPI；这不是仅视觉外观问题。此处审计的是导入的碰撞输入几何，未声称读取了 PhysX 烹制后的凸包顶点。

结论：**G2_GEOMETRY_SANITY_FAIL**。异常在源 DAE 中已经存在并被导入保留，尚不能归因于 importer 新引入了缩放错误。需要检查原始网格内容与正确几何来源。本轮不修复，也不继续 G2 动力学目标序列。脚本中的 0.1 m 差异筛查只是粗略诊断提示，不是新的正式验收门限。

### 11.4 USD 与运行时 follower drive 审计

新增 `tools/diagnostics/diagnose_gripper_mimic_linkage.py`。G1 使用正式整车场景；G2 只进行初始化和运行时元数据读取，不做开合动力学。分别检查 USD authored schema 和 PhysX tensor view，不能仅凭 ImplicitActuatorCfg 名称推断驱动存在。

| 项目 | driver：G1=G2 | 五个 followers：G1=G2 |
| --- | --- | --- |
| PhysicsDriveAPI | 有，angular acceleration | **无** |
| 初始 position / velocity target | 0 / 0 | 0 / 0 |
| USD stiffness / damping | 625 / 0 | 无独立 drive 属性 |
| runtime stiffness / damping | 35809.863281 / 0 | **0 / 0** |
| runtime maxForce | 50 | **0** |
| runtime velocity limit，rad/s | 1.999999881 | 约 5.939e36，占位值 |
| runtime limits，rad | [0, 0.849999964] | [−0.170000002, 1.019999981] |

五个 followers 均为 `NO_FOLLOWER_DRIVE`。非零的 mimic 约束力不属于独立 drive。位置 target buffer 存在且为零，也不代表零刚度、零阻尼、零 maxForce 的 follower 正在被主动拉回零位。

G1/G2 的五个 `PhysxMimicJointAPI:rotX` 元数据一致：reference 为 xarm_drive_joint、gearing=−1、offset=0、naturalFrequency=25、dampingRatio≈0.005。引用的绝对 prim 前缀不同，但对应同一命名 driver。未修改任何一个 mimic 参数。

残差采用本地官方 `omni.physx.tests/.../PhysxMimicJointAPI.py` 的测试等式：`expected_follower = −gearing × q_reference − offset`；本模型为 expected=q_driver。所有 follower 的 expected、actual、residual 可从 trajectory 和 metadata 复算，报告包含最后一秒 mean/max/RMS。

### 11.5 G1 原参数基线结果

当前正式 collisionfix 整车、nonzero arm home、正式 planar support、dt=1/120、重力及所有驱动保持不变。仅 driver 接收 0 / 0.425 / 0.85 rad，各保持 1200 steps（10 s）。每步顺序为写 target → write_data_to_sim → sim.step → robot.update → 读取并复制状态。

| driver 目标，rad | 最后 1 s 最大绝对 mimic 残差，rad | 左夹指角度 | 右夹指角度 | 两夹指平面偏离平行角 |
| --- | --- | --- | --- | --- |
| 0 | 0.442050 | −9.070694° | +9.506200° | 18.576894° |
| 0.425 | 0.432305 | −11.138547° | +17.246538° | 28.385085° |
| 0.85 | 0.172719 | −9.896028° | +16.641488° | 26.537516° |

角度为最后一秒均值；残差为最后一秒跨 follower 最大值。最后一秒六关节位置范围最大值依次约为 1.32e−5、1.20e−5、3.64e−6 rad。它们稳定在错误联动姿态，不能因为位置稳定就判 linkage PASS。关闭目标下 finger 约到 1.02 rad，超过源 URDF 0.85 rad，但位于 importer 扩展的 follower 限位附近。

本轮不仅报告 link-frame 角度，也从 mesh 选取了面朝夹口的 Y 向平面：左侧局部 y≈−0.026003 m、右侧 y≈+0.026003 m，平面三角形面积各约 0.00109806 m²，对应局部法向 −Y / +Y。将其通过运行时 body quaternion 变换后，计算两个相向法向偏离反平行的角度；理想平行夹指为 0°。这是网格平面代理，没有专用 pad 标签或真实接触面标定，不能据此宣称抓取性能。

只记录到四个轮子与 Ground/collisionPlane 的接触；没有 arm/gripper-ground 接触报告。self_collision=false，因此没有自碰撞响应不代表几何绝无重叠。最大 roll/pitch 约为 0.000120° / 0.031833°，root z 从启动 0.025912 m 落至约 −0.000267 m；未见整车倾覆。状态 finite，日志无新增 traceback、无 PhysX Error/Fatal。已知 Kit 目录类错误单独保留在原始日志，不混为 PhysX 失败。

### 11.6 四组对照与跳过原因

| 实验 | 状态 | 原因 / 结果 |
| --- | --- | --- |
| G1 baseline | 已执行 | 稳态 mimic 最大残差 0.442050 rad，最大阶段平均平面夹角 28.385085° |
| G1 follower-drive-off | NOT_APPLICABLE | 无独立 follower drive，不做无意义零值覆盖或重复实验 |
| G2 baseline | NOT_RUN | 最终 USD geometry sanity FAIL |
| G2 follower-drive-off | NOT_RUN | 几何 gate 失败，且同样无独立 follower drive |

因此不存在“drive-off 改善”的证据，也不能声称完成了 G1/G2 动力学直接对照。已完成的是两者导入后结构、质量、几何和 drive/mimic 元数据对照。本轮没有纯运动学六关节注入，也没有任何 follower target workaround。

### 11.7 分类、下一步与边界

分类为 **G. MIXED**，包含两个独立阻塞：

1. **C. PHYSX_MIMIC_RUNTIME_ISSUE：**在没有 follower 独立驱动的情况下，G1 仍产生持久联动残差。可将问题定位到 mimic 运行时约束行为；尚未通过受控参数实验区分 mapping、compliance 或其他求解细节，不能宣称某个参数已经被坐实。
2. **D. G2_IMPORT_GEOMETRY_ISSUE：**官方 G2 候选的异常基座范围保留到最终 USD，当前不能用于正式替换。

A/B 的 follower-drive-conflict 假设不受本轮证据支持；官方 G1/G2 inertial difference 也不成立。下一轮应先核查 G2 基座 DAE 的正确几何，在隔离候选中处理；另行设计 G1 PhysX mimic equation/compliance 专项实验。当前不建议删除不存在的 follower drive，不建议在上层逐个 command follower，也不提出未经验证的正式参数修改。

**正式切换 G2 是否就绪：NO。Beta3：BLOCKED_MODEL_AUDIT。** 具体 mimic 动力学根因尚未最终分离，因此本轮不向 DEVELOPMENT_HISTORY 写入“根因已解决”的记录。

证据位于 `generated/beta3b/`：惯性表、候选 URDF/USD 及导入日志、geometry/mass/runtime metadata、G1 3600-step trajectory、各跳过实验的 analysis.json、comparison_summary.json，以及 `mimic_residual_comparison.png` 和 `finger_parallelism_comparison.png`。所有未执行的曲线均明确标注，未伪造四组结果。

## 12. Beta3c — PhysX mimic 约束特性诊断

### 12.1 本地官方公式与符号转换

本轮只研究正式 G1 的 mimic 行为，不重导入 G2，也不修改正式资产。以下路径均相对于当前 Isaac Sim 安装的 `extsPhysics/`：

- `omni.usd.schema.physx/plugins/PhysxSchema/resources/schema.usda:2548–2634`：`PhysxMimicJointAPI` 定义。
- `omni.physx.tests/omni/physxtests/tests/PhysxMimicJointAPI.py:1228–1407`：`predictMimicJointComplianceOutcome()` 和 compliance correctness test。
- `omni.kit.property.physx/omni/kit/property/physx/widgets.py:2773–2778`：扩展 compliance 属性说明。

官方约束等式为：

`q_follower + gearing × q_reference + offset = 0`。

MimicJointAPI 所在 joint 是 follower；referenceJoint 指向 driver。这是双向力学约束，reference 也承受约束冲量。单自由度 revolute joint 的轴由 joint 隐含定义，`referenceJointAxis` 被忽略；轴的正负方向已经进入带符号的 joint coordinate，不能再额外乘一次轴符号。

URDF 定义 `q_follower = multiplier × q_reference + offset_URDF`，所以转换为 `gearing = −multiplier`，`offset_PhysX = −offset_URDF`（需要单位转换）。本地 USD schema 的 angular offset 单位是 degree，runtime joint position 是 rad；诊断计算对 USD offset 显式作 `deg2rad`。当前 offset=0，因此没有数值变化。

结论：**CORRECT_CONVERSION**。URDF multiplier=+1 对应 PhysX gearing=−1；五个 follower 理论坐标均等于 driver。driver 为 0、0.2125、0.425、0.6375、0.85 rad 时，五个 expected q 分别都是同一个 driver 数值。上一轮的零 offset 残差计算与官方公式一致，并非错误符号导致的大残差。

### 12.2 Compliance 的本地实现依据与实验边界

官方测试预测式中，`r` 是约束方向的有效逆质量响应，`kp=nf²/r`，`kd=2×nf×dr/r`，`cfm=1/[dt×(dt×kp+kd)]`，`erp=dt×kp/(dt×kp+kd)`。因此在负载相近时，提高 nf 会增大有效约束刚度；dr 主要影响耗散和瞬态。本地公式直接使用 nf，没有 `2π` 转换，本文将 naturalFrequency 报告为原始参数值（角频率惯例），不误标成 Hz。nf≤0 或 dr≤0 的硬约束分支不在本次范围内。

每个参数组合使用独立 Isaac 进程、同一个正式 G1 asset 和初态，依次 command driver 0 / 0.425 / 0.85 rad，各 10 s。五个 followers 使用同一参数，不下发 follower motion target。参数仅写入 spawned stage 的匿名 session layer，从不保存 USD。记录 reset 前、PhysX 初始化后及运行结束的 composed USD readback；没有发现可直接读取内部 mimic nf/dr 的公开 tensor getter，因此不将 USD readback 冒充内部 PhysX getter。官方测试支持此属性设置方式，运行响应变化提供额外有效性证据。

固定条件：CPU，dt=1/120 s，TGS，articulation position/velocity iterations=32/1，正式 ground/planar support、碰撞及 nonzero arm home 不变。driver acceleration drive 的 runtime stiffness=35809.86328125、damping=0、maxForce=50、velocity limit≈2 rad/s 均不变；五个 followers 始终没有独立 drive。除明确标记的 gravity A/B 外，重力保持 (0,0,−9.81)。

“Settling”在本节只表示**收敛到实际平衡点**，不表示满足理想 mimic 关系或 Beta3 PASS：全部六关节连续 0.5 s 位置范围≤0.001 rad、位置差分速度≤0.01 rad/s、距最后 1 s 均值≤0.001 rad，且之后不再违反；报告最早确认时间。振荡统计使用未滤波残差的峰谷，prominence 为 max(0.0001 rad, 全段 excursion 的 1%)。这些是实验比较定义，不是新增正式验收门限；raw PhysX qd 只保存、不用于判静止。


### 12.3 原参数复现与 naturalFrequency 单变量扫描

未覆盖任何 mimic 参数的 baseline，与 Beta3b 的三个阶段稳态残差统计逐元素一致（差值 0）。先完成此检查，再执行扫描。dampingRatio 固定为原始约 0.005。

| naturalFrequency | driver target，rad | 最后 1 s 最大绝对残差，rad | 平面偏离平行角均值，° | 平衡点 settling 确认，s | 数值稳定 |
| --- | --- | --- | --- | --- | --- |
| 25 | 0 | 0.4420500 | 18.57689 | 1.9417 | 是 |
| 25 | 0.425 | 0.4323046 | 28.38509 | 1.7083 | 是 |
| 25 | 0.85 | 0.1727188 | 26.53752 | 1.6917 | 是 |
| 50 | 0 | 0.1093086 | 4.36889 | 1.1083 | 是 |
| 50 | 0.425 | 0.1490167 | 10.12231 | 1.4417 | 是 |
| 50 | 0.85 | 0.1646308 | 17.49204 | 1.8750 | 是 |
| 100 | 0 | 0.0265733 | 1.01656 | 1.1333 | 是 |
| 100 | 0.425 | 0.0397943 | 2.78583 | 1.2167 | 是 |
| 100 | 0.85 | 0.0565540 | 5.82983 | 1.5417 | 是 |
| 200 | 0 | 0.0065979 | 0.24927 | 1.2167 | 是 |
| 200 | 0.425 | 0.0101061 | 0.71701 | 1.3333 | 是 |
| 200 | 0.85 | 0.0153772 | 1.58536 | 1.6083 | 是 |
| 400 | 0 | 0.0016088 | 0.06242 | 1.8250 | 是 |
| 400 | 0.425 | 0.0024770 | 0.18360 | 2.9750 | 是 |
| 400 | 0.85 | 0.0038339 | 0.40980 | 3.1083 | 是 |

三个目标均呈系统性下降，尤其 100→200→400 时接近每翻倍频率、残差降至约四分之一，与有效刚度∝nf²相符。低频闭合目标受大姿态偏差及 follower 接近限位影响，25→50 的改善较小，不能要求整个非线性系统严格服从同一个比例常数。

200 稳定且仍明显改善后才补测 400；没有继续无限增大。400 虽进一步减小稳态误差，但 settling 确认变为 1.825 / 2.975 / 3.108 s，并不在所有指标上更优。因此选择非最高边界点 200 做 damping 扫描。

### 12.4 dampingRatio 单变量扫描

固定 naturalFrequency=200，约 0.005 的结果复用频率扫描同一点，不重复模拟。下表峰值/残差/振荡幅度取三个阶段最坏值；settling 和夹角分别按目标 0 / 0.425 / 0.85 排列。振荡幅度是显著相邻峰谷的最大差，不是 steady noise。

| dampingRatio | 全程峰值残差，rad | 最大峰谷振幅，rad | settling，s | 最大稳态残差，rad | 平面角均值，° |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 0.052239 | 0.102688 | 1.217 / 1.333 / 1.608 | 0.0153772 | 0.249 / 0.717 / 1.585 |
| 0.05 | 0.049224 | 0.097903 | 1.217 / 1.275 / 1.533 | 0.0153853 | 0.252 / 0.721 / 1.590 |
| 0.2 | 0.042282 | 0.082570 | 1.183 / 1.117 / 1.283 | 0.0154114 | 0.261 / 0.735 / 1.606 |
| 0.5 | 0.031908 | 0.059993 | 1.133 / 0.958 / 1.092 | 0.0154603 | 0.279 / 0.761 / 1.637 |
| 1 | 0.024577 | 0.043798 | 1.133 / 0.883 / 0.950 | 0.0155363 | 0.308 / 0.802 / 1.688 |

增加 damping 明显减少瞬态峰值/振幅，并缩短两个非零目标的 settling；稳态残差没有下降，甚至有小幅增加。不能把 damping 当成“消除静态偏差”的替代手段，也不能把多体耦合系统的 dr=1 简化描述为所有关节无振荡。

在中间目标上，最多显著峰谷数从 20 降至 10；闭合目标从 27 降至 9，启动阶段峰谷数不单调，但振幅降低。全部六关节最后一秒位置范围维持约 10⁻⁵ rad 量级。每 follower 的 mean/max/RMS 残差、峰谷数、超调、FD 速度和位置范围见各组 characterization.json；未用 raw qd 掩盖或判定 settling。

### 12.5 匹配的 gravity-on/off 对照

为进一步判断负载影响，另开四个进程：nf=25/200，各自 gravity-on/off，均 dr≈0.005，从同一个配置初态直接 command 0.425 rad，保持 10 s。没有拿完整序列第二阶段与单目标启动轨迹混算 transient。

| naturalFrequency | gravity | 最后 1 s 最大残差，rad | 平面角均值，° | settling 确认，s |
| --- | --- | --- | --- | --- |
| 25 | on | 0.4323298633 | 28.36930 | 1.7583 |
| 25 | off | 0.0000155568 | 0.00052 | 2.3000 |
| 200 | on | 0.0101033747 | 0.71617 | 1.3000 |
| 200 | off | 0.0000002086 | 约 0.00001 | 1.3333 |

关闭重力后，稳态残差分别降低约 99.9964% / 99.9979%。配置初态一致；reset 后底层位置 readback 最大差分别仅 3.29e−9 / 1.61e−9 rad，不声称逐 bit 相同。arm 显式初始化读回及零初速度验证均通过。

这是重力/负载对照，重力关闭也消除了落地及轮地支撑负载，不能从它分解每个关节的精确重力矩；但结合公式与五点频率趋势，已经足以支持负载下 compliance 的主要解释。gravity-off 不是正式运行配置，也不是性能验收。

### 12.6 根因、候选区域与下一步

本轮分类：**A. COMPLIANT_MIMIC_CONFIRMED**。

- mapping 正确，旧残差公式在本模型零 offset 情况下正确；无需修 gearing 符号。
- baseline 原样复现，followers 没有独立 drive。
- nf 从 25→50→100→200→400，三个目标的稳态残差均系统性下降；高频区趋势接近有效刚度∝nf²。
- damping 改善瞬态峰值和稳定时间，未消除静态负载偏差。
- 无重力时同一关系可达到接近零残差与平行姿态，反对“大残差源于错误运动关系”的解释。

已经验证的代表性区域是 **nf=200、dr=0.5–1.0**：比基线显著改善，约 0.88–1.13 s 确认平衡，且所有实验有限、无 PhysX Error/Fatal。但它的最坏阶段平均夹指角仍约 1.64–1.69°，不应包装成零误差或正式夹爪精度达标。

**nf=400 是更高刚度的诊断候选，不是本轮正式答案。** 已测试的 400/0.005 可将最坏稳态残差降至 0.003834 rad、角度降至 0.410°，但稳定确认较慢；400 与较高 damping 的组合尚未测试，不能宣称整个 [200,400]×[0.5,1] 矩形都已验证。100 的闭合平均角仍 5.83°，作为减小倾斜的下一轮候选依据较弱。

当前 dt 下 nf×dt 在 200/400 分别约 1.67/3.33；本轮没有 timestep/solver sensitivity 对照，没有真实 G2 linkage stiffness 标定，也没有正式平行度误差要求。因此不能仅按最小 residual 选最高频率，不能声称物理真实性已验证。

对本轮“大残差主要根因是否可由 mimic 参数解释并改善”：**YES**。对“是否足够完成正式 Beta3”：**尚未验证**。唯一推荐下一正式行动为 **1. formal mimic parameter fix**：下一轮明确 linkage 工程精度目标、正式参数选择、确定性的 USD postprocess 及完整回归；本轮不落正式参数，不新增 follower controller，也不进入 solver 设置扫描。

诊断状态为 **MIMIC_ROOT_CAUSE_IDENTIFIED**；正式 Beta3 stages 仍 NOT_RUN、acceptance 未变，不能标 PASS。独立 **G2_GEOMETRY_SANITY_FAIL** 继续阻止正式 G2 替换，本轮未导入或修复 G2 DAE。

### 12.7 证据、未改内容与实验记录

13 组成功独立运行，共 31 个 10 s hold。全部 driver、joint limits、dt、TGS/iterations、正式 asset hash 等不变量校验通过；五个 follower 参数 readback 匹配请求且运行中不变。gravity-on 仅报告四个底盘 cylinder 与地面的接触，无 arm/gripper-ground 接触；最大 roll/pitch 约 0.033°以内，无倾覆。self-collision 关闭的既有边界仍在，不能据此保证几何无重叠。

原始记录位于 `generated/beta3c/`：equation audit、experiment metadata、每组 NPZ/analysis/characterization/runtime metadata、comparison_summary，以及四张图 `steady_residual_vs_frequency.png`、`finger_angle_vs_frequency.png`、`settling_vs_damping.png`、`mimic_response_examples.png`。每组保存 signed q、expected q、residual、raw PhysX qd、位置差分、root/body state 和 contact 记录。

首次 baseline 在仿真步进前因 metadata 中合法的无限大默认值无法严格 JSON 序列化而停止；只修 metadata 序列化后重跑，失败日志保留于 baseline_setup_failed，不算物理失败。完成日志另含既有 Kit 模板目录错误，未发现 PhysX Error/Fatal。Beta3c analysis 的完成标签与旧 Beta3b 固定 LINKAGE_FAIL 标签分离，不以标签替代定量诊断。

本轮只扩展独立 diagnostic、增加上述生成证据并追加文档。正式 URDF/Xacro/USD、physics、碰撞、actuator、controller、beta acceptance 及此前 arm UX 修改均保持；未跑正式 Beta3，未重跑不受影响的 beta1/beta2，未 commit/tag。


## 13. Beta3 Finalization — G1 功能替代模型与正式位置控制

### 13.1 已确定的工程决策

继续使用现有官方 xArm G1 geometry，作为真实 G2 的 **functional / kinematic surrogate**。G1/G2 已确认共用 joint structure、origin、axis、limits、mimic graph 和 inertial；本阶段不追求精确 G2 外形。G2 DAE investigation 明确 **DEFERRED**，不再是 Beta3 free-space control 的 blocker；仅在未来实际接触/抓取受到 finger geometry 影响时重新评估。

Beta3c 的 `COMPLIANT_MIMIC_CONFIRMED` 结论不再重开。唯一新增参数组合为 400/1.0，没有新增 sweep、没有修改 gearing/offset、没有 follower target workaround。

### 13.2 最终参数检查与确定性后处理

400/1.0 的三个 10 s hold（driver 0 / 0.425 / 0.85 rad）均通过工程 gate：最大稳态残差分别 0.002358 / 0.003128 / 0.003987 rad；平面角均值 0.09019 / 0.22218 / 0.45720°；稳定确认 1.383 / 1.233 / 1.125 s。状态有限、无 PhysX Error/Fatal，joint limit 最大数值余差约 2.7e−9 rad，最后一秒位置范围均小于 1.4e−5 rad。

正式采用 **naturalFrequency=400，dampingRatio=1.0**。二者是当前 Isaac/PhysX、dt=1/120、TGS 下保持足够刚性联动的 simulation engineering parameters，不代表真实 G2 的机械刚度或阻尼。

唯一参数来源是 `mobile_manipulator/config/gripper_control_cfg.py`。`tools/model/gripper_mimic_tools.py::configure_gripper_mimic()` 在已有 collisionfix postprocess 中调用，保证重新生成资产也写入这五组设置；`import_usd.py --v02 --merge-fixed --postprocess-only --finalize-gripper` 可幂等更新已有资产。不是 GUI 内存补丁。

修改前保存 root layer 与全属性语义快照；修改后仅十个属性发生变化。13 rigid bodies、12 joints、root articulation、所有 mass/inertia、collision、mount transform、drive、limits、mimic reference/gearing/offset 均保持。authored mass sum=28.5000022165 kg，runtime readback≈28.500002 kg；未把 base_link 设为 28.5 kg，原有 12.842950 kg 额外质量处理不变。

正式 USD hash：`745e6347fdcd80dbacbb532b60b6c45cff6572707317f1f89cc161e02fd719c0` → `bb87570ca76de3d5a05ee72b87e03789042ca63566164e9ef89be7af52b86564`。正式运行时五个 followers 均读回 400/1，且仍无 independent drive。

### 13.3 Opening 测量与 common action

通过当前网格内侧 Y 平面的面积加权质心，计算左右夹面质心沿 gripper-base Y 轴的间距；这是 surrogate opening proxy，不是实机 G2 标定。

| driver target | 稳态间距 m | 稳态间距 mm |
| --- | --- | --- |
| 0 | 0.08805401 | 88.054 |
| 0.425 | 0.04741581 | 47.416 |
| 0.85 | 0.00237811 | 2.378 |

因此正式冻结连续 action：**g∈[0,1]，0 closed、1 open**，`q_driver=0.85×(1−g)` rad。g 是归一化位置命令，端点由测量确定；不声称它与实际毫米开口严格线性，也不声称 closed 端点的 mesh 间距精确为零。初始/reset 为 open（g=1），适合观察及接近抓取准备。

`GripperTarget` 只写 driver 的 position target，继承原 authored acceleration drive及约2 rad/s velocity limit，让 drive 响应位置阶跃；不另加PID或复杂轨迹。five followers 只由 PhysX mimic 控制。非法/非有限/越界 g 直接 reject，不静默 clamp。

### 13.4 正式 free-space acceptance

用户确定的 gate：最大稳态 mimic residual≤0.02 rad、平均平面角≤2°、最后1秒位置范围≤1e−3 rad、每个命令 settling≤4 s；无非有限状态、joint limit violation、arm-ground contact或base instability。重复同类目标以同一个1e−3 rad数值稳定范围检查漂移。

Settling 从position history定义：连续0.5 s位置范围≤1e−3 rad、差分速度≤0.01 rad/s、driver target误差和mimic残差≤0.02 rad、平面角≤2°，且后续样本持续满足。raw PhysX qd只存储为solver diagnostic。driver误差使用同一0.02 rad工程位置带；joint limit只保留1e−6 rad浮点表示容差。这些不是实机精度或论文抓取指标。

| Stage | 结果 | 最大稳态残差 rad | 平面角均值 ° | settling s |
| --- | --- | --- | --- | --- |
| initial_reset | PASS | 0.0023578 | 0.09020 | 1.400 |
| open | PASS | 0.0023578 | 0.09020 | 0.500 |
| mid | PASS | 0.0031280 | 0.22218 | 1.233 |
| close | PASS | 0.0039871 | 0.45721 | 1.125 |
| reopen | PASS | 0.0023578 | 0.09019 | 1.342 |
| repeat1_open | PASS | 0.0023578 | 0.09020 | 0.500 |
| repeat1_mid | PASS | 0.0031275 | 0.22218 | 1.233 |
| repeat1_close | PASS | 0.0039874 | 0.45720 | 1.125 |
| repeat2_open | PASS | 0.0023578 | 0.09020 | 1.342 |
| repeat2_mid | PASS | 0.0031273 | 0.22218 | 1.233 |
| repeat2_close | PASS | 0.0039869 | 0.45720 | 1.125 |
| repeat3_open | PASS | 0.0023576 | 0.09019 | 1.342 |
| repeat3_mid | PASS | 0.0031271 | 0.22218 | 1.233 |
| repeat3_close | PASS | 0.0039869 | 0.45720 | 1.125 |
| hold | PASS | 0.0039866 | 0.45720 | 0.500 |
| reset | PASS | 0.0023559 | 0.09001 | 1.400 |
| arm_coexistence | PASS | 0.0029947 | 0.20588 | 1.233 |
| base_coexistence | PASS | 0.0039824 | 0.45690 | 1.125 |

18阶段全部PASS；最坏残差0.0039874 rad、平面角0.45721°、settling 1.4 s、最后1秒位置范围1.80e−5 rad，三轮repeat最大差5.25e−8 rad。one-Articulation内arm/gripper target subset逐步断言互不覆盖；base coexistence实际移动约0.204 m。没有抓取物，不验证接触力或抓取成功。

### 13.5 Runtime 实现与回归范围

`runtime_command_server.py` 在原127.0.0.1:49321、同一queue/thread生命周期增加 `{"type":"gripper_target","value":g}`；网络线程只进行纯Python校验及排队。GUI main thread分别提取最新arm和最新gripper命令。reset优先于整批命令，Keyboard R和socket reset继续共用 `Demo.reset()`，同步base、arm、gripper，并丢弃旧队列。arm_home只影响arm。

`tools/control/send_gripper_target.py 1.0 / 0.5 / 0.0` 控制已运行GUI中的同一机器人。accepted仅代表已接收，不是reach PASS。GRIPPER使用已有绿色TTY prefix，重定向无ANSI。未加入ROS2、real SDK单位或adapter。

Beta1首次回归在旧asset hash检查处提前停止，没有执行运动阶段。保留该记录；在 `tests/support/beta1_acceptance.py` 仅登记已审计的精确新asset hash，旧REFERENCE_CONTEXT、统计基线、所有阈值和轨迹均未改，未知asset修改仍拒绝。随后Beta1完整五阶段PASS。旧2.9064376° startup、old alpha gate和raw qd历史说明均保留，旧结果已备份；本次结果另存 `generated/beta3_finalization/beta1/`。

Beta2完整十项PASS，base controller、limits、轮子fixed/tangential-friction抽象完全未变。Beta1日志保留已有PxShape material warning，但无PhysX Error/Fatal；不把warning隐藏成“零日志问题”。


### 13.6 GUI 最终验证及版本结论

GUI第一次运行在90°转向检查处失败：请求yaw由0.4中途变为0，实际平均约0.180；没有进入新增夹爪阶段。保存于 `generated/beta3_finalization/gui_attempt01/`。没有修改键盘控制或容差；原样开启debug-input重测后，完整7756步通过，90°阶段平均yaw约0.399873 rad/s。没有足够证据将第一次清零具体归因于某个外部focus事件，因此保留原日志而不虚构原因。

同一GUI实例中实测CLI 1→0.5→0→1、arm/base/gripper共存、arm_home不改变gripper/base、gripper supersede、-0.1/1.1/NaN/Inf拒绝、Keyboard R、socket reset优先级、旧目标不复活及reset后新命令均PASS。arm只写六个arm ids，gripper只写driver id，base只写root planar velocity。正常GRIPPER信息走绿色TTY helper；重定向日志无ANSI。窗口自动退出后端口49321成功重绑，server线程显式停止测试PASS；完整GUI日志无traceback或PhysX Error/Fatal。

| Common action | 语义 | 状态 |
| --- | --- | --- |
| Base `[vx,vy,wz]` | body-frame，m/s、m/s、rad/s | FROZEN |
| Arm `q_cmd[6]` | absolute joint position，rad，joint1…6 | FROZEN |
| Gripper `g_cmd[1]` | continuous normalized position，0 closed、1 open | FROZEN |

**Beta1 PASS（5阶段）、Beta2 PASS（10项）、Beta3 PASS（18阶段）、GUI smoke PASS。FOUNDATION CONTROL STAGE = COMPLETE。**

剩余边界：当前geometry是G1 surrogate，精确G2接触几何未建模；本阶段只验证free-space位置控制，没有object grasp/force验证；real G2 adapter尚未实现。G2 DAE修复不再是当前blocker。本轮不继续夹爪优化，不创建Observation Contract或adapter，不自动commit/tag。

新实现为 gripper config、driver-only target helper、原postprocess中的mimic设置、Beta3 standalone/metrics/summarizer及单一runtime transport的gripper命令/CLI。GUI smoke仅增加必要coverage，beta1 helper仅登记已审计asset revision。arm/base控制器、home、actuator、dt/solver/gravity、URDF/Xacro、geometry/mass/collision均不变；正式USD只改变十个已授权mimic属性。

最终核验：从修改前root layer在匿名USD中重建，首次恰好改变10个属性，再次应用改变0个属性，语义快照与正式资产一致；正式文件未被核验过程修改。Beta1除asset版本核对函数外，所有原有函数AST及原始常量均一致。git diff --check通过，未stage/commit/tag。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](V1_0_RELEASE.md)。
