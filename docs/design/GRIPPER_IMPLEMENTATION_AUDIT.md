# 夹爪实现只读审计

审计基线：`d5445bdb6cf309b99c9121ad347dec8e280f6b16`。本轮只读取源码、完整展开 URDF、正式 USD 组合层和历史证据，未启动 Isaac、读取后台实例物理属性或进行新接触实验。开始时已有的 `COMMAND.md` 修改保留。

**结论：mimic 已导入且有效，但当前是有限刚性的力学联动，并不保证接触时两指严格平行。** 历史自由空间验收通过；现存抓取日志则同时记录了主驱动偏离闭合目标和从动关节偏离 mimic 关系。它们足以解释“接触后指爪转动”的机制，但不能代替本次蓝色遮挡物碰撞的逐帧证据，也不能确认撤去接触后是否恢复。

## 1. 模型、层级与控制

正式资产为 `assets/mobile_manipulator_v02_collisionfix.usd`，运行入口由 [资产配置](../../mobile_manipulator/assets/mobile_manipulator_cfg.py) 指定。顶层 [Xacro](../../description/car_with_xarm.urdf.xacro) 使用 `add_gripper=true`、`mesh_suffix=stl`，未覆盖默认 `gripper_version=G1`。当前是官方 xArm G1 几何作为 G2 的功能/运动学替代模型，不是 Robotiq，也不是已标定的实机 G2 几何。

项目 [接口说明](SIM2REAL_INTERFACE.md) 和 [Beta3 最终记录](../version_log/BETA3_GRIPPER_CONTROL.md#13-beta3-finalization--g1-功能替代模型与正式位置控制) 将实机目标描述为 G2；具体硬件型号、序列号、开口端点及力学参数仍需实物确认。本轮没有连接实机。历史官方 G2 DAE 候选存在异常基座几何范围，因此不能直接替换正式模型；G1/G2 的历史机构及惯性比较不等于真实硬件标定。

完整展开模型读取自 `generated/mobile_manipulator_v02.urdf`；[runtime URDF](../../description/runtime/kinematics_v02.urdf) 只含运动学，不能用它审计质量或碰撞。源夹爪包含基座、六个活动 link，以及固定 TCP frame；`xarm_gripper_fix`、`xarm_joint_tcp` 是固定关节。USD 固定关节合并后，夹爪基座并入 `xarm_link6`，六个活动 link 保留。

| 关节（省略 xarm_ 前缀） | 父 link → 子 link（省略 xarm_） | URDF 类型 / 轴 | 控制 |
| --- | --- | --- | --- |
| drive_joint | xarm_gripper_base_link → left_outer_knuckle | revolute / +X | 唯一主 Drive |
| left_finger_joint | left_outer_knuckle → left_finger | revolute / −X | mimic driver |
| left_inner_knuckle_joint | xarm_gripper_base_link → left_inner_knuckle | revolute / +X | mimic driver |
| right_outer_knuckle_joint | xarm_gripper_base_link → right_outer_knuckle | revolute / −X | mimic driver |
| right_finger_joint | right_outer_knuckle → right_finger | revolute / +X | mimic driver |
| right_inner_knuckle_joint | xarm_gripper_base_link → right_inner_knuckle | revolute / −X | mimic driver |

夹爪有 **6 个旋转 DOF、1 个独立开合命令**；整车为一个浮动 Articulation，13 个刚体、12 个旋转 DOF（Arm 6 + Gripper 6）。导入树没有把实物机构的全部闭环连杆连接显式建成闭环，夹指协调依赖 mimic。不是六个独立电机驱动，也没有额外的夹指姿态 DOF。

[GripperTarget](../../mobile_manipulator/control/gripper_target.py) 验证 `g_cmd∈[0,1]`，映射为 `q_driver=0.85×(1−g_cmd)` rad，0 闭合、1 打开。每步只给 driver 写 position target，不写 follower 目标，不直接设置夹指姿态，不添加上层 PID。启动/reset 为打开；reset 写状态属于显式复位，不是抓取时的跟踪方法。g 是归一化位置，不是力，也不是线性毫米开口。历史自由空间网格夹面间距约 88.05 / 47.42 / 2.38 mm（g=1 / 0.5 / 0），是 G1 几何代理测量。

## 2. mimic 与两指平行关系

URDF 五个从动关节均为 `multiplier=1, offset=0`，引用 `xarm_drive_joint`。本轮离线打开正式 USD 及四个依赖层，逐项核对：五个关节都声明 `PhysxMimicJointAPI:rotX`，reference 指向 driver，`gearing=−1, offset=0, naturalFrequency=400, dampingRatio=1`，均无 `PhysicsDriveAPI`。主驱动有 angular acceleration Drive。

本机 Isaac Sim 4.5 的 PhysX schema 等式为：

`q_follower + gearing × q_driver + offset = 0`

所以 −1 正确表达 URDF 的 +1，不能再按轴方向重复翻转符号。理想关系为所有从动 q 等于 driver；此时左指相对基座倾角 `q_drive−q_left_finger=0`，右指倾角 `q_right_finger−q_right_outer=0`，夹面保持平行。

当前正值 nf/dr 启用 compliance。本机官方测试的预测式使用 `kp=nf²/r`、`kd=2×nf×dr/r`（r 为约束方向有效逆质量响应），说明它是有限刚性的双向力学约束，接触冲量也能传回 driver。**有有效联动，不等于有理想无误差的运动学锁定。** 不能通过“给五个 follower 添加 Drive”消除一个并不存在的 Drive 冲突。

本轮直接读取 USD 的 schema 声明、属性及引用；离线进程未加载 PhysX，不能以这些读数宣称当前后台内部求解器值已实测。mimic 内部 nf/dr 没有在历史审计中找到公开 tensor getter；历史 composed USD 回读、受控响应对照和正式自由空间验收共同提供生效证据。

## 3. 参数的声明、运行值与含义

| 项目 | URDF 声明 | 正式组合 USD 本轮读值 | 历史 PhysX 运行读取 |
| --- | --- | --- | --- |
| driver 范围 | [0, 0.85] rad | [0, 48.701412]° | [0, 0.849999964] rad |
| follower 范围 | 五个均 [0, 0.85] rad | [−9.740283, 58.441696]° | [−0.170000002, 1.019999981] rad |
| driver stiffness / damping | 未声明这组 Drive 增益 | 625 / 0，acceleration | 35809.86328125 / 0 |
| driver effort / maxForce | effort=50 | maxForce=50 | driver_max_force=50 |
| driver velocity limit | 2 rad/s | 114.591553°/s | 1.999999881 rad/s |
| follower Drive | mimic；每个仍有 effort=50、velocity=2 声明 | 无独立 Drive，也无独立 maxJointVelocity 设置 | 早期完整审计 stiffness/damping/maxForce 均 0；速度约 5.939×10³⁶，占位值 |
| follower mimic | multiplier=1、offset=0 | nf=400、dr=1、gearing=−1、offset=0 | 正式阶段 composed USD 回读 400/1；响应验收通过 |

[gripper_preserve](../../mobile_manipulator/assets/mobile_manipulator_cfg.py) 的 stiffness、damping、effort_limit_sim、velocity_limit_sim 均为 None。Isaac Lab 使用导入值初始化并写回隐式 actuator；不会因此为五个零增益 follower 自动创建有效位置伺服。早期 follower tensor 读数来自同一机构、正式 mimic 参数修改前的审计；本轮静态结构及最终后处理的“仅十个 nf/dr 属性改变”记录支持其延续，但没有本轮现场 tensor 回读。

- 625 和 35809.86328125 对应 USD 角度与 runtime 弧度表达（比例约 180/π），不是两组互相矛盾的调参。acceleration Drive 使用质量归一化的响应语义，不应把该数直接当作实物关节弹簧刚度。
- 旋转 Drive 的 maxForce 对应仿真关节力矩上限；在运行场景 SI 单位下为 50 N·m。它不是指尖夹持力 50 N，也不是实际输出已达到上限的证据，更不是五个 mimic 的最大约束力。当前没有接触期间的力矩饱和记录。
- driver damping=0 不等于整个夹爪无阻尼：mimic dr=1。现有数据不足以判断这次是否振荡、回弹或主驱动阻尼不足。
- naturalFrequency=400 是 PhysX 原始工程参数，官方预测式直接用 nf，不能标成 400 Hz；也没有真实 G2 联动刚度标定。
- 从动关节比 URDF 更宽的实际限位允许较大偏差；它不是新增命令范围。直接收紧可能引入约束冲突，本轮不改。

正式顶层 USD SHA-256：`bb87570ca76de3d5a05ee72b87e03789042ca63566164e9ef89be7af52b86564`，与 [Beta3 acceptance](../../generated/beta3_acceptance.json) 的 runtime_metadata 一致。本轮也读取了全部组合层；顶层 hash 一致不单独证明任何正在运行的 session override 或内部参数一致。

## 4. 碰撞、质量、惯量与接触后的 Hold

正式 USD 的六个活动 link 都是刚体，不是可变形手指。每个 collision 父组采用 mesh merge + `convexHull`，视觉和碰撞输入网格的局部包围盒一致。左右 finger 尺寸约 32×31.93×66.93 mm，彼此镜像，没有发现源 G2 候选那类明显超大几何。本轮没有读取 PhysX 烹制后的凸包或判断全部接触面细节；凸包可能改变局部接触位置及力臂。

| 活动 link | 组合 USD 质量 kg | 主惯量数量级 kg·m² |
| --- | --- | --- |
| left/right_outer_knuckle | 各 0.033618 | 1.90×10⁻⁶ 至 1.91×10⁻⁵ |
| left/right_inner_knuckle | 约各 0.023013 | 2.76×10⁻⁶ 至 8.34×10⁻⁶ |
| left/right_finger | 各 0.048304 | 3.57×10⁻⁶ 至 1.88×10⁻⁵ |

完整 URDF 惯性矩阵特征值均为正，USD 主惯量对应其特征值且无明显单位膨胀；左右一致性合理。没有零质量/负惯量证据，也不能据此宣称真实 G2 惯性准确。

资产 finger collider 没有绑定专用 physics material 或显式摩擦属性。项目使用 Isaac Lab 默认场景材质；安装版本默认 static/dynamic friction=0.5、restitution=0、combine=average，桌面物体配置也为 0.5/0.5/0。**这是配置与默认值，不是本轮 finger–object 的运行时材料路径或有效摩擦实测。** 轮子专用 planar material 不绑定夹指。现有证据不支持直接把偏转归因于摩擦异常。

[场景构造](../../mobile_manipulator/scene/tabletop_scene.py) 将红色 target 建为 0.10 kg 动态刚体，蓝色 occluder 使用 `static_box`，没有动态刚体。蓝色属于 Object 的 [角色声明](../../mobile_manipulator/scene/scene_cfg.py) 与静态属性相互独立；Safety-2A 允许 Robot–Object 接触、保留物理响应。因此静态蓝色物不会被推出，接触反力会作用于机器人，正常 Arm/Gripper 指令也不会仅因 Object 接触而触发共享安全锁。

正常 Gripper Hold 持续写同一个 driver position target，没有纠偏所有 follower、力控或平行性监测。若危险 Fixture 接触触发 [ContactSafety](../../mobile_manipulator/control/contact_safety.py)，只在首次停止时采样 driver 实际 q 作为安全 Hold；冻结命令也不冻结刚体，仍是相同 Drive/mimic 承受外力。正常 Object 接触不会触发该采样。

[共享抓取任务](../../mobile_manipulator/tasks/ground_truth_grasp.py) 关闭到 g=0，接触挡住夹口时仍保持 q_target=0.85。Mission 01 可等待到 4 s 超时再 Hold；Mission 02 使用连续双侧接触 0.5 s 作为完成条件。两者依靠真实碰撞/摩擦抬升，检查双侧接触、物体高度及相对漂移；没有把夹面平行角作为接触验收条件，也没有把物体附着或传送到夹爪。

## 5. 为什么会转动：已有证据与未确认部分

自由空间 [Beta3 最终验收](../../generated/beta3_acceptance.json)：18 阶段 PASS，最坏稳态 mimic 残差约 0.003987 rad、平均夹面偏离平行约 0.45721°。旧 25/0.005 的严重倾斜已在正式 400/1 设置中改善，不能将旧失败误报为当前自由空间结果。

本轮重新计算现存 [Safety-2A 抓取 trial](../../generated/evidence/ground_truth_grasp/20261012_155620_722759/trial_1.json) 的 `post_close_diagnostic`：

| 接触后的量 | 值 |
| --- | --- |
| driver target / actual | 0.85 / 0.528207 rad，误差 −0.321793 rad |
| right_outer actual / driver | 0.399372 / 0.528207 rad，残差 −0.128835 rad |
| left_finger / right_finger actual | 0.573738 / 0.574692 rad |
| 由 URDF 轴向推导的左右指倾角 | −2.609° / +10.045° |
| 用实际 body quaternion 变换内侧 ±Y 法向计算的偏离反平行角 | **12.6538°**，与关节推导吻合 |
| 此 trial 抓取结果 | PASS，抬升 Hold 相对漂移约 1.625 mm |

这不是新实验，是已有日志的离线复算；法向是网格内侧平面代理，不是实机测量。另四份现存 PASS trial 的同类角约 12.06–12.51°，支持该现象并非只来自一个截图。

| 候选解释 | 本轮证据判断 |
| --- | --- |
| mimic 丢失、符号错误、多个 follower Drive 打架 | **不支持**；声明、引用、公式及历史响应一致，followers 无独立 Drive |
| 接触负载下 mimic 有限刚性导致相对平行关系偏离 | **有直接证据**；contact trial 的 q 残差与实际夹面角一致，历史 nf/负载对照也支持 compliance 机制 |
| 主驱动被物体阻挡而偏离位置目标 | **有直接证据**；这本身是位置式物理抓取允许的现象。若 mimic 理想满足，driver 单独偏离不会造成两指不平行 |
| driver 力矩上限不足或已饱和 | **尚未确认**；没有实际力矩/接触力记录，q 误差不能单独证明饱和 |
| 阻尼不足、振荡/回弹 | **尚未确认**；driver 为 0、mimic 为 1，需要接触/释放时间序列 |
| 质量、惯量、碰撞几何明显错误 | 本轮静态未见明显异常；凸包接触位置影响及真实性仍待核对 |
| 撤去接触后可恢复，或存在持久偏差 | **未验证**；自由空间旧验收不能替代同一次接触后的恢复测量 |

因此对现有模型的判定是：**接触时两指平行关系偏离和主驱动位置偏差可以同时存在**。对本次蓝色物体碰撞，现有结构可以解释，但尚无对应逐帧关节、夹面及接触负载数据，不能断言其精确贡献或恢复性。

## 6. 最小修复路线比较（只评估，未实施）

| 路线 | 平行性 / 外力姿态保持 | 真实接触及现有任务/Common Action | 成本与 Foundation 风险 |
| --- | --- | --- | --- |
| 保留模型，核对 mimic 生效并有限增强联动；必要时隔离比较硬 mimic 候选 | 最直接针对相对平行偏差；driver 的整体开度误差仍可能存在。当前没有待修的符号/引用错误 | 可保留刚体碰撞及 driver 单命令、g 语义；更强联动可能改变夹持力、接触分布及抓取结果 | 较低代码成本，中等定向验证成本；过强/硬约束可能增大接触冲量、传力及数值敏感性，须隔离验证而非直接替换 |
| 保留模型，有限调校主 Drive stiffness/damping/maxForce | 可改善 driver 跟踪或瞬态；不能保证消除 follower 相对误差。应先区分阻挡、饱和和振荡 | 接口不变，仍有真实接触；可能增加挤压、反弹或滑移，maxForce 不能无限放大 | 小改动但接触行为风险中等；不应因 damping=0 就先加大参数，需实测依据 |
| 简化为对称平行夹爪模型 | 结构上更容易保持夹面方向，仍需合适的驱动与负载保持 | 可保留真实接触及 g 语义，但几何、行程/开度映射、finger body 路径、任务指尖计算和实机对应均可能变化 | 成本及 Foundation 风险最高；可能需新模型、导入与重新验收，当前证据不足以证明必要 |

**推荐优先第一条的最小范围路线**：保留 G1 模型和单 driver 架构，先取得温和接触/释放的 q 残差与夹面角，确认是联动负载偏差后，隔离比较有限增强 mimic 的候选；只有有限增强仍无法达到明确的工程平行性目标时，才考虑硬约束。driver 的阻挡误差和可能的饱和/振荡另行测量，再决定是否采用第二条。没有理由立即重做连杆运动学或重导入机器人。

蓝色物体未来动态化能改变负载条件，但不替代夹爪自身接触刚性验证；不能通过移动目标、删除碰撞或降低验收要求消除问题。任何正式物理修改都可能影响已通过的 Beta3/抓取结果，需要用户下一轮选择方案与目标后实施。

## 7. 下一轮最小验证方案与本轮检查

下一轮先做一次运行时只读属性核对：六个 DOF 的名称/限位/Drive 增益/最大力/速度、composed mimic 参数与 reference、实际材料路径及质量/惯量；明确 USD 回读与 PhysX 内部 getter 的区别。如使用现有实例，不另开 Isaac。本轮未执行。

随后在选定单一 Device 上，以一次实例、少数阶段完成：

1. 当前参数打开/中间/闭合各一次，记录 driver 误差、五个 mimic 残差和夹面角，作为该运行配置基线。
2. 一次低速、短行程单侧温和接触及撤离，事先明确接触/位移上限；记录接触前、接触中、释放后 q、差分速度、夹面角及可读取的接触/驱动力信息。不把隐式 actuator 的估算力当成实际输出，不施加不明确的大外力。
3. 如前两项支持候选修改，在隔离配置做同条件 A/B，再做一次现有动态红色物体抓取与释放，确认真实接触、滑移和恢复；蓝色动态化作为另一项场景任务验证。

若之后改动正式 mimic/Drive，需按原判据执行相关 Beta3 和抓取回归，并核对 Arm/Gripper target ownership、reset 与安全 Hold；不默认跑所有 Mission 或完整 CPU/CUDA 回归。工程平行性/负载目标应先明确，不能修改现有 Foundation 判据制造 PASS。

本轮完成：源码与 URDF 结构检查、纯 USD 离线读取（无 AppLauncher/Physics）、惯性特征值及几何包围盒检查、历史 runtime metadata 核对、五份现存抓取 trial 的离线角度复算、文档链接及 `git diff --check`。未运行仿真、接触/恢复测试、实机测试或新动力学验收。

本地官方依据均为已安装 Isaac Sim 4.5：`extsPhysics/omni.usd.schema.physx/.../PhysxSchema/resources/schema.usda` 的 mimic 等式、`extsPhysics/omni.physx.tests/.../PhysxMimicJointAPI.py::predictMimicJointComplianceOutcome`、`extsPhysics/omni.kit.property.physx/.../widgets.py` 的 compliance 属性说明，以及 USD `usdPhysics/resources/generatedSchema.usda` 的 Drive 定义。历史完整 tensor 审计已从 `/home/xiangchen/isaac/project_archives/mobile_manipulator_pre_v1.0_generated_20261003.tar.zst` 只读流式读取；对应成员为 `generated/beta3b/g1_baseline/runtime_metadata.json` 和 `generated/beta3_finalization/beta3/runtime_metadata.json`，两个成员的 SHA-256 均与归档 manifest 匹配。归档政策见 [v1.0 记录](../version_log/V1_0_RELEASE.md)，当前关键摘要仍在 [Beta3 acceptance](../../generated/beta3_acceptance.json)。
