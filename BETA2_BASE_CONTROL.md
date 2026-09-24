# v0.2-beta2：平面底盘速度接口

**正式状态：v0.2-beta2 PASS。** 已应用正式 scene/contact abstraction，10项独立初始化完整回归及全部附加阶段通过；最终数据见文末。

**第一次 beta2 结论（历史）：接口已实现，整体验收 FAIL，原因是纯 ±yaw 指令几乎不能让底盘转动。** 零指令、±x、±y、90° 朝向下的坐标转换、组合指令与软件 clamp 已完成测试。没有为消除失败修改资产、摩擦或执行器。

本轮基于 `e7c3524` / `v0.2-beta1`，仍在 `control-v0.2-beta` 分支。alpha/beta1 的 USD、URDF 和机器人配置均保留，前后哈希一致。

下文至“正式 contact abstraction”之前保留第一次失败记录；本轮正式配置与最终状态见文末。

## 模型定位与接口

当前实现是 **Nominal ideal planar velocity controller**，名义映射为输入速度直接成为写入目标，不包含轮速、PID、增益、deadzone、加速度限制、lag、delay 或 noise。

```text
body-frame [vx, vy, wz]，单位 [m/s, m/s, rad/s]
→ 可选 simulation safety clamp
→ 按当前 yaw 转到 world frame
→ Articulation.write_root_velocity_to_sim()
→ PhysX 接触/约束求解
→ 实际速度（不一定等于写入目标）
```

它用于建立 command interface、coordinate semantics、Isaac Lab integration 和验证 basic physical stability。**接口写入正确不等于实际运动已全部通过验收**；当前纯 yaw 是明确反例。它尚未保证 real chassis velocity matching、real lateral efficiency、real deadzone、real acceleration、real lag/delay/noise。这些属于后续 real-base identification / sim-to-real calibration；本轮没有拿 STM32 限幅或 teleop 经验做标定。

模块：[mobile_manipulator/control/planar_base.py](mobile_manipulator/control/planar_base.py)。包含 `PlanarBaseController` 和 `PlanarBaseControllerCfg`。测试入口：[scripts/test_planar_base_control.py](scripts/test_planar_base_control.py)。没有加入 RL ActionTerm 或环境框架。

```python
controller = PlanarBaseController(
    robot, PlanarBaseControllerCfg(max_vx=0.2, max_vy=0.2, max_wz=0.4)
)
# robot 是已初始化的 Isaac Lab Articulation
controller.apply([0.15, 0.10, 0.25])
robot.write_data_to_sim()  # 提交持续保持的 xArm joint targets
sim.step()
robot.update(1 / 120)     # 下一次 apply 必须读取新物理状态
```

支持一个 `[3]` 指令广播到机器人批次，或 `[num_instances,3]`。三个安全限幅默认均为 `None`；配置值只代表仿真/任务限制，不是真车极限。

## 怎样保留非平面动力学

本机 Isaac Lab v2.1.1 的 `root_vel_w` 对应 **root 质心的世界系速度**，与 `write_root_velocity_to_sim()` 匹配。root pose 记录的是 root link/actor 原点，两者参考点需区分。

控制器先复制当前六维速度，只替换索引 `[0,1,5]`，索引 `[2,3,4]` 的 `vz/wx/wy` 原样保留。官方 `isaaclab.utils.math.quat_apply_yaw()` 使用当前 wxyz 四元数的 yaw 部分转换水平速度；不把 roll/pitch 引入目标 vz，也不写 root pose。

日志对每步的“写入前速度”和“写入速度”做精确比较，**三个保留分量最大差全部为 0**。零指令落地阶段，写入前的 `|vz|/|wx|/|wy|` 最大分别约为 **0.654 m/s、0.0771 rad/s、0.2113 rad/s**，说明并非因为这些值一直为零而误通过。独立检查的 body→world 计算误差小于 `1e-6`。

测试间会一次性恢复初始姿态、速度和关节位置，再用零指令落地；这是试验准备，不是每步锁定姿态。测量期间只有速度写入，质量、接触、z、roll/pitch 仍由 PhysX 求解。

## 测试结果（2026-09-24）

同一 collisionfix asset、CPU physics、dt=1/120 s、performance/headless。xArm 始终保持 reset 后的初始位置，原 drive 未改。运行质量 **28.500002097 kg**，13 bodies、12 joints。

| 测试 | 时长 | 平均实际 body 速度（关注分量） | 实际位移 / yaw 变化 | 结论 |
| --- | ---: | --- | --- | --- |
| zero | 5 s | 接近零 | xy drift≈0.023 mm；yaw≈0.00010° | PASS |
| vx=+0.2 | 2 s | vx=+0.15643 m/s | world Δx=+0.32659 m，Δy=+0.00459 m | PASS |
| vx=-0.2 | 2 s | vx=-0.14999 m/s | world Δx=-0.29665 m，Δy=-0.00474 m | PASS |
| vy=+0.2 | 2 s | vy=+0.14727 m/s | world Δy=+0.29232 m，Δx=-0.00775 m | PASS |
| vy=-0.2 | 2 s | vy=-0.14737 m/s | world Δy=-0.29067 m，Δx=-0.00892 m | PASS |
| wz=+0.4 | 2 s | wz≈-0.00304 rad/s | yaw 仅 +0.0373°，应约 +45.84° | **FAIL** |
| wz=-0.4 | 2 s | wz≈+0.00340 rad/s | yaw 仅 -0.0292°，应约 -45.84° | **FAIL** |
| 初始 yaw≈90°，vx=+0.2 | 2 s | vx_body≈+0.15692 m/s | world Δx=-0.00133 m，Δy=+0.32556 m | 坐标语义 PASS |
| [0.15,0.10,0.25] | 3 s | [0.10993,0.06975,0.19541] | world Δxy=[0.24683,0.27547] m；yaw +32.01° | 基础运动 PASS |

正反平移后均有独立 2 s zero-command 停止段并通过。软件 clamp 单独设置 `[0.3,0.3,0.6]`，`[1,-1,2]` 正确得到 `[0.3,-0.3,0.6]`；只调用 `compute()`，不把超出首轮保守范围的速度送入物理。

**90° 测试的边界：** 由于纯 yaw 已失败，使用一次性“初始朝向=90°”并零指令落地，随后才测 body +x。第一步 world 目标约为 `[-0.000001,0.2,0]`，随后沿 world +y 移动。这验证了转换接口，**不证明控制器成功把车转到了 90°**。

物理步前已从 PhysX 直接读回，纯 yaw 的 ±0.4 写入值准确，最大写入/读回误差为 0；物理步后才接近零。结合“平移时能同时转动、原地转动受阻”，当前怀疑接触/摩擦约束对原地 yaw 的抑制，而不是命令符号或坐标转换错误。未做隔离实验，不能断言唯一原因就是摩擦。本轮没有删除碰撞、改摩擦、增加隐藏支撑或补偿 gain。

横移并未出现比纵向明显更差的稳定性：两者都有速度衰减，横向约为目标的 74%，纵向约 75%～78%。Cylinder 支撑没有阻止本轮横移，但不能把这种求解后的速度当作已标定的麦轮效率。平移伴随小 yaw 漂移：±x 约 +1.98°/+1.22°；±y 约 +3.05°/-2.26°，均已记录。

## 支撑、机械臂与日志

主测量阶段最大 roll **0.00323°**、pitch **1.01523°**。初次落地 z 变化 **28.219 mm**；动态阶段最大 z 变化 **3.306 mm**，出现在 90° 朝向的前进测试，该段最终 pitch≈1.006°、root z≈0.003014 m，不能描述为“绝对水平不动”。

每步采样均有四轮接触状态；90° 前进段出现 **10 次后轮与 `/World/Ground/geom` 的 CONTACT_LOST 事件**，但这些轮子与 `/World/Ground/collisionPlane` 的 CONTACT_PERSIST 仍然存在。不能把“至少一个地面 shape 仍接触”解释成所有接触对始终不变。最低轮底约 -0.010 mm。xArm 六关节整体最大偏差 **1.17159°**，小于 5° gate；无 arm-ground 接触报告。

**额外发现：地面接触报告同时出现 `Ground/geom` 和 `Ground/collisionPlane` 两个 shape。** 回查 alpha、beta1 日志也存在，非 beta2 新增。当前沿用了同一个 `GroundPlane` 创建方法，没有在本轮改变地面。两份地面接触是否叠加了约束/摩擦、是否与 yaw 受阻及 90° 前进时的轻微抬升有关，需下一阶段优先审计，不能把原因全部归于 wheel Cylinder。本轮只记录这项证据，不修改地面或机器人模型。

没有 NaN/Inf、PhysX Error/Fatal、invalid transform 或 solver/articulation error。仍有 alpha/beta1 已知的 `PxShape::getMaterialFromInternalFaceIndex` Warning 与 Kit Documents 目录 Error，完整日志单独分类。数值稳定与速度控制成功是两个判断；当前前者通过，纯 yaw 后者失败。

测试采用宽松的速度 sanity gate：被命令分量的平均实际/目标比在 0.5～1.5，方向正确，且通过支撑/姿态/arm hold 检查。它不是实车速度匹配标准。纯 yaw 的结果几乎为零，即使放宽幅值精度，也无法判为有效转动；本轮没有为了 PASS 改门限。

## 输出与复现

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python scripts/test_planar_base_control.py --headless > generated/beta2_base_control.log 2>&1
python scripts/summarize_beta2.py
```

脚本会在物理失稳或 ±x/±y 异常时停止；纯 yaw 若仅运动响应失败且支撑正常，会保留 FAIL 并继续其余安全诊断。实际本轮先在正向 yaw 处停止，随后用 `--remaining-diagnostics --console-log generated/beta2_remaining.log` 补齐测试，前一轮失败记录在 `generated/beta2_first_pass/`。没有重复覆盖 beta1 数据。

总表：[generated/beta2_acceptance.json](generated/beta2_acceptance.json)。各阶段 `beta2_<name>.json` / `beta2_<name>_trajectory.npz`，另有 `beta2_clamp.json` / NPZ。轨迹包括每步 command、clamped target、world target、写入前/写入后的六维速度、求解后速度、root xyz/quaternion/RPY、轮接触和 arm q。pose 与 arm q 为 N+1 帧，其余为 N 组对应物理步；dt 随文件保存。

**已建立可复用的 body-frame 指令写入接口，但不能宣布完整 planar base control 验收通过。建议先单独查清原地 yaw 的接触/摩擦响应，再将 beta2 标记为完成并进入 G2。** 本轮停止，没有开始 G2、camera、RL、task environment 或实车参数辨识。


## 正式 contact abstraction（2026-09-24）

过程保留：**第一次 beta2 pure yaw FAIL → contact diagnostic 确定 fixed-cylinder tangential friction 为主要原因 → 正式 contact abstraction + 完整独立回归**。诊断记录见 [BETA2_CONTACT_DIAGNOSTIC.md](BETA2_CONTACT_DIAGNOSTIC.md)，没有重跑已完成的因果实验。

当前正式模型是 **Nominal holonomic planar base model**，action semantics 为 body-frame `[vx, vy, wz]`，单位 `[m/s, m/s, rad/s]`。PlanarBaseController 不变，仍只更新 floating root COM 的 world vx/vy/wz，原样保留 vz/wx/wy；不写 pose、不锁轴、不配置 contact。

四个 fixed-cylinder support colliders 只承担 normal/gravity support、z dynamics、roll/pitch 和接触几何，不承担真实 mecanum planar traction。**wheel-ground effective tangential friction=0 是仿真抽象，不是实车摩擦系数估计。** 精确的 nominal velocity tracking 不能解释为真实底盘也会精确跟踪。

当前不包含 real command-to-speed calibration、lateral efficiency、physical deadzone、acceleration response、lag、delay、noise、wheel asymmetry、x/y response difference 或 cross coupling。未来这些归属于 **real-base identification + sim-to-real response model**，在 command → base response model 层建模，不能用 fixed-cylinder wheel friction 替代。

### Scene 配置与 runtime 验证

新增 `mobile_manipulator/scene/planar_support.py`，提供 `PlanarSupportCfg`、`configure_planar_support()` 和 `audit_planar_support()`。在 ground/robot spawn 后、`sim.reset()` 前调用配置；reset 后审计 PhysX 实际材质绑定。四轮 collider 路径由调用方明确传入，正式测试沿用按冻结 frame transform 定位支撑 Cylinder 的方式，不依赖导入编号猜测轮位。

本机 Isaac Sim 4.5 `GroundPlane.__init__()` 先 `addGroundPlane()` 创建 visual Mesh 和 Plane，随后用 `SingleGeometryPrim(..., collision=True)` 包装 `/geom`，使视觉 Mesh 也成为 collider。正式配置遍历 Ground collision prim，保留唯一 native Plane，设置其他 ground collider `physics:collisionEnabled=false`。`/World/Ground/geom` 的视觉几何保留；没有删除 Ground，也没有修改 SDK。

四轮共享专用 runtime physics material `/World/Materials/PlanarWheelSupport`：static=0、dynamic=0、restitution=0、friction combine=`min`、restitution combine=`average`。其他 robot collider 不改。Ground 继续使用 runtime scene default static/dynamic=0.5、restitution=0、combine=`average`。PhysX 选择优先级较高的 `min`，所以 pair=0，而不是 average 得到的0.25；规则见 [PhysX PxCombineMode](https://nvidia-omniverse.github.io/PhysX/physx/5.1.0/_build/physx/latest/struct_px_combine_mode.html)。

每个独立初始化的 trial 均记录：ground prim path/type/collisionEnabled、PhysX shape/actor 统计、接触报告 collider/actor/stage handles、实际材质路径、shape material tensors、contact material IDs 对应路径和计算出的 pair static/dynamic friction；逐步采样 normal impulse 与 friction-anchor impulse。有效 pair 值由 PhysX 实际绑定加合成规则计算，API 未提供直接 pair-mu getter；切向冲量为零提供独立行为证据。禁用的 Mesh 可能仍计入 PhysX 注册 shape/actor 统计，因此实际物理地面数以启用配置与运行时接触身份共同验收，不能误把注册数当作活跃接触数。

```python
from mobile_manipulator.scene import configure_planar_support, audit_planar_support
# ground + robot 已创建；wheel_paths 为四轮名称到 support collider path 的映射
configure_planar_support(sim.stage, wheel_paths)
sim.reset()
contact_audit = audit_planar_support(sim.stage, wheel_paths)
```

### 正式回归与门限

```bash
conda activate env_isaaclab
python scripts/run_beta2_regression.py
# 离线重新核对完整日志、轨迹、hash 与各 gate：
python scripts/summarize_beta2.py
```

runner 串行启动10个独立 Python/SimulationApp/SimulationContext：zero、±x、±y、±yaw、90° body +x、combined、clamp。每项从全新物理场景开始，运动项先独立落地，随后测量及 zero stop；不存在跨项物理状态沿用。CPU physics、dt=1/120 s，保持 beta1 原 xArm position targets/drive 参数。只测试保守命令，不测试实车最大速度。clamp 只调用 `compute()`，不将大输入写入物理。

正式 nominal gate：平均实际 body 三分量相对指令的绝对误差小于 `[0.005 m/s, 0.005 m/s, 0.008 rad/s]`；pure yaw 2 s 角度误差<0.02 rad、xy漂移<0.02 m；±x/±y 正交位移<0.01 m、yaw漂移<0.02 rad。zero/stop 沿用末1 s xy位移<0.02 m、yaw变化<3°。四轮测量期间接触覆盖率必须100%，平均末1 s法向冲量接近 `mass*g*dt`（差<0.05 N·s），最大切向冲量<1e-9 N·s。沿用姿态、穿地、持续弹跳、arm hold<5°等物理门限，并离线验证所有 settle/stop/turn 阶段；任何缺项、子进程失败、hash变化、日志物理错误或contact gate失败都不能标记PASS。

90° 测试在本轮通过 +0.4 rad/s 指令先转约90°、zero stop，再 body vx=+0.2；不再用90° pose初始化代替转动。NPZ包含逐步target、pre-step直接读回、post-step实际速度、pose/RPY、轮接触、冲量、非平面分量及arm q，继续被Git忽略。详细记录放在 `generated/beta2_formal/`；汇总仍为 `generated/beta2_acceptance.json`，第一次验收JSON另存 `generated/beta2_formal/previous_acceptance.json`，原旧阶段文件与诊断数据保留。

### 正式完整回归结果：PASS

10个独立simulation进程均正常退出（exit=0），离线逐步坐标转换、非平面分量保留、轮接触事件重建、完整退出日志和冻结hash复核通过。`generated/beta2_acceptance.json` 最终 `pass_test=true`。

| 测试 | 平均实际 body 速度（关注分量） | 位移/姿态 | 结果 |
| --- | --- | --- | --- |
| zero，5 s | mean vx/vy/wz≈0 | root xy总位移=8.355 mm，末1 s=1.658 mm；Δyaw=-0.07184° | PASS |
| +x，2 s | [+0.20000003, +0.00000045, +0.00000034] | world Δxy=[+0.396786, -0.001089] m；Δyaw=-0.000566 rad | PASS |
| −x，2 s | [-0.19999997, -0.00000049, +0.00000033] | world Δxy=[-0.403213, -0.000543] m；Δyaw=-0.000566 rad | PASS |
| +y，2 s | [-0.00000047, +0.19999998, +0.00000034] | world Δxy=[-0.002941, +0.399184] m；Δyaw=-0.000566 rad | PASS |
| −y，2 s | [+0.00000048, -0.20000002, +0.00000034] | world Δxy=[-0.003486, -0.400816] m；Δyaw=-0.000566 rad | PASS |
| +yaw，2 s | wz=+0.39985332 rad/s | Δyaw=+0.79929668 rad / +45.79633°；root xy drift=14.897 mm | PASS |
| −yaw，2 s | wz=-0.39984756 rad/s | Δyaw=-0.80013230 rad / -45.84420°；root xy drift=13.641 mm | PASS |
| 90° 后 body +x，2 s | [+0.20000004, +0.00000051, +0.00000035] | world Δxy=[+0.002088, +0.396783] m；Δyaw=-0.000610 rad | PASS |
| combined，3 s | [+0.15022980, +0.09969762, +0.24991165] | world Δxy=[+0.303812, +0.418273] m；Δyaw=+0.748976 rad | PASS |
| configurable clamp | `[1,-1,2] → [0.3,-0.3,0.6]` | compute-only；不写物理；不代表实车最大速度 | PASS |

±yaw target/pre-step readback 分别为±0.4 / ±0.40000007 rad/s，写入/直接读回最大误差=0。正向post-step wz范围 `[0.39973795,0.39996535]`，负向 `[-0.40000504,-0.39978167]` rad/s，均无被solver压至零的现象。预期2 s yaw为±0.8 rad，实际符合gate。所有逐步数据保存在NPZ；表中root xy drift是root link原点的位移，不能用近零root COM线速度推断其严格为零。

zero有小量持续root xy位移（末1 s约1.66 mm），如实记录并符合原稳定性门限；不声称严格位置保持。±x/y平均速度近乎精确而位移不严格等于command×time，也保留上述实际结果，不以速度记录替代pose实测。

90°测试的测量起始yaw=**89.83362253°**，由yaw指令达到；之后body +x主要产生world +y位移。combined平均实际 `[0.15022980,0.09969762,0.24991165]`，符合nominal gate。

每项runtime确认：`/World/Ground/geom` 是Mesh、collisionEnabled=false，视觉保留；`/World/Ground/collisionPlane` 是Plane、collisionEnabled=true，**physical ground collider count=1**。本轮各独立stage接触报告Plane collider handle=51201、actor handle=51201、actor path=`/World/Ground/collisionPlane`、stage_id=9223001；这些数值可在不同进程重复，不是全局唯一C++指针。没有来自geom的接触。注册统计仍为2个static rigids、1个triangle mesh、1个plane，与“禁用mesh仍注册”一致。

四个wheel的PhysX实际材质路径均为 `/World/Materials/PlanarWheelSupport`，ground为 `/physicsScene/defaultMaterial`；contact material IDs与这些路径一致；shape material tensor中恰有四个 `[0,0,0]`，其他shape保持 `[0.5,0.5,0]`。每项effective pair static=0、dynamic=0，combine=min。所有阶段最大friction-anchor impulse=0；落地后四轮接触覆盖率100%，末1 s平均法向冲量约 **2.32988 N·s/step**，匹配28.500002097 kg的重力支撑。零切向摩擦没有取消法向支撑。

全程（含各项落地）最大roll=**0.000456056°**，pitch=**0.005910472°**；最大z变化=**30.271888 mm**，来自初始30 mm placement落地。settle之后所有运动/停止阶段最大z变化=**0.000238419 mm**；主测量root z约−0.000264 m。无倾覆、持续弹跳或solver instability。xArm六关节全程最大joint deviation=**1.182976842°**（<5°）。

每步vz/wx/wy写入前后差严格为0；zero落地期间它们的绝对最大值分别约 **0.654 m/s、0.02950 rad/s、0.26434 rad/s**，证明保留的是非零PhysX自由响应，而非把三分量锁死。scene配置仅更改ground collision enable和四轮physics material，没有锁轴、root pose控制或质量/惯量覆盖。

完整10份退出日志无NaN/Inf、PhysX Error/Fatal、PhysX warning、invalid transform、solver/articulation error；仍存在既有Kit Documents目录创建Error，每个进程1条，单独分类，不属于物理错误。冻结校验覆盖18个文件：所有USD/依赖层、v0.2 URDF、beta1 robot cfg/test以及PlanarBaseController，修改前后SHA-256完全一致；原beta2基线中的保护hash也一致。精确hash保存在验收JSON。

**正式结论：v0.2-beta2 PASS，可以准备 `v0.2-beta2` Git tag。** 本轮没有创建tag或开始beta3、camera、ROS2、task、RL、real calibration。
