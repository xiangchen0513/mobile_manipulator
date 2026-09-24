# v0.2-beta2：平面底盘速度接口

**当前结论：接口已实现，整体验收 FAIL，原因是纯 ±yaw 指令几乎不能让底盘转动。** 零指令、±x、±y、90° 朝向下的坐标转换、组合指令与软件 clamp 已完成测试。没有为消除失败修改资产、摩擦或执行器。

本轮基于 `e7c3524` / `v0.2-beta1`，仍在 `control-v0.2-beta` 分支。alpha/beta1 的 USD、URDF 和机器人配置均保留，前后哈希一致。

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
