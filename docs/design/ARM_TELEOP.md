# C3.8 / C3.9 机械臂 Cartesian 与 Gripper 人工遥控

人工探索构型使用 Numpad；底盘原键盘映射不变，无 BASE/ARM 模式切换。S 只切换 Arm Numpad 子模式 XYZ / RPY，初始 XYZ。已检查 S 没有既有正式功能；M 属于底盘后退加转向（Shift+M 为后退加横移），因此不用 M 切换。

| 实体键 | Isaac key code | XYZ | RPY |
| --- | --- | --- | --- |
| Num8 / Num2 | NUMPAD_8 / NUMPAD_2 | +X / -X | +Pitch / -Pitch |
| Num4 / Num6 | NUMPAD_4 / NUMPAD_6 | +Y / -Y | +Yaw / -Yaw |
| Num9 / Num3 | NUMPAD_9 / NUMPAD_3 | +Z / -Z | +Roll / -Roll |
| Num5 | NUMPAD_5 | ARM RECOVER / HOLD | 同左 |
| Num0 | NUMPAD_0（80） | Gripper close，g_cmd=0 | 同左 |
| Num. | NUMPAD_DEL（90） | Gripper open，g_cmd=1 | 同左 |
| S | S（37） | 切至 RPY | 切至 XYZ |

主键区 KEY_8 与 NUMPAD_8 不同；KEY_0（7）与 NUMPAD_0（80）不同；普通 PERIOD（5）与 NUMPAD_DEL（90）不同。名称与数值来自本机 Isaac Sim 4.5 的 carb.input，不假定 NUMPAD_DECIMAL 存在。推荐 Num Lock ON；C3.8 本机实体测试中 OFF 的七个键也均能触发，当前物理 NUMPAD_* 路径不按 Num Lock modifier 屏蔽，不建立 navigation translation layer。Num7/1/+/-/Enter 保留。

## 控制链与 frame

KEY_PRESS 加入 held 集合，KEY_RELEASE 删除，忽略 KEY_REPEAT。XYZ 每步生成 velocity × dt，当前配置默认 0.10 m/s（C3.8 验收时 0.03 m/s），组合向量 norm limit，不建立速度档位。永久默认值由 `ArmControlCfg.arm_cartesian_teleop_speed_m_s` 配置；GUI `--arm-cartesian-speed VALUE` 可单次覆盖，要求有限正数，启动日志与 evidence 记录实际配置值。修改配置后需重启 GUI。相对当前 xarm_link_base：+X 前、+Y 左、+Z 上；底盘移动后仍以随动的 arm-base frame 解释。目标与 FK/Jacobian 都表达在同一 arm-base frame。EE 是已有 grasp 的 xarm_xarm_gripper_base_link，不是相机 optical frame。

RPY 名称对应 arm-base 固定轴：Roll 绕 +X、Pitch 绕 +Y、Yaw 绕 +Z；XYZ 保持 orientation，RPY 保持 position。内部目标为 SciPy Rotation（quaternion/matrix），不累计 Euler angle。按键形成 omega=[roll_rate,pitch_rate,yaw_rate]，归一化使其 norm 不超过独立 angular speed。每步 `R_new = Rotation.from_rotvec(omega*dt) * R_target`，即 Delta_R_base 左乘；不是 tool/camera/world frame。SciPy quaternion 为 xyzw，传给 Isaac Lab 时明确转换为 wxyz。

独立角速度配置 `arm_cartesian_teleop_angular_speed_rad_s` 当前默认 radians(30)，约 0.523599 rad/s（C3.9 验收时 10 deg/s）；CLI `--arm-cartesian-angular-speed-deg-s 10` 可显式设置低速，输入 deg/s，在启动仿真前转换成 rad/s。与 m/s 线速度无关。默认值历史与当前 device/配置来源见 [CONFIGURATION.md](CONFIGURATION.md)。

速度参数只调整请求 Cartesian velocity，不提高关节命令速度或改变 tracking/contact safety。较高请求速度可能触发 IK reject；C3.8 的实机键盘仿真验收速度为 0.03 m/s，其他速度未做相同完整验收。

进入 jog 读取实际 q，复用共享 URDF FK/Jacobian 获取 EE pose，固定 orientation；Isaac Lab DifferentialIKController（pose、absolute、DLS）使用上一条已接受的 q command 的 FK/Jacobian 推进轨迹，实际 EE pose 用于目标同步与独立 tracking safety；进入 jog 时捕获已稳定的 command/actual pose 静态偏差，在 IK backend 中保留该偏差，避免把已有重力跟踪偏差瞬间变成启动位移（伸展测试测得 5.35 mm）。Cartesian 逻辑 position/orientation target 仍从当前实际 EE 同步，偏差在下一次同步/接管时重新建立；每步输出六轴绝对 rad，经 finite、joint limits、joint order 和异常 step 校验后交给现有 ArmTargetState/position target backend。相邻关节命令沿用 development_motion_speed_rad_s × dt 的变化上限，避免直接把测量响应中的振荡反馈成突变目标。Frozen Common Action 仍为 q_cmd[6]，xarm_joint1…6。Cartesian teleop 不等于 RL action。

## 同步与恢复

普通松开所有 jog 键停止推进，hold 最后一条已接受 q target，重新同步实际 EE，避免每次松键都把跟踪误差重新设为驱动目标；焦点切换、pause、stop 清除 held。外部 arm target/home 和 mission 的 MOVING 状态接管时清除 held，持续同步实际 EE；其完成后重新按键才进入 jog。scene reset 清除 error。

S 采用 PRESS-edge：清六个 Arm 方向 held，同步当前 actual EE position/orientation，切换 XYZ/RPY；不改变 actual q 或 accepted q command，不清安全 latch，也不影响 Base/Gripper/Camera/scene。重新按方向键才能继续。Num5 高优先级：清 held 和 Cartesian intent，向共享 ContactSafety 请求恢复。CONTACT_HOLD/RECOVERY_PENDING 下保持首次停止时固定 target，不重采样 actual q，也不清真实 contact；持续接触时不放行普通运动。全部危险接触连续消失 0.5 s（无丢采样）后，再次 Num5 人工确认才解锁。NORMAL 下取消插值、保持 accepted q；连续 Num5 不改写 target。不切换模式，不重置 Base/Scene/Camera/Target；R 才是 whole-scene Reset。Safety-1 不提供接触中的受检退离。

Num0/Num. 采用 PRESS-edge only，忽略 OS KEY_REPEAT，也忽略未 RELEASE 的重复 PRESS。handler 只写一个待处理 Gripper target，GUI 主线程与已有 runtime command 共用 GripperTarget.set_target/apply 路径；不通过 subprocess/shell 调用 CLI。不清除 Base/Arm held，不 reset pose target，不切模式。Frozen Gripper Common Action 仍为 g_cmd∈[0,1]，0 closed、1 open；Gripper driver 与 PhysX mimic 后端不变。

## 拒绝与接触

非有限/限位/异常输出，或位置 tracking error 超过 1 cm、orientation tracking error 超过 0.05 rad 时打印 ARM TELEOP IK REJECT，hold actual q，清 held 并同步 actual EE；需 Num5 恢复。单步相对 actual q 和上一步 command 的最大变化不得超过 0.04 rad（异常检测阈值，非 RL action limit）。

Contact stop 已迁移到 GUI 共享执行层，独立于 Teleop.active，覆盖 Keyboard、Runtime、Home/Observation 和 Mission。Safety-2A 依据实体角色判定：Arm/Gripper 对 Fixture（含桌板/桌腿）、未知外部实体及非支撑 Ground 的危险接触取消 Arm trajectory，清 held，并仅建立一次 actual-q Hold，同时冻结 Gripper driver；重复 stop/Num5 不改写该 target。Robot-Object 接触保留物理作用而不触发共享停止，Target 与蓝色 Occluder 均声明为 Object。CPU/CUDA 使用相同共享状态，详细解锁、队列隔离和任务失败语义见 [COLLISION_WORKSPACE.md](COLLISION_WORKSPACE.md)。

## 边界与证据

GENERAL ARM SELF-COLLISION 继续 DEFERRED，不改 physics、模型或 actuator。未实现 tool-frame、joint jog、自动 grasp planning、C4 reposition、RL action redesign、reward 或 RL training。Cartesian XYZ/RPY 是人工探索工具，Frozen Arm Common Action 仍为六轴 absolute rad，并非未来 RL Arm Action。

GUI 每次运行写 generated/evidence/arm_orientation_teleop/<run_id>/summary.json：两模式 mapping、独立速度、初始实际 q/FK pose、键盘事件、jog 实际位移/base-frame rotation vector 和 stop/recover/gripper 事件。该文件不自动宣称 PASS；实体键盘 ON/OFF、低速实接触、Arm-only 恢复以及 Mission 01/02 必须另外完成验收。历史 C3.8 evidence 保留在 arm_cartesian_teleop 目录。

## C3.8 稳定性修正（历史行为，当前恢复语义以 Safety-1 为准）

首次人工测试出现末端晃动与提前 tracking reject，未通过验收，失败日志保留。空旷伸展构型的 fixed-q hold 峰峰值小于 0.001 mm，说明该测试中的固定目标本身稳定；原 jog 将已稳定的 command pose 重置为实际 pose，引入约 5.35 mm 的启动突变。修正后保留进入 jog 时的 command/actual 静态偏差、从 accepted q command 推进 DLS、按现有开发速度约束相邻命令，普通松键保持最后 accepted q。相同构型 Num3 连续一秒实际下降 29.82 mm，释放后末端峰峰值约 0.376 mm。错误/碰撞/Num5 仍使用实际 q hold，不改变其语义。

Num5 是恢复输入并 hold，不能自动解除几何接触或抬离桌面；contact 仍 active 时新 jog 会再次 stop。重复 Num5 不是脱离接触策略。第一版不推断 retreat 方向，也不自动执行 home/lift。

## C3.8 历史验收

C3.8 PASS。证据目录：`generated/evidence/arm_cartesian_teleop/20261001_095233_817088/`，`acceptance.json` 汇总自动诊断、实体键盘与低速桌面接触反馈、Mission 01/02 回归及失败历史，`runtime.log` 保存 GUI 事件。六轴方向和斜向每次连续一秒，单轴实际位移约 30 mm，斜向 X/Y 各约 21.3 mm；最大 orientation tracking error 约 0.121°。不可达 +Z 请求触发 IK reject 后实际 q hold，Num5 恢复；非有限、形状和 joint-limit 输出另做故障注入验证。

实体桌面接触为 right finger 与 Table/Top，分类 gripper_table/slab（gripper_table_slab）；用户确认下降平稳、首次接触停止、Num5 稳定 hold。恢复前后 base、target、gripper、camera epoch/frame/time、elapsed steps 和 reset count 均保持；静态 table/occluder 无 reset。Camera preview 人工确认正常，自动 mount/FK 审计通过。

Mission 01 前两次因焦点安全清除底盘到位指令而 BASE_UNREACHABLE，未执行抓取，失败报告保留；最终重测 PASS。Mission 02 在用户重新按 i 恢复到位后 PASS，仍由原 safety guard 截停，真实夹指接触/抬升与 620 个新 RGB-D 帧随动检查通过。未更改底盘键位、runtime base safety、Common Action 或 Foundation 参数。验收后唯一 Isaac GUI 已正常停止。

## C3.9 验收

C3.9 PASS。最终汇总：`generated/evidence/arm_orientation_teleop/20261001_133424_300325/acceptance.json`；同目录保存 summary、runtime、人工反馈及 Mission 01/02 日志。各自动测试与接触测试来源在 acceptance 中单独记录，没有覆盖失败报告。

以 0.03 m/s、10 deg/s 验收。每个 RPY 单轴 jog 持续 120 步（1 秒仿真时间）：Roll 实际 +10.019°/-10.019°，Pitch +10.017°/-10.011°，Yaw +10.033°/-10.034°；方向正确，无明显耦合。Pitch+Yaw 请求各 7.071°，实际约 7.054°/7.126°；请求 angular norm 为 10 deg/s，含释放后一步的 1.0083 秒测量窗内平均实际角速度约 9.944 deg/s。RPY 最大 arm-base position drift 约 0.346 mm。XYZ↔RPY 切换关节命令 jump 为 0，随后 0.25 秒的位置漂移不超过 0.126 mm。

Num0/Num. 在两模式均正常 close/open，未 RELEASE 的重复 PRESS 与 KEY_REPEAT 不重复设置 target。Closed Gripper 的 Num5 前后 target/state 保持；S/Num5/Gripper keys 不清 Base held；Base+XYZ/RPY+Gripper 同时输入通过。用户实体确认全部正常，OFF 时 Num0/Num. 也有效；推荐 ON，不新增 OFF 转换层。Camera preview 人工确认正常，自动 2063 个新帧 mount 随动审计通过。

空旷持续 Pitch 请求实际触发 joint4 下限拒绝；补测拒绝瞬间实际 q→hold，30 步后最大关节漂移约 0.00518 rad，Num5 可恢复，S 不绕过 latch。NaN/shape/joint-limit 输出保护复用 XYZ 回归中的故障注入检查。低速接触 right finger↔Table/Top，分类 gripper_table/slab；用户确认首次接触停止与 Num5 稳定 hold，非 Arm 状态保持。Gripper CLI 0/1、Arm CLI home/observation、R reset、Mission 01/02 与 occlusion40_wide 均通过；回归保留人工焦点/底盘到位辅助。最终运行无 crash/NaN/PhysX explosion，唯一 GUI 已关闭。

三次初版诊断中断已保留：起始 Camera 帧重复审计、连续 Num5 后未等待重力跟踪稳定就做 live jog、拒绝时将 physics 前后 q 要求完全相等。分别修正诊断采样/测试准备/比较时点，未放宽控制安全条件或修改 Foundation。切换模式时不产生命令跳变；Num5 后的实际-q hold 仍可能有正常重力跟踪过渡，稳定后再进行精细 jog。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](../version_log/V1_0_RELEASE.md)。
