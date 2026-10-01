# C3.8 机械臂 Cartesian 人工遥控

人工探索构型使用 Numpad；底盘原键盘映射不变，无 BASE/ARM 模式切换。

| 实体键 | Isaac key code | 操作 |
| --- | --- | --- |
| Num8 / Num2 | NUMPAD_8 / NUMPAD_2 | +X / -X |
| Num4 / Num6 | NUMPAD_4 / NUMPAD_6 | +Y / -Y |
| Num9 / Num3 | NUMPAD_9 / NUMPAD_3 | +Z / -Z |
| Num5 | NUMPAD_5 | ARM RECOVER / HOLD |

主键区 KEY_8 与 NUMPAD_8 不同。要求 Num Lock ON；本机实体测试中 OFF 的七个键也均能触发，当前物理 NUMPAD_* 路径不按 Num Lock modifier 屏蔽；第一版统一按 ON 操作，不建立 navigation translation layer。Num7/1/0/./+/-/Enter 保留。

## 控制链与 frame

KEY_PRESS 加入 held 集合，KEY_RELEASE 删除，忽略 KEY_REPEAT。每步生成 velocity × dt，默认 0.03 m/s，组合向量 norm limit，不建立速度档位。永久默认值由 `ArmControlCfg.arm_cartesian_teleop_speed_m_s` 配置；GUI `--arm-cartesian-speed VALUE` 可单次覆盖，要求有限正数，启动日志与 evidence 记录实际配置值。修改配置后需重启 GUI。相对当前 xarm_link_base：+X 前、+Y 左、+Z 上；底盘移动后仍以随动的 arm-base frame 解释。目标与 FK/Jacobian 都表达在同一 arm-base frame。EE 是已有 grasp 的 xarm_xarm_gripper_base_link，不是相机 optical frame。

速度参数只调整请求 Cartesian velocity，不提高关节命令速度或改变 tracking/contact safety。较高请求速度可能触发 IK reject；C3.8 的实机键盘仿真验收速度为 0.03 m/s，其他速度未做相同完整验收。

进入 jog 读取实际 q，复用共享 URDF FK/Jacobian 获取 EE pose，固定 orientation；Isaac Lab DifferentialIKController（pose、absolute、DLS）使用上一条已接受的 q command 的 FK/Jacobian 推进轨迹，实际 EE pose 用于目标同步与独立 tracking safety；进入 jog 时捕获已稳定的 command/actual pose 静态偏差，在 IK backend 中保留该偏差，避免把已有重力跟踪偏差瞬间变成启动位移（伸展测试测得 5.35 mm）。Cartesian 逻辑 position/orientation target 仍从当前实际 EE 同步，偏差在下一次同步/接管时重新建立；每步输出六轴绝对 rad，经 finite、joint limits、joint order 和异常 step 校验后交给现有 ArmTargetState/position target backend。相邻关节命令沿用 development_motion_speed_rad_s × dt 的变化上限，避免直接把测量响应中的振荡反馈成突变目标。Frozen Common Action 仍为 q_cmd[6]，xarm_joint1…6。Cartesian teleop 不等于 RL action。

## 同步与恢复

普通松开所有 jog 键停止推进，hold 最后一条已接受 q target，重新同步实际 EE，避免每次松键都把跟踪误差重新设为驱动目标；焦点切换、pause、stop 清除 held。外部 arm target/home 和 mission 的 MOVING 状态接管时清除 held，持续同步实际 EE；其完成后重新按键才进入 jog。scene reset 清除 error。

Num5 高优先级：清 held、取消 Cartesian target 与 motion intent、清 teleop error latch、读取实际 q 并建立新 hold target，重新同步当前 EE。Num5 按住时不接受方向 PRESS。不 reset base、target、table、occluder、camera、elapsed state、gripper 或 scene，不回 home。R 保留 whole scene reset。

## 拒绝与接触

非有限/限位/异常输出，或位置 tracking error 超过 1 cm、orientation tracking error 超过 0.05 rad 时打印 ARM TELEOP IK REJECT，hold actual q，清 held 并同步 actual EE；需 Num5 恢复。单步相对 actual q 和上一步 command 的最大变化不得超过 0.04 rad（异常检测阈值，非 RL action limit）。

复用 ContactObservation active pairs，arm_table、gripper_table（含 slab/leg）、arm_occluder、gripper_occluder 在 jog 中触发 ARM TELEOP COLLISION STOP：contact 后、下一 physics step 前写 actual q hold，清 held 与目标累计，设 collision latch。合法 finger-target 不触发。Num5 不清 ContactObservation 的 active contact；如果下一 jog 仍存在 unsafe contact，再次停止。不实现自动 retreat、projection、sliding 或 predictive collision avoidance。

## 边界与证据

GENERAL ARM SELF-COLLISION 继续 DEFERRED，不改 physics、模型或 actuator。未实现 RPY、tool-frame、joint jog、自动 grasp planning、RL action redesign 或 RL training。

GUI 每次运行写 generated/evidence/arm_cartesian_teleop/<run_id>/summary.json：配置、初始实际 q/FK pose、键盘事件、jog 实际位移/orientation error 和 stop/recover 事件。该文件不自动宣称 C3.8 PASS；实体键盘 ON/OFF、低速实接触、Arm-only 恢复以及 Mission 01/02 必须另外完成验收。

## C3.8 稳定性修正

首次人工测试出现末端晃动与提前 tracking reject，未通过验收，失败日志保留。空旷伸展构型的 fixed-q hold 峰峰值小于 0.001 mm，说明该测试中的固定目标本身稳定；原 jog 将已稳定的 command pose 重置为实际 pose，引入约 5.35 mm 的启动突变。修正后保留进入 jog 时的 command/actual 静态偏差、从 accepted q command 推进 DLS、按现有开发速度约束相邻命令，普通松键保持最后 accepted q。相同构型 Num3 连续一秒实际下降 29.82 mm，释放后末端峰峰值约 0.376 mm。错误/碰撞/Num5 仍使用实际 q hold，不改变其语义。

Num5 是恢复输入并 hold，不能自动解除几何接触或抬离桌面；contact 仍 active 时新 jog 会再次 stop。重复 Num5 不是脱离接触策略。第一版不推断 retreat 方向，也不自动执行 home/lift。

## 最终验收

C3.8 PASS。证据目录：`generated/evidence/arm_cartesian_teleop/20261001_095233_817088/`，`acceptance.json` 汇总自动诊断、实体键盘与低速桌面接触反馈、Mission 01/02 回归及失败历史，`runtime.log` 保存 GUI 事件。六轴方向和斜向每次连续一秒，单轴实际位移约 30 mm，斜向 X/Y 各约 21.3 mm；最大 orientation tracking error 约 0.121°。不可达 +Z 请求触发 IK reject 后实际 q hold，Num5 恢复；非有限、形状和 joint-limit 输出另做故障注入验证。

实体桌面接触为 right finger 与 Table/Top，分类 gripper_table/slab（gripper_table_slab）；用户确认下降平稳、首次接触停止、Num5 稳定 hold。恢复前后 base、target、gripper、camera epoch/frame/time、elapsed steps 和 reset count 均保持；静态 table/occluder 无 reset。Camera preview 人工确认正常，自动 mount/FK 审计通过。

Mission 01 前两次因焦点安全清除底盘到位指令而 BASE_UNREACHABLE，未执行抓取，失败报告保留；最终重测 PASS。Mission 02 在用户重新按 i 恢复到位后 PASS，仍由原 safety guard 截停，真实夹指接触/抬升与 620 个新 RGB-D 帧随动检查通过。未更改底盘键位、runtime base safety、Common Action 或 Foundation 参数。验收后唯一 Isaac GUI 已正常停止。
