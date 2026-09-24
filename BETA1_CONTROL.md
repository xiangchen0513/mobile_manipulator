# v0.2-beta1：给已验收模型接上标准位置指令

alpha 解决的是“机器人有合理的重量、碰撞，并能站住”。beta1 在同一份资产外面增加 **Isaac Lab 机器人配置和关节目标接口**：

```text
不变的 collisionfix.usd（身体、关节、碰撞、已有 drive）
             ↓ ArticulationCfg 描述如何加载及使用哪些 actuator
      Isaac Lab Articulation（运行中的机器人对象）
             ↑ q_cmd = [q1, q2, q3, q4, q5, q6]，绝对角度，rad
```

没有重新导入 URDF，也没有调整质量、惯量、碰撞或 PD 参数。alpha 的 `v0.2-alpha` tag 保留；本轮在 `control-v0.2-beta` 分支开发。

## 代码放在哪里

| 用途 | 文件 |
| --- | --- |
| 可复用机器人配置 `MOBILE_MANIPULATOR_CFG` | [mobile_manipulator/assets/mobile_manipulator_cfg.py](mobile_manipulator/assets/mobile_manipulator_cfg.py) |
| 位置控制和分阶段验收 | [scripts/test_arm_position_control.py](scripts/test_arm_position_control.py) |
| URDF / 官方速度限位 / 接口源码审计 | [scripts/audit_beta1_sources.py](scripts/audit_beta1_sources.py) |
| 指标计算、完整日志复核 | `scripts/beta1_metrics.py`、`scripts/summarize_beta1.py` |

旧 `import_usd.py`、`check_static_stability.py` 仍负责建模/alpha 调试。新控制不再直接创建 PhysX articulation view。底层 view 仅用来**读取**质量和驱动参数作对照。

## 驱动为什么没有填 625、1

本机 Lab 的 `ImplicitActuatorCfg` 支持 `stiffness=None`、`damping=None`。`actuator_base.py` 将 `None` 解析为已加载 USD 的运行时值，`articulation.py` 再原样写入 PhysX。`effort_limit_sim`、`velocity_limit_sim` 同样继承，没有使用旧的 `velocity_limit` 字段。

| 六个 xArm joints | alpha runtime | beta1 runtime |
| --- | --- | --- |
| stiffness，各关节 | 35809.86328125 | 相同 |
| damping，各关节 | 57.29578018 | 相同 |
| effort/maxForce，joint1→6 | 50, 50, 32, 32, 32, 20 | 相同 |
| drive type | acceleration | 保留 |

USD angular target 用 **degree**，Lab 的关节状态和目标用 **rad**。本机实测的 runtime gains 分别约为 `625 × 180/π` 和 `1 × 180/π`。因此不能把 USD 文本里的 625、1 直接填入 Lab 当作等价参数。这里保留 acceleration drive，也没有将它重新解释成经过真机标定的力矩 PD。angular maxForce 对应本项目 SI 单位下的力矩上限 N·m。

六关节速度上限均为 `3.14 rad/s`，当前 URDF 与官方 xArm xacro 一致，runtime 读回约 `3.139999866`。零位全部合法；joint3 的上限只有 `0.19198 rad`，正向余量需要特别注意。根部保持浮动，spawn=(0,0,0.03)，没有固定到世界。

## 指令怎样送进去

应用先启动 `AppLauncher`，再导入配置并创建 `Articulation`。按名字确定顺序，不能假定前六个 DOF 就是机械臂：

```python
ids, names = robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)
# q_cmd 为形状 [1, 6]、位于 robot.device 的 torch tensor，单位 rad
robot.set_joint_position_target(q_cmd, joint_ids=ids)
robot.write_data_to_sim()  # 将目标缓冲区提交到仿真
sim.step()
robot.update(1 / 120)
```

`set_joint_position_target()` 本身只改缓冲区。这里的目标是**绝对位置**，不是增量、归一化动作或 SDK 调用。未来若使用 `JointPositionActionCfg`，需注意其默认 `use_default_offset=True` 会加 home offset；beta1 没有引入该 action 或环境框架。

## 验收结果（2026-09-24）

CPU、dt=1/120 s、performance/headless；每段 600 steps / 5 s，依次执行，前段通过才进入后段。hold 取 reset 后实际 q；其后不重置机器人。运行时仍为 **28.500002097 kg、13 bodies、12 joints**，前后资产/URDF 哈希一致。

| 阶段 | 目标 | 最大稳态平均误差¹ | 最大超调 | 最大 roll / pitch | 结果 |
| --- | --- | ---: | ---: | --- | --- |
| hold | 保持实际初始 q≈0 | 0.1601° | 不适用 | 0.0032° / 0.0757° | PASS |
| 单关节 | joint1=+0.15 rad | 0.1601° | 1.1524° | 0.0054° / 0.0006° | PASS |
| 反向 | joint1=-0.15 rad | 0.1601° | 1.0936° | 0.0005° / 0.0005° | PASS |
| 六关节组合 | [0.05,-0.10,-0.10,0.05,0.05,-0.05] rad | 0.1928° | 1.7954° | 0.0645° / 0.4250° | PASS |
| 回零 | q0 | 0.1601° | 3.2793° | 0.0261° / 0.6795° | PASS |

¹ 每关节取最后 1 s 的平均绝对误差，再取六关节最大值，包含仍在保持的关节。全程最大最终误差约 **0.19286°**。回零最大超调出现在 joint3；以进入 ±1° 且余下时段保持为 settling 标准，各动态阶段最慢关节均在 **0.20 s 内**收敛。保留原参数，没有因短时超调调 PD。

hold 六关节最大偏差依次为 **[0.09333, 0.85674, 0.44214, 0.13535, 1.16059, 0.02636]°**，与 alpha 对齐。初次落地 z 变化 28.22 mm；动态阶段最大 z 变化 2.23 mm。最终 root≈(0.001225, 0.002192, -0.000262) m，单阶段最大 xy 位移 2.81 mm；最后 1 s 无持续漂移。负的 root z 符合轮心/轮径几何，并非穿地。

落地后四轮持续报告接触；最低轮底约 -0.010 mm。正式测试无 arm-ground 接触、倾覆、持续振荡、NaN/Inf、限位违规、joint-limit/actuator warning 或 PhysX Error/Fatal。峰值关节速度约 **3.14875 rad/s**，短时略高于设置的 3.14（约 0.28%）；保留记录，不把数值求解器限速当作严格逐样本截断。

**为何单关节最终选 joint1：** 优先试过 joint2 +0.15 rad，短时超调触发了夹爪-ground 接触报告，不能作为纯跟踪基线；完整记录保留在 `generated/beta1_joint2_pilot/`。joint3 正向限位也较近，因此正式测试选 ±0.15 rad 的 joint1，组合测试再验证全部六轴。目标路径做了 URDF FK 离地筛查，但筛查不能预测所有动态超调。原 drive 未改。

仍存在 alpha 已有的 `PxShape::getMaterialFromInternalFaceIndex` 接触材质查询 Warning，以及 Kit Documents 目录 Error，已与动力学错误分开记录。它们没有伴随本次失稳，不能据此声称“完全没有 warning”。当前结论仅覆盖这些小幅姿态；未验证大范围运动、自碰撞、抓取或载荷变化。

## 夹爪和真机接口

夹爪仍是一个 `xarm_drive_joint` 加五个 `PhysxMimicJointAPI` followers。主驱动 runtime stiffness≈35809.86、damping=0、maxForce=50；followers 的独立驱动增益/力限为零。六个 URDF 限位都是 [0,0.85] rad；主驱动 runtime 速度约 2 rad/s，followers 的 runtime 速度上限约 5.94e36，未体现其 URDF 的 2 rad/s。本轮原样保留，这项留给夹爪专门阶段核对；没有把六个夹爪关节暴露为独立控制接口。

未来真机位置接口的候选对应为：

```text
6-D q_cmd [rad]
→ xarm_ros2 position command interface
→ UFRobotSystemHardware::write(): position_cmds_ → cmds_float_
→ set_servo_angle_j() → xArm controller
```

源码中 `XArmAPI` 使用 `is_radian=true`。ROS controller YAML 同时列出 position/velocity interfaces，硬件通过 `velocity_control_` 选择分支；位置分支为 SERVO mode，未来速度分支调用 `vc_set_joint_velocity()`。150 Hz 是 ROS manager 参考频率，本次物理仍为 120 Hz。未在仿真调用 SDK，也未接真机。未来夹爪为 1-D 指令；SDK 同时有通用 `set_gripper_position()` 与 G2 专用毫米接口，需到夹爪阶段确认实机型号及开度换算。

本机参考源码：Lab 的 `robots/franka.py`、`robots/ridgeback_franka.py`、`actuators/actuator_cfg.py` / `actuator_base.py` / `actuator_pd.py`、`assets/articulation/articulation.py` / `articulation_cfg.py`、`actions/actions_cfg.py`、`from_files_cfg.py` 和 `tutorials/01_assets/run_articulation.py`；xarm_ros2 的 `xarm6_controllers.yaml`、`uf_robot_system_hardware.cpp`、`xarm_driver.cpp`、`xarm6.urdf.xacro`；SDK 的 `xarm/wrapper/xarm_api.py`。完整路径及仓库版本在 `generated/beta1_source_audit.json` 和接口 mapping JSON 中。所有参考仓库均只读。

## 复现与输出

```bash
cd /home/xiangchen/isaac/projects/mobile_manipulator
conda activate env_isaaclab
python scripts/test_arm_position_control.py --headless > generated/beta1_arm_control.log 2>&1
python scripts/summarize_beta1.py
```

GUI 查看同一测试可去掉 `--headless`，仍建议保留日志重定向。`--hold-only` 只运行保持阶段；不会被汇总器误判为完整五阶段验收。当前脚本从项目路径导入本地 package，不需要修改 Lab 安装或 reference 仓库。

验收总表为 `generated/beta1_acceptance.json`；各阶段 `beta1_arm_{hold,single_joint,reverse,multi_joint,return_home}.json` 和对应 `_trajectory.npz` 含逐关节指标、root、轮接触及轨迹。另有 `beta1_runtime_audit.json`、`beta1_gripper_audit.json`、`xarm_control_interface_mapping_v02_beta1.json`。

已形成 **6-D q_cmd [rad] → Isaac Lab Articulation → xArm6** 的位置控制接口。可进入 beta2 的 planar base 接口开发；这不代表真机执行器已标定。本轮未实现 vx/vy/wz。
