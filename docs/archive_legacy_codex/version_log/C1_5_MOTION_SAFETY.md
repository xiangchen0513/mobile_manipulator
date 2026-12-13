# C1.5——运动安全与碰撞稳定性

## 关节限位与穿模分类

正式 xArm6 description 和当前 collisionfix USD 的运行时 DOF limits 一致；以下为 URDF 弧度值，同时列出角度值供检查。`arm_control_cfg.py` 只定义 home 与 command speed，不重复机械限位。

| Joint | q_min (rad / deg) | q_max (rad / deg) |
| --- | ---: | ---: |
| xarm_joint1 | -6.283185 / -360.000 | 6.283185 / 360.000 |
| xarm_joint2 | -2.059000 / -117.992 | 2.094400 / 120.000 |
| xarm_joint3 | -3.927000 / -225.000 | 0.191980 / 11.000 |
| xarm_joint4 | -6.283185 / -360.000 | 6.283185 / 360.000 |
| xarm_joint5 | -1.692970 / -97.000 | 3.141593 / 180.000 |
| xarm_joint6 | -6.283185 / -360.000 | 6.283185 / 360.000 |

用户提供的穿模姿态 `[2, -99, -6.6, 2.5, 150.2, -5.3] deg` 六轴均在这些限位内。正式 USD `selfCollisionEnabled=false`，所以归类为 **SELF_COLLISION_WITHIN_JOINT_LIMITS**：是用户观察到的几何重叠，不是限位拒绝或已启用的 PhysX 自碰撞响应。该姿态没有为复现而执行。通用 self-collision validity 检查 DEFERRED；后续任务只使用已验证姿态/IK branch。

所有面向用户的目标边界由 GUI runtime command server 使用当前 Articulation limits 检查后才入队；拒绝项包含 joint、请求值和范围。CLI 先检查六个有限值及协议，standalone `check_arm_target_pose.py` 也直接校验 runtime limits；GUI home 在 server 创建时对同一组 live limits 校验。Beta1 固定 stage 使用其冻结测试轨迹，不依赖新增安全配置。

## tabletop40 底盘 guard

`PlanarBaseController` 每个 physics step 直接写 root planar velocity，因此单靠刚体接触响应无法避免持续驱动桌面方向。本阶段没有复现碰撞崩溃；根因仅能推断为底盘/机械臂与静态碰撞几何接触时的求解风险。Scene safety guard 在进入 PhysX step 前检查完整机器人当前 rigid-body 几何包围范围，预测 0.15 s 内的前沿位移和转动扫掠；预计机器人前沿会越过桌前安全线时，清除 world +X 分量，可能逼近时清除 yaw。撤退与不增加前沿逼近的横移保留。仅 tabletop40 启用；empty 完全沿用原控制。安全线为 front edge x=0.90 m 前留 0.12 m，即 robot front x≤0.78 m，是 PROVISIONAL TASK SAFETY BOUND，可随任务姿态重新核定，不是永久禁止进入桌下的物理规则。

[三轮 GUI 验证报告](../../generated/evidence/base_table_safety/20260930_002849_120922/report.json)：3/3 接近触发、保持稳定、撤退和整机 reset 均 PASS。guard 触发时机器人前沿约 x=0.751 m，距桌前沿约 0.149 m；post-trigger 120 step 漂移约 0.00083 m，无接触试验。自动诊断与可视化 mission 都由 `launch/missions/base_table_safety.py` 的可见 GUI 执行路径完成。

## Mission 与 evidence 目录

- `launch/missions/`：用户主动启动、可视化的小任务。
- `tools/diagnostics/`：自动 PASS/FAIL 入口；C1.5 文件也运行独立 GUI 仿真。
- `mobile_manipulator/tasks/`：任务逻辑有实际复用后再抽取。
- `generated/evidence/<mission>/<run_id>/`：新运行的报告、截图、日志和关键状态；早期 C0/C1 文件保持原位。

`arm_motion_safety.py` 演示已验证的小幅安全关节姿态往返，并检查超限 target 被 runtime 明确拒绝。此次没有修改 joint limits、common action、actuator、physics、USD 或碰撞资产。Camera 人工观察 mission、IK、grasp、通用碰撞检测和 impact dynamics 继续留待后续阶段。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](V1_0_RELEASE.md)。
