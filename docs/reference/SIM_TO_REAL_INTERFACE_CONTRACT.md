# 仿真与 CarNav 局部操作接口契约

日期：2026-12-08。**静态源码对照，不是实车部署或标定验收。** 两仓独立运行，不建立跨仓 import，也不要求仿真安装 ROS2。

## 1. 参考版本与证据范围

- 仿真：`/home/xiangchen/isaac/projects/mobile_manipulator`，`research/active-view-ppo`，基线 HEAD `1c4ff2247169aa78ed89236a094749087787664b`，本轮未提交的运行核心实现另见 [RL-1b 记录](../archive_legacy_codex/design/RL1_RUNTIME_IMPLEMENTATION.md)。Foundation tag `foundation-pre-rl` 对应 `3c22bfa7dc9cd1f1a6fc5b973283127f83e773a1`。
- 实车：`/home/xiangchen/isaac/projects/CarNav`，`master`，HEAD **`92aeb7b60e8b8f65732697c9c4ee2a66d3eaa2ab`**，检查时工作区干净。未 fetch/pull，不能据此断言远程最新提交或实车当前进程就是此版本。根目录未找到 AGENTS.md；已读 README、`src/README.md`、实车能力基线及相关模块说明。
- 只读底盘、机械臂、夹爪、RGB-D、TF/模型及抓取服务边界；未启动 ROS 节点、连接硬件或发送控制命令。未修改 CarNav、第三方代码或依赖。

下表 C 路径相对 CarNav；S 路径相对 mobile_manipulator。

| 范围 | 实际源码依据 |
| --- | --- |
| 实车能力边界 | C `src/docs/实车能力与遮挡抓取实验基线.md` 第 2、3 节 |
| 底盘 | C `src/robot/drivers/serial_to_stm_py/serial_to_stm_py/serial_node.py`；同包 `config/chassis.yaml` |
| 默认臂驱动 | C `src/robot/arm/arm_control/arm_control/{control_node,sdk_backend,motion_guard}.py`；`config/arm_control.yaml` |
| 历史抓取服务 | C `src/robot/drivers/xarm_driver/xarm_control/{xarm_ros_node,xarm_ros_wrapper}.py`；`src/tasks/gptask/gptask/apps/{arm_manager,trans_utils}.py` |
| 相机 | C `src/robot/camera/camera_config/camera_config/{frame.py,config/d435.yaml}`；`camera_sdk/camera_sdk/realsense.py`；`camera_ros2/camera_ros2/camera_ros2/subscriber.py` |
| 模型/TF | C `src/robot/mycar_description/urdf/car.urdf.xacro`、`launch/run_description.launch.py`；`src/bringup/launch/run_mobile_manipulator.launch.py` |
| 仿真动作/状态 | S `control/{planar_base,arm_target,gripper_target,contact_safety}.py`（位于 `mobile_manipulator/`）；新增 `sim/{commands,runtime}.py` |
| 仿真 RGB-D | S `mobile_manipulator/sensors/wrist_camera.py`、`config/camera_cfg.py`、`sim/frames.py` |

## 2. 动作对照

分类：“已兼容”仅指已确认的语义一致；“可适配”表示需要边界转换；“缺失”表示当前执行入口未提供；“尚未确认”表示代码不足以证明硬件关系。

| 项目 | 仿真实际接口 | CarNav 实际接口 | 状态及边界 |
| --- | --- | --- | --- |
| Base | `[vx,vy,wz]`，前/左/逆时针，m/s、m/s、rad/s；控制器用底盘 yaw 投影的水平车体系 | `/cmd_vel` Twist 的 linear.x/y、angular.z，车体系同单位，串口按三个 float 原样发送 | **已兼容**（指令语义）；实车电机方向/响应、横移打滑仍需实测 |
| Base 频率/停止 | 每物理步处理；当前 dt=1/120 s。新进程内目标保持到改写/stop/Reset，不使用墙钟租约 | YAML 每 0.02 s 发串口，0.25 s 无新命令归零；源码未加载 YAML 时默认超时 0.2 s；底盘遥控有独立发布节拍 | **可适配**；实车 adapter 须持续心跳和失联停止，不能照搬仿真的无限保持 |
| Arm 关节 | `xarm_joint1…6` 顺序，绝对角 rad；`submit_arm_target`，不是 dq | 默认驱动使用 TCP 速度 mode=5；SDK 有关节 API，但默认 ROS 驱动没有关节目标/轨迹入口 | 反馈命名**已兼容**；关节动作 backend **缺失**。未来增加受限执行适配，不能把 q 偷换成 TCP 速度 |
| Arm 限制 | 从实际 Articulation 读关节位置/速度限位；复用 ArmTargetState 插值及速度校验、Safety | 默认 TCP 上限 0.10 m/s、0.436332313 rad/s，25 Hz；命令超时 0.25 s，SDK duration 0.15 s，反馈超时 0.5 s；工作区盒默认空 | **可适配/尚未确认**；TCP 限速不等于关节限速，不能拿当前 TCP 驱动参数证明关节路径受限 |
| Gripper | `g∈[0,1]`，0 闭/1 开；parallel 驱动位置 `q=0.043*g` m，另一指由原同步约束联动 | 默认新驱动只有 open/close，SDK 值 850/450，速度上限 5000；`wait=False` | 两端开闭方向**可适配**；连续 g 与物理夹口标定**缺失/尚未确认**。450+400*g 只能是待标定的 SDK 数值插值，不能宣称线性物理开度 |
| 末端位姿 | 通用 Common Action 仍为 q；URDF FK 默认 arm base→gripper base，m、Rotation；RPY 用 `xyz`（Rz·Ry·Rx） | 默认反馈 `pose_mm_rad`，TCP 在臂基座系；速度接口平移 m/s→SDK mm/s，角速度 rad/s，`is_tool_coord=False`。legacy 位姿服务为 mm/deg，任务矩阵按 Rz·Ry·Rx 构造 | **可适配**单位/表达；TCP 偏移、法兰/夹持中心对应关系**尚未确认**。新旧实车驱动的角度单位不可混用 |

实车 SDK 反馈 TCP 偏移/负载不等于完成工具标定。整车 xacro 中 base_footprint→base_link 高度 0.075564 m，xArm 安装参数 arm_xyz/arm_rpy 默认零并可覆盖；有 TF/显示模型不证明两端实际安装完全相同。本轮不更改两端几何或安装参数。

仿真 parallel 的名义夹面净空为 **2–88 mm**（`ParallelGripperCfg.minimum_gap` 加两侧位移），对称目标下为 `0.002 + 0.086*g` m；g=0 不代表几何夹口严格为零。受力时两侧实际位移可能有差异，不能用主驱动归一化反馈假称实测双侧夹口或实机 G2 标定。

## 3. 状态、完成与故障语义

| 字段 | 仿真新核心 | 实车当前可得 | 分类 |
| --- | --- | --- | --- |
| 实际 q | PhysX 实际 joint_pos，rad；与 arm_target 单列 | SDK report 的六轴 joints，`/joint_states.position` | **已兼容**单位/顺序；时间源不同 |
| 实际 qd | PhysX joint_vel，rad/s | 默认 JointState 未填 velocity/effort，状态接口也未暴露实测 qd | **缺失**；不以目标/限速代替，不将该字段默认喂给部署 Actor |
| Base 位姿/速度 | root 世界位置、wxyz、world 六维速度；body 速度由完整姿态逆旋转得到（不同于控制器仅 yaw 的投影） | 串口节点不读编码器里程计；实车能力文档描述 TF→odom 与差分速度，非无噪声真值 | **可适配/尚未确认**；本轮未深入导航定位，不确认对应时延、协方差和当前 TF 可用性 |
| 夹爪 | 目标 g 与主驱动实际 q 换算的 g 分开；不 clamp 实际反馈；另给全部实际关节供双侧诊断 | 默认速度驱动未提供实际夹爪开度；legacy 服务另有 get_gripper_position，但忽略了该读取返回码且日志将 SDK 值称作 mm | 默认**缺失**；legacy 读值单位/有效性**尚未确认**，不能据日志认定物理 mm 或抓持力 |
| 时间/有效性 | 仿真步时间、Reset generation；相机另有 frame/epoch 与采样时刻实际 q | SDK report 的本机 monotonic 接收时间；状态 sent_at；JointState header 为发布时刻 | **可适配**，不是曝光时刻，不能直接把跨进程/时钟域时间相减 |
| 安全/错误 | ContactSafety 状态/原因/代次、独立 Base safety；异常向调用者抛出 | owner、enabled、enabling、stop_pending/stop_ok、反馈 error/warning/mode/state/queue、stale 检查与 SDK 错误 | **可适配**，两端安全状态机不能一一硬映射。实车清错 Num5 不等于仿真 Hold/接触恢复 |

统一执行语义约定：

- 接收/accepted：格式与当前 gate 接受请求，不保证已运动。
- executing：执行器开始处理；ROS publish、Socket accepted、SDK 返回 0 均不能代替到位。
- 仿真 `target_generated`：插值目标已生成完；如未指定反馈容差，`actual_at_target=None`，不报实际成功。
- `succeeded`：本轮接口在调用者明确容差内观察到实际位置，且目标生成完成；只是单次反馈到位，**不证明持续静止、避碰路径安全或抓取成功**。
- cancelled / superseded / safety_stopped / timed_out 分别记录原因；Reset 使旧 ticket 失效。无效参数/过期票据/锁定时提交抛明确异常；不伪造一个执行成功结果。
- 设备故障、仿真断开/异常不作为任务成功或普通预算耗尽。调用方应保存异常并停止当前执行；本轮未建设完整错误码 SDK。

CarNav 默认驱动有控制权、看门狗和故障状态，但没有与每个关节目标绑定的到位结果协议。legacy `/arm_goal_pose` 会等待 SDK、读回位置并计算平移误差；这不是默认驱动已有的通用关节轨迹执行器。不能与默认驱动同时占用 xArm。未来部署还需定义位置/速度容差、持续到位时间、超时及断线处置。

## 4. RGB-D 与动态外参契约

| 项目 | 仿真本轮接口 | CarNav 实际实现 / 适配要求 |
| --- | --- | --- |
| 彩色 | `rgb`：H×W×3 uint8，RGB | 两种自有取流均 **BGR**（即使局部变量叫 rgb）；边界转换 BGR→RGB，不能按变量名猜 |
| 深度 | `depth_m`：H×W float32，米，`distance_to_image_plane` 即 optical Z；`valid_depth=isfinite & z>0` | ROS 强制 16UC1 uint16、mm；SDK 按设备 depth_scale 转 mm，可为 uint16/float32。转 float32 后乘 0.001，0/非有限值无效；不是射线距离 |
| 对齐 | RGB/Z 来自同一个 pinhole Camera、同像素网格 | D435 默认 640×480、15 FPS，depth aligned to color；ROS approximate sync slop=0.03 s，不能称严格同时曝光 |
| K | 读取 `CameraData.intrinsic_matrices` 的实际值 | YAML K 为 fx=610.180、fy=610.833、cx=314.694、cy=247.336；现有帧对象不携带 CameraInfo。需核对与流/对齐/畸变模型一致 |
| 外参 | `T_world_optical`：列向量，p_world=T·p_optical；optical +x右/+y下/+z前，平移 m | YAML `extrinsics_cam2gripper` 是 optical→末端参考系，平移 m；究竟法兰还是带 TCP 偏移的 frame 尚待标定核对，不能当固定 camera→base |
| 四元数 | Isaac 读取 wxyz，再显式重排给 SciPy xyzw；对外相机用矩阵，base 保留明确命名 wxyz | ROS geometry quaternion 为 xyzw；默认实车 TCP 回报为 RPY。转换时须显式指定顺序，当前相机帧没有四元数 |
| 采样关联 | 新帧时一起复制图像、K、CameraData 位姿和实际 q；timestamp_sim_s、frame_id、camera_epoch、reset_generation；Reset 立即清帧 | SDK 用 color 时间及设备时钟域、monotonic 接收时间；ROS 帧仅保存 color header 时间及本地 sequence/接收时间。没有配套曝光时刻机械臂 pose/q 插值 |

当前 Isaac 4.5/Lab 2.1.1 pinhole 不支持此 profile 的非方形像素与偏主点：实际读回 **fx=fy≈610.50653、cx=320、cy=240**。这与 YAML 真机 K 不完全相等；本轮使用实际 K，不偷偷用标定 K 解释不同的渲染几何。`real_intrinsics` 沿用仿真安装，`real_extrinsics_candidate` 仍是待核实候选，未启用它冒充实测标定。

动臂时应使用 `T_base_optical(t_image)=T_base_end(q(t_image))·T_end_optical`，而不是采图后再查询一次“最新 TCP”。仿真代码在 Lab 同一次 buffer refresh 中读取位姿/图像（`Camera._update_buffers_impl`），本轮原位运行验证了帧与 Reset 契约；**没有执行动臂采图，未证明动态渲染延迟为零**。实车当前帧对象缺少 K、同步外参和 q，时间对齐/插值与标定一致性属于未来部署必须补齐的能力，静态代码审计不能替代测量。

## 5. 本轮落地与未来边界

本轮在仿真落实：原 Common Action 的进程内提交、取消/查询、实际状态及控制限制、RGB-D 帧与新鲜度、Reset 代次、唯一物理步进链。没有为实车改变 Foundation 接口，也没有复制 CarNav SDK。

未来实车 adapter 重点：关节目标执行 backend、夹爪 SDK 值与开度/反馈标定、曝光时刻 q/外参、位置/速度有效性、完成与故障协议。缺失字段应返回 unavailable/invalid，不能填目标或仿真真值。

仿真 Reset、物体真值、物理时钟与奖励评价为训练专用能力，不要求实车等价实现。未来 PPO 的 VIEW/COMMIT 和结构化 Observation 由任务、感知及执行层连接到底层契约；Actor 不持有 Isaac/USD/ROS 对象，不使用隐藏物体真值。固定底盘 V0 可先推进，不需要本轮解决所有 sim-to-real 差距或等待 cuRobo。
