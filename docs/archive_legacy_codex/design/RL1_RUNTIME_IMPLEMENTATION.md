# RL-1b：独立运行核心与接口对齐实施记录

日期：2026-12-08。分支 `research/active-view-ppo`，起点 HEAD `1c4ff2247169aa78ed89236a094749087787664b`。本轮实施了上一轮 [RL-1 提取方案](RL0_RL1_IMPLEMENTATION.md)，没有再次停留在设计阶段。未 commit/tag/push，未修改依赖，未重复 RL-0。

## 1. 已完成的职责提取

```text
GUI / 原 Mission                  独立 active_view_preview
  ↓ Demo(SimulationRuntime)          ↓ SimulationRuntime
  键盘、Socket、Preview、墙钟节拍     进程内 Common Action / state / RGB-D
                 ↓ 同一套 runtime.step / reset / close
       既有 control + scene + sensors + assets + Isaac
```

| 文件 | 实际职责 |
| --- | --- |
| `mobile_manipulator/sim/runtime.py` | 单环境初始化、机器人/场景/相机、原物理控制与接触更新链、Reset、实际状态/限位/RGB-D 读取、关闭。RuntimeOptions 只包含构建所需选项；外部 AppLauncher 管理 Kit。 |
| `mobile_manipulator/sim/commands.py` | 轻量进程内命令编排，复用 ArmTargetState、GripperTarget、PlanarBaseController、安全 ticket；目标/实际完成分开，仿真时间超时，有界命令历史。无 Isaac/ROS/Keyboard/Socket import。 |
| `mobile_manipulator/sim/frames.py` | 同一采样帧的 RGB、米制深度、有效掩码、K、optical→world、实际 q、时间与代次。不是 PPO observation。 |
| `launch/mobile_manipulator_gui.py` | Demo 继承运行核心，保留 CLI、Teleop、键盘/Socket 仲裁、预览停靠、状态显示、墙钟节拍及历史诊断入口；不再有第二份 `sim.step()` 物理循环。 |
| 历史任务的少量迁移 | `ground_truth_grasp.py` 的 Base staging 改用进程内目标，仍保留旧 guard 与焦点/stop 清除后不自动重启的规则；该文件、`occlusion_scene.py`、`wrist_camera_demo.py` 从 core 读关节限位；`ground_truth_grasp_rgbd.py` 去掉只作日志用的键盘窗口焦点订阅。未重写抓取算法。 |
| `launch/experiments/active_view_preview.py` | 正式、有限时长的独立演示，无键盘/Socket。外层只监督唯一 Isaac 子进程、保存真实退出码，兼容 Kit fast shutdown。 |

GUI 的旧 Socket 接收/结果格式和 Teleop 算法继续保留；它们操作同一个核心中的控制器。新命令结果会识别旧 Teleop/任务改写控制器目标后的 superseded，不能把旧请求误报成功。保留历史 `command_complete` 的含义（插值目标生成完），没有将旧 Socket 结果升级成“实测到位”。

接触停止通知由 core 发起，GUI 只同步 latch、清除交互意图和发布状态；Base 保持独立安全语义。GUI Reset 先清交互队列，再调用核心 Reset，之后同步 Teleop。未新增人工退离或修改 Num5 的安全判据。

## 2. 保护的物理与安全时序

原顺序保持：输入仲裁/Teleop → Arm 目标推进与 Safety 过滤 → Base 控制/安全 → Arm/Gripper 写目标 → `write_data_to_sim` → `sim.step` → robot 更新 → 视觉/scene/camera → 接触观测 → 接触后立即 Base 停止及 Arm/Gripper Hold → 原不变量/沉降检查。

新增命令结果统计在接触处理之后；新相机数据包仅复制已有采样。未改控制器公式、关节限位、Drive、同步约束、碰撞角色或条件、机器人/场景几何、相机配置、默认 parallel。原姿态/arm Hold 断言、240 步沉降及合法轮地接触检查保留。

Reset 清进程内 Base 意图、取消活动命令、推进 ContactSafety generation、复位原机器人/场景/视觉/相机状态，立即使旧 RGB-D 缓存失效；全局仿真步时间保持递增，用 generation/epoch 区分不同 Reset。旧 ticket 会抛 OperationCancelledError。

`close()` 取消意图、停底盘、释放接触订阅/观察器及 SimulationContext 回调/单例；**外层仍须关闭 App**，最终 Kit 渲染与应用资源随 App 退出。当前面向一次 App 内的单环境、多次 Reset，不承诺 close 后在同一 USD stage 热建另一套机器人。

## 3. 已实现的进程内接口

核心必须在外部 AppLauncher 创建后导入；不会解析 CLI 或启动 App，不依赖 GUI 入口、PPO、具体任务或 CarNav。

| 接口 | 语义 |
| --- | --- |
| `SimulationRuntime(RuntimeOptions(...), launch_request=...)` | 显式 device、gripper_type、scene、camera、render、安全模式；统一设备选择仍使用已有 launch_device。 |
| `ready` / `step()` | 沉降就绪 / 一个 physics step；退出 timeline 时 step 返回 None。核心无 wall-clock sleep。 |
| `submit_base_velocity([vx,vy,wz])` / `stop_base()` | body 米/秒、弧度/秒；目标持续到改写/停止/Reset，真实控制器照常限幅/过滤；不使用 Socket 墙钟租约。 |
| `submit_arm_target(q, speed=..., tolerance_rad=..., timeout_s=..., ticket=...)` | 六轴绝对 rad、名称顺序不变；限位与速度由已有校验处理；可选到位容差和仿真时间超时。 |
| `submit_gripper_target(g, tolerance=..., timeout_s=..., ticket=...)` | 0 闭/1 开；tolerance 是归一化 g，非毫米；真实反馈来自主驱动 q 映射，不伪造夹持完成。 |
| `command_result(id)` | 返回副本；executing / target_generated / succeeded / superseded / cancelled / timed_out / safety_stopped；历史有界保留约 128 条。非法参数、安全锁/过期票据可直接抛异常；没有得到 id 不等于执行过。 |
| `cancel_commands(reason)` | 取消当前命令、推进取消 epoch、停止后续目标推进并 Hold；不自动解除接触安全锁。 |
| `robot_state()` / `control_limits()` | 实际 q/qd、目标、世界/本体状态、归一化夹爪反馈、安全状态、时间、限位；无物体真值混入公共机器人状态。 |
| `read_rgbd(after_key=...)` | 返回最新完整帧副本；未采样、刚 Reset、已关闭或 key 未变化则 None；不隐式物理步进。 |
| `safety_ticket()` / `check_operation_safety(ticket)` / `reset()` / `close()` | 复用原安全代次及生命周期语义。 |

`target_generated` 与 `succeeded` 分开：未指定 tolerance 时实际到位为 None，不凭轨迹计数报成功；指定时比较实际反馈，目标生成完成且误差在容差内才 succeeded。这个结果不是持续稳定、路径避碰或抓持成功证明。Base 结果给出实际采用的限幅/过滤后指令，不能冒充实测速度；实测速度在 robot_state 单列。

机器人 state 中 base quaternion 是 wxyz；`base_velocity_body` 用完整刚体姿态变换，而 Base 指令定义在 yaw 投影平面；需要比较平面控制响应时应按该投影处理。`gripper_actual` 是主驱动归一化反馈，双侧偏差不能用单标量掩盖，`joint_names/joint_position` 提供所有实际关节供诊断。

典型进程内使用（初始化方式见正式演示）：

```python
# AppLauncher 已启动；runtime 已构建。
while not runtime.ready:
    runtime.step()
frame = runtime.read_rgbd()
key = runtime.submit_arm_target(runtime.arm_command.command,
                                tolerance_rad=0.01, timeout_s=2.0)
# 上例只重申原目标，不是已验证的观察转移动作。
runtime.step()
result = runtime.command_result(key)
state = runtime.robot_state()
new_frame = runtime.read_rgbd(after_key=frame.key)
```

Physics step 当前 1/120 s；Sensor frame 依相机 period 产生，本轮约 30 Hz。后续 decision step 在任务层组合多个物理步与新帧等待，本轮没有实现 Gymnasium Env、VIEW、COMMIT 或 observation builder。

## 4. CarNav 对本轮接口的影响

完整源码/版本对照见 [Sim-to-real 契约](SIM_TO_REAL_INTERFACE_CONTRACT.md)。本轮重点落实：

- Common Action 保持不变，按名称报告六轴 q；不因实车当前只开放 TCP 速度就改仿真为另一套动作。
- 目标与实际反馈、接收与到位分开；不存在的实车 qd/夹爪反馈不由目标填充。
- RGB 与 BGR、米与毫米、wxyz 与 xyzw、optical Z 与射线距离明确区分；帧包含实际 K 与 optical→world，而不是复用一个假定固定的 camera→base。
- 实车图像和关节反馈尚无曝光时间对齐；仿真在新帧时一起复制 CameraData 位姿与实际 q。本轮只验证原位采集，不宣称动态标定已完成。
- reset/generation/仿真时间是训练专用能力，未来真机 adapter 不必复制 Isaac 生命周期。未建立跨仓运行依赖。

## 5. 唯一一次集成演示：PASS

设备为双 RTX 3070 Ti，启动前无其他 Isaac 实例；空闲显存约 7826/7269 MiB，系统可用内存约 56 GiB。实际 Physics=`cuda:1`、Kit activeGpu=1、multiGpu=false，进程未设置 CUDA_VISIBLE_DEVICES。沿用现有 env_isaaclab，未调整软件版本。

实际命令：

```bash
conda activate env_isaaclab
cd ~/isaac/projects/mobile_manipulator
python launch/experiments/active_view_preview.py --device cuda:1 --render-gpu 1 \
  --kit_args="--/renderer/multiGpu/enabled=false" \
  --out generated/experiments/rl1_runtime/preview_20261208
```

上面 `--out` 已存在，复现时省略以生成新时间戳目录，或选择新目录；不覆盖历史证据。一次运行预算 600 秒，程序 570 秒等待后至多 20 秒退出宽限；失败不会自动重试。

本次唯一子进程初始化、加载 experiment1_table50/parallel、540 步（4.5 s 物理时间）、原位目标提交与取消、RGB-D、一次 Reset、核心关闭与应用退出均通过，日志约 55 s。实际退出码 **0**，结束后宿主进程检查无残留。未创建 Keyboard/Socket，未执行抓取。

| 检查 | 实际结果 |
| --- | --- |
| Arm 原位 Hold 命令 | succeeded；实际误差 0.00192058 rad，小于调用者指定 0.01 rad；只是新接口验证，不是控制性能重验 |
| Base/Gripper | 提交零速度/原开度，随后取消记录为 cancelled；未做三开度、移动性能或接触实验 |
| 初始帧 | key=(generation=0, epoch=1, frame=60)，t=1.975 s；RGB 640×480×3 uint8，Z float32，307200 个有效深度 |
| 原位 Hold 后新帧 | (0,1,75)，t=2.475 s；307200 有效深度 |
| Reset 后 | 旧 frame 立即 None，旧安全 ticket 被拒绝，待执行命令 cancelled；新 key=(1,2,60)，t=4.475 s |
| 实际 K | fx=fy=610.50653、cx=320、cy=240；读取了渲染实际值，保留非方形像素/主点近似警告 |
| 观察视点转移 | **NOT RUN**：未确认 50 cm 场景安全转移路径；没有用端点 IK 代替路径验证 |

证据根：`generated/experiments/rl1_runtime/preview_20261208/`。

- [初始 RGB](../../generated/experiments/rl1_runtime/preview_20261208/initial_rgb.png)、[原位 Hold 后 RGB](../../generated/experiments/rl1_runtime/preview_20261208/after_hold_rgb.png)、[Reset 后 RGB](../../generated/experiments/rl1_runtime/preview_20261208/after_reset_rgb.png)。已查看初始图：主要看到机器人底盘、画面较亮；**不是目标观察姿态，也不是感知任务成功证据**。
- [初始深度预览](../../generated/experiments/rl1_runtime/preview_20261208/initial_depth_preview.png)：0–2 m 灰度，仅供观看。`*_depth_m.npy` 是原始米制深度，可用 NumPy 读取，测量时过滤非有限和非正值。
- `initial.json` / `after_hold.json` / `after_reset.json`：K、外参、采样实际 q、frame key、机器人状态；帧采样时刻与读状态时刻可相差一个传感器周期，已分别记录。
- `run.log` / `report.json`：完整启动/退出日志与外层实际退出状态。图片和日志均位于 ignored generated，不纳入普通源码提交。

## 6. 最小检查、保护范围与限制

- **7 项定向离线检查 PASS**：目标生成≠实际到位、拒绝不覆盖旧目标、取消/Reset 票据失效、仿真步超时、Base 无墙钟租约、核心无交互依赖及步进顺序、GUI 委托与状态日志适配。入口 `python -m unittest tests.test_sim_runtime_commands -v`；日志 `generated/experiments/rl1_runtime/offline_tests.log`。使用 stub 的项目只证明编排契约，不冒充物理实验。
- 修改 Python 语法、`git diff --check` 和文档链接检查通过。静态复核修正了 GUI 从核心读取 list 后日志格式化的适配，并保持直接调用接触更新时发布 Socket 安全状态；没有因此新增 Isaac 启动。
- **Isaac 总启动数 1**，独立核心实测 PASS。原 GUI 的键盘/Socket/预览完整人工操作、历史 Mission、运动中的图像/位姿延迟、机械臂非零目标执行、非零 Base 速度、夹爪接触和抓取均未在本轮重新实测。
- 原 Foundation 证据参考 [历史运行验收](../version_log/FOUNDATION_PRE_RL_RUNTIME_VALIDATION.md)，仅适用于未改控制器/物理，不替代本轮新接口验证。未重复全量、CPU/CUDA 双端、Safety 或 CartPole。
- `before.json` 记录四个原未提交文件与受保护配置/控制/description 文件哈希；最终比对不变。CarNav 保持原 commit、干净工作区；原研究文档及 RL-0 脚本/报告未覆盖。

本轮文件：新增 `sim/__init__.py`、`sim/commands.py`、`sim/frames.py`、`sim/runtime.py`、独立演示、定向测试、两份本轮文档；修改 GUI、上述四个历史任务/相机演示文件及 COMMAND。尚未提交，分支与 HEAD 不变，历史 tag 未变。

下一步 RL-2 才建设经过路径检查的少量候选视点、RGB-D 目标估计及观察闭环；随后分离真值候选与抓取执行、建立视觉抓取后端和任务/Env。当前初始画面不能用于声称主动观察有效，真值抓取也不能偷偷替代视觉后端。本轮到此停止。
